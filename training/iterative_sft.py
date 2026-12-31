"""Balanced Iterative Winner-Filtered SFT (ReST) with Replay Buffer & Batched GPU Rollouts.

Cleanly prevents:
  - Value-head +1.0 poisoning (`value_weight=0.0` on winner-only data!)
  - Side collapse via 50/50 US/USSR balancing AND shuffling before replay eviction
  - Odd-fraction pairing skew via `assign_mirror_pair_modes`
  - Training on weaker anchor wins (`pool` opponent moves are never imitated)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from encoding.vectorizer import HIST_LEN, encode_actor_obs, vectorize_critic_extra
from engine.board import Side
from engine.fsm import TwilightStruggleEnv
from engine.state import WinReason
from eval.arena import LoadedAgent, run_arena
from model.heuristics import heuristic_action_scores
from model.hf_policy import TwilightStruggleLLMPolicy
from model.inference import batched_policy_step, resolve_device
from training.common import assign_mirror_pair_modes, supervised_step_loss
from training.leaderboard import prune_loser_checkpoints, register_checkpoint, update_active_run
from training.rewards import compute_action_blunder_penalty
from training.sft import SFTDataset


def collect_balanced_winner_traces(
    policy: TwilightStruggleLLMPolicy,
    opp_pool_policy: Optional[TwilightStruggleLLMPolicy],
    device: torch.device,
    num_games: int = 96,
    batch_envs: int = 48,
    temperature: float = 0.85,
    heuristic_frac: float = 0.35,
    pool_frac: float = 0.25,
    seed_offset: int = 70000,
) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """Run batched GPU league rollouts and return shuffled 50/50 US/USSR earned-winner traces."""
    policy.eval()
    if opp_pool_policy is not None:
        opp_pool_policy.eval()

    all_modes, all_sides = assign_mirror_pair_modes(
        num_games,
        heuristic_frac=heuristic_frac,
        opp_frac=pool_frac if opp_pool_policy is not None else 0.0,
        opp_label="pool",
    )

    per_side: Dict[Side, list] = {Side.US: [], Side.USSR: []}
    summary = {
        "total_games": 0,
        "earned_us_wins": 0,
        "earned_ussr_wins": 0,
        "skipped_suicide_wins": 0,
        "dropped_blunder_steps": 0,
    }

    started = 0
    while started < num_games:
        n_b = min(batch_envs, num_games - started)
        envs = [
            TwilightStruggleEnv(us_handicap=2, include_optional=True, seed=seed_offset + (started + i) // 2)
            for i in range(n_b)
        ]
        modes = all_modes[started : started + n_b]
        p_sides = all_sides[started : started + n_b]
        started += n_b

        trajs: List[Dict[Side, list]] = [{Side.US: [], Side.USSR: []} for _ in range(n_b)]

        while any(not e.state.game_over for e in envs):
            nn_items = []
            pool_items = []
            for i, env in enumerate(envs):
                if env.state.game_over:
                    continue
                mask = env.legal_action_mask()
                legal = np.flatnonzero(mask)
                if len(legal) == 1:
                    env.step(int(legal[0]))
                    continue

                st = env.state
                side = st.active_player
                mode = modes[i]
                ps = p_sides[i]

                if mode == "heuristic" and side != ps:
                    a, _ = heuristic_action_scores(st)
                    vec, m, pids, psides = encode_actor_obs(st, observer=side, legal_mask=mask, max_len=HIST_LEN)
                    extra = vectorize_critic_extra(st, observer=side)
                    if compute_action_blunder_penalty(st, a, side) == 0.0:
                        trajs[i][side].append((vec, m, pids, psides, a, extra))
                    env.step(a)
                    continue

                vec, m, pids, psides = encode_actor_obs(st, observer=side, legal_mask=mask, max_len=HIST_LEN)
                extra = vectorize_critic_extra(st, observer=side)
                item = (i, side, vec, m, pids, psides, extra)
                if mode == "pool" and side != ps:
                    pool_items.append(item)
                else:
                    nn_items.append(item)

            for batch_list, mdl, record_steps in ((nn_items, policy, True), (pool_items, opp_pool_policy, False)):
                if not batch_list or mdl is None:
                    continue
                acts, _, _ = batched_policy_step(
                    mdl,
                    device,
                    [x[2] for x in batch_list],
                    [x[3] for x in batch_list],
                    [x[4] for x in batch_list],
                    [x[5] for x in batch_list],
                    greedy=False,
                    temperature=temperature,
                )
                for k, (i, side, vec, m, pids, psides, extra) in enumerate(batch_list):
                    a = int(acts[k])
                    if record_steps:
                        if compute_action_blunder_penalty(envs[i].state, a, side) == 0.0:
                            trajs[i][side].append((vec, m, pids, psides, a, extra))
                        else:
                            summary["dropped_blunder_steps"] += 1
                    envs[i].step(a)

        for i, env in enumerate(envs):
            st = env.state
            summary["total_games"] += 1
            if st.winner not in (Side.US, Side.USSR):
                continue
            if st.win_reason in (
                WinReason.DEFCON_SUICIDE,
                WinReason.HELD_SCORING_CARD,
                WinReason.CUBAN_MISSILE_CRISIS,
            ):
                summary["skipped_suicide_wins"] += 1
                continue

            win_side = st.winner
            if not trajs[i][win_side]:
                continue
            if win_side == Side.US:
                summary["earned_us_wins"] += 1
            else:
                summary["earned_ussr_wins"] += 1
            for rec in trajs[i][win_side]:
                per_side[win_side].append((*rec, 1.0))

    # Strict 50/50 US vs USSR step balancing + shuffle BEFORE replay buffer merge!
    us_steps = per_side[Side.US]
    ussr_steps = per_side[Side.USSR]
    rng = np.random.default_rng(seed_offset + 999)
    if us_steps and ussr_steps:
        target = min(max(len(us_steps), len(ussr_steps)), 2 * min(len(us_steps), len(ussr_steps)))
        us_idx = rng.choice(len(us_steps), size=target, replace=len(us_steps) < target)
        ussr_idx = rng.choice(len(ussr_steps), size=target, replace=len(ussr_steps) < target)
        combined = [us_steps[j] for j in us_idx] + [ussr_steps[j] for j in ussr_idx]
        summary["balanced_us_steps"] = target
        summary["balanced_ussr_steps"] = target
    else:
        combined = us_steps + ussr_steps
        summary["balanced_us_steps"] = len(us_steps)
        summary["balanced_ussr_steps"] = len(ussr_steps)

    if not combined:
        return {}, summary

    # Shuffle so FIFO replay eviction preserves 50/50 US/USSR side balance!
    perm = rng.permutation(len(combined))
    combined = [combined[j] for j in perm]

    data = {
        "states": np.asarray([c[0] for c in combined], dtype=np.float32),
        "masks": np.asarray([c[1] for c in combined], dtype=bool),
        "h_ids": np.asarray([c[2] for c in combined], dtype=np.int16),
        "h_sides": np.asarray([c[3] for c in combined], dtype=np.int8),
        "actions": np.asarray([c[4] for c in combined], dtype=np.int16),
        "extras": np.asarray([c[5] for c in combined], dtype=np.float32),
        "outcomes": np.asarray([c[6] for c in combined], dtype=np.float32),
    }
    return data, summary


def _merge_replay_buffer(
    buf: Optional[Dict[str, np.ndarray]], new_data: Dict[str, np.ndarray], max_size: int = 24000
) -> Dict[str, np.ndarray]:
    if buf is None or not buf:
        merged = new_data
    else:
        merged = {k: np.concatenate([buf[k], new_data[k]], axis=0) for k in new_data.keys()}
    if len(merged["actions"]) > max_size:
        merged = {k: v[-max_size:] for k, v in merged.items()}
    return merged


def run_iterative_rest(
    init_ckpt: str,
    rounds: int = 6,
    games_per_round: int = 96,
    batch_envs: int = 48,
    epochs_per_round: int = 2,
    batch_size: int = 128,
    lr: float = 2.5e-5,
    eval_pairs: int = 10,
    patience: int = 2,
    out_path: str = "checkpoints/rest_champion.pt",
) -> str:
    device = resolve_device()
    league_dir = Path(out_path).parent / "rest_league"
    league_dir.mkdir(parents=True, exist_ok=True)

    champ_model, anchor_info = TwilightStruggleLLMPolicy.load_checkpoint(init_ckpt, device=device)
    champ_model.eval()
    if Path(init_ckpt).resolve() != Path(out_path).resolve() and not Path(out_path).exists():
        champ_model.save_checkpoint(out_path, extra_info={**anchor_info, "rest_round": 0})

    eval_cache: Dict[str, LoadedAgent] = {
        "heuristic": LoadedAgent("heuristic", device=device),
        "__champ__": LoadedAgent("__champ__", device=device, model=champ_model),
    }

    base_h = run_arena("__champ__", "heuristic", pairs=eval_pairs, greedy=True, base_seed=91000, loaded_cache=eval_cache, quiet=True)
    best_heur_wr = base_h["a_win_rate"]
    update_active_run("RUNNING", "Balanced ReST", 0, rounds, f"Starting from {Path(init_ckpt).name} (vs_heur={best_heur_wr:.1f}%)")
    register_checkpoint(
        out_path, stage="Balanced ReST", round_num=0,
        vs_heur_wr=base_h["a_win_rate"], vs_heur_us=base_h["a_win_rate_us"], vs_heur_ussr=base_h["a_win_rate_ussr"],
        defcon1_pct=base_h["a_defcon_suicide_pct"], held_sc_pct=base_h["a_held_scoring_pct"],
        avg_turn=base_h["avg_turn"], promoted=True,
    )

    replay_buf: Optional[Dict[str, np.ndarray]] = None
    no_improve_streak = 0
    promoted_round = 0
    last_round = 0

    for r in range(1, rounds + 1):
        last_round = r
        t0 = time.time()
        print(f"\n==================== Balanced ReST Round {r}/{rounds} ====================")
        src_ckpt = out_path if Path(out_path).exists() else init_ckpt
        policy, _ = TwilightStruggleLLMPolicy.load_checkpoint(src_ckpt, device=device)

        new_data, summ = collect_balanced_winner_traces(
            policy=policy,
            opp_pool_policy=champ_model,
            device=device,
            num_games=games_per_round,
            batch_envs=batch_envs,
            temperature=max(0.65, 0.90 - 0.04 * (r - 1)),
            seed_offset=72000 + r * 1000,
        )
        t_roll = time.time() - t0
        print(
            f"[ReST R{r} Rollout] ({t_roll:.1f}s) games={summ['total_games']} | "
            f"earned_wins: US={summ['earned_us_wins']} USSR={summ['earned_ussr_wins']} "
            f"(skipped {summ['skipped_suicide_wins']} suicides) | "
            f"balanced_steps: US={summ.get('balanced_us_steps', 0):,} USSR={summ.get('balanced_ussr_steps', 0):,}"
        )
        if not new_data or len(new_data["actions"]) < 256:
            print(f"[ReST R{r}] Too few earned winner steps; skipping.")
            continue

        replay_buf = _merge_replay_buffer(replay_buf, new_data, max_size=24000)
        n_buf = len(replay_buf["actions"])
        loader = DataLoader(SFTDataset(replay_buf, np.arange(n_buf)), batch_size=batch_size, shuffle=True, drop_last=False)

        trainable = [p for p in policy.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)
        policy.train()
        t_tr = time.time()
        for ep in range(1, epochs_per_round + 1):
            tot_loss = tot_acc = tot_n = 0
            for s, m, hi, hs, a, _y, ex in loader:
                s, m, hi, hs = s.to(device), m.to(device), hi.to(device), hs.to(device)
                a, ex = a.to(device), ex.to(device)
                opt.zero_grad(set_to_none=True)
                out = policy(s, m, hi, hs, critic_extra=ex)
                # value_weight=0.0 so winner-only +1.0 labels never poison the value head!
                loss = supervised_step_loss(out, a, outcomes=None, extras=ex, value_weight=0.0, belief_weight=0.20)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                bs = len(a)
                tot_loss += float(loss.item()) * bs
                tot_acc += int((out.masked_logits.argmax(dim=-1) == a).sum().item())
                tot_n += bs
            print(f"  [ReST R{r} Ep {ep}/{epochs_per_round}] loss={tot_loss/max(1,tot_n):.4f} acc={100.0*tot_acc/max(1,tot_n):.1f}% (buf={n_buf:,})")
        t_tr = time.time() - t_tr

        snap_path = str(league_dir / f"rest_r{r:02d}.pt")
        policy.save_checkpoint(snap_path, extra_info={"stage": "rest", "round": r})

        policy.eval()
        eval_cache["__cand__"] = LoadedAgent("__cand__", device=device, model=policy)
        ev_h = run_arena("__cand__", "heuristic", pairs=eval_pairs, greedy=True, base_seed=91000, loaded_cache=eval_cache, quiet=True)
        ev_c = run_arena("__cand__", "__champ__", pairs=eval_pairs, greedy=True, base_seed=93000 + r * 100, loaded_cache=eval_cache, quiet=True)
        del eval_cache["__cand__"]

        side_ok = (ev_h["a_win_rate_us"] >= 10.0 or ev_c["a_win_rate_us"] >= 30.0) and (
            ev_h["a_win_rate_ussr"] >= 20.0 or ev_c["a_win_rate_ussr"] >= 30.0
        )
        print(
            f"  >>> [ARENA R{r}] ({time.time()-t0:.1f}s total, train={t_tr:.1f}s)\n"
            f"      vs Heuristic: {ev_h['a_win_rate']:5.1f}% (US {ev_h['a_win_rate_us']:4.0f}% / USSR {ev_h['a_win_rate_ussr']:4.0f}%) | "
            f"DEFCON1={ev_h['a_defcon_suicide_pct']:.0f}% HeldSC={ev_h['a_held_scoring_pct']:.0f}% turn={ev_h['avg_turn']:.1f}\n"
            f"      vs Champion : {ev_c['a_win_rate']:5.1f}% (US {ev_c['a_win_rate_us']:4.0f}% / USSR {ev_c['a_win_rate_ussr']:4.0f}%)"
        )

        # Promote if candidate beats Champion (>=55%) without regressing vs Heuristic, OR improves vs Heuristic with >=50% vs Champion
        improved = side_ok and (
            (ev_c["a_win_rate"] >= 55.0 and ev_h["a_win_rate"] >= best_heur_wr - 5.0)
            or (ev_h["a_win_rate"] > best_heur_wr and ev_c["a_win_rate"] >= 50.0)
        )
        if improved:
            best_heur_wr = max(best_heur_wr, ev_h["a_win_rate"])
            promoted_round = r
            no_improve_streak = 0
            policy.save_checkpoint(
                out_path,
                extra_info={
                    "stage": "rest_champion",
                    "round": r,
                    "vs_heur_wr": ev_h["a_win_rate"],
                    "vs_heur_us": ev_h["a_win_rate_us"],
                    "vs_heur_ussr": ev_h["a_win_rate_ussr"],
                    "vs_prev_champ_wr": ev_c["a_win_rate"],
                },
            )
            register_checkpoint(
                snap_path, stage="Balanced ReST", round_num=r,
                vs_heur_wr=ev_h["a_win_rate"], vs_heur_us=ev_h["a_win_rate_us"], vs_heur_ussr=ev_h["a_win_rate_ussr"],
                vs_champ_wr=ev_c["a_win_rate"], defcon1_pct=ev_h["a_defcon_suicide_pct"],
                held_sc_pct=ev_h["a_held_scoring_pct"], avg_turn=ev_h["avg_turn"],
                promoted=True, record_history=True,
            )
            register_checkpoint(
                out_path, stage="Balanced ReST", round_num=r,
                vs_heur_wr=ev_h["a_win_rate"], vs_heur_us=ev_h["a_win_rate_us"], vs_heur_ussr=ev_h["a_win_rate_ussr"],
                vs_champ_wr=ev_c["a_win_rate"], defcon1_pct=ev_h["a_defcon_suicide_pct"],
                held_sc_pct=ev_h["a_held_scoring_pct"], avg_turn=ev_h["avg_turn"],
                promoted=True, record_history=False,
            )
            update_active_run("RUNNING", "Balanced ReST", r, rounds, f"Round {r} PROMOTED! vs_heur={ev_h['a_win_rate']:.1f}%, vs_champ={ev_c['a_win_rate']:.1f}%")
            champ_model.load_state_dict(policy.state_dict())
            champ_model.eval()
            print(f"  *** PROMOTED Round {r} -> {out_path}! ***")
        else:
            no_improve_streak += 1
            register_checkpoint(
                snap_path, stage="Balanced ReST", round_num=r,
                vs_heur_wr=ev_h["a_win_rate"], vs_heur_us=ev_h["a_win_rate_us"], vs_heur_ussr=ev_h["a_win_rate_ussr"],
                vs_champ_wr=ev_c["a_win_rate"], defcon1_pct=ev_h["a_defcon_suicide_pct"],
                held_sc_pct=ev_h["a_held_scoring_pct"], avg_turn=ev_h["avg_turn"],
                promoted=False, record_history=True,
            )
            update_active_run("RUNNING", "Balanced ReST", r, rounds, f"Round {r} kept champ (vs_heur={ev_h['a_win_rate']:.1f}%, streak={no_improve_streak}/{patience})")
            print(f"  --- Kept previous champion (no_improve_streak={no_improve_streak}/{patience}) ---")
            if no_improve_streak >= patience:
                print(f"\n[Balanced ReST] Ceiling reached after Round {r} (best was Round {promoted_round}).")
                break
        del policy
        prune_loser_checkpoints(keep_top_k=4)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    update_active_run("COMPLETED", "Balanced ReST", last_round, rounds, f"Finished! Best Round {promoted_round} (vs_heur={best_heur_wr:.1f}%)")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Balanced Iterative Winner-Filtered SFT (ReST) Trainer")
    parser.add_argument("--init", type=str, default="checkpoints/sft_qwen05b.pt")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--games-per-round", type=int, default=96)
    parser.add_argument("--batch-envs", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--eval-pairs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--out", type=str, default="checkpoints/rest_champion.pt")
    args = parser.parse_args()
    run_iterative_rest(
        init_ckpt=args.init,
        rounds=args.rounds,
        games_per_round=args.games_per_round,
        batch_envs=args.batch_envs,
        epochs_per_round=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        eval_pairs=args.eval_pairs,
        patience=args.patience,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
