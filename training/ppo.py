"""League Self-Play Masked PPO with Exact Two-Player Zero-Sum Rewards & Live Elo Tracking.

Key mathematical & systems guarantees:
  1. Exact temperature-matched PPO importance ratio & unbiased Schulman k3 approx_kl / ref_kl.
  2. Exact gradient accumulation (never drops trailing chunks or mis-scales partial groups).
  3. Exact paired US/USSR mirror seeds across every opponent mode (`assign_mirror_pair_modes`).
  4. Non-colliding rollout seeds (`1_000_000 + cum_games`) strictly disjoint from Arena gates.
  5. Per-side advantage normalization + Asymmetric Privileged Critic + Auxiliary Belief Head.
  6. Live Elo every `eval_every` iterations + dual US/USSR trace recording + mid-wave state hook.
"""

from __future__ import annotations

import argparse
import gc
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from encoding.vectorizer import (
    CARD_FEAT_DIM,
    HIST_LEN,
    OPP_MODE_DIM,
    SCHEMA,
    encode_actor_obs,
    resolve_opp_bucket_idx,
    vectorize_critic_extra,
)
from engine.board import Side
from engine.cards import NUM_CARDS
from engine.fsm import TwilightStruggleEnv
from engine.state import WinReason
from eval.arena import LoadedAgent, classify_defcon_suicide, classify_stop_reason, empty_stop_reasons, run_arena
from eval.elo import HELDOUT_GM_ANCHOR_ELO, HEURISTIC_ANCHOR_ELO, estimate_anchor_elo
from eval.replay import play_and_format_match
from model.heuristics import (
    ALL_STYLE_BOTS,
    HELDOUT_STYLE_BOT,
    TRAIN_STYLE_BOTS,
    heuristic_action_scores,
    heuristic_v2_action_scores,
    style_bot_action_scores,
)
from model.hf_policy import TwilightStruggleLLMPolicy
from model.inference import batched_policy_step, resolve_device
from training.common import assign_mirror_pair_modes
from training.leaderboard import (
    _normalize_key,
    freeze_milestone_checkpoint,
    get_global_elo_map,
    load_leaderboard,
    prune_loser_checkpoints,
    record_match_results,
    record_rl_step,
    register_checkpoint,
    select_diverse_winners,
    update_active_run,
)
from training.rewards import (
    RewardConfig,
    assign_player_trajectory_rewards,
    board_potential,
    compute_action_blunder_penalty,
)
from training.rollout_pool import PingPongRolloutPool


def _tempered_masked_logits(logits: torch.Tensor, mask: torch.Tensor, temp: float) -> torch.Tensor:
    if temp == 1.0:
        return logits
    shifted = logits - logits.masked_fill(~mask, -1e9).max(dim=-1, keepdim=True).values
    return torch.where(mask, shifted / max(1e-4, float(temp)), torch.full_like(logits, -1e9))


def collect_league_rollouts(
    policy: TwilightStruggleLLMPolicy,
    ref_policy: TwilightStruggleLLMPolicy,
    league_opp_policy: Optional[TwilightStruggleLLMPolicy],
    device: torch.device,
    num_games: int = 48,
    batch_envs: int = 48,
    pbrs_anneal: float = 0.5,
    rollout_temp: float = 1.0,
    seed_offset: int = 1_000_000,
    heuristic_frac: float = 0.25,
    league_frac: float = 0.25,
    rollout_heur: str = "heuristic",
    compute_ref_kl: bool = True,
    reward_cfg: RewardConfig = RewardConfig(),
    rollout_pool: Optional[PingPongRolloutPool] = None,
    gae_gamma: Optional[float] = None,
    gae_lam: float = 0.994,
    style_weights: Optional[Dict[str, float]] = None,
    preserve_order: bool = True,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Run batched GPU paired-mirror league rollouts & compute exact 2-player zero-sum GAE."""
    policy.eval()
    if compute_ref_kl:
        ref_policy.eval()
    if league_opp_policy is not None:
        league_opp_policy.eval()

    # Hard code-level guard: NEVER allow the strictly held-out evaluation benchmark into training rollouts!
    if rollout_heur == HELDOUT_STYLE_BOT:
        raise ValueError(f"Refusing to use strictly held-out benchmark '{HELDOUT_STYLE_BOT}' in training rollouts!")

    all_modes, all_sides = assign_mirror_pair_modes(
        num_games, heuristic_frac=heuristic_frac, opp_frac=league_frac, opp_label="league"
    )
    # Assign style bots across paired mirror seeds using PFSP weights when provided (exact US/USSR mirror pairs!)
    n_heur_games = sum(1 for m in all_modes if m == "heuristic")
    n_heur_pairs = (n_heur_games + 1) // 2
    pair_styles: List[str] = []
    if rollout_heur == "train_styles" and n_heur_pairs > 0:
        if style_weights:
            ws = [max(0.0, float(style_weights.get(sb, 1.0))) for sb in TRAIN_STYLE_BOTS]
            tot_w = sum(ws) or 1.0
            min_p = min(2, n_heur_pairs // len(TRAIN_STYLE_BOTS))
            rem = max(0, n_heur_pairs - min_p * len(TRAIN_STYLE_BOTS))
            exact = [rem * (w / tot_w) for w in ws]
            counts = [min_p + int(x) for x in exact]
            leftover = n_heur_pairs - sum(counts)
            for idx_r in sorted(range(len(TRAIN_STYLE_BOTS)), key=lambda j: exact[j] - int(exact[j]), reverse=True)[:leftover]:
                counts[idx_r] += 1
            # Smooth deterministic interleaving across pairs so styles spread evenly over workers
            acc = [0.0] * len(TRAIN_STYLE_BOTS)
            for _ in range(n_heur_pairs):
                best_j = max(range(len(TRAIN_STYLE_BOTS)), key=lambda j: (counts[j] > 0, acc[j] + counts[j] / max(1, n_heur_pairs)))
                pair_styles.append(TRAIN_STYLE_BOTS[best_j])
                counts[best_j] -= 1
                for j in range(len(TRAIN_STYLE_BOTS)):
                    acc[j] += counts[j] / max(1, n_heur_pairs)
                acc[best_j] -= 1.0
        else:
            pair_styles = [TRAIN_STYLE_BOTS[p % len(TRAIN_STYLE_BOTS)] for p in range(n_heur_pairs)]

    heur_game_idx = 0
    all_style_keys: List[str] = []
    for m in all_modes:
        if m == "heuristic":
            if rollout_heur == "train_styles":
                all_style_keys.append(pair_styles[min(heur_game_idx // 2, len(pair_styles) - 1)])
                heur_game_idx += 1
            else:
                all_style_keys.append(rollout_heur)
        else:
            all_style_keys.append("")

    opp_model = league_opp_policy if league_opp_policy is not None else ref_policy
    if rollout_pool is not None:
        return rollout_pool.collect(
            policy=policy,
            ref_policy=ref_policy,
            opp_model=opp_model,
            device=device,
            all_modes=all_modes,
            all_sides=all_sides,
            all_style_keys=all_style_keys,
            seed_offset=seed_offset,
            pbrs_anneal=pbrs_anneal,
            rollout_temp=rollout_temp,
            compute_ref_kl=compute_ref_kl,
            reward_cfg=reward_cfg,
            tempered_logits_fn=_tempered_masked_logits,
            gae_gamma=gae_gamma,
            gae_lam=gae_lam,
            preserve_order=preserve_order,
        )

    all_states, all_masks, all_hids, all_hsides = [], [], [], []
    all_actions, all_old_logp, all_ref_logp = [], [], []
    all_returns, all_advs, all_extras, all_is_us = [], [], [], []
    all_rewards, all_traj_dones, all_opp_buckets = [], [], []

    stats: Dict[str, Any] = {
        "games": 0,
        "us_wins": 0,
        "ussr_wins": 0,
        "defcon_suicides": 0,
        "unforced_d1": 0,
        "forced_trap_d1": 0,
        "held_scoring": 0,
        "total_turns": 0,
        "total_space_us": 0,
        "total_space_ussr": 0,
        "total_milops_loss_us": 0,
        "total_milops_loss_ussr": 0,
        "vs_heuristic_games": 0,
        "vs_heuristic_wins": 0,
        "vs_style_games": {},
        "vs_style_wins": {},
        "vs_league_games": 0,
        "vs_league_wins": 0,
        "reasons": Counter(),
        "stop_reasons": empty_stop_reasons(),
    }

    opp_model = league_opp_policy if league_opp_policy is not None else ref_policy
    games_started = 0
    while games_started < num_games:
        n_batch = min(batch_envs, num_games - games_started)
        envs = [
            TwilightStruggleEnv(us_handicap=2, include_optional=True, seed=seed_offset + (games_started + i) // 2)
            for i in range(n_batch)
        ]
        env_modes = all_modes[games_started : games_started + n_batch]
        env_learner_side = all_sides[games_started : games_started + n_batch]
        env_style_keys = all_style_keys[games_started : games_started + n_batch]
        games_started += n_batch

        trajs: List[Dict[Side, List[dict]]] = [{Side.US: [], Side.USSR: []} for _ in range(n_batch)]

        while any(not e.state.game_over for e in envs):
            learner_batch = []
            opp_batch = []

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
                mode = env_modes[i]
                l_side = env_learner_side[i]

                if mode == "heuristic" and side != l_side:
                    sk = env_style_keys[i]
                    if sk in TRAIN_STYLE_BOTS:
                        a, _ = style_bot_action_scores(st, sk)
                    elif sk == "heuristic_v2":
                        a, _ = heuristic_v2_action_scores(st)
                    else:
                        a, _ = heuristic_action_scores(st)
                    env.step(a)
                    continue

                vec, m, pids, psides = encode_actor_obs(st, observer=side, legal_mask=mask, max_len=HIST_LEN)
                opp_b = resolve_opp_bucket_idx(mode, env_style_keys[i])
                extra = vectorize_critic_extra(st, observer=side, opp_bucket_idx=opp_b)
                phi_cur = board_potential(st, side)
                item = (i, side, vec, m, pids, psides, extra, phi_cur)
                if mode == "league" and side != l_side:
                    opp_batch.append(item)
                else:
                    learner_batch.append(item)

            if learner_batch:
                use_cuda = device.type == "cuda"
                use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
                s_t = torch.from_numpy(np.stack([x[2] for x in learner_batch])).to(device, non_blocking=use_cuda)
                m_t = torch.from_numpy(np.stack([x[3] for x in learner_batch])).to(device, non_blocking=use_cuda).bool()
                h_t = torch.from_numpy(np.stack([x[4] for x in learner_batch]).astype(np.int64)).to(device, non_blocking=use_cuda)
                sd_t = torch.from_numpy(np.stack([x[5] for x in learner_batch]).astype(np.int64)).to(device, non_blocking=use_cuda)
                ex_t = torch.from_numpy(np.stack([x[6] for x in learner_batch])).to(device, non_blocking=use_cuda)

                with torch.inference_mode():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        out = policy(s_t, m_t, h_t, sd_t, critic_extra=ex_t)
                    beh_logits = _tempered_masked_logits(out.masked_logits.float(), m_t, rollout_temp)
                    dist = torch.distributions.Categorical(logits=beh_logits)
                    act_t = dist.sample()
                    logp_t = dist.log_prob(act_t)
                    if compute_ref_kl:
                        # Store full 224-action ref log-probs in fp16 (~44 MB / 100k steps) for EXACT analytical KL!
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            if isinstance(ref_policy, TwilightStruggleLLMPolicy):
                                ref_out = ref_policy(s_t, m_t, h_t, sd_t, policy_only=True)
                            else:
                                ref_out = ref_policy(s_t, m_t, h_t, sd_t)
                        ref_log_probs_t = F.log_softmax(ref_out.masked_logits.float(), dim=-1).clamp(-6e4, 0.0).to(torch.float16)
                    else:
                        ref_log_probs_t = None

                acts_np = act_t.cpu().numpy()
                logp_np = logp_t.cpu().numpy()
                rlogp_np = ref_log_probs_t.cpu().numpy() if ref_log_probs_t is not None else None
                vals_np = out.value.float().cpu().numpy()

                for k, (i, side, vec, m, pids, psides, extra, phi_cur) in enumerate(learner_batch):
                    a = int(acts_np[k])
                    assert m[a]
                    blunder_pen = compute_action_blunder_penalty(envs[i].state, a, side, cfg=reward_cfg)
                    trajs[i][side].append(
                        {
                            "state": vec,
                            "mask": m,
                            "h_ids": pids,
                            "h_sides": psides,
                            "action": a,
                            "logp": float(logp_np[k]),
                            "ref_logp": rlogp_np[k] if rlogp_np is not None else None,
                            "value": float(vals_np[k]),
                            "phi": float(phi_cur),
                            "blunder": float(blunder_pen),
                            "extra": extra,
                        }
                    )
                    envs[i].step(a)

            if opp_batch:
                acts, _, _ = batched_policy_step(
                    opp_model,
                    device,
                    [x[2] for x in opp_batch],
                    [x[3] for x in opp_batch],
                    [x[4] for x in opp_batch],
                    [x[5] for x in opp_batch],
                    greedy=False,
                    temperature=float(rollout_temp),
                )
                for k, item in enumerate(opp_batch):
                    envs[item[0]].step(int(acts[k]))

        gamma = float(gae_gamma) if gae_gamma is not None else float(reward_cfg.pbrs_gamma)
        lam = float(gae_lam)
        for i, env in enumerate(envs):
            st = env.state
            stats["games"] += 1
            if st.winner == Side.US:
                stats["us_wins"] += 1
            elif st.winner == Side.USSR:
                stats["ussr_wins"] += 1
            stats["total_turns"] += st.turn
            stats["total_space_us"] += int(st.space_race[Side.US])
            stats["total_space_ussr"] += int(st.space_race[Side.USSR])
            stats["total_milops_loss_us"] += int(st.milops_vp_lost[Side.US])
            stats["total_milops_loss_ussr"] += int(st.milops_vp_lost[Side.USSR])
            stats["reasons"][st.win_reason.name] += 1
            sr_key = classify_stop_reason(st)
            stats["stop_reasons"][sr_key] = stats["stop_reasons"].get(sr_key, 0) + 1
            if st.win_reason == WinReason.DEFCON_SUICIDE:
                stats["defcon_suicides"] += 1
                if sr_key == "DEFCON_FORCED":
                    stats["forced_trap_d1"] += 1
                else:
                    stats["unforced_d1"] += 1
            if st.win_reason == WinReason.HELD_SCORING_CARD:
                stats["held_scoring"] += 1

            mode = env_modes[i]
            opp_b = resolve_opp_bucket_idx(mode, env_style_keys[i])
            l_side = env_learner_side[i]
            sides_to_train = [Side.US, Side.USSR] if mode == "self" else [l_side]

            if mode == "heuristic" and l_side is not None:
                stats["vs_heuristic_games"] += 1
                sk = env_style_keys[i]
                if sk:
                    stats["vs_style_games"][sk] = stats["vs_style_games"].get(sk, 0) + 1
                if st.winner == l_side:
                    stats["vs_heuristic_wins"] += 1
                    if sk:
                        stats["vs_style_wins"][sk] = stats["vs_style_wins"].get(sk, 0) + 1
            elif mode == "league" and l_side is not None:
                stats["vs_league_games"] += 1
                if st.winner == l_side:
                    stats["vs_league_wins"] += 1

            for side in sides_to_train:
                if side is None:
                    continue
                t_list = trajs[i][side]
                if not t_list:
                    continue
                step_rewards = assign_player_trajectory_rewards(
                    potentials=[rec["phi"] for rec in t_list],
                    action_blunders=[rec["blunder"] for rec in t_list],
                    final_state=st,
                    player=side,
                    cfg=reward_cfg,
                    pbrs_anneal=pbrs_anneal,
                )
                T = len(t_list)
                advs = np.zeros(T, dtype=np.float32)
                rets = np.zeros(T, dtype=np.float32)
                gae = 0.0
                for t in reversed(range(T)):
                    v_cur = t_list[t]["value"]
                    v_next = 0.0 if t == T - 1 else t_list[t + 1]["value"]
                    delta = step_rewards[t] + gamma * v_next - v_cur
                    gae = delta + gamma * lam * gae
                    advs[t] = gae
                    rets[t] = gae + v_cur

                for t, rec in enumerate(t_list):
                    all_states.append(rec["state"])
                    all_masks.append(rec["mask"])
                    all_hids.append(rec["h_ids"])
                    all_hsides.append(rec["h_sides"])
                    all_actions.append(rec["action"])
                    all_old_logp.append(rec["logp"])
                    if compute_ref_kl:
                        all_ref_logp.append(rec["ref_logp"])
                    all_returns.append(rets[t])
                    all_advs.append(advs[t])
                    all_rewards.append(float(step_rewards[t]))
                    all_traj_dones.append(t == T - 1)
                    all_opp_buckets.append(opp_b)
                    all_extras.append(rec["extra"])
                    all_is_us.append(side == Side.US)

    batch = {
        "states": np.asarray(all_states, dtype=np.float32),
        "masks": np.asarray(all_masks, dtype=bool),
        "h_ids": np.asarray(all_hids, dtype=np.int64),
        "h_sides": np.asarray(all_hsides, dtype=np.int64),
        "actions": np.asarray(all_actions, dtype=np.int64),
        "old_logp": np.asarray(all_old_logp, dtype=np.float32),
        "ref_logp": np.asarray(all_ref_logp, dtype=np.float16) if compute_ref_kl else None,
        "returns": np.asarray(all_returns, dtype=np.float32),
        "advs": np.asarray(all_advs, dtype=np.float32),
        "rewards": np.asarray(all_rewards, dtype=np.float32),
        "traj_dones": np.asarray(all_traj_dones, dtype=bool),
        "opp_buckets": np.asarray(all_opp_buckets, dtype=np.int8),
        "extras": np.asarray(all_extras, dtype=np.float32),
        "is_us": np.asarray(all_is_us, dtype=bool),
    }
    return batch, stats


def _atomic_save_optim(
    optimizer: torch.optim.Optimizer,
    path: Path,
    total_games: int,
    param_names: Optional[List[str]] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".opt_", suffix=".tmp")
    os.close(fd)
    try:
        payload: Dict[str, Any] = {"optimizer": optimizer.state_dict(), "total_games": int(total_games)}
        if param_names is not None:
            payload["param_names"] = list(param_names)
        torch.save(payload, tmp_name)
        for attempt in range(8):
            try:
                os.replace(tmp_name, str(path))
                return
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.03)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


_NO_DECAY_TOKENS = ("embed", "norm", "bias", "policy_head", "country_ptr_out", "card_ptr_out")
_CRITIC_HEAD_TOKENS = ("critic_priv_proj", "critic_opp_in", "critic_opp_out", "value_head", "belief_head")


def split_actor_critic_param_groups(
    policy: torch.nn.Module,
    critic_lr_mult: float = 2.0,
    weight_decay: float = 1e-2,
) -> Tuple[List[Dict[str, Any]], List[str], List[torch.nn.Parameter], List[str]]:
    """Partition trainable parameters into up to 4 disjoint AdamW groups:
      - actor_decay      (lr_mult=1.0, weight_decay=1e-2)
      - actor_no_decay   (lr_mult=1.0, weight_decay=0.0)
      - critic_decay     (lr_mult=critic_lr_mult, weight_decay=1e-2)
      - critic_no_decay  (lr_mult=critic_lr_mult, weight_decay=0.0)
    Also returns `flat_param_names`, `flat_params`, and `legacy_2group_names` for warm `.optim` migration.
    """
    actor_decay: List[Tuple[str, torch.nn.Parameter]] = []
    actor_no_decay: List[Tuple[str, torch.nn.Parameter]] = []
    critic_decay: List[Tuple[str, torch.nn.Parameter]] = []
    critic_no_decay: List[Tuple[str, torch.nn.Parameter]] = []
    legacy_decay_names: List[str] = []
    legacy_no_decay_names: List[str] = []

    for pname, p in policy.named_parameters():
        if not p.requires_grad:
            continue
        plow = pname.lower()
        is_no_decay = p.ndim < 2 or any(tok in plow for tok in _NO_DECAY_TOKENS)
        is_critic = any(tok in plow for tok in _CRITIC_HEAD_TOKENS)
        if is_no_decay:
            legacy_no_decay_names.append(pname)
        else:
            legacy_decay_names.append(pname)
        if is_critic:
            (critic_no_decay if is_no_decay else critic_decay).append((pname, p))
        else:
            (actor_no_decay if is_no_decay else actor_decay).append((pname, p))

    raw_groups = [
        ("actor_decay", actor_decay, weight_decay, 1.0),
        ("actor_no_decay", actor_no_decay, 0.0, 1.0),
        ("critic_decay", critic_decay, weight_decay, float(critic_lr_mult)),
        ("critic_no_decay", critic_no_decay, 0.0, float(critic_lr_mult)),
    ]
    param_groups: List[Dict[str, Any]] = []
    flat_names: List[str] = []
    flat_params: List[torch.nn.Parameter] = []
    for g_name, items, wd, lrm in raw_groups:
        if not items:
            continue
        param_groups.append({
            "params": [p for _, p in items],
            "weight_decay": wd,
            "lr_mult": lrm,
            "group_name": g_name,
        })
        for nm, p in items:
            flat_names.append(nm)
            flat_params.append(p)
    legacy_names = legacy_decay_names + legacy_no_decay_names
    return param_groups, flat_names, flat_params, legacy_names


def compute_damped_periodic_lr(
    it_idx: int,
    total_iters: int,
    peak_lr: float,
    floor_lr: float,
    warmup_iters: int = 5,
    period_iters: int = 0,
    peak_decay: float = 0.73,
    floor_decay: float = 0.88,
    min_floor_lr: float = 6.0e-6,
) -> Tuple[float, int, int, int]:
    """Compute `(actor_lr, period_num_1based, iter_in_period_1based, period_len)`.

    - If `period_iters <= 0`: single-wave linear warmup + cosine decay across `total_iters`.
    - If `period_iters > 0`: Damped Multi-Period Cosine Annealing with per-period linear warmup:
        * Periods 1 & 2 run for `period_iters` (e.g. 120 iters = 61,440 games);
          Periods 3+ expand by 1.25x (e.g. 150 iters = 76,800 games) for deeper convergence.
        * Each period `p` (0-indexed) linearly warms up over `warmup_iters` from the previous
          crystallization floor (`floor_lr` on p=0, `floor_{p-1}` on p>=1) to `peak_p`
          (eliminating AdamW `exp_avg_sq` restart shock), then cosine-decays to `floor_p`.
    """
    it_clamped = max(1, int(it_idx))
    if period_iters <= 0:
        tot = max(1, int(total_iters))
        if warmup_iters > 0 and it_clamped <= warmup_iters:
            cur = peak_lr * (0.25 + 0.75 * (it_clamped / float(warmup_iters)))
            return float(cur), 1, it_clamped, tot
        rem = max(1, tot - warmup_iters)
        prog = min(1.0, max(0.0, (it_clamped - warmup_iters) / float(rem)))
        cos = 0.5 * (1.0 + float(np.cos(np.pi * prog)))
        return float(floor_lr + (peak_lr - floor_lr) * cos), 1, it_clamped, tot

    base_len = max(10, int(period_iters))
    late_len = max(base_len, int(round(base_len * 1.25)))
    rem_zero = it_clamped - 1
    p = 0
    while True:
        p_len = base_len if p < 2 else late_len
        if rem_zero < p_len:
            p_it = rem_zero + 1
            break
        rem_zero -= p_len
        p += 1

    eff_min_floor = min(float(floor_lr), float(min_floor_lr))
    floor_p = max(eff_min_floor, float(floor_lr) * (float(floor_decay) ** p))
    prev_floor = float(floor_lr) if p == 0 else max(eff_min_floor, float(floor_lr) * (float(floor_decay) ** (p - 1)))
    peak_p = max(floor_p * 1.8, float(peak_lr) * (float(peak_decay) ** p))

    w = min(max(0, int(warmup_iters)), max(1, p_len // 3))
    if w > 0 and p_it <= w:
        frac = p_it / float(w)
        cur = prev_floor + frac * (peak_p - prev_floor)
        return float(cur), p + 1, p_it, p_len

    decay_span = max(1, p_len - w)
    prog = min(1.0, max(0.0, (p_it - w) / float(decay_span)))
    cos = 0.5 * (1.0 + float(np.cos(np.pi * prog)))
    cur = floor_p + (peak_p - floor_p) * cos
    return float(cur), p + 1, p_it, p_len


def train_ppo(
    init_ckpt: str,
    iterations: int = 12,
    games_per_iter: int = 48,
    batch_envs: int = 48,
    minibatch_size: int = 128,
    grad_accum: int = 1,
    lr: float = 4.0e-5,
    lr_end: Optional[float] = None,
    warmup_iters: int = 2,
    lr_period_iters: int = 0,
    lr_iter_offset: int = 0,
    lr_peak_decay: float = 0.78,
    lr_floor_decay: float = 0.90,
    lr_min_floor: float = 1.0e-5,
    critic_lr_mult: float = 2.0,
    kl_coef: float = 0.0025,
    target_kl: float = 0.06,
    ent_coef: float = 0.0010,
    ent_coef_end: Optional[float] = None,
    ent_target: float = 0.45,
    clip_low: float = 0.20,
    clip_high: float = 0.28,
    rollout_temp: float = 1.00,
    rolling_kl: bool = True,
    heuristic_frac: float = 0.12,
    league_frac: float = 0.18,
    rollout_heur: str = "train_styles",
    eval_anchor: str = HELDOUT_STYLE_BOT,
    pbrs_start: float = 0.80,
    pbrs_end: float = 0.0,
    start_games: int = 0,
    eval_every: int = 2,
    eval_pairs: int = 15,
    out_path: str = "checkpoints/rl_champion.pt",
    latest_path: Optional[str] = None,
    optim_path: Optional[str] = None,
    milestone_elo_step: float = 75.0,
    milestone_min_games: int = 15_000,
    async_cpu_eval: bool = False,
    rollout_workers: int = 8,
    gae_gamma: float = 1.0,
    gae_lam: float = 0.994,
    on_progress: Optional[Callable[[int], None]] = None,
) -> str:
    device = resolve_device()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Cap main-process CPU OpenMP threads so GPU driver thread never contends with P-core rollout workers!
        torch.set_num_threads(min(4, max(1, (os.cpu_count() or 8) // 8)))
    league_dir = Path(out_path).parent / "league"
    league_dir.mkdir(parents=True, exist_ok=True)
    milestones_dir = Path(out_path).parent / "milestones"
    milestones_dir.mkdir(parents=True, exist_ok=True)
    exploiters_dir = Path(out_path).parent / "exploiters"
    exploiters_dir.mkdir(parents=True, exist_ok=True)
    g_accum = max(1, grad_accum)
    eff_mb = minibatch_size * g_accum
    final_lr = lr_end if lr_end is not None else (lr * 0.2)
    final_ent = ent_coef_end if ent_coef_end is not None else ent_coef
    self_frac = max(0.0, 1.0 - heuristic_frac - league_frac)

    learner_init = latest_path if (latest_path and Path(latest_path).exists()) else init_ckpt
    champ_init = out_path if Path(out_path).exists() else init_ckpt
    lr_sched_tag = (
        f"periodic({lr_period_iters}it,off={lr_iter_offset},w={warmup_iters},decay={lr_peak_decay:.2f},critic={critic_lr_mult:.1f}x)"
        if lr_period_iters > 0
        else f"cosine(w={warmup_iters},critic={critic_lr_mult:.1f}x)"
    )
    print(
        f"[League PPO] LearnerInit={learner_init} (Champ={champ_init}) | iters={iterations} | games/iter={games_per_iter} "
        f"(batch_envs={batch_envs}, workers={rollout_workers}) | mb={minibatch_size}x{g_accum}={eff_mb} | "
        f"mix=self:{self_frac:.0%}/league:{league_frac:.0%}/{rollout_heur}:{heuristic_frac:.0%} | "
        f"eval_anchor={eval_anchor} | lr={lr:.2e}->{final_lr:.2e}[{lr_sched_tag}] | "
        f"ent={ent_coef:.4f}->{final_ent:.4f}(hinge={ent_target:.2f}) | gae=({gae_gamma:.3f},{gae_lam:.3f}) | "
        f"kl={kl_coef:.4f} | clip=[{1.0-clip_low:.2f},{1.0+clip_high:.2f}] | "
        f"temp={rollout_temp:.2f} | target_kl={target_kl}"
    )
    policy, _ = TwilightStruggleLLMPolicy.load_checkpoint(learner_init, device=device)
    # Enforce true FP32 master weights on Full-RL & Full-FT HF models so AdamW never suffers bf16 ULP stagnation!
    if policy.model_meta.get("backbone_type") == "full_rl_qwen" or (
        policy.model_meta.get("backbone_type") == "hf" and not bool(policy.model_meta.get("use_lora", True))
    ):
        policy.float()
    use_bf16_opp = (device.type == "cuda") and torch.cuda.is_bf16_supported()
    infer_dtype = torch.bfloat16 if use_bf16_opp else torch.float32
    # Persistent Selective-BF16-Linear rollout shadow (0.0 bit-for-bit log_prob/value parity with FP32+autocast,
    # eliminates uncached inference_mode() FP32->BF16 weight casts across all ~1,500 rollout steps/iter!)
    actor_infer_policy = policy.create_rollout_shadow(device) if use_bf16_opp else policy

    ref_policy, _ = TwilightStruggleLLMPolicy.load_checkpoint(champ_init, device=device)
    ref_policy.to(dtype=infer_dtype).eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    # Separate champion model if rolling_kl=False so Arena gating ALWAYS tracks current champion
    if rolling_kl:
        champ_policy = ref_policy
    else:
        champ_policy, _ = TwilightStruggleLLMPolicy.load_checkpoint(champ_init, device=device)
        champ_policy.to(dtype=infer_dtype).eval()
        for p in champ_policy.parameters():
            p.requires_grad_(False)

    n_params_m = sum(p.numel() for p in policy.parameters()) / 1e6
    stage_label = f"League PPO ({n_params_m:.0f}M)"

    # Only seed out_path if it doesn't exist yet (never clobber a previously promoted champion!)
    if not Path(out_path).exists():
        policy.save_checkpoint(out_path, extra_info={"stage": "rl_league", "iteration": 0, "total_games": start_games})

    # Seed historical league pool sorted numerically by cumulative games + all permanent Hall-of-Fame milestones!
    def _snap_sort_key(p_str: str) -> int:
        m = re.search(r"_(\d+)g\.pt$", p_str)
        if m:
            return int(m.group(1))
        m2 = re.search(r"milestone_(\d+)k", p_str)
        return int(m2.group(1)) * 1000 if m2 else 0

    existing_snaps = sorted((str(p) for p in league_dir.glob("ppo_iter_*.pt")), key=_snap_sort_key)[-16:]
    existing_milestones = sorted((str(p) for p in milestones_dir.glob("*.pt")), key=_snap_sort_key)
    league_paths: List[str] = list(dict.fromkeys([init_ckpt] + existing_milestones + existing_snaps))
    rng = np.random.default_rng(2026 + start_games)

    param_groups, cur_param_names, trainable_params, legacy_2group_names = split_actor_critic_param_groups(
        policy, critic_lr_mult=critic_lr_mult, weight_decay=1e-2
    )
    use_fused = (
        device.type == "cuda"
        and len(trainable_params) > 0
        and all(p.is_cuda and p.dtype == torch.float32 for p in trainable_params)
    )
    optimizer = torch.optim.AdamW(param_groups, lr=lr, fused=use_fused)
    resumed_optim = False
    if optim_path and Path(optim_path).exists() and latest_path and Path(latest_path).exists():
        try:
            # Stage optimizer checkpoint strictly on CPU RAM (0 MB temporary GPU VRAM!) and remap by param name
            # so 2-group -> 4-group (2x Critic LR) migration preserves 100% of warm AdamW moments cleanly.
            opt_payload = torch.load(optim_path, map_location="cpu", weights_only=False)
            opt_sd = opt_payload["optimizer"]
            saved_names: List[str] = list(opt_payload.get("param_names") or [])
            saved_state = opt_sd.get("state") or {}
            if not saved_names:
                saved_names = legacy_2group_names
            name_to_old_idx = {nm: idx for idx, nm in enumerate(saved_names)}
            remapped_state: Dict[int, Dict[str, Any]] = {}
            for new_idx, (pname, p_cur) in enumerate(zip(cur_param_names, trainable_params)):
                old_idx = name_to_old_idx.get(pname, -1)
                st_p = saved_state.get(old_idx)
                if not isinstance(st_p, dict):
                    continue
                st_copy: Dict[str, Any] = {}
                shape_ok = True
                for buf_k, buf in st_p.items():
                    if not isinstance(buf, torch.Tensor):
                        st_copy[buf_k] = buf
                        continue
                    if buf_k in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                        if (
                            buf.ndim == 2
                            and p_cur.ndim == 2
                            and buf.shape[0] == p_cur.shape[0]
                            and buf.shape[1] < p_cur.shape[1]
                        ):
                            exp_buf = torch.zeros(p_cur.shape, dtype=buf.dtype, device="cpu")
                            exp_buf[:, : buf.shape[1]] = buf
                            buf = exp_buf
                        elif tuple(buf.shape) != tuple(p_cur.shape):
                            shape_ok = False
                            break
                    st_copy[buf_k] = buf
                if shape_ok and st_copy:
                    remapped_state[new_idx] = st_copy
            remapped_sd = {
                "state": remapped_state,
                "param_groups": [dict(g) for g in optimizer.state_dict()["param_groups"]],
            }
            optimizer.load_state_dict(remapped_sd)
            resumed_optim = len(remapped_state) > 0
            del opt_payload, opt_sd, saved_state, remapped_state, remapped_sd
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[League PPO] Starting fresh AdamW state (could not load {optim_path}: {exc})")
    if resumed_optim and lr_period_iters <= 0:
        # In single-wave mode, skip cold-start warmup dip; in periodic mode, keep gentle 5-iter ramp!
        warmup_iters = 0
    actor_m = sum(p.numel() for g in param_groups if float(g.get("lr_mult", 1.0)) == 1.0 for p in g["params"]) / 1e6
    critic_m = sum(p.numel() for g in param_groups if float(g.get("lr_mult", 1.0)) != 1.0 for p in g["params"]) / 1e6
    print(
        f"[League PPO] Master weights: {trainable_params[0].dtype} | AdamW fused={use_fused} "
        f"(actor+backbone={actor_m:.1f}M@1.0x, critic+belief={critic_m:.2f}M@{critic_lr_mult:.1f}x, "
        f"groups={len(param_groups)}, resumed_optim={resumed_optim}) | "
        f"AMP bf16={device.type == 'cuda' and torch.cuda.is_bf16_supported()}"
    )

    def _lr_info_for_iter(it_idx: int) -> Tuple[float, int, int, int]:
        eff_it = (int(lr_iter_offset) + int(it_idx)) if lr_period_iters > 0 else int(it_idx)
        return compute_damped_periodic_lr(
            it_idx=eff_it,
            total_iters=iterations,
            peak_lr=lr,
            floor_lr=final_lr,
            warmup_iters=warmup_iters,
            period_iters=lr_period_iters,
            peak_decay=lr_peak_decay,
            floor_decay=lr_floor_decay,
            min_floor_lr=lr_min_floor,
        )

    def _ent_for_iter(it_idx: int) -> float:
        prog = min(1.0, max(0.0, (it_idx - 1) / float(max(1, iterations - 1))))
        cos = 0.5 * (1.0 + np.cos(np.pi * prog))
        return float(final_ent + (ent_coef - final_ent) * cos)

    lb_cur = load_leaderboard()
    t_elos = (lb_cur.get("tournament") or {}).get("elos") or {}
    ckpts_cur = lb_cur.get("checkpoints") or {}
    global_elos = get_global_elo_map()
    default_anchor_elo = (
        HELDOUT_GM_ANCHOR_ELO
        if eval_anchor == HELDOUT_STYLE_BOT
        else ((HEURISTIC_ANCHOR_ELO + 120.0) if eval_anchor == "heuristic_v2" else HEURISTIC_ANCHOR_ELO)
    )
    a_entry = ckpts_cur.get(eval_anchor) or {}
    heur_anchor_elo = float(global_elos.get(eval_anchor, t_elos.get(eval_anchor, a_entry.get("elo", default_anchor_elo))))
    anchor_tag = "heldout_gm" if eval_anchor == HELDOUT_STYLE_BOT else ("heur_v2" if eval_anchor == "heuristic_v2" else "heur")

    # Track an IMMUTABLE match-ledger identity for the reigning Champion so weights never collide across promotions!
    out_norm = _normalize_key(out_path)
    out_entry = ckpts_cur.get(out_norm) or {}
    champ_source_key = out_entry.get("source_key") or (
        _normalize_key(init_ckpt)
        if _normalize_key(init_ckpt) != out_norm
        else f"champ@{int(out_entry.get('total_games') or start_games)}g"
    )

    def _get_top_milestone(exclude_source_key: Optional[str] = None) -> Tuple[Optional[str], float, int]:
        """Return (path, calibrated_elo, total_games) for the strongest permanent milestone on disk."""
        lb_now = load_leaderboard()
        g_e = get_global_elo_map()
        t_e = (lb_now.get("tournament") or {}).get("elos") or {}
        c_map = lb_now.get("checkpoints") or {}
        best_ms: Tuple[Optional[str], float, int] = (None, 0.0, 0)
        for mp in sorted(milestones_dir.glob("*.pt"), key=lambda x: _snap_sort_key(str(x))):
            rel = _normalize_key(str(mp))
            ent = c_map.get(rel) or next((v for k, v in c_map.items() if k.endswith("/" + mp.name)), {})
            ms_bt_key = ent.get("source_key") or rel
            if exclude_source_key and ms_bt_key == exclude_source_key:
                continue
            m_elo = float(g_e.get(ms_bt_key, g_e.get(rel, t_e.get(rel, ent.get("elo") or 0.0))))
            if m_elo <= 0.0:
                m_re = re.search(r"_elo(\d+)", mp.name)
                m_elo = float(m_re.group(1)) if m_re else heur_anchor_elo
            m_g = int(ent.get("total_games") or _snap_sort_key(mp.name))
            if m_elo > best_ms[1] or (m_elo == best_ms[1] and m_g > best_ms[2]):
                best_ms = (rel, m_elo, m_g)
        return best_ms

    eval_cache = {
        eval_anchor: LoadedAgent(eval_anchor, device=device),
        "__champ__": LoadedAgent("__champ__", device=device, model=champ_policy),
    }
    # Skip redundant GPU Init Eval if async_cpu_eval is enabled and Champion already has calibrated Global BT Elo!
    if async_cpu_eval and champ_source_key in global_elos and start_games > 0:
        champ_anchor_elo = float(global_elos[champ_source_key])
        _raw_h_wr = (
            out_entry.get("vs_heldout_wr")
            if eval_anchor == HELDOUT_STYLE_BOT
            else (out_entry.get("vs_heur_v2_wr") if eval_anchor == "heuristic_v2" else out_entry.get("vs_heur_v1_wr"))
        )
        if _raw_h_wr is None:
            _raw_h_wr = out_entry.get("vs_heur_wr")
        best_heur_wr = float(_raw_h_wr) if _raw_h_wr is not None else 50.0
        _raw_us_wr = (
            out_entry.get("vs_heldout_us")
            if eval_anchor == HELDOUT_STYLE_BOT
            else (out_entry.get("vs_v2_us") if eval_anchor == "heuristic_v2" else out_entry.get("vs_v1_us"))
        )
        if _raw_us_wr is None:
            _raw_us_wr = out_entry.get("vs_heur_us")
        best_us_wr = float(_raw_us_wr) if _raw_us_wr is not None else 35.0
        base_h = None
    else:
        # Run Init Eval against eval_anchor & merge into Global Joint Bradley-Terry graph (zero anchor drift!)
        base_h = run_arena("__champ__", eval_anchor, pairs=eval_pairs, greedy=False, temperature=1.0, base_seed=91000, loaded_cache=eval_cache, quiet=True)
        init_g = eval_pairs * 2
        g_after_init = record_match_results(
            [{
                "a": champ_source_key,
                "b": eval_anchor,
                "wins_a": (base_h["a_win_rate"] / 100.0) * init_g,
                "games": init_g,
                "match_id": f"init_{eval_anchor}_91000",
            }]
        )
        if eval_anchor in g_after_init:
            heur_anchor_elo = float(g_after_init[eval_anchor])
        champ_anchor_elo = float(
            g_after_init.get(
                champ_source_key,
                estimate_anchor_elo([(heur_anchor_elo, base_h["a_win_rate"], init_g)], init_elo=heur_anchor_elo),
            )
        )
        best_heur_wr = base_h["a_win_rate"]
        best_us_wr = base_h["a_win_rate_us"]
    best_elo = champ_anchor_elo
    cum_games = start_games
    top_ms_init = _get_top_milestone()
    champ_mtime = Path(out_path).stat().st_mtime if Path(out_path).exists() else 0.0
    async_eval_proc: Optional[subprocess.Popen] = None
    async_log_path = Path(out_path).parent / "async_gate.log"

    def _competitive_league_pool(cur_best_elo: float) -> List[str]:
        """Keep a STRICTLY STRONG, 9D-stylistically-diverse, deduplicated competitive league:
        Anchors Elo cutoffs to `ref_elo = max(cur_best_elo, max_on_disk_neural_elo)` so weak
        older checkpoints (where RL wins >56-65%) are retired immediately!
          - Reigning Champion (always included)
          - Competitive Milestones strictly within 20 Elo of `ref_elo`
          - Up to 2 Behavioral-Diversity Winners (9D Farthest-Point Sampling) strictly within 22 Elo of `ref_elo`
          - Style-specialists & up to 2 recent elite peers strictly within 18 Elo of `ref_elo`
        """
        lb_now = load_leaderboard()
        g_e = get_global_elo_map()
        c_map = lb_now.get("checkpoints") or {}
        pool: List[str] = []
        seen_bt: set = set()

        # Anchor strength bar to the TRUE highest neural Elo currently on disk (not just champ if a peer is higher!)
        ref_elo = float(cur_best_elo)
        for cand_p in [Path(out_path), *milestones_dir.glob("*.pt"), *league_dir.glob("ppo_iter_*.pt")]:
            if not cand_p.exists():
                continue
            rel_c = _normalize_key(str(cand_p))
            ent_c = c_map.get(rel_c) or {}
            bt_c = ent_c.get("source_key") or rel_c
            e_val = g_e.get(bt_c, g_e.get(rel_c, ent_c.get("elo")))
            if e_val is not None:
                ref_elo = max(ref_elo, float(e_val))

        def _add_unique(p_str: str) -> None:
            rel = _normalize_key(p_str)
            if not Path(rel).exists():
                return
            ent = c_map.get(rel) or {}
            bt_id = ent.get("source_key") or rel
            if bt_id in seen_bt:
                return
            seen_bt.add(bt_id)
            pool.append(rel)

        if Path(out_path).exists():
            _add_unique(out_path)

        # 1. Competitive permanent Milestones (strictly within 20 Elo of ref_elo & not beaten >56%!)
        for mp in sorted(milestones_dir.glob("*.pt"), key=lambda x: _snap_sort_key(str(x))):
            rel = _normalize_key(str(mp))
            ent = c_map.get(rel) or {}
            bt_id = ent.get("source_key") or rel
            m_elo = g_e.get(bt_id, g_e.get(rel, ent.get("elo")))
            if (
                m_elo is not None
                and float(m_elo) >= ref_elo - 20.0
                and opp_wr_ema.get(rel, 0.50) <= 0.56
            ):
                _add_unique(rel)

        # Gather strong candidate snapshots on disk (strictly within 22 Elo of ref_elo & not beaten >56%!)
        cand_snaps: List[Tuple[str, dict, float]] = []
        for sp_p in sorted(league_dir.glob("ppo_iter_*.pt"), key=lambda x: _snap_sort_key(str(x))):
            sp = _normalize_key(str(sp_p))
            if opp_wr_ema.get(sp, 0.50) > 0.56:
                continue
            ent = c_map.get(sp) or {}
            bt_id = ent.get("source_key") or sp
            if bt_id in seen_bt:
                continue
            s_elo = g_e.get(bt_id, g_e.get(sp, ent.get("elo")))
            if s_elo is not None and float(s_elo) >= ref_elo - 22.0:
                cand_snaps.append((sp, ent, float(s_elo)))

        # 2. Automatic 9D Behavioral-Diversity Winners FIRST: pin up to 2 most play-style-distinct
        # genuinely STRONG peers (within 22 Elo of ref_elo) via 9D Farthest-Point Sampling!
        seed_ents = [c_map[p] for p in pool if p in c_map]
        div_cands = [
            (sp, ent, s_elo)
            for sp, ent, s_elo in cand_snaps
            if (ent.get("source_key") or sp) not in seen_bt and s_elo >= ref_elo - 22.0
        ]
        for dk in select_diverse_winners(div_cands, seed_ents, max_extra=2):
            _add_unique(dk)

        # 3. Style-specialist snapshots strictly within 18 Elo of ref_elo
        strict_snaps = [(sp, ent, s_elo) for sp, ent, s_elo in cand_snaps if s_elo >= ref_elo - 18.0]
        for sb in TRAIN_STYLE_BOTS:
            best_spec = None
            for sp, ent, s_elo in strict_snaps:
                s_wr = (ent.get("vs_style_map") or {}).get(sb)
                if s_wr is None or float(s_wr) < 55.0:
                    continue
                cand = (float(s_wr), s_elo, sp)
                if best_spec is None or cand > best_spec:
                    best_spec = cand
            if best_spec is not None:
                _add_unique(best_spec[2])

        # 4. Up to 2 top-Elo recent snapshots strictly within 18 Elo of ref_elo
        comp_snaps = [sp for sp, _, s_elo in sorted(strict_snaps, key=lambda x: x[2], reverse=True)]
        for sp in comp_snaps[:2]:
            _add_unique(sp)

        # 5. AlphaStar-style Exploiters (auto-sunset once beaten >56%!)
        for ep in sorted(exploiters_dir.glob("*.pt"), key=lambda x: x.stat().st_mtime)[-2:]:
            ep_norm = _normalize_key(str(ep))
            if opp_wr_ema.get(ep_norm, 0.50) <= 0.56:
                _add_unique(str(ep))

        return pool or [_normalize_key(init_ckpt)]

    opp_wr_ema: Dict[str, float] = {}
    league_paths = _competitive_league_pool(best_elo)
    if base_h is not None:
        print(
            f"[League PPO Init Eval] vs_{anchor_tag}={base_h['a_win_rate']:.1f}% "
            f"(US {base_h['a_win_rate_us']:.0f}% / USSR {base_h['a_win_rate_ussr']:.0f}%, "
            f"turn={base_h['avg_turn']:.1f}, sp={base_h['avg_space_us']:.1f}/{base_h['avg_space_ussr']:.1f}, "
            f"milLost={base_h['avg_milops_loss_us']:.1f}/{base_h['avg_milops_loss_ussr']:.1f}, "
            f"selfD1={base_h['a_defcon_suicide_pct']:.1f}% [unforced={base_h['a_unforced_d1_pct']:.1f}%], "
            f"forcedD1={base_h['forced_opp_d1_pct']:.1f}%, HeldSC={base_h['a_held_scoring_pct']:.1f}%) "
            f"| Live Elo={champ_anchor_elo:.0f} ({eval_anchor}={heur_anchor_elo:.0f}"
            f"{f', TopMilestone={Path(top_ms_init[0]).stem}@{top_ms_init[1]:.0f}' if top_ms_init[0] else ''}) "
            f"| League pool={len(league_paths)} competitive | stops={base_h['stop_reasons']}"
        )
    else:
        print(
            f"[League PPO Init] Async CPU Eval ON (zero GPU gate stall!) | Calibrated Global BT Elo={champ_anchor_elo:.0f} "
            f"({eval_anchor}={heur_anchor_elo:.0f}"
            f"{f', TopMilestone={Path(top_ms_init[0]).stem}@{top_ms_init[1]:.0f}' if top_ms_init[0] else ''}) "
            f"| League pool={len(league_paths)} competitive"
        )
    update_active_run(
        "RUNNING", stage_label, 0, iterations,
        f"Games {cum_games:,} | Mix {self_frac:.0%} self / {league_frac:.0%} league ({len(league_paths)} pool) / "
        f"{heuristic_frac:.0%} {rollout_heur}{' | Async CPU Eval' if async_cpu_eval else ''} | Global Elo={champ_anchor_elo:.0f}",
    )
    if start_games == 0 and base_h is not None:
        register_checkpoint(
            init_ckpt, stage="SFT Warm-Start", round_num=0,
            vs_heur_wr=base_h["a_win_rate"], vs_heur_us=base_h["a_win_rate_us"], vs_heur_ussr=base_h["a_win_rate_ussr"],
            defcon1_pct=base_h["a_defcon_suicide_pct"], unforced_d1_pct=base_h["a_unforced_d1_pct"],
            trapped_d1_pct=base_h["a_trapped_d1_pct"], forced_d1_pct=base_h["forced_opp_d1_pct"],
            opp_d1_pct=base_h["opp_d1_pct"], held_sc_pct=base_h["a_held_scoring_pct"],
            avg_turn=base_h["avg_turn"], avg_space_us=base_h["avg_space_us"], avg_space_ussr=base_h["avg_space_ussr"],
            avg_milops_loss_us=base_h["avg_milops_loss_us"], avg_milops_loss_ussr=base_h["avg_milops_loss_ussr"],
            reasons=base_h["reasons"], stop_reasons=base_h["stop_reasons"],
            win_reasons=base_h["a_win_reasons"], loss_reasons=base_h["a_loss_reasons"],
            elo=champ_anchor_elo, total_games=0, eval_anchor=eval_anchor, promoted=False, record_history=True,
        )
        if Path(out_path).exists() and _normalize_key(out_path) != _normalize_key(init_ckpt):
            register_checkpoint(
                out_path, stage=stage_label, round_num=0,
                vs_heur_wr=base_h["a_win_rate"], vs_heur_us=base_h["a_win_rate_us"], vs_heur_ussr=base_h["a_win_rate_ussr"],
                defcon1_pct=base_h["a_defcon_suicide_pct"], unforced_d1_pct=base_h["a_unforced_d1_pct"],
                trapped_d1_pct=base_h["a_trapped_d1_pct"], forced_d1_pct=base_h["forced_opp_d1_pct"],
                opp_d1_pct=base_h["opp_d1_pct"], held_sc_pct=base_h["a_held_scoring_pct"],
                avg_turn=base_h["avg_turn"], avg_space_us=base_h["avg_space_us"], avg_space_ussr=base_h["avg_space_ussr"],
                avg_milops_loss_us=base_h["avg_milops_loss_us"], avg_milops_loss_ussr=base_h["avg_milops_loss_ussr"],
                reasons=base_h["reasons"], stop_reasons=base_h["stop_reasons"],
                win_reasons=base_h["a_win_reasons"], loss_reasons=base_h["a_loss_reasons"],
                elo=champ_anchor_elo, total_games=0, eval_anchor=eval_anchor,
                source_key=champ_source_key, promoted=False, record_history=False,
            )
    elif Path(out_path).exists() and base_h is not None:
        # Populate Space Race, MilOps VP Lost, Forced/Unforced DEFCON-1 & 8-key Stop Reasons on current Champion card!
        register_checkpoint(
            out_path, stage=stage_label, round_num=0,
            vs_heur_wr=base_h["a_win_rate"], vs_heur_us=base_h["a_win_rate_us"], vs_heur_ussr=base_h["a_win_rate_ussr"],
            unforced_d1_pct=base_h["a_unforced_d1_pct"], trapped_d1_pct=base_h["a_trapped_d1_pct"],
            forced_d1_pct=base_h["forced_opp_d1_pct"], opp_d1_pct=base_h["opp_d1_pct"],
            avg_space_us=base_h["avg_space_us"], avg_space_ussr=base_h["avg_space_ussr"],
            avg_milops_loss_us=base_h["avg_milops_loss_us"], avg_milops_loss_ussr=base_h["avg_milops_loss_ussr"],
            reasons=base_h["reasons"], stop_reasons=base_h["stop_reasons"],
            win_reasons=base_h["a_win_reasons"], loss_reasons=base_h["a_loss_reasons"],
            eval_anchor=eval_anchor, source_key=champ_source_key, record_history=False,
        )

    rollout_pool: Optional[PingPongRolloutPool] = None
    eff_workers = max(0, int(rollout_workers))
    use_ref_kl = kl_coef > 0.0
    if eff_workers >= 2 and games_per_iter >= 16:
        w_even = (eff_workers // 2) * 2
        per_w = max(16, (min(batch_envs, games_per_iter) + w_even - 1) // w_even)
        rollout_pool = PingPongRolloutPool(num_workers=w_even, max_envs_per_worker=per_w)
        print(f"[League PPO] Ping-Pong Rollout Pool ON: {w_even} CPU workers (2 groups x {w_even//2}, up to {per_w} envs/worker)")

    def _pbrs_for_iter(it_idx: int) -> float:
        fr = (it_idx - 1) / max(1, iterations - 1) if iterations > 1 else 1.0
        return pbrs_start + fr * (pbrs_end - pbrs_start)

    # Seed per-style PFSP win-rate EMA from Champion's existing style scores so RL immediately focuses on toughest styles!
    _init_smap = out_entry.get("vs_style_map") or {}
    style_wr_ema: Dict[str, float] = {
        sb: (float(_init_smap[sb]) / 100.0 if sb in _init_smap else (0.45 if sb in ("style_defcon", "style_sankt") else 0.50))
        for sb in TRAIN_STYLE_BOTS
    }

    def _pick_opp_path() -> Optional[str]:
        """Prioritized Fictitious Self-Play (PFSP): weight harder peers by (1 - wr)^2
        and fast auto-sunset any peer beaten >56% live in rollouts!
        """
        nonlocal league_paths
        league_paths = [p for p in league_paths if Path(p).exists()] or [init_ckpt]
        if league_frac <= 0.0:
            return None
        if len(league_paths) == 1:
            return str(league_paths[0])
        cands = [
            p for p in league_paths
            if opp_wr_ema.get(p, 0.5) <= 0.56
        ]
        if not cands:
            # All peers beaten >56%: focus strictly on the single toughest peer!
            cands = [min(league_paths, key=lambda p: opp_wr_ema.get(p, 0.5))]
        weights = np.array(
            [max(0.04, 1.0 - opp_wr_ema.get(p, 0.5)) ** 2 for p in cands],
            dtype=np.float64,
        )
        probs = weights / weights.sum()
        return str(cands[int(rng.choice(len(cands), p=probs))])

    def _adaptive_heur_frac(champ_entry: Dict[str, Any]) -> float:
        """Auto-scale heuristic share down once Champion beats all v4 train styles AND heldout_gm comfortably."""
        base_h = float(heuristic_frac)
        if base_h <= 0.05:
            return base_h
        ho = champ_entry.get("vs_heldout_wr")
        smap = champ_entry.get("vs_style_map") or {}
        if ho is None or len(smap) < len(TRAIN_STYLE_BOTS):
            return base_h
        min_st = min(float(smap[sb]) for sb in TRAIN_STYLE_BOTS if sb in smap) if all(sb in smap for sb in TRAIN_STYLE_BOTS) else 0.0
        if float(ho) >= 58.0 and min_st >= 55.0:
            return 0.05
        if float(ho) >= 50.0 and min_st >= 50.0:
            return min(base_h, 0.15)
        return base_h

    cur_heur_frac = _adaptive_heur_frac((load_leaderboard().get("checkpoints") or {}).get(out_norm) or {})
    ema_h_wr: Optional[float] = None
    cached_opp_path: Optional[str] = None
    cached_opp_model: Optional[TwilightStruggleLLMPolicy] = None
    rollout_reward_cfg = RewardConfig(pbrs_gamma=float(gae_gamma))
    try:
        for it in range(1, iterations + 1):
            # Hot-sync Champion weights & league pool whenever background Async CPU Gate promotes or completes!
            if async_cpu_eval and Path(out_path).exists():
                cur_mt = Path(out_path).stat().st_mtime
                if cur_mt > champ_mtime + 1e-3:
                    champ_mtime = cur_mt
                    try:
                        new_champ, _ = TwilightStruggleLLMPolicy.load_checkpoint(out_path, device=device)
                        new_champ.to(dtype=infer_dtype)
                        champ_policy.load_state_dict(new_champ.state_dict())
                        champ_policy.eval()
                        del new_champ
                        lb_sync = load_leaderboard()
                        c_sync = (lb_sync.get("checkpoints") or {}).get(out_norm) or {}
                        if c_sync.get("elo") is not None:
                            best_elo = float(c_sync["elo"])
                            champ_anchor_elo = best_elo
                        if c_sync.get("source_key"):
                            champ_source_key = str(c_sync["source_key"])
                        opp_wr_ema.pop(out_norm, None)
                        if async_eval_proc is not None and async_eval_proc.poll() is not None:
                            async_eval_proc = None
                        league_paths = _competitive_league_pool(best_elo)
                        new_hf = _adaptive_heur_frac(c_sync)
                        if abs(new_hf - cur_heur_frac) > 1e-6:
                            print(f"  [Auto-Curriculum] Champion vs heldout={c_sync.get('vs_heldout_wr')}% & styles={c_sync.get('vs_style_map')} -> heur_frac {cur_heur_frac:.0%} -> {new_hf:.0%}")
                            cur_heur_frac = new_hf
                        print(f"  [Async Sync] Hot-reloaded promoted Champion ({champ_source_key}, Elo={best_elo:.0f}, pool={len(league_paths)}, heur={cur_heur_frac:.0%})")
                    except Exception as exc:
                        print(f"  [Async Sync Warn] Deferred champion reload: {exc}")
                elif async_eval_proc is not None and async_eval_proc.poll() is not None:
                    # Non-promoting gate finished: refresh league_paths so newly rated strong peers enter immediately!
                    async_eval_proc = None
                    lb_sync = load_leaderboard()
                    c_sync = (lb_sync.get("checkpoints") or {}).get(out_norm) or {}
                    if c_sync.get("elo") is not None:
                        best_elo = float(c_sync["elo"])
                        champ_anchor_elo = best_elo
                    league_paths = _competitive_league_pool(best_elo)
                    new_hf = _adaptive_heur_frac(c_sync)
                    if abs(new_hf - cur_heur_frac) > 1e-6:
                        print(f"  [Auto-Curriculum] Champion vs heldout={c_sync.get('vs_heldout_wr')}% & styles={c_sync.get('vs_style_map')} -> heur_frac {cur_heur_frac:.0%} -> {new_hf:.0%}")
                        cur_heur_frac = new_hf

            t0 = time.time()
            cur_lr, cur_p_num, cur_p_it, cur_p_len = _lr_info_for_iter(it)
            cur_ent_coef = _ent_for_iter(it)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0))

            pbrs_anneal = _pbrs_for_iter(it)
            opp_path = _pick_opp_path()
            if opp_path is None:
                league_opp = champ_policy
                opp_label = "none"
            elif Path(opp_path).resolve() == Path(out_path).resolve():
                league_opp = champ_policy
                opp_label = Path(opp_path).stem
            elif cached_opp_path == opp_path and cached_opp_model is not None:
                league_opp = cached_opp_model
                opp_label = Path(opp_path).stem
            else:
                try:
                    loaded_opp, _ = TwilightStruggleLLMPolicy.load_checkpoint(opp_path, device=device)
                    loaded_opp.to(dtype=infer_dtype).eval()
                    for p in loaded_opp.parameters():
                        p.requires_grad_(False)
                    cached_opp_model = loaded_opp
                    cached_opp_path = opp_path
                    league_opp = loaded_opp
                    opp_label = Path(opp_path).stem
                except (FileNotFoundError, OSError):
                    # Handle concurrent async pruning gracefully without crashing the campaign!
                    opp_path = out_norm
                    league_opp = champ_policy
                    opp_label = Path(out_path).stem

            cur_style_weights = (
                {sb: max(0.08, 1.0 - style_wr_ema.get(sb, 0.50)) ** 2 for sb in TRAIN_STYLE_BOTS}
                if rollout_heur == "train_styles"
                else None
            )
            batch, stats = collect_league_rollouts(
                policy=actor_infer_policy,
                ref_policy=ref_policy,
                league_opp_policy=league_opp,
                device=device,
                num_games=games_per_iter,
                batch_envs=min(batch_envs, games_per_iter),
                pbrs_anneal=pbrs_anneal,
                rollout_temp=rollout_temp,
                heuristic_frac=cur_heur_frac,
                league_frac=league_frac,
                rollout_heur=rollout_heur,
                compute_ref_kl=use_ref_kl,
                reward_cfg=rollout_reward_cfg,
                seed_offset=1_000_000 + cum_games,
                rollout_pool=rollout_pool,
                gae_gamma=gae_gamma,
                gae_lam=gae_lam,
                style_weights=cur_style_weights,
                preserve_order=False,
            )
            cum_games += stats["games"]
            t_roll = time.time() - t0
            if stats["vs_heuristic_games"] > 0:
                iter_h_wr = 100.0 * stats["vs_heuristic_wins"] / stats["vs_heuristic_games"]
                ema_h_wr = iter_h_wr if ema_h_wr is None else (0.7 * ema_h_wr + 0.3 * iter_h_wr)

            # Per-(side, opponent_bucket) advantage normalization with side-std floor:
            # Centers each opponent cell to remove bimodal return shifts while clamping std >= 0.5*side_std
            # so extreme 0%-WR / 100%-WR cells never amplify critic noise or single outliers by 5-8x!
            advs = batch["advs"].copy()
            is_us = batch["is_us"]
            opp_buckets = batch.get("opp_buckets")
            for side_mask in (is_us, ~is_us):
                if side_mask.sum() <= 1:
                    continue
                side_std = float(advs[side_mask].std())
                std_floor = max(1e-8, 0.5 * side_std)
                if opp_buckets is not None:
                    unhandled = side_mask.copy()
                    for b_id in range(OPP_MODE_DIM):
                        cell = side_mask & (opp_buckets == b_id)
                        if cell.sum() >= 64:
                            c_adv = advs[cell]
                            advs[cell] = (c_adv - c_adv.mean()) / (max(float(c_adv.std()), std_floor) + 1e-8)
                            unhandled &= ~cell
                    if unhandled.sum() > 1:
                        u_adv = advs[unhandled]
                        advs[unhandled] = (u_adv - u_adv.mean()) / (max(float(u_adv.std()), std_floor) + 1e-8)
                else:
                    s_adv = advs[side_mask]
                    advs[side_mask] = (s_adv - s_adv.mean()) / (side_std + 1e-8)

            n = len(batch["actions"])
            # Keep large ~2.5 GB observation tensors in CPU RAM & stream microbatches cleanly to GPU
            s_all = torch.from_numpy(batch["states"])
            m_all = torch.from_numpy(batch["masks"]).bool()
            h_all = torch.from_numpy(batch["h_ids"])
            sd_all = torch.from_numpy(batch["h_sides"])
            a_all = torch.from_numpy(batch["actions"])
            old_lp_all = torch.from_numpy(batch["old_logp"])
            ref_lp_all = torch.from_numpy(batch["ref_logp"]) if (use_ref_kl and batch["ref_logp"] is not None) else None
            ret_all = torch.from_numpy(batch["returns"])
            adv_all = torch.from_numpy(advs)
            ex_all = torch.from_numpy(batch["extras"])
            del batch

            policy.train()
            early_stopped = False
            use_cuda = device.type == "cuda"
            if use_cuda:
                # Defragment rollout inference cache blocks before autograd forward/backward begins!
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)

            # Single strictly on-policy pass partitioned into `eff_mb`-sized macro-batches.
            # Any trailing `< 0.5 * eff_mb` remainder is folded into the final macro-batch so
            # 100.0% of collected rollout steps are trained on (ZERO steps ever discarded!).
            mb_size = max(16, int(minibatch_size))
            perm = torch.randperm(n)
            macro_groups: List[torch.Tensor] = [
                perm[g_s : min(n, g_s + eff_mb)]
                for g_s in range(0, n, eff_mb)
                if (min(n, g_s + eff_mb) - g_s) >= 8
            ]
            if len(macro_groups) >= 2 and len(macro_groups[-1]) < 0.5 * eff_mb:
                macro_groups[-2] = torch.cat([macro_groups[-2], macro_groups[-1]], dim=0)
                macro_groups.pop()

            # 2-slot pinned H2D staging ring buffer (~18 MB total) + dedicated DMA stream on CUDA
            pin_cap = mb_size + 16
            h2d_stream = torch.cuda.Stream(device=device) if use_cuda else None
            pin_slots: List[Dict[str, Optional[torch.Tensor]]] = []
            if use_cuda:
                for _ in range(2):
                    pin_slots.append({
                        "s": torch.empty((pin_cap, s_all.shape[1]), dtype=s_all.dtype, pin_memory=True),
                        "m": torch.empty((pin_cap, m_all.shape[1]), dtype=m_all.dtype, pin_memory=True),
                        "h": torch.empty((pin_cap, h_all.shape[1]), dtype=h_all.dtype, pin_memory=True),
                        "sd": torch.empty((pin_cap, sd_all.shape[1]), dtype=sd_all.dtype, pin_memory=True),
                        "a": torch.empty((pin_cap,), dtype=a_all.dtype, pin_memory=True),
                        "lp": torch.empty((pin_cap,), dtype=old_lp_all.dtype, pin_memory=True),
                        "ret": torch.empty((pin_cap,), dtype=ret_all.dtype, pin_memory=True),
                        "adv": torch.empty((pin_cap,), dtype=adv_all.dtype, pin_memory=True),
                        "ex": torch.empty((pin_cap, ex_all.shape[1]), dtype=ex_all.dtype, pin_memory=True),
                        "ref": (
                            torch.empty((pin_cap, ref_lp_all.shape[1]), dtype=ref_lp_all.dtype, pin_memory=True)
                            if ref_lp_all is not None
                            else None
                        ),
                    })

            def _stage_microbatch(idx_cpu: torch.Tensor, slot_id: int) -> Tuple[Any, ...]:
                k_len = len(idx_cpu)
                if not use_cuda or h2d_stream is None:
                    return (
                        s_all[idx_cpu], m_all[idx_cpu], h_all[idx_cpu], sd_all[idx_cpu],
                        a_all[idx_cpu], old_lp_all[idx_cpu],
                        ret_all[idx_cpu], adv_all[idx_cpu], ex_all[idx_cpu],
                        ref_lp_all[idx_cpu] if ref_lp_all is not None else None,
                    )
                h2d_stream.synchronize()
                ps = pin_slots[slot_id]
                assert (
                    ps["s"] is not None and ps["m"] is not None and ps["h"] is not None
                    and ps["sd"] is not None and ps["a"] is not None and ps["lp"] is not None
                    and ps["ret"] is not None and ps["adv"] is not None and ps["ex"] is not None
                )
                torch.index_select(s_all, 0, idx_cpu, out=ps["s"][:k_len])
                torch.index_select(m_all, 0, idx_cpu, out=ps["m"][:k_len])
                torch.index_select(h_all, 0, idx_cpu, out=ps["h"][:k_len])
                torch.index_select(sd_all, 0, idx_cpu, out=ps["sd"][:k_len])
                torch.index_select(a_all, 0, idx_cpu, out=ps["a"][:k_len])
                torch.index_select(old_lp_all, 0, idx_cpu, out=ps["lp"][:k_len])
                torch.index_select(ret_all, 0, idx_cpu, out=ps["ret"][:k_len])
                torch.index_select(adv_all, 0, idx_cpu, out=ps["adv"][:k_len])
                torch.index_select(ex_all, 0, idx_cpu, out=ps["ex"][:k_len])
                if ref_lp_all is not None and ps["ref"] is not None:
                    torch.index_select(ref_lp_all, 0, idx_cpu, out=ps["ref"][:k_len])
                with torch.cuda.stream(h2d_stream):
                    g_s = ps["s"][:k_len].to(device, non_blocking=True)
                    g_m = ps["m"][:k_len].to(device, non_blocking=True)
                    g_h = ps["h"][:k_len].to(device, non_blocking=True)
                    g_sd = ps["sd"][:k_len].to(device, non_blocking=True)
                    g_a = ps["a"][:k_len].to(device, non_blocking=True)
                    g_lp = ps["lp"][:k_len].to(device, non_blocking=True)
                    g_ret = ps["ret"][:k_len].to(device, non_blocking=True)
                    g_adv = ps["adv"][:k_len].to(device, non_blocking=True)
                    g_ex = ps["ex"][:k_len].to(device, non_blocking=True)
                    g_ref = (
                        ps["ref"][:k_len].to(device, non_blocking=True)
                        if (ref_lp_all is not None and ps["ref"] is not None)
                        else None
                    )
                return g_s, g_m, g_h, g_sd, g_a, g_lp, g_ret, g_adv, g_ex, g_ref

            vf_sum = torch.zeros((), device=device)
            kl_sum = torch.zeros((), device=device)
            skl_sum = torch.zeros((), device=device)
            ent_sum = torch.zeros((), device=device)
            clip_sum = torch.zeros((), device=device)
            total_samples = 0
            ep_kls: List[float] = []

            for macro_idx in macro_groups:
                sub_slices: List[torch.Tensor] = []
                for sub_s in range(0, len(macro_idx), mb_size):
                    chunk = macro_idx[sub_s : min(len(macro_idx), sub_s + mb_size)]
                    if len(chunk) < 8 and sub_slices:
                        sub_slices[-1] = torch.cat([sub_slices[-1], chunk], dim=0)
                    elif len(chunk) >= 8:
                        sub_slices.append(chunk)
                actual_group_samples = float(sum(len(ch) for ch in sub_slices))
                if actual_group_samples < 8:
                    continue

                optimizer.zero_grad(set_to_none=True)
                group_skl = torch.zeros((), device=device)
                group_counted = 0

                staged_next = _stage_microbatch(sub_slices[0], 0)
                for mb_i, idx in enumerate(sub_slices):
                    mb_n = len(idx)
                    s_t, m_t, h_t, sd_t, a_t, old_lp, ret_t, adv_t, ex_t, ref_t = staged_next
                    if use_cuda and h2d_stream is not None:
                        cur_stream = torch.cuda.current_stream(device)
                        cur_stream.wait_stream(h2d_stream)
                        for _ten in (s_t, m_t, h_t, sd_t, a_t, old_lp, ret_t, adv_t, ex_t, ref_t):
                            if _ten is not None:
                                _ten.record_stream(cur_stream)
                    # Prefetch microbatch mb_i + 1 asynchronously into alternate pinned slot while GPU computes!
                    if mb_i + 1 < len(sub_slices):
                        staged_next = _stage_microbatch(sub_slices[mb_i + 1], (mb_i + 1) & 1)
                    else:
                        staged_next = ()

                    out = policy(s_t, m_t, h_t, sd_t, critic_extra=ex_t)
                    beh_logits = _tempered_masked_logits(out.masked_logits, m_t, rollout_temp)
                    beh_dist = torch.distributions.Categorical(logits=beh_logits)
                    new_lp = beh_dist.log_prob(a_t)

                    log_probs_t1 = F.log_softmax(out.masked_logits, dim=-1)
                    probs_t1 = torch.where(m_t, log_probs_t1.exp(), torch.zeros_like(log_probs_t1))
                    raw_ent_vec = -(torch.where(m_t, probs_t1 * log_probs_t1, torch.zeros_like(probs_t1)).sum(dim=-1))
                    max_ent_vec = torch.log(m_t.sum(dim=-1).clamp_min(2).float())
                    state_cap = torch.clamp(0.35 * max_ent_vec, max=ent_target)
                    hinged_entropy = torch.minimum(raw_ent_vec, state_cap).mean()
                    entropy = raw_ent_vec.mean()
                    if ref_t is not None:
                        ref_lp_vec = ref_t.float()
                        ref_kl = (
                            torch.where(m_t, probs_t1 * (log_probs_t1 - ref_lp_vec), torch.zeros_like(probs_t1))
                            .sum(dim=-1)
                            .clamp_min(0.0)
                            .mean()
                        )
                    else:
                        ref_kl = torch.zeros((), device=device)

                    log_ratio = torch.clamp(new_lp - old_lp, -20.0, 20.0)
                    ratio = torch.exp(log_ratio)
                    lo_c, hi_c = 1.0 - clip_low, 1.0 + clip_high
                    surr1 = ratio * adv_t
                    surr2 = torch.clamp(ratio, lo_c, hi_c) * adv_t
                    pg_loss = -torch.min(surr1, surr2).mean()
                    clip_frac = (((adv_t > 0.0) & (ratio > hi_c)) | ((adv_t < 0.0) & (ratio < lo_c))).float().mean()

                    vf_loss = F.mse_loss(out.value, ret_t)
                    unseen_cards = (
                        s_t[:, SCHEMA.cards_slice].view(mb_n, NUM_CARDS, CARD_FEAT_DIM)[:, :, 5] > 0.5
                    ).float()
                    b_elem = F.binary_cross_entropy_with_logits(
                        out.opp_hand_logits, ex_t[:, :NUM_CARDS], reduction="none"
                    )
                    b_loss = (b_elem * unseen_cards).sum() / unseen_cards.sum().clamp_min(1.0)
                    step_kl = ((ratio - 1.0) - log_ratio).mean()

                    loss = pg_loss + 0.5 * vf_loss + 0.1 * b_loss + kl_coef * ref_kl - cur_ent_coef * hinged_entropy
                    (loss * (mb_n / actual_group_samples)).backward()

                    vf_sum += vf_loss.detach() * mb_n
                    kl_sum += ref_kl.detach() * mb_n
                    skl_det = step_kl.detach()
                    skl_sum += skl_det * mb_n
                    group_skl += skl_det * mb_n
                    ent_sum += entropy.detach() * mb_n
                    clip_sum += clip_frac.detach() * mb_n
                    total_samples += mb_n
                    group_counted += mb_n

                    # Free microbatch tensors BEFORE launching the next microbatch forward pass!
                    del (
                        s_t, m_t, h_t, sd_t, a_t, old_lp, ret_t, adv_t, ex_t, ref_t,
                        out, beh_logits, beh_dist, new_lp, log_probs_t1, probs_t1,
                        raw_ent_vec, max_ent_vec, state_cap, hinged_entropy, entropy,
                        ref_kl, log_ratio, ratio, surr1, surr2, pg_loss, clip_frac,
                        vf_loss, unseen_cards, b_elem, b_loss, step_kl, loss,
                    )

                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()

                if target_kl > 0.0:
                    ep_kls.append(float((group_skl / max(1.0, float(group_counted))).item()))
                    win = min(len(ep_kls), 4)
                    if win >= 2 and float(np.mean(ep_kls[-win:])) > target_kl:
                        early_stopped = True
                        break

            if actor_infer_policy is not policy:
                actor_infer_policy.sync_rollout_shadow_from(policy)

            peak_vram_str = ""
            if use_cuda:
                alloc_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                res_gb = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
                peak_vram_str = f" vram={alloc_gb:.1f}/{res_gb:.1f}G"
            # Free ~2.5 GB CPU rollout tensors immediately before checkpoint IO & next rollout!
            del (
                s_all, m_all, h_all, sd_all, a_all, old_lp_all, ref_lp_all,
                ret_all, adv_all, ex_all, perm, macro_groups, pin_slots,
            )

            # Persist atomic learner + optimizer state every iteration BEFORE advancing campaign_state
            # so crash/restart NEVER loses completed iterations or desyncs total_games from latest weights!
            if latest_path:
                policy.save_checkpoint(
                    latest_path,
                    extra_info={"stage": "rl_latest", "iteration": it, "total_games": cum_games},
                )
            if optim_path:
                try:
                    _atomic_save_optim(optimizer, Path(optim_path), cum_games, param_names=cur_param_names)
                except Exception as exc:
                    print(f"  [Warn] Failed to persist optimizer state: {exc}")
            if on_progress is not None:
                on_progress(cum_games)

            h_wr = (100.0 * stats["vs_heuristic_wins"] / stats["vs_heuristic_games"]) if stats["vs_heuristic_games"] > 0 else None
            lg_wr = (100.0 * stats["vs_league_wins"] / stats["vs_league_games"]) if stats["vs_league_games"] > 0 else None
            style_wrs_iter: Dict[str, int] = {}
            for sb, sg in (stats.get("vs_style_games") or {}).items():
                if sg > 0:
                    sw = int((stats.get("vs_style_wins") or {}).get(sb, 0))
                    sw_f = sw / float(sg)
                    style_wrs_iter[sb.replace("style_", "")] = int(round(100.0 * sw_f))
                    if sb in style_wr_ema:
                        style_wr_ema[sb] = 0.5 * style_wr_ema[sb] + 0.5 * sw_f
            if opp_path is not None and lg_wr is not None:
                wr_f = float(lg_wr) / 100.0
                prev_ema = opp_wr_ema.get(opp_path)
                opp_wr_ema[opp_path] = wr_f if prev_ema is None else (0.35 * prev_ema + 0.65 * wr_f)
                if opp_wr_ema[opp_path] > 0.56 and len(league_paths) > 1:
                    league_paths = _competitive_league_pool(best_elo)
            h_wr_txt = f"{h_wr:.0f}%" if h_wr is not None else "OFF"
            lg_wr_txt = f"{lg_wr:.0f}%" if lg_wr is not None else "OFF"
            styles_log = f" by_style={style_wrs_iter}" if style_wrs_iter else ""
            roll_us_wr = 100.0 * stats["us_wins"] / max(1, stats["games"])
            roll_ussr_wr = 100.0 * stats["ussr_wins"] / max(1, stats["games"])
            defcon_pct = 100.0 * stats["defcon_suicides"] / max(1, stats["games"])
            unforced_d1_pct = 100.0 * stats["unforced_d1"] / max(1, stats["games"])
            forced_d1_pct = 100.0 * stats["forced_trap_d1"] / max(1, stats["games"])
            held_pct = 100.0 * stats["held_scoring"] / max(1, stats["games"])
            avg_turn = stats["total_turns"] / max(1, stats["games"])
            avg_space_us = stats["total_space_us"] / max(1, stats["games"])
            avg_space_ussr = stats["total_space_ussr"] / max(1, stats["games"])
            avg_milops_us = stats["total_milops_loss_us"] / max(1, stats["games"])
            avg_milops_ussr = stats["total_milops_loss_ussr"] / max(1, stats["games"])
            roll_reasons = dict(stats["reasons"])
            roll_stop_reasons = dict(stats["stop_reasons"])
            denom = float(max(1, total_samples))
            mean_vf = float((vf_sum / denom).item())
            mean_kl = float((kl_sum / denom).item())
            mean_step_kl = float((skl_sum / denom).item())
            chart_kl = mean_kl if use_ref_kl else mean_step_kl
            mean_ent = float((ent_sum / denom).item())
            mean_clip = 100.0 * float((clip_sum / denom).item())
            cur_self_frac = max(0.0, 1.0 - cur_heur_frac - league_frac)
            lr_log = (
                f"lr={cur_lr:.2e}(c={cur_lr*critic_lr_mult:.2e},P{cur_p_num}:{cur_p_it}/{cur_p_len})"
                if lr_period_iters > 0
                else f"lr={cur_lr:.1e}"
            )
            print(
                f"[PPO Iter {it:2d}/{iterations}] ({time.time()-t0:.1f}s, roll={t_roll:.1f}s) "
                f"steps={n:,} {lr_log}{peak_vram_str}{' [KL-stop]' if early_stopped else ''} | "
                f"opp={opp_label}(pool={len(league_paths)}) roll_h={h_wr_txt}{styles_log} roll_lg={lg_wr_txt} (US {roll_us_wr:.0f}%/SU {roll_ussr_wr:.0f}%) "
                f"turn={avg_turn:.1f} sp=({avg_space_us:.1f}/{avg_space_ussr:.1f}) "
                f"milLost=({avg_milops_us:.1f}/{avg_milops_ussr:.1f}) "
                f"d1={defcon_pct:.0f}% (unforced={unforced_d1_pct:.0f}%, trap={forced_d1_pct:.0f}%) hs={held_pct:.0f}% | "
                f"stops={roll_stop_reasons} | vf={mean_vf:.3f} pkl={mean_step_kl:.4f} rkl={mean_kl:.4f} ent={mean_ent:.3f} clip={mean_clip:.1f}%"
            )
            roll_summary = {
                "games": stats["games"],
                "avg_turn": round(avg_turn, 2),
                "avg_space_us": round(avg_space_us, 2),
                "avg_space_ussr": round(avg_space_ussr, 2),
                "avg_milops_loss_us": round(avg_milops_us, 2),
                "avg_milops_loss_ussr": round(avg_milops_ussr, 2),
                "roll_h_wr": round(h_wr, 1) if h_wr is not None else None,
                "roll_lg_wr": round(lg_wr, 1) if lg_wr is not None else None,
                "roll_us_wr": round(roll_us_wr, 1),
                "roll_ussr_wr": round(roll_ussr_wr, 1),
                "defcon1_pct": round(defcon_pct, 1),
                "unforced_d1_pct": round(unforced_d1_pct, 1),
                "forced_d1_pct": round(forced_d1_pct, 1),
                "held_sc_pct": round(held_pct, 1),
                "vf_loss": round(mean_vf, 4),
                "kl": round(chart_kl, 4),
                "ent": round(mean_ent, 4),
                "reasons": roll_reasons,
                "stop_reasons": roll_stop_reasons,
            }
            record_rl_step(
                round_num=it, total_games=cum_games, games=stats["games"],
                avg_turn=avg_turn, avg_space_us=avg_space_us, avg_space_ussr=avg_space_ussr,
                avg_milops_loss_us=avg_milops_us, avg_milops_loss_ussr=avg_milops_ussr,
                stop_reasons=roll_stop_reasons, roll_h_wr=h_wr, roll_lg_wr=lg_wr,
                roll_us_wr=roll_us_wr, roll_ussr_wr=roll_ussr_wr,
                defcon1_pct=defcon_pct, unforced_d1_pct=unforced_d1_pct,
                forced_d1_pct=forced_d1_pct, held_sc_pct=held_pct,
                vf_loss=mean_vf, kl=chart_kl, ent=mean_ent,
            )
            update_active_run(
                "RUNNING", stage_label, it, iterations,
                f"Games {cum_games:,} | Best Elo={best_elo:.0f} | Mix {cur_self_frac:.0%}/{league_frac:.0%}/{cur_heur_frac:.0%} (pool={len(league_paths)}) | "
                f"turn={avg_turn:.1f} roll_h={h_wr_txt} roll_lg={lg_wr_txt} d1={defcon_pct:.0f}% (trap={forced_d1_pct:.0f}%)",
                rollout_stats=roll_summary,
            )

            # Periodic snapshot into league pool + Arena gating!
            if it % eval_every == 0 or it == iterations:
                snap_path = str(league_dir / f"ppo_iter_{it:02d}_{cum_games}g.pt")
                policy.save_checkpoint(snap_path, extra_info={"stage": "rl_league", "iteration": it, "total_games": cum_games})
                if not async_cpu_eval:
                    league_paths.append(snap_path)

                if async_cpu_eval:
                    # Non-blocking CPU evaluation -> ZERO GPU stall!
                    # On final wave iteration (`it == iterations`), wait for any in-flight gate first so wave-end is always evaluated!
                    if it == iterations and async_eval_proc is not None and async_eval_proc.poll() is None:
                        print(f"  [Async CPU Gate] Awaiting in-flight gate (PID {async_eval_proc.pid}) before final wave-end gate...")
                        async_eval_proc.wait(timeout=1800)
                    if async_eval_proc is not None and async_eval_proc.poll() is None:
                        print(f"  [Async CPU Gate] Previous CPU gate still running; keeping GPU rolling (saved {Path(snap_path).name})")
                    else:
                        env_cpu = os.environ.copy()
                        env_cpu["CUDA_VISIBLE_DEVICES"] = ""
                        env_cpu["PYTHONUNBUFFERED"] = "1"
                        cmd = [
                            sys.executable, "-m", "eval.async_gate",
                            "--snap", snap_path,
                            "--champ", out_path,
                            "--eval-anchor", eval_anchor,
                            "--eval-pairs", str(eval_pairs),
                            "--batch-size", str(min(40, max(16, eval_pairs * 2))),
                            "--iter", str(it),
                            "--cum-games", str(cum_games),
                            "--stage-label", stage_label,
                        ]
                        creation_flags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
                        log_f = async_log_path.open("a", encoding="utf-8")
                        async_eval_proc = subprocess.Popen(
                            cmd, env=env_cpu, stdout=log_f, stderr=subprocess.STDOUT, creationflags=creation_flags
                        )
                        log_f.close()
                        print(f"  >>> [ASYNC CPU GATE LAUNCHED] Iter {it} ({cum_games:,}g) -> PID {async_eval_proc.pid} (log: {async_log_path}, GPU continues immediately!)")
                    league_paths = _competitive_league_pool(best_elo)
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    continue

                cur_key = f"__live_iter_{it}__"
                snap_norm = _normalize_key(snap_path)
                policy.eval()
                eval_cache[cur_key] = LoadedAgent(cur_key, device=device, model=policy)
                ev_h = run_arena(cur_key, eval_anchor, pairs=eval_pairs, greedy=False, temperature=1.0, base_seed=91000, loaded_cache=eval_cache, quiet=True)
                # Rotate vs-champ seed each gate to prevent overfitting to a fixed seed set!
                c_seed = 92000 + (cum_games % 50000)
                ev_c = run_arena(cur_key, "__champ__", pairs=eval_pairs, greedy=False, temperature=1.0, base_seed=c_seed, loaded_cache=eval_cache, quiet=True)

                anchor_obs = [
                    (heur_anchor_elo, ev_h["a_win_rate"], eval_pairs * 2),
                    (champ_anchor_elo, ev_c["a_win_rate"], eval_pairs * 2),
                ]
                gate_matches = [
                    {
                        "a": snap_norm,
                        "b": eval_anchor,
                        "wins_a": (ev_h["a_win_rate"] / 100.0) * (eval_pairs * 2),
                        "games": eval_pairs * 2,
                        "match_id": f"gate_{cum_games}_{eval_anchor}",
                    },
                    {
                        "a": snap_norm,
                        "b": champ_source_key,
                        "wins_a": (ev_c["a_win_rate"] / 100.0) * (eval_pairs * 2),
                        "games": eval_pairs * 2,
                        "match_id": f"gate_{cum_games}_c_{c_seed}",
                    },
                ]
                # Third anchor: strongest frozen Hall-of-Fame Milestone distinct from Champion!
                ms_path, ms_elo, ms_games = _get_top_milestone(exclude_source_key=champ_source_key)
                ms_wr_str = ""
                if ms_path is not None and Path(ms_path).exists():
                    ms_pairs = max(10, eval_pairs // 2)
                    m_seed = 93000 + (cum_games % 50000)
                    ms_model, _ = TwilightStruggleLLMPolicy.load_checkpoint(ms_path, device=device)
                    ms_model.eval()
                    eval_cache["__milestone__"] = LoadedAgent("__milestone__", device=device, model=ms_model)
                    ev_m = run_arena(
                        cur_key, "__milestone__", pairs=ms_pairs, greedy=False, temperature=1.0,
                        base_seed=m_seed, loaded_cache=eval_cache, quiet=True,
                    )
                    ms_norm = _normalize_key(ms_path)
                    ms_bt_key = ((load_leaderboard().get("checkpoints") or {}).get(ms_norm) or {}).get("source_key") or ms_norm
                    anchor_obs.append((ms_elo, ev_m["a_win_rate"], ms_pairs * 2))
                    gate_matches.append({
                        "a": snap_norm,
                        "b": ms_bt_key,
                        "wins_a": (ev_m["a_win_rate"] / 100.0) * (ms_pairs * 2),
                        "games": ms_pairs * 2,
                        "match_id": f"gate_{cum_games}_m_{m_seed}",
                    })
                    ms_wr_str = f" | vs_{Path(ms_path).stem}={ev_m['a_win_rate']:.1f}%"
                    del eval_cache["__milestone__"]
                    del ms_model

                # Solve Global Joint Bradley-Terry Elo across ALL recorded matches (zero anchor drift!)
                global_elos = record_match_results(gate_matches)
                if eval_anchor in global_elos:
                    heur_anchor_elo = float(global_elos[eval_anchor])
                if champ_source_key in global_elos:
                    champ_anchor_elo = float(global_elos[champ_source_key])
                    best_elo = champ_anchor_elo
                live_elo = float(
                    global_elos.get(snap_norm, estimate_anchor_elo(anchor_obs, init_elo=best_elo))
                )
                # Require meaningful Global BT gain (+8 Elo) & positive H2H vs Champion so 40-game noise never demotes Champion!
                us_ok = (ev_h["a_win_rate_us"] >= best_us_wr - 10.0) or (live_elo >= best_elo + 20.0)
                champ_ok = (ev_c["a_win_rate"] >= 52.5) or (live_elo >= best_elo + 20.0)
                promoted = (live_elo > best_elo + 8.0) and us_ok and champ_ok
                register_checkpoint(
                    snap_path, stage=stage_label, round_num=it,
                    vs_heur_wr=ev_h["a_win_rate"], vs_heur_us=ev_h["a_win_rate_us"], vs_heur_ussr=ev_h["a_win_rate_ussr"],
                    vs_champ_wr=ev_c["a_win_rate"],
                    defcon1_pct=ev_h["a_defcon_suicide_pct"],
                    unforced_d1_pct=ev_h["a_unforced_d1_pct"],
                    trapped_d1_pct=ev_h["a_trapped_d1_pct"],
                    forced_d1_pct=ev_h["forced_opp_d1_pct"],
                    opp_d1_pct=ev_h["opp_d1_pct"],
                    held_sc_pct=ev_h["a_held_scoring_pct"],
                    avg_turn=ev_h["avg_turn"],
                    avg_space_us=ev_h["avg_space_us"],
                    avg_space_ussr=ev_h["avg_space_ussr"],
                    avg_milops_loss_us=ev_h["avg_milops_loss_us"],
                    avg_milops_loss_ussr=ev_h["avg_milops_loss_ussr"],
                    reasons=ev_h["reasons"], stop_reasons=ev_h["stop_reasons"],
                    win_reasons=ev_h["a_win_reasons"], loss_reasons=ev_h["a_loss_reasons"],
                    elo=live_elo, total_games=cum_games, eval_anchor=eval_anchor, promoted=promoted, record_history=True,
                )
                update_active_run(
                    "RUNNING", stage_label, it, iterations,
                    f"Games {cum_games:,} | Live Elo={live_elo:.0f} ({anchor_tag}={heur_anchor_elo:.0f}) | "
                    f"vs_{anchor_tag}={ev_h['a_win_rate']:.1f}% (US {ev_h['a_win_rate_us']:.0f}%/USSR {ev_h['a_win_rate_ussr']:.0f}%) | "
                    f"vs_champ={ev_c['a_win_rate']:.0f}%{ms_wr_str} | "
                    f"turn={ev_h['avg_turn']:.1f} milLost={ev_h['avg_milops_loss_us']:.1f}/{ev_h['avg_milops_loss_ussr']:.1f}",
                )
                print(
                    f"  >>> [ARENA GATE Iter {it} | {cum_games:,} games] Live Elo={live_elo:.0f} (best={best_elo:.0f}) | "
                    f"vs_{anchor_tag}={ev_h['a_win_rate']:.1f}% (US {ev_h['a_win_rate_us']:.0f}%/USSR {ev_h['a_win_rate_ussr']:.0f}%, "
                    f"turn={ev_h['avg_turn']:.1f}, sp={ev_h['avg_space_us']:.1f}/{ev_h['avg_space_ussr']:.1f}, "
                    f"milLost={ev_h['avg_milops_loss_us']:.1f}/{ev_h['avg_milops_loss_ussr']:.1f}, "
                    f"selfD1={ev_h['a_defcon_suicide_pct']:.0f}% [unforced={ev_h['a_unforced_d1_pct']:.0f}%], "
                    f"oppD1={ev_h['opp_d1_pct']:.0f}% [forcedTrap={ev_h['forced_opp_d1_pct']:.0f}%], hs={ev_h['a_held_scoring_pct']:.0f}%) | "
                    f"vs_champ={ev_c['a_win_rate']:.1f}%{ms_wr_str} | stops={ev_h['stop_reasons']}"
                )
                if promoted:
                    best_heur_wr = max(best_heur_wr, ev_h["a_win_rate"])
                    best_us_wr = max(best_us_wr, ev_h["a_win_rate_us"])
                    best_elo = live_elo
                    policy.save_checkpoint(
                        out_path,
                        extra_info={
                            "stage": "rl_champion",
                            "iteration": it,
                            "total_games": cum_games,
                            "live_elo": live_elo,
                            "eval_anchor": eval_anchor,
                            "vs_heur_wr": ev_h["a_win_rate"],
                            "vs_heur_us": ev_h["a_win_rate_us"],
                            "vs_heur_ussr": ev_h["a_win_rate_ussr"],
                            "vs_champ_wr": ev_c["a_win_rate"],
                            "avg_turn": ev_h["avg_turn"],
                            "avg_space_us": ev_h["avg_space_us"],
                            "avg_space_ussr": ev_h["avg_space_ussr"],
                            "avg_milops_loss_us": ev_h["avg_milops_loss_us"],
                            "avg_milops_loss_ussr": ev_h["avg_milops_loss_ussr"],
                            "stop_reasons": ev_h["stop_reasons"],
                        },
                    )
                    register_checkpoint(
                        out_path, stage=stage_label, round_num=it,
                        vs_heur_wr=ev_h["a_win_rate"], vs_heur_us=ev_h["a_win_rate_us"], vs_heur_ussr=ev_h["a_win_rate_ussr"],
                        vs_champ_wr=ev_c["a_win_rate"],
                        defcon1_pct=ev_h["a_defcon_suicide_pct"],
                        unforced_d1_pct=ev_h["a_unforced_d1_pct"],
                        trapped_d1_pct=ev_h["a_trapped_d1_pct"],
                        forced_d1_pct=ev_h["forced_opp_d1_pct"],
                        opp_d1_pct=ev_h["opp_d1_pct"],
                        held_sc_pct=ev_h["a_held_scoring_pct"],
                        avg_turn=ev_h["avg_turn"],
                        avg_space_us=ev_h["avg_space_us"],
                        avg_space_ussr=ev_h["avg_space_ussr"],
                        avg_milops_loss_us=ev_h["avg_milops_loss_us"],
                        avg_milops_loss_ussr=ev_h["avg_milops_loss_ussr"],
                        reasons=ev_h["reasons"], stop_reasons=ev_h["stop_reasons"],
                        win_reasons=ev_h["a_win_reasons"], loss_reasons=ev_h["a_loss_reasons"],
                        elo=live_elo, total_games=cum_games, eval_anchor=eval_anchor, source_key=snap_norm, promoted=True, record_history=False,
                    )
                    champ_policy.load_state_dict(policy.state_dict())
                    champ_policy.eval()
                    champ_source_key = snap_norm
                    champ_anchor_elo = live_elo
                    print(f"  *** NEW CHAMPION PROMOTED -> {out_path} (Live Elo={live_elo:.0f}, vs_champ={ev_c['a_win_rate']:.1f}%) ***")

                    # Auto-freeze a new permanent Hall-of-Fame milestone on major Elo breakthroughs!
                    top_ms_path, top_ms_elo, top_ms_games = _get_top_milestone()
                    should_freeze = (
                        (top_ms_path is None and cum_games >= milestone_min_games)
                        or (
                            top_ms_path is not None
                            and live_elo >= top_ms_elo + milestone_elo_step
                            and cum_games >= top_ms_games + milestone_min_games
                        )
                    )
                    if should_freeze:
                        ms_name = f"milestone_{cum_games // 1000}k_elo{int(round(live_elo))}.pt"
                        new_ms = freeze_milestone_checkpoint(out_path, ms_name, elo=live_elo, total_games=cum_games)
                        print(f"  *** HALL-OF-FAME MILESTONE FROZEN -> {new_ms} (Elo {live_elo:.0f}) ***")

                # Auto-record BOTH US and USSR inspection traces against eval_anchor using ALREADY-LOADED eval_cache!
                if promoted or it == iterations:
                    trace_lbl = f"{Path(out_path).stem} ({cum_games:,}g)"
                    eval_cache[trace_lbl] = eval_cache[cur_key]
                    try:
                        play_and_format_match(
                            trace_lbl, eval_anchor, seed=400 + it, greedy=False, temperature=1.0,
                            out_path=f"replays/inspect_{cum_games}g_elo{int(live_elo)}_us.md",
                            loaded_cache=eval_cache,
                        )
                        play_and_format_match(
                            eval_anchor, trace_lbl, seed=400 + it, greedy=False, temperature=1.0,
                            out_path=f"replays/inspect_{cum_games}g_elo{int(live_elo)}_ussr.md",
                            loaded_cache=eval_cache,
                        )
                    except Exception as exc:
                        print(f"  [Warn] Inspection trace skipped: {exc}")
                    finally:
                        eval_cache.pop(trace_lbl, None)

                del eval_cache[cur_key]
                prune_loser_checkpoints(keep_top_k=6, keep_recent=10)
                league_paths = _competitive_league_pool(best_elo)
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    finally:
        if rollout_pool is not None:
            rollout_pool.close()
        if async_eval_proc is not None and async_eval_proc.poll() is None:
            print(f"[League PPO] Waiting for final Async CPU Gate (PID {async_eval_proc.pid}) before exit...")
            try:
                async_eval_proc.wait(timeout=1800)
            except subprocess.TimeoutExpired:
                async_eval_proc.terminate()

    update_active_run("COMPLETED", stage_label, iterations, iterations, f"Complete ({cum_games:,} games)! Best Live Elo={best_elo:.0f}")
    print(f"[League PPO] Complete! Champion saved to {out_path} | League snapshots: {len(league_paths)}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="League Self-Play Masked PPO Trainer")
    parser.add_argument("--init", type=str, default="checkpoints/sft_110m.pt")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--games-per-iter", type=int, default=384)
    parser.add_argument("--batch-envs", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=4.0e-5)
    parser.add_argument("--lr-end", type=float, default=None)
    parser.add_argument("--warmup-iters", type=int, default=2)
    parser.add_argument("--kl-coef", type=float, default=0.0)
    parser.add_argument("--target-kl", type=float, default=0.06)
    parser.add_argument("--ent-coef", type=float, default=0.028)
    parser.add_argument("--clip-low", type=float, default=0.20)
    parser.add_argument("--clip-high", type=float, default=0.28)
    parser.add_argument("--rollout-temp", type=float, default=1.22)
    parser.add_argument("--heuristic-frac", type=float, default=0.12)
    parser.add_argument("--league-frac", type=float, default=0.18)
    parser.add_argument("--rollout-heur", type=str, default="train_styles", choices=["train_styles", "heuristic", "heuristic_v2"] + list(TRAIN_STYLE_BOTS))
    parser.add_argument("--eval-anchor", type=str, default=HELDOUT_STYLE_BOT, choices=[HELDOUT_STYLE_BOT, "heuristic", "heuristic_v2"])
    parser.add_argument("--pbrs-start", type=float, default=0.80)
    parser.add_argument("--pbrs-end", type=float, default=0.0)
    parser.add_argument("--start-games", type=int, default=0)
    parser.add_argument("--no-rolling-kl", action="store_true")
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--eval-pairs", type=int, default=15)
    parser.add_argument("--async-cpu-eval", action="store_true", help="Run Arena Gates in a background CPU process so GPU never stalls")
    parser.add_argument("--rollout-workers", type=int, default=8, help="Persistent CPU workers for Ping-Pong double-buffered rollouts (0/1 = single-process)")
    parser.add_argument("--out", type=str, default="checkpoints/rl_champion.pt")
    args = parser.parse_args()
    train_ppo(
        init_ckpt=args.init,
        iterations=args.iterations,
        games_per_iter=args.games_per_iter,
        batch_envs=args.batch_envs,
        minibatch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        lr_end=args.lr_end,
        warmup_iters=args.warmup_iters,
        kl_coef=args.kl_coef,
        target_kl=args.target_kl,
        ent_coef=args.ent_coef,
        clip_low=args.clip_low,
        clip_high=args.clip_high,
        rollout_temp=args.rollout_temp,
        rolling_kl=not args.no_rolling_kl,
        heuristic_frac=args.heuristic_frac,
        league_frac=args.league_frac,
        rollout_heur=args.rollout_heur,
        eval_anchor=args.eval_anchor,
        pbrs_start=args.pbrs_start,
        pbrs_end=args.pbrs_end,
        start_games=args.start_games,
        eval_every=args.eval_every,
        eval_pairs=args.eval_pairs,
        async_cpu_eval=args.async_cpu_eval,
        rollout_workers=args.rollout_workers,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
