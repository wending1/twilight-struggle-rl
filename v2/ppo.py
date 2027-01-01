"""v2 Sequence-Batched Masked PPO Trainer & Top-3 RL League Manager.

Clean, zero-legacy PPO invariants:
  - 1-pass-per-game parallel causal `forward_sequence` over length-bucketed full trajectories.
  - Exact per-decision-step gradient accumulation (`n_dec / group_total_dec`), zero trailing drops.
  - Standard PPO clipping `[1 - clip_low, 1 + clip_high]` + `log_ratio.clamp(-20.0, 4.0)` (NO Dual-Clip!).
  - Plain unmasked MSE critic (`critic_lr_mult = 1.0`) + 110-card ground-truth belief head.
  - Hinged branching-aware analytical entropy (`H / log(N_legal)` on `N_legal >= 2`).
  - Clean-only Schulman k3 `pkl` (accumulated on GPU with CPU clean counts — zero per-MB CUDA syncs!).
  - Damped Multi-Period Cosine LR + Top-3 RL Champion League + 2-Strike Severe-Drift Rollback.
"""

from __future__ import annotations

import gc
import json
import math
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from engine.cards import NUM_CARDS
from eval.elo import solve_global_elo
from model.inference import resolve_device
from training.common import tempered_masked_logits
from training.leaderboard import (
    DEFAULT_STORE_PATH,
    load_leaderboard,
    record_match_results,
    record_rl_step,
    register_checkpoint,
    update_active_run,
)
from training.rewards import RewardConfig
from v2.model import TwilightStruggleV2Policy, atomic_replace, build_v2_param_groups
from v2.rollout import (
    V2Trajectory,
    collate_v2_trajectories,
    collect_v2_rollouts,
    run_v2_arena,
)


def compute_damped_periodic_lr(
    step_idx: int,
    base_lr: float,
    min_lr: float,
    warmup_iters: int = 5,
    period_iters: int = 90,
    peak_decay: float = 0.90,
    floor_decay: float = 0.90,
    min_floor: float = 1.0e-5,
) -> float:
    """Warmup + Damped Multi-Period Cosine LR (exact smooth periodic exploration)."""
    if warmup_iters > 0 and step_idx < warmup_iters:
        return base_lr * float(step_idx + 1) / float(warmup_iters)
    t = max(0, step_idx - warmup_iters)
    period = max(1, int(period_iters))
    cycle = t // period
    phase = float(t % period) / float(period)
    cur_peak = max(min_floor, base_lr * (peak_decay ** cycle))
    cur_floor = max(min_floor, min_lr * (floor_decay ** cycle))
    if cur_floor > cur_peak:
        cur_floor = cur_peak
    return cur_floor + 0.5 * (cur_peak - cur_floor) * (1.0 + math.cos(math.pi * phase))


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
        atomic_replace(tmp_name, str(path))
    except Exception:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass
        raise


def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


V1_ANCHOR_KEY = "v1_anchor"


class V2Top3League:
    """True Global Bradley-Terry Elo Top-3 Champion League stored cleanly under `<save_dir>/league/`.

    Eliminates additive Elo ratchet and FIFO collapse by solving exact Global BT Elo
    (`eval/elo.py:solve_global_elo`) over a persisted head-to-head match graph anchored to
    the frozen v1 benchmark Champion (`v1_anchor_elo`).
    """

    def __init__(self, save_dir: Path, max_members: int = 3, v1_anchor_elo: float = 1868.0):
        self.save_dir = save_dir
        self.league_dir = save_dir / "league"
        self.meta_path = save_dir / "league_state.json"
        self.max_members = max(1, int(max_members))
        self.v1_anchor_elo = float(v1_anchor_elo)
        self.members: List[Dict[str, Any]] = []
        # Pairwise match graph: "key_a||key_b" (key_a < key_b) -> [wins_a_float, total_games_int]
        self.pair_matches: Dict[str, List[float]] = {}
        self._load()

    @staticmethod
    def member_key(iteration: int) -> str:
        return f"v2_iter_{int(iteration):06d}"

    def _load(self) -> None:
        if self.meta_path.exists():
            try:
                data = json.loads(self.meta_path.read_text(encoding="utf-8"))
                self.members = [m for m in data.get("members", []) if Path(m["path"]).exists()]
                for m in self.members:
                    m.setdefault("key", self.member_key(m["iter"]))
                self.pair_matches = dict(data.get("pair_matches", {}))
            except Exception:
                self.members = []
                self.pair_matches = {}

    def _save(self) -> None:
        _atomic_write_json(
            self.meta_path,
            {
                "v1_anchor_elo": self.v1_anchor_elo,
                "members": self.members,
                "pair_matches": self.pair_matches,
            },
        )

    def record_match(self, key_a: str, key_b: str, wins_a: float, total_games: int) -> None:
        if key_a == key_b or total_games <= 0:
            return
        if key_a < key_b:
            pk = f"{key_a}||{key_b}"
            wa = float(wins_a)
        else:
            pk = f"{key_b}||{key_a}"
            wa = float(total_games) - float(wins_a)
        cur_w, cur_g = self.pair_matches.get(pk, [0.0, 0])
        self.pair_matches[pk] = [float(cur_w) + wa, int(cur_g) + int(total_games)]
        self.recompute_elos()

    def recompute_elos(self) -> Dict[str, float]:
        """Solve exact Global BT Elo across the full match graph anchored to `V1_ANCHOR_KEY` if present."""
        pair_stats: Dict[tuple[str, str], tuple[float, int]] = {}
        for pk, (w, g) in self.pair_matches.items():
            if "||" not in pk or int(g) <= 0:
                continue
            a, b = pk.split("||", 1)
            pair_stats[(a, b)] = (float(w), int(g))
        if not pair_stats:
            return {m["key"]: float(m.get("elo", self.v1_anchor_elo)) for m in self.members}

        elos, _, _ = solve_global_elo(pair_stats, default_mean=self.v1_anchor_elo)
        if V1_ANCHOR_KEY in elos:
            shift = self.v1_anchor_elo - elos[V1_ANCHOR_KEY]
            elos = {k: round(v + shift, 1) for k, v in elos.items()}
        elif self.member_key(0) in elos:
            # Anchor Gate #1 cleanly to iter_0 = v1_anchor_elo until V1_ANCHOR_KEY enters on Gate #2!
            shift = self.v1_anchor_elo - elos[self.member_key(0)]
            elos = {k: round(v + shift, 1) for k, v in elos.items()}
        for m in self.members:
            if m["key"] in elos:
                m["elo"] = float(elos[m["key"]])
        self.members.sort(key=lambda m: (m["elo"], m["iter"]), reverse=True)
        self._save()
        return elos

    def add_champion(
        self,
        model: TwilightStruggleV2Policy,
        iteration: int,
        cum_games: int,
        elo: Optional[float] = None,
        extra_info: Optional[Dict[str, Any]] = None,
    ) -> str:
        self.league_dir.mkdir(parents=True, exist_ok=True)
        key = self.member_key(iteration)
        ckpt_path = self.league_dir / f"{key}.pt"
        ckpt_str = str(ckpt_path)
        model.save_checkpoint(ckpt_str, extra_info=extra_info)
        # Crash-resume idempotency: replace any prior entry pointing to the same path before sorting/pruning
        self.members = [m for m in self.members if m["path"] != ckpt_str]
        init_elo = float(elo) if elo is not None else self.v1_anchor_elo
        self.members.append(
            {
                "key": key,
                "path": ckpt_str,
                "iter": int(iteration),
                "cum_games": int(cum_games),
                "elo": init_elo,
            }
        )
        self.recompute_elos()
        # Keep strictly Top-3 by Global BT Elo (tie-break by most recent iteration) and prune evicted files!
        self.members.sort(key=lambda m: (m["elo"], m["iter"]), reverse=True)
        evicted = self.members[self.max_members :]
        self.members = self.members[: self.max_members]
        kept_paths = {m["path"] for m in self.members}
        for ev in evicted:
            if ev["path"] in kept_paths:
                continue
            p = Path(ev["path"])
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
        self._save()
        return ckpt_str

    def top_elo(self, fallback: Optional[float] = None) -> float:
        if not self.members:
            return float(fallback if fallback is not None else self.v1_anchor_elo)
        return float(max(m["elo"] for m in self.members))

    def sample_opponent_path(self, rng: np.random.Generator) -> Optional[str]:
        valid = [m for m in self.members if Path(m["path"]).exists()]
        if not valid:
            return None
        return str(valid[int(rng.integers(0, len(valid)))]["path"])


def _merge_arena_results(s1: Dict[str, Any], s2: Dict[str, Any]) -> Dict[str, Any]:
    """Combine Stage-1 and Stage-2 paired mirror Arena dicts into exact 80-game totals."""
    g1 = int(s1["games"])
    g2 = int(s2["games"])
    tot_g = max(1, g1 + g2)
    p1 = max(1, g1 // 2)
    p2 = max(1, g2 // 2)
    tot_p = max(1, p1 + p2)

    a_wins_us = int(s1["a_wins_us"]) + int(s2["a_wins_us"])
    a_wins_ussr = int(s1["a_wins_ussr"]) + int(s2["a_wins_ussr"])
    a_wins = a_wins_us + a_wins_ussr
    a_losses = int(s1["a_losses"]) + int(s2["a_losses"])
    draws = int(s1["draws"]) + int(s2["draws"])

    us_pts = float(s1["a_win_rate_us"]) * p1 + float(s2["a_win_rate_us"]) * p2
    ussr_pts = float(s1["a_win_rate_ussr"]) * p1 + float(s2["a_win_rate_ussr"]) * p2

    def _wavg(key: str) -> float:
        return (float(s1[key]) * g1 + float(s2[key]) * g2) / float(tot_g)

    def _merge_counts(d1: Dict[str, int], d2: Dict[str, int]) -> Dict[str, int]:
        out = dict(d1)
        for k, v in d2.items():
            out[k] = out.get(k, 0) + int(v)
        return out

    return {
        "agent_a": s1["agent_a"],
        "agent_b": s1["agent_b"],
        "games": g1 + g2,
        "a_wins": a_wins,
        "a_wins_us": a_wins_us,
        "a_wins_ussr": a_wins_ussr,
        "a_losses": a_losses,
        "draws": draws,
        "a_win_rate": (a_wins + 0.5 * draws) / float(tot_g),
        "a_win_rate_us": us_pts / float(tot_p),
        "a_win_rate_ussr": ussr_pts / float(tot_p),
        "a_unforced_d1_pct": _wavg("a_unforced_d1_pct"),
        "a_trapped_d1_pct": _wavg("a_trapped_d1_pct"),
        "a_defcon_suicide_pct": _wavg("a_defcon_suicide_pct"),
        "forced_opp_d1_pct": _wavg("forced_opp_d1_pct"),
        "opp_d1_pct": _wavg("opp_d1_pct"),
        "a_held_scoring_pct": _wavg("a_held_scoring_pct"),
        "avg_turn": _wavg("avg_turn"),
        "a_inf_pct": _wavg("a_inf_pct"),
        "a_coup_pct": _wavg("a_coup_pct"),
        "a_realign_pct": _wavg("a_realign_pct"),
        "a_win_reasons": _merge_counts(s1.get("a_win_reasons", {}), s2.get("a_win_reasons", {})),
        "a_loss_reasons": _merge_counts(s1.get("a_loss_reasons", {}), s2.get("a_loss_reasons", {})),
        "stop_reasons": _merge_counts(s1.get("stop_reasons", {}), s2.get("stop_reasons", {})),
        "stage2_confirmed": True,
    }


def ppo_update_v2(
    policy: TwilightStruggleV2Policy,
    optimizer: torch.optim.Optimizer,
    trajs: List[V2Trajectory],
    device: torch.device,
    mb_trajs: int = 6,
    grad_accum: int = 6,
    ppo_epochs: int = 1,
    rollout_temp: float = 1.0,
    clip_low: float = 0.50,
    clip_high: float = 1.00,
    vf_coef: float = 0.25,
    vf_clip: float = 0.20,
    belief_coef: float = 0.15,
    ent_coef: float = 0.0030,
    ent_target: float = 0.50,
    target_kl: float = 0.06,
    max_grad_norm: float = 1.0,
    seed: int = 0,
) -> Dict[str, float]:
    """Run sequence-batched Masked PPO over full v2 trajectories with zero per-MB CUDA syncs."""
    policy.train()
    use_bf16 = (device.type == "cuda") and torch.cuda.is_bf16_supported()
    rng = np.random.default_rng(seed)

    # Pre-split into length-bucketed microbatches once per epoch to minimize causal sequence padding
    total_pol = 0.0
    total_vf = 0.0
    total_bel = 0.0
    total_ent = 0.0
    total_multi = 0.0
    total_clip = 0.0
    total_kl_sum = 0.0
    total_kl_n = 0
    max_mb_kl = 0.0
    total_steps = 0
    opt_steps = 0
    skipped_nan_steps = 0
    early_stopped = False

    # Initial EV (explained variance of old critic predictions vs returns)
    all_old_v = np.concatenate([t.dec_old_values for t in trajs], axis=0)
    all_ret = np.concatenate([t.dec_returns for t in trajs], axis=0)
    var_y = float(np.var(all_ret))
    ev_old = 1.0 - float(np.var(all_ret - all_old_v)) / var_y if var_y > 1e-8 else 0.0
    vf_mse_0 = float(np.mean((all_old_v - all_ret) ** 2))

    for ep in range(ppo_epochs):
        if early_stopped:
            break
        order = rng.permutation(len(trajs)).tolist()
        bucket_size = max(mb_trajs * 8, 32)
        mbs: List[List[V2Trajectory]] = []
        for start in range(0, len(order), bucket_size):
            c_idx = order[start : start + bucket_size]
            c_idx.sort(key=lambda i: trajs[i].seq_len)
            for j in range(0, len(c_idx), mb_trajs):
                mbs.append([trajs[k] for k in c_idx[j : j + mb_trajs]])
        rng.shuffle(mbs)

        n_mbs = len(mbs)
        mb_dec_counts = [sum(t.num_decisions for t in mb) for mb in mbs]
        mb_clean_counts = [sum(int((~t.dec_is_explore).sum()) for t in mb) for mb in mbs]

        optimizer.zero_grad(set_to_none=True)
        # GPU accumulators within a macro-batch (read ONCE per optimizer step -> zero mid-accum CUDA syncs!)
        acc_kl_sum = torch.zeros((), dtype=torch.float32, device=device)
        acc_kl_n = 0
        acc_pol = torch.zeros((), dtype=torch.float32, device=device)
        acc_vf = torch.zeros((), dtype=torch.float32, device=device)
        acc_bel = torch.zeros((), dtype=torch.float32, device=device)
        acc_ent = torch.zeros((), dtype=torch.float32, device=device)
        acc_multi = torch.zeros((), dtype=torch.float32, device=device)
        acc_clip = torch.zeros((), dtype=torch.float32, device=device)
        acc_steps = 0

        for mb_idx, mb_list in enumerate(mbs):
            group_start = (mb_idx // grad_accum) * grad_accum
            group_end = min(n_mbs, group_start + grad_accum)
            group_total_dec = max(1, sum(mb_dec_counts[group_start:group_end]))
            n_dec = mb_dec_counts[mb_idx]
            n_clean = mb_clean_counts[mb_idx]

            batch = collate_v2_trajectories(mb_list, device=device, include_ppo_fields=True, include_distill_fields=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = policy.forward_sequence(
                    tok_is_dec=batch["tok_is_dec"],
                    ev_act_ids=batch["ev_act_ids"],
                    ev_sides=batch["ev_sides"],
                    tok_turns=batch["tok_turns"],
                    tok_ars=batch["tok_ars"],
                    tok_dec_types=batch["tok_dec_types"],
                    dec_states=batch["dec_states"],
                    dec_legal_masks=batch["dec_legal_masks"],
                    dec_critic_extra=batch["dec_critic_extra"],
                    policy_only=False,
                )

            # Strict FP32 PPO loss math (zero BF16 rounding in log_prob / ratio / KL)
            lmask = batch["dec_legal_masks"]
            acts = batch["dec_actions"]
            old_lp = batch["dec_old_logp"]
            old_val = batch["dec_old_values"]
            advs = batch["dec_advantages"]
            rets = batch["dec_returns"]
            is_exp = batch["dec_is_explore"]
            beh_w = batch["dec_beh_weight"]

            logits_t = tempered_masked_logits(out.masked_logits, lmask, rollout_temp)
            log_probs_all = F.log_softmax(logits_t, dim=-1)
            new_lp = log_probs_all.gather(1, acts.unsqueeze(1)).squeeze(1)

            # Factored off-policy PPO surrogate:
            #   - Trust-region clip applies strictly to policy drift `r_theta = pi_theta / pi_old`
            #     (always 1.0 at step 0 -> ZERO clipping dead-zone on explore_eps or explore_temp!)
            #   - Detached behavior IS weight `beh_w = clip(pi_old / mu, 0.05, 1.0)` (exact 1.0 on
            #     clean steps) scales off-policy explore moves without inflating rare probes!
            #   - Clamped at exp(2.0)=7.39 with NO Dual-Clip.
            log_ratio = torch.clamp(new_lp - old_lp, -20.0, 2.0)
            ratio = torch.exp(log_ratio)
            surr1 = ratio * advs
            surr2 = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high) * advs
            pol_loss = -(beh_w * torch.min(surr1, surr2)).mean()

            # Standard PPO clipped value loss protects shared trunk across ~20 updates/iter (`critic_lr_mult=1.0`)
            if vf_clip > 0.0:
                v_clipped = old_val + torch.clamp(out.value - old_val, -vf_clip, vf_clip)
                vf_loss = torch.max((out.value - rets).pow(2), (v_clipped - rets).pow(2)).mean()
            else:
                vf_loss = F.mse_loss(out.value, rets)
            bel_loss = F.binary_cross_entropy_with_logits(
                out.opp_hand_logits, batch["dec_critic_extra"][:, :NUM_CARDS]
            )

            # Branching-aware hinged analytical entropy (strictly over legal actions where N_legal >= 2)
            probs_t = F.softmax(logits_t, dim=-1) * lmask.float()
            safe_lp = torch.where(lmask, log_probs_all, torch.zeros_like(log_probs_all))
            ent_raw = -(probs_t * safe_lp).sum(dim=-1)
            n_legal = lmask.sum(dim=-1).float()
            multi = n_legal >= 2.0
            max_ent = torch.log(n_legal.clamp_min(2.0))
            norm_ent = torch.where(multi, ent_raw / max_ent, torch.ones_like(ent_raw))
            ent_hinge = F.relu(float(ent_target) - norm_ent)
            ent_penalty = (ent_hinge * multi.float()).sum() / multi.float().sum().clamp_min(1.0)

            loss = pol_loss + vf_coef * vf_loss + belief_coef * bel_loss + ent_coef * ent_penalty
            (loss * (float(n_dec) / float(group_total_dec))).backward()

            with torch.no_grad():
                # Clean-only Schulman k3 approx_kl: E[(r - 1) - log r]
                clean_f = (~is_exp).float()
                step_kl = (ratio - 1.0) - log_ratio
                acc_kl_sum = acc_kl_sum + (step_kl * clean_f).sum()
                acc_kl_n += n_clean
                acc_pol = acc_pol + pol_loss.detach() * float(n_dec)
                acc_vf = acc_vf + vf_loss.detach() * float(n_dec)
                acc_bel = acc_bel + bel_loss.detach() * float(n_dec)
                acc_ent = acc_ent + (norm_ent * multi.float()).sum()
                acc_multi = acc_multi + multi.float().sum()
                acc_clip = acc_clip + ((ratio < (1.0 - clip_low)) | (ratio > (1.0 + clip_high))).float().sum()
                acc_steps += n_dec

            is_boundary = ((mb_idx + 1) % grad_accum == 0) or (mb_idx == n_mbs - 1)
            if is_boundary:
                grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
                if torch.isfinite(grad_norm):
                    optimizer.step()
                    opt_steps += 1
                else:
                    skipped_nan_steps += 1
                optimizer.zero_grad(set_to_none=True)

                # Single macro-batch boundary sync for telemetry & INSTANTANEOUS per-MB clean KL early stop
                mb_kl_sum_val = float(acc_kl_sum.item())
                cur_mb_kl_n = int(acc_kl_n)
                cur_mb_kl = mb_kl_sum_val / float(cur_mb_kl_n) if cur_mb_kl_n > 0 else 0.0
                if cur_mb_kl_n >= 256:
                    max_mb_kl = max(max_mb_kl, cur_mb_kl)
                total_kl_sum += mb_kl_sum_val
                total_kl_n += cur_mb_kl_n
                total_pol += float(acc_pol.item())
                total_vf += float(acc_vf.item())
                total_bel += float(acc_bel.item())
                total_ent += float(acc_ent.item())
                total_multi += float(acc_multi.item())
                total_clip += float(acc_clip.item())
                total_steps += acc_steps

                acc_kl_sum.zero_()
                acc_kl_n = 0
                acc_pol.zero_()
                acc_vf.zero_()
                acc_bel.zero_()
                acc_ent.zero_()
                acc_multi.zero_()
                acc_clip.zero_()
                acc_steps = 0

                if target_kl > 0.0 and cur_mb_kl_n >= 256 and cur_mb_kl > 1.5 * target_kl:
                    early_stopped = True
                    break

    denom = max(1, total_steps)
    return {
        "policy_loss": total_pol / denom,
        "vf_loss": total_vf / denom,
        "vf_mse_0": vf_mse_0,
        "ev_old": ev_old,
        "belief_loss": total_bel / denom,
        "norm_ent": total_ent / max(1.0, total_multi),
        "clip_frac": total_clip / denom,
        "approx_kl": total_kl_sum / max(1, total_kl_n),
        "max_mb_kl": max_mb_kl,
        "opt_steps": float(opt_steps),
        "skipped_nan": float(skipped_nan_steps),
        "early_stopped": 1.0 if early_stopped else 0.0,
    }


@dataclass
class V2CampaignConfig:
    init_ckpt: str = "checkpoints/v2_200m/distill_v2_200m.pt"
    save_dir: str = "checkpoints/v2_200m"
    v1_benchmark_ckpt: str = "checkpoints/rl_110m_champion.pt"
    target_games: int = 1_000_000
    games_per_iter: int = 384
    batch_envs: int = 64
    mb_trajs: int = 6
    grad_accum: int = 6
    ppo_epochs: int = 1
    base_lr: float = 3.0e-5
    min_lr: float = 1.0e-5
    warmup_iters: int = 5
    lr_period_iters: int = 90
    lr_peak_decay: float = 0.90
    lr_floor_decay: float = 0.90
    lr_min_floor: float = 8.0e-6
    weight_decay: float = 1.0e-2
    clip_low: float = 0.50
    clip_high: float = 1.00
    vf_coef: float = 0.25
    vf_clip: float = 0.20
    belief_coef: float = 0.15
    ent_coef: float = 0.0030
    ent_target: float = 0.50
    target_kl: float = 0.06
    league_frac: float = 0.05
    explore_eps_frac: float = 0.05
    explore_eps: float = 0.01
    explore_temp_frac: float = 0.05
    explore_temp: float = 1.25
    eval_every: int = 4
    eval_pairs: int = 20
    v1_anchor_elo: float = 1500.0
    v1_bench_every_gates: int = 2
    rollback_warmup_iters: int = 5
    grad_checkpointing: bool = True
    seed_base: int = 2_000_000
    max_iters: int = 0  # 0 = run until target_games


def _sync_v2_leaderboard_checkpoint(
    ckpt_path: str,
    stage: str,
    round_num: int,
    total_games: int,
    elo: float,
    source_key: Optional[str] = None,
    arena_res: Optional[Dict[str, Any]] = None,
    promoted: bool = False,
    record_history: bool = True,
) -> None:
    """Safely register a v2 checkpoint/gate into `checkpoints/leaderboard.json`."""
    try:
        kw: Dict[str, Any] = {
            "ckpt_path": ckpt_path,
            "stage": stage,
            "round_num": round_num,
            "total_games": total_games,
            "eval_anchor": "v1_best_baseline",
            "source_key": source_key,
            "elo": round(float(elo), 1),
            "promoted": promoted,
            "record_history": record_history,
        }
        if arena_res is not None:
            kw.update(
                {
                    "vs_champ_wr": round(float(arena_res["a_win_rate"]) * 100.0, 1),
                    "vs_champ_us": round(float(arena_res["a_win_rate_us"]) * 100.0, 1),
                    "vs_champ_ussr": round(float(arena_res["a_win_rate_ussr"]) * 100.0, 1),
                    "defcon1_pct": round(float(arena_res["a_defcon_suicide_pct"]) * 100.0, 1),
                    "unforced_d1_pct": round(float(arena_res["a_unforced_d1_pct"]) * 100.0, 1),
                    "trapped_d1_pct": round(float(arena_res["a_trapped_d1_pct"]) * 100.0, 1),
                    "forced_d1_pct": round(float(arena_res["forced_opp_d1_pct"]) * 100.0, 1),
                    "opp_d1_pct": round(float(arena_res["opp_d1_pct"]) * 100.0, 1),
                    "held_sc_pct": round(float(arena_res["a_held_scoring_pct"]) * 100.0, 1),
                    "avg_turn": round(float(arena_res["avg_turn"]), 2),
                    "stop_reasons": arena_res.get("stop_reasons"),
                    "win_reasons": arena_res.get("a_win_reasons"),
                    "loss_reasons": arena_res.get("a_loss_reasons"),
                    "style_stats": {
                        "realign_pct": round(float(arena_res.get("a_realign_pct", 0.0)) * 100.0, 2),
                        "coup_pct": round(float(arena_res.get("a_coup_pct", 0.0)) * 100.0, 1),
                    },
                }
            )
        register_checkpoint(**kw)
    except Exception as exc:
        print(f"[v2-ppo] Leaderboard sync warning: {exc}", flush=True)


def run_v2_ppo_campaign(cfg: V2CampaignConfig) -> None:
    """Crash-safe v2.1 ~200M Sequence-PPO RL campaign with Global BT Elo Top-3 League & 2-Strike Rollback."""
    device = resolve_device()
    save_dir = Path(cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    latest_path = save_dir / "latest_v2_200m.pt"
    optim_path = save_dir / "latest_v2_200m.optim.pt"
    champ_path = save_dir / "champion_v2_200m.pt"
    metrics_path = save_dir / "v2_metrics.jsonl"

    # Respect leaderboard's configured v1 baseline Elo scale (e.g. 1500.0 = v1 Best Champion!)
    anchor_elo = float(cfg.v1_anchor_elo)
    v1_bench_key = str(cfg.v1_benchmark_ckpt).replace("\\", "/") if cfg.v1_benchmark_ckpt else None
    try:
        lb_cur = load_leaderboard(DEFAULT_STORE_PATH)
        if lb_cur.get("v1_baseline_elo") is not None:
            anchor_elo = float(lb_cur["v1_baseline_elo"])
        if lb_cur.get("v1_baseline_key"):
            v1_bench_key = str(lb_cur["v1_baseline_key"])
    except Exception:
        pass

    # Load or resume cleanly
    init_arena_vs_v1: Optional[Dict[str, Any]] = None
    if latest_path.exists():
        policy, info = TwilightStruggleV2Policy.load_checkpoint(str(latest_path), device=device)
        start_iter = int(info.get("iter", 0))
        cum_games = int(info.get("cum_games", 0))
        champ_iter = int(info.get("champ_iter", 0))
        champ_elo = float(info.get("champ_elo", anchor_elo))
        drift_strikes = int(info.get("drift_strikes", 0))
        rollback_warmup_left = int(info.get("rollback_warmup_left", 0))
        gate_count = int(info.get("gate_count", 0))
        print(f"[v2-ppo] Resuming from {latest_path} (iter={start_iter}, games={cum_games:,}, champ_elo={champ_elo:.1f})", flush=True)
    elif Path(cfg.init_ckpt).exists():
        policy, info = TwilightStruggleV2Policy.load_checkpoint(cfg.init_ckpt, device=device)
        init_arena_vs_v1 = info.get("vs_v1_teacher_arena") if isinstance(info, dict) else None
        start_iter = 0
        cum_games = 0
        champ_iter = 0
        champ_elo = anchor_elo
        drift_strikes = 0
        rollback_warmup_left = 0
        gate_count = 0
        print(f"[v2-ppo] Starting fresh v2.1 RL from {cfg.init_ckpt} ({policy.param_count()/1e6:.2f}M params, v1_baseline={anchor_elo:.0f})", flush=True)
    else:
        raise FileNotFoundError(f"Neither {latest_path} nor init_ckpt {cfg.init_ckpt} exists!")

    policy.set_gradient_checkpointing(cfg.grad_checkpointing)
    league = V2Top3League(save_dir, max_members=3, v1_anchor_elo=anchor_elo)

    if not champ_path.exists():
        policy.save_checkpoint(str(champ_path), extra_info={"iter": champ_iter, "cum_games": cum_games, "elo": champ_elo})
    if not league.members:
        seed_lg_path = league.add_champion(policy, champ_iter, cum_games, champ_elo, extra_info={"iter": champ_iter, "elo": champ_elo})
        # Seed leaderboard & BT graph immediately from distillation's head-to-head Arena vs v1 Best Champion!
        if isinstance(init_arena_vs_v1, dict) and int(init_arena_vs_v1.get("games", 0)) > 0:
            iw = float(init_arena_vs_v1.get("a_wins", 0)) + 0.5 * float(init_arena_vs_v1.get("draws", 0))
            ig = int(init_arena_vs_v1["games"])
            league.record_match(league.member_key(champ_iter), V1_ANCHOR_KEY, iw, ig)
            champ_elo = next((float(m["elo"]) for m in league.members if m["key"] == league.member_key(champ_iter)), anchor_elo)
            if v1_bench_key:
                try:
                    record_match_results(
                        [
                            {
                                "a": seed_lg_path,
                                "b": v1_bench_key,
                                "wins_a": iw,
                                "games": ig,
                                "match_id": "v2_distill_vs_v1_baseline",
                            }
                        ]
                    )
                except Exception:
                    pass
            _sync_v2_leaderboard_checkpoint(
                seed_lg_path,
                stage="v2.1 Distill (196M)",
                round_num=0,
                total_games=0,
                elo=champ_elo,
                arena_res=init_arena_vs_v1,
                promoted=False,
                record_history=True,
            )
            _sync_v2_leaderboard_checkpoint(
                str(champ_path),
                stage="v2.1 Distill (196M)",
                round_num=0,
                total_games=0,
                elo=champ_elo,
                source_key=seed_lg_path,
                arena_res=init_arena_vs_v1,
                promoted=False,
                record_history=False,
            )

    optimizer = torch.optim.AdamW(
        build_v2_param_groups(policy, lr=cfg.base_lr, weight_decay=cfg.weight_decay),
        betas=(0.9, 0.95),
    )
    if latest_path.exists() and optim_path.exists():
        try:
            opt_sd = torch.load(str(optim_path), map_location="cpu", weights_only=True)
            optimizer.load_state_dict(opt_sd)
            print(f"[v2-ppo] Restored AdamW state from {optim_path}", flush=True)
        except Exception as exc:
            print(f"[v2-ppo] Warning: could not restore optimizer ({exc}); starting fresh AdamW with warmup.", flush=True)
            rollback_warmup_left = max(rollback_warmup_left, min(3, max(1, int(cfg.rollback_warmup_iters))))

    rollout_shadow = policy.create_rollout_shadow(device=device) if device.type == "cuda" else policy
    rng = np.random.default_rng(cfg.seed_base + start_iter)
    cached_league_path: Optional[str] = None
    cached_league_model: Optional[TwilightStruggleV2Policy] = None
    it = start_iter

    while cum_games < cfg.target_games:
        if cfg.max_iters > 0 and (it - start_iter) >= cfg.max_iters:
            break
        it += 1
        t_iter0 = time.time()

        # Sync rollout shadow (1.5ms GPU copy)
        if rollout_shadow is not policy:
            rollout_shadow.sync_rollout_shadow_from(policy)
        rollout_shadow.eval()

        # Load (or clear) a Top-3 league opponent if needed
        opp_path = league.sample_opponent_path(rng) if cfg.league_frac > 0.0 else None
        if opp_path is None:
            if cached_league_model is not None:
                del cached_league_model
                cached_league_model = None
                cached_league_path = None
        elif opp_path != cached_league_path:
            del cached_league_model
            cached_league_model = None
            opp_raw, _ = TwilightStruggleV2Policy.load_checkpoint(opp_path, device=device)
            cached_league_model = opp_raw.create_rollout_shadow(device=device) if device.type == "cuda" else opp_raw.eval()
            del opp_raw
            cached_league_path = opp_path

        # 1. Batched GPU KV-Cache Rollout Collection
        t_r0 = time.time()
        trajs, r_stats = collect_v2_rollouts(
            policy=rollout_shadow,
            league_opp_policy=cached_league_model,
            device=device,
            num_games=cfg.games_per_iter,
            batch_envs=cfg.batch_envs,
            rollout_temp=1.0,
            seed_offset=cfg.seed_base + cum_games,
            league_frac=cfg.league_frac if cached_league_model is not None else 0.0,
            explore_eps_frac=cfg.explore_eps_frac,
            explore_eps=cfg.explore_eps,
            explore_temp_frac=cfg.explore_temp_frac,
            explore_temp=cfg.explore_temp,
            reward_cfg=RewardConfig(terminal_vp_margin_weight=0.25),
            pbrs_anneal=0.0,
        )
        t_roll = time.time() - t_r0
        cum_games += int(r_stats["games"])

        # 2. Damped Periodic Cosine LR (with post-rollback warmup!) & Sequence-Batched Masked PPO Update
        sched_lr = compute_damped_periodic_lr(
            step_idx=it - 1,
            base_lr=cfg.base_lr,
            min_lr=cfg.min_lr,
            warmup_iters=cfg.warmup_iters,
            period_iters=cfg.lr_period_iters,
            peak_decay=cfg.lr_peak_decay,
            floor_decay=cfg.lr_floor_decay,
            min_floor=cfg.lr_min_floor,
        )
        if rollback_warmup_left > 0:
            w_tot = max(1, int(cfg.rollback_warmup_iters))
            w_step = w_tot - rollback_warmup_left + 1
            cur_lr = sched_lr * (float(w_step) / float(w_tot))
            rollback_warmup_left -= 1
        else:
            cur_lr = sched_lr
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        t_p0 = time.time()
        p_stats = ppo_update_v2(
            policy=policy,
            optimizer=optimizer,
            trajs=trajs,
            device=device,
            mb_trajs=cfg.mb_trajs,
            grad_accum=cfg.grad_accum,
            ppo_epochs=cfg.ppo_epochs,
            rollout_temp=1.0,
            clip_low=cfg.clip_low,
            clip_high=cfg.clip_high,
            vf_coef=cfg.vf_coef,
            vf_clip=cfg.vf_clip,
            belief_coef=cfg.belief_coef,
            ent_coef=cfg.ent_coef,
            ent_target=cfg.ent_target,
            target_kl=cfg.target_kl,
            seed=cfg.seed_base + it * 31,
        )
        t_ppo = time.time() - t_p0

        del trajs
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
        lg_str = f"{r_stats['league_wr']*100:.1f}%" if r_stats["league_wr"] is not None else "n/a"
        print(
            f"[v2-iter {it:4d} | {cum_games:7,d}g] lr={cur_lr:.2e} | roll={t_roll:.1f}s ppo={t_ppo:.1f}s | "
            f"steps={r_stats['steps']:,} seq={r_stats['avg_seq_len']:.0f}/{r_stats['max_seq_len']} | "
            f"pkl={p_stats['approx_kl']:.4f}(max={p_stats['max_mb_kl']:.4f}) vf0={p_stats['vf_mse_0']:.3f} ev={p_stats['ev_old']:.2f} "
            f"ent={p_stats['norm_ent']:.3f} clip={p_stats['clip_frac']*100:.1f}% | "
            f"lg={lg_str} uD1={r_stats['unforced_d1_pct']*100:.1f}% hs={r_stats['held_scoring_pct']*100:.1f}% "
            f"realign={r_stats['realign_pct']*100:.2f}% | vram={vram_gb:.2f}GB",
            flush=True,
        )

        # 3. 2-Stage 80-Game Arena Gate + True Global Bradley-Terry Elo (anchored to frozen v1 Champion!)
        gate_res: Optional[Dict[str, Any]] = None
        v1_res: Optional[Dict[str, Any]] = None
        if cfg.eval_every > 0 and (it % cfg.eval_every == 0):
            gate_count += 1
            if rollout_shadow is not policy:
                rollout_shadow.sync_rollout_shadow_from(policy)
            rollout_shadow.eval()

            champ_raw, _ = TwilightStruggleV2Policy.load_checkpoint(str(champ_path), device=device)
            champ_eval = champ_raw.create_rollout_shadow(device=device) if device.type == "cuda" else champ_raw.eval()
            del champ_raw

            gate_s1 = run_v2_arena(
                agent_a=rollout_shadow,
                agent_b=champ_eval,
                pairs=cfg.eval_pairs,
                greedy=False,
                temperature=1.0,
                base_seed=10_000_000 + gate_count * 1000,
                batch_size=min(40, cfg.eval_pairs * 2),
                device=device,
            )
            wr1 = float(gate_s1["a_win_rate"])
            ud1_1 = float(gate_s1["a_unforced_d1_pct"])
            hs_1 = float(gate_s1["a_held_scoring_pct"])

            # Stage-2 40g confirmation when Stage-1 passes >= 55% & safety pre-screen (allow 2/40=5% hs on
            # 40g sample while keeping the final 80g promotion gate strictly <= 4% so 1 unlucky card never blocks!)
            gate_res = gate_s1
            if wr1 >= 0.55 and ud1_1 <= 0.08 and hs_1 <= 0.06:
                gate_s2 = run_v2_arena(
                    agent_a=rollout_shadow,
                    agent_b=champ_eval,
                    pairs=cfg.eval_pairs,
                    greedy=False,
                    temperature=1.0,
                    base_seed=10_000_000 + gate_count * 1000 + 500,
                    batch_size=min(40, cfg.eval_pairs * 2),
                    device=device,
                )
                gate_res = _merge_arena_results(gate_s1, gate_s2)
            del champ_eval

            tot_g = int(gate_res["games"])
            tot_w = float(gate_res["a_wins"]) + 0.5 * float(gate_res["draws"])
            wr = float(gate_res["a_win_rate"])
            ud1 = float(gate_res["a_unforced_d1_pct"])
            hs = float(gate_res["a_held_scoring_pct"])
            # Require combined 80g WR >= 56.25% (>= 45/80) + safety guards for promotion!
            promoted = bool(gate_res.get("stage2_confirmed", False)) and (wr >= 0.5625) and (ud1 <= 0.08) and (hs <= 0.04)
            severe_drift = (wr1 < 0.35) or (ud1 > 0.15)

            cand_key = league.member_key(it)
            prev_champ_key = league.member_key(champ_iter)
            prev_champ_lg_path = str(league.league_dir / f"{prev_champ_key}.pt")
            if promoted:
                drift_strikes = 0
                league.record_match(cand_key, prev_champ_key, tot_w, tot_g)
                # Connect new champion directly to remaining older league members (10 pairs = 20g each)
                # so Global BT Elo ranks true strength & prevents FIFO eviction of strong older styles!
                mini_records: List[tuple[str, float, int]] = []
                for m_idx, mem in enumerate(list(league.members)):
                    if mem["key"] in (cand_key, prev_champ_key) or not Path(mem["path"]).exists():
                        continue
                    old_m, _ = TwilightStruggleV2Policy.load_checkpoint(mem["path"], device=device)
                    old_eval = old_m.create_rollout_shadow(device=device) if device.type == "cuda" else old_m.eval()
                    del old_m
                    mini = run_v2_arena(
                        agent_a=rollout_shadow,
                        agent_b=old_eval,
                        pairs=max(1, cfg.eval_pairs // 2),
                        greedy=False,
                        temperature=1.0,
                        base_seed=30_000_000 + gate_count * 1000 + m_idx * 100,
                        batch_size=min(20, cfg.eval_pairs),
                        device=device,
                    )
                    del old_eval
                    mw = float(mini["a_wins"]) + 0.5 * float(mini["draws"])
                    league.record_match(cand_key, mem["key"], mw, int(mini["games"]))
                    mini_records.append((mem["path"], mw, int(mini["games"])))

                added_path = league.add_champion(
                    policy, it, cum_games, extra_info={"iter": it, "cum_games": cum_games}
                )
                champ_iter = it
                champ_elo = next((float(m["elo"]) for m in league.members if m["key"] == cand_key), league.top_elo(fallback=champ_elo))
                policy.save_checkpoint(
                    str(champ_path),
                    extra_info={"iter": it, "cum_games": cum_games, "elo": champ_elo, "gate": gate_res},
                )
                try:
                    lb_matches: List[Dict[str, Any]] = []
                    if Path(prev_champ_lg_path).exists():
                        lb_matches.append(
                            {
                                "a": added_path,
                                "b": prev_champ_lg_path,
                                "wins_a": tot_w,
                                "games": tot_g,
                                "match_id": f"v2_gate_{gate_count}",
                            }
                        )
                    for p_i, (mp, mw, mg) in enumerate(mini_records):
                        if Path(mp).exists():
                            lb_matches.append(
                                {
                                    "a": added_path,
                                    "b": mp,
                                    "wins_a": mw,
                                    "games": mg,
                                    "match_id": f"v2_peer_{gate_count}_{p_i}",
                                }
                            )
                    if lb_matches:
                        record_match_results(lb_matches)
                except Exception as exc:
                    print(f"[v2-ppo] Leaderboard match record warning: {exc}", flush=True)
                _sync_v2_leaderboard_checkpoint(
                    added_path, stage="v2.1 Sequence PPO (196M)", round_num=it, total_games=cum_games,
                    elo=champ_elo, arena_res=gate_res, promoted=True, record_history=True,
                )
                _sync_v2_leaderboard_checkpoint(
                    str(champ_path), stage="v2.1 Sequence PPO (196M)", round_num=it, total_games=cum_games,
                    elo=champ_elo, source_key=added_path, arena_res=gate_res, promoted=True, record_history=False,
                )
                if cached_league_path == added_path:
                    del cached_league_model
                    cached_league_model = None
                    cached_league_path = None
                print(
                    f"  [GATE #{gate_count}] PROMOTED NEW v2 CHAMPION ({tot_g}g)! WR={wr*100:.1f}% vs {prev_champ_key} | "
                    f"BT_Elo={champ_elo:.1f} | uD1={ud1*100:.1f}% hs={hs*100:.1f}% realign={gate_res['a_realign_pct']*100:.2f}%",
                    flush=True,
                )
            else:
                if severe_drift:
                    drift_strikes += 1
                    print(
                        f"  [GATE #{gate_count}] SEVERE DRIFT strike {drift_strikes}/2 (WR={wr*100:.1f}%, uD1={ud1*100:.1f}%)",
                        flush=True,
                    )
                    if drift_strikes >= 2:
                        print(
                            f"  [ROLLBACK] 2 consecutive severe-drift gates -> snapping to v2 Champion + "
                            f"{cfg.rollback_warmup_iters}-iter AdamW warmup!",
                            flush=True,
                        )
                        restored, _ = TwilightStruggleV2Policy.load_checkpoint(str(champ_path), device="cpu")
                        policy.load_state_dict(restored.state_dict(), strict=True)
                        del restored
                        optimizer = torch.optim.AdamW(
                            build_v2_param_groups(policy, lr=cur_lr, weight_decay=cfg.weight_decay),
                            betas=(0.9, 0.95),
                        )
                        drift_strikes = 0
                        rollback_warmup_left = max(1, int(cfg.rollback_warmup_iters))
                else:
                    drift_strikes = 0
                    print(
                        f"  [GATE #{gate_count}] Kept Champion ({tot_g}g cand WR={wr*100:.1f}%, uD1={ud1*100:.1f}%, "
                        f"hs={hs*100:.1f}%, realign={gate_res['a_realign_pct']*100:.2f}%)",
                        flush=True,
                    )

            # Periodic objective external yardstick vs frozen v1 Champion (anchors Global BT Elo!)
            if (
                cfg.v1_bench_every_gates > 0
                and (gate_count % cfg.v1_bench_every_gates == 0)
                and cfg.v1_benchmark_ckpt
                and Path(cfg.v1_benchmark_ckpt).exists()
            ):
                champ_now, _ = TwilightStruggleV2Policy.load_checkpoint(str(champ_path), device=device)
                champ_now_eval = champ_now.create_rollout_shadow(device=device) if device.type == "cuda" else champ_now.eval()
                del champ_now
                v1_res = run_v2_arena(
                    agent_a=champ_now_eval,
                    agent_b=cfg.v1_benchmark_ckpt,
                    pairs=cfg.eval_pairs,
                    greedy=False,
                    temperature=1.0,
                    base_seed=20_000_000 + gate_count * 1000,
                    batch_size=min(40, cfg.eval_pairs * 2),
                    device=device,
                )
                vw = float(v1_res["a_wins"]) + 0.5 * float(v1_res["draws"])
                ckey = league.member_key(champ_iter)
                league.record_match(ckey, V1_ANCHOR_KEY, vw, int(v1_res["games"]))
                champ_elo = next((float(m["elo"]) for m in league.members if m["key"] == ckey), league.top_elo(fallback=champ_elo))
                champ_lg_path = str(league.league_dir / f"{ckey}.pt")
                if v1_bench_key and Path(champ_lg_path).exists():
                    try:
                        record_match_results(
                            [
                                {
                                    "a": champ_lg_path,
                                    "b": v1_bench_key,
                                    "wins_a": vw,
                                    "games": int(v1_res["games"]),
                                    "match_id": f"v2_vs_v1_baseline_{gate_count}",
                                }
                            ]
                        )
                    except Exception as exc:
                        print(f"[v2-ppo] Leaderboard v1-bench sync warning: {exc}", flush=True)
                print(
                    f"  [v2 Champ vs Frozen v1 Best ({anchor_elo:.0f}) ({v1_res['games']}g, T=1.0)] "
                    f"WR={v1_res['a_win_rate']*100:.1f}% (US {v1_res['a_win_rate_us']*100:.1f}% / "
                    f"USSR {v1_res['a_win_rate_ussr']*100:.1f}%) | BT_Elo={champ_elo:.1f} | "
                    f"uD1={v1_res['a_unforced_d1_pct']*100:.1f}% | realign={v1_res['a_realign_pct']*100:.2f}%",
                    flush=True,
                )
                del champ_now_eval
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        # 4. Sync live telemetry to `checkpoints/leaderboard.json` + atomic checkpoint & JSONL log
        try:
            r_tot_d1 = float(r_stats["unforced_d1_pct"] + r_stats["trapped_d1_pct"]) * 100.0
            rollout_payload = {
                "games": int(r_stats["games"]),
                "avg_turn": round(float(r_stats["avg_turn"]), 2),
                "roll_lg_wr": round(float(r_stats["league_wr"]) * 100.0, 1) if r_stats["league_wr"] is not None else None,
                "roll_us_wr": round(float(r_stats["self_us_wr"]) * 100.0, 1),
                "roll_ussr_wr": round(float(r_stats["self_ussr_wr"]) * 100.0, 1),
                "defcon1_pct": round(r_tot_d1, 1),
                "unforced_d1_pct": round(float(r_stats["unforced_d1_pct"]) * 100.0, 1),
                "forced_d1_pct": round(float(r_stats["forced_opp_d1_pct"]) * 100.0, 1),
                "held_sc_pct": round(float(r_stats["held_scoring_pct"]) * 100.0, 1),
                "vf_loss": round(float(p_stats["vf_loss"]), 4),
                "kl": round(float(p_stats["approx_kl"]), 4),
                "ent": round(float(p_stats["norm_ent"]), 4),
                "stop_reasons": r_stats["stop_reasons"],
            }
            update_active_run(
                status="RUNNING",
                stage="v2.1 Sequence PPO (196M)",
                round_num=it,
                total_rounds=max(1, cfg.target_games // max(1, cfg.games_per_iter)),
                message=(
                    f"Games {cum_games:,} | v2 BT Elo={champ_elo:.0f} (v1 Best={anchor_elo:.0f}) | "
                    f"seq={r_stats['avg_seq_len']:.0f}/{r_stats['max_seq_len']} | "
                    f"uD1={r_stats['unforced_d1_pct']*100:.1f}% realign={r_stats['realign_pct']*100:.2f}%"
                ),
                rollout_stats=rollout_payload,
            )
            record_rl_step(
                round_num=it,
                total_games=cum_games,
                games=int(r_stats["games"]),
                avg_turn=float(r_stats["avg_turn"]),
                avg_space_us=0.0,
                avg_space_ussr=0.0,
                stop_reasons=r_stats["stop_reasons"],
                roll_lg_wr=rollout_payload["roll_lg_wr"],
                roll_us_wr=rollout_payload["roll_us_wr"],
                roll_ussr_wr=rollout_payload["roll_ussr_wr"],
                defcon1_pct=rollout_payload["defcon1_pct"],
                unforced_d1_pct=rollout_payload["unforced_d1_pct"],
                forced_d1_pct=rollout_payload["forced_d1_pct"],
                held_sc_pct=rollout_payload["held_sc_pct"],
                vf_loss=rollout_payload["vf_loss"],
                kl=rollout_payload["kl"],
                ent=rollout_payload["ent"],
            )
        except Exception as exc:
            print(f"[v2-ppo] Leaderboard telemetry warning: {exc}", flush=True)

        policy.save_checkpoint(
            str(latest_path),
            extra_info={
                "iter": it,
                "cum_games": cum_games,
                "champ_iter": champ_iter,
                "champ_elo": champ_elo,
                "drift_strikes": drift_strikes,
                "rollback_warmup_left": rollback_warmup_left,
                "gate_count": gate_count,
            },
        )
        fd, tmp_opt = tempfile.mkstemp(prefix=".optim.", suffix=".pt", dir=str(save_dir))
        os.close(fd)
        try:
            torch.save(optimizer.state_dict(), tmp_opt)
            atomic_replace(tmp_opt, str(optim_path))
        except Exception:
            if os.path.exists(tmp_opt):
                try:
                    os.remove(tmp_opt)
                except OSError:
                    pass
            raise

        _append_jsonl(
            metrics_path,
            {
                "ts": time.time(),
                "iter": it,
                "cum_games": cum_games,
                "lr": cur_lr,
                "champ_elo": champ_elo,
                "elapsed_s": time.time() - t_iter0,
                "rollout": {k: v for k, v in r_stats.items() if k != "stop_reasons"},
                "ppo": p_stats,
                "gate": gate_res,
                "vs_v1_bench": v1_res,
            },
        )


__all__ = [
    "V1_ANCHOR_KEY",
    "V2CampaignConfig",
    "V2Top3League",
    "_merge_arena_results",
    "compute_damped_periodic_lr",
    "ppo_update_v2",
    "run_v2_ppo_campaign",
]
