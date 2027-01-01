"""v2 Batched GPU KV-Cache Rollout Collector, Sequence Collation & v2-vs-v1/v2 Arena.

Key design guarantees:
  1. 100% Uncapped Full-Game Causal Streams (Turn-1 Setup -> Turn-10 AR8):
     Every player maintains an independent `PlayerEventCursor` + hole-free `KVCache` stream
     that interleaves ALL visible events (both sides, incl. retroactively revealed Headlines)
     with exact per-decision Spatial Board-Hand states.
  2. Exact Rollout <-> PPO Parity:
     Every decision taken by a v2 policy produces a matching `tok_is_dec=True` entry in its
     `V2Trajectory`, guaranteeing bit-exact alignment with `TwilightStruggleV2Policy.forward_sequence`.
  3. Direct Head-to-Head Arena (`run_v2_arena`):
     Supports `v2 vs v2`, `v2 vs v1` (e.g. frozen `1854` v1 Champion), and `v2 vs heuristic/heldout_gm`
     on exact paired US/USSR mirror seeds with full DEFCON/style telemetry.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from encoding.action_space import (
    ACT_OP_COUP,
    ACT_OP_INFLUENCE,
    ACT_OP_REALIGN,
)
from encoding.vectorizer import HIST_LEN, OPP_MODE_DIM, encode_actor_obs
from engine.board import Side
from engine.fsm import TwilightStruggleEnv
from engine.state import DecisionType, GameState, WinReason
from eval.defcon_classifier import (
    classify_defcon_suicide,
    classify_stop_reason,
    empty_stop_reasons,
)
from model.heuristics import (
    STYLE_PROFILES,
    heuristic_action_scores,
    heuristic_v2_action_scores,
    heuristic_v3_action_scores,
    style_bot_action_scores,
)
from model.hf_policy import TwilightStruggleLLMPolicy
from model.inference import batched_policy_step, resolve_device
from training.common import (
    STEP_KIND_CLEAN_OPP_UNTRAINED,
    STEP_KIND_CLEAN_TRAIN,
    STEP_KIND_EXPLORE_EPS,
    STEP_KIND_EXPLORE_TEMP,
    assign_mirror_pair_modes,
    tempered_masked_logits,
)
from training.rewards import (
    RewardConfig,
    assign_player_trajectory_rewards,
    board_potential,
)
from v2.action_space import NUM_ACTIONS_V2, step_env_v2
from v2.model import KVCache, TwilightStruggleV2Policy
from v2.vectorizer import (
    PlayerEventCursor,
    encode_v2_obs,
    resolve_opp_bucket_idx,
    vectorize_critic_extra,
)


@dataclass
class V2Trajectory:
    """One complete uncapped single-player decision+event trajectory for parallel sequence PPO or distillation."""

    tok_is_dec: np.ndarray        # [L] bool
    ev_act_ids: np.ndarray        # [L] int16 (0..774)
    ev_sides: np.ndarray          # [L] uint8 (0..2)
    tok_turns: np.ndarray         # [L] uint8 (0..10)
    tok_ars: np.ndarray           # [L] uint8 (0..8)
    tok_dec_types: np.ndarray     # [L] uint8 (0..13)

    dec_states: np.ndarray        # [D, 3856] float32
    dec_legal_masks: np.ndarray   # [D, 774] bool
    dec_critic_extra: np.ndarray  # [D, 228] float32
    dec_actions: np.ndarray       # [D] int64
    dec_old_logp: np.ndarray      # [D] float32
    dec_old_values: np.ndarray    # [D] float32
    dec_returns: np.ndarray       # [D] float32
    dec_advantages: np.ndarray    # [D] float32
    dec_is_explore: np.ndarray    # [D] bool

    side: int                     # 0=US, 1=USSR
    opp_bucket: int               # 0..OPP_MODE_DIM-1

    # Detached off-policy behavior IS weight `clip(pi_old / mu, 0.05, 1.0)` (exact 1.0 on clean steps)
    dec_beh_weight: Optional[np.ndarray] = None      # [D] float32

    # Optional soft distillation targets (used only by v2/distill.py)
    dec_soft_probs: Optional[np.ndarray] = None      # [D, 774] float32
    dec_teacher_value: Optional[np.ndarray] = None   # [D] float32
    dec_pol_weight: Optional[np.ndarray] = None      # [D] float32 (1.0 normal, 0.0 on losing override)

    @property
    def seq_len(self) -> int:
        return int(self.tok_is_dec.shape[0])

    @property
    def num_decisions(self) -> int:
        return int(self.dec_states.shape[0])


def collate_v2_trajectories(
    trajs: List[V2Trajectory],
    device: torch.device,
    include_ppo_fields: bool = True,
    include_distill_fields: bool = False,
) -> Dict[str, torch.Tensor]:
    """Pack `B` variable-length `V2Trajectory` objects into right-padded GPU tensors for `forward_sequence`."""
    B = len(trajs)
    assert B > 0
    L_max = max(t.seq_len for t in trajs)

    tok_is_dec = np.zeros((B, L_max), dtype=bool)
    ev_act_ids = np.full((B, L_max), NUM_ACTIONS_V2, dtype=np.int64)
    ev_sides = np.zeros((B, L_max), dtype=np.int64)
    tok_turns = np.zeros((B, L_max), dtype=np.int64)
    tok_ars = np.zeros((B, L_max), dtype=np.int64)
    tok_dec_types = np.zeros((B, L_max), dtype=np.int64)

    for b, tr in enumerate(trajs):
        L = tr.seq_len
        tok_is_dec[b, :L] = tr.tok_is_dec
        ev_act_ids[b, :L] = tr.ev_act_ids
        ev_sides[b, :L] = tr.ev_sides
        tok_turns[b, :L] = tr.tok_turns
        tok_ars[b, :L] = tr.tok_ars
        tok_dec_types[b, :L] = tr.tok_dec_types

    pin = device.type == "cuda"

    def _to_dev(arr: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        t = torch.as_tensor(arr, dtype=dtype)
        if pin:
            return t.pin_memory().to(device, non_blocking=True)
        return t.to(device)

    batch: Dict[str, torch.Tensor] = {
        "tok_is_dec": _to_dev(tok_is_dec, torch.bool),
        "ev_act_ids": _to_dev(ev_act_ids, torch.long),
        "ev_sides": _to_dev(ev_sides, torch.long),
        "tok_turns": _to_dev(tok_turns, torch.long),
        "tok_ars": _to_dev(tok_ars, torch.long),
        "tok_dec_types": _to_dev(tok_dec_types, torch.long),
        "dec_states": _to_dev(np.concatenate([t.dec_states for t in trajs], axis=0), torch.float32),
        "dec_legal_masks": _to_dev(np.concatenate([t.dec_legal_masks for t in trajs], axis=0), torch.bool),
        "dec_critic_extra": _to_dev(np.concatenate([t.dec_critic_extra for t in trajs], axis=0), torch.float32),
    }
    if include_ppo_fields:
        batch["dec_actions"] = _to_dev(np.concatenate([t.dec_actions for t in trajs], axis=0), torch.long)
        batch["dec_old_logp"] = _to_dev(np.concatenate([t.dec_old_logp for t in trajs], axis=0), torch.float32)
        batch["dec_old_values"] = _to_dev(np.concatenate([t.dec_old_values for t in trajs], axis=0), torch.float32)
        batch["dec_returns"] = _to_dev(np.concatenate([t.dec_returns for t in trajs], axis=0), torch.float32)
        batch["dec_advantages"] = _to_dev(np.concatenate([t.dec_advantages for t in trajs], axis=0), torch.float32)
        batch["dec_is_explore"] = _to_dev(np.concatenate([t.dec_is_explore for t in trajs], axis=0), torch.bool)
        beh_ws = [
            t.dec_beh_weight if t.dec_beh_weight is not None else np.ones(t.num_decisions, dtype=np.float32)
            for t in trajs
        ]
        batch["dec_beh_weight"] = _to_dev(np.concatenate(beh_ws, axis=0), torch.float32)
    if include_distill_fields:
        batch["dec_actions"] = _to_dev(np.concatenate([t.dec_actions for t in trajs], axis=0), torch.long)
        if all(t.dec_soft_probs is not None for t in trajs):
            batch["dec_soft_probs"] = _to_dev(
                np.concatenate([t.dec_soft_probs for t in trajs], axis=0), torch.float32  # type: ignore[arg-type]
            )
        if all(t.dec_teacher_value is not None for t in trajs):
            batch["dec_teacher_value"] = _to_dev(
                np.concatenate([t.dec_teacher_value for t in trajs], axis=0), torch.float32  # type: ignore[arg-type]
            )
        pol_ws = [
            t.dec_pol_weight if t.dec_pol_weight is not None else np.ones(t.num_decisions, dtype=np.float32)
            for t in trajs
        ]
        batch["dec_pol_weight"] = _to_dev(np.concatenate(pol_ws, axis=0), torch.float32)
    return batch


def _pack_kv_step_batch(
    events_list: List[List[Tuple[int, int, int, int, int]]],
    states_list: List[np.ndarray],
    masks_list: List[np.ndarray],
    meta_list: List[Tuple[int, int, int]],
    critic_extra_list: Optional[List[np.ndarray]],
    device: torch.device,
) -> Dict[str, Optional[torch.Tensor]]:
    """Pack per-stream event bursts + decision obs into contiguous GPU tensors for `model.step_kv`."""
    B = len(states_list)
    ev_counts_np = np.array([len(evs) for evs in events_list], dtype=np.int64)
    E_max = int(ev_counts_np.max()) if B > 0 else 0

    ev_act = np.full((B, E_max), NUM_ACTIONS_V2, dtype=np.int64)
    ev_side = np.zeros((B, E_max), dtype=np.int64)
    ev_turn = np.zeros((B, E_max), dtype=np.int64)
    ev_ar = np.zeros((B, E_max), dtype=np.int64)
    ev_dt = np.zeros((B, E_max), dtype=np.int64)
    for b, evs in enumerate(events_list):
        for j, (aid, side_i, t_i, ar_i, dt_i) in enumerate(evs):
            ev_act[b, j] = aid
            ev_side[b, j] = side_i
            ev_turn[b, j] = t_i
            ev_ar[b, j] = ar_i
            ev_dt[b, j] = dt_i

    dec_turns = np.array([m[0] for m in meta_list], dtype=np.int64)
    dec_ars = np.array([m[1] for m in meta_list], dtype=np.int64)
    dec_dts = np.array([m[2] for m in meta_list], dtype=np.int64)

    return {
        "ev_act_ids": torch.as_tensor(ev_act, dtype=torch.long, device=device),
        "ev_sides": torch.as_tensor(ev_side, dtype=torch.long, device=device),
        "ev_turns": torch.as_tensor(ev_turn, dtype=torch.long, device=device),
        "ev_ars": torch.as_tensor(ev_ar, dtype=torch.long, device=device),
        "ev_dec_types": torch.as_tensor(ev_dt, dtype=torch.long, device=device),
        "ev_counts": torch.as_tensor(ev_counts_np, dtype=torch.long, device=device),
        "dec_states": torch.as_tensor(np.stack(states_list, axis=0), dtype=torch.float32, device=device),
        "dec_turns": torch.as_tensor(dec_turns, dtype=torch.long, device=device),
        "dec_ars": torch.as_tensor(dec_ars, dtype=torch.long, device=device),
        "dec_types": torch.as_tensor(dec_dts, dtype=torch.long, device=device),
        "dec_legal_masks": torch.as_tensor(np.stack(masks_list, axis=0), dtype=torch.bool, device=device),
        "dec_critic_extra": (
            torch.as_tensor(np.stack(critic_extra_list, axis=0), dtype=torch.float32, device=device)
            if critic_extra_list is not None
            else None
        ),
    }


def sample_v2_behavior_actions(
    masked_logits: torch.Tensor,
    mask: torch.Tensor,
    step_kind: Optional[torch.Tensor] = None,
    rollout_temp: float = 1.0,
    explore_eps: float = 0.01,
    explore_temp: float = 1.25,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Branchless GPU sampler returning `(action, mu_logp, pi_logp)` with exact behavior probabilities!

    - On clean steps (`STEP_KIND_CLEAN_TRAIN`, `STEP_KIND_CLEAN_OPP_UNTRAINED`): `mu == pi_old` identically
      (`mu_logp == pi_logp` bit-for-bit!).
    - On `STEP_KIND_EXPLORE_TEMP`: `mu = softmax(logits / explore_temp)`.
    - On `STEP_KIND_EXPLORE_EPS`: `mu = (1 - eps) * pi_old + eps * Uniform(legal)` (exact mixture!).
    Returning exact `mu_logp` eliminates off-policy gradient inflation on rare random probes and feeds
    exact V-trace trace-cutting weights `c_t = min(1, pi_old / mu)` into GAE!
    """
    pi_logits = tempered_masked_logits(masked_logits, mask, rollout_temp)
    pi_log_probs = F.log_softmax(pi_logits, dim=-1)
    pi_probs = F.softmax(pi_logits, dim=-1) * mask.float()
    pi_probs = pi_probs / pi_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    if step_kind is None:
        act_t = torch.distributions.Categorical(probs=pi_probs).sample()
        pi_lp = pi_log_probs.gather(1, act_t.unsqueeze(1)).squeeze(1)
        return act_t, pi_lp, pi_lp

    mu_probs = pi_probs
    if explore_temp != rollout_temp:
        t_logits = tempered_masked_logits(masked_logits, mask, explore_temp)
        t_probs = F.softmax(t_logits, dim=-1) * mask.float()
        t_probs = t_probs / t_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        is_temp = (step_kind == STEP_KIND_EXPLORE_TEMP).unsqueeze(-1)
        mu_probs = torch.where(is_temp, t_probs, mu_probs)

    if explore_eps > 0.0:
        eps = float(explore_eps)
        n_leg = mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        unif = mask.float() / n_leg
        eps_probs = (1.0 - eps) * pi_probs + eps * unif
        is_eps = (step_kind == STEP_KIND_EXPLORE_EPS).unsqueeze(-1)
        mu_probs = torch.where(is_eps, eps_probs, mu_probs)

    mu_probs = (mu_probs * mask.float())
    mu_probs = mu_probs / mu_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    act_t = torch.distributions.Categorical(probs=mu_probs).sample()
    pi_lp = pi_log_probs.gather(1, act_t.unsqueeze(1)).squeeze(1)
    mu_p_act = mu_probs.gather(1, act_t.unsqueeze(1)).squeeze(1).clamp_min(1e-12)
    mu_lp_raw = torch.log(mu_p_act)

    is_clean = (step_kind != STEP_KIND_EXPLORE_EPS) & (step_kind != STEP_KIND_EXPLORE_TEMP)
    mu_lp = torch.where(is_clean, pi_lp, mu_lp_raw)
    return act_t, mu_lp, pi_lp


@dataclass
class _PlayerBuffer:
    side: Side
    stream_id: int
    trained: bool
    step_kind: int
    opp_bucket: int
    cursor: PlayerEventCursor = field(init=False)

    tok_is_dec: List[bool] = field(default_factory=list)
    ev_act_ids: List[int] = field(default_factory=list)
    ev_sides: List[int] = field(default_factory=list)
    tok_turns: List[int] = field(default_factory=list)
    tok_ars: List[int] = field(default_factory=list)
    tok_dec_types: List[int] = field(default_factory=list)

    dec_states: List[np.ndarray] = field(default_factory=list)
    dec_masks: List[np.ndarray] = field(default_factory=list)
    dec_cextras: List[np.ndarray] = field(default_factory=list)
    dec_actions: List[int] = field(default_factory=list)
    dec_mu_logps: List[float] = field(default_factory=list)
    dec_pi_logps: List[float] = field(default_factory=list)
    dec_values: List[float] = field(default_factory=list)
    dec_potentials: List[float] = field(default_factory=list)
    dec_is_explore: List[bool] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.cursor = PlayerEventCursor(self.side)

    def append_decision(
        self,
        events: List[Tuple[int, int, int, int, int]],
        state_vec: np.ndarray,
        mask: np.ndarray,
        meta: Tuple[int, int, int],
        critic_extra: np.ndarray,
        action_id: int,
        mu_logp: float,
        pi_logp: float,
        old_value: float,
        potential: float,
        is_explore: bool,
    ) -> None:
        if not self.trained:
            return
        for aid, side_i, t_i, ar_i, dt_i in events:
            self.tok_is_dec.append(False)
            self.ev_act_ids.append(aid)
            self.ev_sides.append(side_i)
            self.tok_turns.append(t_i)
            self.tok_ars.append(ar_i)
            self.tok_dec_types.append(dt_i)
        self.tok_is_dec.append(True)
        self.ev_act_ids.append(NUM_ACTIONS_V2)
        self.ev_sides.append(0)
        self.tok_turns.append(meta[0])
        self.tok_ars.append(meta[1])
        self.tok_dec_types.append(meta[2])

        self.dec_states.append(state_vec)
        self.dec_masks.append(mask)
        self.dec_cextras.append(critic_extra)
        self.dec_actions.append(action_id)
        self.dec_mu_logps.append(mu_logp)
        self.dec_pi_logps.append(pi_logp)
        self.dec_values.append(old_value)
        self.dec_potentials.append(potential)
        self.dec_is_explore.append(is_explore)

    def finalize_trajectory(
        self,
        final_state: GameState,
        reward_cfg: RewardConfig,
        pbrs_anneal: float,
        gae_gamma: float,
        gae_lam: float,
    ) -> Optional[V2Trajectory]:
        D = len(self.dec_actions)
        if not self.trained or D == 0:
            return None
        rewards = assign_player_trajectory_rewards(
            potentials=self.dec_potentials,
            action_blunders=[0.0] * D,
            final_state=final_state,
            player=self.side,
            cfg=reward_cfg,
            pbrs_anneal=pbrs_anneal,
        )
        vals = np.asarray(self.dec_values, dtype=np.float32)
        rews = np.asarray(rewards, dtype=np.float32)
        mu_lps = np.asarray(self.dec_mu_logps, dtype=np.float32)
        pi_lps = np.asarray(self.dec_pi_logps, dtype=np.float32)

        # Exact V-trace importance-clipped GAE & critic return targets:
        #   - On clean on-policy steps (`pi == mu`), rho_t = c_t = 1.0 -> bit-exact standard GAE!
        #   - On off-policy explore blunders (`pi_old << mu`), rho_t = c_t = min(1, pi_old/mu) cuts
        #     the backward trace cleanly so random Turn-5 probes never poison Turn-1 clean moves!
        log_iw = np.clip(pi_lps - mu_lps, -20.0, 20.0)
        rho = np.minimum(1.0, np.exp(log_iw)).astype(np.float32)
        c_trace = rho
        # Detached off-policy behavior IS weight for factored PPO surrogate:
        #   w_beh * min(r_theta * A, clip(r_theta, 1-c_lo, 1+c_hi) * A) with r_theta = pi_theta / pi_old!
        # Always exact 1.0 on clean steps; prevents step-0 clipping dead-zones on explore_eps & explore_temp!
        beh_weight = np.clip(rho, 0.05, 1.0).astype(np.float32)
        is_exp_arr = np.asarray(self.dec_is_explore, dtype=bool)
        beh_weight = np.where(is_exp_arr, beh_weight, np.ones_like(beh_weight))

        advs = np.zeros(D, dtype=np.float32)
        vs_minus_v = np.zeros(D, dtype=np.float32)
        next_vs_delta = 0.0
        for t in range(D - 1, -1, -1):
            next_v = 0.0 if t == D - 1 else float(vals[t + 1])
            td = float(rews[t]) + gae_gamma * next_v - float(vals[t])
            # Policy advantage at step t sees its own immediate TD + cut downstream V-trace bootstrap
            advs[t] = td + gae_gamma * gae_lam * next_vs_delta
            # V-trace critic residual cuts BOTH current off-policy action and downstream trace
            cur_vs_delta = float(rho[t]) * td + gae_gamma * gae_lam * float(c_trace[t]) * next_vs_delta
            vs_minus_v[t] = cur_vs_delta
            next_vs_delta = cur_vs_delta
        rets = vals + vs_minus_v
        return V2Trajectory(
            tok_is_dec=np.asarray(self.tok_is_dec, dtype=bool),
            ev_act_ids=np.asarray(self.ev_act_ids, dtype=np.int16),
            ev_sides=np.asarray(self.ev_sides, dtype=np.uint8),
            tok_turns=np.asarray(self.tok_turns, dtype=np.uint8),
            tok_ars=np.asarray(self.tok_ars, dtype=np.uint8),
            tok_dec_types=np.asarray(self.tok_dec_types, dtype=np.uint8),
            dec_states=np.stack(self.dec_states, axis=0).astype(np.float32),
            dec_legal_masks=np.stack(self.dec_masks, axis=0).astype(bool),
            dec_critic_extra=np.stack(self.dec_cextras, axis=0).astype(np.float32),
            dec_actions=np.asarray(self.dec_actions, dtype=np.int64),
            dec_old_logp=pi_lps,
            dec_old_values=vals,
            dec_returns=rets.astype(np.float32),
            dec_advantages=advs,
            dec_is_explore=is_exp_arr,
            side=int(self.side),
            opp_bucket=int(self.opp_bucket),
            dec_beh_weight=beh_weight,
        )


def normalize_v2_trajectory_advantages(trajs: List[V2Trajectory]) -> None:
    """In-place per-(side, opp_bucket) advantage normalization anchored strictly on clean on-policy steps."""
    if not trajs:
        return
    adv_all = np.concatenate([t.dec_advantages for t in trajs], axis=0)
    is_us = np.concatenate([np.full(t.num_decisions, t.side == 0, dtype=bool) for t in trajs], axis=0)
    buckets = np.concatenate([np.full(t.num_decisions, t.opp_bucket, dtype=np.int64) for t in trajs], axis=0)
    is_exp = np.concatenate([t.dec_is_explore for t in trajs], axis=0)
    clean_all = ~is_exp

    norm_adv = adv_all.copy()
    for side_mask in (is_us, ~is_us):
        if side_mask.sum() <= 1:
            continue
        side_ref = side_mask & clean_all
        if side_ref.sum() < 16:
            side_ref = side_mask
        side_std = float(norm_adv[side_ref].std())
        std_floor = max(1e-8, 0.5 * side_std)
        unhandled = side_mask.copy()
        for b_id in range(OPP_MODE_DIM):
            cell = side_mask & (buckets == b_id)
            if cell.sum() >= 64:
                c_ref = cell & clean_all
                if c_ref.sum() < 16:
                    c_ref = cell
                ref_adv = norm_adv[c_ref]
                norm_adv[cell] = (norm_adv[cell] - ref_adv.mean()) / (max(float(ref_adv.std()), std_floor) + 1e-8)
                unhandled &= ~cell
        if unhandled.sum() > 1:
            u_ref = unhandled & clean_all
            if u_ref.sum() < 16:
                u_ref = unhandled
            ref_u = norm_adv[u_ref]
            norm_adv[unhandled] = (norm_adv[unhandled] - ref_u.mean()) / (max(float(ref_u.std()), std_floor) + 1e-8)

    offset = 0
    for t in trajs:
        d = t.num_decisions
        t.dec_advantages = norm_adv[offset : offset + d].astype(np.float32)
        offset += d


@torch.inference_mode()
def collect_v2_rollouts(
    policy: TwilightStruggleV2Policy,
    league_opp_policy: Optional[TwilightStruggleV2Policy],
    device: torch.device,
    num_games: int = 256,
    batch_envs: int = 64,
    rollout_temp: float = 1.0,
    seed_offset: int = 1_000_000,
    league_frac: float = 0.05,
    explore_eps_frac: float = 0.05,
    explore_eps: float = 0.01,
    explore_temp_frac: float = 0.05,
    explore_temp: float = 1.25,
    reward_cfg: RewardConfig = RewardConfig(),
    pbrs_anneal: float = 0.0,
    gae_gamma: float = 0.999,
    gae_lam: float = 0.994,
    init_kv_cap: int = 256,
) -> Tuple[List[V2Trajectory], Dict[str, Any]]:
    """Collect `num_games` paired-mirror v2 self-play / league / explore rollouts via batched GPU KV-cache."""
    policy.eval()
    if league_opp_policy is not None:
        league_opp_policy.eval()
    else:
        league_frac = 0.0

    use_bf16 = (device.type == "cuda") and torch.cuda.is_bf16_supported()
    kv_dtype = torch.bfloat16 if use_bf16 else torch.float32

    modes, learner_sides = assign_mirror_pair_modes(
        num_games=num_games,
        heuristic_frac=0.0,
        opp_frac=league_frac,
        opp_label="league",
        explore_eps_frac=explore_eps_frac,
        explore_temp_frac=explore_temp_frac,
    )

    n_slots = min(batch_envs, num_games)
    # 2 streams per env slot (US = 2*slot, USSR = 2*slot + 1)
    learner_cache = policy.allocate_kv_cache(pool_size=2 * n_slots, init_cap=init_kv_cap, device=device, dtype=kv_dtype)
    # Compact free-list opp_cache sized strictly for concurrent league games (saves ~2.7 GB VRAM at league_frac=5%!)
    n_league_total = sum(1 for m in modes if m == "league")
    opp_pool_size = min(n_slots, max(4, math.ceil(n_slots * league_frac) + 4, min(n_slots, n_league_total))) if (league_opp_policy is not None and n_league_total > 0) else 0
    opp_cache: Optional[KVCache] = (
        league_opp_policy.allocate_kv_cache(pool_size=opp_pool_size, init_cap=init_kv_cap, device=device, dtype=kv_dtype)
        if (league_opp_policy is not None and opp_pool_size > 0)
        else None
    )
    free_opp_streams: List[int] = list(range(opp_pool_size - 1, -1, -1))

    trajectories: List[V2Trajectory] = []
    stats = {
        "games": 0,
        "self_games": 0,
        "self_us_wins": 0,
        "self_ussr_wins": 0,
        "league_games": 0,
        "league_wins": 0,
        "league_draws": 0,
        "explore_eps_games": 0,
        "explore_temp_games": 0,
        "unforced_d1": 0,
        "trapped_d1": 0,
        "forced_opp_d1": 0,
        "held_scoring": 0,
        "total_turns": 0,
        "op_choices": 0,
        "inf_choices": 0,
        "coup_choices": 0,
        "realign_choices": 0,
        "stop_reasons": empty_stop_reasons(),
    }

    active_games: List[Optional[Dict[str, Any]]] = [None] * n_slots
    next_game_idx = 0

    def _spawn_into_slot(slot_i: int) -> bool:
        nonlocal next_game_idx, opp_cache
        if next_game_idx >= num_games:
            active_games[slot_i] = None
            return False
        g_idx = next_game_idx
        next_game_idx += 1
        seed = seed_offset + (g_idx // 2)
        mode = modes[g_idx]
        l_side = learner_sides[g_idx]
        env = TwilightStruggleEnv(seed=seed)

        opp_bucket = resolve_opp_bucket_idx("self" if mode != "league" else "league", None)
        bufs: Dict[Side, _PlayerBuffer] = {}
        reset_l_ids: List[int] = []
        reset_o_ids: List[int] = []
        opp_stream_id: Optional[int] = None

        for s in (Side.US, Side.USSR):
            s_i = int(s)
            if mode == "self":
                sid = 2 * slot_i + s_i
                reset_l_ids.append(sid)
                bufs[s] = _PlayerBuffer(s, sid, trained=True, step_kind=STEP_KIND_CLEAN_TRAIN, opp_bucket=opp_bucket)
            elif mode == "league":
                if s == l_side:
                    sid = 2 * slot_i + s_i
                    reset_l_ids.append(sid)
                    bufs[s] = _PlayerBuffer(s, sid, trained=True, step_kind=STEP_KIND_CLEAN_TRAIN, opp_bucket=opp_bucket)
                else:
                    if not free_opp_streams:
                        # Rare burst of concurrent league games exceeding compact pool -> expand cleanly once
                        assert opp_cache is not None and league_opp_policy is not None
                        old_p = int(opp_cache.k.shape[1])
                        new_p = min(n_slots, old_p + 4)
                        new_cache = league_opp_policy.allocate_kv_cache(
                            pool_size=new_p, init_cap=opp_cache.cap, device=device, dtype=kv_dtype
                        )
                        new_cache.k[:, :old_p] = opp_cache.k
                        new_cache.v[:, :old_p] = opp_cache.v
                        new_cache.lengths[:old_p] = opp_cache.lengths
                        opp_cache = new_cache
                        free_opp_streams.extend(range(new_p - 1, old_p - 1, -1))
                    opp_stream_id = free_opp_streams.pop()
                    reset_o_ids.append(opp_stream_id)
                    bufs[s] = _PlayerBuffer(s, opp_stream_id, trained=False, step_kind=STEP_KIND_CLEAN_OPP_UNTRAINED, opp_bucket=opp_bucket)
            elif mode in ("explore_eps", "explore_temp"):
                sid = 2 * slot_i + s_i
                reset_l_ids.append(sid)
                if s == l_side:
                    sk = STEP_KIND_EXPLORE_EPS if mode == "explore_eps" else STEP_KIND_EXPLORE_TEMP
                    bufs[s] = _PlayerBuffer(s, sid, trained=True, step_kind=sk, opp_bucket=opp_bucket)
                else:
                    bufs[s] = _PlayerBuffer(s, sid, trained=False, step_kind=STEP_KIND_CLEAN_OPP_UNTRAINED, opp_bucket=opp_bucket)
            else:
                raise ValueError(f"Unsupported v2 rollout mode: {mode}")

        if reset_l_ids:
            learner_cache.reset_streams(torch.tensor(reset_l_ids, dtype=torch.long, device=device))
        if reset_o_ids and opp_cache is not None:
            opp_cache.reset_streams(torch.tensor(reset_o_ids, dtype=torch.long, device=device))

        active_games[slot_i] = {
            "env": env,
            "mode": mode,
            "learner_side": l_side,
            "bufs": bufs,
            "opp_bucket": opp_bucket,
            "opp_stream_id": opp_stream_id,
        }
        return True

    for s_i in range(n_slots):
        _spawn_into_slot(s_i)

    def _finish_slot(slot_i: int) -> None:
        g = active_games[slot_i]
        assert g is not None
        if g.get("opp_stream_id") is not None:
            free_opp_streams.append(int(g["opp_stream_id"]))
        st = g["env"].state
        mode = g["mode"]
        l_side: Optional[Side] = g["learner_side"]
        stats["games"] += 1
        stats["total_turns"] += int(st.turn)

        # Classify DEFCON suicide ONCE (unpacking 3-tuple `(loser, trigger_actor, is_forced_trap)`!)
        is_forced_d1 = False
        if st.win_reason == WinReason.DEFCON_SUICIDE:
            _, _, is_forced_d1 = classify_defcon_suicide(st)
            sr = "DEFCON_FORCED" if is_forced_d1 else "DEFCON_UNFORCED"
        else:
            sr = classify_stop_reason(st)
        stats["stop_reasons"][sr] = stats["stop_reasons"].get(sr, 0) + 1

        if mode == "self":
            stats["self_games"] += 1
            if st.winner == Side.US:
                stats["self_us_wins"] += 1
            elif st.winner == Side.USSR:
                stats["self_ussr_wins"] += 1
        elif mode == "league":
            stats["league_games"] += 1
            if st.winner == l_side:
                stats["league_wins"] += 1
            elif st.winner == Side.NEUTRAL:
                stats["league_draws"] += 1
        elif mode == "explore_eps":
            stats["explore_eps_games"] += 1
        elif mode == "explore_temp":
            stats["explore_temp_games"] += 1

        # Exact DEFCON / Held-Scoring telemetry attributed to trained side(s)
        tracked_sides = (Side.US, Side.USSR) if mode == "self" else ((l_side,) if l_side is not None else ())
        if st.win_reason == WinReason.DEFCON_SUICIDE and st.defcon_suicide_player is not None:
            if st.defcon_suicide_player in tracked_sides:
                if is_forced_d1:
                    stats["trapped_d1"] += 1
                else:
                    stats["unforced_d1"] += 1
            elif is_forced_d1:
                stats["forced_opp_d1"] += 1
        elif st.win_reason == WinReason.HELD_SCORING_CARD:
            if st.held_scoring_player in tracked_sides or (st.held_scoring_player is None and len(tracked_sides) > 0):
                stats["held_scoring"] += 1

        for s in (Side.US, Side.USSR):
            tr = g["bufs"][s].finalize_trajectory(st, reward_cfg, pbrs_anneal, gae_gamma, gae_lam)
            if tr is not None:
                trajectories.append(tr)

        _spawn_into_slot(slot_i)

    while True:
        learner_items: List[Tuple[int, Side, _PlayerBuffer, List[Tuple[int, int, int, int, int]], np.ndarray, np.ndarray, Tuple[int, int, int], np.ndarray, float]] = []
        opp_items: List[Tuple[int, Side, _PlayerBuffer, List[Tuple[int, int, int, int, int]], np.ndarray, np.ndarray, Tuple[int, int, int]]] = []

        for slot_i in range(n_slots):
            g = active_games[slot_i]
            if g is None:
                continue
            env: TwilightStruggleEnv = g["env"]
            st = env.state
            if st.game_over or st.current_decision is None:
                _finish_slot(slot_i)
                continue

            actor = st.active_player
            buf: _PlayerBuffer = g["bufs"][actor]
            evs = buf.cursor.pop_new_events(st)
            vec, mask, meta = encode_v2_obs(st, observer=actor)

            if g["mode"] == "league" and actor != g["learner_side"]:
                opp_items.append((slot_i, actor, buf, evs, vec, mask, meta))
            else:
                ce = vectorize_critic_extra(st, observer=actor, opp_bucket_idx=buf.opp_bucket)
                pot = board_potential(st, actor) if pbrs_anneal > 0.0 else 0.0
                learner_items.append((slot_i, actor, buf, evs, vec, mask, meta, ce, pot))

        if not learner_items and not opp_items:
            if all(g is None for g in active_games):
                break
            continue

        # 1. Batched GPU KV-cache step for learner streams
        if learner_items:
            s_ids = torch.tensor([it[2].stream_id for it in learner_items], dtype=torch.long, device=device)
            sk_t = torch.tensor([it[2].step_kind for it in learner_items], dtype=torch.long, device=device)
            packed = _pack_kv_step_batch(
                events_list=[it[3] for it in learner_items],
                states_list=[it[4] for it in learner_items],
                masks_list=[it[5] for it in learner_items],
                meta_list=[it[6] for it in learner_items],
                critic_extra_list=[it[7] for it in learner_items],
                device=device,
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = policy.step_kv(
                    cache=learner_cache,
                    stream_ids=s_ids,
                    ev_act_ids=packed["ev_act_ids"],          # type: ignore[arg-type]
                    ev_sides=packed["ev_sides"],              # type: ignore[arg-type]
                    ev_turns=packed["ev_turns"],              # type: ignore[arg-type]
                    ev_ars=packed["ev_ars"],                  # type: ignore[arg-type]
                    ev_dec_types=packed["ev_dec_types"],      # type: ignore[arg-type]
                    ev_counts=packed["ev_counts"],            # type: ignore[arg-type]
                    dec_states=packed["dec_states"],          # type: ignore[arg-type]
                    dec_turns=packed["dec_turns"],            # type: ignore[arg-type]
                    dec_ars=packed["dec_ars"],                # type: ignore[arg-type]
                    dec_types=packed["dec_types"],            # type: ignore[arg-type]
                    dec_legal_masks=packed["dec_legal_masks"],  # type: ignore[arg-type]
                    dec_critic_extra=packed["dec_critic_extra"],
                    policy_only=False,
                )
            act_t, mu_lp_t, pi_lp_t = sample_v2_behavior_actions(
                masked_logits=out.masked_logits,
                mask=packed["dec_legal_masks"],  # type: ignore[arg-type]
                step_kind=sk_t,
                rollout_temp=rollout_temp,
                explore_eps=explore_eps,
                explore_temp=explore_temp,
            )
            acts_cpu = act_t.tolist()
            mu_lps_cpu = mu_lp_t.tolist()
            pi_lps_cpu = pi_lp_t.tolist()
            vals_cpu = out.value.tolist()

            for idx, (slot_i, actor, buf, evs, vec, mask, meta, ce, pot) in enumerate(learner_items):
                act = int(acts_cpu[idx])
                g = active_games[slot_i]
                assert g is not None
                st = g["env"].state
                if buf.trained and st.current_decision is not None and st.current_decision.decision_type == DecisionType.CHOOSE_OP_TYPE:
                    stats["op_choices"] += 1
                    if act == ACT_OP_INFLUENCE:
                        stats["inf_choices"] += 1
                    elif act == ACT_OP_COUP:
                        stats["coup_choices"] += 1
                    elif act == ACT_OP_REALIGN:
                        stats["realign_choices"] += 1
                is_exp = buf.step_kind in (STEP_KIND_EXPLORE_EPS, STEP_KIND_EXPLORE_TEMP)
                buf.append_decision(
                    events=evs,
                    state_vec=vec,
                    mask=mask,
                    meta=meta,
                    critic_extra=ce,
                    action_id=act,
                    mu_logp=float(mu_lps_cpu[idx]),
                    pi_logp=float(pi_lps_cpu[idx]),
                    old_value=float(vals_cpu[idx]),
                    potential=pot,
                    is_explore=is_exp,
                )
                _, done = step_env_v2(g["env"], act)
                if done:
                    _finish_slot(slot_i)

        # 2. Batched GPU KV-cache step for league opponent streams
        if opp_items and league_opp_policy is not None and opp_cache is not None:
            s_ids = torch.tensor([it[2].stream_id for it in opp_items], dtype=torch.long, device=device)
            packed = _pack_kv_step_batch(
                events_list=[it[3] for it in opp_items],
                states_list=[it[4] for it in opp_items],
                masks_list=[it[5] for it in opp_items],
                meta_list=[it[6] for it in opp_items],
                critic_extra_list=None,
                device=device,
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out_o = league_opp_policy.step_kv(
                    cache=opp_cache,
                    stream_ids=s_ids,
                    ev_act_ids=packed["ev_act_ids"],          # type: ignore[arg-type]
                    ev_sides=packed["ev_sides"],              # type: ignore[arg-type]
                    ev_turns=packed["ev_turns"],              # type: ignore[arg-type]
                    ev_ars=packed["ev_ars"],                  # type: ignore[arg-type]
                    ev_dec_types=packed["ev_dec_types"],      # type: ignore[arg-type]
                    ev_counts=packed["ev_counts"],            # type: ignore[arg-type]
                    dec_states=packed["dec_states"],          # type: ignore[arg-type]
                    dec_turns=packed["dec_turns"],            # type: ignore[arg-type]
                    dec_ars=packed["dec_ars"],                # type: ignore[arg-type]
                    dec_types=packed["dec_types"],            # type: ignore[arg-type]
                    dec_legal_masks=packed["dec_legal_masks"],  # type: ignore[arg-type]
                    dec_critic_extra=None,
                    policy_only=True,
                )
            logits_o = tempered_masked_logits(out_o.masked_logits, packed["dec_legal_masks"], rollout_temp)  # type: ignore[arg-type]
            acts_o = torch.distributions.Categorical(logits=logits_o).sample().tolist()
            for idx, (slot_i, _, _, _, _, _, _) in enumerate(opp_items):
                g = active_games[slot_i]
                assert g is not None
                _, done = step_env_v2(g["env"], int(acts_o[idx]))
                if done:
                    _finish_slot(slot_i)

    # Free KV caches explicitly so PPO starts with maximal GPU headroom
    del learner_cache
    if opp_cache is not None:
        del opp_cache

    normalize_v2_trajectory_advantages(trajectories)

    # Summary telemetry
    n_trajs = len(trajectories)
    total_steps = sum(t.num_decisions for t in trajectories)
    seq_lens = [t.seq_len for t in trajectories]
    dec_lens = [t.num_decisions for t in trajectories]
    n_self = max(1, stats["self_games"])
    n_lg = stats["league_games"]
    n_op = max(1, stats["op_choices"])
    tracked_sides_total = max(1, stats["self_games"] * 2 + (stats["games"] - stats["self_games"]))

    summary: Dict[str, Any] = {
        "games": stats["games"],
        "trajectories": n_trajs,
        "steps": total_steps,
        "avg_turn": stats["total_turns"] / max(1, stats["games"]),
        "avg_seq_len": float(np.mean(seq_lens)) if seq_lens else 0.0,
        "max_seq_len": int(max(seq_lens)) if seq_lens else 0,
        "avg_dec_len": float(np.mean(dec_lens)) if dec_lens else 0.0,
        "self_us_wr": stats["self_us_wins"] / n_self,
        "self_ussr_wr": stats["self_ussr_wins"] / n_self,
        "league_wr": (stats["league_wins"] + 0.5 * stats["league_draws"]) / n_lg if n_lg > 0 else None,
        "unforced_d1_pct": stats["unforced_d1"] / tracked_sides_total,
        "trapped_d1_pct": stats["trapped_d1"] / tracked_sides_total,
        "forced_opp_d1_pct": stats["forced_opp_d1"] / max(1, stats["games"]),
        "held_scoring_pct": stats["held_scoring"] / tracked_sides_total,
        "inf_pct": stats["inf_choices"] / n_op,
        "coup_pct": stats["coup_choices"] / n_op,
        "realign_pct": stats["realign_choices"] / n_op,
        "stop_reasons": stats["stop_reasons"],
    }
    return trajectories, summary


# ---------------------------------------------------------------------------
# Universal Head-to-Head Arena: v2 vs v2, v2 vs v1 (1854 Champion!), v2 vs Rule Bots
# ---------------------------------------------------------------------------
_RULE_BOTS = ("random", "heuristic", "heuristic_v2", "heuristic_v3") + tuple(STYLE_PROFILES.keys())


class ArenaParticipant:
    """Unified wrapper for v2 policies, v1 policies, and heuristic/random bots in `run_v2_arena`."""

    def __init__(
        self,
        kind: str,  # "v2" | "v1" | rule name
        name: str,
        v2_model: Optional[TwilightStruggleV2Policy] = None,
        v1_model: Optional[TwilightStruggleLLMPolicy] = None,
    ):
        self.kind = kind
        self.name = name
        self.v2_model = v2_model
        self.v1_model = v1_model

    @classmethod
    def from_spec(
        cls,
        spec: Union[str, TwilightStruggleV2Policy, TwilightStruggleLLMPolicy],
        device: torch.device,
        name: Optional[str] = None,
    ) -> "ArenaParticipant":
        if isinstance(spec, TwilightStruggleV2Policy):
            return cls("v2", name or "v2_model", v2_model=spec.eval())
        if isinstance(spec, TwilightStruggleLLMPolicy):
            return cls("v1", name or "v1_model", v1_model=spec.eval())
        if spec in _RULE_BOTS:
            return cls(spec, name or spec)

        # Single-read auto-detection of v2 vs v1 checkpoint (avoids reading .pt twice!)
        if spec.lower().endswith(".safetensors"):
            from safetensors.torch import safe_open

            with safe_open(spec, framework="pt", device="cpu") as f:
                hdr = f.metadata() or {}
                is_v2 = "model_cfg" in hdr
            if is_v2:
                m2, _ = TwilightStruggleV2Policy.load_checkpoint(spec, device=device)
                return cls("v2", name or spec, v2_model=m2.eval())
            m1, _ = TwilightStruggleLLMPolicy.load_checkpoint(spec, device=device)
            return cls("v1", name or spec, v1_model=m1.eval())

        payload = torch.load(spec, map_location="cpu", weights_only=True)
        if "model_cfg" in payload:
            m2, _ = TwilightStruggleV2Policy.from_checkpoint_payload(
                payload["model_cfg"], dict(payload["state_dict"]), payload.get("extra_info", {}), device=device
            )
            return cls("v2", name or spec, v2_model=m2.eval())
        del payload
        m1, _ = TwilightStruggleLLMPolicy.load_checkpoint(spec, device=device)
        return cls("v1", name or spec, v1_model=m1.eval())


@torch.inference_mode()
def run_v2_arena(
    agent_a: Union[str, TwilightStruggleV2Policy, TwilightStruggleLLMPolicy, ArenaParticipant],
    agent_b: Union[str, TwilightStruggleV2Policy, TwilightStruggleLLMPolicy, ArenaParticipant],
    pairs: int = 20,
    greedy: bool = False,
    temperature: float = 1.0,
    base_seed: int = 90000,
    batch_size: int = 40,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Paired US/USSR mirror Arena supporting `v2 vs v2`, `v2 vs v1` (e.g. 1854 Champ), & `v2 vs rule bots`."""
    dev = resolve_device(device)
    use_bf16 = (dev.type == "cuda") and torch.cuda.is_bf16_supported()
    kv_dtype = torch.bfloat16 if use_bf16 else torch.float32

    pa = agent_a if isinstance(agent_a, ArenaParticipant) else ArenaParticipant.from_spec(agent_a, dev)
    pb = agent_b if isinstance(agent_b, ArenaParticipant) else ArenaParticipant.from_spec(agent_b, dev)

    schedule: List[Tuple[int, Side]] = []
    for p in range(pairs):
        seed = base_seed + p
        schedule.append((seed, Side.US))
        schedule.append((seed, Side.USSR))
    total_games = len(schedule)
    n_slots = min(batch_size, total_games)

    cache_a = (
        pa.v2_model.allocate_kv_cache(pool_size=n_slots, init_cap=256, device=dev, dtype=kv_dtype)
        if pa.kind == "v2" and pa.v2_model is not None
        else None
    )
    cache_b = (
        pb.v2_model.allocate_kv_cache(pool_size=n_slots, init_cap=256, device=dev, dtype=kv_dtype)
        if pb.kind == "v2" and pb.v2_model is not None
        else None
    )

    a_wins_us = a_wins_ussr = a_losses = draws_us = draws_ussr = 0
    a_unforced_d1 = a_trapped_d1 = a_forced_opp_d1 = a_held_scoring = 0
    b_defcon_suicides = 0
    total_turns = 0
    a_op_choices = a_inf_choices = a_coup_choices = a_realign_choices = 0
    a_win_reasons: Counter = Counter()
    a_loss_reasons: Counter = Counter()
    stop_reasons = empty_stop_reasons()

    active: List[Optional[Dict[str, Any]]] = [None] * n_slots
    next_idx = 0

    def _spawn(slot_i: int) -> None:
        nonlocal next_idx
        if next_idx >= total_games:
            active[slot_i] = None
            return
        seed, a_side = schedule[next_idx]
        next_idx += 1
        env = TwilightStruggleEnv(seed=seed)
        sid_t = torch.tensor([slot_i], dtype=torch.long, device=dev)
        if cache_a is not None:
            cache_a.reset_streams(sid_t)
        if cache_b is not None:
            cache_b.reset_streams(sid_t)
        active[slot_i] = {
            "env": env,
            "a_side": a_side,
            "rng": np.random.default_rng(seed * 7 + (1 if a_side == Side.USSR else 0)),
            "cur_a": PlayerEventCursor(a_side) if pa.kind == "v2" else None,
            "cur_b": PlayerEventCursor(a_side.opponent()) if pb.kind == "v2" else None,
        }

    for s_i in range(n_slots):
        _spawn(s_i)

    def _finish(slot_i: int) -> None:
        nonlocal a_wins_us, a_wins_ussr, a_losses, draws_us, draws_ussr
        nonlocal a_unforced_d1, a_trapped_d1, a_forced_opp_d1, a_held_scoring, b_defcon_suicides, total_turns
        g = active[slot_i]
        assert g is not None
        st: GameState = g["env"].state
        a_side: Side = g["a_side"]
        total_turns += int(st.turn)
        is_forced_d1 = False
        if st.win_reason == WinReason.DEFCON_SUICIDE:
            _, _, is_forced_d1 = classify_defcon_suicide(st)
            sr = "DEFCON_FORCED" if is_forced_d1 else "DEFCON_UNFORCED"
        else:
            sr = classify_stop_reason(st)
        stop_reasons[sr] = stop_reasons.get(sr, 0) + 1

        if st.winner == a_side:
            if a_side == Side.US:
                a_wins_us += 1
            else:
                a_wins_ussr += 1
            a_win_reasons[st.win_reason.name] += 1
        elif st.winner == a_side.opponent():
            a_losses += 1
            a_loss_reasons[st.win_reason.name] += 1
        else:
            if a_side == Side.US:
                draws_us += 1
            else:
                draws_ussr += 1

        if st.win_reason == WinReason.DEFCON_SUICIDE and st.defcon_suicide_player is not None:
            if st.defcon_suicide_player == a_side:
                if is_forced_d1:
                    a_trapped_d1 += 1
                else:
                    a_unforced_d1 += 1
            else:
                b_defcon_suicides += 1
                if is_forced_d1:
                    a_forced_opp_d1 += 1
        elif st.win_reason == WinReason.HELD_SCORING_CARD:
            if st.held_scoring_player == a_side or st.held_scoring_player is None:
                a_held_scoring += 1
        _spawn(slot_i)

    def _record_a_op(st: GameState, act: int) -> None:
        nonlocal a_op_choices, a_inf_choices, a_coup_choices, a_realign_choices
        if st.current_decision is not None and st.current_decision.decision_type == DecisionType.CHOOSE_OP_TYPE:
            a_op_choices += 1
            if act == ACT_OP_INFLUENCE:
                a_inf_choices += 1
            elif act == ACT_OP_COUP:
                a_coup_choices += 1
            elif act == ACT_OP_REALIGN:
                a_realign_choices += 1

    while True:
        v2_a_batch: List[Tuple[int, List[Tuple[int, int, int, int, int]], np.ndarray, np.ndarray, Tuple[int, int, int]]] = []
        v2_b_batch: List[Tuple[int, List[Tuple[int, int, int, int, int]], np.ndarray, np.ndarray, Tuple[int, int, int]]] = []
        v1_a_batch: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        v1_b_batch: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        any_progress = False

        for slot_i in range(n_slots):
            g = active[slot_i]
            if g is None:
                continue
            env: TwilightStruggleEnv = g["env"]
            st = env.state
            if st.game_over or st.current_decision is None:
                _finish(slot_i)
                any_progress = True
                continue

            is_a = st.active_player == g["a_side"]
            part = pa if is_a else pb

            if part.kind in _RULE_BOTS:
                any_progress = True
                mask1 = env.legal_action_mask()
                if part.kind == "random":
                    act = int(g["rng"].choice(np.flatnonzero(mask1)))
                elif part.kind == "heuristic":
                    act = heuristic_action_scores(st)[0]
                elif part.kind == "heuristic_v2":
                    act = heuristic_v2_action_scores(st)[0]
                elif part.kind == "heuristic_v3":
                    act = heuristic_v3_action_scores(st)[0]
                else:
                    act = style_bot_action_scores(st, part.kind)[0]
                if is_a:
                    _record_a_op(st, act)
                _, done = env.step(act)
                if done:
                    _finish(slot_i)
            elif part.kind == "v2":
                cur: PlayerEventCursor = g["cur_a"] if is_a else g["cur_b"]
                evs = cur.pop_new_events(st)
                vec, mask2, meta = encode_v2_obs(st, observer=st.active_player)
                if is_a:
                    v2_a_batch.append((slot_i, evs, vec, mask2, meta))
                else:
                    v2_b_batch.append((slot_i, evs, vec, mask2, meta))
            else:  # v1
                mask1 = env.legal_action_mask()
                vec1, m1, pids, psides = encode_actor_obs(st, observer=st.active_player, legal_mask=mask1, max_len=HIST_LEN)
                if is_a:
                    v1_a_batch.append((slot_i, vec1, m1, pids, psides))
                else:
                    v1_b_batch.append((slot_i, vec1, m1, pids, psides))

        def _run_v2_batch(
            items: List[Tuple[int, List[Tuple[int, int, int, int, int]], np.ndarray, np.ndarray, Tuple[int, int, int]]],
            model: TwilightStruggleV2Policy,
            cache: KVCache,
            is_a_side: bool,
        ) -> None:
            if not items:
                return
            s_ids = torch.tensor([it[0] for it in items], dtype=torch.long, device=dev)
            packed = _pack_kv_step_batch(
                events_list=[it[1] for it in items],
                states_list=[it[2] for it in items],
                masks_list=[it[3] for it in items],
                meta_list=[it[4] for it in items],
                critic_extra_list=None,
                device=dev,
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model.step_kv(
                    cache=cache,
                    stream_ids=s_ids,
                    ev_act_ids=packed["ev_act_ids"],          # type: ignore[arg-type]
                    ev_sides=packed["ev_sides"],              # type: ignore[arg-type]
                    ev_turns=packed["ev_turns"],              # type: ignore[arg-type]
                    ev_ars=packed["ev_ars"],                  # type: ignore[arg-type]
                    ev_dec_types=packed["ev_dec_types"],      # type: ignore[arg-type]
                    ev_counts=packed["ev_counts"],            # type: ignore[arg-type]
                    dec_states=packed["dec_states"],          # type: ignore[arg-type]
                    dec_turns=packed["dec_turns"],            # type: ignore[arg-type]
                    dec_ars=packed["dec_ars"],                # type: ignore[arg-type]
                    dec_types=packed["dec_types"],            # type: ignore[arg-type]
                    dec_legal_masks=packed["dec_legal_masks"],  # type: ignore[arg-type]
                    dec_critic_extra=None,
                    policy_only=True,
                )
            if greedy:
                acts = torch.argmax(out.masked_logits, dim=-1).tolist()
            else:
                logits = tempered_masked_logits(out.masked_logits, packed["dec_legal_masks"], temperature)  # type: ignore[arg-type]
                acts = torch.distributions.Categorical(logits=logits).sample().tolist()
            for idx, (slot_i, _, _, _, _) in enumerate(items):
                g = active[slot_i]
                assert g is not None
                act = int(acts[idx])
                if is_a_side:
                    _record_a_op(g["env"].state, act)
                _, done = step_env_v2(g["env"], act)
                if done:
                    _finish(slot_i)

        def _run_v1_batch(
            items: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
            model: TwilightStruggleLLMPolicy,
            is_a_side: bool,
        ) -> None:
            if not items:
                return
            acts, _, _ = batched_policy_step(
                model,
                dev,
                [it[1] for it in items],
                [it[2] for it in items],
                [it[3] for it in items],
                [it[4] for it in items],
                greedy=greedy,
                temperature=temperature,
            )
            for idx, (slot_i, _, _, _, _) in enumerate(items):
                g = active[slot_i]
                assert g is not None
                act = int(acts[idx])
                if is_a_side:
                    _record_a_op(g["env"].state, act)
                _, done = g["env"].step(act)
                if done:
                    _finish(slot_i)

        if v2_a_batch and pa.v2_model is not None and cache_a is not None:
            _run_v2_batch(v2_a_batch, pa.v2_model, cache_a, is_a_side=True)
            any_progress = True
        if v2_b_batch and pb.v2_model is not None and cache_b is not None:
            _run_v2_batch(v2_b_batch, pb.v2_model, cache_b, is_a_side=False)
            any_progress = True
        if v1_a_batch and pa.v1_model is not None:
            _run_v1_batch(v1_a_batch, pa.v1_model, is_a_side=True)
            any_progress = True
        if v1_b_batch and pb.v1_model is not None:
            _run_v1_batch(v1_b_batch, pb.v1_model, is_a_side=False)
            any_progress = True

        if not any_progress and all(g is None for g in active):
            break

    del cache_a, cache_b

    a_wins = a_wins_us + a_wins_ussr
    draws = draws_us + draws_ussr
    n_op = max(1, a_op_choices)
    return {
        "agent_a": pa.name,
        "agent_b": pb.name,
        "games": total_games,
        "a_wins": a_wins,
        "a_wins_us": a_wins_us,
        "a_wins_ussr": a_wins_ussr,
        "a_losses": a_losses,
        "draws": draws,
        "a_win_rate": (a_wins + 0.5 * draws) / total_games,
        "a_win_rate_us": (a_wins_us + 0.5 * draws_us) / pairs,
        "a_win_rate_ussr": (a_wins_ussr + 0.5 * draws_ussr) / pairs,
        "a_unforced_d1_pct": a_unforced_d1 / total_games,
        "a_trapped_d1_pct": a_trapped_d1 / total_games,
        "a_defcon_suicide_pct": (a_unforced_d1 + a_trapped_d1) / total_games,
        "forced_opp_d1_pct": a_forced_opp_d1 / total_games,
        "opp_d1_pct": b_defcon_suicides / total_games,
        "a_held_scoring_pct": a_held_scoring / total_games,
        "avg_turn": total_turns / total_games,
        "a_inf_pct": a_inf_choices / n_op,
        "a_coup_pct": a_coup_choices / n_op,
        "a_realign_pct": a_realign_choices / n_op,
        "a_win_reasons": dict(a_win_reasons),
        "a_loss_reasons": dict(a_loss_reasons),
        "stop_reasons": stop_reasons,
    }


__all__ = [
    "ArenaParticipant",
    "V2Trajectory",
    "collate_v2_trajectories",
    "collect_v2_rollouts",
    "normalize_v2_trajectory_advantages",
    "run_v2_arena",
    "sample_v2_behavior_actions",
]
