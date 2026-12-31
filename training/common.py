"""Shared training helpers for SFT, Iterative ReST, and League PPO."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from encoding.action_space import ACT_OP_REALIGN, META_ACTION_OFFSET
from engine.board import Side
from engine.cards import NUM_CARDS
from model.hf_policy import PolicyOutput, TwilightStruggleLLMPolicy


def create_policy_from_backbone(
    backbone: str,
    device: torch.device,
    use_lora: bool = True,
) -> TwilightStruggleLLMPolicy:
    """Instantiate a TwilightStruggleLLMPolicy by preset name or HuggingFace model ID."""
    if backbone == "local_qwen":
        policy = TwilightStruggleLLMPolicy.create_local_prototype_qwen(
            hidden_size=256, num_layers=4, num_heads=4
        )
    elif backbone == "full_rl_28m":
        policy = TwilightStruggleLLMPolicy.create_full_rl_transformer(
            hidden_size=512,
            num_layers=8,
            num_heads=8,
            adapter_hidden=384,
            use_graph_conv=False,
            init_card_semantics_from_hf="Qwen/Qwen2.5-0.5B",
        )
    elif backbone == "full_rl_110m":
        policy = TwilightStruggleLLMPolicy.create_full_rl_transformer(
            hidden_size=768,
            num_layers=12,
            num_heads=12,
            intermediate_size=2048,
            adapter_hidden=512,
            use_graph_conv=True,
            init_card_semantics_from_hf="Qwen/Qwen2.5-0.5B",
        )
    else:
        policy = TwilightStruggleLLMPolicy.from_huggingface(
            model_name_or_path=backbone, use_lora=use_lora, lora_r=16, lora_alpha=32
        )
    return policy.to(device)


def supervised_step_loss(
    out: PolicyOutput,
    actions: torch.Tensor,
    outcomes: Optional[torch.Tensor] = None,
    extras: Optional[torch.Tensor] = None,
    value_weight: float = 0.25,
    belief_weight: float = 0.15,
) -> torch.Tensor:
    """Shared supervised policy + optional value + auxiliary opponent-hand belief loss.

    Note: Pass `value_weight=0.0` for winner-only ReST so the critic head is NOT poisoned by 100% +1.0 targets!
    """
    loss = F.cross_entropy(out.masked_logits, actions)
    if value_weight > 0.0 and outcomes is not None:
        loss = loss + value_weight * F.mse_loss(out.value, outcomes)
    if belief_weight > 0.0 and extras is not None:
        loss = loss + belief_weight * F.binary_cross_entropy_with_logits(
            out.opp_hand_logits, extras[:, :NUM_CARDS]
        )
    return loss


def assign_mirror_pair_modes(
    num_games: int,
    heuristic_frac: float,
    opp_frac: float,
    opp_label: str = "league",
) -> Tuple[List[str], List[Optional[Side]]]:
    """Assign opponent modes per PAIRED mirror seed `(2p, 2p+1)` so US & USSR counts are strictly 50/50!

    Fixes odd-fraction asymmetry (e.g., `heuristic_frac=0.05` or `0.25` previously producing
    100% US / 0% USSR games against Heuristic).
    """
    n_pairs = (num_games + 1) // 2
    n_heur_pairs = int(round(n_pairs * max(0.0, min(1.0, heuristic_frac))))
    n_opp_pairs = int(round(n_pairs * max(0.0, min(1.0 - heuristic_frac, opp_frac))))
    if n_heur_pairs + n_opp_pairs > n_pairs:
        n_opp_pairs = max(0, n_pairs - n_heur_pairs)

    # Interleave modes evenly across mirror pairs using Bresenham accumulators so every sub-wave
    # and every worker gets a balanced mix of heuristic, league, and self-play games!
    n_self_pairs = max(0, n_pairs - n_heur_pairs - n_opp_pairs)
    rem = {"heuristic": n_heur_pairs, opp_label: n_opp_pairs, "self": n_self_pairs}
    quota = {"heuristic": n_heur_pairs, opp_label: n_opp_pairs, "self": n_self_pairs}
    err = {"heuristic": 0, opp_label: 0, "self": 0}
    order = ("self", "heuristic", opp_label)

    modes: List[str] = []
    sides: List[Optional[Side]] = []
    for _ in range(n_pairs):
        for k in order:
            err[k] += quota[k]
        avail = [k for k in order if rem[k] > 0]
        mode = max(avail, key=lambda k: err[k])
        err[mode] -= n_pairs
        rem[mode] -= 1

        for side in (Side.US, Side.USSR):
            if len(modes) >= num_games:
                break
            modes.append(mode)
            sides.append(None if mode == "self" else side)
    return modes, sides


def assign_meta_explore_flags(
    all_modes: Sequence[str],
    meta_explore_frac: float,
) -> List[bool]:
    """Select an evenly spaced subset of mirror pairs `(2p, 2p+1)` for meta-decision exploration.

    Prioritizes pure self-play pairs (`mode == "self"`) so league/heuristic games stay 100% pure
    on-policy and US/USSR mirror balance is strictly preserved.
    """
    n = len(all_modes)
    flags = [False] * n
    frac = max(0.0, min(1.0, float(meta_explore_frac)))
    if n == 0 or frac <= 0.0:
        return flags

    n_pairs = (n + 1) // 2
    target_pairs = int(round(n_pairs * frac))
    if target_pairs <= 0:
        return flags

    self_pairs = [p for p in range(n_pairs) if all_modes[2 * p] == "self"]
    other_pairs = [p for p in range(n_pairs) if all_modes[2 * p] != "self"]

    def _pick_evenly(cands: List[int], k: int) -> List[int]:
        if k <= 0 or not cands:
            return []
        if k >= len(cands):
            return list(cands)
        m = len(cands)
        return [cands[(i * m) // k] for i in range(k)]

    chosen = _pick_evenly(self_pairs, min(target_pairs, len(self_pairs)))
    if len(chosen) < target_pairs:
        chosen.extend(_pick_evenly(other_pairs, target_pairs - len(chosen)))
    for p in chosen:
        flags[2 * p] = True
        if 2 * p + 1 < n:
            flags[2 * p + 1] = True
    return flags


def sample_rollout_actions(
    beh_logits: torch.Tensor,
    legal_mask: torch.Tensor,
    is_explore_row: Optional[torch.Tensor] = None,
    meta_explore_eps: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample rollout actions with optional ε-uniform floor strictly on `CHOOSE_PLAY_MODE` & `CHOOSE_OP_TYPE`.

    Only rows with `is_explore_row == True` AND at least one legal action in `194..201`
    (`ACT_MODE_*` / `ACT_OP_*`, strictly excluding cards, countries, YES/NO, and CONFIRM_DONE)
    receive `(1 - eps) * pi + eps * U_legal`. Always returns the unmixed `pol_dist.log_prob(act)`
    so resurrected extinct actions (e.g. Realignment or Wargames Event with `pi ~ 1e-5`) receive
    full-strength `r = 1.0` epoch-0 PPO gradient instead of being crushed by `pi / mu ~ 1e-3`.
    """
    pol_dist = torch.distributions.Categorical(logits=beh_logits)
    eps = max(0.0, min(0.5, float(meta_explore_eps)))
    if eps > 0.0 and is_explore_row is not None and bool(is_explore_row.any()):
        is_meta = legal_mask[:, META_ACTION_OFFSET : ACT_OP_REALIGN + 1].any(dim=-1)
        legal_cnt = legal_mask.sum(dim=-1)
        apply_mask = is_explore_row & is_meta & (legal_cnt >= 2)
        if bool(apply_mask.any()):
            probs = pol_dist.probs
            legal_f = legal_mask.to(dtype=probs.dtype)
            unif = legal_f / legal_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            mixed_probs = torch.where(
                apply_mask.unsqueeze(-1),
                (1.0 - eps) * probs + eps * unif,
                probs,
            )
            act_t = torch.distributions.Categorical(probs=mixed_probs).sample()
            logp_t = pol_dist.log_prob(act_t)
            return act_t, logp_t
    act_t = pol_dist.sample()
    logp_t = pol_dist.log_prob(act_t)
    return act_t, logp_t
