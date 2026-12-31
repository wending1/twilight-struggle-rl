"""Shared training helpers for SFT, Iterative ReST, and League PPO."""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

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


STEP_KIND_CLEAN_TRAIN = 0
STEP_KIND_EXPLORE_EPS = 1
STEP_KIND_EXPLORE_TEMP = 2
STEP_KIND_CLEAN_OPP_UNTRAINED = 3


def tempered_masked_logits(logits: torch.Tensor, mask: torch.Tensor, temp: float) -> torch.Tensor:
    if temp == 1.0:
        return logits
    shifted = logits - logits.masked_fill(~mask, -1e9).max(dim=-1, keepdim=True).values
    return torch.where(mask, shifted / max(1e-4, float(temp)), torch.full_like(logits, -1e9))


def sample_mixed_policy_actions(
    masked_logits: torch.Tensor,
    mask: torch.Tensor,
    step_kind: Optional[torch.Tensor] = None,
    rollout_temp: float = 1.0,
    explore_eps: float = 0.01,
    explore_temp: float = 1.25,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample actions for clean (`T=rollout_temp`), Option-A (`eps`), and Option-B (`T=explore_temp`) slots.

    Branchless on GPU (zero `.any().item()` CUDA syncs per rollout step) and always returns
    `old_logp = log pi_old(a | rollout_temp)` so PPO ratios start at exact 1.0,
    while `step_kl` (`pkl`) is measured strictly on clean on-policy steps.
    """
    base_logits = tempered_masked_logits(masked_logits, mask, rollout_temp)
    base_dist = torch.distributions.Categorical(logits=base_logits)

    if step_kind is not None and explore_temp != rollout_temp:
        shifted = masked_logits - masked_logits.masked_fill(~mask, -1e9).max(dim=-1, keepdim=True).values
        t_vec = torch.where(
            step_kind == STEP_KIND_EXPLORE_TEMP,
            masked_logits.new_full((), max(1e-4, float(explore_temp))),
            masked_logits.new_full((), max(1e-4, float(rollout_temp))),
        ).unsqueeze(-1)
        samp_logits = torch.where(mask, shifted / t_vec, torch.full_like(masked_logits, -1e9))
        act_t = torch.distributions.Categorical(logits=samp_logits).sample()
    else:
        act_t = base_dist.sample()

    if step_kind is not None and explore_eps > 0.0:
        e_mask = step_kind == STEP_KIND_EXPLORE_EPS
        probe = e_mask & (torch.rand(step_kind.shape, device=masked_logits.device) < float(explore_eps))
        unif_act = torch.distributions.Categorical(probs=mask.float()).sample()
        act_t = torch.where(probe, unif_act, act_t)

    logp_t = base_dist.log_prob(act_t)
    return act_t, logp_t


def assign_mirror_pair_modes(
    num_games: int,
    heuristic_frac: float,
    opp_frac: float,
    opp_label: str = "league",
    explore_eps_frac: float = 0.0,
    explore_temp_frac: float = 0.0,
) -> Tuple[List[str], List[Optional[Side]]]:
    """Assign opponent/exploration modes per PAIRED mirror seed `(2p, 2p+1)` so US & USSR counts are strictly 50/50!

    Supported modes:
      - `"self"`: both sides clean `T=1.0`, both sides trained.
      - `"heuristic"` / `opp_label`: learner side clean `T=1.0` trained vs opponent.
      - `"explore_eps"` / `"explore_temp"`: paired single-side explorer trained vs clean `T=1.0` current policy.
    """
    n_pairs = (num_games + 1) // 2
    n_heur_pairs = int(round(n_pairs * max(0.0, min(1.0, heuristic_frac))))
    rem_p = max(0, n_pairs - n_heur_pairs)
    n_opp_pairs = min(rem_p, int(round(n_pairs * max(0.0, opp_frac))))
    rem_p -= n_opp_pairs
    n_eps_pairs = min(rem_p, int(round(n_pairs * max(0.0, explore_eps_frac))))
    rem_p -= n_eps_pairs
    n_temp_pairs = min(rem_p, int(round(n_pairs * max(0.0, explore_temp_frac))))
    rem_p -= n_temp_pairs
    n_self_pairs = rem_p

    # Interleave modes evenly across mirror pairs using Bresenham accumulators so every sub-wave
    # and every worker gets a balanced mix of all active modes!
    order = ("self", "heuristic", opp_label, "explore_eps", "explore_temp")
    quota = {
        "self": n_self_pairs,
        "heuristic": n_heur_pairs,
        opp_label: n_opp_pairs,
        "explore_eps": n_eps_pairs,
        "explore_temp": n_temp_pairs,
    }
    rem = dict(quota)
    err = {k: 0 for k in order}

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
