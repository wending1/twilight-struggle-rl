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
