"""Unit tests for Damped Multi-Period Cosine LR (with persistent restart offset),
2x Critic Head LR split, warm legacy/4-group optimizer migration, rollout shadow parity,
and fast-scatter (`preserve_order=False`) rollout pool equivalence.
"""

from __future__ import annotations

import numpy as np
import torch

from model.hf_policy import TwilightStruggleLLMPolicy
from training.ppo import collect_league_rollouts, compute_damped_periodic_lr, split_actor_critic_param_groups
from training.rollout_pool import PingPongRolloutPool


def test_damped_periodic_lr_warmup_peaks_floors_and_offset() -> None:
    peak, floor = 4.5e-5, 1.6e-5
    # Period 1 (120 iters): 5-iter linear warmup 1.6e-5 -> 4.5e-5, then cosine to 1.6e-5 at iter 120
    lr_1, p1, it1, len1 = compute_damped_periodic_lr(
        1, 2000, peak, floor, warmup_iters=5, period_iters=120, peak_decay=0.78, floor_decay=0.90
    )
    assert (p1, it1, len1) == (1, 1, 120)
    assert abs(lr_1 - (floor + 0.2 * (peak - floor))) < 1e-12

    lr_5, p5, it5, _ = compute_damped_periodic_lr(
        5, 2000, peak, floor, warmup_iters=5, period_iters=120, peak_decay=0.78, floor_decay=0.90
    )
    assert (p5, it5) == (1, 5)
    assert abs(lr_5 - peak) < 1e-12

    lr_120, p120, it120, _ = compute_damped_periodic_lr(
        120, 2000, peak, floor, warmup_iters=5, period_iters=120, peak_decay=0.78, floor_decay=0.90
    )
    assert (p120, it120) == (1, 120)
    assert abs(lr_120 - floor) < 1e-12

    # Simulated restart at offset=120 + local_it=5 == global iter 125 (Period 2 peak = 4.5e-5 * 0.78)
    lr_125, p125, it125, len2 = compute_damped_periodic_lr(
        120 + 5, 2000, peak, floor, warmup_iters=5, period_iters=120, peak_decay=0.78, floor_decay=0.90
    )
    assert (p125, it125, len2) == (2, 5, 120)
    assert abs(lr_125 - peak * 0.78) < 1e-12

    # Period 3 (iters 241..390, len=150): expands to 150 iters & peaks at 4.5e-5 * 0.78^2
    lr_245, p245, it245, len3 = compute_damped_periodic_lr(
        245, 2000, peak, floor, warmup_iters=5, period_iters=120, peak_decay=0.78, floor_decay=0.90
    )
    assert (p245, it245, len3) == (3, 5, 150)
    assert abs(lr_245 - peak * (0.78 ** 2)) < 1e-12


def test_split_actor_critic_groups_and_rollout_shadow_parity() -> None:
    policy = TwilightStruggleLLMPolicy.create_local_prototype_qwen(
        hidden_size=128, num_layers=2, num_heads=4, adapter_hidden=64
    ).float().eval()
    all_trainable = [p for p in policy.parameters() if p.requires_grad]

    groups_4, flat_names, flat_params, legacy_names = split_actor_critic_param_groups(policy, critic_lr_mult=2.0)
    assert len(groups_4) == 4
    assert len(flat_params) == len(all_trainable)
    assert set(flat_names) == set(legacy_names)
    for g in groups_4:
        assert g["lr_mult"] == (2.0 if g["group_name"].startswith("critic") else 1.0)

    name_to_param = dict(policy.named_parameters())
    no_dec_toks = ("embed", "norm", "bias", "policy_head", "country_ptr_out", "card_ptr_out")
    legacy_g0 = [
        name_to_param[nm]
        for nm in legacy_names
        if not (name_to_param[nm].ndim < 2 or any(t in nm.lower() for t in no_dec_toks))
    ]
    legacy_g1 = [
        name_to_param[nm]
        for nm in legacy_names
        if (name_to_param[nm].ndim < 2 or any(t in nm.lower() for t in no_dec_toks))
    ]
    legacy_opt = torch.optim.AdamW(
        [{"params": legacy_g0, "weight_decay": 1e-2}, {"params": legacy_g1, "weight_decay": 0.0}], lr=3e-5
    )
    for idx, p in enumerate(legacy_g0 + legacy_g1):
        p.grad = torch.full_like(p, float(idx + 1) * 1e-3)
    legacy_opt.step()
    legacy_sd = legacy_opt.state_dict()

    new_opt = torch.optim.AdamW(groups_4, lr=4.5e-5)
    name_to_old_idx = {nm: idx for idx, nm in enumerate(legacy_names)}
    remapped_state = {new_idx: legacy_sd["state"][name_to_old_idx[nm]] for new_idx, nm in enumerate(flat_names)}
    new_opt.load_state_dict({
        "state": remapped_state,
        "param_groups": [dict(g) for g in new_opt.state_dict()["param_groups"]],
    })
    for nm, p in zip(flat_names, flat_params):
        assert torch.allclose(new_opt.state[p]["exp_avg"], legacy_sd["state"][name_to_old_idx[nm]]["exp_avg"])

    # Verify rollout shadow create + sync parity
    shadow = policy.create_rollout_shadow(torch.device("cpu"))
    s = torch.randn(4, 3802)
    m = torch.ones(4, 224, dtype=torch.bool)
    h = torch.zeros(4, 32, dtype=torch.long)
    sd = torch.ones(4, 32, dtype=torch.long)
    with torch.no_grad():
        o1 = policy(s, m, h, sd)
        o2 = shadow(s, m, h, sd)
        assert torch.allclose(o1.masked_logits, o2.masked_logits, atol=1e-6)
        assert torch.allclose(o1.value, o2.value, atol=1e-6)


def test_fast_scatter_preserve_order_false_matches_multiset() -> None:
    policy = TwilightStruggleLLMPolicy.create_local_prototype_qwen(
        hidden_size=64, num_layers=1, num_heads=2, adapter_hidden=32
    ).float().eval()
    dev = torch.device("cpu")
    pool = PingPongRolloutPool(num_workers=4, max_envs_per_worker=16)
    try:
        torch.manual_seed(12345)
        b_ord, st_ord = collect_league_rollouts(
            policy=policy, ref_policy=policy, league_opp_policy=policy, device=dev,
            num_games=8, batch_envs=8, rollout_temp=1e-4, seed_offset=610000,
            heuristic_frac=0.25, league_frac=0.25, rollout_heur="train_styles",
            compute_ref_kl=False, rollout_pool=pool,
            preserve_order=True,
        )
        torch.manual_seed(12345)
        b_fast, st_fast = collect_league_rollouts(
            policy=policy, ref_policy=policy, league_opp_policy=policy, device=dev,
            num_games=8, batch_envs=8, rollout_temp=1e-4, seed_offset=610000,
            heuristic_frac=0.25, league_frac=0.25, rollout_heur="train_styles",
            compute_ref_kl=False, rollout_pool=pool,
            preserve_order=False,
        )
        assert st_ord["games"] == st_fast["games"] == 8
        assert len(b_ord["actions"]) == len(b_fast["actions"])
        # Sorted multiset of returns, advs, and actions must match!
        assert np.allclose(np.sort(b_ord["returns"]), np.sort(b_fast["returns"]), atol=1e-5)
        assert np.allclose(np.sort(b_ord["advs"]), np.sort(b_fast["advs"]), atol=1e-5)
        assert np.array_equal(np.sort(b_ord["actions"]), np.sort(b_fast["actions"]))
    finally:
        pool.close()
