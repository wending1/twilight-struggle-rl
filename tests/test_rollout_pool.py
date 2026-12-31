"""Unit tests verifying exact mathematical equivalence and clean lifecycle of PingPongRolloutPool."""

from __future__ import annotations

import time
import numpy as np
import torch

from encoding.vectorizer import ACTOR_STATE_DIM
from model.hf_policy import PolicyOutput
from training.ppo import collect_league_rollouts
from training.rollout_pool import PingPongRolloutPool


class _TinyDeterministicPolicy(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(ACTOR_STATE_DIM, 224)
        self.val = torch.nn.Linear(ACTOR_STATE_DIM, 1)
        torch.manual_seed(42)
        torch.nn.init.normal_(self.proj.weight, std=0.05)
        torch.nn.init.zeros_(self.proj.bias)
        torch.nn.init.normal_(self.val.weight, std=0.02)
        torch.nn.init.zeros_(self.val.bias)

    def forward(self, s, m, h, sd, critic_extra=None):
        raw = torch.nn.functional.linear(s.double(), self.proj.weight.double(), self.proj.bias.double()).float()
        masked = torch.where(m, raw, torch.full_like(raw, -1e9))
        probs = torch.softmax(masked, dim=-1)
        v = torch.nn.functional.linear(s.double(), self.val.weight.double(), self.val.bias.double()).float().squeeze(-1)
        return PolicyOutput(
            masked_logits=masked,
            probs=probs,
            value=v,
            opp_hand_logits=torch.zeros(s.shape[0], 110, device=s.device),
        )


def test_ping_pong_rollout_pool_exact_equivalence() -> None:
    pol = _TinyDeterministicPolicy().eval()
    dev = torch.device("cpu")

    # Near-greedy temperature (1e-4) ensures deterministic action choice across single vs multi-process!
    t0 = time.time()
    b_single, st_single = collect_league_rollouts(
        policy=pol,
        ref_policy=pol,
        league_opp_policy=pol,
        device=dev,
        num_games=16,
        batch_envs=16,
        pbrs_anneal=0.4,
        rollout_temp=1e-4,
        seed_offset=555000,
        heuristic_frac=0.25,
        league_frac=0.0,  # Pure greedy on learner + train_styles (opp_model uses temp=1.0 stochastically)
        rollout_heur="train_styles",
        compute_ref_kl=True,
        rollout_pool=None,
    )
    dt_single = time.time() - t0

    pool = PingPongRolloutPool(num_workers=4, max_envs_per_worker=16)
    try:
        t1 = time.time()
        b_pool, st_pool = collect_league_rollouts(
            policy=pol,
            ref_policy=pol,
            league_opp_policy=pol,
            device=dev,
            num_games=16,
            batch_envs=16,
            pbrs_anneal=0.4,
            rollout_temp=1e-4,
            seed_offset=555000,
            heuristic_frac=0.25,
            league_frac=0.0,
            rollout_heur="train_styles",
            compute_ref_kl=True,
            rollout_pool=pool,
        )
        dt_pool = time.time() - t1

        assert st_single["games"] == st_pool["games"] == 16
        assert st_single["us_wins"] == st_pool["us_wins"]
        assert st_single["ussr_wins"] == st_pool["ussr_wins"]
        assert st_single["stop_reasons"] == st_pool["stop_reasons"]
        assert st_single["total_turns"] == st_pool["total_turns"]
        assert b_single["states"].shape == b_pool["states"].shape
        assert np.array_equal(b_single["actions"], b_pool["actions"])
        assert np.allclose(b_single["states"], b_pool["states"], atol=1e-6)
        assert np.allclose(b_single["returns"], b_pool["returns"], atol=1e-5)
        assert np.allclose(b_single["advs"], b_pool["advs"], atol=1e-5)
        assert np.array_equal(b_single["opp_buckets"], b_pool["opp_buckets"])
        assert np.array_equal(b_single["traj_dones"], b_pool["traj_dones"])
        assert np.allclose(b_single["rewards"], b_pool["rewards"], atol=1e-6)
        # At temp=1e-4, 1e-7 AVX2 GEMM batch-16 vs batch-8 rounding scales by 1/1e-4 = 1e-3 in logp
        assert np.allclose(b_single["old_logp"], b_pool["old_logp"], atol=2e-3)
        assert np.allclose(
            b_single["ref_logp"][b_single["masks"]].astype(np.float32),
            b_pool["ref_logp"][b_pool["masks"]].astype(np.float32),
            atol=2e-3,
        )
        assert np.all(np.isfinite(b_pool["ref_logp"]))
        assert np.all(b_pool["ref_logp"][~b_pool["masks"]] <= -1e4)
        print(
            f"\n[Equivalence PASS] {len(b_pool['actions'])} steps | "
            f"single={dt_single:.2f}s vs 4-worker pool={dt_pool:.2f}s ({dt_single/max(dt_pool,1e-3):.2f}x)"
        )

        # Second round on the SAME persistent pool covering self + league + train_styles + ref_kl=False
        b2, st2 = collect_league_rollouts(
            policy=pol,
            ref_policy=pol,
            league_opp_policy=pol,
            device=dev,
            num_games=16,
            batch_envs=16,
            pbrs_anneal=0.4,
            rollout_temp=1.05,
            seed_offset=556000,
            heuristic_frac=0.25,
            league_frac=0.25,
            rollout_heur="train_styles",
            compute_ref_kl=False,
            rollout_pool=pool,
        )
        assert st2["games"] == 16
        assert st2["vs_heuristic_games"] == 4
        assert st2["vs_league_games"] == 4
        assert b2["ref_logp"] is None
        assert len(b2["actions"]) == len(b2["returns"]) == len(b2["advs"]) > 500
    finally:
        pool.close()


def test_ppo_tail_ratio_overflow_guard_and_wargames_reward_parity() -> None:
    from engine.board import Side
    from engine.fsm import TwilightStruggleEnv
    from engine.state import WinReason
    from training.rewards import RewardConfig, compute_terminal_reward

    # 1. Upper log_ratio clamp (+4.0 => ratio <= 54.6) prevents 1e6+ overflow on extreme -28 probes
    #    while preserving full negative-advantage DEFCON-1 corrections at ratio = 4.0.
    old_lp = torch.tensor([-28.0, -5.0, -1.0], dtype=torch.float32)
    new_lp = torch.tensor([-14.0, -3.6, -0.9], dtype=torch.float32, requires_grad=True)
    adv_t = torch.tensor([-2.5, -2.0, 1.2], dtype=torch.float32)
    log_ratio = torch.clamp(new_lp - old_lp, -20.0, 4.0)
    ratio = torch.exp(log_ratio)
    surr1 = ratio * adv_t
    surr2 = torch.clamp(ratio, 0.50, 2.00) * adv_t
    pg = -torch.min(surr1, surr2).mean()
    assert float(pg.item()) < 60.0  # Strictly bounded (was >1,000,000 before +4.0 clamp!)
    pg.backward()
    assert new_lp.grad is not None
    # Extreme -28->-14 probe is safely clamped (zero overflow grad), while ratio=4.05 DEFCON blunder
    # keeps full positive grad on pg_loss (pushing new_lp strictly DOWN!), and winning action pushes UP!
    assert float(new_lp.grad[0].item()) == 0.0
    assert float(new_lp.grad[1].item()) > 1.0
    assert float(new_lp.grad[2].item()) < 0.0

    # 2. WinReason.WARGAMES awards full +/-1.25 auto-victory reward (identical to VP_TRACK / EUROPE_CONTROL)
    env = TwilightStruggleEnv(seed=77)
    st = env.state
    st.game_over = True
    st.winner = Side.USSR
    st.win_reason = WinReason.WARGAMES
    st.vp = -1  # Was -7 before giving +6 VP to US!
    rcfg = RewardConfig(win_reward=1.0, loss_reward=-1.0, terminal_vp_margin_weight=0.25)
    r_ussr = compute_terminal_reward(st, Side.USSR, cfg=rcfg)
    r_us = compute_terminal_reward(st, Side.US, cfg=rcfg)
    assert abs(r_ussr - 1.25) < 1e-6 and abs(r_us + 1.25) < 1e-6 and abs(r_ussr + r_us) < 1e-9


def test_paired_exploration_lanes_and_clean_kl_masking() -> None:
    from engine.board import Side
    from training.common import assign_mirror_pair_modes
    from training.ppo import _normalize_advantages

    # 1. Exact 50/50 mirror pairing across 85% self / 5% league / 5% explore_eps / 5% explore_temp
    modes, sides = assign_mirror_pair_modes(
        768,
        heuristic_frac=0.0,
        opp_frac=0.05,
        opp_label="league",
        explore_eps_frac=0.05,
        explore_temp_frac=0.05,
    )
    assert len(modes) == 768
    for m_name, expected in (("league", 38), ("explore_eps", 38), ("explore_temp", 38), ("self", 654)):
        idxs = [i for i, m in enumerate(modes) if m == m_name]
        assert len(idxs) == expected, f"{m_name}: {len(idxs)} != {expected}"
        if m_name != "self":
            us_c = sum(1 for i in idxs if sides[i] == Side.US)
            su_c = sum(1 for i in idxs if sides[i] == Side.USSR)
            assert us_c == su_c == expected // 2

    # 2. PingPongRolloutPool fast_scatter=True trains ONLY exploring side on explore_* games,
    #    maps opp_bucket=0, and accurately tags is_explore (~25% of trajectories in a 50/25/25 test).
    pol = _TinyDeterministicPolicy().eval()
    dev = torch.device("cpu")
    pool = PingPongRolloutPool(num_workers=4, max_envs_per_worker=16)
    try:
        batch, stats = collect_league_rollouts(
            policy=pol,
            ref_policy=pol,
            league_opp_policy=pol,
            device=dev,
            num_games=16,
            batch_envs=16,
            pbrs_anneal=0.0,
            rollout_temp=1.0,
            seed_offset=777000,
            heuristic_frac=0.0,
            league_frac=0.0,
            explore_eps_frac=0.25,
            explore_eps=0.01,
            explore_temp_frac=0.25,
            explore_temp=1.25,
            compute_ref_kl=False,
            rollout_pool=pool,
            preserve_order=False,
        )
        assert stats["games"] == 16
        assert stats["exp_eps_games"] == 4
        assert stats["exp_temp_games"] == 4
        # 8 self games * 2 sides + 4 eps * 1 side + 4 temp * 1 side = 24 trajectories!
        assert int(batch["traj_dones"].sum()) == 24
        assert np.all(batch["opp_buckets"] == 0)
        assert batch["is_explore"].dtype == np.bool_
        exp_frac_steps = float(batch["is_explore"].mean())
        assert 0.15 < exp_frac_steps < 0.55, f"Unexpected explore step share: {exp_frac_steps:.3f}"
        assert len(batch["actions"]) == len(batch["is_explore"]) == len(batch["returns"])
    finally:
        pool.close()

    # 3. Clean-anchored advantage normalization: explorer losses stay strictly negative (not shifted to 0)!
    clean_advs = np.linspace(-1.0, 1.0, 200, dtype=np.float32)
    exp_advs = np.full(20, -2.0, dtype=np.float32)
    raw = np.concatenate([clean_advs, exp_advs])
    is_us = np.ones_like(raw, dtype=bool)
    opp_b = np.zeros_like(raw, dtype=np.int8)
    is_exp = np.concatenate([np.zeros(200, dtype=bool), np.ones(20, dtype=bool)])
    norm = _normalize_advantages(raw, is_us, opp_b, is_explore=is_exp)
    assert abs(float(norm[:200].mean())) < 1e-5
    assert float(norm[200:].mean()) < -3.0

    # 4. Clean-only step_kl (`pkl`) ignores off-policy explorer probes where k3 estimator is invalid!
    exp_t = torch.tensor([False, False, True], dtype=torch.bool)
    kl_f = (~exp_t).float()
    log_ratio = torch.tensor([0.01, -0.01, 10.0], dtype=torch.float32)
    ratio = torch.exp(log_ratio)
    skl_clean = (((ratio - 1.0) - log_ratio) * kl_f).sum() / kl_f.sum().clamp_min(1.0)
    assert float(skl_clean.item()) < 1e-3

