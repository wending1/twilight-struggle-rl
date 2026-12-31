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

