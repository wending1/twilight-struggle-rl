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


def test_meta_explore_targets_only_meta_decisions_and_preserves_unmixed_logp() -> None:
    from encoding.action_space import (
        ACT_CHOICE_NO,
        ACT_CHOICE_YES,
        ACT_OP_COUP,
        ACT_OP_INFLUENCE,
        ACT_OP_REALIGN,
        NUM_ACTIONS,
        country_action,
    )
    from training.common import assign_meta_explore_flags, assign_mirror_pair_modes, sample_rollout_actions

    # 1. Exact 25% pair selection, strictly prioritizing self-play pairs over league pairs
    modes, _ = assign_mirror_pair_modes(64, heuristic_frac=0.0, opp_frac=0.125, opp_label="league")
    flags = assign_meta_explore_flags(modes, meta_explore_frac=0.25)
    assert sum(flags) == 16  # 25% of 64 = 16 games (8 mirror pairs)
    for p in range(0, 64, 2):
        assert flags[p] == flags[p + 1], "Mirror pair must share meta-explore flag!"
        if flags[p]:
            assert modes[p] == "self", "Should select self-play pairs before touching league games!"

    # 2. Extinct ACT_OP_REALIGN (logit=-12, pi~6e-6) revives strictly on explorer meta rows,
    #    never on non-explorer rows, never on country/YES-NO rows, and returns exact unmixed log pi_old!
    torch.manual_seed(123)
    B = 2000
    mask = torch.zeros(B, NUM_ACTIONS, dtype=torch.bool)
    logits = torch.full((B, NUM_ACTIONS), -1e9, dtype=torch.float32)
    # First 1000 rows: CHOOSE_OP_TYPE (500 explorer, 500 pure on-policy)
    mask[:1000, [ACT_OP_INFLUENCE, ACT_OP_COUP, ACT_OP_REALIGN]] = True
    logits[:1000, ACT_OP_INFLUENCE] = 6.0
    logits[:1000, ACT_OP_COUP] = 0.0
    logits[:1000, ACT_OP_REALIGN] = -6.0  # diff=-12 -> pi ~ 6.1e-6
    # Next 500 rows: country placement (explorer=True -> MUST NOT mix!)
    mask[1000:1500, [country_action(0), country_action(1), country_action(2)]] = True
    logits[1000:1500, country_action(0)] = 6.0
    logits[1000:1500, country_action(1)] = -6.0
    logits[1000:1500, country_action(2)] = -6.0
    # Final 500 rows: YES/NO choice (explorer=True -> MUST NOT mix!)
    mask[1500:, [ACT_CHOICE_YES, ACT_CHOICE_NO]] = True
    logits[1500:, ACT_CHOICE_YES] = 6.0
    logits[1500:, ACT_CHOICE_NO] = -6.0

    is_exp = torch.zeros(B, dtype=torch.bool)
    is_exp[:500] = True
    is_exp[1000:] = True

    act_t, lp_t = sample_rollout_actions(logits, mask, is_explore_row=is_exp, meta_explore_eps=0.15)
    # Explorer CHOOSE_OP_TYPE: expected ~500 * (0.15 / 3) = 25 realign picks!
    realign_exp = int((act_t[:500] == ACT_OP_REALIGN).sum().item())
    realign_pure = int((act_t[500:1000] == ACT_OP_REALIGN).sum().item())
    country_extinct = int((act_t[1000:1500] != country_action(0)).sum().item())
    yesno_extinct = int((act_t[1500:] != ACT_CHOICE_YES).sum().item())
    assert 10 <= realign_exp <= 50, f"Expected ~25 resurrected Realign samples, got {realign_exp}"
    assert realign_pure == 0, f"Non-explorer row must remain pure on-policy, got {realign_pure}"
    assert country_extinct == 0, f"Country placement must NEVER receive meta-explore noise, got {country_extinct}"
    assert yesno_extinct == 0, f"YES/NO decision must NEVER receive meta-explore noise, got {yesno_extinct}"

    # Verify returned logp is exact UNMIXED log pi_old(a|s) (finite, ~ -12.0 on resurrected realign picks!)
    expected_lp = torch.distributions.Categorical(logits=logits).log_prob(act_t)
    assert torch.allclose(lp_t, expected_lp, atol=1e-5)
    realign_lps = lp_t[:500][act_t[:500] == ACT_OP_REALIGN]
    assert torch.all(realign_lps < -10.0) and torch.all(torch.isfinite(realign_lps))

    # 3. End-to-end smoke check on PingPongRolloutPool with meta_explore_frac=0.25, eps=0.05
    pol = _TinyDeterministicPolicy().eval()
    pool = PingPongRolloutPool(num_workers=2, max_envs_per_worker=8)
    try:
        b_exp, st_exp = collect_league_rollouts(
            policy=pol,
            ref_policy=pol,
            league_opp_policy=pol,
            device=torch.device("cpu"),
            num_games=8,
            batch_envs=8,
            pbrs_anneal=0.0,
            rollout_temp=1.0,
            seed_offset=666000,
            heuristic_frac=0.0,
            league_frac=0.0,
            compute_ref_kl=False,
            rollout_pool=pool,
            meta_explore_frac=0.25,
            meta_explore_eps=0.05,
        )
        assert st_exp["games"] == 8
        assert st_exp["op_choices"] > 0
        assert np.all(np.isfinite(b_exp["old_logp"]))
    finally:
        pool.close()

