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


def test_max_neighbor_gnn_zero_init_migration_and_safe_serialization(tmp_path) -> None:
    """Upgrading legacy `[F, 2H]` and `[F, 3H]` GNN checkpoints to true-topology `[2F+1, 4H]`
    must be bit-for-bit identical, and both `weights_only=True` `.pt` and `.safetensors` must round-trip!
    """
    policy = TwilightStruggleLLMPolicy.create_full_rl_transformer(
        hidden_size=64, num_layers=1, num_heads=2, adapter_hidden=32,
        use_graph_conv=True, init_card_semantics_from_hf=None,
    ).float().eval()

    # Build a synthetic legacy `[18, 128]` checkpoint AND a `[18, 192]` checkpoint and verify exact 0.0 parity
    with torch.no_grad():
        policy.prefix_adapter.graph_conv.in_proj.weight[:, 18:].zero_()
        policy.prefix_adapter.graph_conv.msg1.weight[:, 128:].zero_()
        policy.prefix_adapter.graph_conv.msg2.weight[:, 128:].zero_()
    legacy_sd = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    legacy_sd["prefix_adapter.graph_conv.in_proj.weight"] = legacy_sd["prefix_adapter.graph_conv.in_proj.weight"][:, :18]
    legacy_sd["prefix_adapter.graph_conv.msg1.weight"] = legacy_sd["prefix_adapter.graph_conv.msg1.weight"][:, :128]
    legacy_sd["prefix_adapter.graph_conv.msg2.weight"] = legacy_sd["prefix_adapter.graph_conv.msg2.weight"][:, :128]
    legacy_pt = tmp_path / "legacy_gnn.pt"
    torch.save({"model_meta": policy.model_meta, "state_dict": legacy_sd, "extra_info": {"tag": "legacy"}}, legacy_pt)

    reloaded_pt, info_pt = TwilightStruggleLLMPolicy.load_checkpoint(str(legacy_pt), device="cpu")
    assert info_pt["tag"] == "legacy"
    assert reloaded_pt.prefix_adapter.graph_conv.in_proj.weight.shape == (64, 37)
    assert reloaded_pt.prefix_adapter.graph_conv.msg1.weight.shape == (64, 256)
    assert reloaded_pt.prefix_adapter.graph_conv.msg2.weight.shape == (18, 256)

    # Also verify 3H (`192`-col) checkpoint migration
    mid_sd = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    mid_sd["prefix_adapter.graph_conv.in_proj.weight"] = mid_sd["prefix_adapter.graph_conv.in_proj.weight"][:, :18]
    mid_sd["prefix_adapter.graph_conv.msg1.weight"] = mid_sd["prefix_adapter.graph_conv.msg1.weight"][:, :192]
    mid_sd["prefix_adapter.graph_conv.msg2.weight"] = mid_sd["prefix_adapter.graph_conv.msg2.weight"][:, :192]
    mid_pt = tmp_path / "mid_gnn.pt"
    torch.save({"model_meta": policy.model_meta, "state_dict": mid_sd, "extra_info": {"tag": "mid3h"}}, mid_pt)
    reloaded_mid, _ = TwilightStruggleLLMPolicy.load_checkpoint(str(mid_pt), device="cpu")

    st_file = tmp_path / "model.safetensors"
    reloaded_pt.save_checkpoint(str(st_file), extra_info={"elo": np.float32(1720.5)})
    reloaded_st, info_st = TwilightStruggleLLMPolicy.load_checkpoint(str(st_file), device="cpu")
    assert abs(float(info_st["elo"]) - 1720.5) < 1e-3

    torch.manual_seed(7)
    s = torch.randn(3, 3912)
    m = torch.ones(3, 224, dtype=torch.bool)
    h = torch.zeros(3, 16, dtype=torch.long)
    sd_t = torch.ones(3, 16, dtype=torch.long)
    with torch.no_grad():
        o_ref = policy(s, m, h, sd_t)
        o_pt = reloaded_pt(s, m, h, sd_t)
        o_mid = reloaded_mid(s, m, h, sd_t)
        o_st = reloaded_st(s, m, h, sd_t)
    assert torch.equal(o_ref.masked_logits, o_pt.masked_logits)
    assert torch.equal(o_ref.value, o_pt.value)
    assert torch.equal(o_ref.masked_logits, o_mid.masked_logits)
    assert torch.equal(o_ref.value, o_mid.value)
    assert torch.equal(o_ref.masked_logits, o_st.masked_logits)
    assert torch.equal(o_ref.value, o_st.value)


def test_minimax_defcon_classifier_blunder_vs_true_hand_squeeze() -> None:
    """Bounded-minimax DEFCON classifier must distinguish voluntary CIA blunders from true hand squeezes."""
    from encoding.action_space import (
        ACT_MODE_EVENT,
        ACT_MODE_OPS_EVENT_FIRST,
        ACT_OP_COUP,
        card_action,
        country_action,
    )
    from engine.board import COUNTRY_BY_NAME, Side
    from engine.cards import CARDS
    from engine.fsm import TwilightStruggleEnv
    from engine.state import DecisionType, GamePhase, PendingDecision, WinReason
    from eval.arena import classify_defcon_suicide

    cia_idx = next(c.idx for c in CARDS if c.name == "CIA Created")
    duck_idx = next(c.idx for c in CARDS if c.name == "Duck and Cover")
    comecon_idx = next(c.idx for c in CARDS if c.name == "Comecon")

    def _make_defcon2_env(ussr_hand, space_used=True):
        env = TwilightStruggleEnv(seed=101)
        st = env.state
        st.phase = GamePhase.ACTION_ROUND
        st.turn = 2
        st.action_round = 3
        st.phasing_player = Side.USSR
        st.ar_subturn_index = 0
        st.defcon = 2
        st.china_owner = Side.US  # No face-up China Card escape unless explicitly given
        st.china_face_up = False
        st.space_attempts_this_turn[Side.USSR] = 2 if space_used else 0
        st.hands[Side.USSR] = list(ussr_hand)
        # Africa battleground (Angola) is legal to coup at DEFCON 2!
        st.influence[Side.USSR, COUNTRY_BY_NAME["Angola"]] = 2
        st.influence[Side.US, COUNTRY_BY_NAME["Angola"]] = 0
        st.decision_stack = [
            PendingDecision(DecisionType.CHOOSE_AR_CARD, Side.USSR, "USSR AR")
        ]
        return env

    # Case A: USSR voluntarily plays CIA Created when Comecon (safe card) was in hand!
    # US pulls the coup trigger (`trigger_actor != loser`), yet USSR had a safe play -> DEFCON_UNFORCED!
    env_a = _make_defcon2_env([cia_idx, comecon_idx], space_used=True)
    env_a.step(card_action(cia_idx))
    env_a.step(ACT_MODE_OPS_EVENT_FIRST)
    env_a.step(ACT_OP_COUP)
    env_a.step(country_action(COUNTRY_BY_NAME["Angola"]))
    assert env_a.state.game_over and env_a.state.win_reason == WinReason.DEFCON_SUICIDE
    loser_a, trig_a, forced_a = classify_defcon_suicide(env_a.state)
    assert loser_a == Side.USSR and trig_a == Side.US
    assert forced_a is False, "Voluntary CIA blunder with safe card in hand must be DEFCON_UNFORCED!"

    # Case B: True hand squeeze — USSR ONLY holds CIA Created & Space is already used -> DEFCON_FORCED!
    env_b = _make_defcon2_env([cia_idx], space_used=True)
    env_b.step(card_action(cia_idx))
    env_b.step(ACT_MODE_OPS_EVENT_FIRST)
    env_b.step(ACT_OP_COUP)
    env_b.step(country_action(COUNTRY_BY_NAME["Angola"]))
    assert env_b.state.game_over and env_b.state.win_reason == WinReason.DEFCON_SUICIDE
    _, _, forced_b = classify_defcon_suicide(env_b.state)
    assert forced_b is True, "True hand squeeze (only CIA, Space used) must be DEFCON_FORCED!"

    # Case C: True self-triggered squeeze — USSR ONLY holds Duck & Cover (Space used) -> `trigger_actor == loser`,
    # yet NO legal move avoids DEFCON 1 -> must STILL be classified DEFCON_FORCED!
    env_c = _make_defcon2_env([duck_idx], space_used=True)
    env_c.step(card_action(duck_idx))
    env_c.step(ACT_MODE_OPS_EVENT_FIRST)
    assert env_c.state.game_over and env_c.state.win_reason == WinReason.DEFCON_SUICIDE
    loser_c, trig_c, forced_c = classify_defcon_suicide(env_c.state)
    assert loser_c == Side.USSR and trig_c == Side.USSR
    assert forced_c is True, "Self-triggered forced squeeze (only Duck & Cover, Space used) must be DEFCON_FORCED!"


def test_two_strike_severe_drift_rollback(tmp_path) -> None:
    from training.leaderboard import load_leaderboard, record_drift_gate_outcome

    lbp = tmp_path / "lb.json"
    s1, trig1 = record_drift_gate_outcome(True, strike_limit=2, path=lbp)
    assert s1 == 1 and not trig1
    # A healthy gate clears the strike counter
    s_ok, trig_ok = record_drift_gate_outcome(False, strike_limit=2, path=lbp)
    assert s_ok == 0 and not trig_ok
    # Two consecutive severe-drift gates request rollback & reset strikes
    s1b, trig1b = record_drift_gate_outcome(True, strike_limit=2, path=lbp)
    assert s1b == 1 and not trig1b
    s2, trig2 = record_drift_gate_outcome(True, strike_limit=2, path=lbp)
    assert s2 == 2 and trig2
    d = load_leaderboard(lbp)
    assert d["drift_strikes"] == 0 and d.get("rollback_requested_at", 0) > 0


def test_pure_rl_elo_mean_and_branchless_mixed_sampler() -> None:
    from eval.elo import compute_tournament_elo
    from training.common import (
        STEP_KIND_CLEAN_OPP_UNTRAINED,
        STEP_KIND_CLEAN_TRAIN,
        STEP_KIND_EXPLORE_EPS,
        STEP_KIND_EXPLORE_TEMP,
        sample_mixed_policy_actions,
    )

    # Unanchored pure-RL tournament must center around 1500.0 (matching solve_global_elo)
    elos = compute_tournament_elo(
        ["ckpt_a", "ckpt_b"],
        {("ckpt_a", "ckpt_b"): 60.0, ("ckpt_b", "ckpt_a"): 40.0},
        games_per_pair=40,
    )
    assert abs(0.5 * (elos["ckpt_a"] + elos["ckpt_b"]) - 1500.0) < 1.0
    assert elos["ckpt_a"] > elos["ckpt_b"]

    # Branchless mixed sampler must always pick legal actions & return exact base T=1.0 log_prob
    torch.manual_seed(42)
    mask = torch.zeros(12, 8, dtype=torch.bool)
    mask[:, :4] = True
    raw = torch.tensor([[10.0, 0.0, -5.0, -5.0, 0.0, 0.0, 0.0, 0.0]]).repeat(12, 1)
    masked = raw.masked_fill(~mask, -1e9)
    kinds = torch.tensor(
        [STEP_KIND_CLEAN_TRAIN] * 3
        + [STEP_KIND_EXPLORE_EPS] * 3
        + [STEP_KIND_EXPLORE_TEMP] * 3
        + [STEP_KIND_CLEAN_OPP_UNTRAINED] * 3,
        dtype=torch.int8,
    )
    acts, lps = sample_mixed_policy_actions(masked, mask, step_kind=kinds, rollout_temp=1.0, explore_eps=1.0, explore_temp=1.25)
    assert bool(mask.gather(1, acts.unsqueeze(1)).all().item())
    ref_lps = torch.distributions.Categorical(logits=masked).log_prob(acts)
    assert torch.allclose(lps, ref_lps, atol=1e-6)

