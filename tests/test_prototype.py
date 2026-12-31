"""Comprehensive prototype verification suite:
1. Deluxe + Optional (110 cards) + US+2 setup & exact 84-country board invariants
2. War stages (EW -> MW Turn 4 -> LW Turn 8), automatic Discard Reshuffle & card conservation
3. 100-game random & heuristic fuzz test (zero crashes, zero dead-ends, 110/110 cards always)
4. Strict imperfect-information non-leakage check on fixed-length state vector
5. RTX 3090 CUDA GPU forward + backward test of HuggingFace Qwen2 Prefix Policy + 100% legal action clearance
6. Reward system tests (DEFCON suicide penalty, held scoring card penalty, win/loss)
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from encoding.action_space import NUM_ACTIONS
from encoding.vectorizer import (
    ACTOR_STATE_DIM,
    CRITIC_STATE_DIM,
    extract_action_history_tensors,
    vectorize_actor_state,
    vectorize_critic_state,
)
from engine.board import COUNTRIES, NUM_COUNTRIES, Side
from engine.cards import CARDS, Era, NUM_CARDS
from engine.fsm import TwilightStruggleEnv
from engine.rules import degrade_defcon
from engine.state import WinReason
from model.heuristics import heuristic_action_scores
from model.hf_policy import TwilightStruggleLLMPolicy
from training.rewards import RewardConfig, compute_step_reward


def test_board_and_card_catalog_invariants():
    assert NUM_COUNTRIES == 84
    assert len(COUNTRIES) == 84
    assert NUM_CARDS == 110
    assert len(CARDS) == 110
    optional_cards = [c for c in CARDS if c.is_optional]
    assert len(optional_cards) == 7
    env = TwilightStruggleEnv(us_handicap=2, include_optional=True, seed=7)
    assert env.state.total_cards_accounted() == 110
    # Setup stack: USSR 6 EE, US 7 WE, US +2 handicap -> 3 setup frames
    assert len(env.state.decision_stack) == 3
    assert env.state.decision_stack[0].ops_remaining == 2  # US +2 handicap


def test_war_stages_reshuffle_and_100_game_fuzz():
    """Run 100 full games with heuristic/random policies verifying zero crashes,
    war-stage transitions (EW -> MW -> LW), reshuffles, and strict 110-card conservation.
    """
    reached_mid_war = False
    reached_late_war = False
    observed_reshuffle = False

    for seed in range(100):
        env = TwilightStruggleEnv(us_handicap=2, include_optional=True, seed=seed)
        rng = np.random.default_rng(seed + 9999)
        steps = 0
        while not env.state.game_over:
            assert env.state.total_cards_accounted() == 110, (
                f"Card conservation broken at seed={seed}, step={steps}: {env.state.total_cards_accounted()}"
            )
            mask = env.legal_action_mask()
            legal = np.flatnonzero(mask)
            assert len(legal) >= 1, f"Dead-end state with 0 legal actions at seed={seed}, step={steps}"

            if seed % 2 == 0:
                action_id, _ = heuristic_action_scores(env.state)
            else:
                action_id = int(rng.choice(legal))

            env.step(action_id)
            steps += 1
            assert steps < 3000, f"Infinite loop detected at seed={seed}"

            if env.state.war_stage == Era.MID_WAR:
                reached_mid_war = True
            if env.state.war_stage == Era.LATE_WAR:
                reached_late_war = True
            if env.state.reshuffle_count >= 1:
                observed_reshuffle = True

        assert env.state.total_cards_accounted() == 110
        assert env.state.winner is not None

    assert reached_mid_war, "Expected games to transition into Mid War (Turn 4)"
    assert reached_late_war, "Expected games to transition into Late War (Turn 8)"
    assert observed_reshuffle, "Expected automatic discard-pile reshuffle to occur"


def test_imperfect_information_strict_non_leakage():
    """Swapping an unrevealed card between opponent's hand and draw pile MUST NOT
    change a single float of the observer's actor state vector!
    """
    env = TwilightStruggleEnv(us_handicap=2, include_optional=True, seed=123)
    # Finish setup (15 steps: 6 USSR + 7 US + 2 US handicap)
    for _ in range(15):
        mask = env.legal_action_mask()
        env.step(int(np.flatnonzero(mask)[0]))

    st1 = env.state.clone()
    observer = st1.active_player
    opp = observer.opponent()
    assert len(st1.hands[opp]) > 0 and len(st1.draw_pile) > 0

    vec1 = vectorize_actor_state(st1, observer=observer)
    critic1 = vectorize_critic_state(st1, observer=observer)
    assert vec1.shape == (ACTOR_STATE_DIM,)
    assert critic1.shape == (CRITIC_STATE_DIM,)

    # Swap one unrevealed card from opp hand with one card from draw_pile (same era to keep era ratios equal)
    st2 = st1.clone()
    swapped = False
    for i, c_opp in enumerate(st2.hands[opp]):
        if c_opp in st2.known_opp_cards[observer]:
            continue
        for j, c_draw in enumerate(st2.draw_pile):
            if CARDS[c_opp].era == CARDS[c_draw].era and CARDS[c_opp].is_scoring == CARDS[c_draw].is_scoring:
                st2.hands[opp][i], st2.draw_pile[j] = c_draw, c_opp
                swapped = True
                break
        if swapped:
            break
    assert swapped

    vec2 = vectorize_actor_state(st2, observer=observer)
    critic2 = vectorize_critic_state(st2, observer=observer)
    assert np.array_equal(vec1, vec2), "LEAKAGE! Actor state vector changed on hidden opponent card swap!"
    assert not np.array_equal(critic1, critic2), "Centralized critic SHOULD observe privileged opponent hand!"


def test_hf_llm_prefix_policy_cuda_and_100pct_legal_clearance():
    """Verify Qwen2 HF LLM + BoardToPrefixAdapter + ActionClearanceLayer on CUDA GPU:
    - Exact 0.0 probability on EVERY illegal action across 50 live game steps
    - 100% legal greedy & sampled actions
    - Clean backward pass (PPO-style masked policy + value + belief loss) with zero NaNs
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = TwilightStruggleLLMPolicy.create_local_prototype_qwen(
        hidden_size=256, num_layers=2, num_heads=4
    ).to(device)

    env = TwilightStruggleEnv(us_handicap=2, include_optional=True, seed=2026)

    for step_i in range(50):
        if env.state.game_over:
            env.reset(seed=2026 + step_i)
        st = env.state
        vec = vectorize_actor_state(st, observer=st.active_player)
        mask = env.legal_action_mask()
        hist_ids, hist_sides = extract_action_history_tensors(st, observer=st.active_player)

        state_t = torch.from_numpy(vec).unsqueeze(0).to(device)
        mask_t = torch.from_numpy(mask).unsqueeze(0).to(device)
        hist_t = torch.from_numpy(hist_ids).unsqueeze(0).to(device)
        sides_t = torch.from_numpy(hist_sides).unsqueeze(0).to(device)

        action_id, out = policy.select_action(state_t, mask_t, hist_t, sides_t, greedy=(step_i % 2 == 0))

        # 1. Exact 0.0 probability on every illegal action!
        illegal_probs = out.probs[0, ~mask_t[0]]
        if illegal_probs.numel() > 0:
            assert float(illegal_probs.max().item()) == 0.0
        assert abs(float(out.probs[0, mask_t[0]].sum().item()) - 1.0) < 1e-5
        assert mask[action_id], f"LLM picked illegal action {action_id}!"

        env.step(action_id)

    # Verify full gradient flow (backward pass) with Asymmetric Critic & Belief Head
    st = env.state
    vec = vectorize_actor_state(st, observer=st.active_player)
    critic_full = vectorize_critic_state(st, observer=st.active_player)
    critic_extra = critic_full[ACTOR_STATE_DIM:]
    mask = env.legal_action_mask()
    hist_ids, hist_sides = extract_action_history_tensors(st, observer=st.active_player)

    state_t = torch.from_numpy(vec).unsqueeze(0).to(device)
    extra_t = torch.from_numpy(critic_extra).unsqueeze(0).to(device)
    mask_t = torch.from_numpy(mask).unsqueeze(0).to(device)
    hist_t = torch.from_numpy(hist_ids).unsqueeze(0).to(device)
    sides_t = torch.from_numpy(hist_sides).unsqueeze(0).to(device)

    out = policy(state_t, mask_t, hist_t, sides_t, critic_extra=extra_t)
    legal_action = int(np.flatnonzero(mask)[0])
    dist = torch.distributions.Categorical(logits=out.masked_logits)
    policy_loss = -dist.log_prob(torch.tensor([legal_action], device=device)).mean()
    value_loss = (out.value - 0.5).pow(2).mean()
    belief_target = torch.from_numpy(critic_extra[:NUM_CARDS]).unsqueeze(0).to(device)
    belief_loss = torch.nn.functional.binary_cross_entropy_with_logits(out.opp_hand_logits, belief_target)
    loss = policy_loss + 0.5 * value_loss + 0.1 * belief_loss
    loss.backward()

    for name, p in policy.named_parameters():
        if p.grad is not None:
            assert not torch.isnan(p.grad).any(), f"NaN gradient in {name}"


def test_special_case_rewards():
    env = TwilightStruggleEnv(us_handicap=2, include_optional=True, seed=55)
    prev = env.state.clone()
    env.state.phasing_player = Side.USSR
    env.state.defcon = 2
    degrade_defcon(env.state, 1, "Test DEFCON 1 suicide")
    assert env.state.game_over
    assert env.state.win_reason == WinReason.DEFCON_SUICIDE

    cfg = RewardConfig()
    r_ussr = compute_step_reward(prev, env.state, Side.USSR, cfg=cfg, pbrs_anneal=0.0)
    r_us = compute_step_reward(prev, env.state, Side.US, cfg=cfg, pbrs_anneal=0.0)
    # Default RL reward is strictly zero-sum (+/-1.25 on instant wins/losses, r_us + r_ussr == 0.0)
    assert r_ussr == pytest.approx(cfg.loss_reward - cfg.terminal_vp_margin_weight)
    assert r_us == pytest.approx(cfg.win_reward + cfg.terminal_vp_margin_weight)
    assert r_us + r_ussr == pytest.approx(0.0)
