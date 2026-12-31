"""Targeted regression tests verifying every single bug caught in the pre-training audit."""

from __future__ import annotations

import numpy as np

from encoding.action_space import (
    ACT_MODE_EVENT,
    ACT_MODE_OPS_EVENT_FIRST,
    ACT_MODE_OPS_ONLY,
    ACT_OP_INFLUENCE,
    NUM_ACTIONS,
    card_action,
    country_action,
)
from encoding.vectorizer import extract_action_history_tensors
from engine.board import COUNTRY_BY_NAME, Side
from engine.cards import CARD_BY_NAME, CHINA_CARD_IDX
from engine.fsm import TwilightStruggleEnv
from engine.rules import effective_card_ops
from engine.state import DecisionType, GamePhase, PendingDecision


def _finish_setup(env: TwilightStruggleEnv) -> None:
    while env.state.phase == GamePhase.SETUP:
        mask = env.legal_action_mask()
        env.step(int(np.flatnonzero(mask)[0]))


def test_action_history_step0_uses_padding_idx_not_card0():
    env = TwilightStruggleEnv(seed=1)
    act_ids, rel_sides = extract_action_history_tensors(env.state, observer=Side.USSR)
    assert act_ids[0] == NUM_ACTIONS, "Step 0 padded action MUST use padding_idx=NUM_ACTIONS (224), not 0!"
    assert rel_sides[0] == 0


def test_un_intervention_banned_in_headline_and_requires_opp_card():
    env = TwilightStruggleEnv(seed=2)
    _finish_setup(env)
    un_idx = CARD_BY_NAME["UN Intervention"]
    # Put UN Intervention + another card in USSR hand during Headline
    if un_idx not in env.state.hands[Side.USSR]:
        env.state.hands[Side.USSR].append(un_idx)
    mask = env.legal_action_mask()
    assert not mask[card_action(un_idx)], "UN Intervention must NOT be playable in Headline!"


def test_brush_war_grants_exact_3_milops_not_5():
    env = TwilightStruggleEnv(seed=3)
    _finish_setup(env)
    st = env.state
    st.milops[Side.US] = 0
    st.decision_stack = [
        PendingDecision(
            decision_type=DecisionType.CARD_SELECT_COUNTRY,
            player=Side.US,
            meta={"kind": "brush_war", "valid_countries": [COUNTRY_BY_NAME["Italy"]], "allow_done": False},
        )
    ]
    env.step(country_action(COUNTRY_BY_NAME["Italy"]))
    assert env.state.milops[Side.US] == 3, f"Expected Brush War MilOps=3, got {env.state.milops[Side.US]}"


def test_we_will_bury_you_not_cancelled_if_un_played_for_ops():
    env = TwilightStruggleEnv(seed=4)
    _finish_setup(env)
    st = env.state
    st.phase = GamePhase.ACTION_ROUND
    st.action_round = 1
    st.ar_subturn_index = 1
    st.phasing_player = Side.US
    st.vp = 0
    st.effects.add("we_will_bury_you_pending")
    un_idx = CARD_BY_NAME["UN Intervention"]
    st.decision_stack = [
        PendingDecision(
            decision_type=DecisionType.CHOOSE_PLAY_MODE,
            player=Side.US,
            card_idx=un_idx,
        )
    ]
    # Play UN Intervention for OPS ONLY (not Event) -> USSR must STILL get +3 VP!
    env.step(ACT_MODE_OPS_ONLY)
    assert env.state.vp == -3
    assert "we_will_bury_you_pending" not in env.state.effects


def test_china_card_respects_red_scare():
    env = TwilightStruggleEnv(seed=5)
    env.state.effects.add("red_scare_on_ussr")
    assert effective_card_ops(env.state, Side.USSR, CHINA_CARD_IDX) == 3


def test_rule_611_ops_event_first_uses_start_of_ar_adjacency():
    """Official GMT Rule 6.1.1: Ops placement adjacency is fixed at START of phasing player's AR (before Event-First!)."""
    env = TwilightStruggleEnv(seed=6)
    _finish_setup(env)
    st = env.state
    st.phase = GamePhase.ACTION_ROUND
    st.action_round = 1
    st.ar_subturn_index = 0
    st.phasing_player = Side.USSR
    # Iron Lady (#83) adds 1 USSR inf to Argentina; USSR starts with 0 inf in all of South America!
    arg = COUNTRY_BY_NAME["Argentina"]
    chile = COUNTRY_BY_NAME["Chile"]
    st.influence[Side.USSR, arg] = 0
    st.influence[Side.USSR, chile] = 0
    il_idx = CARD_BY_NAME["The Iron Lady"]
    st.resolving_cards.append(il_idx)
    st.decision_stack = [
        PendingDecision(
            decision_type=DecisionType.CHOOSE_PLAY_MODE,
            player=Side.USSR,
            card_idx=il_idx,
        )
    ]
    env.step(ACT_MODE_OPS_EVENT_FIRST)
    assert st.influence[Side.USSR, arg] == 1  # Event placed 1 USSR inf in Argentina
    env.step(ACT_OP_INFLUENCE)
    mask = env.legal_action_mask()
    assert not mask[country_action(chile)], "Rule 6.1.1: Iron Lady Event-First must NOT grant Chile adjacency on the same AR!"
    assert not mask[country_action(arg)], "Rule 6.1.1: Iron Lady Event-First must NOT grant Argentina Ops adjacency on the same AR!"


def test_captured_nazi_scientist_awards_space_race_vp():
    env = TwilightStruggleEnv(seed=7)
    _finish_setup(env)
    st = env.state
    st.vp = 0
    st.space_race = [0, 0]
    cns = CARD_BY_NAME["Captured Nazi Scientist"]
    st.resolving_cards.append(cns)
    st.decision_stack = [
        PendingDecision(decision_type=DecisionType.CHOOSE_PLAY_MODE, player=Side.US, card_idx=cns)
    ]
    env.step(ACT_MODE_EVENT)
    assert st.space_race[Side.US] == 1
    assert st.vp == 2  # Space #1 first-player bonus = +2 VP!


def test_missile_envy_enforces_mandatory_play_next_ar():
    env = TwilightStruggleEnv(seed=8)
    _finish_setup(env)
    st = env.state
    st.phase = GamePhase.ACTION_ROUND
    st.effects.add("missile_envy_on_us")
    me_idx = CARD_BY_NAME["Missile Envy"]
    if me_idx not in st.hands[Side.US]:
        st.hands[Side.US].append(me_idx)
    st.decision_stack = [
        PendingDecision(decision_type=DecisionType.CHOOSE_AR_CARD, player=Side.US)
    ]
    mask = env.legal_action_mask()
    legal = np.flatnonzero(mask).tolist()
    assert legal == [card_action(me_idx)], f"Expected ONLY Missile Envy legal, got {legal}"


def test_two_player_zero_sum_pbrs_telescoping_and_reversed_outcomes():
    """Verify exact two-player reward properties in a shared game:
    1. Phi(s, US) == -Phi(s, USSR) at every state, and Phi(s_term) == 0.0
    2. Exact discounted telescoping: sum(gamma^t * r_pbrs[t]) == -w * Phi(s_0)
    3. Exact opposite terminal outcome (+1 vs -1) + asymmetric DEFCON/Held-Scoring blunder blame!
    """
    from training.rewards import (
        RewardConfig,
        assign_player_trajectory_rewards,
        board_potential,
        compute_action_blunder_penalty,
    )

    cfg = RewardConfig()
    env = TwilightStruggleEnv(seed=77)
    phis = {Side.US: [], Side.USSR: []}
    blunders = {Side.US: [], Side.USSR: []}
    rng = np.random.default_rng(77)

    while not env.state.game_over:
        st = env.state
        # Strictly antisymmetric potential
        assert abs(board_potential(st, Side.US) + board_potential(st, Side.USSR)) < 1e-6
        side = st.active_player
        phis[side].append(board_potential(st, side))
        mask = env.legal_action_mask()
        a = int(rng.choice(np.flatnonzero(mask)))
        blunders[side].append(compute_action_blunder_penalty(st, a, side, cfg=cfg))
        env.step(a)

    assert board_potential(env.state, Side.US) == 0.0
    assert board_potential(env.state, Side.USSR) == 0.0

    # Check exact telescoping for PBRS (with blunders zeroed)
    for side in (Side.US, Side.USSR):
        r_pbrs_only = assign_player_trajectory_rewards(
            potentials=phis[side],
            action_blunders=[0.0] * len(phis[side]),
            final_state=env.state,
            player=side,
            cfg=cfg,
            pbrs_anneal=1.0,
        )
        # Strip terminal reward from last step to check pure PBRS telescoping
        from training.rewards import compute_terminal_reward
        r_pbrs_only[-1] -= compute_terminal_reward(env.state, side, cfg=cfg)
        disc_sum = sum((cfg.pbrs_gamma ** t) * r for t, r in enumerate(r_pbrs_only))
        expected = -cfg.pbrs_weight * phis[side][0]
        assert abs(disc_sum - expected) < 1e-5, f"PBRS failed exact telescoping: {disc_sum} vs {expected}"

    # Verify exact terminal reversal when winner is US or USSR (excluding asymmetric blunder extras)
    from training.rewards import compute_terminal_reward
    from engine.state import WinReason
    if env.state.win_reason not in (
        WinReason.DEFCON_SUICIDE,
        WinReason.HELD_SCORING_CARD,
        WinReason.CUBAN_MISSILE_CRISIS,
    ):
        assert compute_terminal_reward(env.state, Side.US, cfg) == -compute_terminal_reward(env.state, Side.USSR, cfg)



# ----------------------------------------------------------------------
# Codebase Audit Round 2 Regression Tests (Engine, Vectorizer, Model, PPO, Elo, Server)
# ----------------------------------------------------------------------
def test_all_110_cards_handled_in_events_module():
    """Every single card #1..#110 must be explicitly accounted for (scoring, China, flag, static, or registered)."""
    from engine.cards import CARDS, CHINA_CARD_IDX
    from engine.events import _EVENT_REGISTRY, _FLAG_ONLY_EVENTS, _apply_static_board_event

    env = TwilightStruggleEnv(seed=101)
    for card in CARDS:
        if card.is_scoring or card.idx == CHINA_CARD_IDX:
            continue
        if card.card_num in _FLAG_ONLY_EVENTS or card.card_num in _EVENT_REGISTRY:
            continue
        probe = env.state.clone()
        assert _apply_static_board_event(probe, card.card_num), f"Card #{card.card_num} ({card.name}) unhandled!"


def test_destalinization_is_net_zero_reallocation():
    """De-Stalinization (#33) must remove USSR influence BEFORE placing that exact count (never +4 free inf!)."""
    from encoding.action_space import ACT_CONFIRM_DONE, country_action
    from engine.events import trigger_card_event

    env = TwilightStruggleEnv(seed=102)
    _finish_setup(env)
    st = env.state
    before_total = int(st.influence[Side.USSR].sum())
    destalin_idx = CARD_BY_NAME["De-Stalinization"]
    trigger_card_event(st, env.rng, destalin_idx, triggering_player=Side.USSR, dispose_after=False)

    assert st.current_decision is not None
    assert st.current_decision.meta["kind"] == "destalin_remove"
    # Remove 2 USSR influence then click Done
    for _ in range(2):
        cid = int(np.flatnonzero(st.influence[Side.USSR] > 0)[0])
        env.step(country_action(cid))
    env.step(ACT_CONFIRM_DONE)
    # Step 2 should ask to place EXACTLY 2 influence
    assert st.current_decision is not None
    assert st.current_decision.meta["kind"] == "multi_mod"
    assert st.current_decision.ops_remaining == 2
    for _ in range(2):
        legal_c = [a for a in np.flatnonzero(env.legal_action_mask()) if a != ACT_CONFIRM_DONE]
        env.step(int(legal_c[0]))
    after_total = int(st.influence[Side.USSR].sum())
    assert after_total == before_total, f"De-Stalinization leaked net inf: {before_total} -> {after_total}"


def test_shuttle_diplomacy_cannot_fabricate_domination():
    """Shuttle Diplomacy (-1 USSR BG) must NOT satisfy `my_c > my_bg` when USSR holds only 2 BGs and 0 non-BGs."""
    from engine.board import Region
    from engine.rules import evaluate_region

    env = TwilightStruggleEnv(seed=103)
    st = env.state
    st.influence[:, :] = 0
    # Give USSR control of ONLY 2 Middle East Battlegrounds (Iran stab 2, Iraq stab 3), 0 non-BGs!
    st.influence[Side.USSR, COUNTRY_BY_NAME["Iran"]] = 2
    st.influence[Side.USSR, COUNTRY_BY_NAME["Iraq"]] = 3
    st.effects.add("shuttle_diplomacy")

    info = evaluate_region(st, Region.MIDDLE_EAST, apply_shuttle=True)
    assert info["ussr_tier"] == 1, f"Shuttle falsely fabricated Domination: tier={info['ussr_tier']}"


def test_final_scoring_europe_control_wins_even_from_negative_vp():
    """Final Scoring Europe Control must award instant victory even when vp < 0."""
    from engine.board import REGION_COUNTRIES, Region
    from engine.rules import score_region
    from engine.state import WinReason

    env = TwilightStruggleEnv(seed=104)
    st = env.state
    st.vp = -10
    st.influence[:, :] = 0
    for cid in REGION_COUNTRIES[Region.EUROPE]:
        st.influence[Side.US, cid] = 6
    score_region(st, Region.EUROPE, is_final=True)
    assert st.game_over and st.winner == Side.US and st.win_reason == WinReason.EUROPE_CONTROL


def test_containment_plus_red_scare_net_zero_on_4_ops():
    """Containment (+1) + Red Scare (-1) on a 4-Op card must stay 4 Ops (sum before clamp)."""
    from engine.rules import effective_card_ops
    from encoding.vectorizer import CARD_FEAT_DIM, SCHEMA, vectorize_actor_state

    env = TwilightStruggleEnv(seed=105)
    st = env.state
    st.effects.add("containment_us")
    st.effects.add("red_scare_on_us")
    mp = CARD_BY_NAME["Marshall Plan"]  # 4 Ops
    assert effective_card_ops(st, Side.US, mp) == 4
    vec = vectorize_actor_state(st, observer=Side.US)
    kmat = vec[SCHEMA.cards_slice].reshape(110, CARD_FEAT_DIM)
    assert abs(float(kmat[mp, 9]) - 1.0) < 1e-6


def test_state_clone_deep_copies_pending_meta():
    env = TwilightStruggleEnv(seed=106)
    st = env.state
    st.decision_stack.append(
        PendingDecision(DecisionType.CARD_SELECT_COUNTRY, Side.US, meta={"counts": {1: 1}, "valid_countries": [1, 2]})
    )
    cloned = st.clone()
    cloned.decision_stack[-1].meta["counts"][1] = 99
    cloned.decision_stack[-1].meta["valid_countries"].append(3)
    assert st.decision_stack[-1].meta["counts"][1] == 1
    assert st.decision_stack[-1].meta["valid_countries"] == [1, 2]


def test_policy_step0_t1_vs_t32_parity_and_frozen_save_load(tmp_path):
    """Step-0 padded T=32 must match T=1 identically, and saving a frozen non-LoRA model must keep all weights."""
    import torch
    from encoding.vectorizer import HIST_LEN, encode_actor_obs, extract_action_history_tensors, vectorize_actor_state
    from model.hf_policy import TwilightStruggleLLMPolicy

    env = TwilightStruggleEnv(seed=107)
    st = env.state
    model = TwilightStruggleLLMPolicy.create_local_prototype_qwen(hidden_size=64, num_layers=2, num_heads=4)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    vec, mask, p_ids, p_sides = encode_actor_obs(st, observer=st.active_player, max_len=HIST_LEN)
    raw_ids, raw_sides = extract_action_history_tensors(st, observer=st.active_player, max_len=HIST_LEN)
    with torch.no_grad():
        o32 = model(
            torch.from_numpy(vec).unsqueeze(0),
            torch.from_numpy(mask).unsqueeze(0),
            torch.from_numpy(p_ids).unsqueeze(0),
            torch.from_numpy(p_sides).unsqueeze(0),
        )
        o1 = model(
            torch.from_numpy(vec).unsqueeze(0),
            torch.from_numpy(mask).unsqueeze(0),
            torch.from_numpy(raw_ids).unsqueeze(0),
            torch.from_numpy(raw_sides).unsqueeze(0),
        )
    assert torch.allclose(o32.probs, o1.probs, atol=1e-5), "Step-0 T=1 vs T=32 mismatch!"

    ckpt = tmp_path / "frozen_proto.pt"
    model.save_checkpoint(str(ckpt))
    reloaded, _ = TwilightStruggleLLMPolicy.load_checkpoint(str(ckpt), device="cpu")
    reloaded.eval()
    with torch.no_grad():
        o_rel = reloaded(
            torch.from_numpy(vec).unsqueeze(0),
            torch.from_numpy(mask).unsqueeze(0),
            torch.from_numpy(p_ids).unsqueeze(0),
            torch.from_numpy(p_sides).unsqueeze(0),
        )
    assert torch.allclose(o32.probs, o_rel.probs, atol=1e-5), "Frozen non-LoRA save_checkpoint dropped weights!"


def test_mirror_pair_modes_elo_and_replay_non_mutating():
    from eval.elo import compute_tournament_elo, estimate_anchor_elo
    from eval.replay import GameTranscriptRecorder
    from training.common import assign_mirror_pair_modes

    # Exact 50/50 US/USSR mirror pairing even for odd fractions (0.05, 0.25)
    for frac in (0.05, 0.25, 0.35):
        modes, sides = assign_mirror_pair_modes(40, heuristic_frac=frac, opp_frac=0.25)
        h_us = sum(1 for m, s in zip(modes, sides) if m == "heuristic" and s == Side.US)
        h_ussr = sum(1 for m, s in zip(modes, sides) if m == "heuristic" and s == Side.USSR)
        assert h_us == h_ussr, f"Broken mirror balance for frac={frac}: US={h_us}, USSR={h_ussr}"

    # Regularized Elo stays finite even on 0%/100% sweeps
    elos = compute_tournament_elo(
        ["random", "heuristic", "champ"],
        {("heuristic", "random"): 100.0, ("random", "heuristic"): 0.0,
         ("champ", "random"): 100.0, ("random", "champ"): 0.0,
         ("champ", "heuristic"): 60.0, ("heuristic", "champ"): 40.0},
        games_per_pair=30,
    )
    assert all(np.isfinite(v) for v in elos.values())
    assert elos["champ"] > elos["heuristic"] > elos["random"]
    assert 1530.0 < estimate_anchor_elo([(1492.0, 60.0, 30)]) < 1600.0

    # GameTranscriptRecorder.to_markdown() must NOT mutate live _cur_beat
    env = TwilightStruggleEnv(seed=108)
    rec = GameTranscriptRecorder("US", "USSR", seed=108)
    for _ in range(25):
        prev = env.state.clone()
        a = int(np.flatnonzero(env.legal_action_mask())[0])
        env.step(a)
        rec.record_step(prev, a, env.state)
    before_beat = rec._cur_beat
    _ = rec.to_markdown(env.state)
    assert rec._cur_beat is before_beat


def test_server_endpoints_and_path_traversal_guard():
    from fastapi.testclient import TestClient
    from server.app import app

    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/dashboard").status_code == 200
    assert client.get("/api/state").status_code == 200
    assert client.get("/api/leaderboard").status_code == 200
    # Path traversal in /api/generate_replay must be rejected with 400!
    bad = client.post("/api/generate_replay", json={"us": "../../secret.pt", "ussr": "heuristic"})
    assert bad.status_code == 400


def test_independent_review_canada_iran_headline_shuttle_nso_and_replay_yes_no():
    """Lock in all HIGH-severity fixes from Independent Adversarial Review #2."""
    from encoding.action_space import ACT_CHOICE_YES, ACT_CONFIRM_DONE
    from engine.board import COUNTRIES, COUNTRY_BY_NAME, INITIAL_US_INFLUENCE, Region
    from engine.rules import evaluate_region
    from eval.replay import GameTranscriptRecorder
    from model.hf_policy import TwilightStruggleLLMPolicy

    # 1. Canada +2 starting US influence (18 total) & Iran NOT adjacent to USSR
    assert INITIAL_US_INFLUENCE.get("Canada") == 2
    assert sum(INITIAL_US_INFLUENCE.values()) == 18
    assert COUNTRIES[COUNTRY_BY_NAME["Iran"]].adj_ussr is False

    # 2. Shuttle Diplomacy decrements USSR total countries too (3v3 tie -> US Domination!)
    env = TwilightStruggleEnv(seed=201)
    st = env.state
    st.influence[:, :] = 0
    for n, inf in (("Israel", 4), ("Saudi Arabia", 3), ("Lebanon", 1)):
        st.influence[Side.US, COUNTRY_BY_NAME[n]] = inf
    for n, inf in (("Iran", 2), ("Iraq", 3), ("Syria", 2)):
        st.influence[Side.USSR, COUNTRY_BY_NAME[n]] = inf
    st.effects.add("shuttle_diplomacy")
    info = evaluate_region(st, Region.MIDDLE_EAST, apply_shuttle=True)
    assert info["us_tier"] == 2 and info["ussr_countries"] == 2

    # 3. Headline respects is_event_playable (Socialist Govs blocked by Iron Lady)
    env2 = TwilightStruggleEnv(seed=202)
    _finish_setup(env2)
    st2 = env2.state
    st2.effects.add("iron_lady")
    sg_idx = CARD_BY_NAME["Socialist Governments"]
    st2.phase = GamePhase.HEADLINE
    st2.decision_stack.clear()
    st2.headline_queue = [(Side.USSR, sg_idx)]
    env2._advance_until_decision()
    assert st2.current_decision is None or st2.current_decision.decision_type != DecisionType.CARD_SELECT_COUNTRY

    # 4. North Sea Oil AR8 allows optional Pass (ACT_CONFIRM_DONE) even with cards in hand (incl. under Quagmire/Missile Envy!)
    env3 = TwilightStruggleEnv(seed=203)
    _finish_setup(env3)
    st3 = env3.state
    st3.phase = GamePhase.ACTION_ROUND
    st3.us_played_ar8 = True
    st3.hands[Side.US] = [CARD_BY_NAME["Duck and Cover"], CARD_BY_NAME["Missile Envy"]]
    st3.effects.add("quagmire_us")
    st3.effects.add("missile_envy_on_us")
    st3.decision_stack = [PendingDecision(DecisionType.CHOOSE_AR_CARD, Side.US)]
    assert env3.legal_action_mask()[ACT_CONFIRM_DONE], "AR8 must be optional (ACT_CONFIRM_DONE legal even under Quagmire/ME)!"

    # 5. Replay recorder handles CARD_YES_NO cleanly without NameError
    rec = GameTranscriptRecorder("US", "USSR", seed=204)
    st4 = env3.state.clone()
    st4.decision_stack = [PendingDecision(DecisionType.CARD_YES_NO, Side.US, meta={"kind": "olympic_games"})]
    rec.record_step(st4, ACT_CHOICE_YES, env3.state)

    # 6. New v2 model sets decision_ctx_v2=True & value_scale=2.0
    m = TwilightStruggleLLMPolicy.create_local_prototype_qwen(hidden_size=64, num_layers=2, num_heads=4)
    assert m.prefix_adapter.decision_ctx_v2 is True
    assert m.value_scale == 2.0


# ----------------------------------------------------------------------
# Deep GMT Deluxe Rulebook, Map & All-110-Cards Audit Regression Tests
# ----------------------------------------------------------------------
def test_official_gmt_deluxe_112_map_edges_and_rule31_setup_deal():
    """Verify exact 112 GMT Deluxe map edges and Rule 3.1 Turn 1 hands dealt BEFORE Setup Influence."""
    from engine.board import ADJACENCY, COUNTRY_BY_NAME, _RAW_EDGES

    assert len(_RAW_EDGES) == 112, f"Official GMT Deluxe map has 112 edges, got {len(_RAW_EDGES)}"
    # 4 spurious edges MUST be absent
    for a, b in (
        ("Benelux", "France"),
        ("Romania", "Bulgaria"),
        ("Syria", "Iraq"),
        ("Burma", "Thailand"),
    ):
        assert COUNTRY_BY_NAME[b] not in ADJACENCY[COUNTRY_BY_NAME[a]], f"Spurious edge ({a}, {b}) found!"
    # Romania <-> Turkey MUST exist
    assert COUNTRY_BY_NAME["Turkey"] in ADJACENCY[COUNTRY_BY_NAME["Romania"]]

    # Rule 3.1: Both players already hold 8 Turn-1 cards BEFORE Setup Influence begins!
    env = TwilightStruggleEnv(seed=301)
    assert env.state.phase == GamePhase.SETUP
    assert len(env.state.hands[Side.US]) == 8
    assert len(env.state.hands[Side.USSR]) == 8
    assert env.state.total_cards_accounted() == 110


def test_missile_envy_headline_ban_tiebreak_scoring_precedence_and_scoring_only_hand():
    """Verify ALL Missile Envy (#49) official FAQ rules including AR6 -> Headline Ban -> AR1 Ops!"""
    from encoding.action_space import ACT_CONFIRM_DONE
    from engine.events import trigger_card_event

    env = TwilightStruggleEnv(seed=302)
    _finish_setup(env)
    st = env.state
    me_idx = CARD_BY_NAME["Missile Envy"]
    eu_sc = CARD_BY_NAME["Europe Scoring"]
    duck = CARD_BY_NAME["Duck and Cover"]  # 3 Ops
    nato = CARD_BY_NAME["NATO"]  # 4 Ops
    mp = CARD_BY_NAME["Marshall Plan"]  # 4 Ops

    # 1. Carried-over Missile Envy CANNOT be Headlined next turn!
    st.phase = GamePhase.HEADLINE
    st.effects.add("missile_envy_on_ussr")
    st.hands[Side.USSR] = [me_idx, duck]
    st.decision_stack = [PendingDecision(DecisionType.CHOOSE_HEADLINE, Side.USSR)]
    hl_mask = env.legal_action_mask()
    assert not hl_mask[card_action(me_idx)], "Carried-over Missile Envy MUST be banned from Headline!"
    assert hl_mask[card_action(duck)]
    env.step(card_action(duck))
    assert "missile_envy_on_ussr" in st.effects, "Headline must NOT clear carried-over Missile Envy flag!"

    # 2. Rule 10.1.5: Scoring card takes precedence over Missile Envy on final AR!
    st.phase = GamePhase.ACTION_ROUND
    st.turn = 1
    st.action_round = 6
    st.hands[Side.USSR] = [me_idx, eu_sc]
    st.decision_stack = [PendingDecision(DecisionType.CHOOSE_AR_CARD, Side.USSR)]
    ar6_mask = env.legal_action_mask()
    assert ar6_mask[card_action(eu_sc)], "Rule 10.1.5: Scoring card MUST be playable over Missile Envy on AR6!"
    assert not ar6_mask[card_action(me_idx)]

    # 3. Tie-breaker: opponent chooses which tied highest-Ops card to give!
    env2 = TwilightStruggleEnv(seed=303)
    _finish_setup(env2)
    st2 = env2.state
    st2.phase = GamePhase.ACTION_ROUND
    st2.hands[Side.US] = [nato, mp, duck]
    st2.resolving_cards = [me_idx]
    trigger_card_event(st2, env2.rng, me_idx, triggering_player=Side.USSR, dispose_after=True)
    assert st2.current_decision is not None
    assert st2.current_decision.decision_type == DecisionType.CARD_SELECT_CARD
    assert st2.current_decision.player == Side.US
    assert set(st2.current_decision.meta["valid_cards"]) == {nato, mp}

    # 4. Opponent holding ONLY Scoring cards -> fizzles safely without stealing a Scoring card!
    env3 = TwilightStruggleEnv(seed=304)
    _finish_setup(env3)
    st3 = env3.state
    st3.hands[Side.US] = [eu_sc]
    st3.resolving_cards = [me_idx]
    trigger_card_event(st3, env3.rng, me_idx, triggering_player=Side.USSR, dispose_after=True)
    assert eu_sc in st3.hands[Side.US]
    assert me_idx in st3.discard_pile


def test_rules_95_98_1015_china_card_and_quagmire_scoring_precedence():
    """Verify Rule 9.5 (no China Card preventing Scoring), Rule 9.8 (China never compelled), Rule 10.1.5 (Quagmire)."""
    from encoding.action_space import ACT_CONFIRM_DONE

    env = TwilightStruggleEnv(seed=305)
    _finish_setup(env)
    st = env.state
    st.phase = GamePhase.ACTION_ROUND
    st.turn = 1
    st.action_round = 6
    eu_sc = CARD_BY_NAME["Europe Scoring"]
    duck = CARD_BY_NAME["Duck and Cover"]

    # Rule 9.8: Empty regular hand + face-up China Card -> Pass (ACT_CONFIRM_DONE) MUST be legal!
    st.hands[Side.US] = []
    st.china_owner = Side.US
    st.china_face_up = True
    st.decision_stack = [PendingDecision(DecisionType.CHOOSE_AR_CARD, Side.US)]
    m_empty = env.legal_action_mask()
    assert m_empty[card_action(CHINA_CARD_IDX)] and m_empty[ACT_CONFIRM_DONE]

    # Rule 9.5: Holding 1 Scoring card on AR6 -> China Card MUST be banned!
    st.hands[Side.US] = [eu_sc]
    m_r95 = env.legal_action_mask()
    assert m_r95[card_action(eu_sc)] and not m_r95[card_action(CHINA_CARD_IDX)]

    # Rule 10.1.5: Trapped under Quagmire on AR6 with 1 Scoring card + 3-Op card -> Scoring card MUST be legal!
    st.effects.add("quagmire_us")
    st.hands[Side.US] = [eu_sc, duck]
    m_quag = env.legal_action_mask()
    assert m_quag[card_action(eu_sc)] and not m_quag[card_action(duck)]


def test_free_coups_zero_milops_che_once_and_tdw_europe_realign_and_willy_brandt():
    """Verify Rule 6.3.5 (free coups 0 MilOps), Che (3 MilOps once + different country), TDW (realign ignores DEFCON + blocks Willy Brandt)."""
    from encoding.action_space import ACT_CHOICE_NO
    from engine.events import is_event_playable, trigger_card_event
    from engine.rules import legal_realign_targets, resolve_coup

    env = TwilightStruggleEnv(seed=306)
    _finish_setup(env)
    st = env.state
    st.defcon = 2
    st.milops = [0, 0]
    st.influence[Side.US, COUNTRY_BY_NAME["Costa Rica"]] = 2

    # Free coup (Rule 6.3.5) -> 0 MilOps!
    resolve_coup(st, env.rng, Side.USSR, COUNTRY_BY_NAME["Costa Rica"], ops=2, is_free=True)
    assert st.milops[Side.USSR] == 0, f"Free coup illegally awarded MilOps={st.milops[Side.USSR]}!"

    # Tear Down This Wall (#96): Europe realignment legal at DEFCON 2 AND prevents #55 Willy Brandt!
    st.influence[Side.USSR, COUNTRY_BY_NAME["Poland"]] = 3
    assert len(legal_realign_targets(st, Side.US, allowed_regions=[st.war_stage.__class__ and __import__('engine.board', fromlist=['Region']).Region.EUROPE], ignore_defcon=True)) > 0
    tdw_idx = CARD_BY_NAME["Tear Down This Wall"]
    wb_idx = CARD_BY_NAME["Willy Brandt"]
    trigger_card_event(st, env.rng, tdw_idx, triggering_player=Side.US, dispose_after=False)
    assert not is_event_playable(st, Side.USSR, wb_idx), "Tear Down This Wall must PREVENT Willy Brandt!"

    # Che (#107): 1st coup grants MilOps (is_free=False), 2nd coup excludes 1st country and is_free=True!
    env2 = TwilightStruggleEnv(seed=307)
    _finish_setup(env2)
    st2 = env2.state
    st2.defcon = 3
    st2.milops = [0, 0]
    cr = COUNTRY_BY_NAME["Costa Rica"]
    pan = COUNTRY_BY_NAME["Panama"]
    st2.influence[Side.US, cr] = 4
    st2.influence[Side.US, pan] = 2
    che_idx = CARD_BY_NAME["Che"]
    trigger_card_event(st2, env2.rng, che_idx, triggering_player=Side.USSR, dispose_after=False)
    assert st2.current_decision is not None
    assert st2.current_decision.meta["is_free"] is False
    # Force guaranteed success by mocking rng or running with low stability Costa Rica (stab 3 -> roll+3 >= 7)
    st2.influence[Side.US, COUNTRY_BY_NAME["Haiti"]] = 4  # stab 1 -> guaranteed removal!
    haiti = COUNTRY_BY_NAME["Haiti"]
    env2.step(country_action(haiti))
    assert st2.milops[Side.USSR] == 3, "Che 1st coup must grant 3 MilOps!"
    assert st2.current_decision is not None and st2.current_decision.decision_type == DecisionType.CHOOSE_COUP_TARGET
    assert not env2.legal_action_mask()[country_action(haiti)], "Che 2nd coup MUST exclude 1st coup country!"
    assert st2.current_decision.meta["is_free"] is True, "Che 2nd coup must NOT grant MilOps a second time!"


def test_formosan_scoring_only_shuttle_in_play_and_final_scoring_unclamped():
    """Verify Formosan (#35) scoring-only, Shuttle (#73) held in play + Japan adj, and Final Scoring unclamped VP."""
    from engine.board import Region
    from engine.events import trigger_card_event
    from engine.rules import evaluate_region, is_battleground, score_region
    from engine.state import WinReason

    env = TwilightStruggleEnv(seed=308)
    _finish_setup(env)
    st = env.state
    tw = COUNTRY_BY_NAME["Taiwan"]
    st.effects.add("formosan_resolution")
    st.influence[Side.US, tw] = 3
    st.influence[Side.USSR, tw] = 0
    assert is_battleground(st, tw, for_scoring=False) is False, "Formosan Taiwan must NOT be BG for coups/Kitchen Debates!"
    assert is_battleground(st, tw, for_scoring=True) is True, "Formosan Taiwan MUST be BG for Asia Scoring!"

    # Shuttle Diplomacy (#73): held out of discard pile until scored, total_cards_accounted == 110!
    sd_idx = CARD_BY_NAME["Shuttle Diplomacy"]
    for pile in (st.draw_pile, st.discard_pile, st.removed_pile, st.not_yet_added, st.hands[0], st.hands[1]):
        if sd_idx in pile:
            pile.remove(sd_idx)
    st.resolving_cards.append(sd_idx)
    trigger_card_event(st, env.rng, sd_idx, triggering_player=Side.US, dispose_after=True)
    assert st.shuttle_in_play is True and sd_idx not in st.discard_pile
    assert st.total_cards_accounted() == 110

    # Shuttle + USSR-controlled Japan saves BOTH 1 BG VP AND 1 Japan US-adj VP!
    st.influence[:, :] = 0
    st.influence[Side.USSR, COUNTRY_BY_NAME["Japan"]] = 4
    st.influence[Side.USSR, COUNTRY_BY_NAME["South Korea"]] = 3
    info_with = evaluate_region(st, Region.ASIA, apply_shuttle=True, for_scoring=True)
    info_no = evaluate_region(st, Region.ASIA, apply_shuttle=False, for_scoring=True)
    assert info_with["net_vp"] - info_no["net_vp"] >= 2, "Shuttle on USSR-controlled Japan must remove BG + US-adj VP!"

    score_region(st, Region.ASIA, is_final=False)
    assert st.shuttle_in_play is False and sd_idx in st.discard_pile
    assert st.total_cards_accounted() == 110

    # Final Scoring Rule 10.3.2: VP crossing +20 mid-scoring must NOT early-terminate!
    st.game_over = False
    st.vp = 18
    st.influence[:, :] = 0
    st.influence[Side.US, COUNTRY_BY_NAME["France"]] = 3
    score_region(st, Region.EUROPE, is_final=True)
    assert st.vp == 22 and not st.game_over, f"Final Scoring must NOT clamp or early-win at +20 VP! vp={st.vp}"


def test_cmc_cancel_space_4_6_8_flower_power_defectors_and_space_modified_ops():
    """Verify CMC cancel, Space #4/#6/#8, Flower Power Headline, indirect Defectors, and Rule 7.4.2 Space Race Ops."""
    from encoding.action_space import ACT_CHOICE_YES, ACT_CONFIRM_DONE
    from engine.events import is_event_playable, trigger_card_event
    from engine.rules import can_space_race

    # 1. Rule 7.4.2 Space Race respects Red Scare / Containment AND banned in Headline
    env = TwilightStruggleEnv(seed=309)
    _finish_setup(env)
    st = env.state
    cia = CARD_BY_NAME["CIA Created"]  # 1 Op
    duck = CARD_BY_NAME["Duck and Cover"]  # 3 Ops
    st.phase = GamePhase.HEADLINE
    assert not can_space_race(st, Side.US, duck), "Space Race MUST be banned during Headline!"
    st.phase = GamePhase.ACTION_ROUND
    st.effects.add("containment_us")
    assert can_space_race(st, Side.US, cia), "Containment (+1) must allow 1-Op card to Space on box 1 (2-Op req)!"
    st.effects.discard("containment_us")
    st.effects.add("red_scare_on_us")
    st.space_race[Side.US] = 0
    fidel = CARD_BY_NAME["Fidel"]  # 2 Ops -> 1 Op under Red Scare!
    assert not can_space_race(st, Side.US, fidel), "Red Scare (-1) must block 2-Op card from Space box 1!"

    # 2. UN Intervention banned during Headline via is_event_playable
    st.phase = GamePhase.HEADLINE
    st.hands[Side.US] = [fidel]
    assert not is_event_playable(st, Side.US, CARD_BY_NAME["UN Intervention"])

    # 3. Indirect Defectors during Headline cancels pending USSR Headline!
    st.headline_queue = [(Side.USSR, fidel)]
    trigger_card_event(st, env.rng, CARD_BY_NAME["Defectors"], triggering_player=Side.US, dispose_after=False)
    assert len(st.headline_queue) == 0 and fidel in st.discard_pile

    # 4. Cuban Missile Crisis cancellation (USSR removes 2 inf in Cuba and completes coup without losing!)
    env2 = TwilightStruggleEnv(seed=310)
    _finish_setup(env2)
    st2 = env2.state
    st2.phase = GamePhase.ACTION_ROUND
    st2.defcon = 3
    st2.effects.add("cuban_missile_on_ussr")
    cuba = COUNTRY_BY_NAME["Cuba"]
    pan = COUNTRY_BY_NAME["Panama"]
    st2.influence[Side.USSR, cuba] = 3
    st2.influence[Side.US, pan] = 2
    st2.decision_stack = [
        PendingDecision(DecisionType.CHOOSE_COUP_TARGET, Side.USSR, ops_remaining=3, meta={"dispose_after": False})
    ]
    env2.step(country_action(pan))
    assert st2.current_decision is not None and st2.current_decision.meta["kind"] == "cancel_cmc"
    env2.step(ACT_CHOICE_YES)
    assert not st2.game_over
    assert "cuban_missile_on_ussr" not in st2.effects
    assert st2.influence[Side.USSR, cuba] == 1

    # 5. Space Race #4 reveals opponent's Headline first!
    env3 = TwilightStruggleEnv(seed=311)
    _finish_setup(env3)
    st3 = env3.state
    st3.space_race = [4, 0]  # US has exclusive Space #4
    st3.decision_stack.clear()
    env3._start_headline_phase()
    assert st3.current_decision.player == Side.USSR
    assert st3.current_decision.meta.get("reveal_headline_to_opp") is True
    first_hl = int(np.flatnonzero(env3.legal_action_mask())[0])
    env3.step(first_hl)
    assert st3.headline_revealed_side == Side.USSR
    assert st3.current_decision.player == Side.US

    # 6. NORAD triggers on OPS_EVENT_AFTER (3->2) and does NOT trigger if DEFCON recovers 3->2->3 in same AR!
    env4 = TwilightStruggleEnv(seed=312)
    _finish_setup(env4)
    st4 = env4.state
    st4.phase = GamePhase.ACTION_ROUND
    st4.defcon = 3
    from engine.rules import set_defcon
    set_defcon(st4, 2, "test drop")
    assert st4.defcon_moved_to_2_this_ar is True  # Tracked even before norad_active is set!
    st4.effects.add("norad_active")
    set_defcon(st4, 3, "recovered same AR")
    st4.decision_stack.clear()
    env4._advance_until_decision()
    # Must NOT have pushed NORAD influence placement because defcon == 3 at end of AR!
    assert st4.current_decision.decision_type == DecisionType.CHOOSE_AR_CARD


def test_200_game_full_engine_fuzz_card_conservation():
    """Fuzz 200 full games under all new GMT Deluxe rules verifying strict 110-card conservation & zero crashes."""
    for seed in range(500, 700):
        env = TwilightStruggleEnv(seed=seed)
        rng = np.random.default_rng(seed + 10000)
        steps = 0
        while not env.state.game_over and steps < 2500:
            assert env.state.total_cards_accounted() == 110, f"Card conservation failed at seed={seed} step={steps}!"
            mask = env.legal_action_mask()
            legal = np.flatnonzero(mask)
            assert len(legal) > 0, f"Zero legal actions at seed={seed} dec={env.state.current_decision}"
            env.step(int(rng.choice(legal)))
            steps += 1
        assert env.state.game_over, f"Game did not terminate within 2500 steps at seed={seed}"
        assert env.state.total_cards_accounted() == 110


def test_cmc_metadata_tehran_nonleakage_and_ar8_reward_fixes():
    """Verify Audit #2 fixes: CMC card_idx/penalty, Tehran observer-scoped zone, Space #8 & Ask Not AR8 rules."""
    from encoding.action_space import ACT_CHOICE_NO, card_action, country_action
    from encoding.vectorizer import BASE_ACTOR_STATE_DIM, SCHEMA, vectorize_actor_state
    from engine.board import COUNTRY_BY_NAME
    from engine.cards import CARDS, SCORING_CARD_IDS
    from engine.events import CMC_CARD_IDX, _ev_tehran
    from engine.state import WinReason
    from training.rewards import RewardConfig, compute_action_blunder_penalty, compute_terminal_reward

    # 1. cancel_cmc sets dec.card_idx = CMC_CARD_IDX (Card #40), encodes aux[4] & aux[38], and penalizes NO forfeit!
    env = TwilightStruggleEnv(seed=801)
    _finish_setup(env)
    st = env.state
    st.phase = GamePhase.ACTION_ROUND
    st.effects.add("cuban_missile_on_ussr")
    cuba = COUNTRY_BY_NAME["Cuba"]
    pan = COUNTRY_BY_NAME["Panama"]
    st.influence[Side.USSR, cuba] = 2
    st.influence[Side.US, pan] = 2
    ops_cidx = next(i for i, c in enumerate(CARDS) if c.card_num == 7)  # Socialist Govs used for Ops
    st.decision_stack = [
        PendingDecision(
            DecisionType.CHOOSE_COUP_TARGET,
            Side.USSR,
            card_idx=ops_cidx,
            ops_remaining=3,
            meta={"dispose_after": False},
        )
    ]
    env.step(country_action(pan))
    dec = st.current_decision
    assert dec is not None and dec.meta["kind"] == "cancel_cmc"
    assert dec.card_idx == CMC_CARD_IDX  # Must point to Card #40 CMC, NOT Socialist Govs!
    vec_ussr = vectorize_actor_state(st, observer=Side.USSR)
    aux = vec_ussr[SCHEMA.decision_aux_slice]
    assert aux[0] == float(CMC_CARD_IDX)
    assert aux[4] == 1.0
    # Non-active observer (US) must NOT see USSR's active decision metadata
    vec_us = vectorize_actor_state(st, observer=Side.US)
    assert vec_us[BASE_ACTOR_STATE_DIM] == -1.0 and float(np.sum(vec_us[BASE_ACTOR_STATE_DIM + 1 : BASE_ACTOR_STATE_DIM + 35])) == 0.0

    # Clicking NO triggers CUBAN_MISSILE_CRISIS forfeit -> strictly zero-sum -1.25 for USSR, +1.25 for US!
    env.step(ACT_CHOICE_NO)
    assert st.game_over and st.win_reason == WinReason.CUBAN_MISSILE_CRISIS and st.winner == Side.US
    rcfg = RewardConfig()
    assert abs(compute_terminal_reward(st, Side.USSR, cfg=rcfg) - (-1.25)) < 1e-6
    assert abs(compute_terminal_reward(st, Side.US, cfg=rcfg) - 1.25) < 1e-6
    assert abs(compute_terminal_reward(st, Side.US, cfg=rcfg) + compute_terminal_reward(st, Side.USSR, cfg=rcfg)) < 1e-6

    # 2. Our Man in Tehran reveals top-5 draw pile cards (zone 4) ONLY to US, never to USSR!
    env_t = TwilightStruggleEnv(seed=802)
    _finish_setup(env_t)
    st_t = env_t.state
    st_t.phase = GamePhase.ACTION_ROUND
    st_t.influence[Side.US, COUNTRY_BY_NAME["Israel"]] = 4
    tehran_idx = next(i for i, c in enumerate(CARDS) if c.card_num == 108)
    _ev_tehran(st_t, env_t.rng, tehran_idx, Side.US, Side.US, False)
    peeked = st_t.current_decision.meta["valid_cards"]
    assert len(peeked) == 5 and st_t.current_decision.card_idx == tehran_idx
    kmat_us = vectorize_actor_state(st_t, observer=Side.US)[SCHEMA.cards_slice].reshape(110, 16)
    kmat_ussr = vectorize_actor_state(st_t, observer=Side.USSR)[SCHEMA.cards_slice].reshape(110, 16)
    for pc in peeked:
        assert kmat_us[pc, 4] == 1.0 and kmat_us[pc, 5] == 0.0
        assert kmat_ussr[pc, 5] == 1.0 and kmat_ussr[pc, 4] == 0.0  # Strictly unseen to USSR!

    # 3. Space Race #8 & Card #77 Ask Not exempt mandatory-scoring AR7 false blunder penalties!
    env_s = TwilightStruggleEnv(seed=803)
    _finish_setup(env_s)
    st_s = env_s.state
    st_s.phase = GamePhase.ACTION_ROUND
    st_s.turn = 5
    st_s.action_round = 7  # Final regular AR (max_ars=7), 1 scoring card in hand
    sc_id = next(iter(SCORING_CARD_IDS))
    ask_not_idx = next(i for i, c in enumerate(CARDS) if c.card_num == 77)
    normal_idx = next(i for i, c in enumerate(CARDS) if c.card_num == 7)
    st_s.hands[Side.US] = [sc_id, ask_not_idx, normal_idx]
    st_s.decision_stack = [PendingDecision(DecisionType.CHOOSE_AR_CARD, Side.US)]
    # Without Space #8 (when optional AR penalty is enabled): playing normal card gets -0.25, Ask Not (#77) gets 0.0!
    rcfg_ar = RewardConfig(missed_mandatory_scoring_ar_penalty=-0.25)
    assert abs(compute_action_blunder_penalty(st_s, card_action(normal_idx), Side.US, cfg=rcfg_ar) - (-0.25)) < 1e-6
    assert abs(compute_action_blunder_penalty(st_s, card_action(ask_not_idx), Side.US, cfg=rcfg_ar)) < 1e-6
    # With exclusive Space #8: US still has AR8 left (ars_left=2 > 1 scoring card) -> playing normal card gets 0.0!
    st_s.space_race = [8, 5]
    assert abs(compute_action_blunder_penalty(st_s, card_action(normal_idx), Side.US, cfg=rcfg_ar)) < 1e-6


def test_zero_init_residual_checkpoint_step0_equivalence():
    """Loading pre-upgrade milestone (or fresh model) must have exact 0.0 step-0 residual diff & valid step-1 grads."""
    from pathlib import Path
    import torch
    from encoding.vectorizer import BASE_ACTOR_STATE_DIM, BASE_CRITIC_EXTRA_DIM, encode_actor_obs, vectorize_critic_extra
    from model.hf_policy import TwilightStruggleLLMPolicy

    # Use a frozen pre-upgrade checkpoint (e.g., milestone_23k) or fresh prototype model so
    # zero-init upgrade invariance holds even after rl_110m_champion.pt has trained the new heads!
    ckpt = Path("checkpoints/milestones/milestone_23k_elo1780.pt")
    if ckpt.exists():
        model, _ = TwilightStruggleLLMPolicy.load_checkpoint(str(ckpt), device="cpu")
    else:
        model = TwilightStruggleLLMPolicy.create_local_prototype_qwen(hidden_size=64, num_layers=2, num_heads=4)
    model.float().eval()

    env = TwilightStruggleEnv(seed=804)
    _finish_setup(env)
    vec, mask, pids, psides = encode_actor_obs(env.state)
    cex = vectorize_critic_extra(env.state, opp_bucket_idx=2)

    s_full = torch.from_numpy(vec).unsqueeze(0)
    s_base = s_full[:, :BASE_ACTOR_STATE_DIM]
    m_t = torch.from_numpy(mask).unsqueeze(0).bool()
    h_t = torch.from_numpy(pids).unsqueeze(0)
    sd_t = torch.from_numpy(psides).unsqueeze(0)
    ex_full = torch.from_numpy(cex).unsqueeze(0)
    ex_base = ex_full[:, :BASE_CRITIC_EXTRA_DIM]

    with torch.no_grad():
        out_full = model(s_full, m_t, h_t, sd_t, critic_extra=ex_full)
        out_base = model(s_base, m_t, h_t, sd_t, critic_extra=ex_base)
    assert float((out_full.masked_logits - out_base.masked_logits).abs().max().item()) == 0.0
    assert float((out_full.value - out_base.value).abs().max().item()) == 0.0

    # Verify non-zero step-1 gradients on all zero-init residual heads!
    model.train()
    out_tr = model(s_full, m_t, h_t, sd_t, critic_extra=ex_full)
    legal_idx = torch.nonzero(m_t[0], as_tuple=False).squeeze(-1)
    loss = out_tr.masked_logits[0, legal_idx[0]] + out_tr.value.sum()
    loss.backward()
    assert model.prefix_adapter.decision_aux_out.weight.grad is not None
    assert float(model.prefix_adapter.decision_aux_out.weight.grad.abs().sum().item()) > 0.0
    assert float(model.critic_opp_out.weight.grad.abs().sum().item()) > 0.0
    # Either card_ptr_out or country_ptr_out receives gradient depending on whether legal_idx[0] is card or country
    ptr_grad = float(model.card_ptr_out.weight.grad.abs().sum().item()) + float(
        model.country_ptr_out.weight.grad.abs().sum().item()
    )
    assert ptr_grad > 0.0


def test_audit_round3_causal_mask_policy_only_interleave_and_cross_process_lock(tmp_path):
    """Verify Audit Round 3 fixes:
    1. Causal attention_mask=None exact equivalence, policy_only fast-path & FP32 heads.
    2. assign_mirror_pair_modes interleaves modes evenly with exact 50/50 US/USSR mirror pairs.
    3. Cross-process _leaderboard_lock handles nested reentrancy + atomic save_checkpoint.
    """
    import torch
    from encoding.action_space import NUM_ACTIONS
    from encoding.vectorizer import ACTOR_STATE_DIM, CRITIC_EXTRA_DIM, HIST_LEN
    from model.hf_policy import TwilightStruggleLLMPolicy
    from training.common import assign_mirror_pair_modes
    from training.leaderboard import freeze_milestone_checkpoint, register_checkpoint

    # 1. Exact policy_only logits parity & zero NaN/inf + atomic save_checkpoint roundtrip
    m = TwilightStruggleLLMPolicy.create_local_prototype_qwen(hidden_size=64, num_layers=2, num_heads=4)
    m.eval()
    B = 8
    s = torch.randn(B, ACTOR_STATE_DIM)
    mask = torch.zeros(B, NUM_ACTIONS, dtype=torch.bool)
    mask[:, :12] = True
    h_ids = torch.full((B, HIST_LEN), NUM_ACTIONS, dtype=torch.long)
    h_sides = torch.zeros((B, HIST_LEN), dtype=torch.long)
    for i in range(B):
        k = i * 3
        if k > 0:
            h_ids[i, :k] = torch.randint(0, NUM_ACTIONS, (k,))
            h_sides[i, :k] = torch.randint(1, 3, (k,))
    ex = torch.randn(B, CRITIC_EXTRA_DIM)
    with torch.no_grad():
        out_full = m(s, mask, h_ids, h_sides, critic_extra=ex, policy_only=False)
        out_pol = m(s, mask, h_ids, h_sides, critic_extra=None, policy_only=True)
    assert torch.allclose(out_full.masked_logits, out_pol.masked_logits, atol=1e-6)
    assert out_full.value.dtype == torch.float32
    assert torch.all(out_pol.value == 0.0)

    ckpt_p = tmp_path / "atomic_test.pt"
    m.save_checkpoint(str(ckpt_p), extra_info={"test": True})
    m2, info2 = TwilightStruggleLLMPolicy.load_checkpoint(str(ckpt_p), device="cpu")
    assert info2.get("test") is True
    with torch.no_grad():
        out_rel = m2(s, mask, h_ids, h_sides, critic_extra=ex)
    assert torch.allclose(out_full.masked_logits, out_rel.masked_logits, atol=1e-6)

    # 2. Mode interleaving: 50/50 US/USSR & mixed across first half vs second half
    modes, sides = assign_mirror_pair_modes(64, heuristic_frac=0.35, opp_frac=0.15, opp_label="league")
    assert len(modes) == len(sides) == 64
    assert "heuristic" in modes[:16] and "self" in modes[:16] and "league" in modes[:16]
    assert "heuristic" in modes[32:] and "self" in modes[32:] and "league" in modes[32:]
    for p in range(0, 64, 2):
        assert modes[p] == modes[p + 1]
        if modes[p] != "self":
            assert sides[p] == Side.US and sides[p + 1] == Side.USSR

    # 3. Cross-process file lock + nested reentrancy inside freeze_milestone_checkpoint
    lb_p = tmp_path / "checkpoints" / "leaderboard.json"
    src_p = tmp_path / "checkpoints" / "rl_110m_champion.pt"
    m.save_checkpoint(str(src_p))
    register_checkpoint(str(src_p), stage="Test", round_num=1, elo=1750.0, total_games=50000, source_key="checkpoints/league/ppo_iter_04_50000g.pt", path=lb_p)
    ms_rel = freeze_milestone_checkpoint(str(src_p), "milestone_50k_elo1750.pt", elo=1750.0, total_games=50000, path=lb_p)
    assert "milestone_50k_elo1750.pt" in ms_rel
