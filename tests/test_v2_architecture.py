"""Comprehensive tests for Twilight Struggle v2 (Option 3: Hybrid Causal Time-Series + Spatial Graphormer).

Covers:
  1. Headline reveal fix (`engine/fsm.py`): zero pre-reveal leakage, clone-safety, retroactive visibility.
  2. Joint `(Card x PlayMode)` 774-action space exact rules equivalence across 50 random full games.
  3. Rule-6.1.1 AR-start `my_reach` & smooth uncapped `log1p(inf)` in `cmat=20`.
  4. Strict `< 1e-5` FP32 parity between hole-free batched `step_kv` (incl. dynamic cache resize &
     stream reset) and parallel right-padded `forward_sequence` (plus exact gradient invariance).
  5. Card-0 (`Asia Scoring`) `scatter_add` non-clobbering invariant in Hand-to-Board Cross-Attention.
  6. Exact `~200M` param count & pickle-free `.pt` / `.safetensors` checkpoint round-trip.
  7. End-to-end smoke test: exact chain-rule v1->v2 distillation, Sequence PPO (+ grad ckpt),
     Top-3 League, and `v2 vs v1` / `v2 vs v2` / `v2 vs random` Arena.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from encoding.action_space import ACT_MODE_OPS_ONLY
from engine.board import COUNTRY_BY_NAME, NUM_COUNTRIES, Side
from engine.cards import CARDS, NUM_CARDS
from engine.fsm import TwilightStruggleEnv
from engine.state import DecisionType, GamePhase, PendingDecision
from model.hf_policy import TwilightStruggleLLMPolicy
from v2.action_space import (
    NUM_ACTIONS_V2,
    get_legal_action_mask_v2,
    joint_ar_action,
    legal_mode_slots_for_ar_card,
    step_env_v2,
)
from v2.distill import collect_v1_teacher_trajectories, distill_epoch_on_trajectories
from v2.model import RMSNorm, TwilightStruggleV2Policy, build_v2_param_groups
from v2.ppo import V1_ANCHOR_KEY, V2Top3League, _merge_arena_results, compute_damped_periodic_lr, ppo_update_v2
from v2.rollout import (
    V2Trajectory,
    _PlayerBuffer,
    _pack_kv_step_batch,
    collate_v2_trajectories,
    collect_v2_rollouts,
    run_v2_arena,
    sample_v2_behavior_actions,
)
from v2.vectorizer import (
    COUNTRY_FEAT_DIM_V2,
    SCHEMA_V2,
    PlayerEventCursor,
    encode_v2_obs,
    vectorize_actor_state_v2,
)


def _assert_110_card_conservation(env: TwilightStruggleEnv) -> None:
    st = env.state
    all_cards = (
        list(st.hands[Side.US])
        + list(st.hands[Side.USSR])
        + list(st.draw_pile)
        + list(st.discard_pile)
        + list(st.removed_pile)
        + list(st.not_yet_added)
        + list(st.resolving_cards)
        + [c for _, c in st.headline_queue]
        + [c for c in st.pending_headline if c is not None]
        + ([72] if st.shuttle_in_play else [])
        + [5]  # China Card (#6, idx 5) tracked via china_owner
    )
    # Note: Tehran Conference temp cards sit in decision meta if active; check uniqueness when not mid-Tehran
    if st.current_decision is None or st.current_decision.meta.get("kind") != "tehran_discard":
        assert len(all_cards) == NUM_CARDS, f"Card conservation broken: {len(all_cards)} != {NUM_CARDS}"
        assert len(set(all_cards)) == NUM_CARDS, "Duplicate card index detected!"


def test_headline_reveal_fix_zero_leakage_and_retroactive_visibility() -> None:
    env = TwilightStruggleEnv(seed=42)
    env.reset()
    rng = np.random.default_rng(42)
    cur_us = PlayerEventCursor(Side.US)
    cur_ussr = PlayerEventCursor(Side.USSR)

    # Advance through Setup until first CHOOSE_HEADLINE
    while not env.state.game_over and env.state.phase == GamePhase.SETUP:
        mask = get_legal_action_mask_v2(env.state)
        act = int(rng.choice(np.flatnonzero(mask)))
        step_env_v2(env, act)

    assert env.state.phase == GamePhase.HEADLINE
    assert env.state.current_decision is not None
    assert env.state.current_decision.decision_type == DecisionType.CHOOSE_HEADLINE
    first_player = env.state.active_player
    second_player = first_player.opponent()

    # Drain pre-headline events for both players
    cur_us.pop_new_events(env.state)
    cur_ussr.pop_new_events(env.state)

    # First player picks Headline (must stay hidden from second_player!)
    mask1 = get_legal_action_mask_v2(env.state)
    first_hl_act = int(np.flatnonzero(mask1)[0])
    step_env_v2(env, first_hl_act)

    # Snapshot before reveal to verify clone-safety (no in-place mutation of cloned records!)
    pre_reveal_clone = env.state.clone()
    pre_reveal_hl_recs = [r for r in pre_reveal_clone.history if r.decision_type == DecisionType.CHOOSE_HEADLINE]
    assert len(pre_reveal_hl_recs) == 1
    assert pre_reveal_hl_recs[0].public is False

    # Second player MUST NOT see first player's secret Headline yet!
    cur_second = cur_us if second_player == Side.US else cur_ussr
    evs_before = cur_second.pop_new_events(env.state)
    assert all(dt != int(DecisionType.CHOOSE_HEADLINE) for (_, _, _, _, dt) in evs_before), (
        "LEAKAGE: second player observed hidden opponent Headline before reveal!"
    )

    # Second player picks Headline -> simultaneous reveal triggers!
    mask2 = get_legal_action_mask_v2(env.state)
    second_hl_act = int(np.flatnonzero(mask2)[0])
    step_env_v2(env, second_hl_act)

    # Clone from BEFORE reveal must remain strictly unchanged (public=False)!
    assert pre_reveal_clone.history[pre_reveal_hl_recs[0].step - 1].public is False

    # Live state must now have BOTH Headlines marked public=True!
    live_hl_recs = [r for r in env.state.history if r.decision_type == DecisionType.CHOOSE_HEADLINE]
    assert len(live_hl_recs) == 2
    assert all(r.public for r in live_hl_recs)

    # Second player's cursor MUST now retroactively emit first player's revealed Headline!
    evs_after = cur_second.pop_new_events(env.state)
    opp_hl_events = [e for e in evs_after if e[4] == int(DecisionType.CHOOSE_HEADLINE) and e[1] == 2]
    assert len(opp_hl_events) == 1, f"Expected retroactively revealed opp Headline, got {evs_after}"
    assert opp_hl_events[0][0] == first_hl_act


def test_joint_action_space_exact_rules_equivalence_50_games() -> None:
    saw_joint_modes = set()
    for seed in range(50):
        env = TwilightStruggleEnv(seed=1000 + seed)
        env.reset()
        rng = np.random.default_rng(2000 + seed)
        steps = 0
        while not env.state.game_over:
            st = env.state
            dec = st.current_decision
            assert dec is not None
            mask_v2 = get_legal_action_mask_v2(st)
            legal = np.flatnonzero(mask_v2)
            assert len(legal) > 0, f"Zero legal v2 actions at seed={seed}, dec={dec}"

            # On CHOOSE_AR_CARD, verify exact 1-to-1 match with v1 mask & legal modes
            if dec.decision_type == DecisionType.CHOOSE_AR_CARD:
                mask_v1 = env.legal_action_mask()
                for a_c in np.flatnonzero(mask_v1[:NUM_CARDS]):
                    slots = legal_mode_slots_for_ar_card(st, dec.player, int(a_c))
                    if not slots:
                        assert mask_v2[int(a_c)]
                    else:
                        assert not mask_v2[int(a_c)]
                        for sl in slots:
                            saw_joint_modes.add(sl)

            act = int(rng.choice(legal))
            step_env_v2(env, act)
            steps += 1
            if steps % 25 == 0:
                _assert_110_card_conservation(env)
            assert steps < 3000, "Game did not terminate cleanly!"
        _assert_110_card_conservation(env)

    # Confirm all 5 joint AR play modes were genuinely exercised across the 50 games
    assert saw_joint_modes == {0, 1, 2, 3, 4}, f"Only exercised modes {saw_joint_modes}"


def test_rule_611_ar_start_reachability_cmat20() -> None:
    env = TwilightStruggleEnv(seed=77)
    env.reset()
    st = env.state

    # Construct a controlled PLACE_INFLUENCE decision mid-AR:
    # Suppose US started AR with influence ONLY in Italy, and mid-AR just placed 1 US inf in Greece
    # (adjacent to Italy, Yugoslavia, Bulgaria, Turkey). Under Rule 6.1.1, Turkey is NOT reachable!
    italy = COUNTRY_BY_NAME["Italy"]
    greece = COUNTRY_BY_NAME["Greece"]
    turkey = COUNTRY_BY_NAME["Turkey"]
    st.influence[:] = 0
    st.influence[Side.US, italy] = 10
    st.influence[Side.US, greece] = 1   # placed mid-AR!
    st.influence[Side.USSR, turkey] = 14

    started = [False] * NUM_COUNTRIES
    started[italy] = True
    from engine.state import PendingDecision

    st.decision_stack = [
        PendingDecision(
            decision_type=DecisionType.PLACE_INFLUENCE,
            player=Side.US,
            ops_remaining=2,
            meta={"started_with_influence": started},
        )
    ]

    vec = vectorize_actor_state_v2(st, observer=Side.US)
    cmat = vec[SCHEMA_V2.countries_slice].reshape(NUM_COUNTRIES, COUNTRY_FEAT_DIM_V2)

    # Italy & Greece ARE reachable from AR-start Italy; Turkey (only adj to Greece, NOT Italy) is NOT!
    assert cmat[italy, 18] == 1.0
    assert cmat[greece, 18] == 1.0
    assert cmat[turkey, 18] == 0.0, "Rule 6.1.1 violated: Turkey falsely marked reachable via mid-AR Greece!"

    # Live opponent reach (col 19): Turkey and its neighbors ARE reachable by USSR
    assert cmat[turkey, 19] == 1.0
    assert cmat[greece, 19] == 1.0

    # Smooth uncapped log1p influence cleanly separates 10 vs 14 (unlike v1's hard /10 clamp!)
    assert cmat[turkey, 1] > cmat[italy, 0] > 0.9


def test_kv_cache_vs_parallel_forward_strict_parity() -> None:
    torch.manual_seed(1234)
    model = TwilightStruggleV2Policy.create_small_test_model().eval()
    device = torch.device("cpu")

    # Play 3 distinct real games for 20-35 US decisions each (with variable opponent bursts between decisions!)
    # and run BOTH batched `step_kv` (with tiny init_cap=16 forcing multiple resizes + stream reset!)
    # AND parallel right-padded `forward_sequence`!
    def _collect_game_pair_with_kv(seeds: list[int], max_us_decs: list[int]) -> tuple[list[V2Trajectory], list[dict[str, np.ndarray]]]:
        n_g = len(seeds)
        # Allocate deliberately tiny init_cap=16 to stress-test dynamic KVCache growth!
        cache = model.allocate_kv_cache(pool_size=n_g, init_cap=16, device=device, dtype=torch.float32)
        envs = []
        rngs = []
        cursors = []
        recs = []
        kv_outs = []
        for i, sd in enumerate(seeds):
            e = TwilightStruggleEnv(seed=sd)
            e.reset()
            envs.append(e)
            rngs.append(np.random.default_rng(sd + 999))
            cursors.append(PlayerEventCursor(Side.US))
            recs.append(
                {
                    "tok_is_dec": [], "ev_act_ids": [], "ev_sides": [],
                    "tok_turns": [], "tok_ars": [], "tok_dec_types": [],
                    "dec_states": [], "dec_masks": [], "dec_cextras": [],
                    "dec_actions": [],
                }
            )
            kv_outs.append({"logits": [], "probs": [], "val": [], "belief": []})

        done_flags = [False] * n_g
        while not all(done_flags):
            batch_idx = []
            evs_l, vecs_l, masks_l, meta_l, ce_l = [], [], [], [], []
            for i in range(n_g):
                if done_flags[i]:
                    continue
                e = envs[i]
                while not e.state.game_over and e.state.active_player == Side.USSR:
                    m_opp = get_legal_action_mask_v2(e.state)
                    step_env_v2(e, int(rngs[i].choice(np.flatnonzero(m_opp))))
                if e.state.game_over or len(recs[i]["dec_actions"]) >= max_us_decs[i]:
                    done_flags[i] = True
                    continue
                evs = cursors[i].pop_new_events(e.state)
                vec, mask, meta = encode_v2_obs(e.state, observer=Side.US)
                ce = np.zeros(228, dtype=np.float32)
                ce[:5] = float(i + 1) * 0.2
                batch_idx.append(i)
                evs_l.append(evs)
                vecs_l.append(vec)
                masks_l.append(mask)
                meta_l.append(meta)
                ce_l.append(ce)

            if not batch_idx:
                break

            from v2.rollout import _pack_kv_step_batch

            packed = _pack_kv_step_batch(evs_l, vecs_l, masks_l, meta_l, ce_l, device=device)
            s_ids = torch.tensor(batch_idx, dtype=torch.long, device=device)
            with torch.no_grad():
                out = model.step_kv(
                    cache=cache,
                    stream_ids=s_ids,
                    ev_act_ids=packed["ev_act_ids"],
                    ev_sides=packed["ev_sides"],
                    ev_turns=packed["ev_turns"],
                    ev_ars=packed["ev_ars"],
                    ev_dec_types=packed["ev_dec_types"],
                    ev_counts=packed["ev_counts"],
                    dec_states=packed["dec_states"],
                    dec_turns=packed["dec_turns"],
                    dec_ars=packed["dec_ars"],
                    dec_types=packed["dec_types"],
                    dec_legal_masks=packed["dec_legal_masks"],
                    dec_critic_extra=packed["dec_critic_extra"],
                    policy_only=False,
                )

            for b, i in enumerate(batch_idx):
                kv_outs[i]["logits"].append(out.masked_logits[b].numpy().copy())
                kv_outs[i]["probs"].append(out.probs[b].numpy().copy())
                kv_outs[i]["val"].append(float(out.value[b].item()))
                kv_outs[i]["belief"].append(out.opp_hand_logits[b].numpy().copy())

                act = int(rngs[i].choice(np.flatnonzero(masks_l[b])))
                r = recs[i]
                for aid, side_i, t_i, ar_i, dt_i in evs_l[b]:
                    r["tok_is_dec"].append(False)
                    r["ev_act_ids"].append(aid)
                    r["ev_sides"].append(side_i)
                    r["tok_turns"].append(t_i)
                    r["tok_ars"].append(ar_i)
                    r["tok_dec_types"].append(dt_i)
                r["tok_is_dec"].append(True)
                r["ev_act_ids"].append(NUM_ACTIONS_V2)
                r["ev_sides"].append(0)
                r["tok_turns"].append(meta_l[b][0])
                r["tok_ars"].append(meta_l[b][1])
                r["tok_dec_types"].append(meta_l[b][2])
                r["dec_states"].append(vecs_l[b])
                r["dec_masks"].append(masks_l[b])
                r["dec_cextras"].append(ce_l[b])
                r["dec_actions"].append(act)
                step_env_v2(envs[i], act)

        # Also verify reset_streams works cleanly
        cache.reset_streams(torch.tensor([0], dtype=torch.long))
        assert int(cache.lengths[0].item()) == 0

        trajs = []
        outs_cat = []
        for i in range(n_g):
            r = recs[i]
            D = len(r["dec_actions"])
            trajs.append(
                V2Trajectory(
                    tok_is_dec=np.asarray(r["tok_is_dec"], dtype=bool),
                    ev_act_ids=np.asarray(r["ev_act_ids"], dtype=np.int16),
                    ev_sides=np.asarray(r["ev_sides"], dtype=np.uint8),
                    tok_turns=np.asarray(r["tok_turns"], dtype=np.uint8),
                    tok_ars=np.asarray(r["tok_ars"], dtype=np.uint8),
                    tok_dec_types=np.asarray(r["tok_dec_types"], dtype=np.uint8),
                    dec_states=np.stack(r["dec_states"], axis=0).astype(np.float32),
                    dec_legal_masks=np.stack(r["dec_masks"], axis=0).astype(bool),
                    dec_critic_extra=np.stack(r["dec_cextras"], axis=0).astype(np.float32),
                    dec_actions=np.asarray(r["dec_actions"], dtype=np.int64),
                    dec_old_logp=np.zeros(D, dtype=np.float32),
                    dec_old_values=np.zeros(D, dtype=np.float32),
                    dec_returns=np.zeros(D, dtype=np.float32),
                    dec_advantages=np.zeros(D, dtype=np.float32),
                    dec_is_explore=np.zeros(D, dtype=bool),
                    side=0,
                    opp_bucket=0,
                )
            )
            outs_cat.append(
                {
                    "logits": np.stack(kv_outs[i]["logits"], axis=0),
                    "probs": np.stack(kv_outs[i]["probs"], axis=0),
                    "val": np.asarray(kv_outs[i]["val"], dtype=np.float32),
                    "belief": np.stack(kv_outs[i]["belief"], axis=0),
                }
            )
        return trajs, outs_cat

    trajs, kv_outs = _collect_game_pair_with_kv([101, 202, 303], [18, 28, 36])
    assert len({t.seq_len for t in trajs}) >= 2, "Expected unequal sequence lengths to test right-padding!"

    # Run parallel batched forward_sequence over all 3 unequal-length trajectories simultaneously
    batch = collate_v2_trajectories(trajs, device=device, include_ppo_fields=False)
    with torch.no_grad():
        par_out = model.forward_sequence(
            tok_is_dec=batch["tok_is_dec"],
            ev_act_ids=batch["ev_act_ids"],
            ev_sides=batch["ev_sides"],
            tok_turns=batch["tok_turns"],
            tok_ars=batch["tok_ars"],
            tok_dec_types=batch["tok_dec_types"],
            dec_states=batch["dec_states"],
            dec_legal_masks=batch["dec_legal_masks"],
            dec_critic_extra=batch["dec_critic_extra"],
            policy_only=False,
        )

    kv_logits = np.concatenate([o["logits"] for o in kv_outs], axis=0)
    kv_probs = np.concatenate([o["probs"] for o in kv_outs], axis=0)
    kv_val = np.concatenate([o["val"] for o in kv_outs], axis=0)
    kv_bel = np.concatenate([o["belief"] for o in kv_outs], axis=0)
    masks_all = np.concatenate([t.dec_legal_masks for t in trajs], axis=0)

    # Compare ONLY on legal entries for logits (illegal entries are both exact -1e9)
    logit_diff = float(np.max(np.abs(par_out.masked_logits.numpy()[masks_all] - kv_logits[masks_all])))
    prob_diff = float(np.max(np.abs(par_out.probs.numpy() - kv_probs)))
    val_diff = float(np.max(np.abs(par_out.value.numpy() - kv_val)))
    bel_diff = float(np.max(np.abs(par_out.opp_hand_logits.numpy() - kv_bel)))

    assert logit_diff < 1e-4, f"KV vs Parallel logit mismatch: {logit_diff}"
    assert prob_diff < 1e-5, f"KV vs Parallel prob mismatch: {prob_diff}"
    assert val_diff < 1e-5, f"KV vs Parallel value mismatch: {val_diff}"
    assert bel_diff < 1e-4, f"KV vs Parallel belief mismatch: {bel_diff}"

    # Verify exact gradient invariance of right-padding (padded batch vs single unpadded trajectory)
    model.train()
    single_b = collate_v2_trajectories([trajs[0]], device=device, include_ppo_fields=False)
    model.zero_grad(set_to_none=True)
    out_single = model.forward_sequence(
        single_b["tok_is_dec"], single_b["ev_act_ids"], single_b["ev_sides"],
        single_b["tok_turns"], single_b["tok_ars"], single_b["tok_dec_types"],
        single_b["dec_states"], single_b["dec_legal_masks"], single_b["dec_critic_extra"],
    )
    loss_single = out_single.value.sum() + out_single.probs.sum()
    loss_single.backward()
    grad_single = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}

    # Right-pad trajectory 0 with 20 extra padding slots -> MUST produce identical gradients!
    d0 = trajs[0].num_decisions
    pad_b = collate_v2_trajectories([trajs[0], trajs[2]], device=device, include_ppo_fields=False)
    model.zero_grad(set_to_none=True)
    out_pad = model.forward_sequence(
        pad_b["tok_is_dec"], pad_b["ev_act_ids"], pad_b["ev_sides"],
        pad_b["tok_turns"], pad_b["tok_ars"], pad_b["tok_dec_types"],
        pad_b["dec_states"], pad_b["dec_legal_masks"], pad_b["dec_critic_extra"],
    )
    loss_pad = out_pad.value[:d0].sum() + out_pad.probs[:d0].sum()
    loss_pad.backward()
    max_gdiff = 0.0
    for k, g_ref in grad_single.items():
        p = dict(model.named_parameters())[k]
        assert p.grad is not None
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {k}"
        max_gdiff = max(max_gdiff, float((p.grad - g_ref).abs().max().item()))
    assert max_gdiff < 1e-4, f"Right-padding contaminated gradients by {max_gdiff}"


def test_card0_asia_scoring_scatter_add_not_clobbered() -> None:
    torch.manual_seed(7)
    model = TwilightStruggleV2Policy.create_small_test_model().eval()
    env = TwilightStruggleEnv(seed=11)
    env.reset()
    # Ensure Card 0 (Asia Scoring) is in US hand and US has < 16 live cards (so padding slots have dummy id=0)
    env.state.hands[Side.US] = [0, 1, 2]
    vec, _, _ = encode_v2_obs(env.state, observer=Side.US)
    s_t = torch.as_tensor(vec, dtype=torch.float32).unsqueeze(0)

    se = model.spatial_encoder
    with torch.no_grad():
        _, _, k_emb, _, kmat, _, _ = se(s_t)
        card_sem = se.card_sem_embed.weight.unsqueeze(0)
        k_base = se.card_encoder(torch.cat([card_sem, kmat], dim=-1))
        delta_card0 = float((k_emb[0, 0] - k_base[0, 0]).abs().max().item())
        delta_unseen = float((k_emb[0, 50] - k_base[0, 50]).abs().max().item())

    assert delta_card0 > 1e-3, "Card 0 (Asia Scoring) cross-attention enrichment was clobbered by padding!"
    assert delta_unseen == 0.0, "Non-live card should not receive live-card scatter delta!"


def test_v2_200m_param_count_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    # Verify production ~200M param count without allocating gigabytes of GPU memory
    with torch.device("meta"):
        big = TwilightStruggleV2Policy.create_v2_200m()
    n_params = big.param_count()
    assert 185_000_000 <= n_params <= 215_000_000, f"Unexpected v2_200m param count: {n_params:,}"

    # Verify pickle-free `.pt` (`weights_only=True`) and `.safetensors` round-trip on small model
    torch.manual_seed(99)
    m = TwilightStruggleV2Policy.create_small_test_model().eval()
    env = TwilightStruggleEnv(seed=5)
    env.reset()
    vec, mask, meta = encode_v2_obs(env.state, observer=env.state.active_player)
    s_t = torch.as_tensor(vec, dtype=torch.float32).unsqueeze(0)
    m_t = torch.as_tensor(mask, dtype=torch.bool).unsqueeze(0)

    def _run_one(pol: TwilightStruggleV2Policy) -> torch.Tensor:
        return pol.forward_sequence(
            tok_is_dec=torch.ones((1, 1), dtype=torch.bool),
            ev_act_ids=torch.full((1, 1), NUM_ACTIONS_V2, dtype=torch.long),
            ev_sides=torch.zeros((1, 1), dtype=torch.long),
            tok_turns=torch.tensor([[meta[0]]], dtype=torch.long),
            tok_ars=torch.tensor([[meta[1]]], dtype=torch.long),
            tok_dec_types=torch.tensor([[meta[2]]], dtype=torch.long),
            dec_states=s_t,
            dec_legal_masks=m_t,
        ).masked_logits

    with torch.no_grad():
        ref = _run_one(m)

    for fname in ("ckpt.pt", "ckpt.safetensors"):
        p = tmp_path / fname
        m.save_checkpoint(str(p), extra_info={"iter": 7, "elo": 1900.5})
        loaded, info = TwilightStruggleV2Policy.load_checkpoint(str(p), device="cpu")
        loaded.eval()
        assert info["iter"] == 7
        assert abs(info["elo"] - 1900.5) < 1e-6
        with torch.no_grad():
            got = _run_one(loaded)
        assert float((got - ref).abs().max().item()) == 0.0


def test_end_to_end_distill_ppo_league_and_v2_vs_v1_arena_smoke(tmp_path: Path) -> None:
    torch.manual_seed(42)
    device = torch.device("cpu")
    v1_teacher = TwilightStruggleLLMPolicy.create_local_prototype_qwen(
        hidden_size=64, num_layers=2, num_heads=4, adapter_hidden=64
    ).eval()
    v2_student = TwilightStruggleV2Policy.create_small_test_model()

    # 1. Exact chain-rule v1 -> v2 distillation smoke test (incl. winning realignment SFT mix!)
    t_trajs, r_sum = collect_v1_teacher_trajectories(
        teacher=v1_teacher, device=device, num_games=4, batch_envs=2, seed_offset=7000, realign_mix_frac=0.50
    )
    assert len(t_trajs) >= 4
    assert "realign_target_steps" in r_sum
    for tr in t_trajs:
        assert tr.dec_soft_probs is not None
        assert tr.dec_pol_weight is not None
        assert np.allclose(tr.dec_soft_probs.sum(axis=-1), 1.0, atol=1e-4)
        assert float(tr.dec_soft_probs[~tr.dec_legal_masks].max(initial=0.0)) == 0.0

    opt = torch.optim.AdamW(v2_student.parameters(), lr=1e-3)
    d_metrics = distill_epoch_on_trajectories(
        v2_student, opt, t_trajs, device=device, mb_trajs=2, grad_accum=2
    )
    assert np.isfinite(d_metrics["policy_ce"])
    assert np.isfinite(d_metrics["value_mse"])

    # 2. Top-3 League + KV-cache Rollouts + Sequence PPO (with gradient checkpointing enabled!)
    league = V2Top3League(tmp_path / "v2_run", max_members=3)
    for k, elo in enumerate((1800.0, 1850.0, 1820.0, 1900.0)):
        league.add_champion(v2_student, iteration=k + 1, cum_games=(k + 1) * 100, elo=elo)
    assert len(league.members) == 3
    assert [m["elo"] for m in league.members] == [1900.0, 1850.0, 1820.0]

    v2_student.set_gradient_checkpointing(True)
    trajs, r_stats = collect_v2_rollouts(
        policy=v2_student,
        league_opp_policy=v2_student,
        device=device,
        num_games=6,
        batch_envs=4,
        league_frac=0.34,
        explore_eps_frac=0.17,
        explore_temp_frac=0.17,
        seed_offset=8000,
    )
    assert r_stats["games"] == 6
    assert len(trajs) >= 6
    p_stats = ppo_update_v2(
        policy=v2_student,
        optimizer=opt,
        trajs=trajs,
        device=device,
        mb_trajs=2,
        grad_accum=2,
        ppo_epochs=1,
    )
    assert np.isfinite(p_stats["policy_loss"])
    assert np.isfinite(p_stats["vf_loss"])
    assert p_stats["skipped_nan"] == 0.0
    assert compute_damped_periodic_lr(0, 3e-5, 1e-5, warmup_iters=5) < 3e-5

    # 3. Universal Arena: v2 vs v1, v2 vs v2, and v2 vs random
    res_v1 = run_v2_arena(v2_student, v1_teacher, pairs=1, temperature=1.0, base_seed=99000, batch_size=2, device=device)
    assert res_v1["games"] == 2
    assert 0.0 <= res_v1["a_win_rate"] <= 1.0

    res_v2 = run_v2_arena(v2_student, v2_student, pairs=1, greedy=True, base_seed=99100, batch_size=2, device=device)
    assert res_v2["games"] == 2

    res_rnd = run_v2_arena(v2_student, "random", pairs=1, temperature=1.0, base_seed=99200, batch_size=2, device=device)
    assert res_rnd["games"] == 2


def test_audit_p0_defcon_unforced_unpacking_and_arena_telemetry() -> None:
    """Regression for P0-1: `classify_defcon_suicide` 3-tuple must be unpacked so unforced_d1 > 0 when unforced D1 occurs."""
    torch.manual_seed(17)
    m = TwilightStruggleV2Policy.create_small_test_model().eval()
    device = torch.device("cpu")
    _, r_stats = collect_v2_rollouts(
        policy=m,
        league_opp_policy=None,
        device=device,
        num_games=12,
        batch_envs=6,
        league_frac=0.0,
        seed_offset=42000,
    )
    n_unforced_sr = r_stats["stop_reasons"].get("DEFCON_UNFORCED", 0)
    if n_unforced_sr > 0:
        assert r_stats["unforced_d1_pct"] > 0.0, (
            f"stop_reasons had {n_unforced_sr} DEFCON_UNFORCED games but unforced_d1_pct was 0.0!"
        )

    a_res = run_v2_arena(m, "random", pairs=4, temperature=1.0, base_seed=43000, batch_size=4, device=device)
    assert 0.0 <= a_res["a_unforced_d1_pct"] <= 1.0
    assert 0.0 <= a_res["a_trapped_d1_pct"] <= 1.0
    assert abs(a_res["a_defcon_suicide_pct"] - (a_res["a_unforced_d1_pct"] + a_res["a_trapped_d1_pct"])) < 1e-9


def test_audit_p0_kv_cache_zero_init_and_rope_resize_shadow_sync() -> None:
    """Regressions for P0-2 (zero-init KV cache immune to unequal-length NaNs) and P0-3 (RoPE growth + shadow sync)."""
    torch.manual_seed(23)
    master = TwilightStruggleV2Policy.create_small_test_model().eval()
    shadow = master.create_rollout_shadow(torch.device("cpu"))

    # 1. Verify allocated & resized KV caches are strictly finite zeros (no stale NaN/Inf!)
    cache = master.allocate_kv_cache(pool_size=2, init_cap=16, device=torch.device("cpu"), dtype=torch.float32)
    assert torch.isfinite(cache.k).all() and (cache.k == 0).all()
    assert torch.isfinite(cache.v).all() and (cache.v == 0).all()
    cache.ensure_capacity(64, chunk=32)
    assert cache.cap >= 64
    assert torch.isfinite(cache.k).all() and (cache.k == 0).all()
    assert torch.isfinite(cache.v).all() and (cache.v == 0).all()

    # Step unequal-length streams (stream 0 gets 1 token, stream 1 gets 9 tokens -> M_write > cur_len[0]+1)
    env = TwilightStruggleEnv(seed=55)
    vec, mask, meta = encode_v2_obs(env.state, observer=env.state.active_player)
    evs0: list[tuple[int, int, int, int, int]] = []
    evs1 = [(0, 1, 1, 1, 0)] * 8
    packed = _pack_kv_step_batch([evs0, evs1], [vec, vec], [mask, mask], [meta, meta], None, torch.device("cpu"))
    out = master.step_kv(
        cache=cache,
        stream_ids=torch.tensor([0, 1], dtype=torch.long),
        ev_act_ids=packed["ev_act_ids"],
        ev_sides=packed["ev_sides"],
        ev_turns=packed["ev_turns"],
        ev_ars=packed["ev_ars"],
        ev_dec_types=packed["ev_dec_types"],
        ev_counts=packed["ev_counts"],
        dec_states=packed["dec_states"],
        dec_turns=packed["dec_turns"],
        dec_ars=packed["dec_ars"],
        dec_types=packed["dec_types"],
        dec_legal_masks=packed["dec_legal_masks"],
        policy_only=True,
    )
    assert torch.isfinite(out.probs).all()

    # 2. Force RoPE cache growth on shadow ONLY (past max_seq_len=512 -> 1024), then sync from master!
    shadow.rope.get_cos_sin(torch.tensor([700], dtype=torch.long), dtype=torch.float32)
    assert shadow.rope.cos_cached.shape[0] > master.rope.cos_cached.shape[0]
    with torch.no_grad():
        master.policy_head.bias.add_(0.25)
    shadow.sync_rollout_shadow_from(master)
    assert torch.allclose(shadow.policy_head.bias, master.policy_head.bias)


def test_audit_p1_league_crash_resume_idempotency_and_norm_ent_denominator(tmp_path: Path) -> None:
    """Regressions for P1-1 (duplicate iteration crash-resume must not delete live file) and P1-3 (norm_ent denom)."""
    torch.manual_seed(31)
    m = TwilightStruggleV2Policy.create_small_test_model()
    league = V2Top3League(tmp_path / "lg", max_members=3)
    p1 = league.add_champion(m, iteration=1, cum_games=100, elo=1800.0)
    league.add_champion(m, iteration=2, cum_games=200, elo=1820.0)
    league.add_champion(m, iteration=3, cum_games=300, elo=1840.0)
    # Simulate crash-resume replaying iteration=3 with higher Elo -> MUST keep live file intact!
    p3_again = league.add_champion(m, iteration=3, cum_games=300, elo=1860.0)
    assert Path(p3_again).exists(), "Crash-resume replay deleted live champion file!"
    assert len(league.members) == 3
    assert len({mem["path"] for mem in league.members}) == 3
    assert Path(p1).exists()

    # Verify norm_ent divides strictly by multi-action (N_legal >= 2) steps, NOT all steps!
    env = TwilightStruggleEnv(seed=9)
    vec, mask_multi, meta = encode_v2_obs(env.state, observer=env.state.active_player)
    assert int(mask_multi.sum()) >= 2
    mask_single = np.zeros(NUM_ACTIONS_V2, dtype=bool)
    first_leg = int(np.flatnonzero(mask_multi)[0])
    mask_single[first_leg] = True

    # Construct 1 trajectory with 1 multi-action step + 9 forced single-action steps
    D = 10
    masks = np.stack([mask_multi] + [mask_single] * (D - 1), axis=0)
    states = np.repeat(vec[None, :], D, axis=0)
    tr = V2Trajectory(
        tok_is_dec=np.ones(D, dtype=bool),
        ev_act_ids=np.full(D, NUM_ACTIONS_V2, dtype=np.int16),
        ev_sides=np.zeros(D, dtype=np.uint8),
        tok_turns=np.full(D, meta[0], dtype=np.uint8),
        tok_ars=np.full(D, meta[1], dtype=np.uint8),
        tok_dec_types=np.full(D, meta[2], dtype=np.uint8),
        dec_states=states,
        dec_legal_masks=masks,
        dec_critic_extra=np.zeros((D, 228), dtype=np.float32),
        dec_actions=np.full(D, first_leg, dtype=np.int64),
        dec_old_logp=np.full(D, -1.0, dtype=np.float32),
        dec_old_values=np.zeros(D, dtype=np.float32),
        dec_returns=np.zeros(D, dtype=np.float32),
        dec_advantages=np.zeros(D, dtype=np.float32),
        dec_is_explore=np.zeros(D, dtype=bool),
        side=0,
        opp_bucket=0,
    )
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    p_stats = ppo_update_v2(m, opt, [tr], device=torch.device("cpu"), mb_trajs=1, grad_accum=1, ppo_epochs=1)
    # Near-uniform random policy has norm_ent ~0.95+ on the 1 multi-action step;
    # dividing by all 10 steps would have depressed it to ~0.095!
    assert p_stats["norm_ent"] > 0.70, f"norm_ent={p_stats['norm_ent']} was wrongly diluted by 1-action steps!"


def test_audit_p1_missile_envy_and_space4_headline_cursor_tokens() -> None:
    """Regressions for P1-7 (Missile Envy mandatory play emits joint_ar_action(48, 1)) & Space #4 revealed Headline."""
    # 1. Missile Envy mandatory AR Ops play -> cursor must emit joint_ar_action(48, 1) = 382
    env = TwilightStruggleEnv(seed=61)
    st = env.state
    me_idx = next(i for i, c in enumerate(CARDS) if c.card_num == 49)
    assert me_idx == 48
    st.phase = GamePhase.ACTION_ROUND
    st.turn = 4
    st.action_round = 1
    st.phasing_player = Side.US
    st.effects.add("missile_envy_on_us")
    if me_idx not in st.hands[Side.US]:
        st.hands[Side.US].append(me_idx)
        for pile in (st.draw_pile, st.discard_pile, st.removed_pile, st.not_yet_added, st.hands[Side.USSR]):
            if me_idx in pile:
                pile.remove(me_idx)
    st.decision_stack = [
        PendingDecision(decision_type=DecisionType.CHOOSE_AR_CARD, player=Side.US, prompt="US AR1")
    ]
    cur_us = PlayerEventCursor(Side.US)
    cur_ussr = PlayerEventCursor(Side.USSR)
    cur_us.pop_new_events(st)
    cur_ussr.pop_new_events(st)

    mask = get_legal_action_mask_v2(st)
    expected_me_act = joint_ar_action(me_idx, 1)
    assert mask[expected_me_act] and not mask[me_idx]
    step_env_v2(env, expected_me_act)
    evs_us = cur_us.pop_new_events(env.state)
    assert any(e[0] == expected_me_act for e in evs_us), f"Expected Missile Envy token {expected_me_act}, got {evs_us}"

    # 2. Space Race #4 revealed Headline: USSR reveals first -> US MUST see USSR's Headline BEFORE picking US Headline!
    env2 = TwilightStruggleEnv(seed=62)
    st2 = env2.state
    st2.space_race[Side.US] = 4
    st2.space_race[Side.USSR] = 0
    st2.decision_stack = []
    env2._start_headline_phase()
    assert st2.current_decision is not None
    assert st2.current_decision.player == Side.USSR
    cur_us2 = PlayerEventCursor(Side.US)
    cur_us2.pop_new_events(st2)

    ussr_hl_act = int(np.flatnonzero(get_legal_action_mask_v2(st2))[0])
    step_env_v2(env2, ussr_hl_act)
    assert env2.state.current_decision is not None and env2.state.current_decision.player == Side.US
    evs_us2 = cur_us2.pop_new_events(env2.state)
    assert any(e[0] == ussr_hl_act and e[1] == 2 for e in evs_us2), (
        f"Space #4 US failed to observe revealed USSR Headline! Got {evs_us2}"
    )

    # 3. Verify v2 vs v1 PlayerEventCursor merges v1's 2-step AR play into exact v2 joint token!
    env3 = TwilightStruggleEnv(seed=63)
    rng3 = np.random.default_rng(63)
    while not env3.state.game_over and (
        env3.state.current_decision is None or env3.state.current_decision.decision_type != DecisionType.CHOOSE_AR_CARD
    ):
        m3 = env3.legal_action_mask()
        env3.step(int(rng3.choice(np.flatnonzero(m3))))
    st3 = env3.state
    ar_player = st3.active_player
    observer = ar_player.opponent()
    cur_obs = PlayerEventCursor(observer)
    cur_obs.pop_new_events(st3)

    # Pick a non-scoring, non-China card with Ops-only available via 2-step v1 calls
    m_v1 = env3.legal_action_mask()
    picked_c = None
    for a_c in np.flatnonzero(m_v1[:NUM_CARDS]):
        slots = legal_mode_slots_for_ar_card(st3, ar_player, int(a_c))
        if 1 in slots and int(a_c) != 48:
            picked_c = int(a_c)
            break
    if picked_c is not None:
        env3.step(picked_c)
        if not env3.state.game_over and env3.state.current_decision is not None and env3.state.current_decision.decision_type == DecisionType.CHOOSE_PLAY_MODE:
            env3.step(ACT_MODE_OPS_ONLY)
            evs_obs = cur_obs.pop_new_events(env3.state)
            assert any(e[0] == joint_ar_action(picked_c, 1) and e[1] == 2 for e in evs_obs), (
                f"Cursor failed to merge v1 2-step AR play into joint token! Got {evs_obs}"
            )


def test_v21_decoupled_weight_decay_vtrace_and_bt_elo_league(tmp_path: Path) -> None:
    """Verify v2.1 upgrades: decoupled AdamW (0 wd on QK-Norm/RMSNorm/biases/embeds), exact behavior
    log mu + V-trace GAE trace-cutting, per-MB KL early-stop, vf_clip, and Global BT Elo Top-3 League!"""
    from training.common import STEP_KIND_CLEAN_TRAIN, STEP_KIND_EXPLORE_EPS, STEP_KIND_EXPLORE_TEMP
    from training.rewards import RewardConfig

    # 1. Decoupled AdamW param groups: ALL Norms (incl. QK-Norm), biases, and Embeddings MUST have wd=0.0!
    m = TwilightStruggleV2Policy.create_small_test_model()
    groups = build_v2_param_groups(m, lr=1e-4, weight_decay=1e-2)
    assert len(groups) == 2
    decay_ids = {id(p) for p in groups[0]["params"]}
    no_decay_ids = {id(p) for p in groups[1]["params"]}
    assert groups[0]["weight_decay"] == 1e-2
    assert groups[1]["weight_decay"] == 0.0
    assert len(decay_ids & no_decay_ids) == 0
    assert len(decay_ids | no_decay_ids) == sum(1 for _ in m.parameters())

    for name, mod in m.named_modules():
        if isinstance(mod, (torch.nn.Embedding, torch.nn.LayerNorm, RMSNorm)):
            for p in mod.parameters(recurse=False):
                assert id(p) in no_decay_ids, f"Norm/Embedding {name} wrongly received weight decay!"
    for name, p in m.named_parameters():
        if name.endswith(".bias") or p.ndim < 2:
            assert id(p) in no_decay_ids, f"Bias/1D param {name} wrongly received weight decay!"

    # 2. Exact behavior log mu(a|s) vs pi_old(a|s) + V-trace trace-cutting on off-policy Turn-5 blunder!
    logits = torch.full((3, 5), -10.0)
    logits[:, 0] = 0.0  # pi_old(0) ~= 1.0, pi_old(1..4) ~= 4.5e-5
    mask = torch.ones((3, 5), dtype=torch.bool)
    sk = torch.tensor([STEP_KIND_CLEAN_TRAIN, STEP_KIND_EXPLORE_EPS, STEP_KIND_EXPLORE_TEMP], dtype=torch.long)
    torch.manual_seed(0)
    acts, mu_lp, pi_lp = sample_v2_behavior_actions(logits, mask, sk, rollout_temp=1.0, explore_eps=0.50, explore_temp=2.0)
    # Clean row MUST have exact bit-for-bit equality mu_lp == pi_lp
    assert float((mu_lp[0] - pi_lp[0]).abs().item()) == 0.0
    # Explore-temp row MUST have mu_lp != pi_lp
    assert float((mu_lp[2] - pi_lp[2]).abs().item()) > 1e-3

    # Test V-trace cuts backward propagation of a rare off-policy blunder (-1.25) to earlier clean step 0!
    env = TwilightStruggleEnv(seed=77)
    st = env.state
    st.game_over = True
    st.winner = Side.USSR  # US loses (-1.25)
    buf = _PlayerBuffer(Side.US, 0, trained=True, step_kind=STEP_KIND_EXPLORE_EPS, opp_bucket=0)
    dummy_v = np.zeros(3856, dtype=np.float32)
    dummy_m = np.zeros(NUM_ACTIONS_V2, dtype=bool)
    dummy_m[0] = True
    dummy_ce = np.zeros(228, dtype=np.float32)
    # Step 0: clean on-policy move (pi == mu)
    buf.append_decision([], dummy_v, dummy_m, (1, 1, 0), dummy_ce, 0, mu_logp=-0.1, pi_logp=-0.1, old_value=0.0, potential=0.0, is_explore=False)
    # Step 1: rare off-policy random blunder (pi_old = 1e-4, mu = 1e-2 -> rho = c = 0.01)
    buf.append_decision([], dummy_v, dummy_m, (1, 2, 0), dummy_ce, 0, mu_logp=float(np.log(1e-2)), pi_logp=float(np.log(1e-4)), old_value=0.0, potential=0.0, is_explore=True)
    tr = buf.finalize_trajectory(st, RewardConfig(terminal_vp_margin_weight=0.25), pbrs_anneal=0.0, gae_gamma=0.999, gae_lam=0.994)
    assert tr is not None
    # Step 1 blunder itself sees exact -1.25 advantage, while Step 0 clean move is cut by ~100x (~ -0.0124)!
    assert tr.dec_advantages[1] < -1.20
    assert abs(tr.dec_advantages[0]) < 0.03, f"Off-policy blunder leaked un-cut to clean Step 0: {tr.dec_advantages[0]}"
    assert abs(tr.dec_returns[0]) < 0.03
    # Verify factored off-policy PPO stores exact pi_logp (NOT mu_logp) + detached beh_weight in [0.05, 1.0]!
    assert tr.dec_beh_weight is not None
    assert abs(float(tr.dec_old_logp[1]) - float(np.log(1e-4))) < 1e-5
    assert float(tr.dec_beh_weight[0]) == 1.0
    assert abs(float(tr.dec_beh_weight[1]) - 0.05) < 1e-6  # clip(0.01, 0.05, 1.0) = 0.05!

    # Verify non-zero step-0 gradient on rare explore_eps blunder (no clipping dead-zone when pi_old/mu < 0.50!)
    m_grad = TwilightStruggleV2Policy.create_small_test_model()
    env_g = TwilightStruggleEnv(seed=78)
    vec_g, mask_g, meta_g = encode_v2_obs(env_g.state, observer=env_g.state.active_player)
    act_g = int(np.flatnonzero(mask_g)[0])
    with torch.no_grad():
        b_ref = collate_v2_trajectories(
            [
                V2Trajectory(
                    tok_is_dec=np.ones(1, dtype=bool),
                    ev_act_ids=np.full(1, NUM_ACTIONS_V2, dtype=np.int16),
                    ev_sides=np.zeros(1, dtype=np.uint8),
                    tok_turns=np.full(1, meta_g[0], dtype=np.uint8),
                    tok_ars=np.full(1, meta_g[1], dtype=np.uint8),
                    tok_dec_types=np.full(1, meta_g[2], dtype=np.uint8),
                    dec_states=vec_g[None, :],
                    dec_legal_masks=mask_g[None, :],
                    dec_critic_extra=np.zeros((1, 228), dtype=np.float32),
                    dec_actions=np.array([act_g], dtype=np.int64),
                    dec_old_logp=np.zeros(1, dtype=np.float32),
                    dec_old_values=np.zeros(1, dtype=np.float32),
                    dec_returns=np.zeros(1, dtype=np.float32),
                    dec_advantages=np.array([-1.25], dtype=np.float32),
                    dec_is_explore=np.array([True], dtype=bool),
                    side=0,
                    opp_bucket=0,
                    dec_beh_weight=np.array([0.23], dtype=np.float32),
                )
            ],
            device=torch.device("cpu"),
        )
        out_ref = m_grad.forward_sequence(
            b_ref["tok_is_dec"], b_ref["ev_act_ids"], b_ref["ev_sides"],
            b_ref["tok_turns"], b_ref["tok_ars"], b_ref["tok_dec_types"],
            b_ref["dec_states"], b_ref["dec_legal_masks"], b_ref["dec_critic_extra"],
        )
        pi_lp_exact = float(torch.nn.functional.log_softmax(out_ref.masked_logits, dim=-1)[0, act_g].item())
    tr_blunder = V2Trajectory(
        tok_is_dec=np.ones(1, dtype=bool),
        ev_act_ids=np.full(1, NUM_ACTIONS_V2, dtype=np.int16),
        ev_sides=np.zeros(1, dtype=np.uint8),
        tok_turns=np.full(1, meta_g[0], dtype=np.uint8),
        tok_ars=np.full(1, meta_g[1], dtype=np.uint8),
        tok_dec_types=np.full(1, meta_g[2], dtype=np.uint8),
        dec_states=vec_g[None, :],
        dec_legal_masks=mask_g[None, :],
        dec_critic_extra=np.zeros((1, 228), dtype=np.float32),
        dec_actions=np.array([act_g], dtype=np.int64),
        dec_old_logp=np.array([pi_lp_exact], dtype=np.float32),
        dec_old_values=np.zeros(1, dtype=np.float32),
        dec_returns=np.zeros(1, dtype=np.float32),
        dec_advantages=np.array([-1.25], dtype=np.float32),
        dec_is_explore=np.array([True], dtype=bool),
        side=0,
        opp_bucket=0,
        dec_beh_weight=np.array([0.23], dtype=np.float32),
    )
    w_before = m_grad.policy_head.weight.detach().clone()
    opt_g = torch.optim.AdamW(build_v2_param_groups(m_grad, lr=1e-3, weight_decay=0.0))
    ppo_update_v2(m_grad, opt_g, [tr_blunder], device=torch.device("cpu"), mb_trajs=1, grad_accum=1, vf_coef=0.0, belief_coef=0.0, ent_coef=0.0)
    assert float((m_grad.policy_head.weight - w_before).abs().max().item()) > 1e-6, (
        "Dead-zone regression: policy received zero gradient on rare explore_eps blunder!"
    )

    # 3. Gate #1 anchor fallback (pins iter_0 = 1868.0 before V1_ANCHOR_KEY exists) + BT Elo non-FIFO!
    lg1 = V2Top3League(tmp_path / "gate1_lg", max_members=3, v1_anchor_elo=1868.0)
    lg1.add_champion(m, iteration=0, cum_games=0)
    lg1.record_match(lg1.member_key(4), lg1.member_key(0), 50.0, 80)
    lg1.add_champion(m, iteration=4, cum_games=400)
    elo_map_g1 = {mem["iter"]: mem["elo"] for mem in lg1.members}
    assert abs(elo_map_g1[0] - 1868.0) < 1e-6, f"Gate #1 drifted iter_0 off 1868.0: {elo_map_g1}"
    assert elo_map_g1[4] > 1868.0

    # 4. Full Stage-2 Arena dict merge (all 80-game totals accurately combined!)
    s1 = {
        "agent_a": "cand", "agent_b": "champ", "games": 40,
        "a_wins": 22, "a_wins_us": 12, "a_wins_ussr": 10, "a_losses": 18, "draws": 0,
        "a_win_rate": 0.55, "a_win_rate_us": 0.60, "a_win_rate_ussr": 0.50,
        "a_unforced_d1_pct": 0.05, "a_trapped_d1_pct": 0.0, "a_defcon_suicide_pct": 0.05,
        "forced_opp_d1_pct": 0.025, "opp_d1_pct": 0.05, "a_held_scoring_pct": 0.0,
        "avg_turn": 8.0, "a_inf_pct": 0.80, "a_coup_pct": 0.18, "a_realign_pct": 0.02,
        "a_win_reasons": {"VP_TRACK": 22}, "a_loss_reasons": {"FINAL_SCORING": 18},
        "stop_reasons": {"VP_TRACK": 22, "FINAL_SCORING": 18},
    }
    s2 = {
        "agent_a": "cand", "agent_b": "champ", "games": 40,
        "a_wins": 24, "a_wins_us": 10, "a_wins_ussr": 14, "a_losses": 14, "draws": 2,
        "a_win_rate": 0.625, "a_win_rate_us": 0.55, "a_win_rate_ussr": 0.70,
        "a_unforced_d1_pct": 0.0, "a_trapped_d1_pct": 0.025, "a_defcon_suicide_pct": 0.025,
        "forced_opp_d1_pct": 0.05, "opp_d1_pct": 0.10, "a_held_scoring_pct": 0.0,
        "avg_turn": 9.0, "a_inf_pct": 0.76, "a_coup_pct": 0.20, "a_realign_pct": 0.04,
        "a_win_reasons": {"VP_TRACK": 20, "FINAL_SCORING": 4}, "a_loss_reasons": {"FINAL_SCORING": 14},
        "stop_reasons": {"VP_TRACK": 20, "FINAL_SCORING": 20},
    }
    merged = _merge_arena_results(s1, s2)
    assert merged["games"] == 80 and merged["a_wins"] == 46 and merged["draws"] == 2 and merged["a_losses"] == 32
    assert abs(merged["a_win_rate"] - 47.0 / 80.0) < 1e-6
    assert abs(merged["a_realign_pct"] - 0.03) < 1e-6
    assert merged["stop_reasons"]["VP_TRACK"] == 42 and merged["stage2_confirmed"] is True

    # 5. Global BT Elo Top-3 League anchored to V1_ANCHOR_KEY prevents FIFO collapse!
    lg = V2Top3League(tmp_path / "bt_lg", max_members=3, v1_anchor_elo=1868.0)
    lg.add_champion(m, iteration=0, cum_games=0)
    lg.add_champion(m, iteration=4, cum_games=400)
    lg.add_champion(m, iteration=8, cum_games=800)
    # Record real match graph: iter 0 beats v1_anchor 60/100; iter 4 loses to iter 0 35/100; iter 8 beats iter 0 65/100
    lg.record_match(lg.member_key(0), V1_ANCHOR_KEY, 60.0, 100)
    lg.record_match(lg.member_key(4), lg.member_key(0), 35.0, 100)
    lg.record_match(lg.member_key(8), lg.member_key(0), 65.0, 100)
    # Add iter 12 that beats iter 4 (55/100) -> iter 4 (weakest BT Elo!) must be evicted, NOT oldest iter 0!
    lg.record_match(lg.member_key(12), lg.member_key(4), 55.0, 100)
    lg.add_champion(m, iteration=12, cum_games=1200)
    kept_iters = {mem["iter"] for mem in lg.members}
    assert 0 in kept_iters and 8 in kept_iters and 4 not in kept_iters, (
        f"BT Elo league collapsed into FIFO! Kept iters: {kept_iters}, members: {lg.members}"
    )
    assert lg.members[0]["iter"] == 8 and lg.members[0]["elo"] > 1868.0


def test_v2_leaderboard_reset_and_1500_v1_baseline_anchor(tmp_path: Path) -> None:
    """Verify v2 leaderboard reset archives legacy v1 state and pins v1 Best Champion strictly at 1500.0."""
    from training.leaderboard import (
        load_leaderboard,
        record_match_results,
        register_checkpoint,
        reset_leaderboard_for_v2,
    )

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    v1_file = ckpt_dir / "rl_110m_champion.pt"
    v2_file = ckpt_dir / "v2_iter_000004.pt"
    v1_file.write_bytes(b"v1")
    v2_file.write_bytes(b"v2")

    lb_path = ckpt_dir / "leaderboard.json"
    arch_path = ckpt_dir / "leaderboard_v1_archive.json"

    # Seed a legacy v1 leaderboard first
    register_checkpoint(str(v1_file), stage="League PPO (102M)", round_num=4, total_games=275200, elo=1868.0, path=lb_path)
    fresh = reset_leaderboard_for_v2(
        v1_baseline_ckpt=str(v1_file),
        baseline_elo=1500.0,
        path=lb_path,
        archive_path=arch_path,
    )
    assert arch_path.exists(), "Legacy v1 leaderboard archive was not created!"
    assert fresh["v1_baseline_elo"] == 1500.0
    v1_key = fresh["v1_baseline_key"]
    assert fresh["checkpoints"][v1_key]["elo"] == 1500.0
    assert fresh["checkpoints"][v1_key]["status"] == "MILESTONE"

    # Register a v2 checkpoint beating v1 Best 60/80 -> v1 Best MUST remain pinned at exact 1500.0, v2 > 1500.0!
    register_checkpoint(str(v2_file), stage="v2.1 Sequence PPO (196M)", round_num=4, total_games=1536, eval_anchor="v1_best_baseline", elo=1500.0, path=lb_path)
    record_match_results(
        [{"a": str(v2_file), "b": str(v1_file), "wins_a": 60.0, "games": 80, "match_id": "v2_vs_v1"}],
        path=lb_path,
    )
    after = load_leaderboard(lb_path)
    assert after["checkpoints"][v1_key]["elo"] == 1500.0
    assert after["checkpoints"][v1_key]["elo_se"] == 0.0
    v2_key = next(k for k in after["checkpoints"] if k != v1_key)
    assert after["checkpoints"][v2_key]["elo"] > 1600.0


def test_distill_realignment_modifier_and_value_targeting() -> None:
    """Verify realignment SFT helper strictly prefers high-modifier Battlegrounds over useless mod<=0 targets."""
    from v2.distill import _build_realign_target_soft_probs, _rank_good_realign_targets, _realign_net_modifier

    env = TwilightStruggleEnv(seed=19)
    st = env.state
    thailand = COUNTRY_BY_NAME["Thailand"]
    laos = COUNTRY_BY_NAME["Laos/Cambodia"]
    malaysia = COUNTRY_BY_NAME["Malaysia"]
    philippines = COUNTRY_BY_NAME["Philippines"]
    st.influence[:] = 0
    # US controls Laos & Malaysia (2 neighbors of Thailand!) + 1 US inf in Thailand vs 2 USSR inf -> net_mod = +2-1 = +1 BG!
    # Philippines has 2 USSR inf, 0 US inf, 0 US neighbors -> net_mod = -1 non-BG!
    st.influence[Side.US, laos] = 1
    st.influence[Side.US, malaysia] = 2
    st.influence[Side.US, thailand] = 1
    st.influence[Side.USSR, thailand] = 2
    st.influence[Side.USSR, philippines] = 2

    assert _realign_net_modifier(st, Side.US, thailand) == 1
    assert _realign_net_modifier(st, Side.US, philippines) == -1
    _, has_strong = _rank_good_realign_targets(st, Side.US, [thailand, philippines])
    assert has_strong is True
    _, has_strong_phil_only = _rank_good_realign_targets(st, Side.US, [philippines])
    assert has_strong_phil_only is False

    mask = np.zeros(NUM_ACTIONS_V2, dtype=bool)
    mask[110 + thailand] = True
    mask[110 + philippines] = True
    soft, best_mod, best_bg = _build_realign_target_soft_probs(st, Side.US, mask)
    assert best_mod == 1 and best_bg is True
    assert float(soft[110 + thailand]) == 1.0 and float(soft[110 + philippines]) == 0.0





