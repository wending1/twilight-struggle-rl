"""Atomic Decision-Stack Finite State Machine (FSM) and Single-Source-of-Truth Legal Action Masker.

Card event rules live in `engine/events.py`; this module focuses strictly on turn/phase
progression, operations (Influence, Coup, Realignment, Space Race), and legal action masking.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from encoding.action_space import (
    ACT_CHOICE_NO,
    ACT_CHOICE_YES,
    ACT_CONFIRM_DONE,
    ACT_MODE_EVENT,
    ACT_MODE_OPS_EVENT_AFTER,
    ACT_MODE_OPS_EVENT_FIRST,
    ACT_MODE_OPS_ONLY,
    ACT_MODE_SPACE_RACE,
    ACT_OP_COUP,
    ACT_OP_INFLUENCE,
    ACT_OP_REALIGN,
    NUM_ACTIONS,
    action_name,
    action_to_card_idx,
    action_to_country_idx,
    card_action,
    country_action,
    defcon_action,
    region_action,
)
from engine.board import (
    COUNTRIES,
    COUNTRY_BY_NAME,
    EAST_EUROPE_COUNTRIES,
    NUM_COUNTRIES,
    WEST_EUROPE_COUNTRIES,
    Region,
    Side,
)
from engine.cards import CARDS, CHINA_CARD_IDX
from engine.events import (
    CMC_CARD_IDX,
    apply_flower_power_if_us_war,
    cmc_cancel_countries,
    execute_coup_and_followup,
    handle_event_decision,
    is_event_playable,
    push_multi_country_mod,
    trigger_card_event,
)
from engine.rules import (
    adjust_vp,
    can_space_race,
    check_held_scoring_cards,
    dispose_card,
    effective_card_ops,
    get_country_controller,
    improve_defcon,
    legal_coup_targets,
    legal_influence_targets,
    legal_realign_targets,
    push_ops_decision,
    resolve_realignment,
    resolve_space_race,
    score_region,
    transition_war_stage_and_deal,
)
from engine.state import (
    ActionRecord,
    DecisionType,
    GamePhase,
    GameState,
    PendingDecision,
    TURN_SCOPED_EFFECTS,
    WinReason,
    create_initial_state,
)

# Backwards-compatible alias for any internal callers
_is_event_playable = is_event_playable


def _has_ar8_ability(state: GameState, player: Side) -> bool:
    """Return True if player currently has an optional 8th Action Round (North Sea Oil or exclusive Space #8)."""
    if player == Side.US:
        return "north_sea_oil_ar8" in state.effects or (
            state.space_race[Side.US] >= 8 and state.space_race[Side.USSR] < 8
        )
    return state.space_race[Side.USSR] >= 8 and state.space_race[Side.US] < 8


def get_legal_action_mask(state: GameState) -> np.ndarray:
    """Single source of truth for 100% legal actions.

    Returns a boolean array of shape (NUM_ACTIONS,) where True iff taking that
    atomic action is strictly legal under Twilight Struggle rules.
    """
    mask = np.zeros(NUM_ACTIONS, dtype=bool)
    if state.game_over or not state.decision_stack:
        return mask

    dec = state.decision_stack[-1]
    dt = dec.decision_type
    player = dec.player

    if dt == DecisionType.SETUP_INFLUENCE:
        mode = dec.meta["mode"]
        if mode == "ussr_east_europe":
            for cid in EAST_EUROPE_COUNTRIES:
                mask[country_action(cid)] = True
        elif mode == "us_west_europe":
            for cid in WEST_EUROPE_COUNTRIES:
                mask[country_action(cid)] = True
        elif mode == "us_handicap":
            for cid in range(NUM_COUNTRIES):
                if state.influence[Side.US, cid] > 0:
                    mask[country_action(cid)] = True

    elif dt == DecisionType.CHOOSE_HEADLINE:
        # China Card, UN Intervention (#32), and carried-over Missile Envy (#49) CANNOT be played in Headline!
        me_flag = "missile_envy_on_us" if player == Side.US else "missile_envy_on_ussr"
        me_banned = me_flag in state.effects
        for cidx in state.hands[player]:
            cnum = CARDS[cidx].card_num
            if cnum == 32 or (me_banned and cnum == 49):
                continue
            mask[card_action(cidx)] = True
        if not mask.any():
            for cidx in state.hands[player]:
                if CARDS[cidx].card_num != 32:
                    mask[card_action(cidx)] = True
            if not mask.any():
                for cidx in state.hands[player]:
                    mask[card_action(cidx)] = True

    elif dt == DecisionType.CHOOSE_AR_CARD:
        is_optional_ar8 = (player == Side.US and state.us_played_ar8) or (
            player == Side.USSR and state.ussr_played_ar8
        )
        scoring_in_hand = [c for c in state.hands[player] if CARDS[c].is_scoring]
        if is_optional_ar8:
            ars_left_incl_now = 1
        else:
            ars_left_incl_now = max(1, state.max_ars_this_turn() - state.action_round + 1) + (
                1 if _has_ar8_ability(state, player) else 0
            )
        # Official GMT Rule 10.1.5: Scoring cards cannot be forced to be held by Events (Quagmire/Bear Trap/Missile Envy)
        # Official GMT Rule 9.5: The China Card may not be played if it prevents playing a Scoring card
        must_play_scoring = bool(scoring_in_hand) and len(scoring_in_hand) >= ars_left_incl_now

        trapped = (player == Side.US and "quagmire_us" in state.effects) or (
            player == Side.USSR and "bear_trap_ussr" in state.effects
        )
        me_flag = "missile_envy_on_us" if player == Side.US else "missile_envy_on_ussr"
        missile_envy_idx = 48  # Card #49 -> idx 48
        if trapped:
            if must_play_scoring:
                for cidx in scoring_in_hand:
                    mask[card_action(cidx)] = True
                return mask
            valid_escape = [
                c for c in state.hands[player] if not CARDS[c].is_scoring and effective_card_ops(state, player, c) >= 2
            ]
            if valid_escape:
                if me_flag in state.effects and missile_envy_idx in valid_escape:
                    mask[card_action(missile_envy_idx)] = True
                else:
                    for cidx in valid_escape:
                        mask[card_action(cidx)] = True
                if is_optional_ar8:
                    mask[ACT_CONFIRM_DONE] = True
                return mask
            if scoring_in_hand:
                for cidx in scoring_in_hand:
                    mask[card_action(cidx)] = True
                if is_optional_ar8:
                    mask[ACT_CONFIRM_DONE] = True
            else:
                mask[ACT_CONFIRM_DONE] = True
            return mask

        # Missile Envy mandatory play on next AR if in hand (superseded by Rule 10.1.5 Scoring cards & optional AR8)
        if me_flag in state.effects and missile_envy_idx in state.hands[player]:
            if must_play_scoring:
                for cidx in scoring_in_hand:
                    mask[card_action(cidx)] = True
            else:
                mask[card_action(missile_envy_idx)] = True
                if is_optional_ar8:
                    mask[ACT_CONFIRM_DONE] = True
            return mask

        # Normal Action Round: any card in hand + China Card (unless Rule 9.5 prevents Scoring play)
        for cidx in state.hands[player]:
            mask[card_action(cidx)] = True
        if state.china_owner == player and state.china_face_up and not must_play_scoring:
            mask[card_action(CHINA_CARD_IDX)] = True
        # Optional AR8 (NSO / Space #8) OR Rule 9.8 (empty regular hand: China Card play is NEVER compelled!)
        if (is_optional_ar8 and not must_play_scoring) or len(state.hands[player]) == 0 or not mask.any():
            mask[ACT_CONFIRM_DONE] = True

    elif dt == DecisionType.CHOOSE_PLAY_MODE:
        cidx = dec.card_idx
        assert cidx is not None
        card = CARDS[cidx]
        if card.is_scoring:
            mask[ACT_MODE_EVENT] = True
        elif cidx == CHINA_CARD_IDX:
            mask[ACT_MODE_OPS_ONLY] = True
        else:
            playable = is_event_playable(state, player, cidx)
            if card.side == player or card.side == Side.NEUTRAL:
                if playable:
                    mask[ACT_MODE_EVENT] = True
                mask[ACT_MODE_OPS_ONLY] = True
            else:
                if playable:
                    mask[ACT_MODE_OPS_EVENT_FIRST] = True
                    mask[ACT_MODE_OPS_EVENT_AFTER] = True
                else:
                    mask[ACT_MODE_OPS_ONLY] = True
            if can_space_race(state, player, cidx):
                mask[ACT_MODE_SPACE_RACE] = True

    elif dt == DecisionType.CHOOSE_OP_TYPE:
        ops = dec.ops_remaining
        started = dec.meta["started_with_influence"]
        china_b = dec.card_idx == CHINA_CARD_IDX
        vietnam_b = (
            dec.meta.get("vietnam_eligible", dec.card_idx is not None)
            and player == Side.USSR
            and "vietnam_revolts" in state.effects
        )
        if legal_influence_targets(
            state, player, ops, started, china_bonus_eligible=china_b, vietnam_bonus_eligible=vietnam_b
        ):
            mask[ACT_OP_INFLUENCE] = True
        if legal_coup_targets(state, player):
            mask[ACT_OP_COUP] = True
        if legal_realign_targets(state, player):
            mask[ACT_OP_REALIGN] = True
        if not mask.any():
            mask[ACT_CONFIRM_DONE] = True

    elif dt == DecisionType.PLACE_INFLUENCE:
        started = dec.meta["started_with_influence"]
        for cid in legal_influence_targets(
            state,
            player,
            dec.ops_remaining,
            started,
            asia_only=dec.meta.get("asia_only", False),
            se_asia_only=dec.meta.get("se_asia_only", False),
            china_bonus_eligible=dec.meta.get("china_bonus_eligible", False),
            vietnam_bonus_eligible=dec.meta.get("vietnam_bonus_eligible", False),
        ):
            mask[country_action(cid)] = True
        if dec.meta.get("placed_any", False) or dec.meta.get("optional", False) or not mask.any():
            mask[ACT_CONFIRM_DONE] = True

    elif dt == DecisionType.CHOOSE_COUP_TARGET:
        targets = legal_coup_targets(
            state,
            player,
            ignore_defcon=dec.meta.get("ignore_defcon", False),
            allowed_regions=dec.meta.get("allowed_regions"),
            allowed_countries=dec.meta.get("allowed_countries"),
            excluded_countries=dec.meta.get("excluded_countries"),
            non_bg_only=dec.meta.get("non_bg_only", False),
        )
        for cid in targets:
            mask[country_action(cid)] = True
        if not mask.any() or dec.meta.get("optional", False):
            mask[ACT_CONFIRM_DONE] = True

    elif dt == DecisionType.CHOOSE_REALIGN_TARGET:
        targets = legal_realign_targets(
            state,
            player,
            allowed_regions=dec.meta.get("allowed_regions"),
            ignore_defcon=dec.meta.get("ignore_defcon", False),
        )
        if dec.meta.get("se_asia_only", False):
            targets = [c for c in targets if COUNTRIES[c].is_se_asia]
        for cid in targets:
            mask[country_action(cid)] = True
        if dec.meta.get("rolled_any", False) or not mask.any() or dec.meta.get("optional", False):
            mask[ACT_CONFIRM_DONE] = True

    elif dt == DecisionType.CARD_SELECT_COUNTRY:
        for cid in dec.meta.get("valid_countries", []):
            mask[country_action(cid)] = True
        min_req = dec.meta.get("min_required")
        met_min = min_req is not None and dec.meta.get("placed_count", 0) >= min_req
        if dec.meta.get("allow_done", False) or met_min or not mask.any():
            mask[ACT_CONFIRM_DONE] = True

    elif dt == DecisionType.CARD_SELECT_CARD:
        for cidx in dec.meta.get("valid_cards", []):
            mask[card_action(cidx)] = True
        if dec.meta.get("allow_done", False) or not mask.any():
            mask[ACT_CONFIRM_DONE] = True

    elif dt == DecisionType.CARD_YES_NO:
        mask[ACT_CHOICE_YES] = True
        mask[ACT_CHOICE_NO] = True

    elif dt == DecisionType.CARD_SELECT_REGION:
        for reg in dec.meta.get("valid_regions", list(Region)):
            mask[region_action(Region(reg))] = True

    elif dt == DecisionType.CARD_SELECT_DEFCON:
        for lvl in dec.meta.get("valid_defcons", [1, 2, 3, 4, 5]):
            mask[defcon_action(lvl)] = True

    return mask


class TwilightStruggleEnv:
    """Multi-agent atomic-step Twilight Struggle environment (Deluxe + Optional + US+2)."""

    def __init__(self, us_handicap: int = 2, include_optional: bool = True, seed: Optional[int] = None):
        self.us_handicap = us_handicap
        self.include_optional = include_optional
        self.rng = np.random.default_rng(seed)
        self.state: GameState = create_initial_state(
            self.rng, us_handicap=us_handicap, include_optional=include_optional
        )

    def reset(self, seed: Optional[int] = None) -> GameState:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = create_initial_state(
            self.rng, us_handicap=self.us_handicap, include_optional=self.include_optional
        )
        return self.state

    def legal_action_mask(self) -> np.ndarray:
        return get_legal_action_mask(self.state)

    def step(self, action_id: int) -> Tuple[GameState, bool]:
        """Execute ONE strictly validated atomic action and advance until next decision or game over."""
        mask = self.legal_action_mask()
        if not (0 <= action_id < NUM_ACTIONS) or not mask[action_id]:
            legal_ids = np.flatnonzero(mask).tolist()
            raise ValueError(
                f"ILLEGAL ACTION {action_id} ({action_name(action_id)}) at decision "
                f"{self.state.current_decision}. Legal actions: {legal_ids[:10]}"
            )

        if self.state.decision_stack[-1].decision_type == DecisionType.CHOOSE_AR_CARD:
            self.state.ar_start_snapshot = self.state.clone()

        dec = self.state.decision_stack.pop()
        self.state.step_count += 1
        public = (
            dec.decision_type != DecisionType.CHOOSE_HEADLINE
            or bool(dec.meta.get("reveal_headline_to_opp", False))
        )
        self.state.history.append(
            ActionRecord(
                step=self.state.step_count,
                turn=self.state.turn,
                ar=self.state.action_round,
                player=dec.player,
                decision_type=dec.decision_type,
                action_id=action_id,
                public=public,
                summary=f"{dec.player.name}: {action_name(action_id)}",
            )
        )

        self._handle_decision(dec, action_id)
        self._advance_until_decision()
        return self.state, self.state.game_over

    # ------------------------------------------------------------------
    # Core Decision Handlers
    # ------------------------------------------------------------------
    def _resolve_we_will_bury_you_if_failed(self, player: Side) -> bool:
        """Apply -3 VP penalty if US took its own AR without playing UN Intervention as Event."""
        st = self.state
        if player == Side.US and st.phasing_player == Side.US and "we_will_bury_you_pending" in st.effects:
            st.effects.discard("we_will_bury_you_pending")
            adjust_vp(st, -3, "We Will Bury You (US did not play UN Intervention as Event)")
            return st.game_over
        return False

    def _handle_decision(self, dec: PendingDecision, action_id: int) -> None:
        st = self.state
        dt = dec.decision_type
        player = dec.player

        if dt == DecisionType.SETUP_INFLUENCE:
            cid = action_to_country_idx(action_id)
            st.influence[player, cid] += 1
            rem = dec.ops_remaining - 1
            if rem > 0:
                dec.ops_remaining = rem
                st.decision_stack.append(dec)
            else:
                st.event_log.append(f"{player.name} completed setup ({dec.meta['mode']}).")

        elif dt == DecisionType.CHOOSE_HEADLINE:
            cidx = action_to_card_idx(action_id)
            st.hands[player].remove(cidx)
            st.pending_headline[player] = cidx
            if dec.meta.get("reveal_headline_to_opp", False):
                st.headline_revealed_side = player
                st.event_log.append(f"Space Race #4: {player.name} reveals Headline card ({CARDS[cidx].name})!")

        elif dt == DecisionType.CHOOSE_AR_CARD:
            if action_id == ACT_CONFIRM_DONE:
                st.event_log.append(f"{player.name} passes Action Round {st.action_round}.")
                self._resolve_we_will_bury_you_if_failed(player)
                return

            cidx = action_to_card_idx(action_id)

            # Quagmire / Bear Trap escape roll
            trapped = (player == Side.US and "quagmire_us" in st.effects) or (
                player == Side.USSR and "bear_trap_ussr" in st.effects
            )
            if trapped and not CARDS[cidx].is_scoring:
                st.hands[player].remove(cidx)
                st.known_opp_cards[player.opponent()].discard(cidx)
                # Clear Missile Envy flag if Missile Envy was discarded to escape trap
                if CARDS[cidx].card_num == 49:
                    st.effects.discard("missile_envy_on_us" if player == Side.US else "missile_envy_on_ussr")
                dispose_card(st, cidx, remove=False)
                roll = int(self.rng.integers(1, 7))
                if roll <= 4:
                    st.effects.discard("quagmire_us" if player == Side.US else "bear_trap_ussr")
                    st.event_log.append(
                        f"{player.name} discarded {CARDS[cidx].name}, rolled {roll} (1-4) -> ESCAPED trap!"
                    )
                else:
                    st.event_log.append(
                        f"{player.name} discarded {CARDS[cidx].name}, rolled {roll} (5-6) -> STILL TRAPPED!"
                    )
                self._resolve_we_will_bury_you_if_failed(player)
                return

            # Remove card from hand or flip China Card
            if cidx == CHINA_CARD_IDX:
                st.china_owner = player.opponent()
                st.china_face_up = False
                if player == Side.US:
                    st.effects.discard("formosan_resolution")
                st.event_log.append(f"{player.name} plays The China Card (handed face-down to {player.opponent().name}).")
            else:
                st.hands[player].remove(cidx)
                st.known_opp_cards[player.opponent()].discard(cidx)
                st.resolving_cards.append(cidx)

            # Clear Missile Envy forced-play flag if Missile Envy was just played
            me_flag = "missile_envy_on_us" if player == Side.US else "missile_envy_on_ussr"
            if me_flag in st.effects and CARDS[cidx].card_num == 49:
                st.effects.discard(me_flag)
                if self._resolve_we_will_bury_you_if_failed(player):
                    dispose_card(st, cidx, remove=False)
                    return
                ops = effective_card_ops(st, player, cidx)
                st.event_log.append(f"{player.name} plays Missile Envy for {ops} Ops (mandatory).")
                push_ops_decision(st, player, ops, card_idx=cidx, dispose_after=True)
                return

            st.decision_stack.append(
                PendingDecision(
                    decision_type=DecisionType.CHOOSE_PLAY_MODE,
                    player=player,
                    card_idx=cidx,
                    prompt=f"{player.name}: Choose how to play {CARDS[cidx].name}",
                )
            )

        elif dt == DecisionType.CHOOSE_PLAY_MODE:
            cidx = dec.card_idx
            assert cidx is not None
            card = CARDS[cidx]
            ops = effective_card_ops(st, player, cidx)

            # We Will Bury You: USSR gets +3 VP unless US plays UN Intervention AS AN EVENT on US's own AR
            if player == Side.US and st.phasing_player == Side.US and "we_will_bury_you_pending" in st.effects:
                st.effects.discard("we_will_bury_you_pending")
                if not (card.card_num == 32 and action_id == ACT_MODE_EVENT):
                    adjust_vp(st, -3, "We Will Bury You (US did not play UN Intervention as Event)")
                    if st.game_over:
                        dispose_card(st, cidx, remove=False)
                        return

            # Flower Power (#59): USSR gains +2 VP whenever US plays a War card (Event OR Ops, not Space Race; excl. #13 after Camp David)
            if action_id != ACT_MODE_SPACE_RACE and apply_flower_power_if_us_war(st, player, cidx):
                dispose_card(st, cidx, remove=False)
                return

            if action_id == ACT_MODE_SPACE_RACE:
                self._record_card_play(player, cidx, "SPACE_RACE")
                resolve_space_race(st, self.rng, player, cidx)
            elif action_id == ACT_MODE_EVENT:
                self._record_card_play(player, cidx, "EVENT")
                st.event_log.append(f"{player.name} plays {card.name} as EVENT.")
                trigger_card_event(st, self.rng, cidx, triggering_player=player, dispose_after=True)
            elif action_id == ACT_MODE_OPS_ONLY:
                self._record_card_play(player, cidx, f"OPS ({ops})")
                st.event_log.append(f"{player.name} plays {card.name} for {ops} Ops.")
                push_ops_decision(st, player, ops, card_idx=cidx, dispose_after=True)
            elif action_id == ACT_MODE_OPS_EVENT_FIRST:
                self._record_card_play(player, cidx, f"OPS ({ops}) + OPP EVENT FIRST")
                st.event_log.append(f"{player.name} plays {card.name} for {ops} Ops (Opponent Event FIRST).")
                # Official GMT Rule 6.1.1: Ops placement adjacency is fixed at START of phasing player's AR (before Event!)
                ar_started = [bool(st.influence[player, i] > 0) for i in range(NUM_COUNTRIES)]
                st.decision_stack.append(
                    PendingDecision(
                        decision_type=DecisionType.NONE,
                        player=player,
                        card_idx=cidx,
                        ops_remaining=ops,
                        meta={
                            "deferred_ops": True,
                            "dispose_after": True,
                            "remove_after": card.remove_after_event,
                            "started_with_influence": ar_started,
                        },
                    )
                )
                trigger_card_event(st, self.rng, cidx, triggering_player=player, dispose_after=False)
            elif action_id == ACT_MODE_OPS_EVENT_AFTER:
                self._record_card_play(player, cidx, f"OPS ({ops}) + OPP EVENT AFTER")
                st.event_log.append(f"{player.name} plays {card.name} for {ops} Ops (Opponent Event AFTER).")
                st.decision_stack.append(
                    PendingDecision(
                        decision_type=DecisionType.NONE,
                        player=player,
                        card_idx=cidx,
                        meta={"deferred_event": True},
                    )
                )
                push_ops_decision(st, player, ops, card_idx=cidx, dispose_after=False)

        elif dt == DecisionType.CHOOSE_OP_TYPE:
            ops = dec.ops_remaining
            cidx = dec.card_idx
            dispose_after = dec.meta.get("dispose_after", False)
            remove_after = dec.meta.get("remove_after", False)
            china_b = cidx == CHINA_CARD_IDX
            vietnam_b = (
                dec.meta.get("vietnam_eligible", cidx is not None)
                and player == Side.USSR
                and "vietnam_revolts" in st.effects
            )

            if action_id == ACT_CONFIRM_DONE:
                if dispose_after and cidx is not None:
                    dispose_card(st, cidx, remove=remove_after)
                return

            if action_id == ACT_OP_INFLUENCE:
                st.decision_stack.append(
                    PendingDecision(
                        decision_type=DecisionType.PLACE_INFLUENCE,
                        player=player,
                        card_idx=cidx,
                        ops_remaining=ops,
                        prompt=f"{player.name}: Place influence ({ops} Ops remaining)",
                        meta={
                            "started_with_influence": dec.meta["started_with_influence"],
                            "placed_any": False,
                            "dispose_after": dispose_after,
                            "remove_after": remove_after,
                            "china_bonus_eligible": china_b,
                            "vietnam_bonus_eligible": vietnam_b,
                            "asia_only": False,
                            "se_asia_only": False,
                        },
                    )
                )
            elif action_id == ACT_OP_COUP:
                st.decision_stack.append(
                    PendingDecision(
                        decision_type=DecisionType.CHOOSE_COUP_TARGET,
                        player=player,
                        card_idx=cidx,
                        ops_remaining=ops,
                        prompt=f"{player.name}: Select country to Coup ({ops} Ops)",
                        meta={
                            "dispose_after": dispose_after,
                            "remove_after": remove_after,
                            "china_bonus_eligible": china_b,
                            "vietnam_bonus_eligible": vietnam_b,
                        },
                    )
                )
            elif action_id == ACT_OP_REALIGN:
                st.decision_stack.append(
                    PendingDecision(
                        decision_type=DecisionType.CHOOSE_REALIGN_TARGET,
                        player=player,
                        card_idx=cidx,
                        ops_remaining=ops,
                        prompt=f"{player.name}: Select country to Realign ({ops} rolls left)",
                        meta={
                            "rolled_any": False,
                            "dispose_after": dispose_after,
                            "remove_after": remove_after,
                            "china_bonus_eligible": china_b,
                            "vietnam_bonus_eligible": vietnam_b,
                        },
                    )
                )

        elif dt == DecisionType.PLACE_INFLUENCE:
            cidx = dec.card_idx
            dispose_after = dec.meta.get("dispose_after", False)
            remove_after = dec.meta.get("remove_after", False)
            if action_id == ACT_CONFIRM_DONE:
                if dispose_after and cidx is not None:
                    dispose_card(st, cidx, remove=remove_after)
                return

            cid = action_to_country_idx(action_id)
            opp = player.opponent()
            cost = 2 if get_country_controller(st, cid) == opp else 1
            st.influence[player, cid] += 1
            rem = dec.ops_remaining

            # Activate China (+1 Asia) or Vietnam (+1 SE Asia) bonus immediately if needed for a 2-cost move or when base ops hit 0
            if dec.meta.get("china_bonus_eligible", False):
                if COUNTRIES[cid].region != Region.ASIA:
                    dec.meta["china_bonus_eligible"] = False
                elif rem < cost or rem - cost == 0:
                    dec.meta["china_bonus_eligible"] = False
                    dec.meta["asia_only"] = True
                    rem += 1
            if dec.meta.get("vietnam_bonus_eligible", False):
                if not COUNTRIES[cid].is_se_asia:
                    dec.meta["vietnam_bonus_eligible"] = False
                elif rem < cost or rem - cost == 0:
                    dec.meta["vietnam_bonus_eligible"] = False
                    dec.meta["se_asia_only"] = True
                    rem += 1

            rem = max(0, rem - cost)
            dec.ops_remaining = rem
            dec.meta["placed_any"] = True
            next_targets = legal_influence_targets(
                st,
                player,
                rem,
                dec.meta["started_with_influence"],
                asia_only=dec.meta.get("asia_only", False),
                se_asia_only=dec.meta.get("se_asia_only", False),
                china_bonus_eligible=dec.meta.get("china_bonus_eligible", False),
                vietnam_bonus_eligible=dec.meta.get("vietnam_bonus_eligible", False),
            )
            if rem > 0 and next_targets:
                dec.prompt = f"{player.name}: Place influence ({rem} Ops remaining)"
                st.decision_stack.append(dec)
            elif dispose_after and cidx is not None:
                dispose_card(st, cidx, remove=remove_after)

        elif dt == DecisionType.CHOOSE_COUP_TARGET:
            cidx = dec.card_idx
            dispose_after = dec.meta.get("dispose_after", False)
            remove_after = dec.meta.get("remove_after", False)
            if action_id != ACT_CONFIRM_DONE:
                cid = action_to_country_idx(action_id)
                coup_ops = dec.ops_remaining
                if dec.meta.get("china_bonus_eligible", False) and COUNTRIES[cid].region == Region.ASIA:
                    coup_ops += 1
                if dec.meta.get("vietnam_bonus_eligible", False) and COUNTRIES[cid].is_se_asia:
                    coup_ops += 1
                is_free = dec.meta.get("is_free", False)
                che_first = dec.meta.get("che_first", False)
                # Official Card #40: Allow affected player to remove 2 inf (Cuba / W.Ger or Turkey) to cancel CMC before coup!
                if cmc_cancel_countries(st, player):
                    st.decision_stack.append(
                        PendingDecision(
                            decision_type=DecisionType.CARD_YES_NO,
                            player=player,
                            card_idx=CMC_CARD_IDX,
                            prompt=f"Cuban Missile Crisis: Remove 2 inf to CANCEL CMC before couping {COUNTRIES[cid].name} (Yes) or suffer CMC loss (No)?",
                            meta={
                                "kind": "cancel_cmc",
                                "coup_cid": cid,
                                "coup_ops": coup_ops,
                                "is_free": is_free,
                                "che_first": che_first,
                                "coup_card_idx": cidx,
                                "dispose_after": dispose_after,
                                "remove_after": remove_after,
                            },
                        )
                    )
                    return
                execute_coup_and_followup(
                    st, self.rng, player, cid, coup_ops, is_free, che_first, cidx, dispose_after, remove_after
                )
            elif dispose_after and cidx is not None:
                dispose_card(st, cidx, remove=remove_after)

        elif dt == DecisionType.CHOOSE_REALIGN_TARGET:
            cidx = dec.card_idx
            remove_after = dec.meta.get("remove_after", False)
            if action_id == ACT_CONFIRM_DONE:
                if dec.meta.get("dispose_after", False) and cidx is not None:
                    dispose_card(st, cidx, remove=remove_after)
                return
            cid = action_to_country_idx(action_id)
            resolve_realignment(st, self.rng, player, cid)
            rem = dec.ops_remaining - 1
            if dec.meta.get("china_bonus_eligible", False):
                if COUNTRIES[cid].region != Region.ASIA:
                    dec.meta["china_bonus_eligible"] = False
                elif rem == 0:
                    dec.meta["china_bonus_eligible"] = False
                    dec.meta["allowed_regions"] = [Region.ASIA]
                    rem += 1
            if dec.meta.get("vietnam_bonus_eligible", False):
                if not COUNTRIES[cid].is_se_asia:
                    dec.meta["vietnam_bonus_eligible"] = False
                elif rem == 0:
                    dec.meta["vietnam_bonus_eligible"] = False
                    dec.meta["se_asia_only"] = True
                    rem += 1
            next_targets = legal_realign_targets(
                st,
                player,
                allowed_regions=dec.meta.get("allowed_regions"),
                ignore_defcon=dec.meta.get("ignore_defcon", False),
            )
            if dec.meta.get("se_asia_only", False):
                next_targets = [c for c in next_targets if COUNTRIES[c].is_se_asia]
            if rem > 0 and next_targets:
                dec.ops_remaining = rem
                dec.meta["rolled_any"] = True
                dec.prompt = f"{player.name}: Select country to Realign ({rem} rolls left)"
                st.decision_stack.append(dec)
            elif dec.meta.get("dispose_after", False) and cidx is not None:
                dispose_card(st, cidx, remove=remove_after)

        else:
            # All CARD_SELECT_* and CARD_YES_NO decisions delegated cleanly to engine/events.py
            handle_event_decision(st, self.rng, dec, action_id)

    def _record_card_play(self, player: Side, card_idx: int, mode: str) -> None:
        c = CARDS[card_idx]
        self.state.card_history.append(
            {
                "turn": self.state.turn,
                "ar": self.state.action_round,
                "phase": self.state.phase.name,
                "player": player.name,
                "card_num": c.card_num,
                "name": c.name,
                "ops": c.ops,
                "side": c.side.name,
                "era": c.era.name,
                "mode": mode,
                "removed": c.remove_after_event and ("EVENT" in mode or "HEADLINE" in mode),
            }
        )

    # ------------------------------------------------------------------
    # Deterministic Phase Progression Loop
    # ------------------------------------------------------------------
    def _advance_until_decision(self) -> None:
        st = self.state
        while not st.game_over:
            if st.decision_stack and st.decision_stack[-1].decision_type == DecisionType.NONE:
                marker = st.decision_stack.pop()
                if marker.meta.get("deferred_dispose") and marker.card_idx is not None:
                    dispose_card(st, marker.card_idx, remove=marker.meta.get("remove", False))
                elif marker.meta.get("deferred_event") and marker.card_idx is not None:
                    # Re-check playability after Ops (e.g. Ops may have broken precondition!)
                    if is_event_playable(st, marker.player, marker.card_idx):
                        trigger_card_event(st, self.rng, marker.card_idx, triggering_player=marker.player, dispose_after=True)
                    else:
                        dispose_card(st, marker.card_idx, remove=False)
                elif marker.meta.get("deferred_ops"):
                    push_ops_decision(
                        st,
                        marker.player,
                        marker.ops_remaining,
                        card_idx=marker.card_idx,
                        dispose_after=marker.meta.get("dispose_after", False),
                        remove_after=marker.meta.get("remove_after", False),
                        started_with_influence=marker.meta.get("started_with_influence"),
                    )
                continue

            if st.decision_stack:
                return

            if st.phase == GamePhase.SETUP:
                # Turn 1 hands were already dealt before Setup (GMT Rule 3.1)
                self._start_headline_phase()
                continue

            if st.phase == GamePhase.END_TURN:
                self._start_next_turn()
                continue

            if st.phase == GamePhase.HEADLINE:
                if st.headline_queue:
                    side, cidx = st.headline_queue.pop(0)
                    st.resolving_cards.append(cidx)
                    st.phasing_player = side
                    self._record_card_play(side, cidx, "HEADLINE")
                    if is_event_playable(st, side, cidx):
                        if apply_flower_power_if_us_war(st, side, cidx):
                            dispose_card(st, cidx, remove=False)
                            continue
                        st.event_log.append(f"Headline resolves: {side.name} plays {CARDS[cidx].name}.")
                        trigger_card_event(st, self.rng, cidx, triggering_player=side, dispose_after=True)
                    else:
                        st.event_log.append(f"Headline prevented/unplayable: {CARDS[cidx].name} has no effect.")
                        dispose_card(st, cidx, remove=False)
                    continue

                us_c = st.pending_headline[Side.US]
                ussr_c = st.pending_headline[Side.USSR]
                if us_c is not None or ussr_c is not None:
                    # Both players' chosen Headlines are now simultaneously revealed on the table:
                    # replace current-turn CHOOSE_HEADLINE records clone-safely with `public=True`!
                    for h_i in range(len(st.history) - 1, -1, -1):
                        rec = st.history[h_i]
                        if rec.turn != st.turn:
                            break
                        if rec.decision_type == DecisionType.CHOOSE_HEADLINE and not rec.public:
                            st.history[h_i] = ActionRecord(
                                step=rec.step,
                                turn=rec.turn,
                                ar=rec.ar,
                                player=rec.player,
                                decision_type=rec.decision_type,
                                action_id=rec.action_id,
                                public=True,
                                summary=rec.summary,
                            )
                    st.pending_headline = [None, None]
                    st.headline_revealed_side = None
                    if us_c is not None:
                        st.known_opp_cards[Side.USSR].discard(us_c)
                    if ussr_c is not None:
                        st.known_opp_cards[Side.US].discard(ussr_c)

                    if us_c is not None and ussr_c is not None:
                        if CARDS[us_c].card_num == 103:
                            self._record_card_play(Side.US, us_c, "HEADLINE (CANCELLED USSR)")
                            self._record_card_play(Side.USSR, ussr_c, "HEADLINE (CANCELLED)")
                            st.event_log.append(f"US Headline Defectors CANCELS USSR Headline ({CARDS[ussr_c].name})!")
                            dispose_card(st, us_c, remove=False)
                            dispose_card(st, ussr_c, remove=False)
                        elif CARDS[us_c].ops >= CARDS[ussr_c].ops:
                            st.headline_queue = [(Side.US, us_c), (Side.USSR, ussr_c)]
                        else:
                            st.headline_queue = [(Side.USSR, ussr_c), (Side.US, us_c)]
                    elif us_c is not None:
                        st.headline_queue = [(Side.US, us_c)]
                    elif ussr_c is not None:
                        st.headline_queue = [(Side.USSR, ussr_c)]
                    continue

                # Headline phase done -> start Action Round 1 (USSR goes first!)
                st.phase = GamePhase.ACTION_ROUND
                st.action_round = 1
                st.ar_subturn_index = 0
                st.us_played_ar8 = False
                st.ussr_played_ar8 = False
                st.defcon_moved_to_2_this_ar = False
                st.norad_pending = False
                self._start_next_ar_subturn()
                continue

            if st.phase == GamePhase.ACTION_ROUND:
                # Resolve deferred NORAD at end of AR ONLY if DEFCON dropped to 2 AND is STILL 2 + Canada US-controlled!
                if st.defcon_moved_to_2_this_ar or st.norad_pending:
                    st.defcon_moved_to_2_this_ar = False
                    st.norad_pending = False
                    if (
                        st.defcon == 2
                        and "norad_active" in st.effects
                        and get_country_controller(st, COUNTRY_BY_NAME["Canada"]) == Side.US
                    ):
                        us_c = [i for i in range(NUM_COUNTRIES) if st.influence[Side.US, i] > 0]
                        if us_c:
                            push_multi_country_mod(
                                st, Side.US, 1, 1, +1, Side.US, us_c,
                                "NORAD (End of AR): Add 1 US inf in a country with US inf",
                                allow_done=False,
                            )
                            continue

                max_ars = st.max_ars_this_turn()
                if st.action_round <= max_ars:
                    if st.ar_subturn_index == 0:
                        st.ar_subturn_index = 1
                        self._start_next_ar_subturn()
                    elif st.action_round < max_ars:
                        st.action_round += 1
                        st.ar_subturn_index = 0
                        self._start_next_ar_subturn()
                    elif _has_ar8_ability(st, Side.USSR) and not st.ussr_played_ar8:
                        st.ussr_played_ar8 = True
                        st.action_round = max_ars + 1
                        st.ar_subturn_index = 0
                        self._start_next_ar_subturn()
                    elif _has_ar8_ability(st, Side.US) and not st.us_played_ar8:
                        st.us_played_ar8 = True
                        st.action_round = max_ars + 1
                        st.ar_subturn_index = 1
                        self._start_next_ar_subturn()
                    else:
                        self._resolve_end_of_turn()
                else:
                    # Currently in AR8: if USSR just finished AR8 and US also has AR8 (NSO), US goes next
                    if st.ar_subturn_index == 0 and _has_ar8_ability(st, Side.US) and not st.us_played_ar8:
                        st.us_played_ar8 = True
                        st.ar_subturn_index = 1
                        self._start_next_ar_subturn()
                    else:
                        self._resolve_end_of_turn()

    def _start_headline_phase(self) -> None:
        st = self.state
        st.phase = GamePhase.HEADLINE
        st.action_round = 0
        st.pending_headline = [None, None]
        st.headline_queue = []
        st.headline_revealed_side = None

        # Space Race #4 (Man in Earth Orbit): exclusive holder forces opponent to choose & REVEAL Headline first!
        us_s4 = st.space_race[Side.US] >= 4 and st.space_race[Side.USSR] < 4
        ussr_s4 = st.space_race[Side.USSR] >= 4 and st.space_race[Side.US] < 4

        if ussr_s4:
            # LIFO: push USSR (runs 2nd, sees US headline), then push US (runs 1st, reveals headline!)
            if st.hands[Side.USSR]:
                st.decision_stack.append(
                    PendingDecision(
                        decision_type=DecisionType.CHOOSE_HEADLINE,
                        player=Side.USSR,
                        prompt=f"Turn {st.turn} Headline (Space #4): USSR select Headline card",
                        meta={"sees_opp_headline": True},
                    )
                )
            if st.hands[Side.US]:
                st.decision_stack.append(
                    PendingDecision(
                        decision_type=DecisionType.CHOOSE_HEADLINE,
                        player=Side.US,
                        prompt=f"Turn {st.turn} Headline (Space #4): US select & REVEAL Headline card first",
                        meta={"reveal_headline_to_opp": True},
                    )
                )
        elif us_s4:
            # LIFO: push US (runs 2nd, sees USSR headline), then push USSR (runs 1st, reveals headline!)
            if st.hands[Side.US]:
                st.decision_stack.append(
                    PendingDecision(
                        decision_type=DecisionType.CHOOSE_HEADLINE,
                        player=Side.US,
                        prompt=f"Turn {st.turn} Headline (Space #4): US select Headline card",
                        meta={"sees_opp_headline": True},
                    )
                )
            if st.hands[Side.USSR]:
                st.decision_stack.append(
                    PendingDecision(
                        decision_type=DecisionType.CHOOSE_HEADLINE,
                        player=Side.USSR,
                        prompt=f"Turn {st.turn} Headline (Space #4): USSR select & REVEAL Headline card first",
                        meta={"reveal_headline_to_opp": True},
                    )
                )
        else:
            if st.hands[Side.US]:
                st.decision_stack.append(
                    PendingDecision(
                        decision_type=DecisionType.CHOOSE_HEADLINE,
                        player=Side.US,
                        prompt=f"Turn {st.turn} Headline: US select Headline card",
                    )
                )
            if st.hands[Side.USSR]:
                st.decision_stack.append(
                    PendingDecision(
                        decision_type=DecisionType.CHOOSE_HEADLINE,
                        player=Side.USSR,
                        prompt=f"Turn {st.turn} Headline: USSR select Headline card",
                    )
                )

    def _start_next_ar_subturn(self) -> None:
        st = self.state
        player = Side.USSR if st.ar_subturn_index == 0 else Side.US
        st.phasing_player = player
        st.decision_stack.append(
            PendingDecision(
                decision_type=DecisionType.CHOOSE_AR_CARD,
                player=player,
                prompt=f"Turn {st.turn} AR {st.action_round}: {player.name} choose card to play",
            )
        )

    def _resolve_end_of_turn(self) -> None:
        st = self.state
        st.phase = GamePhase.END_TURN

        if check_held_scoring_cards(st):
            return

        us_def = max(0, st.defcon - st.milops[Side.US])
        ussr_def = max(0, st.defcon - st.milops[Side.USSR])
        net_milops_vp = ussr_def - us_def
        if net_milops_vp > 0:
            st.milops_vp_lost[Side.USSR] += net_milops_vp
        elif net_milops_vp < 0:
            st.milops_vp_lost[Side.US] += (-net_milops_vp)
        if net_milops_vp != 0:
            adjust_vp(st, net_milops_vp, f"End-of-Turn MilOps (US def {us_def}, USSR def {ussr_def})")
        if st.game_over:
            return

        st.china_face_up = True

        if st.turn >= 10:
            st.phase = GamePhase.FINAL_SCORING
            st.event_log.append("=== TURN 10 COMPLETE: FINAL SCORING ===")
            for region in Region:
                if not st.game_over:
                    score_region(st, region, is_final=True)
            if not st.game_over:
                adjust_vp(
                    st,
                    1 if st.china_owner == Side.US else -1,
                    "Final Scoring: China Card",
                    allow_instant_win=False,
                )
            if not st.game_over:
                st.game_over = True
                st.win_reason = WinReason.FINAL_SCORING
                st.winner = Side.US if st.vp > 0 else (Side.USSR if st.vp < 0 else Side.NEUTRAL)
                st.event_log.append(f"FINAL SCORING COMPLETE: VP={st.vp} -> {st.winner.name} WINS!")
            return

        # Space Race #6 (Eagle/Bear Has Landed): exclusive holder may discard 1 held non-scoring card before next turn!
        space6_holder: Optional[Side] = None
        if st.space_race[Side.US] >= 6 and st.space_race[Side.USSR] < 6:
            space6_holder = Side.US
        elif st.space_race[Side.USSR] >= 6 and st.space_race[Side.US] < 6:
            space6_holder = Side.USSR

        if space6_holder is not None and not st.space6_resolved_this_turn:
            st.space6_resolved_this_turn = True
            non_sc = [c for c in st.hands[space6_holder] if not CARDS[c].is_scoring]
            if non_sc:
                st.decision_stack.append(
                    PendingDecision(
                        decision_type=DecisionType.CARD_SELECT_CARD,
                        player=space6_holder,
                        prompt=f"Space Race #6: {space6_holder.name} may discard 1 held card (or Done)",
                        meta={"kind": "space6_discard", "valid_cards": non_sc, "allow_done": True},
                    )
                )
                return

        self._start_next_turn()

    def _start_next_turn(self) -> None:
        st = self.state
        st.turn += 1
        st.turns_since_last_reshuffle += 1
        st.milops = [0, 0]
        st.space_attempts_this_turn = [0, 0]
        st.space6_resolved_this_turn = False
        st.us_played_ar8 = False
        st.ussr_played_ar8 = False
        st.headline_revealed_side = None
        st.effects.difference_update(TURN_SCOPED_EFFECTS)
        # Clear stale Missile Envy flags if Missile Envy is no longer in hand
        if 48 not in st.hands[Side.US]:
            st.effects.discard("missile_envy_on_us")
        if 48 not in st.hands[Side.USSR]:
            st.effects.discard("missile_envy_on_ussr")
        st.chernobyl_region = None
        st.defcon_moved_to_2_this_ar = False
        st.norad_pending = False
        improve_defcon(st, 1, f"Start of Turn {st.turn}")

        transition_war_stage_and_deal(st, self.rng)
        self._start_headline_phase()
