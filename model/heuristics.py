"""Rule-based heuristic baseline agent for SFT warm-start, evaluation, and GUI play."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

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
    action_to_card_idx,
    action_to_country_idx,
    action_to_defcon,
    action_to_region,
    is_card_action,
    is_country_action,
    is_defcon_action,
    is_region_action,
)
from engine.board import (
    ADJACENCY,
    COUNTRIES,
    COUNTRY_BY_NAME,
    NUM_COUNTRIES,
    REGION_COUNTRIES,
    SE_ASIA_COUNTRIES,
    WEST_EUROPE_COUNTRIES,
    Region,
    Side,
)
from engine.cards import CARDS, CHINA_CARD_IDX
from engine.events import is_event_playable
from engine.fsm import get_legal_action_mask
from engine.rules import (
    can_space_race,
    effective_card_ops,
    evaluate_region,
    get_country_controller,
    is_battleground,
    legal_coup_targets,
    legal_influence_targets,
)
from engine.state import DecisionType, GamePhase, GameState


def _event_value(state: GameState, player: Side, card_idx: int) -> float:
    """Estimate whether triggering `card_idx` as an EVENT beats playing it for Ops (threshold = 3.5).
    Handles both own-side conditional events AND high-value Neutral events (Wargames, UN Intervention,
    ABM Treaty, SALT, Nuclear Test Ban, Junta, Red Scare, Brush War, Captured Nazi Scientist).
    """
    card = CARDS[card_idx]
    cnum = card.card_num
    opp = player.opponent()
    if card.is_scoring:
        return 10.0

    # Direct DEFCON-degrading events at DEFCON 2 -> NEVER play as event!
    if cnum in (4, 50, 89, 91, 96) and state.defcon <= 2:
        return -100.0

    # High-value Neutral events (previously ignored because Neutral defaulted to 2.2 < 3.5!)
    if card.side == Side.NEUTRAL:
        if cnum == 100:  # Wargames
            my_vp = state.vp if player == Side.US else -state.vp
            return 14.0 if (state.defcon == 2 and my_vp >= 7) else -10.0
        if cnum == 32:  # UN Intervention
            if player == Side.US and "we_will_bury_you_pending" in state.effects:
                return 16.0  # Cancels -3 VP We Will Bury You!
            has_big_opp = any(
                CARDS[c].side == opp and not CARDS[c].is_scoring and CARDS[c].ops >= 3
                for c in state.hands[player]
            )
            return 5.5 if has_big_opp else 2.5
        if cnum == 57:  # ABM Treaty (+1 DEFCON + 4 Ops!)
            return 5.2
        if cnum == 43:  # SALT Negotiations (+2 DEFCON + retrieve card)
            return 4.8 if state.defcon <= 3 else 3.2
        if cnum == 34:  # Nuclear Test Ban (+VP & +2 DEFCON)
            return 4.6 if state.defcon >= 4 else 3.0
        if cnum == 31:  # Red Scare/Purge (-1 opp Ops for whole turn)
            ars_left = state.max_ars_this_turn() - state.action_round
            return 4.8 if ars_left >= 2 else 2.0
        if cnum == 47:  # Junta (+2 inf + free 2-Op coup/realign!)
            return 4.8
        if cnum == 18:  # Captured Nazi Scientist (+1 Space Race)
            return 4.2 if state.space_race[player] < 8 else 1.0
        if cnum == 36:  # Brush War (3 MilOps + swing stab 1-2 country)
            return 4.2
        if cnum == 39:  # Arms Race
            return 5.0 if state.milops[player] > state.milops[opp] else -5.0
        if cnum == 80:  # One Small Step
            return 5.5 if state.space_race[player] < state.space_race[opp] else -5.0
        if cnum == 46:  # How I Learned to Stop Worrying (5 MilOps + set DEFCON)
            return 4.5 if state.milops[player] < state.defcon else 2.5
        if cnum == 92:  # Terrorism
            return 4.2 if len(state.hands[opp]) >= 2 else 1.5
        return 2.5

    # Own-side conditional / zero-effect event checks
    if cnum == 103 and player == Side.US and state.phase == GamePhase.ACTION_ROUND:
        return -5.0  # Defectors as US in AR does nothing
    if cnum == 105:  # Special Relationship
        if get_country_controller(state, COUNTRY_BY_NAME["UK"]) != Side.US:
            return -5.0
        return 6.0 if "nato_active" in state.effects else 2.0
    if cnum == 35:  # Formosan Resolution
        return 4.5 if get_country_controller(state, COUNTRY_BY_NAME["Taiwan"]) == Side.US else 1.0
    if cnum == 19:  # Truman Doctrine
        has_t = any(
            get_country_controller(state, c) == Side.NEUTRAL and state.influence[Side.USSR, c] > 0
            for c in REGION_COUNTRIES[Region.EUROPE]
        )
        return 5.0 if has_t else -5.0
    if cnum == 22:  # Independent Reds
        has_t = any(
            state.influence[Side.USSR, COUNTRY_BY_NAME[n]] > state.influence[Side.US, COUNTRY_BY_NAME[n]]
            for n in ("Yugoslavia", "Romania", "Bulgaria", "Hungary", "Czechoslovakia")
        )
        return 5.0 if has_t else -5.0
    if cnum == 48:  # Kitchen Debates
        us_bg = sum(1 for i in range(NUM_COUNTRIES) if is_battleground(state, i) and get_country_controller(state, i) == Side.US)
        ussr_bg = sum(1 for i in range(NUM_COUNTRIES) if is_battleground(state, i) and get_country_controller(state, i) == Side.USSR)
        return 5.5 if us_bg > ussr_bg else -5.0
    if cnum == 84:  # Reagan Bombs Libya
        return 5.0 if int(state.influence[Side.USSR, COUNTRY_BY_NAME["Libya"]]) >= 4 else -2.0
    if cnum == 61:  # OPEC
        cnt = sum(
            1 for n in ("Egypt", "Iran", "Libya", "Saudi Arabia", "Iraq", "Gulf States", "Venezuela")
            if get_country_controller(state, COUNTRY_BY_NAME[n]) == Side.USSR
        )
        return 5.5 if cnt >= 2 else 1.0
    if cnum == 78:  # Alliance for Progress
        cnt = sum(
            1 for i in REGION_COUNTRIES[Region.CENTRAL_AMERICA] + REGION_COUNTRIES[Region.SOUTH_AMERICA]
            if is_battleground(state, i) and get_country_controller(state, i) == Side.US
        )
        return 5.5 if cnt >= 2 else 1.0
    if cnum == 106:  # NORAD — weak if US does not control Canada
        return 4.5 if get_country_controller(state, COUNTRY_BY_NAME["Canada"]) == Side.US else 2.0
    if cnum == 77:  # Ask Not — only worth triggering if US holds 2+ USSR non-scoring cards
        bad_cards = sum(1 for c in state.hands[Side.US] if CARDS[c].side == Side.USSR and not CARDS[c].is_scoring)
        return 5.0 if bad_cards >= 2 else 1.5
    if cnum == 97:  # An Evil Empire — +1 VP vs 3 Ops; strong if Flower Power active
        return 5.5 if "flower_power" in state.effects else 2.0
    if cnum == 85:  # Star Wars — only good if discard pile actually has a US event to play
        has_us_disc = any(CARDS[c].side == Side.US and not CARDS[c].is_scoring for c in state.discard_pile)
        return 5.5 if has_us_disc else -2.0
    if cnum in (25, 51, 9, 41, 93, 94, 109):  # Turn-scoped buffs (incl. Chernobyl): weak on final AR
        ars_left = state.max_ars_this_turn() - state.action_round
        if ars_left <= 0:
            return 1.5
    if cnum == 7:
        if not any(state.influence[Side.US, c] > 0 for c in WEST_EUROPE_COUNTRIES):
            return -5.0
    if cnum == 28:
        if not any(state.influence[Side.US, COUNTRY_BY_NAME[n]] > 0 for n in ("France", "UK", "Israel")):
            return -5.0
    if cnum == 74:
        if not any(COUNTRIES[i].region != Region.EUROPE and state.influence[Side.USSR, i] > 0 for i in range(NUM_COUNTRIES)):
            return -5.0
    if cnum == 107:
        che_reg = [Region.CENTRAL_AMERICA, Region.SOUTH_AMERICA, Region.AFRICA]
        if not legal_coup_targets(state, Side.USSR, allowed_regions=che_reg, non_bg_only=True):
            return -5.0

    return 5.0 if card.side == player else 2.2


def heuristic_action_scores(state: GameState) -> Tuple[int, List[Tuple[int, float]]]:
    """Score legal actions using solid Twilight Struggle fundamentals (tournament opening,
    DEFCON safety, scoring safety, smart neutral/own events, Battleground priority).
    """
    mask = get_legal_action_mask(state)
    legal = np.flatnonzero(mask).tolist()
    if len(legal) == 1:
        return legal[0], [(legal[0], 1.0)]

    dec = state.current_decision
    assert dec is not None
    player = dec.player
    opp = player.opponent()
    dt = dec.decision_type

    scores: Dict[int, float] = {a: 0.0 for a in legal}

    if dt == DecisionType.SETUP_INFLUENCE:
        # Canonical tournament setups (US: West Germany 4, Italy 3, +2 handicap into Iran/Italy;
        # USSR: East Germany 4, Poland 4, Yugoslavia 1) — fixes leaving Italy at 0!
        mode = dec.meta.get("mode", "")
        if mode == "us_west_europe":
            targets = {COUNTRY_BY_NAME["West Germany"]: 4, COUNTRY_BY_NAME["Italy"]: 3}
        elif mode == "us_handicap":
            targets = {COUNTRY_BY_NAME["Iran"]: 3, COUNTRY_BY_NAME["Italy"]: 4}
        else:
            targets = {COUNTRY_BY_NAME["Poland"]: 4, COUNTRY_BY_NAME["East Germany"]: 4, COUNTRY_BY_NAME["Yugoslavia"]: 1}
        for a in legal:
            if is_country_action(a):
                cid = action_to_country_idx(a)
                want = targets.get(cid, 0)
                cur = int(state.influence[player, cid])
                scores[a] = (8.0 + (want - cur) * 0.5) if cur < want else (2.0 if is_battleground(state, cid) else 0.0)

    elif dt == DecisionType.PLACE_INFLUENCE:
        for a in legal:
            if a == ACT_CONFIRM_DONE:
                scores[a] = -2.0
            elif is_country_action(a):
                cid = action_to_country_idx(a)
                c = COUNTRIES[cid]
                ctrl = get_country_controller(state, cid)
                s = 1.0 + (4.0 if is_battleground(state, cid) else 0.0)
                if ctrl == Side.NEUTRAL:
                    s += 2.0
                elif ctrl == opp:
                    s += 0.5
                else:
                    s -= 0.5
                if state.influence[player, cid] + 1 - state.influence[opp, cid] == c.stability:
                    s += 3.5
                scores[a] = s

    elif dt == DecisionType.CARD_SELECT_COUNTRY:
        kind = dec.meta.get("kind", "")
        is_remove_opp = (kind in ("wipe_side", "wipe_multi")) or (
            kind == "multi_mod" and dec.meta.get("delta", 1) < 0 and dec.meta.get("target_side") == opp
        )
        for a in legal:
            if a == ACT_CONFIRM_DONE:
                scores[a] = -1.5 if kind != "destalin_remove" else (1.5 if dec.meta.get("removed", 0) >= 4 else -1.0)
            elif is_country_action(a):
                cid = action_to_country_idx(a)
                c = COUNTRIES[cid]
                ctrl = get_country_controller(state, cid)
                bg_b = 4.0 if is_battleground(state, cid) else 0.0
                if kind == "destalin_remove":
                    s = 3.0 - bg_b + float(state.influence[Side.USSR, cid]) * 0.4
                    if ctrl == Side.USSR and (state.influence[Side.USSR, cid] - 1 - state.influence[Side.US, cid]) < c.stability:
                        s -= 4.0
                    scores[a] = s
                elif is_remove_opp:
                    s = 1.0 + bg_b + (3.0 if ctrl == opp else 0.5) + 0.5 * float(state.influence[opp, cid])
                    scores[a] = s
                elif kind == "brush_war":
                    pen = sum(1 for nb in ADJACENCY[cid] if get_country_controller(state, nb) == opp)
                    scores[a] = bg_b + (2.5 if ctrl == opp else 0.5) - 1.5 * pen
                elif kind == "double_ussr":
                    scores[a] = bg_b + float(state.influence[Side.USSR, cid]) * 1.2
                elif kind == "cancel_cmc_country":
                    # Prefer removing 2 inf from non-BG (Turkey) over Europe BG (West Germany)
                    scores[a] = -bg_b - (3.0 if ctrl == player and (state.influence[player, cid] - 2 - state.influence[opp, cid]) < c.stability else 0.0)
                else:
                    s = 1.0 + bg_b + (2.0 if ctrl == Side.NEUTRAL else (0.5 if ctrl == opp else -0.5))
                    if state.influence[player, cid] + 1 - state.influence[opp, cid] == c.stability:
                        s += 3.5
                    scores[a] = s

    elif dt == DecisionType.CHOOSE_HEADLINE:
        for a in legal:
            if is_card_action(a):
                cidx = action_to_card_idx(a)
                card = CARDS[cidx]
                s = float(card.ops)
                if card.side == player:
                    s += 4.0 if _event_value(state, player, cidx) >= 3.5 else 0.5
                elif card.side == opp:
                    s -= 8.0
                elif _event_value(state, player, cidx) >= 4.2:
                    s += 2.5
                if card.is_scoring:
                    s -= 2.0
                if card.defcon_suicide_risk and state.defcon <= 2:
                    s -= 50.0
                scores[a] = s

    elif dt == DecisionType.CHOOSE_AR_CARD:
        ars_left = max(1, state.max_ars_this_turn() - state.action_round + 1)
        scoring_in_hand = [c for c in state.hands[player] if CARDS[c].is_scoring]
        need_un_for_wwby = player == Side.US and "we_will_bury_you_pending" in state.effects
        for a in legal:
            if a == ACT_CONFIRM_DONE:
                # Pass optional AR8 (North Sea Oil / Space #8) when holding only dangerous opp card
                is_opt_ar8 = (player == Side.US and state.us_played_ar8) or (player == Side.USSR and state.ussr_played_ar8)
                scores[a] = 3.0 if is_opt_ar8 else -5.0
                continue
            if not is_card_action(a):
                continue
            cidx = action_to_card_idx(a)
            card = CARDS[cidx]
            s = float(effective_card_ops(state, player, cidx))
            if need_un_for_wwby and card.card_num == 32:
                s += 12.0
            if card.is_scoring:
                s += 12.0 if len(scoring_in_hand) >= ars_left else 2.5
            if card.defcon_suicide_risk and state.defcon <= 2:
                if card.side == opp and not can_space_race(state, player, cidx):
                    s -= 25.0
                elif card.side == opp:
                    s -= 3.0
            if card.side == player:
                s += 2.0
            if cidx == CHINA_CARD_IDX:
                s -= 1.5
            scores[a] = s

    elif dt == DecisionType.CHOOSE_PLAY_MODE:
        cidx = dec.card_idx
        assert cidx is not None
        card = CARDS[cidx]
        ev_val = _event_value(state, player, cidx)
        # Prevent DEFCON-3 OPS_EVENT_AFTER -> BG coup (3->2) -> deferred DEFCON drop (2->1) suicide trap!
        defcon3_after_trap = (
            card.side == opp and card.card_num in (4, 50, 89) and state.defcon == 3
        )
        for a in legal:
            if a == ACT_MODE_SPACE_RACE:
                if card.side == opp and (card.defcon_suicide_risk or card.ops >= 2):
                    scores[a] = 15.0 if (card.defcon_suicide_risk and state.defcon <= 2) else 4.5
                else:
                    scores[a] = -1.0
            elif a == ACT_MODE_EVENT:
                scores[a] = ev_val
            elif a == ACT_MODE_OPS_ONLY:
                scores[a] = 3.5
            elif a == ACT_MODE_OPS_EVENT_AFTER:
                if card.defcon_suicide_risk and state.defcon <= 2:
                    scores[a] = -50.0
                elif defcon3_after_trap:
                    scores[a] = -20.0
                else:
                    scores[a] = 2.0
            elif a == ACT_MODE_OPS_EVENT_FIRST:
                if card.defcon_suicide_risk and state.defcon <= 2:
                    scores[a] = -50.0
                elif defcon3_after_trap:
                    scores[a] = 3.0  # Drop DEFCON 3->2 FIRST so subsequent Ops never accidentally coup a BG!
                else:
                    scores[a] = 1.5

    elif dt == DecisionType.CHOOSE_OP_TYPE:
        need_milops = state.milops[player] < state.defcon
        cuban_ban = (player == Side.US and "cuban_missile_on_us" in state.effects) or (
            player == Side.USSR and "cuban_missile_on_ussr" in state.effects
        )
        coup_cands = legal_coup_targets(state, player)
        has_safe_coup = any(
            not (is_battleground(state, cid) and state.defcon <= 2 and not (player == Side.US and "nuclear_subs_us" in state.effects))
            for cid in coup_cands
        )
        for a in legal:
            if a == ACT_OP_COUP:
                scores[a] = -100.0 if (cuban_ban or not has_safe_coup) else (4.5 if need_milops else 1.5)
            elif a == ACT_OP_INFLUENCE:
                scores[a] = 4.0
            elif a == ACT_OP_REALIGN:
                scores[a] = 1.0

    elif dt == DecisionType.CHOOSE_COUP_TARGET:
        for a in legal:
            if is_country_action(a):
                cid = action_to_country_idx(a)
                bg = is_battleground(state, cid)
                if bg and state.defcon <= 2 and not (player == Side.US and "nuclear_subs_us" in state.effects):
                    scores[a] = -100.0
                else:
                    scores[a] = (4.0 if bg else 2.0) - 0.8 * COUNTRIES[cid].stability
            else:
                scores[a] = -5.0

    elif dt == DecisionType.CHOOSE_REALIGN_TARGET:
        for a in legal:
            if is_country_action(a):
                cid = action_to_country_idx(a)
                scores[a] = (3.5 if is_battleground(state, cid) else 1.5) + 0.5 * float(state.influence[opp, cid])
            else:
                scores[a] = -2.0

    elif dt == DecisionType.CARD_YES_NO:
        kind = dec.meta.get("kind")
        if kind == "wargames":
            my_vp = state.vp if player == Side.US else -state.vp
            scores[ACT_CHOICE_YES] = 10.0 if my_vp >= 7 else -10.0
            scores[ACT_CHOICE_NO] = 0.0
        elif kind == "cancel_cmc":
            scores[ACT_CHOICE_YES] = 20.0
            scores[ACT_CHOICE_NO] = -100.0
        elif kind == "warsaw_pact":
            us_ee_total = sum(
                int(state.influence[Side.US, c])
                for c in REGION_COUNTRIES[Region.EUROPE]
                if COUNTRIES[c].is_east_europe
            )
            scores[ACT_CHOICE_YES] = 4.0 if us_ee_total >= 4 else 1.0
            scores[ACT_CHOICE_NO] = 3.5
        elif kind == "south_african_unrest":
            sa = COUNTRY_BY_NAME["South Africa"]
            scores[ACT_CHOICE_YES] = 3.5 if state.influence[Side.US, sa] > 0 else 2.0
            scores[ACT_CHOICE_NO] = 3.0
        elif kind == "olympic_games":
            scores[ACT_CHOICE_YES] = 5.0 if state.defcon <= 2 else 1.0
            scores[ACT_CHOICE_NO] = -100.0 if state.defcon <= 2 else 0.0
        elif kind == "grain_sales":
            peek = dec.meta.get("peek_card")
            if peek is not None and CARDS[peek].side == Side.USSR and CARDS[peek].defcon_suicide_risk and state.defcon <= 2:
                scores[ACT_CHOICE_YES] = -100.0
                scores[ACT_CHOICE_NO] = 5.0
            else:
                scores[ACT_CHOICE_YES] = 2.0
                scores[ACT_CHOICE_NO] = 1.0
        elif kind == "coup_or_realign":
            # At DEFCON 2 (without Nuclear Subs), prefer Realignment (No) to avoid BG DEFCON suicide!
            safe_coup = state.defcon > 2 or (player == Side.US and "nuclear_subs_us" in state.effects)
            scores[ACT_CHOICE_YES] = 3.0 if safe_coup else -2.0
            scores[ACT_CHOICE_NO] = 1.0 if safe_coup else 4.0
        elif kind == "inf_or_realign_4":
            scores[ACT_CHOICE_YES] = 3.5
            scores[ACT_CHOICE_NO] = 1.5
        elif kind in ("indo_pak", "iran_iraq"):
            c_yes = COUNTRY_BY_NAME["Pakistan"] if kind == "indo_pak" else COUNTRY_BY_NAME["Iraq"]
            c_no = COUNTRY_BY_NAME["India"] if kind == "indo_pak" else COUNTRY_BY_NAME["Iran"]
            pen_yes = sum(1 for nb in ADJACENCY[c_yes] if get_country_controller(state, nb) == opp)
            pen_no = sum(1 for nb in ADJACENCY[c_no] if get_country_controller(state, nb) == opp)
            scores[ACT_CHOICE_YES] = float(state.influence[opp, c_yes]) - 1.5 * pen_yes
            scores[ACT_CHOICE_NO] = float(state.influence[opp, c_no]) - 1.5 * pen_no

    elif dt == DecisionType.CARD_SELECT_DEFCON:
        for a in legal:
            if is_defcon_action(a):
                lvl = action_to_defcon(a)
                scores[a] = -100.0 if lvl == 1 else (3.0 if lvl == 2 else 1.5)

    elif dt == DecisionType.CARD_SELECT_REGION:
        for a in legal:
            if is_region_action(a):
                reg = action_to_region(a)
                ussr_cnt = sum(1 for c in REGION_COUNTRIES[reg] if state.influence[Side.USSR, c] > 0)
                scores[a] = float(ussr_cnt) + (2.0 if reg in (Region.EUROPE, Region.ASIA) else 0.0)

    elif dt == DecisionType.CARD_SELECT_CARD:
        kind = dec.meta.get("kind")
        for a in legal:
            if a == ACT_CONFIRM_DONE:
                scores[a] = 2.0 if kind in ("ask_not", "tehran_discard", "star_wars", "space6_discard") else -1.0
            elif is_card_action(a):
                cidx = action_to_card_idx(a)
                card = CARDS[cidx]
                if kind in ("blockade", "latam_debt"):
                    scores[a] = 4.0 if card.side == opp else 2.0
                elif kind == "missile_envy_give":
                    scores[a] = 4.0 if card.side == player else (2.0 if card.side == Side.NEUTRAL else -3.0)
                elif kind == "space6_discard":
                    scores[a] = 5.0 if (card.side == opp and card.defcon_suicide_risk) else (3.5 if card.side == opp else -2.0)
                elif kind == "salt_retrieve":
                    scores[a] = 4.5 if card.side == player else (3.0 if card.side == Side.NEUTRAL else float(card.ops) * 0.5)
                elif kind == "star_wars":
                    # NEVER trigger USSR bomb events from discard!
                    scores[a] = (5.0 + 0.3 * card.ops) if card.side == Side.US else (3.0 if card.side == Side.NEUTRAL else -50.0)
                elif kind == "aldrich_ames":
                    scores[a] = 6.0 if card.is_scoring else float(card.ops)
                elif kind == "ask_not":
                    scores[a] = 4.0 if (card.side == opp and not card.is_scoring) else (2.5 if card.ops <= 1 and not card.is_scoring else -3.0)
                elif kind == "tehran_discard":
                    scores[a] = (3.5 + 0.5 * card.ops) if card.side == opp else -3.0
                else:
                    scores[a] = float(card.ops)

    vals = np.array([scores[a] for a in legal], dtype=np.float64)
    vals -= vals.max()
    probs = np.exp(vals)
    probs /= probs.sum()
    ranked = sorted(zip(legal, probs.tolist()), key=lambda x: x[1], reverse=True)
    return ranked[0][0], ranked[:5]




_SCORING_CARD_REGION: Dict[int, Region] = {
    1: Region.ASIA,
    2: Region.EUROPE,
    3: Region.MIDDLE_EAST,
    37: Region.CENTRAL_AMERICA,
    79: Region.AFRICA,
    81: Region.SOUTH_AMERICA,
}

_TOXIC_OPP_EVENTS = {
    7, 10, 17, 23, 28, 30, 33, 42, 44, 50, 56, 61, 67, 74, 87, 94, 96, 98, 100,
}

_KEY_BGS = {
    "West Germany", "Italy", "France", "Iran", "Thailand", "Pakistan",
    "Panama", "Mexico", "Nigeria", "Egypt", "Brazil", "Venezuela",
}


def heuristic_v2_action_scores(state: GameState) -> Tuple[int, List[Tuple[int, float]]]:
    """Expert rule-based Heuristic v2 (stronger benchmark & RL sparring partner; leaves v1 untouched!).

    Upgrades over v1:
      1. Lethal DEFCON-2 enemy-trap execution (coups BG when phasing_player != player for instant win!).
      2. USSR AR1 BG-coup DEFCON-2 locking & late-AR non-BG MilOps compliance.
      3. Precondition/unplayable-Headline guards (no wasted T1 NATO) & US Blockade 3-Op safety guard.
      4. Live region-scoring timing (delays Europe Control suicide / losing regions; cashes winning ones).
      5. Threat- & Domination-aware regional Influence placement + overprotection of key BGs.
      6. Smart UN Intervention reservation & toxic-opponent-event Space Race prioritization.
    """
    mask = get_legal_action_mask(state)
    legal = np.flatnonzero(mask).tolist()
    if len(legal) == 1:
        return legal[0], [(legal[0], 1.0)]

    dec = state.current_decision
    assert dec is not None
    dt = dec.decision_type
    player = dec.player
    opp = player.opponent()
    is_opp_phasing = state.phasing_player != player
    scores: Dict[int, float] = {a: 0.0 for a in legal}

    if dt == DecisionType.SETUP_INFLUENCE:
        if player == Side.USSR:
            targets = {"Poland": 4, "East Germany": 1, "Yugoslavia": 1}
        else:
            # Protect Iran (+2) against Turn-1 USSR wipe while holding WG +4 & Italy +3
            targets = {"West Germany": 4, "Italy": 3, "Iran": 2}
        for a in legal:
            if is_country_action(a):
                cid = action_to_country_idx(a)
                name = COUNTRIES[cid].name
                want = targets.get(name, 0)
                have = int(state.influence[player, cid])
                if name == "West Germany":
                    have -= 0
                elif name == "Iran":
                    have -= 1
                elif name == "East Germany":
                    have -= 3
                elif name == "Poland":
                    have -= 1
                scores[a] = 6.0 if have < want else 0.2
            else:
                scores[a] = -10.0

    elif dt == DecisionType.CHOOSE_HEADLINE:
        for a in legal:
            if not is_card_action(a):
                continue
            cidx = action_to_card_idx(a)
            card = CARDS[cidx]
            if not is_event_playable(state, player, cidx):
                scores[a] = -40.0
                continue
            s = float(card.ops)
            if card.is_scoring:
                reg = _SCORING_CARD_REGION.get(card.card_num)
                if reg is not None:
                    ev = evaluate_region(state, reg, apply_shuttle=True, for_scoring=True)
                    my_vp = ev["net_vp"] if player == Side.US else -ev["net_vp"]
                    opp_eu_ctrl = (reg == Region.EUROPE) and bool(
                        ev["ussr_europe_control"] if player == Side.US else ev["us_europe_control"]
                    )
                    s = -100.0 if opp_eu_ctrl else (5.0 + 0.6 * my_vp if my_vp >= 3 else -12.0)
                else:
                    s = -6.0
            elif card.side == player:
                ev_v = _event_value(state, player, cidx)
                s += 5.5 if ev_v >= 3.5 else 0.5
                if card.card_num in (103, 23, 30, 33, 7, 28, 44, 42, 74, 67, 25, 96, 87):
                    s += 2.5
            elif card.side == opp:
                s -= 14.0
            else:
                ev_v = _event_value(state, player, cidx)
                s += 4.0 if ev_v >= 4.2 else 0.5
                if card.card_num in (31, 57, 43, 34, 47):
                    s += 2.0
            if card.defcon_suicide_risk and state.defcon <= 2:
                s -= 80.0
            scores[a] = s

    elif dt == DecisionType.CHOOSE_AR_CARD:
        ars_left = max(1, state.max_ars_this_turn() - state.action_round + 1)
        scoring_in_hand = [c for c in state.hands[player] if CARDS[c].is_scoring]
        need_un_for_wwby = player == Side.US and "we_will_bury_you_pending" in state.effects
        has_d1_opp_card = state.defcon <= 2 and any(
            CARDS[c].side == opp and CARDS[c].defcon_suicide_risk for c in state.hands[player]
        )
        # Check if US has another 3+ Op card to survive Blockade
        wg_cid = COUNTRY_BY_NAME["West Germany"]
        us_holds_wg = player == Side.US and get_country_controller(state, wg_cid) == Side.US
        ussr_ar1_lock = (
            player == Side.USSR and state.defcon == 3 and state.action_round == 1
        )
        has_juicy_bg_coup = any(
            is_battleground(state, cid) and COUNTRIES[cid].stability <= 2
            for cid in legal_coup_targets(state, player)
        )

        for a in legal:
            if a == ACT_CONFIRM_DONE:
                is_opt_ar8 = (player == Side.US and state.us_played_ar8) or (player == Side.USSR and state.ussr_played_ar8)
                scores[a] = 5.0 if (is_opt_ar8 and has_d1_opp_card) else (2.0 if is_opt_ar8 else -10.0)
                continue
            if not is_card_action(a):
                continue
            cidx = action_to_card_idx(a)
            card = CARDS[cidx]
            ops = effective_card_ops(state, player, cidx)
            s = float(ops)

            if card.card_num == 32:  # UN Intervention
                if need_un_for_wwby:
                    s += 22.0
                elif has_d1_opp_card:
                    s += 20.0
                elif any(CARDS[c].side == opp and not CARDS[c].is_scoring and CARDS[c].ops >= 3 for c in state.hands[player]):
                    s += 4.0
                else:
                    s -= 4.0

            if card.is_scoring:
                must_score = len(scoring_in_hand) >= ars_left
                reg = _SCORING_CARD_REGION.get(card.card_num)
                if reg is not None:
                    ev = evaluate_region(state, reg, apply_shuttle=True, for_scoring=True)
                    my_vp = ev["net_vp"] if player == Side.US else -ev["net_vp"]
                    opp_eu_ctrl = (reg == Region.EUROPE) and bool(
                        ev["ussr_europe_control"] if player == Side.US else ev["us_europe_control"]
                    )
                    if must_score:
                        s += 25.0
                    elif opp_eu_ctrl:
                        s -= 80.0
                    elif my_vp >= 3:
                        s += 7.5 + 0.5 * my_vp
                    elif my_vp <= -2:
                        s -= 3.5
                    else:
                        s += 2.0
                else:
                    s += 25.0 if must_score else 3.0

            if card.card_num == 10 and us_holds_wg:  # US holding Blockade
                other_3op = any(
                    c != cidx and effective_card_ops(state, Side.US, c) >= 3
                    for c in state.hands[Side.US]
                )
                if not other_3op and not can_space_race(state, Side.US, cidx):
                    s -= 22.0

            if card.defcon_suicide_risk and state.defcon <= 2:
                if card.side == opp:
                    s += 5.5 if can_space_race(state, player, cidx) else -45.0
                elif card.card_num in (4, 50, 89, 91, 96):
                    s -= 5.0

            if ussr_ar1_lock and has_juicy_bg_coup and not card.is_scoring and card.side != opp and ops >= 3:
                s += 5.0  # Prioritize strong AR1 BG coup to lock DEFCON 3->2!

            if card.side == player:
                s += 2.2
            if cidx == CHINA_CARD_IDX:
                s -= 1.8
            scores[a] = s

    elif dt == DecisionType.CHOOSE_PLAY_MODE:
        cidx = dec.card_idx
        assert cidx is not None
        card = CARDS[cidx]
        ev_val = _event_value(state, player, cidx) if is_event_playable(state, player, cidx) else -20.0
        defcon3_after_trap = card.side == opp and card.card_num in (4, 50, 89) and state.defcon == 3
        toxic_opp = card.side == opp and (card.card_num in _TOXIC_OPP_EVENTS or card.defcon_suicide_risk)
        ussr_ar1_lock = (
            player == Side.USSR and state.defcon == 3 and state.action_round == 1
            and effective_card_ops(state, player, cidx) >= 3
        )
        for a in legal:
            if a == ACT_MODE_SPACE_RACE:
                if card.side == opp and card.defcon_suicide_risk and state.defcon <= 2:
                    scores[a] = 30.0
                elif toxic_opp:
                    scores[a] = 12.0
                elif card.side == opp and card.ops >= 2:
                    scores[a] = 5.5
                else:
                    scores[a] = -3.0
            elif a == ACT_MODE_EVENT:
                scores[a] = ev_val - (3.0 if ussr_ar1_lock and card.card_num not in (30, 33) else 0.0)
            elif a == ACT_MODE_OPS_ONLY:
                scores[a] = 6.0 if ussr_ar1_lock else 3.8
            elif a == ACT_MODE_OPS_EVENT_AFTER:
                if card.defcon_suicide_risk and state.defcon <= 2:
                    scores[a] = -80.0
                elif defcon3_after_trap:
                    scores[a] = -35.0
                else:
                    scores[a] = 2.0
            elif a == ACT_MODE_OPS_EVENT_FIRST:
                if card.defcon_suicide_risk and state.defcon <= 2:
                    scores[a] = -80.0
                elif defcon3_after_trap:
                    scores[a] = 5.5  # Drop DEFCON 3->2 FIRST so Ops can safely take non-BG or inf!
                else:
                    scores[a] = 1.8

    elif dt == DecisionType.CHOOSE_OP_TYPE:
        ars_left = max(1, state.max_ars_this_turn() - state.action_round + 1)
        need_milops = state.milops[player] < state.defcon
        cuban_ban = (player == Side.US and "cuban_missile_on_us" in state.effects) or (
            player == Side.USSR and "cuban_missile_on_ussr" in state.effects
        )
        coup_cands = legal_coup_targets(state, player, excluded_countries=dec.meta.get("excluded_countries"))
        nuc_subs = player == Side.US and "nuclear_subs_us" in state.effects

        # LETHAL DEFCON-2 TRAP: if opponent is phasing player (CIA Created / Lone Gunman / etc.), BG coup WINS!
        has_lethal_trap = (
            is_opp_phasing
            and state.defcon <= 2
            and not nuc_subs
            and any(is_battleground(state, cid) for cid in coup_cands)
        )
        has_safe_coup = any(
            not (is_battleground(state, cid) and state.defcon <= 2 and not nuc_subs)
            for cid in coup_cands
        )
        has_good_bg_coup = (
            (state.defcon >= 3 or nuc_subs)
            and any(is_battleground(state, cid) and COUNTRIES[cid].stability <= 2 for cid in coup_cands)
        )
        ussr_ar1_lock = player == Side.USSR and state.defcon == 3 and state.action_round == 1 and has_good_bg_coup

        for a in legal:
            if a == ACT_OP_COUP:
                if has_lethal_trap and not cuban_ban:
                    scores[a] = 1000.0
                elif cuban_ban or not has_safe_coup:
                    scores[a] = -100.0
                elif ussr_ar1_lock:
                    scores[a] = 10.5
                elif need_milops and (ars_left <= 2 or state.defcon == 3):
                    scores[a] = 8.5
                elif need_milops:
                    scores[a] = 5.5
                elif has_good_bg_coup and dec.ops_remaining >= 3:
                    scores[a] = 5.0
                else:
                    scores[a] = 1.5
            elif a == ACT_OP_INFLUENCE:
                scores[a] = 4.2
            elif a == ACT_OP_REALIGN:
                scores[a] = 1.2

    elif dt == DecisionType.CHOOSE_COUP_TARGET:
        nuc_subs = player == Side.US and "nuclear_subs_us" in state.effects
        ops = max(1, dec.ops_remaining)
        for a in legal:
            if is_country_action(a):
                cid = action_to_country_idx(a)
                bg = is_battleground(state, cid)
                stab = COUNTRIES[cid].stability
                if bg and state.defcon <= 2 and not nuc_subs:
                    scores[a] = 1000.0 if is_opp_phasing else -100.0
                else:
                    opp_inf = float(state.influence[opp, cid])
                    # Prefer high-probability BG swings (stab 1-2 with opponent control)
                    ctrl_bonus = 2.5 if get_country_controller(state, cid) == opp else 0.5
                    odds_bonus = 2.5 if (ops + 3.5 >= 2 * stab) else -1.5
                    scores[a] = (6.5 if bg else 1.5) + ctrl_bonus + odds_bonus + 0.3 * min(opp_inf, 4.0) - 1.3 * stab
            else:
                scores[a] = -10.0

    elif dt == DecisionType.PLACE_INFLUENCE:
        # Threat- & region-scoring-aware influence placement
        reg_eval = {r: evaluate_region(state, r, apply_shuttle=True, for_scoring=True) for r in Region}
        for a in legal:
            if a == ACT_CONFIRM_DONE:
                scores[a] = -5.0
                continue
            if not is_country_action(a):
                continue
            cid = action_to_country_idx(a)
            c = COUNTRIES[cid]
            ctrl = get_country_controller(state, cid)
            bg = is_battleground(state, cid)
            my_inf = int(state.influence[player, cid])
            opp_inf = int(state.influence[opp, cid])
            margin_after = (my_inf + 1) - opp_inf - c.stability
            cost = 2 if ctrl == opp else 1

            s = 1.0 + (4.5 if bg else 0.0) - 0.8 * (cost - 1)
            if margin_after == 0:
                # Exact control completion!
                s += 5.5 if bg else 2.2
            elif ctrl == opp and (opp_inf - (my_inf + 1)) < c.stability:
                # Immediately breaks opponent control!
                s += 5.5 if bg else 2.0
            elif ctrl == player:
                if margin_after == 1 and bg and c.name in _KEY_BGS:
                    s += 1.6  # Valuable overprotection of key BG
                elif margin_after >= 2:
                    s -= 3.8  # Avoid wasting Ops overstuffing safe countries

            # Regional urgency multiplier (defend against Europe Control / break opp Domination)
            reg = c.region
            ev = reg_eval[reg]
            opp_tier = ev["ussr_tier"] if player == Side.US else ev["us_tier"]
            my_tier = ev["us_tier"] if player == Side.US else ev["ussr_tier"]
            if bg:
                if reg == Region.EUROPE and opp_tier >= 2:
                    s += 4.5
                elif opp_tier >= 2:
                    s += 2.8
                elif my_tier == 1:
                    s += 1.4
            if reg == Region.SOUTH_AMERICA and state.turn >= 4 and bg and ctrl != player:
                s += 1.8
            scores[a] = s

    else:
        # Delegate remaining card-specific sub-decisions cleanly to v1
        return heuristic_action_scores(state)

    vals = np.array([scores[a] for a in legal], dtype=np.float64)
    vals -= vals.max()
    probs = np.exp(vals)
    probs /= probs.sum()
    ranked = sorted(zip(legal, probs.tolist()), key=lambda x: x[1], reverse=True)
    return ranked[0][0], ranked[:5]



# ======================================================================================
# GRANDMASTER MULTI-STYLE BOT ROSTER (4 Strong Training Styles + 1 Strictly Held-Out GM)
# ======================================================================================

@dataclass(frozen=True)
class StyleProfile:
    key: str
    label: str
    is_heldout: bool
    ussr_setup: Dict[str, int]
    us_we_setup: Dict[str, int]
    us_handicap_setup: Dict[str, int]
    coup_bias: float = 0.0
    realign_bias: float = 0.0
    space_bias: float = 0.0
    bridge_bias: float = 0.0
    overprotect_bias: float = 0.0
    scoring_patience: float = 0.0
    event_bias: float = 0.0
    china_hold_bias: float = 0.0
    defcon_trap_bias: float = 0.0
    engine_v4: bool = False
    sankt_eff_bias: float = 0.0
    se_asia_bias: float = 0.0
    ar_crisis_bias: float = 0.0
    region_weights: Dict[Region, float] = field(default_factory=dict)


_DEFAULT_REG_W: Dict[Region, float] = {
    Region.EUROPE: 1.40,
    Region.ASIA: 1.18,
    Region.MIDDLE_EAST: 1.08,
    Region.AFRICA: 0.95,
    Region.CENTRAL_AMERICA: 0.95,
    Region.SOUTH_AMERICA: 0.95,
}

STYLE_PROFILES: Dict[str, StyleProfile] = {
    # ----------------------------------------------------------------------------------
    # V4 GRANDMASTER ROSTER (5 Diverse Upgraded Training Styles + #1 Strictly Held-Out Boss)
    # Multi-Pip VP/Op Planner + SE Asia/Thailand + AR6/7 Crisis + Dynamic Op-vs-Event Pricing
    # ----------------------------------------------------------------------------------
    "style_aggro": StyleProfile(
        key="style_aggro",
        label="Blitz Tempo & Balanced Pressure (Train Style v4)",
        is_heldout=False,
        ussr_setup={"Poland": 4, "East Germany": 3, "Yugoslavia": 2},
        us_we_setup={"West Germany": 4, "Italy": 2, "France": 1},
        us_handicap_setup={"Iran": 3, "Italy": 3},
        coup_bias=1.1,
        realign_bias=0.6,
        space_bias=0.4,
        bridge_bias=1.0,
        overprotect_bias=-1.2,
        scoring_patience=0.2,
        event_bias=-0.1,
        china_hold_bias=1.2,
        defcon_trap_bias=2.6,
        engine_v4=True,
        sankt_eff_bias=2.1,
        se_asia_bias=2.2,
        ar_crisis_bias=2.2,
        region_weights={
            Region.EUROPE: 1.38, Region.ASIA: 1.36, Region.MIDDLE_EAST: 1.18,
            Region.AFRICA: 1.04, Region.CENTRAL_AMERICA: 1.10, Region.SOUTH_AMERICA: 1.05,
        },
    ),
    "style_control": StyleProfile(
        key="style_control",
        label="Fortress & Regional Control Grinder (Train Style v4)",
        is_heldout=False,
        ussr_setup={"Poland": 4, "East Germany": 4, "Romania": 1},
        us_we_setup={"West Germany": 4, "Italy": 2, "France": 1},
        us_handicap_setup={"Italy": 3, "Iran": 2, "France": 2},
        coup_bias=-0.5,
        realign_bias=0.2,
        space_bias=0.4,
        bridge_bias=0.7,
        overprotect_bias=0.6,
        scoring_patience=1.6,
        event_bias=-0.1,
        china_hold_bias=1.8,
        defcon_trap_bias=0.6,
        engine_v4=True,
        sankt_eff_bias=1.5,
        se_asia_bias=1.9,
        ar_crisis_bias=1.0,
        region_weights={
            Region.EUROPE: 1.60, Region.ASIA: 1.42, Region.MIDDLE_EAST: 1.08,
            Region.AFRICA: 0.94, Region.CENTRAL_AMERICA: 0.94, Region.SOUTH_AMERICA: 0.96,
        },
    ),
    "style_realign": StyleProfile(
        key="style_realign",
        label="Ken Watson Realign & 3rd-World Swing (Train Style v4)",
        is_heldout=False,
        ussr_setup={"Poland": 4, "East Germany": 3, "Yugoslavia": 2},
        us_we_setup={"West Germany": 4, "Italy": 2, "France": 1},
        us_handicap_setup={"Iran": 2, "Panama": 2, "Italy": 3},
        coup_bias=0.1,
        realign_bias=1.6,
        space_bias=0.1,
        bridge_bias=1.8,
        overprotect_bias=-1.1,
        scoring_patience=0.5,
        event_bias=-0.2,
        china_hold_bias=1.0,
        defcon_trap_bias=0.8,
        engine_v4=True,
        sankt_eff_bias=1.9,
        se_asia_bias=1.9,
        ar_crisis_bias=1.4,
        region_weights={
            Region.EUROPE: 1.30, Region.ASIA: 1.30, Region.MIDDLE_EAST: 1.12,
            Region.AFRICA: 1.22, Region.CENTRAL_AMERICA: 1.20, Region.SOUTH_AMERICA: 1.26,
        },
    ),
    "style_defcon": StyleProfile(
        key="style_defcon",
        label="DEFCON Ninja & Trap Master (Train Style v4)",
        is_heldout=False,
        ussr_setup={"Poland": 4, "East Germany": 3, "Yugoslavia": 2},
        us_we_setup={"West Germany": 4, "Italy": 2, "France": 1},
        us_handicap_setup={"Iran": 2, "Panama": 2, "Italy": 3},
        coup_bias=0.6,
        realign_bias=0.5,
        space_bias=0.7,
        bridge_bias=0.9,
        overprotect_bias=-0.9,
        scoring_patience=0.5,
        event_bias=0.1,
        china_hold_bias=1.4,
        defcon_trap_bias=3.0,
        engine_v4=True,
        sankt_eff_bias=1.8,
        se_asia_bias=1.9,
        ar_crisis_bias=1.3,
        region_weights={
            Region.EUROPE: 1.38, Region.ASIA: 1.32, Region.MIDDLE_EAST: 1.10,
            Region.AFRICA: 1.00, Region.CENTRAL_AMERICA: 1.02, Region.SOUTH_AMERICA: 1.02,
        },
    ),
    "style_sankt": StyleProfile(
        key="style_sankt",
        label="Sankt Ops-Efficiency & Thailand Pivot (Train Style v4)",
        is_heldout=False,
        ussr_setup={"Poland": 3, "East Germany": 4, "Yugoslavia": 2},
        us_we_setup={"West Germany": 4, "Italy": 2, "France": 1},
        us_handicap_setup={"Iran": 3, "Italy": 3},
        coup_bias=-0.6,
        realign_bias=0.3,
        space_bias=0.2,
        bridge_bias=1.0,
        overprotect_bias=-1.6,
        scoring_patience=0.8,
        event_bias=-0.3,
        china_hold_bias=1.6,
        defcon_trap_bias=0.4,
        engine_v4=True,
        sankt_eff_bias=2.5,
        se_asia_bias=2.5,
        ar_crisis_bias=1.3,
        region_weights={
            Region.EUROPE: 1.38, Region.ASIA: 1.38, Region.MIDDLE_EAST: 1.10,
            Region.AFRICA: 1.02, Region.CENTRAL_AMERICA: 1.02, Region.SOUTH_AMERICA: 1.04,
        },
    ),
    "style_space": StyleProfile(
        key="style_space",
        label="Space & Card Economy (Retired Legacy)",
        is_heldout=False,
        ussr_setup={"Poland": 4, "East Germany": 3, "Yugoslavia": 1, "Finland": 1},
        us_we_setup={"West Germany": 4, "Italy": 2, "France": 1},
        us_handicap_setup={"Iran": 3, "Italy": 3},
        coup_bias=-0.5,
        realign_bias=0.5,
        space_bias=4.6,
        bridge_bias=0.4,
        overprotect_bias=0.5,
        scoring_patience=1.2,
        event_bias=1.4,
        china_hold_bias=2.4,
        region_weights={
            Region.EUROPE: 1.35, Region.ASIA: 1.25, Region.MIDDLE_EAST: 1.10,
            Region.AFRICA: 1.05, Region.CENTRAL_AMERICA: 1.05, Region.SOUTH_AMERICA: 1.10,
        },
    ),
    "heldout_gm": StyleProfile(
        key="heldout_gm",
        label="Held-Out Apex Tempo & AR7 Grandmaster (Unseen Eval v4)",
        is_heldout=True,
        ussr_setup={"Poland": 4, "East Germany": 4, "Yugoslavia": 1},
        us_we_setup={"West Germany": 4, "Italy": 2, "France": 1},
        us_handicap_setup={"Iran": 3, "Italy": 3},
        coup_bias=1.5,
        realign_bias=-0.1,
        space_bias=-0.4,
        bridge_bias=0.9,
        overprotect_bias=-1.1,
        scoring_patience=-0.6,
        event_bias=-0.2,
        china_hold_bias=0.2,
        defcon_trap_bias=1.0,
        engine_v4=True,
        sankt_eff_bias=1.8,
        se_asia_bias=2.0,
        ar_crisis_bias=2.4,
        region_weights={
            Region.EUROPE: 1.32, Region.ASIA: 1.35, Region.MIDDLE_EAST: 1.28,
            Region.AFRICA: 1.04, Region.CENTRAL_AMERICA: 1.14, Region.SOUTH_AMERICA: 1.04,
        },
    ),
}

TRAIN_STYLE_BOTS: Tuple[str, ...] = (
    "style_aggro",
    "style_control",
    "style_realign",
    "style_defcon",
    "style_sankt",
)
HELDOUT_STYLE_BOT: str = "heldout_gm"
ALL_STYLE_BOTS: Tuple[str, ...] = TRAIN_STYLE_BOTS + (HELDOUT_STYLE_BOT,)

_DEFCON_DROP_CARD_NUMS = {4, 50, 89, 91, 96, 40}  # Duck&Cover, WWBY, KAL-007, Ortega, TearDown, CMC
_HEADLINE_DEFCON_DROP_NUMS = {4, 50, 89, 40}      # Unconditional headline DEFCON -1 cards
_OPP_REMOVAL_EVENTS = {7, 28, 29, 56, 74, 99}     # SocGov, Suez, EE Unrest, Muslim Rev, VoA, Pershing II
_HIGH_PRIORITY_HOLD_OPP = {
    26, 62, 67, 50, 4, 89, 10, 30, 33, 74, 100, 98, 56, 42, 44, 7, 28, 17, 23, 87, 94, 96,
}
_SALT_PRIORITY_CARDS = {100, 74, 30, 33, 57, 47, 31, 36, 67, 23, 42, 44, 98, 87, 94, 32, 103}

# Region -> scoring card index (0-based into CARDS)
_REGION_TO_SCORING_IDX: Dict[Region, int] = {
    Region.ASIA: 0,             # #1 Asia Scoring
    Region.EUROPE: 1,           # #2 Europe Scoring
    Region.MIDDLE_EAST: 2,      # #3 Middle East Scoring
    Region.CENTRAL_AMERICA: 36, # #37 Central America Scoring
    Region.AFRICA: 78,          # #79 Africa Scoring
    Region.SOUTH_AMERICA: 80,   # #81 South America Scoring
}
_REGION_BASE_WEIGHT: Dict[Region, float] = {
    Region.EUROPE: 1.40,
    Region.ASIA: 1.18,
    Region.MIDDLE_EAST: 1.08,
    Region.AFRICA: 0.95,
    Region.CENTRAL_AMERICA: 0.95,
    Region.SOUTH_AMERICA: 0.95,
}
_TIER_VP: Dict[Region, Tuple[int, int, int, int]] = {
    # (none, presence, domination, control)
    Region.EUROPE: (0, 3, 7, 40),
    Region.ASIA: (0, 3, 7, 9),
    Region.MIDDLE_EAST: (0, 3, 5, 7),
    Region.CENTRAL_AMERICA: (0, 1, 3, 5),
    Region.AFRICA: (0, 1, 4, 6),
    Region.SOUTH_AMERICA: (0, 2, 5, 6),
}


def _v3_region_urgency(state: GameState, player: Side, profile: StyleProfile) -> Dict[Region, float]:
    """Deck-tracked scoring urgency per region scaled by `profile.region_weights`."""
    urg: Dict[Region, float] = {}
    my_hand = set(state.hands[player])
    disc = set(state.discard_pile)
    rem = set(state.removed_pile)
    not_added = set(state.not_yet_added)
    rw = profile.region_weights or _REGION_BASE_WEIGHT
    for reg, s_idx in _REGION_TO_SCORING_IDX.items():
        base = rw.get(reg, _REGION_BASE_WEIGHT[reg])
        if state.turn >= 9:
            urg[reg] = base * (2.4 if s_idx in my_hand else 1.85)
        elif s_idx in my_hand:
            urg[reg] = base * 2.6
        elif s_idx in not_added:
            urg[reg] = base * (0.55 if state.turn <= 2 else 1.10)
        elif s_idx in disc or s_idx in rem:
            if profile.engine_v4 and len(state.draw_pile) > 12:
                urg[reg] = base * 0.38  # Safely in discard until next reshuffle — spend Ops elsewhere!
            else:
                urg[reg] = base * (1.15 if len(state.draw_pile) <= 10 else 0.65)
        else:
            urg[reg] = base * 1.65
    return urg


_SE_ASIA_SCORING_IDX: int = _CARD_IDX_BY_NUM_H.get(38, 37) if "_CARD_IDX_BY_NUM_H" in globals() else 37
_THAILAND_CID: int = COUNTRY_BY_NAME["Thailand"]
_SE_ASIA_SET = frozenset(SE_ASIA_COUNTRIES)


def _v3_realign_edge(state: GameState, player: Side, cid: int) -> int:
    """Exact net realignment die-roll modifier (my_mod - opp_mod) matching engine/rules.py."""
    c = COUNTRIES[cid]
    opp = player.opponent()
    my_mod = 0
    opp_mod = 0
    if state.influence[player, cid] > state.influence[opp, cid]:
        my_mod += 1
    elif state.influence[opp, cid] > state.influence[player, cid]:
        opp_mod += 1
    if (player == Side.US and c.adj_us) or (player == Side.USSR and c.adj_ussr):
        my_mod += 1
    if (opp == Side.US and c.adj_us) or (opp == Side.USSR and c.adj_ussr):
        opp_mod += 1
    for nb in ADJACENCY[cid]:
        nc = get_country_controller(state, nb)
        if nc == player:
            my_mod += 1
        elif nc == opp:
            opp_mod += 1
    if "iran_contra_us" in state.effects:
        if player == Side.US:
            my_mod -= 1
        else:
            opp_mod -= 1
    return my_mod - opp_mod


def _v3_expected_coup_removed(state: GameState, player: Side, cid: int, ops: int) -> float:
    """Exact analytical expected influence swing (E[max(0, d6 + ops + mod - 2*stab)]) for couping `cid`."""
    c = COUNTRIES[cid]
    mod = 0
    if "salt_coup_minus_1" in state.effects:
        mod -= 1
    if c.region in (Region.CENTRAL_AMERICA, Region.SOUTH_AMERICA):
        if "latam_death_squads_us" in state.effects:
            mod += 1 if player == Side.US else -1
        elif "latam_death_squads_ussr" in state.effects:
            mod += 1 if player == Side.USSR else -1
    if player == Side.US and "iran_contra_us" in state.effects:
        mod -= 1
    thresh = 2 * c.stability
    tot = 0.0
    for d in range(1, 7):
        tot += max(0, d + ops + mod - thresh)
    return tot / 6.0


_US_HUNT_DEFCON_BOMBS = {26, 4, 89, 67, 96}   # Cards lethal to USSR at DEFCON 2 (CIA, D&C, KAL, Grain, TearDown)
_USSR_HUNT_DEFCON_BOMBS = {62, 50, 91}        # Cards lethal to US at DEFCON 2 (Lone Gunman, WWBY, Ortega)
_CARD_IDX_BY_NUM_H = {c.card_num: i for i, c in enumerate(CARDS)}


def _v3_unseen_opp_defcon_bombs(state: GameState, player: Side) -> int:
    """Strictly legal imperfect-information count of opponent-lethal DEFCON-2 bombs still unseen in deck/opp hand."""
    seen = (
        set(state.hands[player])
        | set(state.discard_pile)
        | set(state.removed_pile)
        | set(state.not_yet_added)
        | set(state.resolving_cards)
    )
    my_hl = state.pending_headline[player]
    if my_hl is not None:
        seen.add(my_hl)
    targets = _US_HUNT_DEFCON_BOMBS if player == Side.US else _USSR_HUNT_DEFCON_BOMBS
    return sum(1 for num in targets if _CARD_IDX_BY_NUM_H.get(num, -1) not in seen)


def _v3_is_fatal_opp_defcon2_card(state: GameState, player: Side, cidx: int) -> bool:
    """Return True if playing `cidx` as Ops/Event while DEFCON <= 2 can cause an instant DEFCON-1 loss."""
    card = CARDS[cidx]
    opp = player.opponent()
    if card.side == opp and card.defcon_suicide_risk:
        # CIA Created (USSR), Lone Gunman (US), Duck & Cover (USSR), WWBY (US), KAL-007 (USSR), Grain Sales (USSR)
        return True
    if card.card_num in (20, 45, 46, 40) and state.defcon <= 2 and card.side == opp:
        return True
    return False


def _v3_best_hold_card(state: GameState, player: Side) -> int | None:
    """Select the single best non-scoring card to HOLD unplayed in hand into next turn (if hand allows holding)."""
    ars_left = max(1, state.max_ars_this_turn() - state.action_round + 1)
    hand = [c for c in state.hands[player] if not CARDS[c].is_scoring]
    # Can only hold a card if total playable cards in hand > remaining ARs
    if len(state.hands[player]) <= ars_left or not hand:
        return None
    opp = player.opponent()
    wg_cid = COUNTRY_BY_NAME["West Germany"]
    us_holds_wg = player == Side.US and get_country_controller(state, wg_cid) == Side.US

    best_c = None
    best_sc = -1e9
    for cidx in hand:
        card = CARDS[cidx]
        sc = 0.0
        if card.side == opp:
            if _v3_is_fatal_opp_defcon2_card(state, player, cidx) and state.defcon <= 2:
                # Top priority to hold if we can't space it!
                sc += 35.0 if not can_space_race(state, player, cidx) else 12.0
            elif card.card_num == 10 and us_holds_wg:
                other_3op = any(c != cidx and effective_card_ops(state, Side.US, c) >= 3 for c in state.hands[Side.US])
                sc += 30.0 if not other_3op else 8.0
            elif card.card_num in _HIGH_PRIORITY_HOLD_OPP:
                sc += 16.0 if not can_space_race(state, player, cidx) else 7.0
            else:
                sc += 5.0
        elif card.card_num == 103 and player == Side.US:
            sc += 14.0  # Defectors is golden as a next-turn US Headline!
        elif card.card_num == 32:
            sc += 11.0  # Keep UN Intervention for future DEFCON emergencies
        elif card.card_num == 100:
            my_vp = state.vp if player == Side.US else -state.vp
            sc += 10.0 if my_vp < 7 else -100.0
        if sc > best_sc:
            best_sc = sc
            best_c = cidx
    return best_c if best_sc >= 8.0 else None


def _v3_tier_for(my_c: int, opp_c: int, my_bg: int, opp_bg: int, total_bg: int) -> int:
    if my_c <= 0:
        return 0
    if my_bg >= total_bg and my_c > opp_c:
        return 3
    if my_bg > opp_bg and my_c > opp_c and my_c > my_bg:
        return 2
    return 1


def _v3_influence_marginal_value(
    state: GameState,
    player: Side,
    cid: int,
    ops_rem: int,
    reg_eval: Dict[Region, dict],
    reg_urg: Dict[Region, float],
    profile: StyleProfile,
) -> float:
    """Exact 1-step region-scoring tier delta + bridge/access + overprotection value for placing 1 inf in `cid`."""
    c = COUNTRIES[cid]
    opp = player.opponent()
    ctrl = get_country_controller(state, cid)
    bg = is_battleground(state, cid)
    my_inf = int(state.influence[player, cid])
    opp_inf = int(state.influence[opp, cid])
    cost = 2 if ctrl == opp else 1
    margin_after = (my_inf + 1) - opp_inf - c.stability

    reg = c.region
    ev = reg_eval[reg]
    urg = reg_urg[reg]
    tvp = _TIER_VP[reg]

    my_c = ev["us_countries"] if player == Side.US else ev["ussr_countries"]
    opp_c = ev["ussr_countries"] if player == Side.US else ev["us_countries"]
    my_bg = ev["us_bg"] if player == Side.US else ev["ussr_bg"]
    opp_bg = ev["ussr_bg"] if player == Side.US else ev["us_bg"]
    tot_bg = ev["total_bg"]

    cur_my_t = _v3_tier_for(my_c, opp_c, my_bg, opp_bg, tot_bg)
    cur_opp_t = _v3_tier_for(opp_c, my_c, opp_bg, my_bg, tot_bg)
    cur_score = tvp[cur_my_t] - tvp[cur_opp_t] + (my_bg - opp_bg)

    # 1. Exact VP jump if this placement immediately gains control or breaks enemy control!
    vp_gain = 0.0
    if ctrl != player and margin_after == 0:
        n_my_c = my_c + 1
        n_my_bg = my_bg + (1 if bg else 0)
        new_my_t = _v3_tier_for(n_my_c, opp_c, n_my_bg, opp_bg, tot_bg)
        new_opp_t = _v3_tier_for(opp_c, n_my_c, opp_bg, n_my_bg, tot_bg)
        new_score = tvp[new_my_t] - tvp[new_opp_t] + (n_my_bg - opp_bg)
        adj_opp_sup = 1.0 if ((player == Side.US and c.adj_ussr) or (player == Side.USSR and c.adj_us)) else 0.0
        vp_gain = float(new_score - cur_score) + adj_opp_sup
    elif ctrl == opp and (opp_inf - (my_inf + 1)) < c.stability:
        # Immediately breaks opponent control!
        n_opp_c = opp_c - 1
        n_opp_bg = opp_bg - (1 if bg else 0)
        new_my_t = _v3_tier_for(my_c, n_opp_c, my_bg, n_opp_bg, tot_bg)
        new_opp_t = _v3_tier_for(n_opp_c, my_c, n_opp_bg, my_bg, tot_bg)
        new_score = tvp[new_my_t] - tvp[new_opp_t] + (my_bg - n_opp_bg)
        adj_my_sup = 1.0 if ((opp == Side.US and c.adj_ussr) or (opp == Side.USSR and c.adj_us)) else 0.0
        vp_gain = float(new_score - cur_score) + adj_my_sup
    elif ctrl != player and margin_after == -1 and ops_rem >= cost + 1:
        # One step away from taking control & we still have Ops left to finish it!
        n_my_c = my_c + 1
        n_my_bg = my_bg + (1 if bg else 0)
        new_my_t = _v3_tier_for(n_my_c, opp_c, n_my_bg, opp_bg, tot_bg)
        new_opp_t = _v3_tier_for(opp_c, n_my_c, opp_bg, n_my_bg, tot_bg)
        new_score = tvp[new_my_t] - tvp[new_opp_t] + (n_my_bg - opp_bg)
        vp_gain = 0.62 * float(new_score - cur_score)
    elif ctrl == opp and (opp_inf - (my_inf + 2)) < c.stability and ops_rem >= 4:
        # Breaking a 2-margin enemy control when we have 4 Ops
        n_opp_c = opp_c - 1
        n_opp_bg = opp_bg - (1 if bg else 0)
        new_my_t = _v3_tier_for(my_c, n_opp_c, my_bg, n_opp_bg, tot_bg)
        new_opp_t = _v3_tier_for(n_opp_c, my_c, n_opp_bg, my_bg, tot_bg)
        new_score = tvp[new_my_t] - tvp[new_opp_t] + (my_bg - n_opp_bg)
        vp_gain = 0.45 * float(new_score - cur_score)

    score = (vp_gain * urg) / float(cost)
    # Intrinsic BG / foothold base value
    if bg and ctrl != player:
        score += (3.8 * urg) / float(cost)
    elif not bg and ctrl == Side.NEUTRAL and margin_after == 0 and my_bg > opp_bg and my_c <= opp_c:
        # Crucial cheap non-BG to unlock Domination!
        score += 4.5 * urg

    # 2. Strategic Bridge / Access Bonus: placing first inf in a stepping stone next to an inaccessible BG!
    if my_inf == 0:
        bridge_val = 0.0
        for nb in ADJACENCY[cid]:
            if is_battleground(state, nb) and state.influence[player, nb] == 0:
                has_other_acc = any(
                    state.influence[player, nb2] > 0 for nb2 in ADJACENCY[nb] if nb2 != cid
                )
                if not has_other_acc:
                    nb_ctrl = get_country_controller(state, nb)
                    bridge_val += (4.2 if nb_ctrl != opp else 2.2) * reg_urg[COUNTRIES[nb].region]
        score += (min(bridge_val, 8.5) * max(0.3, 1.0 + 0.35 * profile.bridge_bias)) / float(cost)

    # 3. Overprotection of contested/key BGs vs strong penalty for overstuffing safe countries
    if ctrl == player:
        opp_adjacent = any(state.influence[opp, nb] > 0 for nb in ADJACENCY[cid])
        op_scale = max(0.2, 1.0 + 0.45 * profile.overprotect_bias)
        if margin_after == 1 and bg and (c.name in _KEY_BGS or opp_inf > 0 or opp_adjacent):
            score += 1.8 * op_scale * urg
        elif margin_after == 2 and bg and c.name in ("Italy", "West Germany", "France", "Iran", "Thailand") and state.turn <= 5:
            score += 0.3 * op_scale
        elif margin_after >= 2:
            score -= 5.5

    # 4. Small bonus for cheap 1-stab footholds when building into empty Mid/Late-War regions
    if ctrl == Side.NEUTRAL and my_inf == 0 and c.stability <= 2 and reg in (Region.SOUTH_AMERICA, Region.AFRICA, Region.CENTRAL_AMERICA) and state.turn >= 3:
        score += 0.8

    return score


_V4_ELITE_EVENTS: Dict[int, float] = {
    30: 8.8,   # Decolonization (4 free 1-inf placements across Asia/Africa!)
    33: 9.0,   # De-Stalinization (reallocate 4 inf anywhere!)
    74: 9.2,   # Voice of America (wipe 4 USSR non-EU inf!)
    57: 8.4,   # ABM Treaty (raise DEFCON + free 4-Op coup anywhere!)
    67: 8.2,   # Grain Sales (steal card + peek/trap!)
    36: 7.4,   # Brush War (flip key 1-2 stab BG at DEFCON 2 + 3 MilOps!)
    47: 7.8,   # Junta (2 inf + free coup/realign!)
    31: 7.6,   # Red Scare / Purge (-1 Ops all turn!)
    23: 7.4,   # Marshall Plan (7 WE inf + enables NATO!)
    7: 7.2,    # Socialist Governments (-3 US WE inf!)
    28: 7.2,   # Suez Crisis (-4 US inf!)
    8: 6.4,    # Fidel (Cuba control!)
    25: 6.8,   # Containment (+1 Ops all turn!)
    51: 6.8,   # Brezhnev Doctrine (+1 Ops all turn!)
    96: 8.6,   # Tear Down This Wall (3 EG + free coup/realign!)
    98: 8.2,   # Aldrich Ames (reveal + strip US hand!)
    56: 7.6,   # Muslim Revolution (wipe 2 ME countries!)
    99: 7.0,   # Pershing II (+1 VP & -3 USSR WE!)
    70: 6.4,   # OAS Founded (2 CA/SA inf!)
    63: 6.6,   # Colonial Rear Guards (4 Asia/Africa inf!)
    66: 6.8,   # Puppet Governments (3 empty inf anywhere!)
    75: 6.8,   # Liberation Theology (3 CA inf!)
    54: 6.2,   # Allende (2 Chile!)
    71: 6.8,   # Nixon Plays China Card!
    103: 7.2,  # Defectors!
    16: 6.6,   # Warsaw Pact!
    68: 6.4,   # John Paul II!
    87: 7.6,   # The Reformer!
    92: 6.4,   # Terrorism!
    55: 6.2,   # Willy Brandt!
    72: 6.2,   # Sadat Expels Soviets!
    65: 6.2,   # Camp David Accords!
    93: 6.2,   # Iran-Contra Scandal!
    101: 6.8,  # Solidarity!
    85: 7.4,   # Star Wars!
}


def _v4_se_asia_vp_and_urg(state: GameState, player: Side, profile: StyleProfile) -> Tuple[int, float]:
    """Return `(live_se_asia_vp_for_player, urgency)` for #38 Southeast Asia Scoring (removed after play)."""
    se_idx = _CARD_IDX_BY_NUM_H.get(38, 37)
    us_vp = 0
    for cid in SE_ASIA_COUNTRIES:
        ctrl = get_country_controller(state, cid)
        pts = 2 if cid == _THAILAND_CID else 1
        if ctrl == Side.US:
            us_vp += pts
        elif ctrl == Side.USSR:
            us_vp -= pts
    my_se_vp = us_vp if player == Side.US else -us_vp
    if se_idx in state.removed_pile:
        return my_se_vp, 0.0
    se_scale = max(0.3, 1.0 + 0.35 * profile.se_asia_bias)
    if se_idx in state.hands[player]:
        return my_se_vp, 2.75 * se_scale
    if state.turn >= 4:
        return my_se_vp, 1.85 * se_scale
    return my_se_vp, 1.25 * se_scale


def _v4_event_value(state: GameState, player: Side, cidx: int) -> float:
    """Calibrated v4 event strength on the same VP/Op scale as `1.45 * effective_ops`."""
    card = CARDS[cidx]
    cnum = card.card_num
    # CRITICAL DEFCON-2 EVENT SAFETY: NEVER play self-DEFCON-drop / Olympic Boycott / Summit as EVENT at DEFCON <= 2!
    if state.defcon <= 2 and cnum in (4, 20, 40, 45, 50, 89):
        return -120.0
    base = _event_value(state, player, cidx)
    if base <= 0.0:
        return base
    val = _V4_ELITE_EVENTS.get(cnum, base)
    # Turn-scoped buffs lose value late in turn
    ars_left = state.max_ars_this_turn() - state.action_round
    if cnum in (25, 51, 31, 93) and ars_left <= 1:
        val = min(val, 2.2)
    # Marshall Plan / Warsaw Pact less useful once region is locked late-game
    if cnum in (23, 16) and state.turn >= 6:
        val *= 0.72
    # Nixon Plays China Card: massive when opponent holds China, mediocre otherwise
    if cnum == 71 and state.china_owner == player:
        val = 3.2
    # Blockade: deadly early when US controls West Germany
    if cnum == 10 and player == Side.USSR and get_country_controller(state, COUNTRY_BY_NAME["West Germany"]) == Side.US:
        val = 6.2
    # NATO / SALT / Evil Empire / Nuclear Test Ban / Cultural Rev: scale cleanly vs 3-4 Ops
    if cnum == 21:
        val = 3.6
    elif cnum == 43:
        val = 5.6 if (state.defcon <= 2 and len(state.discard_pile) >= 6) else 3.2
    elif cnum == 58:
        val = 6.6 if state.china_owner == Side.US else 2.2
    elif cnum == 92 and len(state.hands[player.opponent()]) < 2:
        val = 1.5
    return val


def _v4_influence_value(
    state: GameState,
    player: Side,
    cid: int,
    ops_rem: int,
    reg_eval: Dict[Region, dict],
    reg_urg: Dict[Region, float],
    se_urg: float,
    profile: StyleProfile,
) -> float:
    """Grandmaster v4 multi-pip VP-per-Op evaluator:
    - Plans exact `ops_to_take` / `ops_to_break` across ANY stability (1..4) up to `ops_rem`!
    - Explicitly scores Thailand double (+2 VP) & #38 SE Asia Scoring live delta!
    - Applies Sankt Ops-efficiency (minimal overcontrol & anti-2-for-1 waste)!
    - Rewards AR6/AR7 walk-in & turn-end Battleground crises!
    """
    c = COUNTRIES[cid]
    opp = player.opponent()
    ctrl = get_country_controller(state, cid)
    bg = is_battleground(state, cid)
    my_inf = int(state.influence[player, cid])
    opp_inf = int(state.influence[opp, cid])
    cost_now = 2 if ctrl == opp else 1

    reg = c.region
    ev = reg_eval[reg]
    urg = reg_urg[reg]
    tvp = _TIER_VP[reg]

    my_c = ev["us_countries"] if player == Side.US else ev["ussr_countries"]
    opp_c = ev["ussr_countries"] if player == Side.US else ev["us_countries"]
    my_bg = ev["us_bg"] if player == Side.US else ev["ussr_bg"]
    opp_bg = ev["ussr_bg"] if player == Side.US else ev["us_bg"]
    tot_bg = ev["total_bg"]

    cur_my_t = _v3_tier_for(my_c, opp_c, my_bg, opp_bg, tot_bg)
    cur_opp_t = _v3_tier_for(opp_c, my_c, opp_bg, my_bg, tot_bg)
    cur_score = tvp[cur_my_t] - tvp[cur_opp_t] + (my_bg - opp_bg)

    se_pts = (2.0 if cid == _THAILAND_CID else 1.0) if (se_urg > 0.0 and cid in _SE_ASIA_SET) else 0.0
    se_scale = max(0.3, 1.0 + 0.35 * profile.se_asia_bias)
    sankt = max(0.0, profile.sankt_eff_bias)

    score = 0.0
    ops_to_take = 99
    ops_to_break = 99

    if ctrl != player:
        pips_to_take = max(1, (opp_inf + c.stability) - my_inf)
        if ctrl == opp:
            pips_to_break = max(1, opp_inf - my_inf - c.stability + 1)
            ops_to_break = 2 * pips_to_break
            ops_to_take = ops_to_break + max(0, pips_to_take - pips_to_break)
        else:
            ops_to_take = pips_to_take

        # Exact region VP delta for TAKING control of `cid`
        n_my_c = my_c + 1
        n_my_bg = my_bg + (1 if bg else 0)
        n_opp_c = opp_c - (1 if ctrl == opp else 0)
        n_opp_bg = opp_bg - (1 if (ctrl == opp and bg) else 0)
        new_my_t = _v3_tier_for(n_my_c, n_opp_c, n_my_bg, n_opp_bg, tot_bg)
        new_opp_t = _v3_tier_for(n_opp_c, n_my_c, n_opp_bg, n_my_bg, tot_bg)
        new_score_take = tvp[new_my_t] - tvp[new_opp_t] + (n_my_bg - n_opp_bg)
        adj_sup_take = (1.0 if ((player == Side.US and c.adj_ussr) or (player == Side.USSR and c.adj_us)) else 0.0)
        if ctrl == opp:
            adj_sup_take += (1.0 if ((opp == Side.US and c.adj_ussr) or (opp == Side.USSR and c.adj_us)) else 0.0)
        delta_take = float(new_score_take - cur_score) + adj_sup_take
        se_delta_take = se_pts * (2.0 if ctrl == opp else 1.0) * se_urg

        # Exact region VP delta for BREAKING opponent control of `cid`
        delta_break = 0.0
        se_delta_break = 0.0
        if ctrl == opp:
            b_my_t = _v3_tier_for(my_c, opp_c - 1, my_bg, opp_bg - (1 if bg else 0), tot_bg)
            b_opp_t = _v3_tier_for(opp_c - 1, my_c, opp_bg - (1 if bg else 0), my_bg, tot_bg)
            b_score = tvp[b_my_t] - tvp[b_opp_t] + (my_bg - (opp_bg - (1 if bg else 0)))
            adj_sup_b = 1.0 if ((opp == Side.US and c.adj_ussr) or (opp == Side.USSR and c.adj_us)) else 0.0
            delta_break = float(b_score - cur_score) + adj_sup_b
            se_delta_break = se_pts * se_urg

        if ops_to_take <= ops_rem:
            # Feasible clean control flip within remaining Ops this AR!
            eff_val = (delta_take * urg + se_delta_take + (3.6 * urg if bg else 0.4 * urg)) / float(ops_to_take)
            if not bg and ctrl == Side.NEUTRAL and my_bg > opp_bg and my_c <= opp_c:
                # Cheap 1-stab non-BG unlocking Domination!
                eff_val += (3.8 * urg) / float(ops_to_take)
            if my_inf > 0 and ops_to_take < (c.stability + (1 if ctrl == opp else 0)):
                # Completion momentum: finish multi-pip flips we already started!
                eff_val += 0.70
            if ctrl == opp and sankt > 0.0 and delta_take < 5.0:
                eff_val /= (1.0 + 0.14 * sankt)
            score += eff_val
        elif ctrl == opp and ops_to_break <= ops_rem:
            # Feasible control break within remaining Ops!
            eff_val = (delta_break * urg + se_delta_break + (2.6 * urg if bg else 0.0)) / float(ops_to_break)
            if not bg and delta_break <= 2.5:
                eff_val *= max(0.35, 0.72 - 0.15 * sankt)  # Sankt hates 2-for-1 non-BG breaks!
            elif sankt > 0.0 and delta_break < 4.5:
                eff_val /= (1.0 + 0.12 * sankt)
            score += eff_val
        elif ctrl == Side.NEUTRAL:
            # Multi-AR foothold into empty 3-4 stab BG (e.g., Pakistan, Egypt, Brazil, France)
            eff_val = (0.48 * (delta_take * urg + se_delta_take) + (2.1 * urg if bg else 0.0)) / float(ops_to_take)
            if my_inf > 0 and bg:
                eff_val += 0.45
            score += eff_val
        else:
            # Cannot even break enemy control with remaining Ops -> strong anti-waste penalty!
            score += (0.20 * delta_break * urg) / float(ops_to_break) - (0.8 + 0.4 * sankt)

        # Thailand Super-Pivot: double SE Asia + Asia BG + overland gateway to 4 SE Asia countries
        if cid == _THAILAND_CID:
            score += (2.2 * se_scale * urg) / float(max(1, min(ops_to_take, ops_to_break)))

        # AR6 / AR7 Walk-In & Turn-End Battleground Crisis!
        ars_left = max(1, state.max_ars_this_turn() - state.action_round + 1)
        if ars_left == 1 and bg and profile.ar_crisis_bias > 0.0:
            if ops_to_take <= ops_rem or (ctrl == opp and ops_to_break <= ops_rem):
                us_mult = 1.30 if player == Side.US else 1.00  # Forces USSR's Turn N+1 AR1 dilemma!
                score += 1.65 * profile.ar_crisis_bias * us_mult * urg

        # Strategic Bridge / Access Bonus (especially into inaccessible BGs & Thailand!)
        if my_inf == 0:
            bridge_val = 0.0
            for nb in ADJACENCY[cid]:
                if is_battleground(state, nb) and state.influence[player, nb] == 0:
                    has_other_acc = any(
                        state.influence[player, nb2] > 0 for nb2 in ADJACENCY[nb] if nb2 != cid
                    )
                    if not has_other_acc:
                        nb_ctrl = get_country_controller(state, nb)
                        b_base = 5.4 if nb == _THAILAND_CID else (4.2 if nb_ctrl != opp else 2.2)
                        bridge_val += b_base * reg_urg[COUNTRIES[nb].region]
            score += (min(bridge_val, 9.5) * max(0.3, 1.0 + 0.35 * profile.bridge_bias)) / float(cost_now)

        # Cheap 1-2 stab foothold bonus into empty Mid/Late-War regions
        if ctrl == Side.NEUTRAL and my_inf == 0 and c.stability <= 2 and reg in (Region.SOUTH_AMERICA, Region.AFRICA, Region.CENTRAL_AMERICA) and state.turn >= 3:
            score += 0.65
    else:
        # Overprotection: Sankt minimalism vs Fortress protection!
        margin_after = (my_inf + 1) - opp_inf - c.stability
        opp_adjacent = any(state.influence[opp, nb] > 0 for nb in ADJACENCY[cid])
        op_scale = max(0.15, 1.0 + 0.38 * profile.overprotect_bias - 0.25 * sankt)
        real_threat = opp_inf > 0 or opp_adjacent or (c.name in ("Italy", "Iran", "Thailand", "West Germany", "France", "Panama") and state.turn <= 6)
        if margin_after == 1 and bg and real_threat:
            score += 1.45 * op_scale * urg
            if cid == _THAILAND_CID and opp_adjacent and se_urg > 0.0:
                score += 0.7 * se_scale
        elif margin_after == 2 and bg and opp_inf > 0 and profile.overprotect_bias > 0.5:
            score += 0.35 * op_scale
        elif margin_after >= 2:
            score -= 6.0
        else:
            score -= 1.8  # Avoid adding useless pips to unthreatened controlled countries!

    return score


def _v4_best_influence_ev(
    state: GameState,
    player: Side,
    ops: int,
    reg_eval: Dict[Region, dict],
    reg_urg: Dict[Region, float],
    se_urg: float,
    profile: StyleProfile,
) -> float:
    """Estimate best immediate VP-per-Op Influence play available right now (used in CHOOSE_OP_TYPE)."""
    started = [bool(state.influence[player, i] > 0) for i in range(NUM_COUNTRIES)]
    cands = legal_influence_targets(state, player, ops, started)
    if not cands:
        return -5.0
    best = -1e9
    for cid in cands:
        v = _v4_influence_value(state, player, cid, ops, reg_eval, reg_urg, se_urg, profile)
        if v > best:
            best = v
    return best


def style_bot_action_scores(state: GameState, style_key: str = HELDOUT_STYLE_BOT) -> Tuple[int, List[Tuple[int, float]]]:
    """Parameterized Grandmaster heuristic engine supporting all 5 distinct strong styles.

    `TRAIN_STYLE_BOTS` = (`style_aggro`, `style_control`, `style_realign`, `style_space`)
    `HELDOUT_STYLE_BOT` = `heldout_gm` (strictly held out from RL training rollouts!).
    """
    profile = STYLE_PROFILES.get(style_key, STYLE_PROFILES[HELDOUT_STYLE_BOT])
    mask = get_legal_action_mask(state)
    legal = np.flatnonzero(mask).tolist()
    if len(legal) == 1:
        return legal[0], [(legal[0], 1.0)]

    dec = state.current_decision
    assert dec is not None
    dt = dec.decision_type
    player = dec.player
    opp = player.opponent()
    is_opp_phasing = state.phasing_player != player
    my_vp = state.vp if player == Side.US else -state.vp
    ninja = profile.defcon_trap_bias
    unseen_bombs = _v3_unseen_opp_defcon_bombs(state, player) if ninja > 0.0 else 0
    i_hold_fatal_unspaceable = any(
        _v3_is_fatal_opp_defcon2_card(state, player, c) and not can_space_race(state, player, c)
        for c in state.hands[player]
    )
    has_un_in_hand = any(CARDS[c].card_num == 32 for c in state.hands[player])
    i_am_vulnerable_d2 = i_hold_fatal_unspaceable and not has_un_in_hand
    has_wargames_in_hand = any(CARDS[c].card_num == 100 for c in state.hands[player])
    ninja_lock_d2 = (
        ninja > 0.0
        and state.defcon == 3
        and not i_am_vulnerable_d2
        and (unseen_bombs > 0 or (my_vp >= 7 and has_wargames_in_hand))
    )
    scores: Dict[int, float] = {a: 0.0 for a in legal}

    if dt == DecisionType.SETUP_INFLUENCE:
        mode = dec.meta.get("mode", "")
        if player == Side.USSR:
            targets = {COUNTRY_BY_NAME[k]: v for k, v in profile.ussr_setup.items()}
        elif mode == "us_west_europe":
            us_hand = state.hands[Side.US]
            has_blockade = any(CARDS[c].card_num == 10 for c in us_hand)
            has_3op = any(CARDS[c].ops >= 3 and CARDS[c].card_num != 10 for c in us_hand)
            if profile.is_heldout and has_blockade and not has_3op:
                targets = {COUNTRY_BY_NAME["France"]: 3, COUNTRY_BY_NAME["Italy"]: 4}
            else:
                targets = {COUNTRY_BY_NAME[k]: v for k, v in profile.us_we_setup.items()}
        else:
            targets = {COUNTRY_BY_NAME[k]: v for k, v in profile.us_handicap_setup.items()}
        for a in legal:
            if is_country_action(a):
                cid = action_to_country_idx(a)
                want = targets.get(cid, 0)
                cur = int(state.influence[player, cid])
                scores[a] = (10.0 + 0.5 * (want - cur)) if cur < want else (1.0 if is_battleground(state, cid) else 0.0)
            else:
                scores[a] = -10.0

    elif dt == DecisionType.CHOOSE_HEADLINE:
        # Check Space Race #4 Headline Reveal state!
        opp_has_space4 = state.space_race[opp] >= 4 and state.space_race[player] < 4
        i_have_space4 = state.space_race[player] >= 4 and state.space_race[opp] < 4
        opp_rev_cidx = state.pending_headline[opp] if i_have_space4 else None
        opp_rev_card = CARDS[opp_rev_cidx] if opp_rev_cidx is not None else None
        opp_rev_drops_defcon = (
            opp_rev_card is not None
            and opp_rev_card.card_num in _HEADLINE_DEFCON_DROP_NUMS
            and state.defcon == 3
        )

        for a in legal:
            if not is_card_action(a):
                continue
            cidx = action_to_card_idx(a)
            card = CARDS[cidx]
            if not is_event_playable(state, player, cidx):
                scores[a] = -50.0
                continue

            # INSTANT SPACE-#4 COUNTER-HEADLINE DEFCON-1 KILL!!
            if opp_rev_drops_defcon and card.card_num in _HEADLINE_DEFCON_DROP_NUMS:
                # Resolves BEFORE opponent if higher Ops, or tied Ops as US!
                i_resolve_first = (card.ops > opp_rev_card.ops) or (card.ops == opp_rev_card.ops and player == Side.US)
                if i_resolve_first:
                    scores[a] = 500.0
                    continue
                else:
                    # We would resolve SECOND and suicide!!
                    scores[a] = -200.0
                    continue

            # Space #4 Cancel USSR's strong revealed headline with Defectors!
            if player == Side.US and card.card_num == 103 and opp_rev_card is not None:
                if opp_rev_card.side == Side.USSR or opp_rev_card.card_num in (31, 47, 57, 43, 40):
                    scores[a] = 30.0 + float(opp_rev_card.ops)
                    continue

            # Defense when opponent holds Space #4 (WE reveal first!): NEVER reveal a DEFCON-drop card at DEFCON 3!
            if opp_has_space4 and state.defcon == 3 and card.card_num in (_HEADLINE_DEFCON_DROP_NUMS | {20, 45, 46}):
                scores[a] = -95.0
                continue

            s = float(card.ops)
            if card.is_scoring:
                reg = _SCORING_CARD_REGION.get(card.card_num)
                if reg is not None:
                    ev = evaluate_region(state, reg, apply_shuttle=True, for_scoring=True)
                    reg_vp = ev["net_vp"] if player == Side.US else -ev["net_vp"]
                    my_eu_ctrl = (reg == Region.EUROPE) and bool(
                        ev["us_europe_control"] if player == Side.US else ev["ussr_europe_control"]
                    )
                    opp_eu_ctrl = (reg == Region.EUROPE) and bool(
                        ev["ussr_europe_control"] if player == Side.US else ev["us_europe_control"]
                    )
                    if my_eu_ctrl or my_vp + reg_vp >= 20:
                        s = 500.0
                    elif opp_eu_ctrl:
                        s = -200.0
                    else:
                        s = (6.5 + 0.8 * reg_vp) if reg_vp >= 3 else -14.0
                elif profile.engine_v4 and card.card_num == 38:
                    # SE Asia Scoring (#38): headline when ahead +3+ or instant 20 VP win!
                    my_se_vp, _ = _v4_se_asia_vp_and_urg(state, player, profile)
                    if my_vp + my_se_vp >= 20:
                        s = 500.0
                    else:
                        s = (7.0 + 0.9 * my_se_vp) if my_se_vp >= 3 else -12.0
                else:
                    s = -8.0
            elif card.side == player:
                if profile.engine_v4:
                    ev_v = _v4_event_value(state, player, cidx)
                    # Headline strong events without wasting generic 4-Op cards over 2-3 Op power headlines!
                    s = ev_v + 0.35 * float(card.ops) + (2.0 if ev_v >= 6.5 else 0.0)
                    if card.card_num in (103, 23, 30, 33, 7, 28, 44, 42, 74, 67, 25, 96, 87, 94, 98, 51, 58, 73):
                        s += 2.6
                    if card.card_num == 103 and state.turn <= 5:
                        s += 3.2  # Defectors cancels USSR T1-T5 headline!
                else:
                    ev_v = _event_value(state, player, cidx)
                    s += 6.0 if ev_v >= 3.5 else 0.0
                    if card.card_num in (103, 23, 30, 33, 7, 28, 44, 42, 74, 67, 25, 96, 87, 94, 98, 51, 58, 73):
                        s += 3.2
                    # Junta / ABM / KAL-007 / WWBY are great headlines when safe
                    if card.card_num == 103 and state.turn <= 5:
                        s += 2.5  # Defectors often cancels USSR T1-T5 headline!
            elif card.side == opp:
                s -= 20.0
            else:
                ev_v = _v4_event_value(state, player, cidx) if profile.engine_v4 else _event_value(state, player, cidx)
                if profile.engine_v4:
                    s = (ev_v + 0.25 * float(card.ops)) if ev_v >= 4.2 else (0.5 * float(card.ops))
                else:
                    s += 4.5 if ev_v >= 4.2 else 0.5
                if card.card_num in (31, 57, 43, 34, 47):
                    s += 2.8
                if card.card_num == 47 and state.defcon == 3:
                    s += 3.5  # Headline Junta steals DEFCON-2 lock before AR1!
                if card.card_num == 100:
                    s = -100.0  # Wargames never triggers in Headline (DEFCON >= 3)
            # DEFCON Ninja Headline Pressure: lock DEFCON 3->2 or crush opponent's Space/hand escape!
            if ninja > 0.0 and not opp_has_space4 and not i_am_vulnerable_d2 and unseen_bombs > 0 and card.side != opp:
                if state.defcon == 3:
                    if card.card_num == 40:
                        s += 7.0  # Cuban Missile Crisis: instant DEFCON 2 + coup ban!
                    elif card.card_num == 31:
                        s += 6.0  # Red Scare/Purge: kills opponent's 2-Op Space Race escape!
                    elif card.card_num in (4, 50, 89) and card.side == player:
                        s += 5.5  # Drop DEFCON 3->2 before opponent gets AR1!
                    elif card.card_num == 46:
                        s += 5.5  # How I Learned: snap DEFCON to 2 + 5 MilOps!
                    elif card.card_num in (42, 44) and card.side == player:
                        s += 5.0  # Quagmire / Bear Trap hand-squeeze!
                    elif card.card_num == 47:
                        s += 4.5  # Junta BG coup lock!
                if state.defcon <= 3 and card.card_num in (43, 34):
                    s -= 10.0  # Never bail opponent out with SALT / Nuclear Test Ban!
            if card.defcon_suicide_risk and state.defcon <= 2:
                s -= 120.0
            scores[a] = s

    elif dt == DecisionType.CHOOSE_AR_CARD:
        ars_left = max(1, state.max_ars_this_turn() - state.action_round + 1)
        if player == Side.US and "north_sea_oil_ar8" in state.effects and not state.us_played_ar8:
            ars_left += 1
        scoring_in_hand = [c for c in state.hands[player] if CARDS[c].is_scoring]
        need_un_for_wwby = player == Side.US and "we_will_bury_you_pending" in state.effects
        fatal_opp_cards = [
            c for c in state.hands[player]
            if state.defcon <= 2 and _v3_is_fatal_opp_defcon2_card(state, player, c)
        ]
        hold_cidx = _v3_best_hold_card(state, player)
        wg_cid = COUNTRY_BY_NAME["West Germany"]
        us_holds_wg = player == Side.US and get_country_controller(state, wg_cid) == Side.US
        ussr_ar1_lock = player == Side.USSR and state.defcon == 3 and state.action_round == 1
        has_juicy_bg_coup = any(
            is_battleground(state, cid) and COUNTRIES[cid].stability <= 2
            for cid in legal_coup_targets(state, player)
        )
        need_milops = state.milops[player] < state.defcon

        for a in legal:
            if a == ACT_CONFIRM_DONE:
                is_opt_ar8 = (player == Side.US and state.us_played_ar8) or (player == Side.USSR and state.ussr_played_ar8)
                scores[a] = 8.0 if (is_opt_ar8 and (fatal_opp_cards or hold_cidx is not None)) else (1.5 if is_opt_ar8 else -20.0)
                continue
            if not is_card_action(a):
                continue
            cidx = action_to_card_idx(a)
            card = CARDS[cidx]
            ops = effective_card_ops(state, player, cidx)
            s = float(ops)

            # INSTANT WIN CHECKS (+500)!
            if card.card_num == 100 and state.defcon == 2 and my_vp >= 7:
                scores[a] = 500.0
                continue

            if card.card_num == 32:  # UN Intervention
                if need_un_for_wwby:
                    s += 28.0
                elif fatal_opp_cards:
                    s += 24.0  # Disarm lethal DEFCON-2 opponent card!
                elif any(CARDS[c].side == opp and CARDS[c].card_num in _TOXIC_OPP_EVENTS for c in state.hands[player]):
                    s += 6.0
                else:
                    s -= 7.0  # Don't waste UN Intervention on harmless cards!

            if card.is_scoring:
                must_score = len(scoring_in_hand) >= ars_left
                reg = _SCORING_CARD_REGION.get(card.card_num)
                if reg is not None:
                    ev = evaluate_region(state, reg, apply_shuttle=True, for_scoring=True)
                    reg_vp = ev["net_vp"] if player == Side.US else -ev["net_vp"]
                    my_eu_ctrl = (reg == Region.EUROPE) and bool(
                        ev["us_europe_control"] if player == Side.US else ev["ussr_europe_control"]
                    )
                    opp_eu_ctrl = (reg == Region.EUROPE) and bool(
                        ev["ussr_europe_control"] if player == Side.US else ev["us_europe_control"]
                    )
                    if my_eu_ctrl or my_vp + reg_vp >= 20:
                        scores[a] = 500.0
                        continue
                    if must_score:
                        s += 40.0
                    elif opp_eu_ctrl:
                        s -= 120.0
                    elif reg_vp >= 4 + profile.scoring_patience:
                        s += 9.5 + 0.6 * reg_vp - 0.5 * profile.scoring_patience
                    elif reg_vp >= 1 + 0.5 * profile.scoring_patience:
                        s += 3.5 + 0.4 * reg_vp - 0.5 * profile.scoring_patience
                    else:
                        # Delay losing scoring cards so we can flip BGs/Domination first!
                        s -= 5.5 + 0.6 * profile.scoring_patience
                elif profile.engine_v4 and card.card_num == 38:
                    my_se_vp, _ = _v4_se_asia_vp_and_urg(state, player, profile)
                    if my_vp + my_se_vp >= 20:
                        scores[a] = 500.0
                        continue
                    if must_score:
                        s += 40.0
                    elif my_se_vp >= 3:
                        s += 9.0 + 0.6 * my_se_vp
                    elif my_se_vp >= 1:
                        s += 3.0 + 0.4 * my_se_vp
                    else:
                        s -= 5.5 + 0.6 * profile.scoring_patience
                else:
                    s += 40.0 if must_score else 3.0

            # Designated Hold Card penalty (keep toxic/fatal card unplayed into next turn!)
            if cidx == hold_cidx and not card.is_scoring:
                s -= 18.0

            # Safe early dump of opponent's DEFCON-2 suicide cards WHILE DEFCON >= 3!
            if state.defcon >= 3 and card.side == opp:
                if profile.engine_v4 and card.card_num in (4, 26, 50, 62, 67, 89, 91, 96):
                    # Dump ALL enemy DEFCON-2 bombs safely while DEFCON >= 3 (before locking DEFCON 2)!
                    s += 13.5 if (not can_space_race(state, player, cidx) or card.card_num in (4, 26, 62, 50, 89)) else 9.5
                elif card.defcon_suicide_risk and card.card_num in (26, 62, 67):
                    s += 8.5  # Dump CIA / Lone Gunman / Grain Sales safely before DEFCON hits 2!

            # Fatal DEFCON-2 opponent card when DEFCON <= 2
            if state.defcon <= 2 and _v3_is_fatal_opp_defcon2_card(state, player, cidx):
                if can_space_race(state, player, cidx):
                    s += 16.0 if profile.engine_v4 else 7.0  # Space fatal bomb IMMEDIATELY before burning Space slot!
                else:
                    s -= 75.0

            # Blockade safety for US
            if card.card_num == 10 and us_holds_wg:
                other_3op = any(c != cidx and effective_card_ops(state, Side.US, c) >= 3 for c in state.hands[Side.US])
                if not other_3op and not can_space_race(state, Side.US, cidx):
                    s -= 30.0

            # USSR AR1 DEFCON-2 Lock priority
            if ussr_ar1_lock and has_juicy_bg_coup and not card.is_scoring and card.side != opp and ops >= 3:
                s += 6.0 + profile.coup_bias

            # DEFCON Ninja AR tactics: slam DEFCON 3->2 immediately on ANY AR, squeeze opponent hand at DEFCON 2!
            if ninja_lock_d2 and not card.is_scoring and card.side != opp:
                if has_juicy_bg_coup and ops >= 2:
                    s += 4.5
                if card.card_num == 40:
                    s += 8.0
                elif card.card_num == 46:
                    s += 7.5
                elif card.card_num in (4, 50, 89) and card.side == player:
                    s += 5.0
            elif ninja > 0.0 and state.defcon <= 2 and not i_am_vulnerable_d2 and unseen_bombs > 0 and card.side != opp:
                if card.card_num in (31, 42, 44, 98):
                    s += 5.5  # Red Scare, Quagmire, Bear Trap, Aldrich Ames hand-squeeze!
                elif card.card_num in (40, 67):
                    s += 5.0  # CMC coup ban / Grain Sales peek+return bomb!
                elif card.card_num in (10, 57):
                    s += 4.0  # Blockade discard pressure / ABM raise+re-coup lock!
            if ninja > 0.0 and state.space_race[player] < 4 and can_space_race(state, player, cidx) and card.side == opp and not card.is_scoring:
                s += 2.5  # Rush Space #4 for Headline-reveal DEFCON counter-kills!

            # Space-style bot prioritizes spacing opponent/Space cards early to lock Space #4/#6/#8!
            if profile.space_bias > 1.0 and can_space_race(state, player, cidx) and card.side == opp and not card.is_scoring:
                s += 2.0 + 0.6 * profile.space_bias
            if profile.space_bias > 1.0 and card.card_num in (18, 80):
                s += 3.5

            # Late-AR MilOps card selection (prefer 2-3 Op card on AR6/7 if still needing MilOps)
            if need_milops and ars_left <= 2 and not card.is_scoring and ops >= state.defcon - state.milops[player] and card.side != opp:
                s += 2.5

            if card.side == player:
                s += 2.4 + 0.4 * profile.event_bias
            if cidx == CHINA_CARD_IDX:
                # Preserve China Card unless urgent (Asia +1 Op Thailand flip, late turn, or no other big Op card)
                china_pen = (3.5 + profile.china_hold_bias) if state.turn <= 8 else (1.5 + 0.5 * profile.china_hold_bias)
                if profile.engine_v4:
                    th_ctrl = get_country_controller(state, _THAILAND_CID)
                    if th_ctrl != player and (state.turn >= 3 or ars_left == 1):
                        china_pen *= 0.35  # Unleash 5-Op Asia China Card to seize/flip Thailand!
                s -= china_pen
            scores[a] = s

    elif dt == DecisionType.CHOOSE_PLAY_MODE:
        cidx = dec.card_idx
        assert cidx is not None
        card = CARDS[cidx]
        ops = effective_card_ops(state, player, cidx)
        playable = is_event_playable(state, player, cidx)
        ev_val = (_v4_event_value(state, player, cidx) if profile.engine_v4 else _event_value(state, player, cidx)) if playable else -25.0
        # Instant win event checks
        if playable and card.card_num == 100 and state.defcon == 2 and my_vp >= 7:
            ev_val = 500.0
        if playable and card.card_num == 32 and state.defcon <= 2 and any(
            _v3_is_fatal_opp_defcon2_card(state, player, c) for c in state.hands[player] if c != cidx
        ):
            ev_val = 28.0
        if playable and card.card_num in (4, 89) and state.defcon >= 3 and my_vp + (5 - state.defcon if card.card_num == 4 else 2) >= 20:
            ev_val = 500.0
        if ninja > 0.0 and playable and card.side != opp:
            if ninja_lock_d2 and card.card_num in (40, 46, 4, 50, 89):
                ev_val += 6.0
            elif state.defcon <= 2 and not i_am_vulnerable_d2 and unseen_bombs > 0:
                if card.card_num in (31, 42, 44, 67, 98, 57):
                    ev_val += 4.5
                elif card.card_num == 40 and state.defcon >= 3:
                    ev_val += 4.5
                elif card.card_num in (43, 34):
                    ev_val -= 9.0  # Play SALT / NTB for Ops so DEFCON stays locked at 2!

        ussr_holds_us_bomb = player == Side.USSR and any(
            CARDS[c].side == Side.US and CARDS[c].defcon_suicide_risk for c in state.hands[Side.USSR] if c != cidx
        )
        defcon3_after_trap = (
            card.side == opp
            and state.defcon == 3
            and (
                card.card_num in (4, 26, 50, 62, 67, 89, 91, 96)
                or (card.card_num == 5 and ussr_holds_us_bomb)
            )
        )
        fatal_now = state.defcon <= 2 and _v3_is_fatal_opp_defcon2_card(state, player, cidx)
        toxic_opp = card.side == opp and (card.card_num in _TOXIC_OPP_EVENTS or card.defcon_suicide_risk)
        prefer_event_first = card.side == opp and (card.card_num in _OPP_REMOVAL_EVENTS or defcon3_after_trap)
        ussr_ar1_lock = player == Side.USSR and state.defcon == 3 and state.action_round == 1 and ops >= 3

        has_other_fatal_bomb = profile.engine_v4 and any(
            c != cidx and _v3_is_fatal_opp_defcon2_card(state, player, c) and can_space_race(state, player, c)
            for c in state.hands[player]
        )
        for a in legal:
            if a == ACT_MODE_SPACE_RACE:
                if fatal_now:
                    scores[a] = 45.0
                elif has_other_fatal_bomb:
                    scores[a] = -18.0  # Save our 1-per-turn Space slot for the lethal DEFCON-2 bomb in hand!
                elif toxic_opp:
                    scores[a] = 14.0 + 0.8 * profile.space_bias
                elif card.side == opp and card.ops >= 2:
                    scores[a] = 6.2 + profile.space_bias
                elif profile.space_bias >= 3.0 and card.side == Side.NEUTRAL and state.space_race[player] < 6 and ops >= 2:
                    scores[a] = 4.6 + 0.5 * profile.space_bias
                else:
                    scores[a] = -4.0 + 0.4 * profile.space_bias
            elif a == ACT_MODE_EVENT:
                scores[a] = ev_val + profile.event_bias - (3.5 if ussr_ar1_lock and card.card_num not in (30, 33, 100) else 0.0)
            elif a == ACT_MODE_OPS_ONLY:
                if profile.engine_v4:
                    # True Op-value scaling: 4-Op cards require a genuinely elite event to give up 4 Ops!
                    ops_base = 1.48 * float(ops) + (0.45 * max(0.0, profile.sankt_eff_bias) if ops >= 3 else 0.0)
                    scores[a] = (ops_base + 2.8 + 0.5 * profile.coup_bias) if ussr_ar1_lock else ops_base
                else:
                    scores[a] = (6.5 + 0.5 * profile.coup_bias) if ussr_ar1_lock else 4.0
            elif a == ACT_MODE_OPS_EVENT_AFTER:
                if fatal_now:
                    scores[a] = -120.0
                elif defcon3_after_trap:
                    scores[a] = -45.0
                elif prefer_event_first:
                    scores[a] = 1.2  # Better to trigger removal event FIRST and immediately repair!
                else:
                    scores[a] = 2.6
            elif a == ACT_MODE_OPS_EVENT_FIRST:
                if fatal_now:
                    scores[a] = -120.0
                elif defcon3_after_trap:
                    scores[a] = 6.5
                elif prefer_event_first:
                    scores[a] = 3.6  # Trigger enemy removal first -> immediately repair BGs with Ops!
                else:
                    scores[a] = 1.8

    elif dt == DecisionType.CHOOSE_OP_TYPE:
        ars_left = max(1, state.max_ars_this_turn() - state.action_round + 1)
        milops_def = max(0, state.defcon - state.milops[player])
        ops = max(1, dec.ops_remaining)
        cuban_ban = (player == Side.US and "cuban_missile_on_us" in state.effects) or (
            player == Side.USSR and "cuban_missile_on_ussr" in state.effects
        )
        coup_cands = legal_coup_targets(state, player, excluded_countries=dec.meta.get("excluded_countries"))
        nuc_subs = player == Side.US and "nuclear_subs_us" in state.effects

        has_lethal_trap = (
            is_opp_phasing
            and state.defcon <= 2
            and not nuc_subs
            and any(is_battleground(state, cid) for cid in coup_cands)
        )
        safe_coups = [
            cid for cid in coup_cands
            if not (is_battleground(state, cid) and state.defcon <= 2 and not nuc_subs)
        ]
        # Best expected BG coup swing
        best_bg_coup_val = -1e9
        for cid in safe_coups:
            if is_battleground(state, cid):
                e_rem = _v3_expected_coup_removed(state, player, cid, ops)
                if e_rem > best_bg_coup_val:
                    best_bg_coup_val = e_rem
        ussr_ar1_lock = player == Side.USSR and state.defcon == 3 and state.action_round == 1 and best_bg_coup_val >= 1.2

        # Check best Realignment target (high modifier edge against enemy BG at DEFCON 2!)
        from engine.rules import legal_realign_targets
        realign_cands = legal_realign_targets(state, player)
        best_realign_score = -1e9
        for cid in realign_cands:
            edge = _v3_realign_edge(state, player, cid)
            if profile.engine_v4:
                is_opp_bg = is_battleground(state, cid) and get_country_controller(state, cid) == opp
                if edge < (1 if is_opp_bg else 2):
                    continue  # Only realign with genuine positive edge (+1 on opp BG, +2 otherwise)!
            bg_m = 2.0 if is_battleground(state, cid) else 0.7
            r_sc = edge * bg_m + (1.5 if get_country_controller(state, cid) == opp else 0.0)
            if r_sc > best_realign_score:
                best_realign_score = r_sc

        # v4: measure true best Influence VP/Op available right now so Influence vs Coup vs Realign is board-aware!
        v4_inf_score = 5.2 + 0.4 * profile.overprotect_bias
        if profile.engine_v4:
            reg_eval_op = {r: evaluate_region(state, r, apply_shuttle=True, for_scoring=True) for r in Region}
            reg_urg_op = _v3_region_urgency(state, player, profile)
            _, se_urg_op = _v4_se_asia_vp_and_urg(state, player, profile)
            best_inf_ev = _v4_best_influence_ev(state, player, ops, reg_eval_op, reg_urg_op, se_urg_op, profile)
            v4_inf_score = max(2.0, min(11.5, 2.2 + 1.05 * best_inf_ev + 0.30 * max(0.0, profile.sankt_eff_bias)))
            if ars_left == 1 and milops_def == 0 and profile.ar_crisis_bias > 0.0 and best_inf_ev >= 4.0:
                v4_inf_score += 1.2 * profile.ar_crisis_bias  # Prioritize AR6/AR7 walk-in BG crisis!

        for a in legal:
            if a == ACT_OP_COUP:
                if has_lethal_trap and not cuban_ban:
                    scores[a] = 1000.0
                elif cuban_ban or not safe_coups:
                    scores[a] = -120.0
                elif ussr_ar1_lock:
                    scores[a] = 12.0 + profile.coup_bias
                elif ninja_lock_d2 and any(is_battleground(state, cid) for cid in safe_coups):
                    scores[a] = 11.5 + profile.coup_bias  # Lock DEFCON 3->2 immediately!
                elif milops_def > 0 and (ars_left <= 2 or (state.defcon == 3 and best_bg_coup_val >= 1.5)):
                    # Actively satisfy MilOps (including US late-AR non-BG coups to stop bleeding 2-3 VP/turn!)
                    scores[a] = (9.5 if (ops >= milops_def or best_bg_coup_val >= 1.5) else 7.0) + 0.6 * profile.coup_bias
                elif best_bg_coup_val >= max(1.3, 2.2 - 0.35 * profile.coup_bias):
                    scores[a] = 7.5 + 0.6 * best_bg_coup_val + profile.coup_bias
                elif milops_def > 0 and best_bg_coup_val >= 1.2:
                    scores[a] = 6.5 + 0.5 * profile.coup_bias
                else:
                    scores[a] = 1.5 + 0.5 * profile.coup_bias
            elif a == ACT_OP_REALIGN:
                # Realign aggressively at DEFCON 2 when holding +2/+3 adjacency edge against an enemy BG!
                thresh_hi = max(2.2, 5.0 - 0.6 * profile.realign_bias)
                thresh_lo = max(1.5, 3.5 - 0.5 * profile.realign_bias)
                if best_realign_score >= thresh_hi:
                    scores[a] = 8.2 + 0.4 * best_realign_score + profile.realign_bias
                elif best_realign_score >= thresh_lo and state.defcon <= 2:
                    scores[a] = 6.0 + profile.realign_bias
                else:
                    scores[a] = 1.0 + 0.3 * profile.realign_bias
            elif a == ACT_OP_INFLUENCE:
                scores[a] = v4_inf_score

    elif dt == DecisionType.CHOOSE_COUP_TARGET:
        nuc_subs = player == Side.US and "nuclear_subs_us" in state.effects
        ops = max(1, dec.ops_remaining)
        reg_urg = _v3_region_urgency(state, player, profile)
        se_urg_c = _v4_se_asia_vp_and_urg(state, player, profile)[1] if profile.engine_v4 else 0.0
        for a in legal:
            if is_country_action(a):
                cid = action_to_country_idx(a)
                c = COUNTRIES[cid]
                bg = is_battleground(state, cid)
                if bg and state.defcon <= 2 and not nuc_subs:
                    scores[a] = 1000.0 if is_opp_phasing else -120.0
                else:
                    e_rem = _v3_expected_coup_removed(state, player, cid, ops)
                    opp_inf = float(state.influence[opp, cid])
                    ctrl_b = 3.0 if get_country_controller(state, cid) == opp else 0.5
                    urg = reg_urg[c.region]
                    th_b = (2.6 * se_urg_c) if (profile.engine_v4 and cid == _THAILAND_CID and se_urg_c > 0.0) else 0.0
                    # Value = expected swing weighted by BG + region urgency; for non-BG MilOps coups, prefer stab 1!
                    if bg:
                        scores[a] = (4.5 + 2.2 * e_rem + ctrl_b) * urg + th_b + 0.25 * min(opp_inf, 5.0)
                    else:
                        scores[a] = (1.2 + 1.8 * e_rem + 0.6 * ctrl_b) * urg - 0.6 * c.stability
            else:
                scores[a] = -10.0

    elif dt == DecisionType.CHOOSE_REALIGN_TARGET:
        reg_urg = _v3_region_urgency(state, player, profile)
        for a in legal:
            if is_country_action(a):
                cid = action_to_country_idx(a)
                c = COUNTRIES[cid]
                edge = _v3_realign_edge(state, player, cid)
                bg_b = 4.5 if is_battleground(state, cid) else 1.0
                ctrl_b = 2.0 if get_country_controller(state, cid) == opp else 0.0
                scores[a] = (bg_b + ctrl_b + 2.4 * edge) * reg_urg[c.region] + 0.35 * min(float(state.influence[opp, cid]), 4.0)
            else:
                scores[a] = -10.0

    elif dt == DecisionType.PLACE_INFLUENCE:
        reg_eval = {r: evaluate_region(state, r, apply_shuttle=True, for_scoring=True) for r in Region}
        reg_urg = _v3_region_urgency(state, player, profile)
        se_urg_p = _v4_se_asia_vp_and_urg(state, player, profile)[1] if profile.engine_v4 else 0.0
        ops_rem = max(1, dec.ops_remaining)
        for a in legal:
            if a == ACT_CONFIRM_DONE:
                scores[a] = -10.0
                continue
            if is_country_action(a):
                cid = action_to_country_idx(a)
                if profile.engine_v4:
                    scores[a] = _v4_influence_value(state, player, cid, ops_rem, reg_eval, reg_urg, se_urg_p, profile)
                else:
                    scores[a] = _v3_influence_marginal_value(state, player, cid, ops_rem, reg_eval, reg_urg, profile)

    elif dt == DecisionType.CARD_SELECT_COUNTRY:
        kind = dec.meta.get("kind", "")
        reg_eval = {r: evaluate_region(state, r, apply_shuttle=True, for_scoring=True) for r in Region}
        reg_urg = _v3_region_urgency(state, player, profile)
        se_urg_sc = _v4_se_asia_vp_and_urg(state, player, profile)[1] if profile.engine_v4 else 0.0
        is_remove_opp = (kind in ("wipe_side", "wipe_multi")) or (
            kind == "multi_mod" and dec.meta.get("delta", 1) < 0 and dec.meta.get("target_side") == opp
        )
        for a in legal:
            if a == ACT_CONFIRM_DONE:
                scores[a] = 2.5 if (kind == "destalin_remove" and dec.meta.get("removed", 0) >= 4) else -4.0
            elif is_country_action(a):
                cid = action_to_country_idx(a)
                c = COUNTRIES[cid]
                ctrl = get_country_controller(state, cid)
                bg_b = 5.0 if is_battleground(state, cid) else 0.0
                urg = reg_urg[c.region]
                if kind == "destalin_remove":
                    # Take surplus USSR influence from non-BGs / overprotected EE (never break BG control!)
                    surplus = int(state.influence[Side.USSR, cid]) - int(state.influence[Side.US, cid]) - c.stability
                    s = 3.0 - bg_b + float(state.influence[Side.USSR, cid]) * 0.5
                    if ctrl == Side.USSR and surplus <= 0:
                        s -= 8.0
                    scores[a] = s
                elif is_remove_opp:
                    # Voice of America / Truman / Suez / SocGov / EE Unrest: maximize breaking enemy BG control!
                    opp_inf = int(state.influence[opp, cid])
                    my_inf = int(state.influence[player, cid])
                    breaks_ctrl = ctrl == opp and ((opp_inf - 1 - my_inf) < c.stability or kind in ("wipe_side", "wipe_multi"))
                    s = (bg_b + (5.0 if breaks_ctrl else 1.0) + 0.6 * min(opp_inf, 5)) * urg
                    scores[a] = s
                elif kind == "brush_war":
                    pen = sum(1 for nb in ADJACENCY[cid] if get_country_controller(state, nb) == opp)
                    win_prob = max(0.0, (4.0 - pen) / 6.0)
                    th_b = (2.5 * se_urg_sc) if (profile.engine_v4 and cid == _THAILAND_CID) else 0.0
                    scores[a] = win_prob * (bg_b + (4.5 if ctrl == opp else 1.5)) * urg + th_b - 2.0 * pen
                elif kind == "double_ussr":
                    scores[a] = (bg_b + float(state.influence[Side.USSR, cid]) * 1.5) * urg
                elif kind == "cancel_cmc_country":
                    scores[a] = -bg_b - (4.0 if ctrl == player and (state.influence[player, cid] - 2 - state.influence[opp, cid]) < c.stability else 0.0)
                else:
                    if profile.engine_v4:
                        scores[a] = _v4_influence_value(state, player, cid, 2, reg_eval, reg_urg, se_urg_sc, profile)
                    else:
                        scores[a] = _v3_influence_marginal_value(state, player, cid, 2, reg_eval, reg_urg, profile)

    elif dt == DecisionType.CARD_SELECT_CARD:
        kind = dec.meta.get("kind")
        for a in legal:
            if a == ACT_CONFIRM_DONE:
                scores[a] = 2.5 if kind in ("ask_not", "tehran_discard", "star_wars", "space6_discard") else -2.0
            elif is_card_action(a):
                cidx = action_to_card_idx(a)
                card = CARDS[cidx]
                if kind == "star_wars":
                    # CRITICAL FIX: NEVER pick a DEFCON-dropping card at DEFCON 2!
                    if card.side != Side.US and card.side != Side.NEUTRAL:
                        scores[a] = -100.0
                    elif state.defcon <= 2 and card.card_num in (_DEFCON_DROP_CARD_NUMS | {20, 45, 46}):
                        scores[a] = -120.0
                    elif card.card_num == 100 and state.defcon == 2 and my_vp >= 7:
                        scores[a] = 500.0
                    else:
                        ev_v = _event_value(state, player, cidx) if is_event_playable(state, player, cidx) else -20.0
                        scores[a] = ev_v + (2.0 if card.side == Side.US else 0.0)
                elif kind == "un_intervention":
                    # Always pair UN Intervention with the MOST fatal / toxic opponent card first!
                    if state.defcon <= 2 and _v3_is_fatal_opp_defcon2_card(state, player, cidx):
                        scores[a] = 100.0 + float(card.ops)
                    elif card.card_num in _TOXIC_OPP_EVENTS:
                        scores[a] = 30.0 + float(card.ops)
                    else:
                        scores[a] = float(card.ops)
                elif kind == "aldrich_ames":
                    us_holds_d2_bomb = any(CARDS[c].card_num in (62, 50) for c in state.hands[Side.US])
                    if card.card_num == 32 and us_holds_d2_bomb:
                        scores[a] = 80.0  # Strip UN Intervention so US cannot disarm Lone Gunman / WWBY!
                    elif card.card_num == 100 and my_vp <= -6:
                        scores[a] = 50.0  # Strip Wargames!
                    elif card.is_scoring:
                        reg = _SCORING_CARD_REGION.get(card.card_num)
                        ev = evaluate_region(state, reg, apply_shuttle=True, for_scoring=True) if reg else {"net_vp": 0}
                        scores[a] = 25.0 + float(ev["net_vp"]) if ev["net_vp"] > 0 else -5.0
                    else:
                        scores[a] = (12.0 if card.side == Side.US else 4.0) + float(card.ops)
                elif kind == "salt_retrieve":
                    if card.card_num == 100 and my_vp >= 6:
                        scores[a] = 50.0
                    elif ninja > 0.0 and card.card_num in (40, 31, 42, 44, 46, 67, 98) and card.side != opp:
                        scores[a] = 22.0 + float(card.ops)
                    elif card.side == player or card.card_num in _SALT_PRIORITY_CARDS:
                        scores[a] = 12.0 + float(card.ops) + (3.0 if card.card_num in _SALT_PRIORITY_CARDS else 0.0)
                    else:
                        scores[a] = float(card.ops)
                elif kind in ("blockade", "latam_debt", "quagmire_discard", "bear_trap_discard"):
                    # Discard opponent's toxic/fatal cards first (never discard own high-value events!)
                    if card.side == opp and _v3_is_fatal_opp_defcon2_card(state, player, cidx):
                        scores[a] = 30.0
                    elif card.side == opp:
                        scores[a] = 15.0 + (4.0 if card.card_num in _TOXIC_OPP_EVENTS else 0.0)
                    elif card.side == Side.NEUTRAL:
                        scores[a] = 5.0 - 0.5 * card.ops
                    else:
                        scores[a] = -float(card.ops)
                elif kind == "space6_discard":
                    scores[a] = 20.0 if _v3_is_fatal_opp_defcon2_card(state, player, cidx) else (10.0 if card.side == opp else -5.0)
                elif kind == "missile_envy_give":
                    # Instant DEFCON-1 kill: hand opponent a tied card whose event drops DEFCON on THEIR phasing AR!
                    me_kills_opp = state.defcon <= 2 and (
                        card.card_num == 20
                        or (opp == Side.USSR and card.card_num == 50)
                        or (opp == Side.US and card.card_num in (4, 89))
                    )
                    if me_kills_opp:
                        scores[a] = 500.0
                    else:
                        scores[a] = 6.0 if card.side == player else (3.0 if card.side == Side.NEUTRAL else -6.0)
                elif kind == "ask_not":
                    scores[a] = 10.0 if (card.side == opp and not card.is_scoring) else (3.0 if card.ops <= 1 and not card.is_scoring else -6.0)
                elif kind == "tehran_discard":
                    scores[a] = (10.0 + float(card.ops)) if card.side == opp else -6.0
                else:
                    scores[a] = float(card.ops)

    elif dt == DecisionType.CARD_SELECT_REGION:
        # Chernobyl: block whichever live-scoring region USSR threatens most!
        reg_urg = _v3_region_urgency(state, player, profile)
        for a in legal:
            if is_region_action(a):
                reg = action_to_region(a)
                ev = evaluate_region(state, reg, apply_shuttle=True, for_scoring=True)
                ussr_bg = ev["ussr_bg"]
                scores[a] = (3.0 + float(ussr_bg) * 1.5 + (3.0 if reg == Region.EUROPE else 0.0)) * reg_urg[reg]

    elif dt == DecisionType.CARD_YES_NO:
        kind = dec.meta.get("kind")
        if kind == "grain_sales":
            peek = dec.meta.get("peek_card")
            if peek is not None:
                pcard = CARDS[peek]
                ars_left_gs = max(0, state.max_ars_this_turn() - state.action_round)
                if state.defcon <= 2 and pcard.card_num in (4, 50, 89, 20):
                    # NEVER trigger a DEFCON-dropping card on US's own phasing AR at DEFCON 2!
                    scores[ACT_CHOICE_YES] = -120.0
                    scores[ACT_CHOICE_NO] = 20.0
                elif pcard.side == Side.USSR and pcard.defcon_suicide_risk and state.defcon <= 2:
                    scores[ACT_CHOICE_YES] = -100.0
                    scores[ACT_CHOICE_NO] = 10.0
                elif ninja > 0.0 and state.defcon <= 2 and pcard.card_num in (26, 96) and ars_left_gs >= 1 and len(state.hands[Side.USSR]) <= ars_left_gs + 1:
                    # DEFCON Ninja trap: return CIA Created / Tear Down back into USSR's tight hand & take 2 Ops!
                    scores[ACT_CHOICE_YES] = -20.0
                    scores[ACT_CHOICE_NO] = 16.0
                elif pcard.side == Side.US or pcard.is_scoring or pcard.ops >= 3:
                    scores[ACT_CHOICE_YES] = 8.0
                    scores[ACT_CHOICE_NO] = 2.0
                else:
                    scores[ACT_CHOICE_YES] = 2.0
                    scores[ACT_CHOICE_NO] = 4.0
        elif kind == "coup_or_realign":
            # At DEFCON 3+, Coup is great (steals DEFCON-2); at DEFCON 2, Realign (No) avoids BG suicide!
            safe_coup = state.defcon > 2 or (player == Side.US and "nuclear_subs_us" in state.effects)
            scores[ACT_CHOICE_YES] = 6.0 if safe_coup else -5.0
            scores[ACT_CHOICE_NO] = 1.0 if safe_coup else 6.0
        elif kind == "olympic_games":
            # Boycott (NO) at DEFCON 2 when opponent is phasing = instant trap win! Otherwise participate if DEFCON 2!
            if state.defcon <= 2:
                scores[ACT_CHOICE_YES] = -100.0 if is_opp_phasing else 10.0
                scores[ACT_CHOICE_NO] = 100.0 if is_opp_phasing else -100.0
            else:
                scores[ACT_CHOICE_YES] = 3.0
                scores[ACT_CHOICE_NO] = 1.0
        else:
            return heuristic_action_scores(state)

    elif dt == DecisionType.CARD_SELECT_DEFCON:
        for a in legal:
            if is_defcon_action(a):
                lvl = action_to_defcon(a)
                if lvl == 1:
                    scores[a] = 500.0 if is_opp_phasing else -120.0
                elif lvl == 2:
                    scores[a] = -10.0 if i_am_vulnerable_d2 else (12.0 if (ninja > 0.0 and unseen_bombs > 0) else 5.0)
                elif lvl == 3 and i_am_vulnerable_d2:
                    scores[a] = 10.0  # Give ourselves DEFCON 3 breathing room to dump our own fatal card!
                else:
                    scores[a] = 2.0

    else:
        return heuristic_action_scores(state)

    vals = np.array([scores[a] for a in legal], dtype=np.float64)
    vals -= vals.max()
    probs = np.exp(vals)
    probs /= probs.sum()
    ranked = sorted(zip(legal, probs.tolist()), key=lambda x: x[1], reverse=True)
    return ranked[0][0], ranked[:5]


def heuristic_v3_action_scores(state: GameState) -> Tuple[int, List[Tuple[int, float]]]:
    """Alias for the strictly held-out Balanced Grandmaster benchmark (`heldout_gm`)."""
    return style_bot_action_scores(state, HELDOUT_STYLE_BOT)
