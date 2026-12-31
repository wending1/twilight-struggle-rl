"""All 110 Twilight Struggle (Deluxe + Optional) Card Event Scripts & Sub-Decision Handlers.

Cleanly separated from `engine/fsm.py` with zero circular imports:
  - `is_event_playable(state, player, card_idx)` — precondition & prevention checks
  - `trigger_card_event(state, rng, card_idx, triggering_player, dispose_after)` — card dispatch
  - `handle_event_decision(state, rng, dec, action_id)` — CARD_SELECT_* / CARD_YES_NO resolution
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from encoding.action_space import (
    ACT_CHOICE_YES,
    ACT_CONFIRM_DONE,
    action_to_card_idx,
    action_to_country_idx,
    action_to_defcon,
    action_to_region,
)
from engine.board import (
    ADJACENCY,
    COUNTRIES,
    COUNTRY_BY_NAME,
    EAST_EUROPE_COUNTRIES,
    NUM_COUNTRIES,
    REGION_COUNTRIES,
    SE_ASIA_COUNTRIES,
    WEST_EUROPE_COUNTRIES,
    Region,
    Side,
)
from engine.cards import CARDS, Era
from engine.rules import (
    adjust_vp,
    advance_space_race,
    degrade_defcon,
    dispose_card,
    draw_one_card,
    effective_card_ops,
    effective_event_ops,
    evaluate_region,
    get_country_controller,
    improve_defcon,
    is_battleground,
    legal_coup_targets,
    legal_realign_targets,
    push_ops_decision,
    resolve_coup,
    score_region,
    score_se_asia,
    set_defcon,
)
from engine.state import DecisionType, GamePhase, GameState, PendingDecision, WinReason

WAR_CARD_NUMS = frozenset((11, 13, 24, 36, 102))
CMC_CARD_IDX = next(i for i, c in enumerate(CARDS) if c.card_num == 40)
CHE_CARD_IDX = next(i for i, c in enumerate(CARDS) if c.card_num == 107)
GRAIN_SALES_CARD_IDX = next(i for i, c in enumerate(CARDS) if c.card_num == 67)

EventFn = Callable[[GameState, np.random.Generator, int, Side, Side, bool], bool]
_EVENT_REGISTRY: Dict[int, EventFn] = {}


def apply_flower_power_if_us_war(state: GameState, player: Side, card_idx: int) -> bool:
    """Award USSR +2 VP under Flower Power whenever US plays a War card (Event or Ops, never Space Race).
    Per Official GMT FAQ, Arab-Israeli War (#13) does NOT trigger Flower Power once Camp David Accords is active.
    Returns True if game_over was triggered.
    """
    if player != Side.US or "flower_power" not in state.effects or state.game_over:
        return state.game_over
    cnum = CARDS[card_idx].card_num
    if cnum not in WAR_CARD_NUMS:
        return False
    if cnum == 13 and "camp_david_accords" in state.effects:
        return False
    adjust_vp(state, -2, f"Flower Power ({CARDS[card_idx].name})")
    return state.game_over


def cmc_cancel_countries(state: GameState, player: Side) -> List[int]:
    """Return countries from which `player` can remove 2 influence to cancel Cuban Missile Crisis."""
    if player == Side.US and "cuban_missile_on_us" in state.effects:
        return [
            c
            for c in (COUNTRY_BY_NAME["West Germany"], COUNTRY_BY_NAME["Turkey"])
            if state.influence[Side.US, c] >= 2
        ]
    if player == Side.USSR and "cuban_missile_on_ussr" in state.effects:
        cuba = COUNTRY_BY_NAME["Cuba"]
        return [cuba] if state.influence[Side.USSR, cuba] >= 2 else []
    return []


def execute_coup_and_followup(
    st: GameState,
    rng: np.random.Generator,
    player: Side,
    cid: int,
    coup_ops: int,
    is_free: bool,
    che_first: bool,
    card_idx: Optional[int],
    dispose_after: bool,
    remove_after: bool,
) -> None:
    """Resolve a coup, handle Che's 2nd-coup follow-up (different non-BG, no double MilOps), and dispose card."""
    removed = resolve_coup(st, rng, player, cid, coup_ops, is_free=is_free)
    if not st.game_over and che_first and removed > 0:
        che_regions = [Region.CENTRAL_AMERICA, Region.SOUTH_AMERICA, Region.AFRICA]
        if legal_coup_targets(
            st, Side.USSR, allowed_regions=che_regions, excluded_countries=[cid], non_bg_only=True
        ):
            st.decision_stack.append(
                PendingDecision(
                    decision_type=DecisionType.CHOOSE_COUP_TARGET,
                    player=Side.USSR,
                    card_idx=CHE_CARD_IDX,
                    ops_remaining=coup_ops,
                    prompt="Che (2nd Coup): Select a DIFFERENT non-BG country in CA/SA/Africa",
                    meta={
                        "is_free": True,  # 2nd Che coup does NOT grant MilOps a second time (Official FAQ)
                        "allowed_regions": che_regions,
                        "excluded_countries": [cid],
                        "non_bg_only": True,
                        "optional": True,
                    },
                )
            )
    if dispose_after and card_idx is not None:
        dispose_card(st, card_idx, remove=remove_after)


def register_event(cnum: int) -> Callable[[EventFn], EventFn]:
    """Register an event handler for card number `cnum`.
    Handler returns True if it already handled card disposal (skipping default dispose_card).
    """
    def _wrap(fn: EventFn) -> EventFn:
        _EVENT_REGISTRY[cnum] = fn
        return fn
    return _wrap


def is_event_playable(state: GameState, player: Side, card_idx: int) -> bool:
    """Check prerequisite & prevention rules for specific cards."""
    cnum = CARDS[card_idx].card_num
    if cnum == 7 and "iron_lady" in state.effects:  # Socialist Governments
        return False
    if cnum == 13 and "camp_david_accords" in state.effects:  # Arab-Israeli War
        return False
    if cnum == 21 and "nato_enabled" not in state.effects:  # NATO
        return False
    if cnum == 32:  # UN Intervention: banned in Headline Phase & requires opponent non-scoring card in hand
        if state.phase == GamePhase.HEADLINE:
            return False
        opp = player.opponent()
        if not any(CARDS[c].side == opp and not CARDS[c].is_scoring for c in state.hands[player]):
            return False
    if cnum == 55 and "tear_down_wall" in state.effects:  # Willy Brandt prevented by Tear Down This Wall
        return False
    if cnum == 56 and "awacs_no_muslim_rev" in state.effects:  # Muslim Revolution
        return False
    if cnum == 59 and "evil_empire" in state.effects:  # Flower Power prevented by Evil Empire
        return False
    if cnum == 61 and "north_sea_oil_no_opec" in state.effects:  # OPEC
        return False
    if cnum == 80 and state.space_race[player] >= state.space_race[player.opponent()]:  # One Small Step requires behind on Space
        return False
    if cnum == 85 and state.space_race[Side.US] <= state.space_race[Side.USSR]:  # Star Wars requires US space lead
        return False
    if cnum == 100 and state.defcon != 2:  # Wargames
        return False
    if cnum == 101 and "john_paul_ii" not in state.effects:  # Solidarity
        return False
    if cnum == 104 and state.war_stage == Era.LATE_WAR:  # Cambridge Five
        return False
    if cnum == 108:  # Our Man in Tehran requires US control of at least 1 Middle East country
        if not any(get_country_controller(state, c) == Side.US for c in REGION_COUNTRIES[Region.MIDDLE_EAST]):
            return False
    return True


def push_multi_country_mod(
    state: GameState,
    player: Side,
    amount: int,
    max_per_country: int,
    delta: int,
    target_side: Side,
    pool: List[int],
    prompt: str,
    allow_done: bool = False,
    max_countries: Optional[int] = None,
    min_required: Optional[int] = None,
    card_idx: Optional[int] = None,
) -> None:
    valid = [c for c in pool if (delta > 0 or state.influence[target_side, c] > 0)]
    if not valid or amount <= 0:
        return
    state.decision_stack.append(
        PendingDecision(
            decision_type=DecisionType.CARD_SELECT_COUNTRY,
            player=player,
            card_idx=card_idx,
            ops_remaining=amount,
            prompt=prompt,
            meta={
                "kind": "multi_mod",
                "delta": delta,
                "target_side": target_side,
                "max_per_country": max_per_country,
                "max_countries": max_countries,
                "min_required": min_required,
                "placed_count": 0,
                "counts": {},
                "pool": list(pool),
                "valid_countries": valid,
                "allow_done": allow_done,
            },
        )
    )


def resolve_war_card(
    state: GameState,
    rng: np.random.Generator,
    attacker: Side,
    target_cid: int,
    threshold: int,
    vp_reward: int,
    include_self: bool = False,
    milops_gain: int = 2,
) -> None:
    defender = attacker.opponent()
    state.milops[attacker] = min(5, state.milops[attacker] + milops_gain)
    roll = int(rng.integers(1, 7))
    pen = sum(1 for nb in ADJACENCY[target_cid] if get_country_controller(state, nb) == defender)
    if include_self and get_country_controller(state, target_cid) == defender:
        pen += 1
    if roll - pen >= threshold:
        adjust_vp(state, vp_reward if attacker == Side.US else -vp_reward, f"War in {COUNTRIES[target_cid].name}")
        amt = int(state.influence[defender, target_cid])
        state.influence[defender, target_cid] = 0
        state.influence[attacker, target_cid] += amt
        state.event_log.append(
            f"{attacker.name} wins war in {COUNTRIES[target_cid].name} (roll {roll}-{pen}>={threshold})"
        )
    else:
        state.event_log.append(
            f"{attacker.name} loses war in {COUNTRIES[target_cid].name} (roll {roll}-{pen}<{threshold})"
        )


# ------------------------------------------------------------------
# Data-Driven Simple Events (Pure Flag-Only & Static Board/VP/Flag)
# ------------------------------------------------------------------
_FLAG_ONLY_EVENTS: Dict[int, Tuple[str, ...]] = {
    21: ("nato_active",),
    25: ("containment_us",),
    35: ("formosan_resolution",),
    41: ("nuclear_subs_us",),
    44: ("bear_trap_ussr",),
    51: ("brezhnev_ussr",),
    86: ("north_sea_oil_ar8", "north_sea_oil_no_opec"),
    93: ("iran_contra_us",),
    106: ("norad_active",),
    109: ("yuri_samantha",),
}


def _apply_static_board_event(st: GameState, cnum: int) -> bool:
    """Handle pure non-interactive board/VP/flag events. Returns True if matched."""
    if cnum == 8:  # Fidel
        cuba = COUNTRY_BY_NAME["Cuba"]
        st.influence[Side.US, cuba] = 0
        st.influence[Side.USSR, cuba] = max(int(st.influence[Side.USSR, cuba]), COUNTRIES[cuba].stability)
    elif cnum == 9:  # Vietnam Revolts
        st.influence[Side.USSR, COUNTRY_BY_NAME["Vietnam"]] += 2
        st.effects.add("vietnam_revolts")
    elif cnum == 12:  # Romanian Abdication
        rom = COUNTRY_BY_NAME["Romania"]
        st.influence[Side.US, rom] = 0
        st.influence[Side.USSR, rom] = max(int(st.influence[Side.USSR, rom]), COUNTRIES[rom].stability)
    elif cnum == 15:  # Nasser
        eg = COUNTRY_BY_NAME["Egypt"]
        st.influence[Side.USSR, eg] += 2
        st.influence[Side.US, eg] = int(st.influence[Side.US, eg]) // 2
    elif cnum == 17:  # De Gaulle Leads France
        fr = COUNTRY_BY_NAME["France"]
        st.influence[Side.US, fr] = max(0, int(st.influence[Side.US, fr]) - 2)
        st.influence[Side.USSR, fr] += 1
        st.effects.add("de_gaulle_france")
    elif cnum == 27:  # US/Japan Mutual Defense Pact
        jp = COUNTRY_BY_NAME["Japan"]
        need = int(st.influence[Side.USSR, jp]) + COUNTRIES[jp].stability
        st.influence[Side.US, jp] = max(int(st.influence[Side.US, jp]), need)
        st.effects.add("us_japan_pact")
    elif cnum == 52:  # Portuguese Empire Crumbles
        st.influence[Side.USSR, COUNTRY_BY_NAME["Angola"]] += 2
        st.influence[Side.USSR, COUNTRY_BY_NAME["SE African States"]] += 2
    elif cnum == 54:  # Allende
        st.influence[Side.USSR, COUNTRY_BY_NAME["Chile"]] += 2
    elif cnum == 55:  # Willy Brandt (prevented by Tear Down This Wall)
        if "tear_down_wall" not in st.effects:
            adjust_vp(st, -1, "Willy Brandt")
            st.influence[Side.USSR, COUNTRY_BY_NAME["West Germany"]] += 1
            st.effects.add("willy_brandt_wger")
    elif cnum == 64:  # Panama Canal Returned
        for n in ("Panama", "Costa Rica", "Venezuela"):
            st.influence[Side.US, COUNTRY_BY_NAME[n]] += 1
    elif cnum == 65:  # Camp David Accords
        adjust_vp(st, 1, "Camp David Accords")
        for n in ("Israel", "Jordan", "Egypt"):
            st.influence[Side.US, COUNTRY_BY_NAME[n]] += 1
        st.effects.add("camp_david_accords")
    elif cnum == 68:  # John Paul II
        pol = COUNTRY_BY_NAME["Poland"]
        st.influence[Side.USSR, pol] = max(0, int(st.influence[Side.USSR, pol]) - 2)
        st.influence[Side.US, pol] += 1
        st.effects.add("john_paul_ii")
    elif cnum == 72:  # Sadat Expels Soviets
        eg = COUNTRY_BY_NAME["Egypt"]
        st.influence[Side.USSR, eg] = 0
        st.influence[Side.US, eg] += 1
    elif cnum == 82:  # Iranian Hostage Crisis
        ir = COUNTRY_BY_NAME["Iran"]
        st.influence[Side.US, ir] = 0
        st.influence[Side.USSR, ir] += 2
        st.effects.add("iranian_hostage")
    elif cnum == 83:  # The Iron Lady
        st.influence[Side.USSR, COUNTRY_BY_NAME["Argentina"]] += 1
        st.influence[Side.USSR, COUNTRY_BY_NAME["UK"]] = 0
        adjust_vp(st, 1, "The Iron Lady")
        st.effects.add("iron_lady")
    elif cnum == 97:  # An Evil Empire
        adjust_vp(st, 1, "An Evil Empire")
        st.effects.add("evil_empire")
        st.effects.discard("flower_power")
    elif cnum == 101:  # Solidarity
        st.influence[Side.US, COUNTRY_BY_NAME["Poland"]] += 3
    elif cnum == 110:  # AWACS (Optional)
        st.influence[Side.US, COUNTRY_BY_NAME["Saudi Arabia"]] += 2
        st.effects.add("awacs_no_muslim_rev")
    else:
        return False
    return True


# ------------------------------------------------------------------
# Registered Interactive & Dynamic Event Handlers
# ------------------------------------------------------------------
@register_event(4)
def _ev_duck_and_cover(st, rng, card_idx, trig, actor, disp):
    degrade_defcon(st, 1, "Duck and Cover")
    if not st.game_over:
        adjust_vp(st, 5 - st.defcon, "Duck and Cover")
    return False


def _clear_me_flag_if_lost(st: GameState, side: Side, cidx: int) -> None:
    if CARDS[cidx].card_num == 49:
        st.effects.discard("missile_envy_on_us" if side == Side.US else "missile_envy_on_ussr")


@register_event(5)
def _ev_five_year_plan(st, rng, card_idx, trig, actor, disp):
    if st.hands[Side.USSR]:
        pick = int(rng.choice(st.hands[Side.USSR]))
        st.hands[Side.USSR].remove(pick)
        _clear_me_flag_if_lost(st, Side.USSR, pick)
        st.known_opp_cards[Side.US].discard(pick)
        st.event_log.append(f"Five Year Plan discarded {CARDS[pick].name} from USSR hand.")
        if CARDS[pick].side == Side.US and is_event_playable(st, Side.US, pick):
            st.resolving_cards.append(pick)
            # Defer disposing FYP until AFTER triggered US event completes (so Star Wars can't re-pick FYP!)
            if disp:
                st.decision_stack.append(
                    PendingDecision(
                        decision_type=DecisionType.NONE,
                        player=Side.US,
                        card_idx=card_idx,
                        meta={"deferred_dispose": True, "remove": CARDS[card_idx].remove_after_event},
                    )
                )
            trigger_card_event(st, rng, pick, triggering_player=Side.US, dispose_after=True)
            return True
        dispose_card(st, pick, remove=False)
    return False


@register_event(7)
def _ev_socialist_govs(st, rng, card_idx, trig, actor, disp):
    push_multi_country_mod(
        st, Side.USSR, 3, 2, -1, Side.US, WEST_EUROPE_COUNTRIES,
        "Socialist Governments: Remove US inf in Western Europe", card_idx=card_idx,
    )
    return False


@register_event(10)
def _ev_blockade(st, rng, card_idx, trig, actor, disp):
    valid = [c for c in st.hands[Side.US] if effective_card_ops(st, Side.US, c) >= 3]
    if valid:
        st.decision_stack.append(
            PendingDecision(
                decision_type=DecisionType.CARD_SELECT_CARD,
                player=Side.US,
                card_idx=card_idx,
                prompt="Blockade: Discard a 3+ Ops card (or Done to lose all US inf in West Germany)",
                meta={"kind": "blockade", "valid_cards": valid, "allow_done": True},
            )
        )
    else:
        st.influence[Side.US, COUNTRY_BY_NAME["West Germany"]] = 0
        st.event_log.append("Blockade: US has no 3+ Ops card -> West Germany US influence wiped!")
    return False


@register_event(11)
def _ev_korean_war(st, rng, card_idx, trig, actor, disp):
    resolve_war_card(st, rng, Side.USSR, COUNTRY_BY_NAME["South Korea"], threshold=4, vp_reward=2)
    return False


@register_event(13)
def _ev_arab_israeli(st, rng, card_idx, trig, actor, disp):
    resolve_war_card(st, rng, Side.USSR, COUNTRY_BY_NAME["Israel"], threshold=4, vp_reward=2, include_self=True)
    return False


@register_event(14)
def _ev_comecon(st, rng, card_idx, trig, actor, disp):
    pool = [c for c in EAST_EUROPE_COUNTRIES if get_country_controller(st, c) != Side.US]
    push_multi_country_mod(st, Side.USSR, 4, 1, +1, Side.USSR, pool, "Comecon: Add 1 USSR inf (4 EE countries)", card_idx=card_idx)
    return False


@register_event(16)
def _ev_warsaw_pact(st, rng, card_idx, trig, actor, disp):
    st.effects.add("nato_enabled")
    us_ee = [c for c in EAST_EUROPE_COUNTRIES if st.influence[Side.US, c] > 0]
    if us_ee:
        st.decision_stack.append(
            PendingDecision(
                decision_type=DecisionType.CARD_YES_NO,
                player=Side.USSR,
                card_idx=card_idx,
                prompt="Warsaw Pact: Remove all US inf in 4 EE countries (Yes) OR add 5 USSR inf in EE (No)?",
                meta={"kind": "warsaw_pact"},
            )
        )
    else:
        push_multi_country_mod(
            st, Side.USSR, 5, 2, +1, Side.USSR, EAST_EUROPE_COUNTRIES,
            "Warsaw Pact: Add 5 USSR inf in EE (max 2/country)", allow_done=False, card_idx=card_idx,
        )
    return False


@register_event(18)
def _ev_nazi_scientist(st, rng, card_idx, trig, actor, disp):
    advance_space_race(st, actor, steps=1, award_only_final=False, reason="Captured Nazi Scientist")
    return False


@register_event(19)
def _ev_truman(st, rng, card_idx, trig, actor, disp):
    pool = [
        c
        for c in REGION_COUNTRIES[Region.EUROPE]
        if get_country_controller(st, c) == Side.NEUTRAL and st.influence[Side.USSR, c] > 0
    ]
    if pool:
        st.decision_stack.append(
            PendingDecision(
                decision_type=DecisionType.CARD_SELECT_COUNTRY,
                player=Side.US,
                card_idx=card_idx,
                prompt="Truman Doctrine: Remove all USSR inf from an uncontrolled European country",
                meta={"kind": "wipe_side", "target_side": Side.USSR, "valid_countries": pool, "allow_done": False},
            )
        )
    return False


@register_event(20)
def _ev_olympic_games(st, rng, card_idx, trig, actor, disp):
    st.decision_stack.append(
        PendingDecision(
            decision_type=DecisionType.CARD_YES_NO,
            player=actor.opponent(),
            card_idx=card_idx,
            prompt=f"Olympic Games: Participate (Yes) or Boycott (No: DEFCON -1, {actor.name} gets 4 Ops)?",
            meta={"kind": "olympic_games", "sponsor": actor},
        )
    )
    return False


@register_event(22)
def _ev_independent_reds(st, rng, card_idx, trig, actor, disp):
    cands = [
        COUNTRY_BY_NAME[n]
        for n in ("Yugoslavia", "Romania", "Bulgaria", "Hungary", "Czechoslovakia")
        if st.influence[Side.USSR, COUNTRY_BY_NAME[n]] > st.influence[Side.US, COUNTRY_BY_NAME[n]]
    ]
    if cands:
        st.decision_stack.append(
            PendingDecision(
                decision_type=DecisionType.CARD_SELECT_COUNTRY,
                player=Side.US,
                card_idx=card_idx,
                prompt="Independent Reds: Match USSR influence in one country",
                meta={"kind": "match_opp", "valid_countries": cands, "allow_done": False},
            )
        )
    return False


@register_event(23)
def _ev_marshall_plan(st, rng, card_idx, trig, actor, disp):
    st.effects.add("nato_enabled")
    pool = [c for c in WEST_EUROPE_COUNTRIES if get_country_controller(st, c) != Side.USSR]
    push_multi_country_mod(st, Side.US, 7, 1, +1, Side.US, pool, "Marshall Plan: Add 1 US inf (7 WE countries)", card_idx=card_idx)
    return False


@register_event(24)
def _ev_indo_pak(st, rng, card_idx, trig, actor, disp):
    st.decision_stack.append(
        PendingDecision(
            decision_type=DecisionType.CARD_YES_NO,
            player=actor,
            card_idx=card_idx,
            prompt="Indo-Pakistani War: Invade Pakistan (Yes) or India (No)?",
            meta={"kind": "indo_pak", "actor": actor},
        )
    )
    return False


@register_event(26)
def _ev_cia_created(st, rng, card_idx, trig, actor, disp):
    st.effects.add("cia_hand_revealed")
    st.known_opp_cards[Side.US].update(st.hands[Side.USSR])
    ops = effective_event_ops(st, Side.US, 1)
    push_ops_decision(st, Side.US, ops, card_idx=card_idx, dispose_after=False)
    return False


@register_event(28)
def _ev_suez_crisis(st, rng, card_idx, trig, actor, disp):
    pool = [COUNTRY_BY_NAME["France"], COUNTRY_BY_NAME["UK"], COUNTRY_BY_NAME["Israel"]]
    push_multi_country_mod(st, Side.USSR, 4, 2, -1, Side.US, pool, "Suez Crisis: Remove 4 US inf (France/UK/Israel)", card_idx=card_idx)
    return False


@register_event(29)
def _ev_ee_unrest(st, rng, card_idx, trig, actor, disp):
    amt = 2 if st.war_stage == Era.LATE_WAR else 1
    pool = [c for c in EAST_EUROPE_COUNTRIES if st.influence[Side.USSR, c] > 0]
    push_multi_country_mod(
        st, Side.US, 3 * amt, amt, -1, Side.USSR, pool,
        "East European Unrest: Remove USSR inf in EE", max_countries=3, card_idx=card_idx,
    )
    return False


@register_event(30)
def _ev_decolonization(st, rng, card_idx, trig, actor, disp):
    pool = REGION_COUNTRIES[Region.AFRICA] + SE_ASIA_COUNTRIES
    push_multi_country_mod(
        st, Side.USSR, 4, 1, +1, Side.USSR, pool,
        "Decolonization: Add 1 USSR inf (4 Africa/SE Asia countries)", card_idx=card_idx,
    )
    return False


@register_event(31)
def _ev_red_scare(st, rng, card_idx, trig, actor, disp):
    st.effects.add("red_scare_on_ussr" if actor == Side.US else "red_scare_on_us")
    return False


@register_event(32)
def _ev_un_intervention(st, rng, card_idx, trig, actor, disp):
    if actor == Side.US:
        st.effects.discard("we_will_bury_you_pending")
    if "u2_incident_turn" in st.effects:
        st.effects.discard("u2_incident_turn")
        adjust_vp(st, -1, "U2 Incident (UN Intervention played)")
        if st.game_over:
            return False
    opp = actor.opponent()
    opp_cards = [c for c in st.hands[actor] if CARDS[c].side == opp and not CARDS[c].is_scoring]
    if opp_cards:
        st.decision_stack.append(
            PendingDecision(
                decision_type=DecisionType.CARD_SELECT_CARD,
                player=actor,
                card_idx=card_idx,
                prompt="UN Intervention: Select an opponent event card to play for Ops (event cancelled)",
                meta={"kind": "un_intervention", "valid_cards": opp_cards, "allow_done": False},
            )
        )
    return False


@register_event(33)
def _ev_destalinization(st, rng, card_idx, trig, actor, disp):
    # Proper 2-step reallocation: remove up to 4 existing USSR inf first, then place that exact count
    rem_pool = [i for i in range(NUM_COUNTRIES) if st.influence[Side.USSR, i] > 0]
    if rem_pool:
        st.decision_stack.append(
            PendingDecision(
                decision_type=DecisionType.CARD_SELECT_COUNTRY,
                player=Side.USSR,
                card_idx=card_idx,
                ops_remaining=4,
                prompt="De-Stalinization (Step 1): Remove up to 4 USSR inf to reallocate (or Done)",
                meta={"kind": "destalin_remove", "removed": 0, "valid_countries": rem_pool, "allow_done": True},
            )
        )
    return False


@register_event(34)
def _ev_nuclear_test_ban(st, rng, card_idx, trig, actor, disp):
    pts = max(0, st.defcon - 2)
    adjust_vp(st, pts if actor == Side.US else -pts, "Nuclear Test Ban")
    improve_defcon(st, 2, "Nuclear Test Ban")
    return False


@register_event(36)
def _ev_brush_war(st, rng, card_idx, trig, actor, disp):
    cands = [
        i
        for i in range(NUM_COUNTRIES)
        if COUNTRIES[i].stability <= 2
        and not (
            actor == Side.USSR
            and COUNTRIES[i].region == Region.EUROPE
            and "nato_active" in st.effects
            and get_country_controller(st, i) == Side.US
        )
    ]
    if cands:
        st.decision_stack.append(
            PendingDecision(
                decision_type=DecisionType.CARD_SELECT_COUNTRY,
                player=actor,
                card_idx=card_idx,
                prompt="Brush War: Select a Stability 1-2 country to attack (roll 3-6 wins +1 VP)",
                meta={"kind": "brush_war", "valid_countries": cands, "allow_done": False},
            )
        )
    return False


@register_event(39)
def _ev_arms_race(st, rng, card_idx, trig, actor, disp):
    opp = actor.opponent()
    if st.milops[actor] > st.milops[opp]:
        pts = 3 if st.milops[actor] >= st.defcon else 1
        adjust_vp(st, pts if actor == Side.US else -pts, "Arms Race")
    return False


@register_event(40)
def _ev_cuban_missile(st, rng, card_idx, trig, actor, disp):
    set_defcon(st, 2, "Cuban Missile Crisis")
    st.effects.add("cuban_missile_on_ussr" if actor == Side.US else "cuban_missile_on_us")
    return False


@register_event(42)
def _ev_quagmire(st, rng, card_idx, trig, actor, disp):
    st.effects.add("quagmire_us")
    st.effects.discard("norad_active")
    return False


@register_event(43)
def _ev_salt(st, rng, card_idx, trig, actor, disp):
    improve_defcon(st, 2, "SALT Negotiations")
    st.effects.add("salt_coup_penalty")
    non_scoring_disc = [c for c in st.discard_pile if not CARDS[c].is_scoring]
    if non_scoring_disc:
        st.decision_stack.append(
            PendingDecision(
                decision_type=DecisionType.CARD_SELECT_CARD,
                player=actor,
                card_idx=card_idx,
                prompt="SALT Negotiations: Retrieve 1 non-scoring card from discard pile",
                meta={"kind": "salt_retrieve", "valid_cards": non_scoring_disc, "allow_done": True},
            )
        )
    return False


@register_event(45)
def _ev_summit(st, rng, card_idx, trig, actor, disp):
    us_dom = sum(1 for r in Region if evaluate_region(st, r)["us_tier"] >= 2)
    ussr_dom = sum(1 for r in Region if evaluate_region(st, r)["ussr_tier"] >= 2)
    us_r = int(rng.integers(1, 7)) + us_dom
    ussr_r = int(rng.integers(1, 7)) + ussr_dom
    if us_r != ussr_r:
        winner = Side.US if us_r > ussr_r else Side.USSR
        adjust_vp(st, 2 if winner == Side.US else -2, f"Summit (US {us_r} vs USSR {ussr_r})")
        if not st.game_over:
            valid_d = sorted(list({max(1, st.defcon - 1), st.defcon, min(5, st.defcon + 1)}))
            st.decision_stack.append(
                PendingDecision(
                    decision_type=DecisionType.CARD_SELECT_DEFCON,
                    player=winner,
                    card_idx=card_idx,
                    prompt=f"Summit Winner ({winner.name}): Shift DEFCON by -1, 0, or +1",
                    meta={"valid_defcons": valid_d},
                )
            )
    return False


@register_event(46)
def _ev_how_i_learned(st, rng, card_idx, trig, actor, disp):
    st.milops[actor] = 5
    st.decision_stack.append(
        PendingDecision(
            decision_type=DecisionType.CARD_SELECT_DEFCON,
            player=actor,
            card_idx=card_idx,
            prompt="How I Learned to Stop Worrying: Set DEFCON to 1..5",
            meta={"valid_defcons": [1, 2, 3, 4, 5]},
        )
    )
    return False


@register_event(47)
def _ev_junta(st, rng, card_idx, trig, actor, disp):
    ca_sa = REGION_COUNTRIES[Region.CENTRAL_AMERICA] + REGION_COUNTRIES[Region.SOUTH_AMERICA]
    st.decision_stack.append(
        PendingDecision(
            decision_type=DecisionType.CARD_SELECT_COUNTRY,
            player=actor,
            card_idx=card_idx,
            prompt="Junta: Add 2 influence to one country in Central or South America",
            meta={"kind": "junta_place", "valid_countries": ca_sa, "allow_done": False},
        )
    )
    return False


@register_event(48)
def _ev_kitchen_debates(st, rng, card_idx, trig, actor, disp):
    us_bg = sum(1 for i in range(NUM_COUNTRIES) if is_battleground(st, i) and get_country_controller(st, i) == Side.US)
    ussr_bg = sum(1 for i in range(NUM_COUNTRIES) if is_battleground(st, i) and get_country_controller(st, i) == Side.USSR)
    if us_bg > ussr_bg:
        adjust_vp(st, 2, "Kitchen Debates")
    return False


def _resolve_missile_envy_exchange(
    st: GameState, rng: np.random.Generator, me_card_idx: int, actor: Side, taken: int
) -> None:
    """Complete Missile Envy swap after highest-Ops card (or opponent tie-break choice) is determined."""
    opp = actor.opponent()
    st.hands[opp].remove(taken)
    st.known_opp_cards[actor].discard(taken)
    if me_card_idx in st.resolving_cards:
        st.resolving_cards.remove(me_card_idx)
    st.hands[opp].append(me_card_idx)
    st.hands[opp].sort()
    st.known_opp_cards[actor].add(me_card_idx)
    st.effects.add("missile_envy_on_us" if opp == Side.US else "missile_envy_on_ussr")
    st.resolving_cards.append(taken)
    st.event_log.append(f"Missile Envy: {actor.name} takes {CARDS[taken].name} from {opp.name}!")

    if apply_flower_power_if_us_war(st, actor, taken):
        dispose_card(st, taken, remove=False)
        return

    if CARDS[taken].side in (actor, Side.NEUTRAL):
        if is_event_playable(st, actor, taken):
            trigger_card_event(st, rng, taken, triggering_player=actor, dispose_after=True)
        else:
            st.event_log.append(f"Missile Envy: {CARDS[taken].name} event cannot trigger -> discarded.")
            dispose_card(st, taken, remove=False)
    else:
        push_ops_decision(st, actor, effective_card_ops(st, actor, taken), card_idx=taken, dispose_after=True)


@register_event(49)
def _ev_missile_envy(st, rng, card_idx, trig, actor, disp):
    opp = actor.opponent()
    # Official FAQ: Scoring cards have no Ops value and cannot be exchanged via Missile Envy
    non_scoring = [c for c in st.hands[opp] if not CARDS[c].is_scoring]
    if not non_scoring:
        st.event_log.append(f"Missile Envy: {opp.name} holds no non-scoring cards to exchange.")
        return False
    max_ops = max(CARDS[c].ops for c in non_scoring)
    high_cards = [c for c in non_scoring if CARDS[c].ops == max_ops]
    if len(high_cards) > 1:
        # Official card text: "If 2 or more cards are tied, opponent chooses."
        st.decision_stack.append(
            PendingDecision(
                decision_type=DecisionType.CARD_SELECT_CARD,
                player=opp,
                card_idx=card_idx,
                prompt=f"Missile Envy: Choose which tied {max_ops}-Op card to give {actor.name}",
                meta={
                    "kind": "missile_envy_give",
                    "actor": actor,
                    "me_card_idx": card_idx,
                    "valid_cards": high_cards,
                    "allow_done": False,
                },
            )
        )
        return True
    _resolve_missile_envy_exchange(st, rng, card_idx, actor, high_cards[0])
    return True


@register_event(53)
def _ev_south_african_unrest(st, rng, card_idx, trig, actor, disp):
    st.decision_stack.append(
        PendingDecision(
            decision_type=DecisionType.CARD_YES_NO,
            player=Side.USSR,
            card_idx=card_idx,
            prompt="South African Unrest: +2 in South Africa (Yes) OR +1 South Africa & +2 adjacent (No)?",
            meta={"kind": "south_african_unrest"},
        )
    )
    return False


@register_event(50)
def _ev_we_will_bury_you(st, rng, card_idx, trig, actor, disp):
    degrade_defcon(st, 1, "We Will Bury You")
    if not st.game_over:
        st.effects.add("we_will_bury_you_pending")
    return False


@register_event(56)
def _ev_muslim_rev(st, rng, card_idx, trig, actor, disp):
    mr_pool = [
        COUNTRY_BY_NAME[n]
        for n in ("Sudan", "Iran", "Iraq", "Egypt", "Libya", "Saudi Arabia", "Syria", "Jordan")
        if st.influence[Side.US, COUNTRY_BY_NAME[n]] > 0
    ]
    if mr_pool:
        st.decision_stack.append(
            PendingDecision(
                decision_type=DecisionType.CARD_SELECT_COUNTRY,
                player=Side.USSR,
                card_idx=card_idx,
                ops_remaining=min(2, len(mr_pool)),
                prompt="Muslim Revolution: Remove all US inf from 2 Muslim countries",
                meta={"kind": "wipe_multi", "target_side": Side.US, "valid_countries": mr_pool, "allow_done": False},
            )
        )
    return False


@register_event(57)
def _ev_abm_treaty(st, rng, card_idx, trig, actor, disp):
    improve_defcon(st, 1, "ABM Treaty")
    ops = effective_event_ops(st, actor, 4)
    push_ops_decision(st, actor, ops, card_idx=card_idx, dispose_after=False, vietnam_eligible=True)
    return False


@register_event(58)
def _ev_cultural_rev(st, rng, card_idx, trig, actor, disp):
    if st.china_owner == Side.US:
        st.china_owner = Side.USSR
        st.china_face_up = True
    else:
        adjust_vp(st, -1, "Cultural Revolution")
    return False


@register_event(59)
def _ev_flower_power(st, rng, card_idx, trig, actor, disp):
    if "evil_empire" not in st.effects:
        st.effects.add("flower_power")
    return False


@register_event(60)
def _ev_u2_incident(st, rng, card_idx, trig, actor, disp):
    adjust_vp(st, -1, "U2 Incident")
    st.effects.add("u2_incident_turn")
    return False


@register_event(61)
def _ev_opec(st, rng, card_idx, trig, actor, disp):
    opec = ("Egypt", "Iran", "Libya", "Saudi Arabia", "Iraq", "Gulf States", "Venezuela")
    cnt = sum(1 for n in opec if get_country_controller(st, COUNTRY_BY_NAME[n]) == Side.USSR)
    adjust_vp(st, -cnt, "OPEC")
    return False


@register_event(62)
def _ev_lone_gunman(st, rng, card_idx, trig, actor, disp):
    st.effects.add("lone_gunman_hand_revealed")
    st.known_opp_cards[Side.USSR].update(st.hands[Side.US])
    ops = effective_event_ops(st, Side.USSR, 1)
    push_ops_decision(st, Side.USSR, ops, card_idx=card_idx, dispose_after=False, vietnam_eligible=True)
    return False


@register_event(63)
def _ev_colonial_rear(st, rng, card_idx, trig, actor, disp):
    pool = REGION_COUNTRIES[Region.AFRICA] + SE_ASIA_COUNTRIES
    push_multi_country_mod(st, Side.US, 4, 1, +1, Side.US, pool, "Colonial Rear Guards: Add 1 US inf (4 Africa/SE Asia)", card_idx=card_idx)
    return False


@register_event(66)
def _ev_puppet_govs(st, rng, card_idx, trig, actor, disp):
    empty_c = [i for i in range(NUM_COUNTRIES) if st.influence[Side.US, i] == 0 and st.influence[Side.USSR, i] == 0]
    push_multi_country_mod(
        st, Side.US, 3, 1, +1, Side.US, empty_c,
        "Puppet Governments: Add 1 US inf to up to 3 empty countries", allow_done=True, card_idx=card_idx,
    )
    return False


@register_event(67)
def _ev_grain_sales(st, rng, card_idx, trig, actor, disp):
    if st.hands[Side.USSR]:
        peek = int(rng.choice(st.hands[Side.USSR]))
        st.hands[Side.USSR].remove(peek)
        st.resolving_cards.append(peek)
        # Defer disposing Grain Sales until AFTER peeked card resolves (prevents SALT/Star Wars self-loop!)
        if disp:
            st.decision_stack.append(
                PendingDecision(
                    decision_type=DecisionType.NONE,
                    player=Side.US,
                    card_idx=card_idx,
                    meta={"deferred_dispose": True, "remove": CARDS[card_idx].remove_after_event},
                )
            )
        st.decision_stack.append(
            PendingDecision(
                decision_type=DecisionType.CARD_YES_NO,
                player=Side.US,
                card_idx=peek,
                prompt=f"Grain Sales: Peeked {CARDS[peek].name}. Play it immediately (Yes) or return & take 2 Ops (No)?",
                meta={"kind": "grain_sales", "peek_card": peek},
            )
        )
        return True
    else:
        ops = effective_event_ops(st, Side.US, 2)
        push_ops_decision(st, Side.US, ops, card_idx=card_idx, dispose_after=False)
        return False


@register_event(73)
def _ev_shuttle_diplomacy(st, rng, card_idx, trig, actor, disp):
    """Hold Shuttle Diplomacy in front of US (OUT of discard pile!) until next ME/Asia Scoring."""
    st.effects.add("shuttle_diplomacy")
    if card_idx in st.resolving_cards:
        st.resolving_cards.remove(card_idx)
    st.shuttle_in_play = True
    return True


@register_event(69)
def _ev_latam_death_squads(st, rng, card_idx, trig, actor, disp):
    st.effects.add("latam_death_squads_us" if actor == Side.US else "latam_death_squads_ussr")
    return False


@register_event(70)
def _ev_oas_founded(st, rng, card_idx, trig, actor, disp):
    pool = REGION_COUNTRIES[Region.CENTRAL_AMERICA] + REGION_COUNTRIES[Region.SOUTH_AMERICA]
    push_multi_country_mod(st, Side.US, 2, 2, +1, Side.US, pool, "OAS Founded: Add 2 US inf in C/S America", card_idx=card_idx)
    return False


@register_event(71)
def _ev_nixon_china(st, rng, card_idx, trig, actor, disp):
    if st.china_owner == Side.USSR:
        st.china_owner = Side.US
        st.china_face_up = False
    else:
        adjust_vp(st, 2, "Nixon Plays the China Card")
    return False


@register_event(74)
def _ev_voa(st, rng, card_idx, trig, actor, disp):
    non_eu = [i for i in range(NUM_COUNTRIES) if COUNTRIES[i].region != Region.EUROPE and st.influence[Side.USSR, i] > 0]
    push_multi_country_mod(
        st, Side.US, 4, 2, -1, Side.USSR, non_eu,
        "Voice of America: Remove 4 USSR inf outside Europe (max 2/country)", card_idx=card_idx,
    )
    return False


@register_event(75)
def _ev_liberation_theology(st, rng, card_idx, trig, actor, disp):
    push_multi_country_mod(
        st, Side.USSR, 3, 2, +1, Side.USSR, REGION_COUNTRIES[Region.CENTRAL_AMERICA],
        "Liberation Theology: +3 USSR inf in CA", card_idx=card_idx,
    )
    return False


@register_event(76)
def _ev_ussuri(st, rng, card_idx, trig, actor, disp):
    if st.china_owner == Side.USSR:
        st.china_owner = Side.US
        st.china_face_up = True
    else:
        push_multi_country_mod(
            st, Side.US, 4, 2, +1, Side.US, REGION_COUNTRIES[Region.ASIA],
            "Ussuri River Skirmish: +4 US inf in Asia", card_idx=card_idx,
        )
    return False


@register_event(77)
def _ev_ask_not(st, rng, card_idx, trig, actor, disp):
    if st.hands[Side.US]:
        st.decision_stack.append(
            PendingDecision(
                decision_type=DecisionType.CARD_SELECT_CARD,
                player=Side.US,
                card_idx=card_idx,
                prompt="Ask Not: Select cards to discard & redraw (click Done when finished)",
                meta={"kind": "ask_not", "valid_cards": list(st.hands[Side.US]), "held_discards": [], "allow_done": True},
            )
        )
    return False


@register_event(78)
def _ev_alliance_progress(st, rng, card_idx, trig, actor, disp):
    bgs = [
        i
        for i in REGION_COUNTRIES[Region.CENTRAL_AMERICA] + REGION_COUNTRIES[Region.SOUTH_AMERICA]
        if is_battleground(st, i) and get_country_controller(st, i) == Side.US
    ]
    adjust_vp(st, len(bgs), "Alliance for Progress")
    return False


@register_event(80)
def _ev_one_small_step(st, rng, card_idx, trig, actor, disp):
    if st.space_race[actor] < st.space_race[actor.opponent()]:
        advance_space_race(st, actor, steps=2, award_only_final=True, reason="One Small Step")
    return False


@register_event(84)
def _ev_reagan_libya(st, rng, card_idx, trig, actor, disp):
    pts = int(st.influence[Side.USSR, COUNTRY_BY_NAME["Libya"]]) // 2
    adjust_vp(st, pts, "Reagan Bombs Libya")
    return False


@register_event(85)
def _ev_star_wars(st, rng, card_idx, trig, actor, disp):
    if st.space_race[Side.US] > st.space_race[Side.USSR]:
        valid_sw = [c for c in st.discard_pile if not CARDS[c].is_scoring and is_event_playable(st, Side.US, c)]
        if valid_sw:
            st.decision_stack.append(
                PendingDecision(
                    decision_type=DecisionType.CARD_SELECT_CARD,
                    player=Side.US,
                    card_idx=card_idx,
                    prompt="Star Wars: Pick a non-scoring card from discard pile to trigger immediately (mandatory)",
                    meta={"kind": "star_wars", "valid_cards": valid_sw, "allow_done": False},
                )
            )
    return False


@register_event(87)
def _ev_reformer(st, rng, card_idx, trig, actor, disp):
    amt = 6 if st.vp < 0 else 4
    st.effects.add("reformer_no_eu_coup")
    push_multi_country_mod(
        st, Side.USSR, amt, 2, +1, Side.USSR, REGION_COUNTRIES[Region.EUROPE],
        f"The Reformer: +{amt} USSR inf in Europe", allow_done=False, min_required=4, card_idx=card_idx,
    )
    return False


@register_event(88)
def _ev_marine_barracks(st, rng, card_idx, trig, actor, disp):
    st.influence[Side.US, COUNTRY_BY_NAME["Lebanon"]] = 0
    pool = [c for c in REGION_COUNTRIES[Region.MIDDLE_EAST] if st.influence[Side.US, c] > 0]
    push_multi_country_mod(st, Side.USSR, 2, 2, -1, Side.US, pool, "Marine Barracks: -2 US inf in ME", card_idx=card_idx)
    return False


@register_event(89)
def _ev_kal007(st, rng, card_idx, trig, actor, disp):
    degrade_defcon(st, 1, "KAL-007")
    if not st.game_over:
        adjust_vp(st, 2, "KAL-007")
        if not st.game_over and get_country_controller(st, COUNTRY_BY_NAME["South Korea"]) == Side.US:
            ops = effective_event_ops(st, Side.US, 4)
            can_realign = bool(legal_realign_targets(st, Side.US))
            if can_realign:
                st.decision_stack.append(
                    PendingDecision(
                        decision_type=DecisionType.CARD_YES_NO,
                        player=Side.US,
                        card_idx=card_idx,
                        prompt=f"KAL-007 (US controls S. Korea): {ops} Ops Influence (Yes) or {ops} Ops Realignment (No)?",
                        meta={"kind": "inf_or_realign_4", "actor": Side.US, "ops": ops, "label": "KAL-007"},
                    )
                )
            else:
                started = [bool(st.influence[Side.US, i] > 0) for i in range(NUM_COUNTRIES)]
                st.decision_stack.append(
                    PendingDecision(
                        decision_type=DecisionType.PLACE_INFLUENCE,
                        player=Side.US,
                        card_idx=card_idx,
                        ops_remaining=ops,
                        prompt=f"KAL-007 (US controls South Korea): Place up to {ops} Ops influence",
                        meta={"started_with_influence": started, "placed_any": False, "optional": True, "dispose_after": False},
                    )
                )
    return False


@register_event(90)
def _ev_glasnost(st, rng, card_idx, trig, actor, disp):
    improve_defcon(st, 1, "Glasnost")
    adjust_vp(st, -2, "Glasnost")
    if not st.game_over and "reformer_no_eu_coup" in st.effects:
        ops = effective_event_ops(st, Side.USSR, 4)
        vietnam_b = "vietnam_revolts" in st.effects
        can_realign = bool(legal_realign_targets(st, Side.USSR))
        if can_realign:
            st.decision_stack.append(
                PendingDecision(
                    decision_type=DecisionType.CARD_YES_NO,
                    player=Side.USSR,
                    card_idx=card_idx,
                    prompt=f"Glasnost (Reformer active): {ops} Ops Influence (Yes) or {ops} Ops Realignment (No)?",
                    meta={"kind": "inf_or_realign_4", "actor": Side.USSR, "ops": ops, "vietnam_bonus_eligible": vietnam_b, "label": "Glasnost"},
                )
            )
        else:
            started = [bool(st.influence[Side.USSR, i] > 0) for i in range(NUM_COUNTRIES)]
            st.decision_stack.append(
                PendingDecision(
                    decision_type=DecisionType.PLACE_INFLUENCE,
                    player=Side.USSR,
                    card_idx=card_idx,
                    ops_remaining=ops,
                    prompt=f"Glasnost (The Reformer active): Place up to {ops} Ops USSR influence",
                    meta={
                        "started_with_influence": started,
                        "placed_any": False,
                        "optional": True,
                        "vietnam_bonus_eligible": vietnam_b,
                        "dispose_after": False,
                    },
                )
            )
    return False


@register_event(91)
def _ev_ortega(st, rng, card_idx, trig, actor, disp):
    nic = COUNTRY_BY_NAME["Nicaragua"]
    st.influence[Side.US, nic] = 0
    ops = effective_event_ops(st, Side.USSR, 2)
    adj_targets = legal_coup_targets(st, Side.USSR, ignore_defcon=True, allowed_countries=list(ADJACENCY[nic]))
    if adj_targets:
        st.decision_stack.append(
            PendingDecision(
                decision_type=DecisionType.CHOOSE_COUP_TARGET,
                player=Side.USSR,
                card_idx=card_idx,
                ops_remaining=ops,
                prompt=f"Ortega: Optional free {ops}-Op coup in country adjacent to Nicaragua",
                meta={"is_free": True, "ignore_defcon": True, "allowed_countries": list(ADJACENCY[nic]), "optional": True},
            )
        )
    return False


@register_event(92)
def _ev_terrorism(st, rng, card_idx, trig, actor, disp):
    opp = actor.opponent()
    n_disc = 2 if (opp == Side.US and "iranian_hostage" in st.effects) else 1
    for _ in range(n_disc):
        if st.hands[opp]:
            pick = int(rng.choice(st.hands[opp]))
            st.hands[opp].remove(pick)
            _clear_me_flag_if_lost(st, opp, pick)
            st.known_opp_cards[actor].discard(pick)
            dispose_card(st, pick, remove=False)
            st.event_log.append(f"Terrorism discarded {CARDS[pick].name} from {opp.name} hand.")
    return False


@register_event(94)
def _ev_chernobyl(st, rng, card_idx, trig, actor, disp):
    st.decision_stack.append(
        PendingDecision(
            decision_type=DecisionType.CARD_SELECT_REGION,
            player=Side.US,
            card_idx=card_idx,
            prompt="Chernobyl: Designate a region to block USSR Ops influence placement",
            meta={"kind": "chernobyl", "valid_regions": list(Region)},
        )
    )
    return False


@register_event(95)
def _ev_latam_debt(st, rng, card_idx, trig, actor, disp):
    valid_3 = [c for c in st.hands[Side.US] if effective_card_ops(st, Side.US, c) >= 3]
    if valid_3:
        st.decision_stack.append(
            PendingDecision(
                decision_type=DecisionType.CARD_SELECT_CARD,
                player=Side.US,
                card_idx=card_idx,
                prompt="Latin American Debt Crisis: Discard a 3+ Ops card (or Done -> USSR doubles inf in 2 SA countries)",
                meta={"kind": "latam_debt", "valid_cards": valid_3, "allow_done": True},
            )
        )
    else:
        sa_ussr = [c for c in REGION_COUNTRIES[Region.SOUTH_AMERICA] if st.influence[Side.USSR, c] > 0]
        if sa_ussr:
            st.decision_stack.append(
                PendingDecision(
                    decision_type=DecisionType.CARD_SELECT_COUNTRY,
                    player=Side.USSR,
                    card_idx=card_idx,
                    ops_remaining=min(2, len(sa_ussr)),
                    prompt="Latin American Debt Crisis: Optionally double USSR influence in up to 2 SA countries",
                    meta={"kind": "double_ussr", "valid_countries": sa_ussr, "allow_done": True},
                )
            )
    return False


@register_event(96)
def _ev_tear_down_wall(st, rng, card_idx, trig, actor, disp):
    st.influence[Side.US, COUNTRY_BY_NAME["East Germany"]] += 3
    st.effects.add("tear_down_wall")
    ops = effective_event_ops(st, Side.US, 3)
    can_coup = bool(legal_coup_targets(st, Side.US, ignore_defcon=True, allowed_regions=[Region.EUROPE]))
    can_realign = bool(legal_realign_targets(st, Side.US, allowed_regions=[Region.EUROPE], ignore_defcon=True))
    if can_coup and can_realign:
        st.decision_stack.append(
            PendingDecision(
                decision_type=DecisionType.CARD_YES_NO,
                player=Side.US,
                card_idx=card_idx,
                prompt=f"Tear Down This Wall: Free {ops}-Op Europe Coup (Yes) or {ops}-Op Europe Realignment (No)?",
                meta={
                    "kind": "coup_or_realign",
                    "actor": Side.US,
                    "ops": ops,
                    "regions": [Region.EUROPE],
                    "ignore_defcon": True,
                    "label": "Tear Down This Wall",
                },
            )
        )
    elif can_coup:
        st.decision_stack.append(
            PendingDecision(
                decision_type=DecisionType.CHOOSE_COUP_TARGET,
                player=Side.US,
                card_idx=card_idx,
                ops_remaining=ops,
                prompt=f"Tear Down This Wall: Optional free {ops}-Op coup in Europe",
                meta={"is_free": True, "ignore_defcon": True, "allowed_regions": [Region.EUROPE], "optional": True},
            )
        )
    elif can_realign:
        st.decision_stack.append(
            PendingDecision(
                decision_type=DecisionType.CHOOSE_REALIGN_TARGET,
                player=Side.US,
                card_idx=card_idx,
                ops_remaining=ops,
                prompt=f"Tear Down This Wall: Optional free {ops}-Op realignment in Europe",
                meta={"allowed_regions": [Region.EUROPE], "ignore_defcon": True, "optional": True, "rolled_any": False},
            )
        )
    return False


@register_event(98)
def _ev_aldrich_ames(st, rng, card_idx, trig, actor, disp):
    st.effects.add("aldrich_ames_revealed")
    st.known_opp_cards[Side.USSR].update(st.hands[Side.US])
    if st.hands[Side.US]:
        st.decision_stack.append(
            PendingDecision(
                decision_type=DecisionType.CARD_SELECT_CARD,
                player=Side.USSR,
                card_idx=card_idx,
                prompt="Aldrich Ames Remix: Discard 1 card from US hand",
                meta={"kind": "aldrich_ames", "valid_cards": list(st.hands[Side.US]), "allow_done": False},
            )
        )
    return False


@register_event(99)
def _ev_pershing_ii(st, rng, card_idx, trig, actor, disp):
    adjust_vp(st, -1, "Pershing II Deployed")
    pool = [c for c in WEST_EUROPE_COUNTRIES if st.influence[Side.US, c] > 0]
    push_multi_country_mod(st, Side.USSR, 3, 1, -1, Side.US, pool, "Pershing II: -1 US inf (3 WE countries)", card_idx=card_idx)
    return False


@register_event(100)
def _ev_wargames(st, rng, card_idx, trig, actor, disp):
    if st.defcon == 2:
        st.decision_stack.append(
            PendingDecision(
                decision_type=DecisionType.CARD_YES_NO,
                player=actor,
                card_idx=card_idx,
                prompt=f"Wargames: Give {actor.opponent().name} 6 VP and END THE GAME immediately?",
                meta={"kind": "wargames", "actor": actor},
            )
        )
    return False


@register_event(102)
def _ev_iran_iraq(st, rng, card_idx, trig, actor, disp):
    st.decision_stack.append(
        PendingDecision(
            decision_type=DecisionType.CARD_YES_NO,
            player=actor,
            card_idx=card_idx,
            prompt="Iran-Iraq War: Invade Iraq (Yes) or Iran (No)?",
            meta={"kind": "iran_iraq", "actor": actor},
        )
    )
    return False


@register_event(103)
def _ev_defectors(st, rng, card_idx, trig, actor, disp):
    if st.phase == GamePhase.HEADLINE and st.headline_queue:
        # Official GMT FAQ: Indirect Defectors triggered during Headline (via FYP/Star Wars/Grain Sales) cancels pending USSR Headline!
        for i, (hside, hcidx) in enumerate(st.headline_queue):
            if hside == Side.USSR:
                st.headline_queue.pop(i)
                st.event_log.append(f"Defectors (triggered mid-Headline) CANCELS pending USSR Headline ({CARDS[hcidx].name})!")
                dispose_card(st, hcidx, remove=False)
                break
    elif trig == Side.USSR and st.phase == GamePhase.ACTION_ROUND:
        adjust_vp(st, 1, "Defectors played by USSR in AR")
    return False


@register_event(104)
def _ev_cambridge_five(st, rng, card_idx, trig, actor, disp):
    us_scoring = [c for c in st.hands[Side.US] if CARDS[c].is_scoring]
    st.known_opp_cards[Side.USSR].update(us_scoring)
    pool = []
    for sc in us_scoring:
        if CARDS[sc].is_se_asia_scoring:
            pool.extend(SE_ASIA_COUNTRIES)
        elif CARDS[sc].scoring_region is not None:
            pool.extend(REGION_COUNTRIES[CARDS[sc].scoring_region])
    pool = sorted(set(pool))
    if pool:
        push_multi_country_mod(
            st, Side.USSR, 1, 1, +1, Side.USSR, pool,
            "Cambridge Five: Add 1 USSR inf in a US-held scoring region", card_idx=card_idx,
        )
    return False


@register_event(105)
def _ev_special_relationship(st, rng, card_idx, trig, actor, disp):
    if get_country_controller(st, COUNTRY_BY_NAME["UK"]) == Side.US:
        if "nato_active" in st.effects:
            adjust_vp(st, 2, "Special Relationship (with NATO)")
            push_multi_country_mod(
                st, Side.US, 2, 2, +1, Side.US, WEST_EUROPE_COUNTRIES,
                "Special Relationship: +2 US inf in 1 WE country", max_countries=1, card_idx=card_idx,
            )
        else:
            push_multi_country_mod(
                st, Side.US, 1, 1, +1, Side.US, ADJACENCY[COUNTRY_BY_NAME["UK"]],
                "Special Relationship: +1 US inf adj UK", card_idx=card_idx,
            )
    return False


@register_event(107)
def _ev_che(st, rng, card_idx, trig, actor, disp):
    che_regions = [Region.CENTRAL_AMERICA, Region.SOUTH_AMERICA, Region.AFRICA]
    ops = effective_event_ops(st, Side.USSR, 3)
    if legal_coup_targets(st, Side.USSR, allowed_regions=che_regions, non_bg_only=True):
        st.decision_stack.append(
            PendingDecision(
                decision_type=DecisionType.CHOOSE_COUP_TARGET,
                player=Side.USSR,
                card_idx=card_idx,
                ops_remaining=ops,
                prompt=f"Che: Optional {ops}-Op coup in non-BG in CA/SA/Africa",
                meta={
                    "is_free": False,  # Official GMT FAQ: Che is NOT a free coup -> grants MilOps ONCE!
                    "allowed_regions": che_regions,
                    "non_bg_only": True,
                    "optional": True,
                    "che_first": True,
                },
            )
        )
    return False


@register_event(108)
def _ev_tehran(st, rng, card_idx, trig, actor, disp):
    me_ctrl = any(get_country_controller(st, c) == Side.US for c in REGION_COUNTRIES[Region.MIDDLE_EAST])
    if me_ctrl:
        # If fewer than 5 cards remain in draw_pile and discard_pile has cards, reshuffle discard underneath!
        if len(st.draw_pile) < 5 and st.discard_pile:
            extra = list(st.discard_pile)
            st.discard_pile.clear()
            rng.shuffle(extra)
            st.draw_pile = extra + st.draw_pile
            st.reshuffle_count += 1
            st.turns_since_last_reshuffle = 0
        if st.draw_pile:
            peek_n = min(5, len(st.draw_pile))
            top_cards = st.draw_pile[-peek_n:]
            st.decision_stack.append(
                PendingDecision(
                    decision_type=DecisionType.CARD_SELECT_CARD,
                    player=Side.US,
                    card_idx=card_idx,
                    prompt="Our Man in Tehran: Select top draw-pile cards to discard (or Done)",
                    meta={"kind": "tehran_discard", "valid_cards": list(top_cards), "allow_done": True},
                )
            )
    return False


# ------------------------------------------------------------------
# Main Event Dispatch & Sub-Decision Resolution
# ------------------------------------------------------------------
def trigger_card_event(
    state: GameState,
    rng: np.random.Generator,
    card_idx: int,
    triggering_player: Side,
    dispose_after: bool = True,
) -> None:
    card = CARDS[card_idx]
    cnum = card.card_num
    actor = card.side if card.side != Side.NEUTRAL else triggering_player
    removed = card.remove_after_event

    if card.is_scoring:
        if card.is_se_asia_scoring:
            score_se_asia(state)
        elif card.scoring_region is not None:
            score_region(state, card.scoring_region)
        if dispose_after:
            dispose_card(state, card_idx, remove=removed)
        return

    already_disposed = False
    if cnum in _FLAG_ONLY_EVENTS:
        for flag in _FLAG_ONLY_EVENTS[cnum]:
            state.effects.add(flag)
    elif _apply_static_board_event(state, cnum):
        pass
    elif cnum in _EVENT_REGISTRY:
        already_disposed = bool(_EVENT_REGISTRY[cnum](state, rng, card_idx, triggering_player, actor, dispose_after))
    else:
        raise NotImplementedError(f"Unhandled card #{cnum}: {card.name}")

    if dispose_after and not already_disposed:
        dispose_card(state, card_idx, remove=removed)


def handle_event_decision(
    state: GameState, rng: np.random.Generator, dec: PendingDecision, action_id: int
) -> None:
    dt = dec.decision_type
    if dt == DecisionType.CARD_SELECT_COUNTRY:
        _handle_country_selection(state, rng, dec, action_id)
    elif dt == DecisionType.CARD_SELECT_CARD:
        _handle_card_selection(state, rng, dec, action_id)
    elif dt == DecisionType.CARD_YES_NO:
        _handle_yes_no(state, rng, dec, action_id)
    elif dt == DecisionType.CARD_SELECT_REGION:
        reg = action_to_region(action_id)
        if dec.meta.get("kind") == "chernobyl":
            state.chernobyl_region = int(reg)
            state.effects.add("chernobyl_active")
            state.event_log.append(f"Chernobyl: USSR blocked from placing Ops influence in {reg.name}.")
    elif dt == DecisionType.CARD_SELECT_DEFCON:
        lvl = action_to_defcon(action_id)
        set_defcon(state, lvl, reason=dec.prompt.split(":")[0])


def _handle_country_selection(
    st: GameState, rng: np.random.Generator, dec: PendingDecision, action_id: int
) -> None:
    kind = dec.meta.get("kind")
    if action_id == ACT_CONFIRM_DONE:
        if kind == "destalin_remove":
            n_rem = dec.meta.get("removed", 0)
            if n_rem > 0:
                pool = [i for i in range(NUM_COUNTRIES) if get_country_controller(st, i) != Side.US]
                push_multi_country_mod(
                    st, Side.USSR, n_rem, 2, +1, Side.USSR, pool,
                    f"De-Stalinization (Step 2): Place {n_rem} reallocated USSR inf (max 2/country)",
                    allow_done=False, card_idx=dec.card_idx,
                )
        return

    cid = action_to_country_idx(action_id)
    if kind == "destalin_remove":
        st.influence[Side.USSR, cid] = max(0, int(st.influence[Side.USSR, cid]) - 1)
        n_rem = dec.meta.get("removed", 0) + 1
        dec.meta["removed"] = n_rem
        rem = dec.ops_remaining - 1
        valid = [i for i in range(NUM_COUNTRIES) if st.influence[Side.USSR, i] > 0]
        if rem > 0 and valid:
            dec.ops_remaining = rem
            dec.meta["valid_countries"] = valid
            st.decision_stack.append(dec)
        elif n_rem > 0:
            pool = [i for i in range(NUM_COUNTRIES) if get_country_controller(st, i) != Side.US]
            push_multi_country_mod(
                st, Side.USSR, n_rem, 2, +1, Side.USSR, pool,
                f"De-Stalinization (Step 2): Place {n_rem} reallocated USSR inf (max 2/country)",
                allow_done=False, card_idx=dec.card_idx,
            )
    elif kind == "wipe_side":
        st.influence[dec.meta["target_side"], cid] = 0
    elif kind == "wipe_multi":
        tside = dec.meta["target_side"]
        st.influence[tside, cid] = 0
        rem = dec.ops_remaining - 1
        valid = [c for c in dec.meta["valid_countries"] if c != cid and st.influence[tside, c] > 0]
        if rem > 0 and valid:
            dec.ops_remaining = rem
            dec.meta["valid_countries"] = valid
            st.decision_stack.append(dec)
    elif kind == "double_ussr":
        st.influence[Side.USSR, cid] *= 2
        rem = dec.ops_remaining - 1
        valid = [c for c in dec.meta["valid_countries"] if c != cid and st.influence[Side.USSR, c] > 0]
        if rem > 0 and valid:
            dec.ops_remaining = rem
            dec.meta["valid_countries"] = valid
            st.decision_stack.append(dec)
    elif kind == "brush_war":
        resolve_war_card(st, rng, dec.player, cid, threshold=3, vp_reward=1, milops_gain=3)
    elif kind == "junta_place":
        st.influence[dec.player, cid] += 2
        ops = effective_event_ops(st, dec.player, 2)
        ca_sa_reg = [Region.CENTRAL_AMERICA, Region.SOUTH_AMERICA]
        can_coup = bool(legal_coup_targets(st, dec.player, ignore_defcon=True, allowed_regions=ca_sa_reg))
        can_realign = bool(legal_realign_targets(st, dec.player, allowed_regions=ca_sa_reg, ignore_defcon=True))
        if can_coup and can_realign:
            st.decision_stack.append(
                PendingDecision(
                    decision_type=DecisionType.CARD_YES_NO,
                    player=dec.player,
                    card_idx=dec.card_idx,
                    prompt=f"Junta: Free {ops}-Op CA/SA Coup (Yes) or {ops}-Op CA/SA Realignment (No)?",
                    meta={"kind": "coup_or_realign", "actor": dec.player, "ops": ops, "regions": ca_sa_reg, "ignore_defcon": True, "label": "Junta"},
                )
            )
        elif can_coup:
            st.decision_stack.append(
                PendingDecision(
                    decision_type=DecisionType.CHOOSE_COUP_TARGET,
                    player=dec.player,
                    card_idx=dec.card_idx,
                    ops_remaining=ops,
                    prompt=f"Junta: Optional free {ops}-Op coup in Central or South America",
                    meta={"is_free": True, "ignore_defcon": True, "allowed_regions": ca_sa_reg, "optional": True},
                )
            )
        elif can_realign:
            st.decision_stack.append(
                PendingDecision(
                    decision_type=DecisionType.CHOOSE_REALIGN_TARGET,
                    player=dec.player,
                    card_idx=dec.card_idx,
                    ops_remaining=ops,
                    prompt=f"Junta: Optional free {ops}-Op realignment in Central or South America",
                    meta={"allowed_regions": ca_sa_reg, "ignore_defcon": True, "optional": True, "rolled_any": False},
                )
            )
    elif kind == "cancel_cmc_country":
        player = dec.player
        st.influence[player, cid] = max(0, int(st.influence[player, cid]) - 2)
        st.effects.discard("cuban_missile_on_us" if player == Side.US else "cuban_missile_on_ussr")
        st.event_log.append(f"{player.name} removes 2 inf from {COUNTRIES[cid].name} to CANCEL Cuban Missile Crisis!")
        execute_coup_and_followup(
            st, rng, player,
            dec.meta["coup_cid"], dec.meta["coup_ops"], dec.meta["is_free"],
            dec.meta["che_first"], dec.meta["coup_card_idx"],
            dec.meta["dispose_after"], dec.meta["remove_after"],
        )
    elif kind == "match_opp":
        opp = dec.player.opponent()
        st.influence[dec.player, cid] = max(int(st.influence[dec.player, cid]), int(st.influence[opp, cid]))
    elif kind == "multi_mod":
        delta = dec.meta["delta"]
        tside = dec.meta["target_side"]
        st.influence[tside, cid] = max(0, int(st.influence[tside, cid]) + delta)
        counts = dec.meta["counts"]
        counts[cid] = counts.get(cid, 0) + 1
        dec.meta["placed_count"] = dec.meta.get("placed_count", 0) + 1
        rem = dec.ops_remaining - 1
        if rem > 0:
            max_pc = dec.meta["max_per_country"]
            max_ctrs = dec.meta.get("max_countries")
            at_cap = max_ctrs is not None and len(counts) >= max_ctrs
            valid = [
                c
                for c in dec.meta["pool"]
                if counts.get(c, 0) < max_pc
                and (not at_cap or c in counts)
                and (delta > 0 or st.influence[tside, c] > 0)
            ]
            if valid:
                dec.ops_remaining = rem
                dec.meta["valid_countries"] = valid
                st.decision_stack.append(dec)


def _handle_card_selection(
    st: GameState, rng: np.random.Generator, dec: PendingDecision, action_id: int
) -> None:
    kind = dec.meta.get("kind")
    if kind == "blockade":
        if action_id == ACT_CONFIRM_DONE:
            st.influence[Side.US, COUNTRY_BY_NAME["West Germany"]] = 0
            st.event_log.append("Blockade: US declined discard -> all US inf in West Germany removed!")
        else:
            cidx = action_to_card_idx(action_id)
            st.hands[Side.US].remove(cidx)
            _clear_me_flag_if_lost(st, Side.US, cidx)
            st.known_opp_cards[Side.USSR].discard(cidx)
            dispose_card(st, cidx, remove=False)
            st.event_log.append(f"Blockade: US discarded {CARDS[cidx].name} to save West Germany.")
    elif kind == "un_intervention":
        cidx = action_to_card_idx(action_id)
        st.hands[dec.player].remove(cidx)
        st.known_opp_cards[dec.player.opponent()].discard(cidx)
        st.resolving_cards.append(cidx)
        if apply_flower_power_if_us_war(st, dec.player, cidx):
            dispose_card(st, cidx, remove=False)
            return
        ops = effective_card_ops(st, dec.player, cidx)
        st.event_log.append(f"UN Intervention: {dec.player.name} uses {CARDS[cidx].name} for {ops} Ops (event cancelled).")
        push_ops_decision(st, dec.player, ops, card_idx=cidx, dispose_after=True)
    elif kind == "missile_envy_give":
        taken = action_to_card_idx(action_id)
        _resolve_missile_envy_exchange(st, rng, dec.meta["me_card_idx"], dec.meta["actor"], taken)
    elif kind == "space6_discard":
        if action_id != ACT_CONFIRM_DONE:
            cidx = action_to_card_idx(action_id)
            st.hands[dec.player].remove(cidx)
            _clear_me_flag_if_lost(st, dec.player, cidx)
            st.known_opp_cards[dec.player.opponent()].discard(cidx)
            dispose_card(st, cidx, remove=False)
            st.event_log.append(f"Space Race #6: {dec.player.name} discarded held card {CARDS[cidx].name}.")
    elif kind == "salt_retrieve":
        if action_id != ACT_CONFIRM_DONE:
            cidx = action_to_card_idx(action_id)
            st.discard_pile.remove(cidx)
            st.hands[dec.player].append(cidx)
            st.hands[dec.player].sort()
            st.known_opp_cards[dec.player.opponent()].add(cidx)
            st.event_log.append(f"SALT: {dec.player.name} retrieved {CARDS[cidx].name} from discard.")
    elif kind == "ask_not":
        held: List[int] = dec.meta.setdefault("held_discards", [])
        if action_id == ACT_CONFIRM_DONE:
            n = len(held)
            # Official GMT Deluxe text: discard selected cards to discard pile FIRST, then draw replacements
            for hc in held:
                dispose_card(st, hc, remove=False)
            drawn_cards: List[int] = []
            for _ in range(n):
                drawn = draw_one_card(st, rng)
                if drawn is not None:
                    st.hands[Side.US].append(drawn)
                    drawn_cards.append(drawn)
            if "aldrich_ames_revealed" in st.effects:
                st.known_opp_cards[Side.USSR].update(drawn_cards)
            st.hands[Side.US].sort()
            st.event_log.append(f"Ask Not: US discarded and redrew {n} cards.")
        else:
            cidx = action_to_card_idx(action_id)
            st.hands[Side.US].remove(cidx)
            _clear_me_flag_if_lost(st, Side.US, cidx)
            st.known_opp_cards[Side.USSR].discard(cidx)
            st.resolving_cards.append(cidx)
            held.append(cidx)
            if st.hands[Side.US]:
                dec.meta["valid_cards"] = list(st.hands[Side.US])
                st.decision_stack.append(dec)
            else:
                n = len(held)
                for hc in held:
                    dispose_card(st, hc, remove=False)
                drawn_cards = []
                for _ in range(n):
                    drawn = draw_one_card(st, rng)
                    if drawn is not None:
                        st.hands[Side.US].append(drawn)
                        drawn_cards.append(drawn)
                if "aldrich_ames_revealed" in st.effects:
                    st.known_opp_cards[Side.USSR].update(drawn_cards)
                st.hands[Side.US].sort()
                st.event_log.append(f"Ask Not: US discarded and redrew {n} cards.")
    elif kind == "star_wars":
        if action_id != ACT_CONFIRM_DONE:
            cidx = action_to_card_idx(action_id)
            st.discard_pile.remove(cidx)
            st.resolving_cards.append(cidx)
            st.event_log.append(f"Star Wars: US triggers {CARDS[cidx].name} from discard!")
            if apply_flower_power_if_us_war(st, Side.US, cidx):
                dispose_card(st, cidx, remove=False)
                return
            trigger_card_event(st, rng, cidx, triggering_player=Side.US, dispose_after=True)
    elif kind == "latam_debt":
        if action_id == ACT_CONFIRM_DONE:
            sa_ussr = [c for c in REGION_COUNTRIES[Region.SOUTH_AMERICA] if st.influence[Side.USSR, c] > 0]
            if sa_ussr:
                st.decision_stack.append(
                    PendingDecision(
                        decision_type=DecisionType.CARD_SELECT_COUNTRY,
                        player=Side.USSR,
                        card_idx=dec.card_idx,
                        ops_remaining=min(2, len(sa_ussr)),
                        prompt="Latin American Debt Crisis: Optionally double USSR influence in up to 2 SA countries",
                        meta={"kind": "double_ussr", "valid_countries": sa_ussr, "allow_done": True},
                    )
                )
        else:
            cidx = action_to_card_idx(action_id)
            st.hands[Side.US].remove(cidx)
            _clear_me_flag_if_lost(st, Side.US, cidx)
            st.known_opp_cards[Side.USSR].discard(cidx)
            dispose_card(st, cidx, remove=False)
            st.event_log.append(f"Latin American Debt Crisis: US discarded {CARDS[cidx].name}.")
    elif kind == "aldrich_ames":
        cidx = action_to_card_idx(action_id)
        st.hands[Side.US].remove(cidx)
        _clear_me_flag_if_lost(st, Side.US, cidx)
        st.known_opp_cards[Side.USSR].discard(cidx)
        dispose_card(st, cidx, remove=False)
        st.event_log.append(f"Aldrich Ames Remix: USSR discarded {CARDS[cidx].name} from US hand.")
    elif kind == "tehran_discard":
        if action_id == ACT_CONFIRM_DONE:
            rng.shuffle(st.draw_pile)
        else:
            cidx = action_to_card_idx(action_id)
            if cidx in st.draw_pile:
                st.draw_pile.remove(cidx)
                dispose_card(st, cidx, remove=False)
            rem = [c for c in dec.meta["valid_cards"] if c != cidx and c in st.draw_pile]
            if rem:
                dec.meta["valid_cards"] = rem
                st.decision_stack.append(dec)
            else:
                rng.shuffle(st.draw_pile)


def _handle_yes_no(
    st: GameState, rng: np.random.Generator, dec: PendingDecision, action_id: int
) -> None:
    kind = dec.meta.get("kind")
    yes = action_id == ACT_CHOICE_YES
    if kind == "olympic_games":
        sponsor: Side = dec.meta["sponsor"]
        if yes:
            while True:
                r_sp = int(rng.integers(1, 7)) + 2
                r_op = int(rng.integers(1, 7))
                if r_sp != r_op:
                    winner = sponsor if r_sp > r_op else sponsor.opponent()
                    adjust_vp(st, 2 if winner == Side.US else -2, "Olympic Games")
                    break
        else:
            degrade_defcon(st, 1, "Olympic Games Boycott")
            if not st.game_over:
                ops = effective_event_ops(st, sponsor, 4)
                push_ops_decision(st, sponsor, ops, card_idx=dec.card_idx, dispose_after=False, vietnam_eligible=True)
    elif kind == "warsaw_pact":
        if yes:
            us_ee = [c for c in EAST_EUROPE_COUNTRIES if st.influence[Side.US, c] > 0]
            if us_ee:
                st.decision_stack.append(
                    PendingDecision(
                        decision_type=DecisionType.CARD_SELECT_COUNTRY,
                        player=Side.USSR,
                        card_idx=dec.card_idx,
                        ops_remaining=min(4, len(us_ee)),
                        prompt="Warsaw Pact: Remove all US inf from 4 Eastern European countries",
                        meta={"kind": "wipe_multi", "target_side": Side.US, "valid_countries": us_ee, "allow_done": False},
                    )
                )
        else:
            push_multi_country_mod(
                st, Side.USSR, 5, 2, +1, Side.USSR, EAST_EUROPE_COUNTRIES,
                "Warsaw Pact: Add 5 USSR inf in EE (max 2/country)", allow_done=False, card_idx=dec.card_idx,
            )
    elif kind == "south_african_unrest":
        sa = COUNTRY_BY_NAME["South Africa"]
        if yes:
            st.influence[Side.USSR, sa] += 2
        else:
            st.influence[Side.USSR, sa] += 1
            adj_sa = list(ADJACENCY[sa])  # Angola, Botswana
            push_multi_country_mod(
                st, Side.USSR, 2, 2, +1, Side.USSR, adj_sa,
                "South African Unrest: Add 2 USSR inf adjacent to South Africa", allow_done=False, card_idx=dec.card_idx,
            )
    elif kind == "cancel_cmc":
        player = dec.player
        if yes:
            cancel_c = cmc_cancel_countries(st, player)
            if len(cancel_c) == 1:
                cid_c = cancel_c[0]
                st.influence[player, cid_c] = max(0, int(st.influence[player, cid_c]) - 2)
                st.effects.discard("cuban_missile_on_us" if player == Side.US else "cuban_missile_on_ussr")
                st.event_log.append(f"{player.name} removes 2 inf from {COUNTRIES[cid_c].name} to CANCEL Cuban Missile Crisis!")
                execute_coup_and_followup(
                    st, rng, player,
                    dec.meta["coup_cid"], dec.meta["coup_ops"], dec.meta["is_free"],
                    dec.meta["che_first"], dec.meta["coup_card_idx"],
                    dec.meta["dispose_after"], dec.meta["remove_after"],
                )
            elif len(cancel_c) > 1:
                st.decision_stack.append(
                    PendingDecision(
                        decision_type=DecisionType.CARD_SELECT_COUNTRY,
                        player=player,
                        card_idx=CMC_CARD_IDX,
                        prompt="Cuban Missile Crisis: Choose country to remove 2 US inf (West Germany or Turkey)",
                        meta={
                            "kind": "cancel_cmc_country",
                            "valid_countries": cancel_c,
                            "allow_done": False,
                            "coup_cid": dec.meta["coup_cid"],
                            "coup_ops": dec.meta["coup_ops"],
                            "is_free": dec.meta["is_free"],
                            "che_first": dec.meta["che_first"],
                            "coup_card_idx": dec.meta["coup_card_idx"],
                            "dispose_after": dec.meta["dispose_after"],
                            "remove_after": dec.meta["remove_after"],
                        },
                    )
                )
        else:
            execute_coup_and_followup(
                st, rng, player,
                dec.meta["coup_cid"], dec.meta["coup_ops"], dec.meta["is_free"],
                dec.meta["che_first"], dec.meta["coup_card_idx"],
                dec.meta["dispose_after"], dec.meta["remove_after"],
            )
    elif kind == "wargames":
        actor: Side = dec.meta["actor"]
        if yes and st.defcon == 2:
            opp = actor.opponent()
            adjust_vp(st, 6 if opp == Side.US else -6, "Wargames (+6 VP to opponent)")
            if not st.game_over:
                st.game_over = True
                st.win_reason = WinReason.WARGAMES
                st.winner = Side.US if st.vp > 0 else (Side.USSR if st.vp < 0 else Side.NEUTRAL)
                st.event_log.append(f"WARGAMES ends the game! Final VP={st.vp} -> {st.winner.name} WINS!")
    elif kind == "grain_sales":
        peek = dec.meta["peek_card"]
        if yes:
            _clear_me_flag_if_lost(st, Side.USSR, peek)
            st.known_opp_cards[Side.US].discard(peek)
            st.event_log.append(f"Grain Sales: US plays {CARDS[peek].name} immediately!")
            if CARDS[peek].is_scoring:
                trigger_card_event(st, rng, peek, triggering_player=Side.US, dispose_after=True)
            else:
                st.decision_stack.append(
                    PendingDecision(
                        decision_type=DecisionType.CHOOSE_PLAY_MODE,
                        player=Side.US,
                        card_idx=peek,
                        prompt=f"Grain Sales: Choose how to play {CARDS[peek].name}",
                    )
                )
        else:
            if peek in st.resolving_cards:
                st.resolving_cards.remove(peek)
            st.hands[Side.USSR].append(peek)
            st.hands[Side.USSR].sort()
            # Only record in known_opp_cards when returned to USSR hand!
            st.known_opp_cards[Side.US].add(peek)
            ops = effective_event_ops(st, Side.US, 2)
            st.event_log.append(f"Grain Sales: US returns {CARDS[peek].name} and conducts {ops} Ops.")
            push_ops_decision(st, Side.US, ops, card_idx=GRAIN_SALES_CARD_IDX, dispose_after=False)
    elif kind == "indo_pak":
        target = COUNTRY_BY_NAME["Pakistan"] if yes else COUNTRY_BY_NAME["India"]
        resolve_war_card(st, rng, dec.meta["actor"], target, threshold=4, vp_reward=2)
    elif kind == "iran_iraq":
        target = COUNTRY_BY_NAME["Iraq"] if yes else COUNTRY_BY_NAME["Iran"]
        resolve_war_card(st, rng, dec.meta["actor"], target, threshold=4, vp_reward=2)
    elif kind == "coup_or_realign":
        actor: Side = dec.meta["actor"]
        ops = dec.meta["ops"]
        regs = dec.meta["regions"]
        ign = dec.meta.get("ignore_defcon", False)
        lbl = dec.meta.get("label", "Event")
        if yes:
            st.decision_stack.append(
                PendingDecision(
                    decision_type=DecisionType.CHOOSE_COUP_TARGET,
                    player=actor,
                    card_idx=dec.card_idx,
                    ops_remaining=ops,
                    prompt=f"{lbl}: Optional free {ops}-Op coup",
                    meta={"is_free": True, "ignore_defcon": ign, "allowed_regions": regs, "optional": True},
                )
            )
        else:
            st.decision_stack.append(
                PendingDecision(
                    decision_type=DecisionType.CHOOSE_REALIGN_TARGET,
                    player=actor,
                    card_idx=dec.card_idx,
                    ops_remaining=ops,
                    prompt=f"{lbl}: Optional free {ops}-Op realignment",
                    meta={"allowed_regions": regs, "ignore_defcon": ign, "optional": True, "rolled_any": False},
                )
            )
    elif kind == "inf_or_realign_4":
        actor: Side = dec.meta["actor"]
        ops = dec.meta.get("ops", 4)
        vietnam_b = dec.meta.get("vietnam_bonus_eligible", False)
        lbl = dec.meta.get("label", "Event")
        if yes:
            started = [bool(st.influence[actor, i] > 0) for i in range(NUM_COUNTRIES)]
            st.decision_stack.append(
                PendingDecision(
                    decision_type=DecisionType.PLACE_INFLUENCE,
                    player=actor,
                    card_idx=dec.card_idx,
                    ops_remaining=ops,
                    prompt=f"{lbl}: Place up to {ops} Ops influence",
                    meta={
                        "started_with_influence": started,
                        "placed_any": False,
                        "optional": True,
                        "vietnam_bonus_eligible": vietnam_b,
                        "dispose_after": False,
                    },
                )
            )
        else:
            st.decision_stack.append(
                PendingDecision(
                    decision_type=DecisionType.CHOOSE_REALIGN_TARGET,
                    player=actor,
                    card_idx=dec.card_idx,
                    ops_remaining=ops,
                    prompt=f"{lbl}: Conduct up to {ops} Ops realignment",
                    meta={"optional": True, "rolled_any": False, "vietnam_bonus_eligible": vietnam_b},
                )
            )
