"""Core Twilight Struggle rules: scoring, ops, coups, realignments, space race, reshuffle."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from engine.board import (
    ADJACENCY,
    COUNTRIES,
    COUNTRY_BY_NAME,
    NUM_COUNTRIES,
    REGION_COUNTRIES,
    REGION_SCORING_VP,
    SE_ASIA_COUNTRIES,
    Region,
    Side,
)
from engine.cards import (
    CARDS,
    CHINA_CARD_IDX,
    Era,
    LATE_WAR_DECK_IDS,
    MID_WAR_DECK_IDS,
    SCORING_CARD_IDS,
)
from engine.state import DecisionType, GamePhase, GameState, PendingDecision, WinReason

# Space Race track: index = target space (1..8) -> (min_ops, max_roll_success, first_vp, second_vp)
SPACE_RACE_TABLE: Dict[int, Tuple[int, int, int, int]] = {
    1: (2, 3, 2, 1),  # Earth Satellite
    2: (2, 4, 0, 0),  # Animal in Space (2 space attempts/turn)
    3: (2, 3, 2, 0),  # Man in Space
    4: (2, 4, 0, 0),  # Man in Earth Orbit (opponent shows headline first)
    5: (3, 3, 3, 1),  # Lunar Orbit
    6: (3, 4, 0, 0),  # Eagle/Bear Has Landed (discard 1 held card)
    7: (3, 3, 4, 2),  # Space Shuttle
    8: (4, 2, 2, 0),  # Space Station (optional 8th AR)
}


def adjust_vp(state: GameState, delta_us: int, reason: str = "", allow_instant_win: bool = True) -> None:
    """Adjust VP (+ favors US, - favors USSR) and check +/-20 instant victory (disabled during Final Scoring)."""
    if delta_us == 0 or state.game_over:
        return
    if allow_instant_win:
        state.vp = max(-20, min(20, state.vp + delta_us))
    else:
        # Official GMT Rule 10.3.2: Final Scoring tallies ALL regions & China Card unclamped without +/-20 early win
        state.vp += delta_us
    if reason:
        sign = "+" if delta_us > 0 else ""
        state.event_log.append(f"VP {sign}{delta_us} ({reason}) -> VP={state.vp}")
    if allow_instant_win:
        if state.vp >= 20:
            state.game_over = True
            state.winner = Side.US
            state.win_reason = WinReason.VP_TRACK
            state.event_log.append("US WINS by reaching +20 VP!")
        elif state.vp <= -20:
            state.game_over = True
            state.winner = Side.USSR
            state.win_reason = WinReason.VP_TRACK
            state.event_log.append("USSR WINS by reaching -20 VP!")


def push_ops_decision(
    state: GameState,
    player: Side,
    ops: int,
    card_idx: Optional[int],
    dispose_after: bool,
    remove_after: bool = False,
    started_with_influence: Optional[List[bool]] = None,
    vietnam_eligible: Optional[bool] = None,
) -> None:
    """Push a standard CHOOSE_OP_TYPE decision (shared by fsm.py and events.py)."""
    started = (
        list(started_with_influence)
        if started_with_influence is not None
        else [bool(state.influence[player, i] > 0) for i in range(NUM_COUNTRIES)]
    )
    v_elig = (card_idx is not None) if vietnam_eligible is None else bool(vietnam_eligible)
    state.decision_stack.append(
        PendingDecision(
            decision_type=DecisionType.CHOOSE_OP_TYPE,
            player=player,
            card_idx=card_idx,
            ops_remaining=ops,
            prompt=f"{player.name}: Choose Operation type ({ops} Ops)",
            meta={
                "started_with_influence": started,
                "dispose_after": dispose_after,
                "remove_after": remove_after,
                "vietnam_eligible": v_elig,
            },
        )
    )


def maybe_trigger_norad(state: GameState, prev_defcon: int) -> None:
    """Track unconditionally whether DEFCON moved to 2 during the current AR (checked with live board & defcon==2 at AR end)."""
    if (
        not state.game_over
        and prev_defcon > 2
        and state.defcon == 2
        and state.phase == GamePhase.ACTION_ROUND
    ):
        state.defcon_moved_to_2_this_ar = True
        state.norad_pending = True


def set_defcon(state: GameState, new_defcon: int, reason: str = "") -> None:
    """Clamp and update DEFCON; triggers DEFCON-1 loss for current phasing player and NORAD on drop to 2."""
    if state.game_over:
        return
    old = state.defcon
    new_defcon = max(1, min(5, new_defcon))
    state.defcon = new_defcon
    if new_defcon != old and reason:
        state.event_log.append(f"DEFCON {old} -> {new_defcon} ({reason})")
    if state.defcon <= 1:
        state.game_over = True
        state.defcon_suicide_player = state.phasing_player
        state.winner = state.phasing_player.opponent()
        state.win_reason = WinReason.DEFCON_SUICIDE
        state.event_log.append(
            f"THERMONUCLEAR WAR (DEFCON 1)! Phasing player {state.phasing_player.name} LOSES; {state.winner.name} WINS!"
        )
        return
    maybe_trigger_norad(state, old)


def degrade_defcon(state: GameState, amount: int = 1, reason: str = "") -> None:
    set_defcon(state, state.defcon - amount, reason=reason)


def improve_defcon(state: GameState, amount: int = 1, reason: str = "") -> None:
    set_defcon(state, state.defcon + amount, reason=reason)


def get_country_controller(state: GameState, country_idx: int) -> Side:
    return state.country_controller(country_idx, COUNTRIES[country_idx].stability)


def is_battleground(state: GameState, country_idx: int, for_scoring: bool = False) -> bool:
    c = COUNTRIES[country_idx]
    if c.is_battleground:
        return True
    # Formosan Resolution (#35): Taiwan counts as an Asia BG FOR SCORING PURPOSES ONLY (never coups/Kitchen Debates/Summit)
    if (
        for_scoring
        and "formosan_resolution" in state.effects
        and c.name == "Taiwan"
        and get_country_controller(state, country_idx) == Side.US
    ):
        return True
    return False


def evaluate_region(
    state: GameState,
    region: Region,
    apply_shuttle: bool = False,
    for_scoring: bool = False,
) -> Dict[str, int]:
    """Compute exact Presence/Domination/Control and VP delta (+US / -USSR) for a region."""
    cids = REGION_COUNTRIES[region]
    total_bg = sum(1 for cid in cids if is_battleground(state, cid, for_scoring=for_scoring))
    us_c = ussr_c = us_bg = ussr_bg = us_adj = ussr_adj = 0
    ussr_controls_adj_bg = False

    for cid in cids:
        ctrl = get_country_controller(state, cid)
        bg = is_battleground(state, cid, for_scoring=for_scoring)
        c = COUNTRIES[cid]
        if ctrl == Side.US:
            us_c += 1
            if bg:
                us_bg += 1
            if c.adj_ussr:
                us_adj += 1
        elif ctrl == Side.USSR:
            ussr_c += 1
            if bg:
                ussr_bg += 1
                if c.adj_us:
                    ussr_controls_adj_bg = True
            if c.adj_us:
                ussr_adj += 1

    # Shuttle Diplomacy (#73): US excludes 1 USSR BG (and -1 USSR country count; optimally Japan in Asia -> also -1 ussr_adj!)
    effective_ussr_bg = ussr_bg
    effective_ussr_c = ussr_c
    effective_ussr_adj = ussr_adj
    if apply_shuttle and "shuttle_diplomacy" in state.effects and region in (Region.MIDDLE_EAST, Region.ASIA):
        if ussr_bg > 0:
            effective_ussr_bg = ussr_bg - 1
            effective_ussr_c = max(0, ussr_c - 1)
            if ussr_controls_adj_bg:
                effective_ussr_adj = max(0, ussr_adj - 1)

    pres_vp, dom_vp, ctrl_vp = REGION_SCORING_VP[region]

    def _tier(my_c: int, opp_c: int, my_bg: int, opp_bg: int, my_non_bg: int) -> Tuple[int, int]:
        # Returns (tier_level 0..3, tier_vp); non-BG count uses TRUE bg count so Shuttle cannot fabricate Domination
        if my_c > opp_c and my_bg == total_bg and total_bg > 0:
            return 3, ctrl_vp  # Control
        if my_c > opp_c and my_bg > opp_bg and my_non_bg > 0:
            return 2, dom_vp   # Domination (more countries, more BGs, at least 1 non-BG)
        if my_c > 0:
            return 1, pres_vp  # Presence
        return 0, 0

    us_tier, us_tier_vp = _tier(us_c, effective_ussr_c, us_bg, effective_ussr_bg, us_c - us_bg)
    ussr_tier, ussr_tier_vp = _tier(effective_ussr_c, us_c, effective_ussr_bg, us_bg, ussr_c - ussr_bg)

    us_total = (0 if us_tier_vp == 999 else us_tier_vp) + us_bg + us_adj
    ussr_total = (0 if ussr_tier_vp == 999 else ussr_tier_vp) + effective_ussr_bg + effective_ussr_adj

    return {
        "us_countries": us_c,
        "ussr_countries": effective_ussr_c,
        "us_bg": us_bg,
        "ussr_bg": effective_ussr_bg,
        "total_bg": total_bg,
        "us_tier": us_tier,
        "ussr_tier": ussr_tier,
        "us_europe_control": int(region == Region.EUROPE and us_tier == 3),
        "ussr_europe_control": int(region == Region.EUROPE and ussr_tier == 3),
        "net_vp": us_total - ussr_total,
    }


def score_region(state: GameState, region: Region, is_final: bool = False) -> None:
    """Resolve regional scoring card (or Final Scoring region)."""
    used_shuttle = (
        not is_final
        and "shuttle_diplomacy" in state.effects
        and region in (Region.MIDDLE_EAST, Region.ASIA)
    )
    info = evaluate_region(state, region, apply_shuttle=used_shuttle, for_scoring=True)
    if used_shuttle:
        state.effects.discard("shuttle_diplomacy")
        if state.shuttle_in_play:
            state.shuttle_in_play = False
            dispose_card(state, 72, remove=False)  # Card #73 (idx 72) now enters discard pile!
        state.event_log.append(f"Shuttle Diplomacy triggered during {region.name} Scoring (-1 USSR BG, card discarded).")

    if info["us_europe_control"]:
        state.game_over = True
        state.winner = Side.US
        state.win_reason = WinReason.EUROPE_CONTROL
        state.event_log.append(
            "Final Scoring: US WINS by Europe Control!" if is_final else "US WINS by Europe Control!"
        )
        return
    if info["ussr_europe_control"]:
        state.game_over = True
        state.winner = Side.USSR
        state.win_reason = WinReason.EUROPE_CONTROL
        state.event_log.append(
            "Final Scoring: USSR WINS by Europe Control!" if is_final else "USSR WINS by Europe Control!"
        )
        return

    adjust_vp(state, info["net_vp"], f"{'Final ' if is_final else ''}{region.name} Scoring", allow_instant_win=not is_final)


def score_se_asia(state: GameState) -> None:
    """Score Southeast Asia Scoring card (+1 per controlled SE Asia country, +2 Thailand)."""
    delta = 0
    for cid in SE_ASIA_COUNTRIES:
        ctrl = get_country_controller(state, cid)
        pts = 2 if COUNTRIES[cid].name == "Thailand" else 1
        if ctrl == Side.US:
            delta += pts
        elif ctrl == Side.USSR:
            delta -= pts
    adjust_vp(state, delta, "Southeast Asia Scoring")


def effective_event_ops(state: GameState, player: Side, base_ops: int) -> int:
    """Apply active Ops modifiers (Containment, Brezhnev, Red Scare) to any card/event base Ops (Rule 7.4.2)."""
    if base_ops <= 0:
        return 0
    delta = 0
    if player == Side.US:
        if "containment_us" in state.effects:
            delta += 1
        if "red_scare_on_us" in state.effects:
            delta -= 1
    elif player == Side.USSR:
        if "brezhnev_ussr" in state.effects:
            delta += 1
        if "red_scare_on_ussr" in state.effects:
            delta -= 1
    return max(1, min(4, base_ops + delta))


def effective_card_ops(state: GameState, player: Side, card_idx: int) -> int:
    """Compute modified Operations value accounting for Containment, Brezhnev, Red Scare."""
    return effective_event_ops(state, player, CARDS[card_idx].ops)


def is_defcon_restricted(state: GameState, region: Region) -> bool:
    """Return True if coups & realignments are banned in this region due to DEFCON."""
    if region == Region.EUROPE and state.defcon <= 4:
        return True
    if region == Region.ASIA and state.defcon <= 3:
        return True
    if region == Region.MIDDLE_EAST and state.defcon <= 2:
        return True
    return False


def is_protected_from_ussr_coup_realign(state: GameState, country_idx: int) -> bool:
    """Check NATO, US/Japan Pact, and The Reformer protections."""
    c = COUNTRIES[country_idx]
    ctrl = get_country_controller(state, country_idx)
    if c.name == "Japan" and "us_japan_pact" in state.effects:
        return True
    if c.region == Region.EUROPE and "nato_active" in state.effects and ctrl == Side.US:
        if c.name == "France" and "de_gaulle_france" in state.effects:
            return False
        if (
            c.name == "West Germany"
            and "willy_brandt_wger" in state.effects
            and "tear_down_wall" not in state.effects
        ):
            return False
        return True
    return False


def legal_influence_targets(
    state: GameState,
    player: Side,
    ops_remaining: int,
    started_with_influence: List[bool],
    asia_only: bool = False,
    se_asia_only: bool = False,
    china_bonus_eligible: bool = False,
    vietnam_bonus_eligible: bool = False,
) -> List[int]:
    """Return country indices where player can legally spend Ops to place +1 influence."""
    if ops_remaining <= 0:
        return []
    opp = player.opponent()
    targets: List[int] = []

    for cid in range(NUM_COUNTRIES):
        c = COUNTRIES[cid]
        if asia_only and c.region != Region.ASIA:
            continue
        if se_asia_only and not c.is_se_asia:
            continue
        if (
            player == Side.USSR
            and "chernobyl_active" in state.effects
            and state.chernobyl_region is not None
            and int(c.region) == state.chernobyl_region
        ):
            continue

        # Must have started AR with influence in country, adjacent to a country with start-of-AR inf,
        # or adjacent to own superpower
        reachable = started_with_influence[cid]
        if not reachable:
            if (player == Side.US and c.adj_us) or (player == Side.USSR and c.adj_ussr):
                reachable = True
            else:
                for nb in ADJACENCY[cid]:
                    if started_with_influence[nb]:
                        reachable = True
                        break
        if not reachable:
            continue

        # Effective ops available for this country includes +1 China/Vietnam bonus if still eligible
        avail_ops = ops_remaining
        if china_bonus_eligible and c.region == Region.ASIA:
            avail_ops += 1
        if vietnam_bonus_eligible and c.is_se_asia:
            avail_ops += 1

        # Cost is 2 Ops if opponent currently controls the country, else 1 Op
        cost = 2 if get_country_controller(state, cid) == opp else 1
        if avail_ops >= cost:
            targets.append(cid)
    return targets


def legal_coup_targets(
    state: GameState,
    player: Side,
    ignore_defcon: bool = False,
    allowed_regions: List[Region] | None = None,
    allowed_countries: List[int] | None = None,
    excluded_countries: List[int] | None = None,
    non_bg_only: bool = False,
) -> List[int]:
    """Return all countries where player may legally attempt a Coup."""
    opp = player.opponent()
    allowed_set = set(allowed_countries) if allowed_countries is not None else None
    excluded_set = set(excluded_countries) if excluded_countries is not None else None
    targets: List[int] = []
    for cid in range(NUM_COUNTRIES):
        if state.influence[opp, cid] <= 0:
            continue
        if allowed_set is not None and cid not in allowed_set:
            continue
        if excluded_set is not None and cid in excluded_set:
            continue
        c = COUNTRIES[cid]
        if allowed_regions is not None and c.region not in allowed_regions:
            continue
        if non_bg_only and is_battleground(state, cid):
            continue
        if not ignore_defcon and is_defcon_restricted(state, c.region):
            continue
        if player == Side.USSR:
            if c.region == Region.EUROPE and "reformer_no_eu_coup" in state.effects:
                continue
            if is_protected_from_ussr_coup_realign(state, cid):
                continue
        targets.append(cid)
    return targets


def legal_realign_targets(
    state: GameState,
    player: Side,
    allowed_regions: List[Region] | None = None,
    ignore_defcon: bool = False,
) -> List[int]:
    """Return all countries where player may legally attempt a Realignment roll."""
    opp = player.opponent()
    targets: List[int] = []
    for cid in range(NUM_COUNTRIES):
        if state.influence[opp, cid] <= 0:
            continue
        c = COUNTRIES[cid]
        if allowed_regions is not None and c.region not in allowed_regions:
            continue
        if not ignore_defcon and is_defcon_restricted(state, c.region):
            continue
        if player == Side.USSR and is_protected_from_ussr_coup_realign(state, cid):
            continue
        targets.append(cid)
    return targets


def resolve_coup(
    state: GameState,
    rng: np.random.Generator,
    player: Side,
    country_idx: int,
    ops: int,
    is_free: bool = False,
) -> int:
    """Execute a Coup roll and apply MilOps, influence swing, DEFCON drop, and effects.
    Returns net amount of opponent influence removed.
    """
    opp = player.opponent()
    c = COUNTRIES[country_idx]

    # Cuban Missile Crisis check
    if (player == Side.US and "cuban_missile_on_us" in state.effects) or (
        player == Side.USSR and "cuban_missile_on_ussr" in state.effects
    ):
        state.game_over = True
        state.winner = opp
        state.win_reason = WinReason.CUBAN_MISSILE_CRISIS
        state.event_log.append(f"{player.name} couped under Cuban Missile Crisis -> {opp.name} WINS!")
        return 0

    # Official GMT Rule 6.3.5 / 8.2.5: Free Coup attempts do NOT count as Military Operations!
    if not is_free:
        state.milops[player] = min(5, state.milops[player] + ops)

    # Battleground coup degrades DEFCON BEFORE Yuri & Samantha VP (immediate DEFCON-1 supersedes VP track)
    bg = is_battleground(state, country_idx, for_scoring=False)
    if bg and not (player == Side.US and "nuclear_subs_us" in state.effects):
        degrade_defcon(state, 1, f"{player.name} Battleground coup in {c.name}")
        if state.game_over:
            return 0

    # Yuri and Samantha: +1 USSR VP per US coup
    if player == Side.US and "yuri_samantha" in state.effects:
        adjust_vp(state, -1, "Yuri and Samantha")
        if state.game_over:
            return 0

    roll = int(rng.integers(1, 7))
    mod = 0
    if "salt_coup_penalty" in state.effects:
        mod -= 1
    if c.region in (Region.CENTRAL_AMERICA, Region.SOUTH_AMERICA):
        if "latam_death_squads_us" in state.effects:
            mod += 1 if player == Side.US else -1
        if "latam_death_squads_ussr" in state.effects:
            mod += 1 if player == Side.USSR else -1

    diff = (roll + ops + mod) - (2 * c.stability)
    removed = 0
    if diff > 0:
        opp_inf = int(state.influence[opp, country_idx])
        removed = min(opp_inf, diff)
        state.influence[opp, country_idx] -= removed
        leftover = diff - removed
        if leftover > 0:
            state.influence[player, country_idx] += leftover
        state.event_log.append(
            f"{player.name} Coup in {c.name}: roll {roll}+{ops} (mod {mod}) vs {2*c.stability} -> "
            f"SUCCESS (-{removed} {opp.name}, +{leftover} {player.name})"
        )
    else:
        state.event_log.append(
            f"{player.name} Coup in {c.name}: roll {roll}+{ops} (mod {mod}) vs {2*c.stability} -> FAILED"
        )
    return removed


def resolve_realignment(
    state: GameState,
    rng: np.random.Generator,
    player: Side,
    country_idx: int,
) -> None:
    """Execute one Realignment roll in country_idx."""
    c = COUNTRIES[country_idx]
    us_mod = 0
    ussr_mod = 0

    if state.influence[Side.US, country_idx] > state.influence[Side.USSR, country_idx]:
        us_mod += 1
    elif state.influence[Side.USSR, country_idx] > state.influence[Side.US, country_idx]:
        ussr_mod += 1

    if c.adj_us:
        us_mod += 1
    if c.adj_ussr:
        ussr_mod += 1

    for nb in ADJACENCY[country_idx]:
        nb_ctrl = get_country_controller(state, nb)
        if nb_ctrl == Side.US:
            us_mod += 1
        elif nb_ctrl == Side.USSR:
            ussr_mod += 1

    if "iran_contra_us" in state.effects:
        us_mod -= 1

    us_roll = int(rng.integers(1, 7)) + us_mod
    ussr_roll = int(rng.integers(1, 7)) + ussr_mod
    diff = us_roll - ussr_roll
    if diff > 0:
        rem = min(int(state.influence[Side.USSR, country_idx]), diff)
        state.influence[Side.USSR, country_idx] -= rem
        state.event_log.append(f"{player.name} Realign {c.name}: US {us_roll} vs USSR {ussr_roll} -> -{rem} USSR")
    elif diff < 0:
        rem = min(int(state.influence[Side.US, country_idx]), -diff)
        state.influence[Side.US, country_idx] -= rem
        state.event_log.append(f"{player.name} Realign {c.name}: US {us_roll} vs USSR {ussr_roll} -> -{rem} US")
    else:
        state.event_log.append(f"{player.name} Realign {c.name}: tie ({us_roll} vs {ussr_roll})")


def can_space_race(state: GameState, player: Side, card_idx: int) -> bool:
    """Check if player can legally send card_idx to the Space Race."""
    if state.phase == GamePhase.HEADLINE:
        return False
    if card_idx == CHINA_CARD_IDX or CARDS[card_idx].is_scoring:
        return False
    cur = state.space_race[player]
    if cur >= 8:
        return False
    max_attempts = 2 if (cur >= 2 and state.space_race[player.opponent()] < 2) else 1
    if state.space_attempts_this_turn[player] >= max_attempts:
        return False
    req_ops = SPACE_RACE_TABLE[cur + 1][0]
    # Official GMT Rule 7.4.2 & FAQ: Ops modifiers (Red Scare / Containment / Brezhnev) apply to Space Race!
    return effective_card_ops(state, player, card_idx) >= req_ops


def advance_space_race(
    state: GameState, player: Side, steps: int = 1, award_only_final: bool = False, reason: str = "Space Race"
) -> None:
    """Advance player's Space Race track by `steps` spaces and award exact milestone VPs."""
    for s in range(steps):
        if state.space_race[player] >= 8 or state.game_over:
            break
        nxt = state.space_race[player] + 1
        opp_already = state.space_race[player.opponent()] >= nxt
        state.space_race[player] = nxt
        _, _, vp_first, vp_second = SPACE_RACE_TABLE[nxt]
        if (not award_only_final) or (s == steps - 1):
            vp_gain = vp_second if opp_already else vp_first
            if vp_gain > 0:
                adjust_vp(state, vp_gain if player == Side.US else -vp_gain, f"{reason} (Space #{nxt})")


def resolve_space_race(state: GameState, rng: np.random.Generator, player: Side, card_idx: int) -> None:
    """Attempt Space Race advancement; discard card regardless of outcome."""
    cur = state.space_race[player]
    nxt = cur + 1
    _, max_roll, vp_first, vp_second = SPACE_RACE_TABLE[nxt]
    state.space_attempts_this_turn[player] += 1
    roll = int(rng.integers(1, 7))
    if roll <= max_roll:
        opp_already = state.space_race[player.opponent()] >= nxt
        state.space_race[player] = nxt
        vp_gain = vp_second if opp_already else vp_first
        state.event_log.append(
            f"{player.name} Space Race ({CARDS[card_idx].name}): roll {roll} <= {max_roll} -> SUCCESS (Space {nxt}, +{vp_gain} VP)"
        )
        if vp_gain > 0:
            adjust_vp(state, vp_gain if player == Side.US else -vp_gain, f"Space Race #{nxt}")
    else:
        state.event_log.append(
            f"{player.name} Space Race ({CARDS[card_idx].name}): roll {roll} > {max_roll} -> FAILED"
        )
    dispose_card(state, card_idx, remove=False)


def dispose_card(state: GameState, card_idx: int, remove: bool = False) -> None:
    """Place resolved card into Discard Pile, Removed Pile, or flip China Card."""
    if card_idx in state.resolving_cards:
        state.resolving_cards.remove(card_idx)
    if card_idx == CHINA_CARD_IDX:
        # Already handed off face-down when played
        return
    if card_idx == 72 and state.shuttle_in_play:
        # Card #73 Shuttle Diplomacy is held in front of US (not discarded until ME/Asia scoring!)
        return
    if remove:
        state.removed_pile.append(card_idx)
    else:
        state.discard_pile.append(card_idx)


def draw_one_card(state: GameState, rng: np.random.Generator) -> int | None:
    """Draw top card from draw pile, automatically reshuffling discard pile when empty!"""
    if not state.draw_pile:
        if not state.discard_pile:
            return None
        state.draw_pile = list(state.discard_pile)
        state.discard_pile.clear()
        rng.shuffle(state.draw_pile)
        state.reshuffle_count += 1
        state.turns_since_last_reshuffle = 0
        state.event_log.append(
            f"=== RESHUFFLE #{state.reshuffle_count}: {len(state.draw_pile)} discard cards shuffled into draw pile ==="
        )
    return state.draw_pile.pop()


def transition_war_stage_and_deal(state: GameState, rng: np.random.Generator) -> None:
    """Add Mid War (Turn 4) or Late War (Turn 8) cards into draw pile and deal up to hand limit."""
    # Exact Twilight Struggle rule: Mid War / Late War cards are shuffled ONLY with the existing draw pile!
    if state.turn >= 4 and not state.mid_war_added:
        mw_to_add = [c for c in state.not_yet_added if c in MID_WAR_DECK_IDS]
        state.not_yet_added = [c for c in state.not_yet_added if c not in MID_WAR_DECK_IDS]
        state.draw_pile.extend(mw_to_add)
        rng.shuffle(state.draw_pile)
        state.mid_war_added = True
        state.war_stage = Era.MID_WAR
        state.event_log.append(
            f"=== MID WAR BEGINS (Turn {state.turn}): +{len(mw_to_add)} Mid War cards shuffled into draw pile ({len(state.draw_pile)} total) ==="
        )

    if state.turn >= 8 and not state.late_war_added:
        lw_to_add = [c for c in state.not_yet_added if c in LATE_WAR_DECK_IDS]
        state.not_yet_added = [c for c in state.not_yet_added if c not in LATE_WAR_DECK_IDS]
        state.draw_pile.extend(lw_to_add)
        rng.shuffle(state.draw_pile)
        state.late_war_added = True
        state.war_stage = Era.LATE_WAR
        state.event_log.append(
            f"=== LATE WAR BEGINS (Turn {state.turn}): +{len(lw_to_add)} Late War cards shuffled into draw pile ({len(state.draw_pile)} total) ==="
        )

    limit = state.hand_size_limit()
    # Deal alternating USSR then US until both reach limit (or deck exhausted)
    while len(state.hands[Side.USSR]) < limit or len(state.hands[Side.US]) < limit:
        drew_any = False
        for side in (Side.USSR, Side.US):
            if len(state.hands[side]) < limit:
                card = draw_one_card(state, rng)
                if card is not None:
                    state.hands[side].append(card)
                    drew_any = True
        if not drew_any:
            break
    state.hands[Side.US].sort()
    state.hands[Side.USSR].sort()


def check_held_scoring_cards(state: GameState) -> bool:
    """End-of-turn check: holding a Scoring Card loses the game immediately."""
    us_holds = any(c in SCORING_CARD_IDS for c in state.hands[Side.US])
    ussr_holds = any(c in SCORING_CARD_IDS for c in state.hands[Side.USSR])
    if us_holds and ussr_holds:
        state.game_over = True
        state.winner = Side.NEUTRAL
        state.win_reason = WinReason.HELD_SCORING_CARD
        state.event_log.append("BOTH sides held a Scoring Card at end of turn -> DRAW!")
        return True
    if us_holds:
        state.game_over = True
        state.winner = Side.USSR
        state.held_scoring_player = Side.US
        state.win_reason = WinReason.HELD_SCORING_CARD
        state.event_log.append("US HELD A SCORING CARD at end of turn -> USSR WINS!")
        return True
    if ussr_holds:
        state.game_over = True
        state.winner = Side.US
        state.held_scoring_player = Side.USSR
        state.win_reason = WinReason.HELD_SCORING_CARD
        state.event_log.append("USSR HELD A SCORING CARD at end of turn -> US WINS!")
        return True
    return False
