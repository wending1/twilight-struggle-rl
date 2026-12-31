"""Full Twilight Struggle GameState including war stages, reshuffle tracking, effects, and decision stack."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional, Set

import numpy as np

from engine.board import (
    COUNTRY_BY_NAME,
    INITIAL_US_INFLUENCE,
    INITIAL_USSR_INFLUENCE,
    NUM_COUNTRIES,
    Side,
)
from engine.cards import (
    CARDS,
    CHINA_CARD_IDX,
    EARLY_WAR_DECK_IDS,
    Era,
    MID_WAR_DECK_IDS,
    LATE_WAR_DECK_IDS,
)


class GamePhase(IntEnum):
    SETUP = 0
    HEADLINE = 1
    ACTION_ROUND = 2
    MILOPS_CHECK = 3
    END_TURN = 4
    FINAL_SCORING = 5
    GAME_OVER = 6


class DecisionType(IntEnum):
    NONE = 0
    SETUP_INFLUENCE = 1          # Setup: USSR 6 EE, US 7 WE, US +2 handicap
    CHOOSE_HEADLINE = 2          # Pick card for Headline phase
    CHOOSE_AR_CARD = 3           # Pick card to play in Action Round (incl. China Card)
    CHOOSE_PLAY_MODE = 4         # Event / Ops / Ops+EventFirst / Ops+EventAfter / Space
    CHOOSE_OP_TYPE = 5           # Influence / Coup / Realign
    PLACE_INFLUENCE = 6          # Pick country to spend 1 (or 2) Ops on (+ optional Done)
    CHOOSE_COUP_TARGET = 7       # Pick country to Coup
    CHOOSE_REALIGN_TARGET = 8    # Pick country to Realign
    CARD_SELECT_COUNTRY = 9      # Card event asks to select a country (e.g. Decolonization, Socialist Govs)
    CARD_SELECT_CARD = 10        # Card event asks to select/discard a card (e.g. Blockade, Quagmire)
    CARD_YES_NO = 11             # Binary event decision (e.g. Olympic Games, Wargames, Grain Sales)
    CARD_SELECT_REGION = 12      # Pick a region (e.g. Chernobyl, Cambridge Five)
    CARD_SELECT_DEFCON = 13      # Pick a DEFCON level (e.g. How I Learned to Stop Worrying)


class WinReason(IntEnum):
    NONE = 0
    VP_TRACK = 1                 # Reached +20 (US) or -20 (USSR)
    EUROPE_CONTROL = 2           # Europe Scoring Control auto-win
    DEFCON_SUICIDE = 3           # Phasing player caused DEFCON 1
    HELD_SCORING_CARD = 4        # Held a scoring card at end of turn
    WARGAMES = 5                 # Wargames ended the game at DEFCON 2
    FINAL_SCORING = 6            # Turn 10 Final Scoring
    CUBAN_MISSILE_CRISIS = 7     # Coup while under Cuban Missile Crisis


# Canonical persistent effect names (fixed order -> fixed vector indices!)
EFFECT_FLAGS: List[str] = [
    # Turn-long effects (cleared at end of turn)
    "containment_us",            # +1 Ops for US (max 4)
    "brezhnev_ussr",             # +1 Ops for USSR (max 4)
    "red_scare_on_us",           # -1 Ops for US (min 1)
    "red_scare_on_ussr",         # -1 Ops for USSR (min 1)
    "vietnam_revolts",           # +1 Ops for USSR in SE Asia
    "nuclear_subs_us",           # US BG coups don't degrade DEFCON
    "salt_coup_penalty",         # -1 to all coup rolls this turn
    "iran_contra_us",            # -1 to US realignment rolls this turn
    "yuri_samantha",             # USSR +1 VP per US coup this turn
    "north_sea_oil_ar8",         # US gets AR8 this turn
    "latam_death_squads_us",     # US +1 / USSR -1 to C/SA coups this turn
    "latam_death_squads_ussr",   # USSR +1 / US -1 to C/SA coups this turn
    "u2_incident_turn",          # +1 USSR VP if UN Intervention played this turn
    "cia_hand_revealed",         # USSR hand revealed to US this turn
    "lone_gunman_hand_revealed", # US hand revealed to USSR this turn
    "cuban_missile_on_us",       # US loses on coup unless cancels
    "cuban_missile_on_ussr",     # USSR loses on coup unless cancels
    "chernobyl_active",          # USSR blocked from placing inf in chernobyl_region
    # Multi-turn / permanent game effects
    "nato_enabled",              # Marshall Plan or Warsaw Pact played
    "nato_active",               # USSR cannot coup/realign US-controlled Europe
    "de_gaulle_france",          # Cancels NATO in France
    "willy_brandt_wger",         # Cancels NATO in West Germany
    "us_japan_pact",             # USSR cannot coup/realign Japan
    "formosan_resolution",       # Taiwan counts as BG if US controls
    "camp_david_accords",        # Prevents Arab-Israeli War
    "flower_power",              # USSR +2 VP per US war card
    "evil_empire",               # Cancels Flower Power
    "iron_lady",                 # Prevents Socialist Governments
    "north_sea_oil_no_opec",     # Prevents OPEC permanently
    "reformer_no_eu_coup",       # USSR cannot coup in Europe
    "john_paul_ii",              # Enables Solidarity
    "tear_down_wall",            # Cancels Willy Brandt
    "norad_active",              # US +1 inf when DEFCON drops to 2
    "awacs_no_muslim_rev",       # Prevents Muslim Revolution
    "iranian_hostage",           # Terrorism discards 2 from US
    "shuttle_diplomacy",         # -1 USSR BG on next ME/Asia scoring
    "quagmire_us",               # US trapped in Quagmire
    "bear_trap_ussr",            # USSR trapped in Bear Trap
    "we_will_bury_you_pending",  # USSR +3 VP unless US plays UN Intervention
    "aldrich_ames_revealed",     # US hand revealed rest of turn
    "cambridge_five_used",       # Info flag
    "missile_envy_on_us",        # US must play Missile Envy next AR
    "missile_envy_on_ussr",      # USSR must play Missile Envy next AR
]
EFFECT_INDEX: Dict[str, int] = {name: i for i, name in enumerate(EFFECT_FLAGS)}
NUM_EFFECT_FLAGS = 48  # Padded to fixed 48 slots for vector stability
assert len(EFFECT_FLAGS) <= NUM_EFFECT_FLAGS

TURN_SCOPED_EFFECTS: Set[str] = {
    "containment_us",
    "brezhnev_ussr",
    "red_scare_on_us",
    "red_scare_on_ussr",
    "vietnam_revolts",
    "nuclear_subs_us",
    "salt_coup_penalty",
    "iran_contra_us",
    "yuri_samantha",
    "north_sea_oil_ar8",
    "latam_death_squads_us",
    "latam_death_squads_ussr",
    "u2_incident_turn",
    "cia_hand_revealed",
    "lone_gunman_hand_revealed",
    "cuban_missile_on_us",
    "cuban_missile_on_ussr",
    "chernobyl_active",
    "aldrich_ames_revealed",
}


@dataclass
class PendingDecision:
    decision_type: DecisionType
    player: Side
    prompt: str = ""
    card_idx: Optional[int] = None
    ops_remaining: int = 0
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ActionRecord:
    step: int
    turn: int
    ar: int
    player: Side
    decision_type: DecisionType
    action_id: int
    public: bool = True
    summary: str = ""


@dataclass
class GameState:
    # Board influence: shape (2, 84) -> [Side.US, Side.USSR] x 84 countries
    influence: np.ndarray = field(
        default_factory=lambda: np.zeros((2, NUM_COUNTRIES), dtype=np.int16)
    )

    # Core tracks
    vp: int = 0  # Positive = US ahead, Negative = USSR ahead; +/-20 instant win
    defcon: int = 5  # 5 down to 1 (1 = immediate loss for phasing player)
    turn: int = 1  # 1..10
    war_stage: Era = Era.EARLY_WAR
    action_round: int = 0  # 0 during Headline, 1..7 (or 8) during ARs
    phase: GamePhase = GamePhase.SETUP
    phasing_player: Side = Side.USSR

    # MilOps & Space Race
    milops: List[int] = field(default_factory=lambda: [0, 0])  # [US, USSR]
    milops_vp_lost: List[int] = field(default_factory=lambda: [0, 0])  # Cumulative net VP lost to opp from MilOps [US, USSR]
    space_race: List[int] = field(default_factory=lambda: [0, 0])  # [US, USSR] 0..8
    space_attempts_this_turn: List[int] = field(default_factory=lambda: [0, 0])

    # China Card (Card #6 -> idx 5)
    china_owner: Side = Side.USSR
    china_face_up: bool = True

    # Deck, War-Stage & Reshuffle State (100% card conservation!)
    draw_pile: List[int] = field(default_factory=list)
    discard_pile: List[int] = field(default_factory=list)
    removed_pile: List[int] = field(default_factory=list)
    not_yet_added: List[int] = field(default_factory=list)
    hands: List[List[int]] = field(default_factory=lambda: [[], []])  # [US, USSR]
    pending_headline: List[Optional[int]] = field(default_factory=lambda: [None, None])
    resolving_cards: List[int] = field(default_factory=list)

    # Reshuffle & War-stage tracking (explicitly vectorized for RL!)
    mid_war_added: bool = False
    late_war_added: bool = False
    reshuffle_count: int = 0
    turns_since_last_reshuffle: int = 0

    # Imperfect-information visibility tracking
    # known_opp_cards[observer_side] = set of card_idx known to be in opponent's hand
    known_opp_cards: List[Set[int]] = field(default_factory=lambda: [set(), set()])

    # Active persistent effects
    effects: Set[str] = field(default_factory=set)
    chernobyl_region: Optional[int] = None

    # Decision stack (top = current atomic decision!)
    decision_stack: List[PendingDecision] = field(default_factory=list)

    # Turn sub-state tracking
    headline_queue: List[tuple] = field(default_factory=list)  # [(Side, card_idx), ...]
    headline_revealed_side: Optional[Side] = None  # Space Race #4: side whose Headline is revealed first
    ar_subturn_index: int = 0  # 0 = USSR AR, 1 = US AR within an AR number
    us_played_ar8: bool = False
    ussr_played_ar8: bool = False
    space6_resolved_this_turn: bool = False
    shuttle_in_play: bool = False  # Card #73 (idx 72) held in front of US until ME/Asia scoring!
    defcon_moved_to_2_this_ar: bool = False  # True whenever DEFCON dropped >2 -> 2 during current AR
    norad_pending: bool = False  # Alias synced with defcon_moved_to_2_this_ar
    step_count: int = 0

    # Terminal outcome
    game_over: bool = False
    winner: Optional[Side] = None  # Side.US, Side.USSR, or Side.NEUTRAL (draw)
    win_reason: WinReason = WinReason.NONE
    defcon_suicide_player: Optional[Side] = None
    held_scoring_player: Optional[Side] = None

    # Structured public & private history (feeds LLM action sequence & GUI log)
    history: List[ActionRecord] = field(default_factory=list)
    card_history: List[Dict[str, Any]] = field(default_factory=list)
    event_log: List[str] = field(default_factory=list)
    # Ephemeral non-cloned AR-start snapshot used strictly post-mortem on DEFCON_SUICIDE endings
    ar_start_snapshot: Optional["GameState"] = field(default=None, repr=False, compare=False)

    @property
    def current_decision(self) -> Optional[PendingDecision]:
        return self.decision_stack[-1] if self.decision_stack else None

    @property
    def active_player(self) -> Side:
        if self.decision_stack:
            return self.decision_stack[-1].player
        return self.phasing_player

    def max_ars_this_turn(self) -> int:
        return 6 if self.turn <= 3 else 7

    def hand_size_limit(self) -> int:
        return 8 if self.turn <= 3 else 9

    def total_cards_accounted(self) -> int:
        """Invariant check: must ALWAYS equal 110 (all cards including China Card)."""
        total = (
            1  # China Card is tracked separately via china_owner
            + int(self.shuttle_in_play)  # Shuttle Diplomacy (#73) held in front of US until scored
            + len(self.draw_pile)
            + len(self.discard_pile)
            + len(self.removed_pile)
            + len(self.not_yet_added)
            + len(self.hands[Side.US])
            + len(self.hands[Side.USSR])
            + sum(1 for c in self.pending_headline if c is not None)
            + len(self.resolving_cards)
            + len(self.headline_queue)
        )
        return total

    def country_controller(self, country_idx: int, stability: int) -> Side:
        us_inf = int(self.influence[Side.US, country_idx])
        ussr_inf = int(self.influence[Side.USSR, country_idx])
        if us_inf - ussr_inf >= stability:
            return Side.US
        if ussr_inf - us_inf >= stability:
            return Side.USSR
        return Side.NEUTRAL

    def clone(self) -> "GameState":
        """Fast deep copy for MCTS/search or branching."""
        return GameState(
            influence=self.influence.copy(),
            vp=self.vp,
            defcon=self.defcon,
            turn=self.turn,
            war_stage=self.war_stage,
            action_round=self.action_round,
            phase=self.phase,
            phasing_player=self.phasing_player,
            milops=list(self.milops),
            milops_vp_lost=list(self.milops_vp_lost),
            space_race=list(self.space_race),
            space_attempts_this_turn=list(self.space_attempts_this_turn),
            china_owner=self.china_owner,
            china_face_up=self.china_face_up,
            draw_pile=list(self.draw_pile),
            discard_pile=list(self.discard_pile),
            removed_pile=list(self.removed_pile),
            not_yet_added=list(self.not_yet_added),
            hands=[list(self.hands[0]), list(self.hands[1])],
            pending_headline=list(self.pending_headline),
            resolving_cards=list(self.resolving_cards),
            mid_war_added=self.mid_war_added,
            late_war_added=self.late_war_added,
            reshuffle_count=self.reshuffle_count,
            turns_since_last_reshuffle=self.turns_since_last_reshuffle,
            known_opp_cards=[set(self.known_opp_cards[0]), set(self.known_opp_cards[1])],
            effects=set(self.effects),
            chernobyl_region=self.chernobyl_region,
            decision_stack=[
                PendingDecision(
                    d.decision_type, d.player, d.prompt, d.card_idx, d.ops_remaining, copy.deepcopy(d.meta)
                )
                for d in self.decision_stack
            ],
            headline_queue=list(self.headline_queue),
            headline_revealed_side=self.headline_revealed_side,
            ar_subturn_index=self.ar_subturn_index,
            us_played_ar8=self.us_played_ar8,
            ussr_played_ar8=self.ussr_played_ar8,
            space6_resolved_this_turn=self.space6_resolved_this_turn,
            shuttle_in_play=self.shuttle_in_play,
            defcon_moved_to_2_this_ar=self.defcon_moved_to_2_this_ar,
            norad_pending=self.norad_pending,
            step_count=self.step_count,
            game_over=self.game_over,
            winner=self.winner,
            win_reason=self.win_reason,
            defcon_suicide_player=self.defcon_suicide_player,
            held_scoring_player=self.held_scoring_player,
            history=list(self.history),
            card_history=list(self.card_history),
            event_log=list(self.event_log),
        )


def create_initial_state(
    rng: np.random.Generator,
    us_handicap: int = 2,
    include_optional: bool = True,
) -> GameState:
    """Initialize Deluxe Edition Twilight Struggle with US +2 handicap & optional cards."""
    state = GameState()

    # Base starting influence on board
    for name, amt in INITIAL_US_INFLUENCE.items():
        state.influence[Side.US, COUNTRY_BY_NAME[name]] = amt
    for name, amt in INITIAL_USSR_INFLUENCE.items():
        state.influence[Side.USSR, COUNTRY_BY_NAME[name]] = amt

    # Build initial Early War draw pile (Deluxe + Optional cards)
    ew = [c for c in EARLY_WAR_DECK_IDS]
    mw = [c for c in MID_WAR_DECK_IDS]
    lw = [c for c in LATE_WAR_DECK_IDS]
    if not include_optional:
        ew = [c for c in ew if not CARDS[c].is_optional]
        mw = [c for c in mw if not CARDS[c].is_optional]
        lw = [c for c in lw if not CARDS[c].is_optional]

    state.draw_pile = list(ew)
    rng.shuffle(state.draw_pile)
    state.not_yet_added = list(mw) + list(lw)

    # Official GMT Rule 3.1: Deal Turn 1 hands (8 cards each, alternating USSR then US) BEFORE Setup Influence
    # so both players may examine their Turn 1 cards while deploying setup & US +2 handicap influence!
    limit = state.hand_size_limit()
    while len(state.hands[Side.USSR]) < limit or len(state.hands[Side.US]) < limit:
        for side in (Side.USSR, Side.US):
            if len(state.hands[side]) < limit and state.draw_pile:
                state.hands[side].append(state.draw_pile.pop())
    state.hands[Side.US].sort()
    state.hands[Side.USSR].sort()

    # Setup decision stack (LIFO: push in reverse order!)
    # 1. USSR places 6 influence in Eastern Europe
    # 2. US places 7 influence in Western Europe
    # 3. US places +2 handicap influence in any US-occupied country
    if us_handicap > 0:
        state.decision_stack.append(
            PendingDecision(
                decision_type=DecisionType.SETUP_INFLUENCE,
                player=Side.US,
                prompt=f"US Handicap (+{us_handicap}): Place influence in any country with US influence",
                ops_remaining=us_handicap,
                meta={"mode": "us_handicap"},
            )
        )
    state.decision_stack.append(
        PendingDecision(
            decision_type=DecisionType.SETUP_INFLUENCE,
            player=Side.US,
            prompt="US Setup: Place 7 influence in Western Europe",
            ops_remaining=7,
            meta={"mode": "us_west_europe"},
        )
    )
    state.decision_stack.append(
        PendingDecision(
            decision_type=DecisionType.SETUP_INFLUENCE,
            player=Side.USSR,
            prompt="USSR Setup: Place 6 influence in Eastern Europe",
            ops_remaining=6,
            meta={"mode": "ussr_east_europe"},
        )
    )

    state.phase = GamePhase.SETUP
    state.phasing_player = Side.USSR
    state.event_log.append(
        f"Game initialized: Deluxe Edition (110 cards, US +{us_handicap} handicap). Early War begins."
    )
    return state
