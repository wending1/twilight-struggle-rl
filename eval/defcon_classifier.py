"""Pure-Python / NumPy Bounded-Minimax DEFCON-1 & Stop-Reason Classifier (ZERO PyTorch import!).

Shared by both `eval/arena.py` and `training/rollout_pool.py` CPU worker processes so
single-process and multi-process rollout telemetry stay 100% bit-for-bit identical without
importing PyTorch inside worker processes.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from encoding.action_space import (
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
    is_card_action,
    is_country_action,
)
from engine.board import Side
from engine.cards import CARDS
from engine.fsm import TwilightStruggleEnv
from engine.rules import is_battleground
from engine.state import DecisionType, GameState, WinReason

STOP_REASON_KEYS: Tuple[str, ...] = (
    "VP_TRACK",
    "FINAL_SCORING",
    "DEFCON_FORCED",
    "DEFCON_UNFORCED",
    "WARGAMES",
    "EUROPE_CONTROL",
    "HELD_SCORING_CARD",
    "CUBAN_MISSILE_CRISIS",
)


def empty_stop_reasons() -> Dict[str, int]:
    """Return a fresh stop-reason counter object with all 8 canonical keys initialized to 0."""
    return {k: 0 for k in STOP_REASON_KEYS}


def _can_survive_ar_minimax(root_state: GameState, loser: Side, node_budget: int = 96) -> bool:
    """Bounded-minimax survival check from AR start: returns True iff `loser` had at least one
    legal root play that survives the Action Round without losing by DEFCON 1 against adversarial
    opponent coups/responses.
    """
    start_turn = root_state.turn
    start_phase = root_state.phase
    start_ar = root_state.action_round
    budget = [max(8, int(node_budget))]

    def _step_clone(st: GameState, aid: int) -> GameState:
        sim = TwilightStruggleEnv.__new__(TwilightStruggleEnv)
        sim.us_handicap = 2
        sim.include_optional = True
        sim.rng = np.random.default_rng(777)
        sim.state = st.clone()
        sim.step(aid)
        return sim.state

    def _ordered_actions(st: GameState, is_max: bool) -> List[int]:
        dec = st.current_decision
        if dec is None:
            return []
        sim = TwilightStruggleEnv.__new__(TwilightStruggleEnv)
        sim.state = st
        legal = np.flatnonzero(sim.legal_action_mask()).tolist()
        if len(legal) <= 1:
            return legal
        dt = dec.decision_type
        if dt == DecisionType.PLACE_INFLUENCE:
            # Placing influence never lowers DEFCON; 1 legal country suffices to preserve survival
            return legal[:1]
        if is_max:
            if dt == DecisionType.CHOOSE_AR_CARD:
                def _card_key(a: int) -> Tuple[int, int]:
                    if a == ACT_CONFIRM_DONE:
                        return (0, a)
                    if is_card_action(a):
                        c = CARDS[action_to_card_idx(a)]
                        risk = 2 if c.defcon_suicide_risk else (0 if not c.is_scoring else 1)
                        return (risk, -c.ops)
                    return (1, a)
                return sorted(legal, key=_card_key)
            if dt == DecisionType.CHOOSE_PLAY_MODE:
                prio = {
                    ACT_MODE_SPACE_RACE: 0,
                    ACT_MODE_OPS_ONLY: 1,
                    ACT_MODE_OPS_EVENT_AFTER: 2,
                    ACT_MODE_EVENT: 3,
                    ACT_MODE_OPS_EVENT_FIRST: 4,
                }
                return sorted(legal, key=lambda a: prio.get(a, 9))
            if dt == DecisionType.CHOOSE_OP_TYPE:
                prio = {ACT_OP_INFLUENCE: 0, ACT_CONFIRM_DONE: 1, ACT_OP_REALIGN: 2, ACT_OP_COUP: 3}
                return sorted(legal, key=lambda a: prio.get(a, 9))
            if dt == DecisionType.CHOOSE_COUP_TARGET:
                return sorted(
                    legal,
                    key=lambda a: (
                        1 if (is_country_action(a) and is_battleground(st, action_to_country_idx(a))) else 0,
                        a,
                    ),
                )
            return legal[:6]
        else:
            # Opponent (MIN) tries to force DEFCON 1 ASAP: coups & battlegrounds first!
            if dt == DecisionType.CHOOSE_OP_TYPE:
                prio = {ACT_OP_COUP: 0, ACT_OP_INFLUENCE: 1, ACT_OP_REALIGN: 2, ACT_CONFIRM_DONE: 3}
                return sorted(legal, key=lambda a: prio.get(a, 9))[:2]
            if dt == DecisionType.CHOOSE_COUP_TARGET:
                ordered = sorted(
                    legal,
                    key=lambda a: (
                        0 if (is_country_action(a) and is_battleground(st, action_to_country_idx(a))) else 1,
                        a,
                    ),
                )
                return ordered[:2]
            if dt == DecisionType.CARD_YES_NO:
                return sorted(legal, key=lambda a: (0 if a == ACT_CHOICE_YES else 1))
            return legal[:4]

    def _search(st: GameState, depth: int) -> bool:
        if st.game_over:
            return not (st.win_reason == WinReason.DEFCON_SUICIDE and st.defcon_suicide_player == loser)
        if (
            st.turn != start_turn
            or st.phase != start_phase
            or st.action_round != start_ar
            or st.phasing_player != loser
        ):
            return True  # Survived the entire Action Round without DEFCON 1!
        dec = st.current_decision
        if dec is None or depth >= 14 or budget[0] <= 0:
            return False
        is_max = dec.player == loser
        actions = _ordered_actions(st, is_max)
        if not actions:
            return False
        if is_max:
            for aid in actions:
                if budget[0] <= 0:
                    break
                budget[0] -= 1
                try:
                    nxt = _step_clone(st, aid)
                except Exception:
                    continue
                if _search(nxt, depth + 1):
                    return True
            return False
        else:
            for aid in actions:
                if budget[0] <= 0:
                    break
                budget[0] -= 1
                try:
                    nxt = _step_clone(st, aid)
                except Exception:
                    continue
                if not _search(nxt, depth + 1):
                    return False
            return True

    return _search(root_state, 0)


def classify_defcon_suicide(state: GameState) -> Tuple[Optional[Side], Optional[Side], bool]:
    """Classify a DEFCON-1 ending as unforced blunder vs. true forced trap.

    Returns `(loser, trigger_actor, is_forced_trap)`:
      - `loser`: phasing player who lost by DEFCON 1 (`state.defcon_suicide_player`).
      - `trigger_actor`: player who clicked the final atomic action dropping DEFCON 2 -> 1.
      - `is_forced_trap`: When an AR-start snapshot is present (`state.ar_start_snapshot`), runs
        a bounded-minimax survival check (budget=96 nodes) over `loser`'s root legal AR plays:
          * False (`DEFCON_UNFORCED`) if ANY legal play avoided DEFCON 1 (even if opponent clicked
            the CIA/Lone Gunman coup trigger after a voluntary blunder).
          * True (`DEFCON_FORCED`) if NO legal play could survive the AR (including true hand
            squeezes / Quagmire / Missile Envy traps even when `trigger_actor == loser`).
        Falls back to `trigger_actor != loser` for Headline endings or synthetic states without a snapshot.
    """
    if state.win_reason != WinReason.DEFCON_SUICIDE:
        return None, None, False
    loser = state.defcon_suicide_player
    trigger_actor = state.history[-1].player if state.history else loser
    snap = state.ar_start_snapshot
    if (
        loser is not None
        and snap is not None
        and snap.current_decision is not None
        and snap.current_decision.decision_type == DecisionType.CHOOSE_AR_CARD
        and snap.current_decision.player == loser
    ):
        is_forced_trap = not _can_survive_ar_minimax(snap, loser, node_budget=96)
        return loser, trigger_actor, is_forced_trap
    is_forced_trap = loser is not None and trigger_actor is not None and trigger_actor != loser
    return loser, trigger_actor, is_forced_trap


def classify_stop_reason(state: GameState) -> str:
    """Map a terminal GameState to its exact canonical stop-reason key (incl. DEFCON_FORCED vs DEFCON_UNFORCED)."""
    wr = state.win_reason
    if wr == WinReason.DEFCON_SUICIDE:
        _, _, is_forced_trap = classify_defcon_suicide(state)
        return "DEFCON_FORCED" if is_forced_trap else "DEFCON_UNFORCED"
    name = wr.name
    return name if name in STOP_REASON_KEYS else "FINAL_SCORING"
