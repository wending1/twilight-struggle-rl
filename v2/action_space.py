"""v2 774-Action Space with Single-Step Joint (Card x PlayMode) AR Decisions.

Action ID layout (100% superset of v1's 0..223 atomic actions):
  0..109   (110): Single-card select (Headline, Quagmire/Bear Trap discard, Blockade/SALT/Ask Not/etc.)
  110..193  (84): Country select (Setup, Place Influence, Coup, Realignment, Card target)
  194..223  (30): Meta / OpType (199=Inf, 200=Coup, 201=Realign) / Confirm(202) / Yes(203) / No(204) / Region / DEFCON
  224..773 (550): Joint (PlayMode x Card) AR action block (`224 + mode_slot * 110 + card_idx`):
                    mode_slot 0 = Play as Event
                    mode_slot 1 = Play for Ops Only
                    mode_slot 2 = Play for Ops (Opponent Event First)
                    mode_slot 3 = Play for Ops (Opponent Event After)
                    mode_slot 4 = Send to Space Race
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from encoding.action_space import (
    ACT_CONFIRM_DONE,
    ACT_MODE_EVENT,
    ACT_MODE_OPS_EVENT_AFTER,
    ACT_MODE_OPS_EVENT_FIRST,
    ACT_MODE_OPS_ONLY,
    ACT_MODE_SPACE_RACE,
    NUM_ACTIONS as NUM_ACTIONS_V1,
    action_name as action_name_v1,
    action_to_card_idx,
    card_action,
)
from engine.board import Side
from engine.cards import CARDS, CHINA_CARD_IDX, NUM_CARDS
from engine.events import is_event_playable
from engine.fsm import TwilightStruggleEnv, get_legal_action_mask
from engine.rules import can_space_race
from engine.state import DecisionType, GameState

NUM_JOINT_MODES = 5
JOINT_AR_OFFSET = NUM_ACTIONS_V1                                  # 224
NUM_ACTIONS_V2 = JOINT_AR_OFFSET + NUM_JOINT_MODES * NUM_CARDS    # 774

_MODE_SLOT_TO_V1 = (
    ACT_MODE_EVENT,
    ACT_MODE_OPS_ONLY,
    ACT_MODE_OPS_EVENT_FIRST,
    ACT_MODE_OPS_EVENT_AFTER,
    ACT_MODE_SPACE_RACE,
)
_V1_MODE_TO_SLOT = {act: slot for slot, act in enumerate(_MODE_SLOT_TO_V1)}
_MODE_SLOT_NAMES = (
    "Event",
    "Ops",
    "Ops (Opp Event 1st)",
    "Ops (Opp Event After)",
    "Space Race",
)


def joint_ar_action(card_idx: int, mode_slot: int) -> int:
    assert 0 <= card_idx < NUM_CARDS
    assert 0 <= mode_slot < NUM_JOINT_MODES
    return JOINT_AR_OFFSET + mode_slot * NUM_CARDS + card_idx


def is_joint_ar_action(action_id: int) -> bool:
    return JOINT_AR_OFFSET <= action_id < NUM_ACTIONS_V2


def split_joint_ar_action(action_id: int) -> Tuple[int, int]:
    """Return `(card_idx, mode_slot)` for a joint AR action ID in 224..773."""
    assert is_joint_ar_action(action_id)
    rel = action_id - JOINT_AR_OFFSET
    return rel % NUM_CARDS, rel // NUM_CARDS


def v1_mode_to_slot(v1_mode_action: int) -> int:
    return _V1_MODE_TO_SLOT[v1_mode_action]


def slot_to_v1_mode(mode_slot: int) -> int:
    return _MODE_SLOT_TO_V1[mode_slot]


def legal_mode_slots_for_ar_card(state: GameState, player: Side, cidx: int) -> List[int]:
    """Return the exact list of legal mode_slots (0..4) for playing `cidx` on `CHOOSE_AR_CARD`.

    Matches `engine/fsm.py` `CHOOSE_AR_CARD` + `CHOOSE_PLAY_MODE` 100% bit-for-bit!
    Returns empty list ONLY when `cidx` is a Quagmire/Bear Trap escape discard (no play mode).
    """
    card = CARDS[cidx]
    trapped = (player == Side.US and "quagmire_us" in state.effects) or (
        player == Side.USSR and "bear_trap_ussr" in state.effects
    )
    if trapped and not card.is_scoring:
        return []  # Escape discard -> single-card action 0..109 (no play mode!)

    me_flag = "missile_envy_on_us" if player == Side.US else "missile_envy_on_ussr"
    if me_flag in state.effects and card.card_num == 49:
        return [1]  # Mandatory Ops-only play

    if card.is_scoring:
        return [0]  # Event only
    if cidx == CHINA_CARD_IDX:
        return [1]  # Ops only

    slots: List[int] = []
    playable = is_event_playable(state, player, cidx)
    if card.side == player or card.side == Side.NEUTRAL:
        if playable:
            slots.append(0)  # Event
        slots.append(1)      # Ops only
    else:
        if playable:
            slots.append(2)  # Ops (Opp Event First)
            slots.append(3)  # Ops (Opp Event After)
        else:
            slots.append(1)  # Ops only (event blocked / unplayable)
    if can_space_race(state, player, cidx):
        slots.append(4)      # Space Race
    return slots


def get_legal_action_mask_v2(state: GameState) -> np.ndarray:
    """Build exact 774-dim boolean legal mask (merges CHOOSE_AR_CARD + CHOOSE_PLAY_MODE into 224..773)."""
    mask_v1 = get_legal_action_mask(state)
    mask_v2 = np.zeros(NUM_ACTIONS_V2, dtype=bool)
    dec = state.current_decision
    if state.game_over or dec is None:
        return mask_v2

    if dec.decision_type != DecisionType.CHOOSE_AR_CARD:
        mask_v2[:NUM_ACTIONS_V1] = mask_v1
        return mask_v2

    player = dec.player
    if mask_v1[ACT_CONFIRM_DONE]:
        mask_v2[ACT_CONFIRM_DONE] = True

    legal_cards = np.flatnonzero(mask_v1[:NUM_CARDS])
    for a in legal_cards:
        cidx = action_to_card_idx(int(a))
        slots = legal_mode_slots_for_ar_card(state, player, cidx)
        if not slots:
            # Quagmire / Bear Trap escape discard -> stays in single-card range 0..109
            mask_v2[card_action(cidx)] = True
        else:
            for slot in slots:
                mask_v2[joint_ar_action(cidx, slot)] = True
    return mask_v2


def step_env_v2(env: TwilightStruggleEnv, action_id: int) -> Tuple[GameState, bool]:
    """Execute one v2 action on `TwilightStruggleEnv` (atomically stepping card + mode for 224..773)."""
    if is_joint_ar_action(action_id):
        cidx, mode_slot = split_joint_ar_action(action_id)
        st, done = env.step(card_action(cidx))
        if (
            not done
            and st.current_decision is not None
            and st.current_decision.decision_type == DecisionType.CHOOSE_PLAY_MODE
        ):
            st, done = env.step(slot_to_v1_mode(mode_slot))
        return st, done
    return env.step(int(action_id))


def action_name_v2(action_id: int) -> str:
    if is_joint_ar_action(action_id):
        cidx, slot = split_joint_ar_action(action_id)
        c = CARDS[cidx]
        return f"AR #{c.card_num}: {c.name} ({c.ops}★) [{_MODE_SLOT_NAMES[slot]}]"
    return action_name_v1(action_id)
