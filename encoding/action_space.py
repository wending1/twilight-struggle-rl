"""Fixed 224-action atomic action vocabulary for Twilight Struggle."""

from __future__ import annotations

from engine.board import COUNTRIES, NUM_COUNTRIES, Region
from engine.cards import CARDS, NUM_CARDS

# Fixed atomic action ID ranges (Total = 224 actions)
CARD_ACTION_OFFSET = 0                                   # 0..109   (110 cards)
COUNTRY_ACTION_OFFSET = CARD_ACTION_OFFSET + NUM_CARDS   # 110..193 (84 countries)
META_ACTION_OFFSET = COUNTRY_ACTION_OFFSET + NUM_COUNTRIES  # 194

ACT_MODE_EVENT = META_ACTION_OFFSET + 0            # 194
ACT_MODE_OPS_ONLY = META_ACTION_OFFSET + 1         # 195
ACT_MODE_OPS_EVENT_FIRST = META_ACTION_OFFSET + 2  # 196
ACT_MODE_OPS_EVENT_AFTER = META_ACTION_OFFSET + 3  # 197
ACT_MODE_SPACE_RACE = META_ACTION_OFFSET + 4       # 198

ACT_OP_INFLUENCE = META_ACTION_OFFSET + 5          # 199
ACT_OP_COUP = META_ACTION_OFFSET + 6               # 200
ACT_OP_REALIGN = META_ACTION_OFFSET + 7            # 201

ACT_CONFIRM_DONE = META_ACTION_OFFSET + 8          # 202
ACT_CHOICE_YES = META_ACTION_OFFSET + 9            # 203
ACT_CHOICE_NO = META_ACTION_OFFSET + 10            # 204

REGION_ACTION_OFFSET = META_ACTION_OFFSET + 11     # 205..210 (6 regions)
DEFCON_ACTION_OFFSET = REGION_ACTION_OFFSET + 6    # 211..215 (DEFCON 1..5)
# 216..223 reserved (always masked False)
NUM_ACTIONS = 224

_META_NAMES = {
    ACT_MODE_EVENT: "Play as Event",
    ACT_MODE_OPS_ONLY: "Play for Operations",
    ACT_MODE_OPS_EVENT_FIRST: "Play for Ops (Opponent Event First)",
    ACT_MODE_OPS_EVENT_AFTER: "Play for Ops (Opponent Event After)",
    ACT_MODE_SPACE_RACE: "Send to Space Race",
    ACT_OP_INFLUENCE: "Ops: Place Influence",
    ACT_OP_COUP: "Ops: Coup",
    ACT_OP_REALIGN: "Ops: Realignment",
    ACT_CONFIRM_DONE: "Confirm / Done",
    ACT_CHOICE_YES: "Yes",
    ACT_CHOICE_NO: "No",
}


def card_action(card_idx: int) -> int:
    return CARD_ACTION_OFFSET + card_idx


def country_action(country_idx: int) -> int:
    return COUNTRY_ACTION_OFFSET + country_idx


def region_action(region: Region) -> int:
    return REGION_ACTION_OFFSET + int(region)


def defcon_action(level: int) -> int:
    assert 1 <= level <= 5
    return DEFCON_ACTION_OFFSET + (level - 1)


def is_card_action(action_id: int) -> bool:
    return CARD_ACTION_OFFSET <= action_id < COUNTRY_ACTION_OFFSET


def is_country_action(action_id: int) -> bool:
    return COUNTRY_ACTION_OFFSET <= action_id < META_ACTION_OFFSET


def is_region_action(action_id: int) -> bool:
    return REGION_ACTION_OFFSET <= action_id < DEFCON_ACTION_OFFSET


def is_defcon_action(action_id: int) -> bool:
    return DEFCON_ACTION_OFFSET <= action_id < DEFCON_ACTION_OFFSET + 5


def action_to_card_idx(action_id: int) -> int:
    assert is_card_action(action_id)
    return action_id - CARD_ACTION_OFFSET


def action_to_country_idx(action_id: int) -> int:
    assert is_country_action(action_id)
    return action_id - COUNTRY_ACTION_OFFSET


def action_to_region(action_id: int) -> Region:
    assert is_region_action(action_id)
    return Region(action_id - REGION_ACTION_OFFSET)


def action_to_defcon(action_id: int) -> int:
    assert is_defcon_action(action_id)
    return (action_id - DEFCON_ACTION_OFFSET) + 1


def action_name(action_id: int) -> str:
    """Human-readable label for any atomic action ID."""
    if is_card_action(action_id):
        c = CARDS[action_to_card_idx(action_id)]
        return f"Card #{c.card_num}: {c.name} ({c.ops} Ops)"
    if is_country_action(action_id):
        c = COUNTRIES[action_to_country_idx(action_id)]
        return f"Country: {c.name} (Stab {c.stability})"
    if action_id in _META_NAMES:
        return _META_NAMES[action_id]
    if is_region_action(action_id):
        return f"Region: {action_to_region(action_id).name.replace('_', ' ').title()}"
    if is_defcon_action(action_id):
        return f"Set DEFCON {action_to_defcon(action_id)}"
    return f"Reserved({action_id})"
