"""High-speed NumPy fixed-length perspective-invariant state vectorization for Twilight Struggle.

Produces a deterministic float32 vector of fixed length (ACTOR_STATE_DIM = 3802:
BASE_ACTOR_STATE_DIM = 3738 + DECISION_AUX_DIM = 64) at ~15x the speed of naive Python loops
by precomputing static country/card tables and vectorizing influence/control/region ops in NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from encoding.action_space import NUM_ACTIONS
from engine.board import (
    COUNTRIES,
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
    EARLY_WAR_DECK_IDS,
    LATE_WAR_DECK_IDS,
    MID_WAR_DECK_IDS,
    NUM_CARDS,
    SCORING_CARD_IDS,
)
from engine.events import is_event_playable
from engine.fsm import get_legal_action_mask
from engine.rules import effective_card_ops
from engine.state import EFFECT_INDEX, GameState, NUM_EFFECT_FLAGS

# Exact fixed dimensions (BASE_ACTOR_STATE_DIM = 3738 preserved for 100% checkpoint compatibility!)
GLOBAL_DIM = 96
EFFECTS_DIM = NUM_EFFECT_FLAGS                     # 48
COUNTRY_FEAT_DIM = 18
COUNTRIES_DIM = NUM_COUNTRIES * COUNTRY_FEAT_DIM   # 84 * 18 = 1512
CARD_FEAT_DIM = 16
CARDS_DIM = NUM_CARDS * CARD_FEAT_DIM              # 110 * 16 = 1760
REGION_FEAT_DIM = 14
REGIONS_DIM = 7 * REGION_FEAT_DIM                  # 6 regions + SE Asia = 98
LEGAL_MASK_DIM = NUM_ACTIONS                       # 224

BASE_ACTOR_STATE_DIM = (
    GLOBAL_DIM + EFFECTS_DIM + COUNTRIES_DIM + CARDS_DIM + REGIONS_DIM + LEGAL_MASK_DIM
)  # 3738
DECISION_AUX_DIM = 64                              # Sub-decision kind, active card ID & tactical flags
TURN_PLAY_HIST_DIM = NUM_CARDS                     # Full current-turn public card play history (110 cards)
ACTOR_STATE_DIM = BASE_ACTOR_STATE_DIM + DECISION_AUX_DIM + TURN_PLAY_HIST_DIM  # 3912

_CARD_IDX_BY_NUM = {c.card_num: i for i, c in enumerate(CARDS)}

BASE_CRITIC_EXTRA_DIM = NUM_CARDS * 2              # true_opp_hand[110] + true_draw_pile[110] = 220
OPP_MODE_DIM = 8                                   # [self, league, aggro, control, realign, space, defcon, sankt]
CRITIC_EXTRA_DIM = BASE_CRITIC_EXTRA_DIM + OPP_MODE_DIM    # 228
CRITIC_STATE_DIM = ACTOR_STATE_DIM + CRITIC_EXTRA_DIM      # 4140

OPP_MODE_BUCKETS = (
    "self",
    "league",
    "style_aggro",
    "style_control",
    "style_realign",
    "style_space",
    "style_defcon",
    "style_sankt",
)
OPP_MODE_INDEX = {name: i for i, name in enumerate(OPP_MODE_BUCKETS)}

_DECISION_KIND_INDEX = {
    # CARD_YES_NO kinds (10)
    "olympic_games": 1,
    "warsaw_pact": 2,
    "south_african_unrest": 3,
    "cancel_cmc": 4,
    "wargames": 5,
    "grain_sales": 6,
    "indo_pak": 7,
    "iran_iraq": 8,
    "coup_or_realign": 9,
    "inf_or_realign_4": 10,
    # CARD_SELECT_COUNTRY kinds (9)
    "multi_mod": 11,
    "destalin_remove": 12,
    "wipe_side": 13,
    "wipe_multi": 14,
    "double_ussr": 15,
    "brush_war": 16,
    "junta_place": 17,
    "cancel_cmc_country": 18,
    "match_opp": 19,
    # CARD_SELECT_CARD kinds (10)
    "blockade": 20,
    "un_intervention": 21,
    "missile_envy_give": 22,
    "space6_discard": 23,
    "salt_retrieve": 24,
    "ask_not": 25,
    "star_wars": 26,
    "latam_debt": 27,
    "aldrich_ames": 28,
    "tehran_discard": 29,
    # CARD_SELECT_REGION & SETUP_INFLUENCE modes (4)
    "chernobyl": 30,
    "setup:ussr_east_europe": 31,
    "setup:us_west_europe": 32,
    "setup:us_handicap": 33,
}


def resolve_opp_bucket_idx(mode: str, style_key: str = "") -> int:
    """Map rollout `(mode, style_key)` into canonical 0..7 critic opponent bucket."""
    if mode in ("self", "explore_eps", "explore_temp"):
        return 0
    if mode == "league":
        return 1
    if style_key in OPP_MODE_INDEX:
        return OPP_MODE_INDEX[style_key]
    return 3  # Default heuristic / heuristic_v2 -> control-style bucket


@dataclass(frozen=True)
class VectorSchema:
    global_slice: slice = slice(0, GLOBAL_DIM)
    effects_slice: slice = slice(GLOBAL_DIM, GLOBAL_DIM + EFFECTS_DIM)
    countries_slice: slice = slice(GLOBAL_DIM + EFFECTS_DIM, GLOBAL_DIM + EFFECTS_DIM + COUNTRIES_DIM)
    cards_slice: slice = slice(
        GLOBAL_DIM + EFFECTS_DIM + COUNTRIES_DIM,
        GLOBAL_DIM + EFFECTS_DIM + COUNTRIES_DIM + CARDS_DIM,
    )
    regions_slice: slice = slice(
        GLOBAL_DIM + EFFECTS_DIM + COUNTRIES_DIM + CARDS_DIM,
        GLOBAL_DIM + EFFECTS_DIM + COUNTRIES_DIM + CARDS_DIM + REGIONS_DIM,
    )
    legal_mask_slice: slice = slice(
        GLOBAL_DIM + EFFECTS_DIM + COUNTRIES_DIM + CARDS_DIM + REGIONS_DIM,
        BASE_ACTOR_STATE_DIM,
    )
    base_actor_slice: slice = slice(0, BASE_ACTOR_STATE_DIM)
    decision_aux_slice: slice = slice(BASE_ACTOR_STATE_DIM, BASE_ACTOR_STATE_DIM + DECISION_AUX_DIM)
    turn_play_hist_slice: slice = slice(BASE_ACTOR_STATE_DIM + DECISION_AUX_DIM, ACTOR_STATE_DIM)


SCHEMA = VectorSchema()

# ----------------------------------------------------------------------
# Precomputed Static NumPy Lookup Tables (computed ONCE at module import!)
# ----------------------------------------------------------------------
_C_STAB = np.array([c.stability for c in COUNTRIES], dtype=np.int16)
_C_STAB_NORM = _C_STAB.astype(np.float32) / 5.0
_C_BG_BASE = np.array([c.is_battleground for c in COUNTRIES], dtype=bool)
_C_REGION = np.array([int(c.region) for c in COUNTRIES], dtype=np.int8)
_C_SE_ASIA = np.array([c.is_se_asia for c in COUNTRIES], dtype=bool)
_C_ADJ_US = np.array([c.adj_us for c in COUNTRIES], dtype=bool)
_C_ADJ_USSR = np.array([c.adj_ussr for c in COUNTRIES], dtype=bool)
_TAIWAN_IDX = next(c.idx for c in COUNTRIES if c.name == "Taiwan")
_THAILAND_IDX = next(c.idx for c in COUNTRIES if c.name == "Thailand")

HIST_LEN = 32

# Static country template (per observer side: 0=US, 1=USSR) covering cols 3, 8..16
_C_STATIC = [np.zeros((NUM_COUNTRIES, COUNTRY_FEAT_DIM), dtype=np.float32) for _ in range(2)]
for _obs in (0, 1):
    _C_STATIC[_obs][:, 3] = _C_STAB_NORM
    _C_STATIC[_obs][np.arange(NUM_COUNTRIES), 8 + _C_REGION] = 1.0
    _C_STATIC[_obs][:, 14] = _C_SE_ASIA.astype(np.float32)
    _C_STATIC[_obs][:, 15] = (_C_ADJ_US if _obs == 0 else _C_ADJ_USSR).astype(np.float32)
    _C_STATIC[_obs][:, 16] = (_C_ADJ_USSR if _obs == 0 else _C_ADJ_US).astype(np.float32)

# Region masks & scoring VP lookup
_REG_MASKS = [(_C_REGION == int(r)) for r in Region]
_REG_COUNTS = [float(len(REGION_COUNTRIES[r])) for r in Region]
_REG_VP_TABLE = [REGION_SCORING_VP[r] for r in Region]
_SE_ASIA_LEN = float(len(SE_ASIA_COUNTRIES))

# Static card tables (per observer side: 0=US, 1=USSR) covering cols 8, 10..15
_K_BASE_OPS = np.array([c.ops for c in CARDS], dtype=np.int16)
_K_IS_SCORING = np.array([c.is_scoring for c in CARDS], dtype=bool)
_K_EW_MASK = np.zeros(NUM_CARDS, dtype=bool); _K_EW_MASK[EARLY_WAR_DECK_IDS] = True
_K_MW_MASK = np.zeros(NUM_CARDS, dtype=bool); _K_MW_MASK[MID_WAR_DECK_IDS] = True
_K_LW_MASK = np.zeros(NUM_CARDS, dtype=bool); _K_LW_MASK[LATE_WAR_DECK_IDS] = True
_EW_LEN = float(max(1, len(EARLY_WAR_DECK_IDS)))
_MW_LEN = float(max(1, len(MID_WAR_DECK_IDS)))
_LW_LEN = float(max(1, len(LATE_WAR_DECK_IDS)))

_K_STATIC = [np.zeros((NUM_CARDS, CARD_FEAT_DIM), dtype=np.float32) for _ in range(2)]
for _obs in (0, 1):
    _opp = 1 - _obs
    _K_STATIC[_obs][:, 8] = _K_BASE_OPS.astype(np.float32) / 4.0
    for _ci, _card in enumerate(CARDS):
        if int(_card.side) == _obs:
            _K_STATIC[_obs][_ci, 10] = 1.0
        elif int(_card.side) == _opp:
            _K_STATIC[_obs][_ci, 11] = 1.0
        else:
            _K_STATIC[_obs][_ci, 12] = 1.0
        if _card.is_scoring:
            _K_STATIC[_obs][_ci, 13] = 1.0
        if _card.remove_after_event:
            _K_STATIC[_obs][_ci, 14] = 1.0
        _K_STATIC[_obs][_ci, 15] = float(_card.era) / 2.0


def _cards_needed_next_turn(state: GameState) -> int:
    next_turn = min(10, state.turn + 1)
    next_limit = 8 if next_turn <= 3 else 9
    ars_left = max(0, state.max_ars_this_turn() - state.action_round)
    est_us_end = max(0, len(state.hands[Side.US]) - ars_left)
    est_ussr_end = max(0, len(state.hands[Side.USSR]) - ars_left)
    return max(0, next_limit - est_us_end) + max(0, next_limit - est_ussr_end)


def vectorize_actor_state(state: GameState, observer: Side | None = None, legal_mask: np.ndarray | None = None) -> np.ndarray:
    """Fast pure-NumPy encoding of GameState -> fixed float32[3738] (strictly imperfect info)."""
    if observer is None:
        observer = state.active_player
    obs_i = int(observer)
    opp_i = 1 - obs_i
    opp = Side(opp_i)
    vec = np.zeros(ACTOR_STATE_DIM, dtype=np.float32)

    # ------------------------------------------------------------------
    # 1. Global Tracks, War Stage, Deck & Reshuffle Dynamics (96 floats)
    # ------------------------------------------------------------------
    g = vec[SCHEMA.global_slice]
    g[0] = 1.0 if obs_i == 0 else 0.0
    g[1] = 1.0 if int(state.phasing_player) == obs_i else 0.0

    my_vp = float(state.vp if obs_i == 0 else -state.vp)
    g[2] = my_vp / 20.0
    if my_vp >= 15:
        g[3] = 1.0
    if my_vp <= -15:
        g[4] = 1.0

    defcon = state.defcon
    g[5] = defcon / 5.0
    g[6 + (defcon - 1)] = 1.0
    if defcon == 2:
        g[11] = 1.0

    g[12] = state.turn / 10.0
    g[13 + min(9, max(0, state.turn - 1))] = 1.0

    g[23 + int(state.war_stage)] = 1.0
    if state.mid_war_added:
        g[26] = 1.0
    if state.late_war_added:
        g[27] = 1.0
    g[28] = max(0, 4 - state.turn) / 3.0
    g[29] = max(0, 8 - state.turn) / 7.0

    max_ars = state.max_ars_this_turn()
    g[30] = state.action_round / 8.0
    g[31] = max(0, max_ars - state.action_round) / 7.0
    g[32 + int(state.phase)] = 1.0

    g[39] = state.milops[obs_i] / 5.0
    g[40] = state.milops[opp_i] / 5.0
    g[41] = max(0, defcon - state.milops[obs_i]) / 5.0
    g[42] = max(0, defcon - state.milops[opp_i]) / 5.0

    g[43] = state.space_race[obs_i] / 8.0
    g[44] = state.space_race[opp_i] / 8.0
    g[45] = state.space_attempts_this_turn[obs_i] / 2.0
    g[46] = state.space_attempts_this_turn[opp_i] / 2.0

    if int(state.china_owner) == obs_i:
        g[47] = 1.0
    if state.china_face_up:
        g[48] = 1.0
    if int(state.china_owner) == obs_i and state.china_face_up:
        g[49] = 1.0

    draw_n = len(state.draw_pile)
    g[50] = draw_n / 110.0
    g[51] = len(state.discard_pile) / 110.0
    g[52] = len(state.removed_pile) / 110.0
    g[53] = len(state.not_yet_added) / 110.0
    g[54] = min(4, state.reshuffle_count) / 4.0
    g[55] = min(5, state.turns_since_last_reshuffle) / 5.0
    if draw_n < _cards_needed_next_turn(state):
        g[56] = 1.0

    # ------------------------------------------------------------------
    # 4 (Computed early so card zone bitmasks feed both Global & Cards!)
    # ------------------------------------------------------------------
    kmat = vec[SCHEMA.cards_slice].reshape(NUM_CARDS, CARD_FEAT_DIM)
    kmat[:] = _K_STATIC[obs_i]

    # Fast effective ops vector (net modifier sum before clamping to [1, 4], matching engine/rules.py)
    eff_ops = _K_BASE_OPS.copy()
    has_pos = eff_ops > 0
    ops_delta = 0
    if obs_i == 0:
        if "containment_us" in state.effects:
            ops_delta += 1
        if "red_scare_on_us" in state.effects:
            ops_delta -= 1
    else:
        if "brezhnev_ussr" in state.effects:
            ops_delta += 1
        if "red_scare_on_ussr" in state.effects:
            ops_delta -= 1
    if ops_delta != 0:
        eff_ops[has_pos] = np.clip(eff_ops[has_pos] + ops_delta, 1, 4)
    kmat[:, 9] = eff_ops.astype(np.float32) / 4.0

    # Default every card to Zone 5 (UNSEEN_ACTIVE_POOL), then overwrite known public/private zones!
    zones = np.full(NUM_CARDS, 5, dtype=np.int8)
    if state.not_yet_added:
        zones[state.not_yet_added] = 6
    if state.discard_pile:
        zones[state.discard_pile] = 2
    if state.removed_pile:
        zones[state.removed_pile] = 3
    if state.resolving_cards:
        zones[state.resolving_cards] = 4
    if state.headline_queue:
        zones[[c for _, c in state.headline_queue]] = 4
    if state.shuttle_in_play:
        zones[72] = 4  # Card #73 Shuttle Diplomacy held in front of US until scored
    dec_cur = state.current_decision
    if (
        dec_cur is not None
        and int(dec_cur.player) == obs_i
        and dec_cur.meta.get("kind") == "tehran_discard"
        and dec_cur.meta.get("valid_cards")
    ):
        zones[dec_cur.meta["valid_cards"]] = 4
    # Space Race #4 (Man in Earth Orbit): reveal opponent's pending Headline when opponent revealed first
    if state.headline_revealed_side is not None and int(state.headline_revealed_side) == opp_i:
        opp_hl_rev = state.pending_headline[opp_i]
        if opp_hl_rev is not None:
            zones[opp_hl_rev] = 4
    if state.known_opp_cards[obs_i]:
        for kc in state.known_opp_cards[obs_i]:
            if zones[kc] == 5:  # Never overwrite public discard/removed/resolving zones
                zones[kc] = 1
    if state.hands[obs_i]:
        zones[state.hands[obs_i]] = 0
    my_hl = state.pending_headline[obs_i]
    if my_hl is not None:
        zones[my_hl] = 7
    zones[CHINA_CARD_IDX] = 0 if int(state.china_owner) == obs_i else 1

    kmat[np.arange(NUM_CARDS), zones] = 1.0

    # Finish Global counters using vectorized `zones`
    my_scoring = int(np.sum((zones == 0) & _K_IS_SCORING))
    disc_scoring = int(np.sum((zones == 2) & _K_IS_SCORING))
    unseen_scoring = int(np.sum(((zones == 5) | (zones == 1)) & _K_IS_SCORING))
    g[57] = len(state.hands[obs_i]) / 10.0
    g[58] = len(state.hands[opp_i]) / 10.0
    g[59] = my_scoring / 7.0
    g[60] = disc_scoring / 7.0
    g[61] = unseen_scoring / 7.0

    if state.phase.name == "ACTION_ROUND":
        if observer == Side.USSR:
            extra_ussr_ar8 = 1 if (state.space_race[1] >= 8 and state.space_race[0] < 8 and not state.ussr_played_ar8) else 0
            ars_remaining_for_me = max(0, max_ars - state.action_round + (1 if state.ar_subturn_index == 0 else 0) + extra_ussr_ar8)
        else:
            us_has_ar8 = ("north_sea_oil_ar8" in state.effects) or (state.space_race[0] >= 8 and state.space_race[1] < 8)
            extra_ar8 = 1 if (us_has_ar8 and not state.us_played_ar8) else 0
            ars_remaining_for_me = max(0, max_ars - state.action_round + 1 + extra_ar8)
    else:
        ars_remaining_for_me = max_ars
    if my_scoring > 0 and my_scoring >= max(1, ars_remaining_for_me):
        g[62] = 1.0

    unseen_mask = (zones == 5)
    g[63] = float(np.sum(unseen_mask & _K_EW_MASK)) / _EW_LEN
    g[64] = float(np.sum(unseen_mask & _K_MW_MASK)) / _MW_LEN
    g[65] = float(np.sum(unseen_mask & _K_LW_MASK)) / _LW_LEN

    dec = state.current_decision
    if dec is not None:
        g[66 + int(dec.decision_type)] = 1.0
        g[80] = min(8, dec.ops_remaining) / 8.0
        g[81] = min(8, len(state.decision_stack)) / 8.0
        if dec.card_idx is not None:
            c = CARDS[dec.card_idx]
            g[82] = c.ops / 4.0
            g[83] = 1.0 if int(c.side) == obs_i else (-1.0 if int(c.side) == opp_i else 0.0)
            if c.is_scoring:
                g[84] = 1.0
            if c.defcon_suicide_risk:
                g[85] = 1.0
    if "chernobyl_active" in state.effects and state.chernobyl_region is not None:
        reg_i = int(state.chernobyl_region)
        if 0 <= reg_i < 6:
            g[86 + reg_i] = 1.0
        g[92] = 1.0
    # Explicit DEFCON-2 phasing-turn & Space-#4 Headline-reveal interaction flags (previously unused g[93..95]):
    # Separates opp-turn DEFCON-2 instant-win opportunities (CIA/Lone Gunman/Grain Sales/Olympic) from own-turn suicide!
    if defcon == 2:
        if int(state.phasing_player) != obs_i:
            g[93] = 1.0
        else:
            g[94] = 1.0
    if state.phase.name == "HEADLINE" and state.space_race[opp_i] >= 4 and state.space_race[obs_i] < 4:
        g[95] = 1.0

    # ------------------------------------------------------------------
    # 2. Active Persistent Effects (48 floats)
    # ------------------------------------------------------------------
    eff = vec[SCHEMA.effects_slice]
    for name in state.effects:
        ei = EFFECT_INDEX.get(name)
        if ei is not None:
            eff[ei] = 1.0

    # ------------------------------------------------------------------
    # 3. 84-Country Board Matrix (Pure NumPy vectorized!)
    # ------------------------------------------------------------------
    cmat = vec[SCHEMA.countries_slice].reshape(NUM_COUNTRIES, COUNTRY_FEAT_DIM)
    cmat[:] = _C_STATIC[obs_i]

    my_inf = state.influence[obs_i]
    opp_inf = state.influence[opp_i]
    diff = my_inf - opp_inf
    my_ctrl = diff >= _C_STAB
    opp_ctrl = (-diff) >= _C_STAB
    uncontrolled = ~(my_ctrl | opp_ctrl)

    bg_mask = _C_BG_BASE
    if "formosan_resolution" in state.effects:
        us_ctrl_tw = (state.influence[0, _TAIWAN_IDX] - state.influence[1, _TAIWAN_IDX]) >= _C_STAB[_TAIWAN_IDX]
        if us_ctrl_tw:
            bg_mask = _C_BG_BASE.copy()
            bg_mask[_TAIWAN_IDX] = True

    cmat[:, 0] = np.minimum(10.0, my_inf.astype(np.float32)) / 10.0
    cmat[:, 1] = np.minimum(10.0, opp_inf.astype(np.float32)) / 10.0
    cmat[:, 2] = np.clip(diff.astype(np.float32) / 10.0, -1.0, 1.0)
    cmat[:, 4] = _C_BG_BASE.astype(np.float32)  # True BG for coups/DEFCON; Formosan applies ONLY to Asia scoring below
    cmat[:, 5] = my_ctrl.astype(np.float32)
    cmat[:, 6] = opp_ctrl.astype(np.float32)
    cmat[:, 7] = uncontrolled.astype(np.float32)

    # DEFCON coup legality per region
    reg_open = np.array(
        [defcon > 4, defcon > 3, defcon > 2, True, True, True], dtype=np.float32
    )
    cmat[:, 17] = reg_open[_C_REGION]

    # ------------------------------------------------------------------
    # 5. Live 7-Region Scoring Preview (Pure NumPy vectorized!)
    # ------------------------------------------------------------------
    rmat = vec[SCHEMA.regions_slice].reshape(7, REGION_FEAT_DIM)
    my_adj_opp_sp = _C_ADJ_USSR if obs_i == 0 else _C_ADJ_US
    opp_adj_my_sp = _C_ADJ_US if obs_i == 0 else _C_ADJ_USSR

    shuttle_on = "shuttle_diplomacy" in state.effects
    for r_i in range(6):
        rm = _REG_MASKS[r_i]
        tot_bg = int(np.sum(rm & bg_mask))
        mc_true = int(np.sum(rm & my_ctrl))
        oc_true = int(np.sum(rm & opp_ctrl))
        mbg_true = int(np.sum(rm & my_ctrl & bg_mask))
        obg_true = int(np.sum(rm & opp_ctrl & bg_mask))
        madj = int(np.sum(rm & my_ctrl & my_adj_opp_sp))
        oadj = int(np.sum(rm & opp_ctrl & opp_adj_my_sp))
        mc, oc, mbg, obg = mc_true, oc_true, mbg_true, obg_true
        if shuttle_on and r_i in (int(Region.MIDDLE_EAST), int(Region.ASIA)):
            if obs_i == 1 and mbg_true > 0:
                mbg = mbg_true - 1
                mc = max(0, mc_true - 1)
                if np.any(rm & my_ctrl & bg_mask & my_adj_opp_sp):
                    madj = max(0, madj - 1)
            elif obs_i == 0 and obg_true > 0:
                obg = obg_true - 1
                oc = max(0, oc_true - 1)
                if np.any(rm & opp_ctrl & bg_mask & opp_adj_my_sp):
                    oadj = max(0, oadj - 1)

        pres_vp, dom_vp, ctrl_vp = _REG_VP_TABLE[r_i]
        if mc > oc and mbg == tot_bg and tot_bg > 0:
            mt, mvp = 3, (0 if ctrl_vp == 999 else ctrl_vp)
        elif mc > oc and mbg > obg and (mc_true - mbg_true) > 0:
            mt, mvp = 2, dom_vp
        elif mc > 0:
            mt, mvp = 1, pres_vp
        else:
            mt, mvp = 0, 0

        if oc > mc and obg == tot_bg and tot_bg > 0:
            ot, ovp = 3, (0 if ctrl_vp == 999 else ctrl_vp)
        elif oc > mc and obg > mbg and (oc_true - obg_true) > 0:
            ot, ovp = 2, dom_vp
        elif oc > 0:
            ot, ovp = 1, pres_vp
        else:
            ot, ovp = 0, 0

        net = (mvp + mbg + madj) - (ovp + obg + oadj)
        rmat[r_i, 0] = mc / _REG_COUNTS[r_i]
        rmat[r_i, 1] = oc / _REG_COUNTS[r_i]
        rmat[r_i, 2] = mbg / max(1, tot_bg)
        rmat[r_i, 3] = obg / max(1, tot_bg)
        rmat[r_i, 4 + mt] = 1.0
        rmat[r_i, 8 + ot] = 1.0
        rmat[r_i, 12] = max(-1.0, min(1.0, net / 15.0))
        rmat[r_i, 13] = reg_open[r_i]

    my_se = int(np.sum(_C_SE_ASIA & my_ctrl))
    opp_se = int(np.sum(_C_SE_ASIA & opp_ctrl))
    my_se_vp = my_se + (1 if my_ctrl[_THAILAND_IDX] else 0)
    opp_se_vp = opp_se + (1 if opp_ctrl[_THAILAND_IDX] else 0)
    rmat[6, 0] = my_se / _SE_ASIA_LEN
    rmat[6, 1] = opp_se / _SE_ASIA_LEN
    rmat[6, 12] = max(-1.0, min(1.0, (my_se_vp - opp_se_vp) / 8.0))
    rmat[6, 13] = reg_open[1]

    # ------------------------------------------------------------------
    # 6. Legal Action Mask as Input Feature (224 floats; zeroed for non-active observer to prevent leakage!)
    # ------------------------------------------------------------------
    if legal_mask is not None:
        lmask_arr = legal_mask.astype(np.float32)
        vec[SCHEMA.legal_mask_slice] = lmask_arr
    elif observer == state.active_player:
        lmask_arr = get_legal_action_mask(state).astype(np.float32)
        vec[SCHEMA.legal_mask_slice] = lmask_arr
    else:
        lmask_arr = None

    # ------------------------------------------------------------------
    # 7. Sub-Decision Context, Active Card Identity & Operational Flags (64 floats)
    # ------------------------------------------------------------------
    aux = vec[SCHEMA.decision_aux_slice]
    aux[0] = -1.0  # Default: no active card
    if dec is not None and int(dec.player) == obs_i:
        meta = dec.meta
        kind = meta.get("kind")
        if kind is None and "mode" in meta:
            kind = f"setup:{meta['mode']}"
        if kind is not None:
            k_slot = _DECISION_KIND_INDEX.get(str(kind))
            if k_slot is not None:
                aux[k_slot] = 1.0

        if dec.card_idx is not None:
            cidx = int(dec.card_idx)
            aux[0] = float(cidx)
            aux[34] = 1.0
            aux[35] = float(cidx + 1) / float(NUM_CARDS)
            if is_event_playable(state, observer, cidx):
                aux[36] = 1.0
            aux[37] = float(effective_card_ops(state, observer, cidx)) / 4.0

        if kind in ("cancel_cmc", "cancel_cmc_country"):
            aux[39] = min(5.0, float(meta.get("coup_ops", 0))) / 5.0
            coup_cid = meta.get("coup_cid")
            if coup_cid is not None and 0 <= int(coup_cid) < NUM_COUNTRIES and _C_BG_BASE[int(coup_cid)]:
                aux[40] = 1.0

        if meta.get("is_free", False):
            aux[43] = 1.0
        if meta.get("ignore_defcon", False):
            aux[44] = 1.0
        if meta.get("che_first", False):
            aux[45] = 1.0
        if meta.get("non_bg_only", False):
            aux[46] = 1.0
        if (
            meta.get("optional", False)
            or meta.get("allow_done", False)
            or meta.get("placed_any", False)
            or meta.get("rolled_any", False)
        ):
            aux[47] = 1.0
        if meta.get("china_bonus_eligible", False):
            aux[48] = 1.0
        if meta.get("vietnam_bonus_eligible", False):
            aux[49] = 1.0
        if meta.get("asia_only", False):
            aux[50] = 1.0
        if meta.get("se_asia_only", False):
            aux[51] = 1.0
        if "delta" in meta:
            aux[52] = float(meta["delta"])
        tside = meta.get("target_side")
        if tside is not None:
            aux[53] = 1.0 if int(tside) == obs_i else -1.0
        if "max_per_country" in meta:
            aux[54] = min(4.0, float(meta["max_per_country"])) / 4.0

    aux[55] = min(8.0, float(ars_remaining_for_me)) / 8.0
    if (obs_i == 0 and state.us_played_ar8) or (obs_i == 1 and state.ussr_played_ar8):
        aux[57] = 1.0
    if (obs_i == 0 and "cuban_missile_on_us" in state.effects) or (
        obs_i == 1 and "cuban_missile_on_ussr" in state.effects
    ):
        aux[58] = 1.0
    if (opp_i == 0 and "cuban_missile_on_us" in state.effects) or (
        opp_i == 1 and "cuban_missile_on_ussr" in state.effects
    ):
        aux[59] = 1.0
    if (obs_i == 0 and "quagmire_us" in state.effects) or (obs_i == 1 and "bear_trap_ussr" in state.effects):
        aux[60] = 1.0
    if "we_will_bury_you_pending" in state.effects:
        aux[61] = -1.0 if obs_i == 0 else 1.0
    if lmask_arr is not None:
        aux[62] = min(1.0, float(np.sum(lmask_arr)) / 84.0)

    # ------------------------------------------------------------------
    # 8. Full Current-Turn Public Card Play History (Headline + AR1..AR8, 110 floats)
    # ------------------------------------------------------------------
    if state.card_history:
        th = vec[SCHEMA.turn_play_hist_slice]
        obs_name = observer.name
        cur_turn = state.turn
        for crec in reversed(state.card_history):
            if crec["turn"] != cur_turn:
                break
            c_i = _CARD_IDX_BY_NUM.get(crec["card_num"])
            if c_i is not None:
                mode_s = crec["mode"]
                mag = 0.5 if "SPACE" in mode_s else (1.0 if ("EVENT" in mode_s or "HEADLINE" in mode_s) else 0.25)
                th[c_i] = -mag if crec["player"] == obs_name else mag

    return vec


def vectorize_critic_extra(
    state: GameState,
    observer: Side | None = None,
    opp_bucket_idx: int = 0,
) -> np.ndarray:
    """Fast O(hand + deck) privileged features (226 floats = 220 cards + 6 opp-mode one-hot)."""
    if observer is None:
        observer = state.active_player
    opp_i = 1 - int(observer)
    extra = np.zeros(CRITIC_EXTRA_DIM, dtype=np.float32)
    if state.hands[opp_i]:
        extra[state.hands[opp_i]] = 1.0
    opp_hl = state.pending_headline[opp_i]
    if opp_hl is not None:
        extra[opp_hl] = 1.0
    if state.draw_pile:
        extra[NUM_CARDS + np.asarray(state.draw_pile, dtype=np.int64)] = 1.0
    b_i = int(opp_bucket_idx) if 0 <= int(opp_bucket_idx) < OPP_MODE_DIM else 0
    extra[BASE_CRITIC_EXTRA_DIM + b_i] = 1.0
    return extra


def pad_history(
    ids: np.ndarray, sides: np.ndarray, max_len: int = HIST_LEN
) -> Tuple[np.ndarray, np.ndarray]:
    """Right-pad visible action history arrays to fixed `max_len` (padding_idx = NUM_ACTIONS)."""
    p_ids = np.full(max_len, NUM_ACTIONS, dtype=np.int64)
    p_sides = np.zeros(max_len, dtype=np.int64)
    if len(ids) > 0:
        n = min(len(ids), max_len)
        p_ids[:n] = ids[-n:]
        p_sides[:n] = sides[-n:]
    return p_ids, p_sides


def encode_actor_obs(
    state: GameState,
    observer: Side | None = None,
    legal_mask: np.ndarray | None = None,
    max_len: int = HIST_LEN,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single canonical observation encoder returning `(state_vec, legal_mask, h_ids, h_sides)`."""
    if observer is None:
        observer = state.active_player
    mask = legal_mask if legal_mask is not None else get_legal_action_mask(state)
    vec = vectorize_actor_state(state, observer=observer, legal_mask=mask if observer == state.active_player else None)
    ah, sh = extract_action_history_tensors(state, observer=observer, max_len=max_len)
    pids, psides = pad_history(ah, sh, max_len=max_len)
    return vec, mask, pids, psides


def vectorize_critic_state(state: GameState, observer: Side | None = None) -> np.ndarray:
    """Privileged training-only state vector for Asymmetric Critic (actor + true opp hand & draw pile)."""
    actor_vec = vectorize_actor_state(state, observer=observer)
    extra = vectorize_critic_extra(state, observer=observer)
    return np.concatenate([actor_vec, extra], axis=0)


def extract_action_history_tensors(
    state: GameState, observer: Side | None = None, max_len: int = 128
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract chronological sequence of visible atomic actions (action_ids, rel_sides)."""
    if observer is None:
        observer = state.active_player
    # Scan backwards from tail so we don't scan the entire 600-step history every call!
    hist = state.history
    vis_acts = []
    vis_sides = []
    for rec in reversed(hist):
        if rec.public or rec.player == observer:
            vis_acts.append(rec.action_id)
            vis_sides.append(1 if rec.player == observer else 2)
            if len(vis_acts) >= max_len:
                break
    if not vis_acts:
        return np.array([NUM_ACTIONS], dtype=np.int64), np.array([0], dtype=np.int64)
    vis_acts.reverse()
    vis_sides.reverse()
    return np.asarray(vis_acts, dtype=np.int64), np.asarray(vis_sides, dtype=np.int64)
