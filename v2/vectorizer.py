"""v2 State Vectorizer (`cmat = 20` with exact Rule-6.1.1 AR-start Reachability & smooth log1p inf)
plus Lossless Incremental Full-Game Event Stream Extraction (Turn 1 Setup -> Turn 10 AR8).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from encoding.action_space import (
    ACT_MODE_EVENT,
    ACT_MODE_SPACE_RACE,
    action_to_card_idx,
    is_card_action,
)
from encoding.vectorizer import (
    BASE_CRITIC_EXTRA_DIM,
    CARD_FEAT_DIM,
    CARDS_DIM,
    CRITIC_EXTRA_DIM,
    DECISION_AUX_DIM,
    EFFECTS_DIM,
    GLOBAL_DIM,
    OPP_MODE_DIM,
    REGION_FEAT_DIM,
    REGIONS_DIM,
    TURN_PLAY_HIST_DIM,
    _CARD_IDX_BY_NUM,
    _C_ADJ_US,
    _C_ADJ_USSR,
    _C_BG_BASE,
    _C_REGION,
    _C_SE_ASIA,
    _C_STAB,
    _C_STAB_NORM,
    _DECISION_KIND_INDEX,
    _EW_LEN,
    _K_BASE_OPS,
    _K_EW_MASK,
    _K_IS_SCORING,
    _K_LW_MASK,
    _K_MW_MASK,
    _K_STATIC,
    _LW_LEN,
    _MW_LEN,
    _REG_COUNTS,
    _REG_MASKS,
    _REG_VP_TABLE,
    _SE_ASIA_LEN,
    _TAIWAN_IDX,
    _THAILAND_IDX,
    _cards_needed_next_turn,
    resolve_opp_bucket_idx,
    vectorize_critic_extra,
)
from engine.board import ADJACENCY, NUM_COUNTRIES, Region, Side
from engine.cards import CARDS, CHINA_CARD_IDX, NUM_CARDS
from engine.events import is_event_playable
from engine.rules import effective_card_ops
from engine.state import EFFECT_INDEX, DecisionType, GameState
from v2.action_space import (
    get_legal_action_mask_v2,
    joint_ar_action,
    v1_mode_to_slot,
)

# Clean v2 dimensions (NO redundant 774-dim legal mask inside state_vec -> smaller than v1!)
COUNTRY_FEAT_DIM_V2 = 20                                  # 18 core + my_ar_reach + opp_reach
COUNTRIES_DIM_V2 = NUM_COUNTRIES * COUNTRY_FEAT_DIM_V2    # 84 * 20 = 1680
BASE_STATE_DIM_V2 = (
    GLOBAL_DIM + EFFECTS_DIM + COUNTRIES_DIM_V2 + CARDS_DIM + REGIONS_DIM
)  # 96 + 48 + 1680 + 1760 + 98 = 3682
ACTOR_STATE_DIM_V2 = BASE_STATE_DIM_V2 + DECISION_AUX_DIM + TURN_PLAY_HIST_DIM  # 3856

_LOG1P_INF_SCALE = float(np.log1p(12.0))


@dataclass(frozen=True)
class VectorSchemaV2:
    global_slice: slice = slice(0, GLOBAL_DIM)
    effects_slice: slice = slice(GLOBAL_DIM, GLOBAL_DIM + EFFECTS_DIM)
    countries_slice: slice = slice(GLOBAL_DIM + EFFECTS_DIM, GLOBAL_DIM + EFFECTS_DIM + COUNTRIES_DIM_V2)
    cards_slice: slice = slice(
        GLOBAL_DIM + EFFECTS_DIM + COUNTRIES_DIM_V2,
        GLOBAL_DIM + EFFECTS_DIM + COUNTRIES_DIM_V2 + CARDS_DIM,
    )
    regions_slice: slice = slice(
        GLOBAL_DIM + EFFECTS_DIM + COUNTRIES_DIM_V2 + CARDS_DIM,
        BASE_STATE_DIM_V2,
    )
    decision_aux_slice: slice = slice(BASE_STATE_DIM_V2, BASE_STATE_DIM_V2 + DECISION_AUX_DIM)
    turn_play_hist_slice: slice = slice(BASE_STATE_DIM_V2 + DECISION_AUX_DIM, ACTOR_STATE_DIM_V2)


SCHEMA_V2 = VectorSchemaV2()

# Static adjacency matrix (84 x 84, off-diagonal) for fast NumPy 1-hop reachability
_ADJ_OFF_NP = np.zeros((NUM_COUNTRIES, NUM_COUNTRIES), dtype=np.float32)
for _u in range(NUM_COUNTRIES):
    for _v in ADJACENCY[_u]:
        _ADJ_OFF_NP[_u, _v] = 1.0

# Static country template (per observer side: 0=US, 1=USSR) covering cols 3, 8..16
_C_STATIC_V2 = [np.zeros((NUM_COUNTRIES, COUNTRY_FEAT_DIM_V2), dtype=np.float32) for _ in range(2)]
for _obs in (0, 1):
    _C_STATIC_V2[_obs][:, 3] = _C_STAB_NORM
    _C_STATIC_V2[_obs][np.arange(NUM_COUNTRIES), 8 + _C_REGION] = 1.0
    _C_STATIC_V2[_obs][:, 14] = _C_SE_ASIA.astype(np.float32)
    _C_STATIC_V2[_obs][:, 15] = (_C_ADJ_US if _obs == 0 else _C_ADJ_USSR).astype(np.float32)
    _C_STATIC_V2[_obs][:, 16] = (_C_ADJ_USSR if _obs == 0 else _C_ADJ_US).astype(np.float32)


def _compute_1hop_reach(presence_bool: np.ndarray, adj_sp_bool: np.ndarray) -> np.ndarray:
    """Exact 1-hop GMT Rule-6.1.1 placement reachability: self OR adj superpower OR adj presence."""
    adj_hit = (_ADJ_OFF_NP @ presence_bool.astype(np.float32)) > 0.5
    return (presence_bool | adj_sp_bool | adj_hit).astype(np.float32)


def vectorize_actor_state_v2(
    state: GameState,
    observer: Optional[Side] = None,
    legal_mask_v2: Optional[np.ndarray] = None,
) -> np.ndarray:
    """High-speed NumPy v2 encoding -> fixed float32[3856] with Rule-6.1.1 `cmat=20` & smooth `log1p(inf)`."""
    if observer is None:
        observer = state.active_player
    obs_i = int(observer)
    opp_i = 1 - obs_i
    vec = np.zeros(ACTOR_STATE_DIM_V2, dtype=np.float32)

    # 1. Global Tracks, War Stage, Deck & Reshuffle Dynamics (96 floats)
    g = vec[SCHEMA_V2.global_slice]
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

    # 2. Card Zone Matrix (110 x 16)
    kmat = vec[SCHEMA_V2.cards_slice].reshape(NUM_CARDS, CARD_FEAT_DIM)
    kmat[:] = _K_STATIC[obs_i]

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
        zones[72] = 4
    dec = state.current_decision
    if (
        dec is not None
        and int(dec.player) == obs_i
        and dec.meta.get("kind") == "tehran_discard"
        and dec.meta.get("valid_cards")
    ):
        zones[dec.meta["valid_cards"]] = 4
    if state.headline_revealed_side is not None and int(state.headline_revealed_side) == opp_i:
        opp_hl_rev = state.pending_headline[opp_i]
        if opp_hl_rev is not None:
            zones[opp_hl_rev] = 4
    if state.known_opp_cards[obs_i]:
        for kc in state.known_opp_cards[obs_i]:
            if zones[kc] == 5:
                zones[kc] = 1
    if state.hands[obs_i]:
        zones[state.hands[obs_i]] = 0
    my_hl = state.pending_headline[obs_i]
    if my_hl is not None:
        zones[my_hl] = 7
    zones[CHINA_CARD_IDX] = 0 if int(state.china_owner) == obs_i else 1
    kmat[np.arange(NUM_CARDS), zones] = 1.0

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

    unseen_mask = zones == 5
    g[63] = float(np.sum(unseen_mask & _K_EW_MASK)) / _EW_LEN
    g[64] = float(np.sum(unseen_mask & _K_MW_MASK)) / _MW_LEN
    g[65] = float(np.sum(unseen_mask & _K_LW_MASK)) / _LW_LEN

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
    if defcon == 2:
        if int(state.phasing_player) != obs_i:
            g[93] = 1.0
        else:
            g[94] = 1.0
    if state.phase.name == "HEADLINE" and state.space_race[opp_i] >= 4 and state.space_race[obs_i] < 4:
        g[95] = 1.0

    # 3. Persistent Effects (48 floats)
    eff = vec[SCHEMA_V2.effects_slice]
    for name in state.effects:
        ei = EFFECT_INDEX.get(name)
        if ei is not None:
            eff[ei] = 1.0

    # 4. 84-Country Board Matrix (20 cols: smooth log1p inf + exact Rule-6.1.1 my_reach + live opp_reach!)
    cmat = vec[SCHEMA_V2.countries_slice].reshape(NUM_COUNTRIES, COUNTRY_FEAT_DIM_V2)
    cmat[:] = _C_STATIC_V2[obs_i]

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

    # Smooth uncapped log1p influence encoding (cleanly separates 10 vs 14 inf without hard saturation!)
    my_inf_f = np.maximum(0.0, my_inf.astype(np.float32))
    opp_inf_f = np.maximum(0.0, opp_inf.astype(np.float32))
    cmat[:, 0] = np.log1p(my_inf_f) / _LOG1P_INF_SCALE
    cmat[:, 1] = np.log1p(opp_inf_f) / _LOG1P_INF_SCALE
    cmat[:, 2] = np.tanh(diff.astype(np.float32) / 6.0)
    cmat[:, 4] = _C_BG_BASE.astype(np.float32)
    cmat[:, 5] = my_ctrl.astype(np.float32)
    cmat[:, 6] = opp_ctrl.astype(np.float32)
    cmat[:, 7] = uncontrolled.astype(np.float32)

    reg_open = np.array([defcon > 4, defcon > 3, defcon > 2, True, True, True], dtype=np.float32)
    cmat[:, 17] = reg_open[_C_REGION]

    # Exact Rule-6.1.1 AR-start `my_reach` (col 18) & live `opp_reach` (col 19)!
    my_adj_sp = _C_ADJ_US if obs_i == 0 else _C_ADJ_USSR
    opp_adj_sp = _C_ADJ_USSR if obs_i == 0 else _C_ADJ_US
    if (
        dec is not None
        and int(dec.player) == obs_i
        and "started_with_influence" in dec.meta
    ):
        my_presence = np.asarray(dec.meta["started_with_influence"], dtype=bool)
    else:
        my_presence = my_inf > 0
    cmat[:, 18] = _compute_1hop_reach(my_presence, my_adj_sp)
    cmat[:, 19] = _compute_1hop_reach(opp_inf > 0, opp_adj_sp)

    # 5. Live 7-Region Scoring Preview (98 floats)
    rmat = vec[SCHEMA_V2.regions_slice].reshape(7, REGION_FEAT_DIM)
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

    # 6. Decision Aux Context (64 floats)
    aux = vec[SCHEMA_V2.decision_aux_slice]
    aux[0] = -1.0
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
    if legal_mask_v2 is not None:
        aux[62] = min(1.0, float(np.sum(legal_mask_v2)) / 84.0)

    # 7. Full Current-Turn Public Card Play History (110 floats)
    if state.card_history:
        th = vec[SCHEMA_V2.turn_play_hist_slice]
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


class PlayerEventCursor:
    """Lossless incremental cursor emitting EVERY visible game action (both sides, Setup -> Turn 10)
    into the player's causal time-series stream without missing retroactively revealed Headlines!

    Each emitted event tuple is:
      `(action_id_v2, rel_side, turn_idx, ar_idx, dec_type_idx)`
      - `action_id_v2`: 0..773 (merges consecutive CHOOSE_AR_CARD + CHOOSE_PLAY_MODE into 224..773!)
      - `rel_side`: 1 = ME, 2 = OPP
      - `turn_idx`: 0 = Setup, 1..10 = Turn 1..10
      - `ar_idx`: 0 = Setup/Headline, 1..8 = AR1..AR8
      - `dec_type_idx`: int(DecisionType) in 0..13
    """

    def __init__(self, observer: Side) -> None:
        self.observer = observer
        self.scan_start: int = 0
        self.emitted_steps: Set[int] = set()

    def pop_new_events(self, state: GameState) -> List[Tuple[int, int, int, int, int]]:
        """Return all newly visible events since the last call (strictly chronological, zero leakage)."""
        hist = state.history
        n = len(hist)
        events: List[Tuple[int, int, int, int, int]] = []
        i = self.scan_start
        new_scan_start = n
        saw_unemitted_private = False

        while i < n:
            rec = hist[i]
            if rec.step in self.emitted_steps:
                i += 1
                continue
            visible = rec.public or (rec.player == self.observer)
            if not visible:
                # Secret opponent Headline not revealed yet -> keep scan_start at or before this record!
                if not saw_unemitted_private:
                    new_scan_start = i
                    saw_unemitted_private = True
                i += 1
                continue

            # Merge consecutive (CHOOSE_AR_CARD -> CHOOSE_PLAY_MODE) by same player into one unified v2 joint action!
            if (
                rec.decision_type == DecisionType.CHOOSE_AR_CARD
                and is_card_action(rec.action_id)
                and (i + 1) < n
            ):
                nxt = hist[i + 1]
                if (
                    nxt.decision_type == DecisionType.CHOOSE_PLAY_MODE
                    and nxt.player == rec.player
                    and ACT_MODE_EVENT <= nxt.action_id <= ACT_MODE_SPACE_RACE
                ):
                    cidx = action_to_card_idx(rec.action_id)
                    slot = v1_mode_to_slot(nxt.action_id)
                    act_v2 = joint_ar_action(cidx, slot)
                    self.emitted_steps.add(rec.step)
                    self.emitted_steps.add(nxt.step)
                    rel_side = 1 if rec.player == self.observer else 2
                    turn_i = min(10, max(1, int(rec.turn)))
                    ar_i = min(8, max(0, int(rec.ar)))
                    events.append((act_v2, rel_side, turn_i, ar_i, int(rec.decision_type)))
                    i += 2
                    continue

            # Missile Envy (#49, idx 48) mandatory AR Ops play skips CHOOSE_PLAY_MODE in engine/fsm.py
            # and transitions straight to CHOOSE_OP_TYPE: normalize its event token to joint_ar_action(48, 1)
            # so it matches the policy's action vocabulary (vs raw 48 for Quagmire/Bear Trap discard).
            act_out = int(rec.action_id)
            if rec.decision_type == DecisionType.CHOOSE_AR_CARD and act_out == 48:
                is_me_ops = False
                if (i + 1) < n:
                    nxt = hist[i + 1]
                    if (
                        nxt.decision_type == DecisionType.CHOOSE_OP_TYPE
                        and nxt.player == rec.player
                        and nxt.turn == rec.turn
                        and nxt.ar == rec.ar
                    ):
                        is_me_ops = True
                elif (
                    state.current_decision is not None
                    and state.current_decision.decision_type == DecisionType.CHOOSE_OP_TYPE
                    and state.current_decision.player == rec.player
                    and state.current_decision.card_idx == 48
                ):
                    is_me_ops = True
                if is_me_ops:
                    act_out = joint_ar_action(48, 1)

            self.emitted_steps.add(rec.step)
            rel_side = 1 if rec.player == self.observer else 2
            turn_i = 0 if rec.decision_type == DecisionType.SETUP_INFLUENCE else min(10, max(1, int(rec.turn)))
            ar_i = min(8, max(0, int(rec.ar)))
            events.append((act_out, rel_side, turn_i, ar_i, int(rec.decision_type)))
            i += 1

        self.scan_start = new_scan_start if saw_unemitted_private else n
        return events


def encode_v2_obs(
    state: GameState,
    observer: Optional[Side] = None,
    legal_mask_v2: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int]]:
    """Return `(state_vec_v2[3856], mask_v2[774], (turn_idx, ar_idx, dec_type_idx))`."""
    if observer is None:
        observer = state.active_player
    mask = legal_mask_v2 if legal_mask_v2 is not None else get_legal_action_mask_v2(state)
    vec = vectorize_actor_state_v2(state, observer=observer, legal_mask_v2=mask)
    dec = state.current_decision
    dt_i = int(dec.decision_type) if dec is not None else 0
    turn_i = 0 if (dec is not None and dec.decision_type == DecisionType.SETUP_INFLUENCE) else min(10, max(1, int(state.turn)))
    ar_i = min(8, max(0, int(state.action_round)))
    return vec, mask, (turn_i, ar_i, dt_i)


__all__ = [
    "ACTOR_STATE_DIM_V2",
    "BASE_CRITIC_EXTRA_DIM",
    "COUNTRY_FEAT_DIM_V2",
    "CRITIC_EXTRA_DIM",
    "OPP_MODE_DIM",
    "SCHEMA_V2",
    "PlayerEventCursor",
    "encode_v2_obs",
    "resolve_opp_bucket_idx",
    "vectorize_actor_state_v2",
    "vectorize_critic_extra",
]
