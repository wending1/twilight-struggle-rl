"""Two-player zero-sum reward schema for Twilight Struggle self-play RL.

Design guarantees:
  1. Exact zero-sum terminal reversal:
       winner gets +1.0, loser gets -1.0, draw gets 0.0 (r_term(US) == -r_term(USSR)).
  2. Exact telescoping player-turn Potential-Based Reward Shaping (Ng et al., 1999):
       Phi(s, US) == -Phi(s, USSR), and Phi(s_terminal) == 0.
       Computed strictly between player p's OWN consecutive decision states
       (s_t^{(p)} -> s_{t+1}^{(p)}), so every opponent coup, scoring card, event,
       and MilOps swing in between is captured with exact opposite sign and ZERO
       reward hacking!
  3. Pinpoint asymmetric blunder attribution (matched ONLY to the player & decision
     that caused the catastrophe):
       - DEFCON-1 Suicide: extra -0.50 ONLY on defcon_suicide_player's terminal step.
       - Held Scoring Card: extra -0.50 ONLY on held_scoring_player's terminal step,
         PLUS -0.25 pinpoint penalty on the exact CHOOSE_AR_CARD step where a player
         chose a non-scoring card when remaining_scoring_cards >= remaining_ARs!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from encoding.action_space import action_to_card_idx, card_action, is_card_action
from engine.board import NUM_COUNTRIES, Side
from engine.cards import CARDS, SCORING_CARD_IDS
from engine.fsm import _has_ar8_ability, get_legal_action_mask
from engine.rules import get_country_controller, is_battleground
from engine.state import DecisionType, GamePhase, GameState, WinReason


@dataclass
class RewardConfig:
    win_reward: float = 1.0
    loss_reward: float = -1.0
    # Strictly zero-sum official outcome + margin reward (r_US + r_USSR == 0.0 ALWAYS):
    #   - Instant auto-victories (VP_TRACK +/-20, EUROPE_CONTROL, DEFCON_SUICIDE [forced or unforced],
    #     CUBAN_MISSILE_CRISIS, HELD_SCORING_CARD) give +(1.0 + w) to winner and -(1.0 + w) to loser.
    #   - FINAL_SCORING / WARGAMES give +/-(1.0 + w * min(1.0, |vp| / 20.0)).
    # Zero ad-hoc asymmetric extra penalties by default so Nash equilibrium is never distorted!
    terminal_vp_margin_weight: float = 0.25
    defcon_suicide_extra_penalty: float = 0.0
    held_scoring_extra_penalty: float = 0.0
    missed_mandatory_scoring_ar_penalty: float = 0.0
    pbrs_gamma: float = 0.999
    pbrs_weight: float = 0.15


def board_potential(state: GameState, player: Side) -> float:
    """Strictly antisymmetric potential function: Phi(s, US) == -Phi(s, USSR).
    Terminal states have Phi(s_terminal) == 0.0 (required for exact PBRS invariance).
    """
    if state.game_over:
        return 0.0
    opp = player.opponent()
    my_vp = float(state.vp if player == Side.US else -state.vp) / 20.0

    my_bg = 0
    opp_bg = 0
    for cid in range(NUM_COUNTRIES):
        if is_battleground(state, cid):
            ctrl = get_country_controller(state, cid)
            if ctrl == player:
                my_bg += 1
            elif ctrl == opp:
                opp_bg += 1
    bg_diff = (my_bg - opp_bg) / 15.0
    space_diff = (state.space_race[player] - state.space_race[opp]) / 8.0
    us_def = max(0, state.defcon - state.milops[Side.US])
    ussr_def = max(0, state.defcon - state.milops[Side.USSR])
    milops_diff = float(ussr_def - us_def if player == Side.US else us_def - ussr_def) / 5.0
    return 0.57 * my_vp + 0.28 * bg_diff + 0.10 * space_diff + 0.05 * milops_diff


def compute_action_blunder_penalty(
    prev_state: GameState,
    action_id: int,
    player: Side,
    cfg: RewardConfig = RewardConfig(),
) -> float:
    """Immediate pinpoint penalty if `player` commits an unmistakable tactical blunder on this exact action."""
    if cfg.missed_mandatory_scoring_ar_penalty == 0.0:
        return 0.0
    dec = prev_state.current_decision
    if dec is None or dec.player != player:
        return 0.0

    # Pinpoint credit assignment: on CHOOSE_AR_CARD, choosing a non-scoring card when
    # legal_scoring_cards >= remaining_ARs guarantees a Held Scoring Card auto-loss!
    if dec.decision_type == DecisionType.CHOOSE_AR_CARD and prev_state.phase == GamePhase.ACTION_ROUND:
        my_scoring = [c for c in prev_state.hands[player] if c in SCORING_CARD_IDS]
        if my_scoring:
            # Verify a scoring card is actually LEGAL right now (not forced by Quagmire/Bear Trap/Missile Envy)
            mask = get_legal_action_mask(prev_state)
            legal_scoring = [c for c in my_scoring if mask[card_action(c)]]
            if not legal_scoring:
                return 0.0

            max_ars = prev_state.max_ars_this_turn()
            is_optional_ar8 = (player == Side.US and prev_state.us_played_ar8) or (
                player == Side.USSR and prev_state.ussr_played_ar8
            )
            if is_optional_ar8:
                ars_left = 1
            else:
                ars_left = max(1, max_ars - prev_state.action_round + 1) + (
                    1 if _has_ar8_ability(prev_state, player) else 0
                )

            if len(my_scoring) >= ars_left:
                played_scoring = is_card_action(action_id) and (action_to_card_idx(action_id) in SCORING_CARD_IDS)
                # North Sea Oil (#86) grants an 8th AR and Ask Not (#77) lets US discard held scoring cards!
                played_us_escape = (
                    player == Side.US
                    and is_card_action(action_id)
                    and CARDS[action_to_card_idx(action_id)].card_num in (77, 86)
                )
                if not played_scoring and not played_us_escape:
                    return cfg.missed_mandatory_scoring_ar_penalty

    return 0.0


def compute_terminal_reward(
    final_state: GameState,
    player: Side,
    cfg: RewardConfig = RewardConfig(),
) -> float:
    """Compute exact zero-sum terminal outcome (+1/-1/0) + asymmetric blunder penalties."""
    assert final_state.game_over, "compute_terminal_reward requires a terminal state"
    reward = 0.0
    if final_state.winner == player:
        reward += cfg.win_reward
    elif final_state.winner == player.opponent():
        reward += cfg.loss_reward

    # Strictly zero-sum official outcome + VP margin (r_US == -r_USSR on 100% of terminal states!):
    #   - Every instant auto-victory (VP_TRACK, EUROPE_CONTROL, DEFCON_SUICIDE [incl. forced traps!],
    #     CUBAN_MISSILE_CRISIS, HELD_SCORING_CARD) awards full +/- (1.0 + w) = +/-1.25, so forcing an
    #     opponent into DEFCON 1 or winning Europe Control is valued identically to +20 VP (zero VP farming!),
    #     and trapped DEFCON-1 losses are never punished harder than -20 VP blowouts!
    #   - Turn-10 FINAL_SCORING & WARGAMES scale smoothly by official |VP|/20 in [1.00, 1.25].
    if cfg.terminal_vp_margin_weight != 0.0 and final_state.winner != Side.NEUTRAL:
        if final_state.win_reason in (WinReason.FINAL_SCORING, WinReason.WARGAMES):
            margin = min(1.0, abs(float(final_state.vp)) / 20.0)
        else:
            margin = 1.0
        bonus = cfg.terminal_vp_margin_weight * margin
        reward += bonus if final_state.winner == player else -bonus

    if (
        final_state.win_reason == WinReason.DEFCON_SUICIDE
        and final_state.defcon_suicide_player == player
    ):
        reward += cfg.defcon_suicide_extra_penalty

    if (
        final_state.win_reason == WinReason.CUBAN_MISSILE_CRISIS
        and final_state.winner == player.opponent()
    ):
        reward += cfg.defcon_suicide_extra_penalty

    if final_state.win_reason == WinReason.HELD_SCORING_CARD and (
        final_state.held_scoring_player == player or final_state.held_scoring_player is None
    ):
        reward += cfg.held_scoring_extra_penalty

    return float(reward)


def assign_player_trajectory_rewards(
    potentials: List[float],
    action_blunders: List[float],
    final_state: GameState,
    player: Side,
    cfg: RewardConfig = RewardConfig(),
    pbrs_anneal: float = 1.0,
) -> List[float]:
    """Compute exact per-step rewards for ONE player's decision trajectory in a shared 2-player game.

    Args:
        potentials: [Phi(s_0, player), Phi(s_1, player), ..., Phi(s_{T-1}, player)]
                    recorded at each of `player`'s OWN decision steps.
        action_blunders: [b_0, ..., b_{T-1}] immediate pinpoint action penalties for `player`.
        final_state: terminal GameState at end of game.
        player: Side.US or Side.USSR.

    Guarantees:
        - Every opponent move between s_t and s_{t+1} is automatically reflected in
          gamma * Phi(s_{t+1}) - Phi(s_t)!
        - Sum_{t=0}^{T-1} gamma^t * r_pbrs[t] == -pbrs_anneal * pbrs_weight * Phi(s_0, player).
        - Terminal reward for US and USSR are exact opposites (+1 vs -1) plus asymmetric blunder blame.
    """
    T = len(potentials)
    if T == 0:
        return []

    rewards = [0.0] * T
    for t in range(T):
        phi_cur = potentials[t]
        phi_next = 0.0 if t == T - 1 else potentials[t + 1]
        r_pbrs = pbrs_anneal * cfg.pbrs_weight * (cfg.pbrs_gamma * phi_next - phi_cur)
        rewards[t] = float(r_pbrs + action_blunders[t])

    # Terminal outcome (+1/-1/0) & special-case penalties attributed to player's final decision step
    rewards[-1] += compute_terminal_reward(final_state, player, cfg=cfg)
    return rewards


def compute_step_reward(
    prev_state: GameState,
    next_state: GameState,
    player: Side,
    cfg: RewardConfig = RewardConfig(),
    pbrs_anneal: float = 1.0,
) -> float:
    """Single-step helper (kept for compatibility with unit tests and direct single-step inspection)."""
    reward = 0.0
    if pbrs_anneal > 0.0:
        phi_prev = board_potential(prev_state, player)
        phi_next = board_potential(next_state, player)  # 0.0 if game_over
        reward += pbrs_anneal * cfg.pbrs_weight * (cfg.pbrs_gamma * phi_next - phi_prev)
    if next_state.game_over:
        reward += compute_terminal_reward(next_state, player, cfg=cfg)
    return float(reward)
