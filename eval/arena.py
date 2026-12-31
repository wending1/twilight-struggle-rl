"""Fast Batched-GPU Paired-Side Evaluation Arena for Twilight Struggle Bots.

Evaluates any combination of `random`, `heuristic`, or `<checkpoint.pt>` across
`pairs * 2` paired US/USSR mirror games using shared batched GPU inference.
"""

from __future__ import annotations

import argparse
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from encoding.action_space import (
    ACT_MODE_EVENT,
    ACT_OP_COUP,
    ACT_OP_REALIGN,
    action_to_country_idx,
    is_country_action,
)
from encoding.vectorizer import HIST_LEN, encode_actor_obs
from engine.board import COUNTRIES, COUNTRY_BY_NAME, SE_ASIA_COUNTRIES, Region, Side
from engine.fsm import TwilightStruggleEnv
from engine.rules import get_country_controller, is_battleground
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


def classify_defcon_suicide(state: GameState) -> Tuple[Optional[Side], Optional[Side], bool]:
    """Classify a DEFCON-1 ending as unforced self-suicide vs. opponent-forced active trap.

    Returns `(loser, trigger_actor, is_forced_trap)`:
      - `loser`: phasing player who lost by DEFCON 1 (`state.defcon_suicide_player`).
      - `trigger_actor`: player who clicked the final atomic action dropping DEFCON 2 -> 1.
      - `is_forced_trap`: True when `trigger_actor != loser` (opponent actively pulled the
        trigger on `loser`'s AR via CIA Created, Lone Gunman, Tear Down This Wall, Ortega,
        Grain Sales, Star Wars, or Olympic Games!).
    """
    if state.win_reason != WinReason.DEFCON_SUICIDE:
        return None, None, False
    loser = state.defcon_suicide_player
    trigger_actor = state.history[-1].player if state.history else loser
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
from model.heuristics import (
    ALL_STYLE_BOTS,
    STYLE_PROFILES,
    heuristic_action_scores,
    heuristic_v2_action_scores,
    heuristic_v3_action_scores,
    style_bot_action_scores,
)
from model.hf_policy import TwilightStruggleLLMPolicy
from model.inference import batched_policy_step, resolve_device


_RULE_AGENTS = ("random", "heuristic", "heuristic_v2", "heuristic_v3") + tuple(STYLE_PROFILES.keys())


class LoadedAgent:
    """Wrapper unifying random, style heuristic bots, and cached GPU neural policies for batched eval."""

    def __init__(self, spec: str, device: torch.device, model: Optional[TwilightStruggleLLMPolicy] = None):
        self.spec = spec
        self.device = device
        self.kind = spec if spec in _RULE_AGENTS else "nn"
        self.model = model
        if self.kind == "nn" and self.model is None:
            self.model, _ = TwilightStruggleLLMPolicy.load_checkpoint(spec, device=device)
            self.model.eval()
        elif self.model is not None:
            self.device = next(self.model.parameters()).device


def make_agent(
    spec: str,
    device: Optional[torch.device] = None,
    greedy: bool = True,
    temperature: float = 0.7,
    loaded: Optional[LoadedAgent] = None,
):
    """Single-step callable interface (used by eval/replay.py)."""
    dev = resolve_device(device)
    ag = loaded if loaded is not None else LoadedAgent(spec, device=dev)
    if ag.kind == "random":
        return lambda st, mask, rng: int(rng.choice(np.flatnonzero(mask)))
    if ag.kind == "heuristic":
        return lambda st, mask, rng: heuristic_action_scores(st)[0]
    if ag.kind == "heuristic_v2":
        return lambda st, mask, rng: heuristic_v2_action_scores(st)[0]
    if ag.kind == "heuristic_v3":
        return lambda st, mask, rng: heuristic_v3_action_scores(st)[0]
    if ag.kind in STYLE_PROFILES:
        sk = ag.kind
        return lambda st, mask, rng: style_bot_action_scores(st, sk)[0]

    assert ag.model is not None

    def _nn(st, mask, rng) -> int:
        legal = np.flatnonzero(mask)
        if len(legal) == 1:
            return int(legal[0])
        vec, m, pids, psides = encode_actor_obs(st, observer=st.active_player, legal_mask=mask, max_len=HIST_LEN)
        acts, _, _ = batched_policy_step(
            ag.model, ag.device, [vec], [m], [pids], [psides], greedy=greedy, temperature=temperature
        )
        return int(acts[0])

    return _nn


def run_arena(
    agent_a_spec: str,
    agent_b_spec: str,
    pairs: int = 15,
    greedy: bool = True,
    temperature: float = 0.7,
    base_seed: int = 90000,
    batch_size: int = 32,
    loaded_cache: Optional[Dict[str, LoadedAgent]] = None,
    quiet: bool = False,
) -> Dict:
    """Run `pairs * 2` paired US/USSR mirror games using fast batched GPU inference."""
    if pairs <= 0:
        raise ValueError("pairs must be >= 1")
    device = resolve_device()
    cache = loaded_cache if loaded_cache is not None else {}

    if agent_a_spec not in cache:
        cache[agent_a_spec] = LoadedAgent(agent_a_spec, device=device)
    if agent_b_spec not in cache:
        cache[agent_b_spec] = LoadedAgent(agent_b_spec, device=device)
    ag_a = cache[agent_a_spec]
    ag_b = cache[agent_b_spec]

    schedule: List[Tuple[int, Side]] = []
    for p in range(pairs):
        seed = base_seed + p
        schedule.append((seed, Side.US))
        schedule.append((seed, Side.USSR))

    a_wins_us = a_wins_ussr = a_losses = 0
    draws_us = draws_ussr = 0
    a_defcon_suicides = a_held_scoring = 0
    a_unforced_d1 = a_trapped_d1 = 0
    b_defcon_suicides = b_held_scoring = 0
    a_forced_opp_d1 = 0
    total_turns = 0
    total_space_us = 0
    total_space_ussr = 0
    a_milops_lost_us = 0
    a_milops_lost_ussr = 0
    a_inf_pips = a_overprotect_pips = a_double_cost_pips = a_bg_pips = a_3w_pips = a_se_asia_pips = 0
    a_late_ar_bg_flips = a_thailand_ctrl = 0
    a_op_choices = a_coup_choices = a_realign_choices = 0
    a_mode_choices = a_event_choices = 0
    thailand_cid = COUNTRY_BY_NAME["Thailand"]
    third_world_regs = (Region.AFRICA, Region.CENTRAL_AMERICA, Region.SOUTH_AMERICA)
    reasons = Counter()
    stop_reasons = empty_stop_reasons()
    a_win_reasons = Counter()
    a_loss_reasons = Counter()

    def _record_a_move(st: GameState, a_side: Side, act: int) -> None:
        nonlocal a_inf_pips, a_overprotect_pips, a_double_cost_pips, a_bg_pips, a_3w_pips, a_se_asia_pips
        nonlocal a_late_ar_bg_flips, a_op_choices, a_coup_choices, a_realign_choices, a_mode_choices, a_event_choices
        dec = st.current_decision
        if dec is None:
            return
        dt = dec.decision_type
        if dt == DecisionType.PLACE_INFLUENCE and is_country_action(act):
            cid = action_to_country_idx(act)
            c = COUNTRIES[cid]
            opp = a_side.opponent()
            ctrl = get_country_controller(st, cid)
            bg = is_battleground(st, cid)
            a_inf_pips += 1
            if ctrl == a_side:
                a_overprotect_pips += 1
            elif ctrl == opp:
                a_double_cost_pips += 1
            if bg:
                a_bg_pips += 1
            if c.region in third_world_regs:
                a_3w_pips += 1
            if cid in SE_ASIA_COUNTRIES:
                a_se_asia_pips += 1
            if bg and st.action_round >= st.max_ars_this_turn():
                my_i = int(st.influence[a_side, cid])
                op_i = int(st.influence[opp, cid])
                if (ctrl != a_side and (my_i + 1 - op_i) == c.stability) or (
                    ctrl == opp and (op_i - (my_i + 1)) < c.stability
                ):
                    a_late_ar_bg_flips += 1
        elif dt == DecisionType.CHOOSE_OP_TYPE:
            a_op_choices += 1
            if act == ACT_OP_COUP:
                a_coup_choices += 1
            elif act == ACT_OP_REALIGN:
                a_realign_choices += 1
        elif dt == DecisionType.CHOOSE_PLAY_MODE:
            a_mode_choices += 1
            if act == ACT_MODE_EVENT:
                a_event_choices += 1

    for start in range(0, len(schedule), max(1, batch_size)):
        chunk = schedule[start : start + max(1, batch_size)]
        envs = [TwilightStruggleEnv(us_handicap=2, include_optional=True, seed=s) for s, _ in chunk]
        rngs = [np.random.default_rng(s * 17 + int(side)) for s, side in chunk]

        while any(not e.state.game_over for e in envs):
            batch_a: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            batch_b: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

            for i, env in enumerate(envs):
                if env.state.game_over:
                    continue
                mask = env.legal_action_mask()
                legal = np.flatnonzero(mask)
                if len(legal) == 1:
                    env.step(int(legal[0]))
                    continue

                a_side = chunk[i][1]
                is_a_turn = env.state.active_player == a_side
                actor = ag_a if is_a_turn else ag_b

                if actor.kind == "random":
                    act = int(rngs[i].choice(legal))
                    if is_a_turn:
                        _record_a_move(env.state, a_side, act)
                    env.step(act)
                elif actor.kind == "heuristic":
                    act, _ = heuristic_action_scores(env.state)
                    if is_a_turn:
                        _record_a_move(env.state, a_side, act)
                    env.step(act)
                elif actor.kind == "heuristic_v2":
                    act, _ = heuristic_v2_action_scores(env.state)
                    if is_a_turn:
                        _record_a_move(env.state, a_side, act)
                    env.step(act)
                elif actor.kind == "heuristic_v3":
                    act, _ = heuristic_v3_action_scores(env.state)
                    if is_a_turn:
                        _record_a_move(env.state, a_side, act)
                    env.step(act)
                elif actor.kind in STYLE_PROFILES:
                    act, _ = style_bot_action_scores(env.state, actor.kind)
                    if is_a_turn:
                        _record_a_move(env.state, a_side, act)
                    env.step(act)
                else:
                    vec, m, pids, psides = encode_actor_obs(
                        env.state, observer=env.state.active_player, legal_mask=mask, max_len=HIST_LEN
                    )
                    item = (i, vec, m, pids, psides)
                    (batch_a if is_a_turn else batch_b).append(item)

            for batch, ag, rec_a in ((batch_a, ag_a, True), (batch_b, ag_b, False)):
                if batch and ag.model is not None:
                    acts, _, _ = batched_policy_step(
                        ag.model,
                        ag.device,
                        [x[1] for x in batch],
                        [x[2] for x in batch],
                        [x[3] for x in batch],
                        [x[4] for x in batch],
                        greedy=greedy,
                        temperature=temperature,
                    )
                    for k, item in enumerate(batch):
                        env_i = envs[item[0]]
                        act_k = int(acts[k])
                        if rec_a:
                            _record_a_move(env_i.state, chunk[item[0]][1], act_k)
                        env_i.step(act_k)

        for i, env in enumerate(envs):
            st = env.state
            a_side = chunk[i][1]
            b_side = a_side.opponent()
            total_turns += st.turn
            total_space_us += int(st.space_race[Side.US])
            total_space_ussr += int(st.space_race[Side.USSR])
            if a_side == Side.US:
                a_milops_lost_us += int(st.milops_vp_lost[Side.US])
            else:
                a_milops_lost_ussr += int(st.milops_vp_lost[Side.USSR])
            if get_country_controller(st, thailand_cid) == a_side:
                a_thailand_ctrl += 1
            reasons[st.win_reason.name] += 1
            sr_key = classify_stop_reason(st)
            stop_reasons[sr_key] = stop_reasons.get(sr_key, 0) + 1
            if st.winner == a_side:
                a_win_reasons[sr_key] += 1
                if a_side == Side.US:
                    a_wins_us += 1
                else:
                    a_wins_ussr += 1
            elif st.winner == Side.NEUTRAL:
                if a_side == Side.US:
                    draws_us += 1
                else:
                    draws_ussr += 1
            else:
                a_losses += 1
                a_loss_reasons[sr_key] += 1

            if st.win_reason == WinReason.DEFCON_SUICIDE:
                loser, _, is_forced_trap = classify_defcon_suicide(st)
                if loser == a_side:
                    a_defcon_suicides += 1
                    if is_forced_trap:
                        a_trapped_d1 += 1
                    else:
                        a_unforced_d1 += 1
                elif loser == b_side:
                    b_defcon_suicides += 1
                    if is_forced_trap:
                        a_forced_opp_d1 += 1
            if st.win_reason == WinReason.HELD_SCORING_CARD:
                if st.held_scoring_player == a_side:
                    a_held_scoring += 1
                elif st.held_scoring_player == b_side:
                    b_held_scoring += 1
                elif st.held_scoring_player is None:
                    a_held_scoring += 1
                    b_held_scoring += 1

    total = pairs * 2
    a_wins = a_wins_us + a_wins_ussr
    draws = draws_us + draws_ussr
    res = {
        "agent_a": agent_a_spec,
        "agent_b": agent_b_spec,
        "games": total,
        "a_wins": a_wins,
        "a_losses": a_losses,
        "draws": draws,
        "a_win_rate": 100.0 * (a_wins + 0.5 * draws) / total,
        "a_win_rate_us": 100.0 * (a_wins_us + 0.5 * draws_us) / pairs,
        "a_win_rate_ussr": 100.0 * (a_wins_ussr + 0.5 * draws_ussr) / pairs,
        "a_defcon_suicide_pct": 100.0 * a_defcon_suicides / total,
        "a_unforced_d1_pct": 100.0 * a_unforced_d1 / total,
        "a_trapped_d1_pct": 100.0 * a_trapped_d1 / total,
        "a_held_scoring_pct": 100.0 * a_held_scoring / total,
        "b_defcon_suicide_pct": 100.0 * b_defcon_suicides / total,
        "opp_d1_pct": 100.0 * b_defcon_suicides / total,
        "forced_opp_d1_pct": 100.0 * a_forced_opp_d1 / total,
        "b_held_scoring_pct": 100.0 * b_held_scoring / total,
        "avg_turn": total_turns / total,
        "avg_space_us": total_space_us / total,
        "avg_space_ussr": total_space_ussr / total,
        "avg_milops_loss_us": a_milops_lost_us / pairs,
        "avg_milops_loss_ussr": a_milops_lost_ussr / pairs,
        "a_style_stats": {
            "overprotect_ops_pct": round(100.0 * a_overprotect_pips / max(1, a_inf_pips), 1),
            "double_cost_ops_pct": round(100.0 * a_double_cost_pips / max(1, a_inf_pips), 1),
            "bg_ops_pct": round(100.0 * a_bg_pips / max(1, a_inf_pips), 1),
            "se_asia_ops_pct": round(100.0 * a_se_asia_pips / max(1, a_inf_pips), 1),
            "thailand_ctrl_pct": round(100.0 * a_thailand_ctrl / total, 1),
            "coup_pct": round(100.0 * a_coup_choices / max(1, a_op_choices), 1),
            "realign_pct": round(100.0 * a_realign_choices / max(1, a_op_choices), 1),
            "event_pct": round(100.0 * a_event_choices / max(1, a_mode_choices), 1),
            "late_ar_bg_flips": round(a_late_ar_bg_flips / total, 2),
            "third_world_ops_pct": round(100.0 * a_3w_pips / max(1, a_inf_pips), 1),
        },
        "reasons": dict(reasons),
        "stop_reasons": stop_reasons,
        "a_win_reasons": dict(a_win_reasons),
        "a_loss_reasons": dict(a_loss_reasons),
    }
    if not quiet:
        print(
            f"\n=== ARENA: [{agent_a_spec}] vs [{agent_b_spec}] ({total} paired games) ===\n"
            f"  Win Rate     : {res['a_win_rate']:.1f}%  (as US: {res['a_win_rate_us']:.1f}%, as USSR: {res['a_win_rate_ussr']:.1f}%)\n"
            f"  Self DEFCON1 : {res['a_defcon_suicide_pct']:.1f}% (unforced={res['a_unforced_d1_pct']:.1f}%, trapped={res['a_trapped_d1_pct']:.1f}%) | Held-Scoring={res['a_held_scoring_pct']:.1f}%\n"
            f"  Enemy DEFCON1: {res['opp_d1_pct']:.1f}% (active trap forced={res['forced_opp_d1_pct']:.1f}%)\n"
            f"  Avg End Turn : {res['avg_turn']:.2f} | Avg Space: US={res['avg_space_us']:.2f}, USSR={res['avg_space_ussr']:.2f} | Avg MilOps Lost: US={res['avg_milops_loss_us']:.2f}, USSR={res['avg_milops_loss_ussr']:.2f} VP\n"
            f"  Stop Reasons : {res['stop_reasons']}"
        )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Batched GPU paired evaluation for Twilight Struggle bots")
    parser.add_argument("--agent-a", type=str, required=True)
    parser.add_argument("--agent-b", type=str, default="random")
    parser.add_argument("--pairs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    run_arena(args.agent_a, args.agent_b, pairs=args.pairs, greedy=not args.sample, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
