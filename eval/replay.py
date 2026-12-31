"""Clean, human-readable Twilight Struggle Turn-by-Turn Match Report & Replay Formatter.

Converts noisy atomic FSM steps into a readable card-by-card Twilight Struggle
match transcript grouped by Turn -> Headline / Action Rounds -> End-of-Turn Board Snapshots.

Usage:
  python -m eval.replay --us checkpoints/rl_110m_champion.pt --ussr heuristic --seed 42 --out replays/sample_match.md
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from encoding.action_space import (
    ACT_CHOICE_YES,
    ACT_MODE_EVENT,
    ACT_MODE_OPS_EVENT_AFTER,
    ACT_MODE_OPS_EVENT_FIRST,
    ACT_MODE_OPS_ONLY,
    ACT_MODE_SPACE_RACE,
    ACT_OP_COUP,
    ACT_OP_INFLUENCE,
    ACT_OP_REALIGN,
    action_to_card_idx,
    action_to_defcon,
    action_to_region,
    is_card_action,
    is_defcon_action,
    is_region_action,
)
from engine.board import COUNTRIES, NUM_COUNTRIES, Region, Side
from engine.cards import CARDS
from engine.fsm import TwilightStruggleEnv
from engine.rules import evaluate_region
from engine.state import DecisionType, GameState
from model.inference import resolve_device

TIER_SHORT = ["—", "Pres", "Dom", "CTRL"]


@dataclass
class TurnBeat:
    turn: int
    war_stage: str
    ar: int
    phase: str
    player: str
    card_label: str = ""
    play_mode: str = ""
    details: List[str] = field(default_factory=list)
    vp_after: int = 0
    defcon_after: int = 5
    milops_after: tuple = (0, 0)


@dataclass
class TurnSnapshot:
    turn: int
    war_stage: str
    vp: int
    defcon: int
    milops: tuple
    space: tuple
    china: str
    deck_summary: str
    regions: Dict[str, Dict]


class GameTranscriptRecorder:
    """Records a Twilight Struggle game step-by-step into structured human-readable Turn Beats."""

    def __init__(self, us_name: str = "US", ussr_name: str = "USSR", seed: Optional[int] = None):
        self.us_name = us_name
        self.ussr_name = ussr_name
        self.seed = seed
        self.setup_lines: List[str] = []
        self.beats: List[TurnBeat] = []
        self.turn_snapshots: List[TurnSnapshot] = []
        self._cur_beat: Optional[TurnBeat] = None
        self._last_turn: int = 1

    def record_step(self, prev_state: GameState, action_id: int, next_state: GameState) -> None:
        dec = prev_state.current_decision
        if dec is None:
            return

        dt = dec.decision_type
        player = dec.player.name
        prev_log_len = len(prev_state.event_log)
        new_logs = next_state.event_log[prev_log_len:]

        # Compute influence diffs cleanly
        diff_us = next_state.influence[Side.US] - prev_state.influence[Side.US]
        diff_ussr = next_state.influence[Side.USSR] - prev_state.influence[Side.USSR]
        inf_changes = []
        for cid in range(NUM_COUNTRIES):
            du, ds = int(diff_us[cid]), int(diff_ussr[cid])
            if du != 0 or ds != 0:
                parts = []
                if du != 0:
                    parts.append(f"{'+' if du > 0 else ''}{du} US")
                if ds != 0:
                    parts.append(f"{'+' if ds > 0 else ''}{ds} USSR")
                inf_changes.append(f"{COUNTRIES[cid].name} ({', '.join(parts)})")

        # Setup placements grouped cleanly
        if dt == DecisionType.SETUP_INFLUENCE:
            if inf_changes:
                self.setup_lines.append(f"{player}: {inf_changes[0]}")
            return

        # Detect start of a new Headline or Action Round beat
        if dt == DecisionType.CHOOSE_HEADLINE and is_card_action(action_id):
            c = CARDS[action_to_card_idx(action_id)]
            self._flush_beat()
            self._cur_beat = TurnBeat(
                turn=prev_state.turn,
                war_stage=prev_state.war_stage.name,
                ar=0,
                phase="HEADLINE",
                player=player,
                card_label=f"#{c.card_num} {c.name} ({c.ops}★ {c.side.name})",
                play_mode="HEADLINE",
                vp_after=next_state.vp,
                defcon_after=next_state.defcon,
                milops_after=(next_state.milops[Side.US], next_state.milops[Side.USSR]),
            )
            self._append_logs_and_inf(new_logs, inf_changes, next_state)
            self._flush_beat()
        elif dt == DecisionType.CHOOSE_AR_CARD:
            self._flush_beat()
            if is_card_action(action_id):
                c = CARDS[action_to_card_idx(action_id)]
                label = f"#{c.card_num} {c.name} ({c.ops}★ {c.side.name})"
            else:
                label = "PASS"
            self._cur_beat = TurnBeat(
                turn=prev_state.turn,
                war_stage=prev_state.war_stage.name,
                ar=prev_state.action_round,
                phase="AR",
                player=player,
                card_label=label,
                vp_after=next_state.vp,
                defcon_after=next_state.defcon,
                milops_after=(next_state.milops[Side.US], next_state.milops[Side.USSR]),
            )
            self._append_logs_and_inf(new_logs, inf_changes, next_state)
        else:
            if self._cur_beat is None:
                self._cur_beat = TurnBeat(
                    turn=prev_state.turn,
                    war_stage=prev_state.war_stage.name,
                    ar=prev_state.action_round,
                    phase=prev_state.phase.name,
                    player=player,
                )
            if dt == DecisionType.CHOOSE_PLAY_MODE:
                mode_map = {
                    ACT_MODE_EVENT: "EVENT",
                    ACT_MODE_OPS_ONLY: "OPS",
                    ACT_MODE_OPS_EVENT_FIRST: "OPS (Opp Event 1st)",
                    ACT_MODE_OPS_EVENT_AFTER: "OPS (Opp Event After)",
                    ACT_MODE_SPACE_RACE: "SPACE RACE",
                }
                self._cur_beat.play_mode = mode_map.get(action_id, str(action_id))
            elif dt == DecisionType.CHOOSE_OP_TYPE:
                op_map = {ACT_OP_INFLUENCE: "Influence", ACT_OP_COUP: "Coup", ACT_OP_REALIGN: "Realign"}
                if action_id in op_map:
                    self._cur_beat.details.append(f"Op: {op_map[action_id]}")
            elif dt == DecisionType.CARD_YES_NO:
                self._cur_beat.details.append(f"{player} chose {'YES' if action_id == ACT_CHOICE_YES else 'NO'}")
            elif dt == DecisionType.CARD_SELECT_REGION and is_region_action(action_id):
                self._cur_beat.details.append(f"Region: {action_to_region(action_id).name}")
            elif dt == DecisionType.CARD_SELECT_DEFCON and is_defcon_action(action_id):
                self._cur_beat.details.append(f"Set DEFCON {action_to_defcon(action_id)}")

            self._append_logs_and_inf(new_logs, inf_changes, next_state)

        # Capture End-of-Turn snapshot whenever Turn advances or Game Over
        if next_state.turn > self._last_turn or next_state.game_over:
            self._flush_beat()
            self.turn_snapshots.append(self._make_snapshot(next_state, turn_num=self._last_turn))
            self._last_turn = next_state.turn

    def _append_logs_and_inf(self, new_logs: List[str], inf_changes: List[str], next_state: GameState) -> None:
        if self._cur_beat is None:
            return
        for ic in inf_changes:
            self._cur_beat.details.append(ic)
        for lg in new_logs:
            # Skip repetitive boilerplate lines already shown in card header
            if any(
                lg.startswith(p)
                for p in ("US plays ", "USSR plays ", "Headline resolves:")
            ):
                continue
            self._cur_beat.details.append(lg)
        self._cur_beat.vp_after = next_state.vp
        self._cur_beat.defcon_after = next_state.defcon
        self._cur_beat.milops_after = (next_state.milops[Side.US], next_state.milops[Side.USSR])

    def _flush_beat(self) -> None:
        if self._cur_beat is not None:
            self.beats.append(self._cur_beat)
            self._cur_beat = None

    @staticmethod
    def _make_snapshot(st: GameState, turn_num: int) -> TurnSnapshot:
        return TurnSnapshot(
            turn=turn_num,
            war_stage=st.war_stage.name,
            vp=st.vp,
            defcon=st.defcon,
            milops=(st.milops[Side.US], st.milops[Side.USSR]),
            space=(st.space_race[Side.US], st.space_race[Side.USSR]),
            china=f"{st.china_owner.name} ({'Up' if st.china_face_up else 'Down'})",
            deck_summary=(
                f"Draw={len(st.draw_pile)} | Disc={len(st.discard_pile)} | "
                f"Rem={len(st.removed_pile)} | Reshuffles={st.reshuffle_count}"
            ),
            regions={r.name: evaluate_region(st, r) for r in Region},
        )

    def to_markdown(self, final_state: GameState) -> str:
        """Render the complete match as a clean, reviewable Markdown report (non-mutating!)."""
        all_beats = list(self.beats)
        if self._cur_beat is not None:
            all_beats.append(self._cur_beat)
        lines: List[str] = []
        vp_str = f"+{final_state.vp} US" if final_state.vp > 0 else (f"{final_state.vp} USSR" if final_state.vp < 0 else "0")
        lines.append("# Twilight Struggle Match Transcript")
        lines.append("")
        lines.append(f"- **US:** `{self.us_name}` | **USSR:** `{self.ussr_name}` | **Seed:** `{self.seed}`")
        lines.append(
            f"- **Result:** **{final_state.winner.name if final_state.winner is not None else 'IN PROGRESS'}** "
            f"(`{final_state.win_reason.name}`) on **Turn {final_state.turn}** ({final_state.war_stage.name})"
        )
        lines.append(
            f"- **Final Tracks:** VP `{vp_str}` | DEFCON `{final_state.defcon}` | "
            f"Space US `{final_state.space_race[Side.US]}` / USSR `{final_state.space_race[Side.USSR]}` | "
            f"Reshuffles `{final_state.reshuffle_count}` | Total Atomic Steps `{final_state.step_count}`"
        )
        lines.append("")

        # Setup summary (compact)
        if self.setup_lines:
            us_setup: Dict[str, int] = {}
            ussr_setup: Dict[str, int] = {}
            for s in self.setup_lines:
                side, rest = s.split(": ", 1)
                cname = rest.split(" (", 1)[0]
                d = us_setup if side == "US" else ussr_setup
                d[cname] = d.get(cname, 0) + 1
            lines.append("## Initial Setup (US +2 Handicap)")
            lines.append("- **USSR (6 EE):** " + ", ".join(f"{k} +{v}" for k, v in ussr_setup.items()))
            lines.append("- **US (7 WE + 2 Handicap):** " + ", ".join(f"{k} +{v}" for k, v in us_setup.items()))
            lines.append("")

        # Group beats by turn
        turns = sorted(list({b.turn for b in all_beats}))
        snap_by_turn = {s.turn: s for s in self.turn_snapshots}

        for t in turns:
            t_beats = [b for b in all_beats if b.turn == t]
            stage = t_beats[0].war_stage.replace("_", " ")
            lines.append(f"## Turn {t} — {stage}")
            lines.append("")
            lines.append("| Round | Side | Card & Mode | Actions / Outcomes | VP | DEFCON |")
            lines.append("| :--- | :--- | :--- | :--- | :---: | :---: |")
            for b in t_beats:
                rd = "HL" if b.ar == 0 else f"AR{b.ar}"
                card_col = f"**{b.card_label}**" + (f" `[{b.play_mode}]`" if b.play_mode else "")
                # Compact repeated +1 influence placements on same country
                detail_str = _compact_details(b.details)
                vp_c = f"+{b.vp_after}" if b.vp_after > 0 else str(b.vp_after)
                lines.append(f"| {rd} | {b.player} | {card_col} | {detail_str} | {vp_c} | {b.defcon_after} |")
            lines.append("")

            if t in snap_by_turn:
                sn = snap_by_turn[t]
                reg_parts = []
                for rname, rinfo in sn.regions.items():
                    short_r = rname.replace("CENTRAL_AMERICA", "CA").replace("SOUTH_AMERICA", "SA").replace("MIDDLE_EAST", "ME").title()
                    net = rinfo["net_vp"]
                    net_s = f"+{net}" if net > 0 else str(net)
                    reg_parts.append(
                        f"{short_r}: US {rinfo['us_bg']}/{rinfo['total_bg']}BG ({TIER_SHORT[rinfo['us_tier']]}) vs "
                        f"USSR {rinfo['ussr_bg']}/{rinfo['total_bg']}BG ({TIER_SHORT[rinfo['ussr_tier']]}) [{net_s}]"
                    )
                lines.append(
                    f"> **End of Turn {t} Snapshot:** VP `{sn.vp}` · DEFCON `{sn.defcon}` · "
                    f"Space US `{sn.space[0]}` / USSR `{sn.space[1]}` · China `{sn.china}` · {sn.deck_summary}"
                )
                lines.append(">")
                lines.append("> " + " | ".join(reg_parts))
                lines.append("")

        return "\n".join(lines)


def _compact_details(details: List[str]) -> str:
    """Merge repeated '+1 US' / '+1 USSR' placements on the same country into '+3 US'."""
    out: List[str] = []
    inf_acc: Dict[tuple, int] = {}
    for d in details:
        if d.endswith(" US)") and " (+1 US)" in d:
            cname = d.split(" (+1 US)")[0]
            inf_acc[(cname, "US")] = inf_acc.get((cname, "US"), 0) + 1
        elif d.endswith(" USSR)") and " (+1 USSR)" in d:
            cname = d.split(" (+1 USSR)")[0]
            inf_acc[(cname, "USSR")] = inf_acc.get((cname, "USSR"), 0) + 1
        else:
            out.append(d.replace("|", "/"))
    if inf_acc:
        placed = ", ".join(f"{c} +{n} {s}" for (c, s), n in inf_acc.items())
        out.insert(0, f"Placed: {placed}")
    return "; ".join(out) if out else "—"


def play_and_format_match(
    us_spec: str,
    ussr_spec: str,
    seed: int = 42,
    greedy: bool = False,
    temperature: float = 1.0,
    out_path: Optional[str] = None,
    loaded_cache: Optional[Dict] = None,
) -> str:
    from eval.arena import LoadedAgent, make_agent

    device = resolve_device()
    cache = loaded_cache if loaded_cache is not None else {}
    if us_spec not in cache:
        cache[us_spec] = LoadedAgent(us_spec, device=device)
    if ussr_spec not in cache:
        cache[ussr_spec] = LoadedAgent(ussr_spec, device=device)
    us_agent = make_agent(us_spec, device=device, greedy=greedy, temperature=temperature, loaded=cache[us_spec])
    ussr_agent = make_agent(ussr_spec, device=device, greedy=greedy, temperature=temperature, loaded=cache[ussr_spec])

    env = TwilightStruggleEnv(us_handicap=2, include_optional=True, seed=seed)
    rng = np.random.default_rng(seed + 101)
    rec = GameTranscriptRecorder(us_name=us_spec, ussr_name=ussr_spec, seed=seed)

    while not env.state.game_over:
        prev = env.state.clone()
        mask = env.legal_action_mask()
        act = us_agent(env.state, mask, rng) if env.state.active_player == Side.US else ussr_agent(env.state, mask, rng)
        env.step(act)
        rec.record_step(prev, act, env.state)

    md = rec.to_markdown(env.state)
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")
        print(f"Saved match transcript to {out_path}")
    return md


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a human-readable Twilight Struggle match transcript")
    parser.add_argument("--us", type=str, default="checkpoints/rl_110m_champion.pt")
    parser.add_argument("--ussr", type=str, default="heuristic")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="replays/sample_match.md")
    args = parser.parse_args()
    md = play_and_format_match(args.us, args.ussr, seed=args.seed, out_path=args.out)
    print(md[:3000])


if __name__ == "__main__":
    main()
