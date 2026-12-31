"""FastAPI interactive Twilight Struggle GUI + RL Policy Inspector server."""

from __future__ import annotations

import re
import subprocess
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from encoding.action_space import action_name, country_action, is_card_action, is_country_action
from encoding.vectorizer import ACTOR_STATE_DIM, HIST_LEN, encode_actor_obs, vectorize_actor_state
from engine.board import ADJACENCY, COUNTRIES, NUM_COUNTRIES, Region, Side
from engine.cards import CARDS, CHINA_CARD_IDX
from engine.fsm import TwilightStruggleEnv
from engine.rules import evaluate_region, get_country_controller, is_battleground
from eval.replay import GameTranscriptRecorder, play_and_format_match
from model.heuristics import (
    ALL_STYLE_BOTS,
    STYLE_PROFILES,
    heuristic_action_scores,
    heuristic_v2_action_scores,
    heuristic_v3_action_scores,
    style_bot_action_scores,
)
from model.inference import CKPT_DIR, REPO_ROOT, CheckpointManager, batched_policy_step, resolve_device
from training.leaderboard import load_leaderboard, prune_loser_checkpoints

app = FastAPI(title="Twilight Struggle RL Sandbox")

WEB_DIR = REPO_ROOT / "web"
REPLAY_DIR = REPO_ROOT / "replays"

# Thread-safe singleton session & mtime-aware CheckpointManager
class ManualRNG:
    """Drop-in wrapper around `np.random.Generator` supporting exact Steam die-roll & random-card injection."""

    def __init__(self, base_rng: np.random.Generator, state_getter=None):
        self._rng = base_rng
        self._state_getter = state_getter
        self.forced_rolls: List[int] = []
        self.forced_choices: List[int] = []

    def integers(self, low, high=None, size=None, dtype=np.int64, endpoint=False):
        if low == 1 and high == 7 and size is None and not endpoint and self.forced_rolls:
            return int(max(1, min(6, self.forced_rolls.pop(0))))
        return self._rng.integers(low, high=high, size=size, dtype=dtype, endpoint=endpoint)

    def choice(self, a, size=None, replace=True, p=None, axis=0, shuffle=True):
        if size is None and self.forced_choices:
            wanted = int(self.forced_choices[0])
            try:
                seq = list(a)
                if wanted in seq:
                    self.forced_choices.pop(0)
                    return wanted
                # In Steam companion mode, an unseen opponent card picked by FYP/Grain Sales/Terrorism
                # may currently reside in draw_pile/not_yet_added locally; swap it into that hand in place!
                if self._state_getter is not None:
                    st = self._state_getter()
                    target_side = None
                    if a is st.hands[Side.US]:
                        target_side = Side.US
                    elif a is st.hands[Side.USSR]:
                        target_side = Side.USSR
                    if target_side is not None and wanted != CHINA_CARD_IDX:
                        cur_hand = list(st.hands[target_side])
                        drop_c = next((c for c in cur_hand if not CARDS[c].is_scoring), cur_hand[0] if cur_hand else None)
                        wanted_hand = [c for c in cur_hand if c != drop_c] + [wanted]
                        _swap_cards_into_hand(st, target_side, wanted_hand)
                        if wanted in st.hands[target_side]:
                            self.forced_choices.pop(0)
                            return wanted
            except Exception:
                pass
        return self._rng.choice(a, size=size, replace=replace, p=p, axis=axis, shuffle=shuffle)

    def shuffle(self, x, axis=0):
        return self._rng.shuffle(x, axis=axis)

    def __getattr__(self, name: str):
        return getattr(self._rng, name)


_CARD_IDX_BY_NUM = {c.card_num: c.idx for c in CARDS}
_session_lock = threading.RLock()
_env = TwilightStruggleEnv(us_handicap=2, include_optional=True, seed=42)
_env.rng = ManualRNG(_env.rng, state_getter=lambda: _env.state)
_undo_stack: List[Tuple[Any, List[int], List[int]]] = []
_redo_stack: List[Tuple[Any, List[int], List[int]]] = []
_recorder = GameTranscriptRecorder(us_name="US", ussr_name="USSR", seed=42)
# Keep web sandbox / trace replay inference strictly on CPU so it never competes with
# active GPU RL training for RTX 3090 VRAM (zero OOM / WDDM paging risk!).
_device = torch.device("cpu")
_ckpts = CheckpointManager(ckpt_dir=CKPT_DIR, device=_device)


def _snapshot_session() -> Tuple[Any, List[int], List[int]]:
    rolls = list(_env.rng.forced_rolls) if isinstance(_env.rng, ManualRNG) else []
    choices = list(_env.rng.forced_choices) if isinstance(_env.rng, ManualRNG) else []
    return (_env.state.clone(), rolls, choices)


def _restore_snapshot(snap: Tuple[Any, List[int], List[int]]) -> None:
    st_clone, rolls, choices = snap
    _env.state = st_clone
    if not isinstance(_env.rng, ManualRNG):
        _env.rng = ManualRNG(_env.rng, state_getter=lambda: _env.state)
    _env.rng.forced_rolls = list(rolls)
    _env.rng.forced_choices = list(choices)


def _push_undo() -> None:
    _undo_stack.append(_snapshot_session())
    _redo_stack.clear()
    if len(_undo_stack) > 60:
        del _undo_stack[:-60]


class StepRequest(BaseModel):
    action_id: int


class ResetRequest(BaseModel):
    seed: Optional[int] = Field(default=None, ge=0)
    us_handicap: int = Field(default=2, ge=0, le=6)


class BotStepRequest(BaseModel):
    bot_type: str = "llm"  # "heuristic" or "llm"
    checkpoint: Optional[str] = None
    greedy: bool = True


class AdviseRequest(BaseModel):
    checkpoint: Optional[str] = None
    observer: Optional[str] = None  # "US" | "USSR" | None (= active_player)
    samples: int = Field(default=32, ge=4, le=64)


class SetRngRequest(BaseModel):
    forced_rolls: List[int] = Field(default_factory=list)
    forced_choice_card_nums: List[int] = Field(default_factory=list)


class SyncHandRequest(BaseModel):
    side: str  # "US" or "USSR"
    card_nums: List[int]


class PlayUnseenRequest(BaseModel):
    side: str  # "US" or "USSR"
    card_num: int


class EditStateRequest(BaseModel):
    vp: Optional[int] = None
    defcon: Optional[int] = None
    milops_us: Optional[int] = None
    milops_ussr: Optional[int] = None
    space_us: Optional[int] = None
    space_ussr: Optional[int] = None
    china_owner: Optional[str] = None
    china_face_up: Optional[bool] = None
    country_idx: Optional[int] = None
    us_inf: Optional[int] = None
    ussr_inf: Optional[int] = None


class BotPlaySideRequest(BaseModel):
    bot_side: str = "USSR"  # "US" or "USSR" -> steps until it's human's turn or game over
    bot_type: str = "llm"
    checkpoint: Optional[str] = None
    greedy: bool = True
    max_steps: int = 40


def _serialize_state(perspective: Side | None = None) -> Dict[str, Any]:
    st = _env.state
    obs_side = perspective if perspective is not None else st.active_player
    mask = _env.legal_action_mask()
    legal_ids = np.flatnonzero(mask).tolist()

    # Board countries
    countries_data = []
    for c in COUNTRIES:
        ctrl = get_country_controller(st, c.idx)
        countries_data.append(
            {
                "idx": c.idx,
                "name": c.name,
                "region": c.region.name,
                "stability": c.stability,
                "is_bg": is_battleground(st, c.idx),
                "is_se_asia": c.is_se_asia,
                "is_west_europe": c.is_west_europe,
                "is_east_europe": c.is_east_europe,
                "adj_us": c.adj_us,
                "adj_ussr": c.adj_ussr,
                "us_inf": int(st.influence[Side.US, c.idx]),
                "ussr_inf": int(st.influence[Side.USSR, c.idx]),
                "controller": ctrl.name,
                "x": c.x,
                "y": c.y,
                "legal_target": bool(mask[country_action(c.idx)]),
                "action_id": country_action(c.idx),
            }
        )

    # Edges (deduplicated)
    edges = []
    for u in range(NUM_COUNTRIES):
        for v in ADJACENCY[u]:
            if u < v:
                edges.append([u, v])

    # Hands (show active player's hand; show opponent hand count)
    def _card_info(cidx: int) -> Dict[str, Any]:
        c = CARDS[cidx]
        return {
            "idx": c.idx,
            "card_num": c.card_num,
            "name": c.name,
            "ops": c.ops,
            "side": c.side.name,
            "era": c.era.name,
            "is_scoring": c.is_scoring,
            "remove_after_event": c.remove_after_event,
            "defcon_risk": c.defcon_suicide_risk,
            "text": c.text,
            "legal": bool(mask[cidx]),
            "action_id": cidx,
        }

    # Legal non-country / non-card actions (buttons)
    meta_actions = []
    for aid in legal_ids:
        if not is_country_action(aid) and not is_card_action(aid):
            meta_actions.append({"action_id": aid, "label": action_name(aid)})

    # Live region scoring summary + live SE Asia Scoring VP
    regions_summary = {r.name: evaluate_region(st, r, apply_shuttle=True, for_scoring=True) for r in Region}
    from engine.board import COUNTRY_BY_NAME as _CBN, SE_ASIA_COUNTRIES as _SE_C
    se_us_c = sum(1 for cid in _SE_C if get_country_controller(st, cid) == Side.US)
    se_su_c = sum(1 for cid in _SE_C if get_country_controller(st, cid) == Side.USSR)
    th_cid = _CBN["Thailand"]
    se_net_vp = sum(
        (2 if cid == th_cid else 1) * (1 if get_country_controller(st, cid) == Side.US else (-1 if get_country_controller(st, cid) == Side.USSR else 0))
        for cid in _SE_C
    )
    se_scored = any(CARDS[c].card_num == 38 for c in st.removed_pile)
    dec_cur = st.current_decision
    active_card_info = _card_info(dec_cur.card_idx) if (dec_cur and dec_cur.card_idx is not None) else None

    # Vector summary
    vec = vectorize_actor_state(st, observer=obs_side)

    return {
        "turn": st.turn,
        "war_stage": st.war_stage.name,
        "phase": st.phase.name,
        "action_round": st.action_round,
        "max_ars": st.max_ars_this_turn(),
        "vp": st.vp,
        "defcon": st.defcon,
        "milops": {"US": st.milops[Side.US], "USSR": st.milops[Side.USSR]},
        "space_race": {"US": st.space_race[Side.US], "USSR": st.space_race[Side.USSR]},
        "china_card": {"owner": st.china_owner.name, "face_up": st.china_face_up},
        "deck": {
            "draw_pile": len(st.draw_pile),
            "discard_pile": len(st.discard_pile),
            "removed_pile": len(st.removed_pile),
            "not_yet_added": len(st.not_yet_added),
            "reshuffle_count": st.reshuffle_count,
            "turns_since_reshuffle": st.turns_since_last_reshuffle,
            "total_accounted": st.total_cards_accounted(),
            "discard_cards": [_card_info(c) for c in reversed(st.discard_pile)],
            "removed_cards": [_card_info(c) for c in reversed(st.removed_pile)],
        },
        "card_history": list(reversed(st.card_history[-60:])),
        "active_player": st.active_player.name,
        "phasing_player": st.phasing_player.name,
        "prompt": st.current_decision.prompt if st.current_decision else "Game Over",
        "decision_type": st.current_decision.decision_type.name if st.current_decision else "NONE",
        "ops_remaining": int(st.current_decision.ops_remaining) if st.current_decision else 0,
        "active_card": active_card_info,
        "se_asia": {"us_countries": se_us_c, "ussr_countries": se_su_c, "net_vp": se_net_vp, "scored": se_scored},
        "effects": sorted(list(st.effects)),
        "game_over": st.game_over,
        "winner": st.winner.name if st.winner is not None else None,
        "win_reason": st.win_reason.name,
        "hands": {
            "US": [_card_info(c) for c in st.hands[Side.US]],
            "USSR": [_card_info(c) for c in st.hands[Side.USSR]],
            "china_legal": bool(mask[CHINA_CARD_IDX]),
            "china_card": _card_info(CHINA_CARD_IDX),
        },
        "meta_actions": meta_actions,
        "legal_count": len(legal_ids),
        "countries": countries_data,
        "edges": edges,
        "regions": regions_summary,
        "event_log": st.event_log[-30:],
        "vector_info": {
            "dim": ACTOR_STATE_DIM,
            "nonzero": int(np.count_nonzero(vec)),
            "device": str(_device),
            "checkpoints": _ckpts.list_checkpoints(),
        },
        "companion": {
            "undo_depth": len(_undo_stack),
            "redo_depth": len(_redo_stack),
            "forced_rolls": list(_env.rng.forced_rolls) if isinstance(_env.rng, ManualRNG) else [],
            "forced_choices": [
                {"card_num": CARDS[c].card_num, "name": CARDS[c].name}
                for c in (_env.rng.forced_choices if isinstance(_env.rng, ManualRNG) else [])
                if 0 <= c < len(CARDS)
            ],
            "unseen_cards": sorted(
                [_card_info(c) for c in (list(st.draw_pile) + list(st.hands[Side.US]) + list(st.hands[Side.USSR]) + list(st.not_yet_added))],
                key=lambda x: x["card_num"],
            ),
        },
    }


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = WEB_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    return HTMLResponse((WEB_DIR / "dashboard.html").read_text(encoding="utf-8"))


def _get_gpu_telemetry() -> Dict[str, Any]:
    info: Dict[str, Any] = {"name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            timeout=2,
            text=True,
        ).strip().splitlines()[0]
        parts = [x.strip() for x in out.split(",")]
        info["name"] = parts[0]
        info["util_pct"] = int(float(parts[1]))
        info["mem_used_gb"] = round(float(parts[2]) / 1024.0, 1)
        info["mem_total_gb"] = round(float(parts[3]) / 1024.0, 1)
    except Exception:
        pass
    return info


@app.get("/api/leaderboard")
def api_leaderboard() -> Dict[str, Any]:
    return {"leaderboard": load_leaderboard(), "gpu": _get_gpu_telemetry()}


@app.post("/api/prune_checkpoints")
def api_prune_checkpoints() -> Dict[str, Any]:
    pruned = prune_loser_checkpoints(keep_top_k=3, keep_recent=4)
    return {"pruned": pruned, "leaderboard": load_leaderboard()}


_ALLOWED_RULE_BOTS = ("random", "heuristic", "heuristic_v2", "heuristic_v3") + ALL_STYLE_BOTS


class GenerateReplayRequest(BaseModel):
    us: str = "checkpoints/rl_110m_champion.pt"
    ussr: str = "heldout_gm"
    seed: Optional[int] = Field(default=None, ge=0)


def _validate_agent_spec(spec: str) -> Tuple[str, str]:
    """Validate an agent spec (rule/style bot or safe checkpoint path under `checkpoints/`)."""
    if spec in _ALLOWED_RULE_BOTS:
        return spec, spec
    try:
        resolved = _ckpts.resolve_safe_path(spec)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", resolved.stem)
    return str(resolved), safe_stem


@app.get("/api/replays")
def list_replays() -> Dict[str, Any]:
    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(REPLAY_DIR.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)
    return {
        "replays": [
            {"name": f.name, "size_kb": round(f.stat().st_size / 1024.0, 1), "mtime": f.stat().st_mtime}
            for f in files[:30]
        ]
    }


@app.get("/api/replays/{filename}")
def read_replay(filename: str) -> Dict[str, str]:
    safe = Path(filename).name
    p = REPLAY_DIR / safe
    if not p.exists() or p.suffix != ".md":
        raise HTTPException(status_code=404, detail="Replay not found")
    return {"name": safe, "markdown": p.read_text(encoding="utf-8")}


@app.post("/api/generate_replay")
def generate_replay(req: GenerateReplayRequest) -> Dict[str, str]:
    from eval.arena import LoadedAgent

    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    us_spec, us_lbl = _validate_agent_spec(req.us)
    ussr_spec, ussr_lbl = _validate_agent_spec(req.ussr)
    seed = req.seed if req.seed is not None else int(np.random.default_rng().integers(1, 99999))
    fname = f"trace_{us_lbl}_vs_{ussr_lbl}_s{seed}.md"
    out_p = REPLAY_DIR / fname
    with _session_lock:
        cache: Dict[str, LoadedAgent] = {}
        for spec in {us_spec, ussr_spec}:
            if spec in _ALLOWED_RULE_BOTS:
                cache[spec] = LoadedAgent(spec, device=_device)
            else:
                mdl, _ = _ckpts.load(spec)
                cache[spec] = LoadedAgent(spec, device=_device, model=mdl)
        md = play_and_format_match(us_spec, ussr_spec, seed=seed, greedy=False, temperature=1.0, out_path=str(out_p), loaded_cache=cache)
    return {"name": fname, "markdown": md}


@app.get("/api/state")
def get_state() -> Dict[str, Any]:
    with _session_lock:
        return _serialize_state()


@app.post("/api/reset")
def reset_game(req: ResetRequest) -> Dict[str, Any]:
    global _env, _recorder
    with _session_lock:
        _env = TwilightStruggleEnv(us_handicap=req.us_handicap, include_optional=True, seed=req.seed)
        _env.rng = ManualRNG(_env.rng, state_getter=lambda: _env.state)
        _undo_stack.clear()
        _redo_stack.clear()
        _recorder = GameTranscriptRecorder(us_name="US", ussr_name="USSR", seed=req.seed)
        return _serialize_state()


@app.post("/api/step")
def step_game(req: StepRequest) -> Dict[str, Any]:
    with _session_lock:
        try:
            _push_undo()
            prev = _env.state.clone()
            _env.step(req.action_id)
            _recorder.record_step(prev, req.action_id, _env.state)
        except ValueError as e:
            if _undo_stack:
                _restore_snapshot(_undo_stack.pop())
            raise HTTPException(status_code=400, detail=str(e))
        return _serialize_state()


@app.post("/api/undo")
def undo_last_step() -> Dict[str, Any]:
    with _session_lock:
        if not _undo_stack:
            raise HTTPException(status_code=400, detail="Nothing to undo.")
        _redo_stack.append(_snapshot_session())
        _restore_snapshot(_undo_stack.pop())
        return _serialize_state()


@app.post("/api/redo")
def redo_last_step() -> Dict[str, Any]:
    with _session_lock:
        if not _redo_stack:
            raise HTTPException(status_code=400, detail="Nothing to redo.")
        _undo_stack.append(_snapshot_session())
        _restore_snapshot(_redo_stack.pop())
        return _serialize_state()


@app.post("/api/companion/set_rng")
def companion_set_rng(req: SetRngRequest) -> Dict[str, Any]:
    with _session_lock:
        if not isinstance(_env.rng, ManualRNG):
            _env.rng = ManualRNG(_env.rng, state_getter=lambda: _env.state)
        rolls = [int(r) for r in req.forced_rolls if 1 <= int(r) <= 6]
        choices: List[int] = []
        for cn in req.forced_choice_card_nums:
            if cn not in _CARD_IDX_BY_NUM:
                raise HTTPException(status_code=400, detail=f"Unknown card number #{cn}")
            choices.append(_CARD_IDX_BY_NUM[cn])
        _env.rng.forced_rolls = rolls
        _env.rng.forced_choices = choices
        return _serialize_state()


def _swap_cards_into_hand(st, target_side: Side, wanted_cidxs: List[int]) -> None:
    """Place `wanted_cidxs` into `st.hands[target_side]` in-place while preserving exact 110-card conservation & opp hand size."""
    opp_side = target_side.opponent()
    wanted_set = list(dict.fromkeys(wanted_cidxs))
    # First return current cards in target_side's hand that are NOT wanted to draw_pile
    cur_hand = list(st.hands[target_side])
    surplus = [c for c in cur_hand if c not in wanted_set]
    st.hands[target_side][:] = [c for c in cur_hand if c in wanted_set]
    st.draw_pile.extend(surplus)

    for cidx in wanted_set:
        if cidx in st.hands[target_side]:
            continue
        if cidx in st.draw_pile:
            st.draw_pile.remove(cidx)
            st.hands[target_side].append(cidx)
        elif cidx in st.hands[opp_side]:
            # Swap with a card from draw_pile (else not_yet_added) so opp_hand size stays exact!
            st.hands[opp_side].remove(cidx)
            st.hands[target_side].append(cidx)
            if st.draw_pile:
                st.hands[opp_side].append(st.draw_pile.pop())
            elif st.not_yet_added:
                st.hands[opp_side].append(st.not_yet_added.pop())
        elif cidx in st.not_yet_added:
            st.not_yet_added.remove(cidx)
            st.hands[target_side].append(cidx)
        elif cidx in st.discard_pile:
            st.discard_pile.remove(cidx)
            st.hands[target_side].append(cidx)
        elif cidx in st.removed_pile:
            st.removed_pile.remove(cidx)
            st.hands[target_side].append(cidx)
        else:
            raise HTTPException(status_code=400, detail=f"Card #{CARDS[cidx].card_num} is currently resolving and cannot be swapped.")


@app.post("/api/companion/sync_hand")
def companion_sync_hand(req: SyncHandRequest) -> Dict[str, Any]:
    with _session_lock:
        if req.side not in ("US", "USSR"):
            raise HTTPException(status_code=400, detail="side must be 'US' or 'USSR'")
        target_side = Side.US if req.side == "US" else Side.USSR
        cidxs: List[int] = []
        for cn in req.card_nums:
            if cn not in _CARD_IDX_BY_NUM:
                raise HTTPException(status_code=400, detail=f"Unknown card number #{cn}")
            if _CARD_IDX_BY_NUM[cn] == CHINA_CARD_IDX:
                continue
            cidxs.append(_CARD_IDX_BY_NUM[cn])
        _push_undo()
        try:
            _swap_cards_into_hand(_env.state, target_side, cidxs)
            _env.state.event_log.append(f"[Steam Sync] Set {req.side} hand to {len(cidxs)} exact card(s).")
        except Exception:
            _restore_snapshot(_undo_stack.pop())
            raise
        return _serialize_state()


@app.post("/api/companion/play_unseen")
def companion_play_unseen(req: PlayUnseenRequest) -> Dict[str, Any]:
    """Swap ANY unseen Steam card into `req.side`'s hand (keeping hand size intact) and play it immediately!"""
    with _session_lock:
        if req.side not in ("US", "USSR"):
            raise HTTPException(status_code=400, detail="side must be 'US' or 'USSR'")
        if req.card_num not in _CARD_IDX_BY_NUM:
            raise HTTPException(status_code=400, detail=f"Unknown card number #{req.card_num}")
        cidx = _CARD_IDX_BY_NUM[req.card_num]
        target_side = Side.US if req.side == "US" else Side.USSR
        st = _env.state
        if st.active_player != target_side:
            raise HTTPException(
                status_code=400,
                detail=f"Cannot play Steam card for {req.side} while it is {st.active_player.name}'s turn.",
            )
        _push_undo()
        try:
            if cidx != CHINA_CARD_IDX and cidx not in st.hands[target_side]:
                # Keep target hand size identical by swapping one non-scoring placeholder back to draw_pile
                cur_hand = list(st.hands[target_side])
                drop_c = next((c for c in cur_hand if not CARDS[c].is_scoring), cur_hand[0] if cur_hand else None)
                wanted = [c for c in cur_hand if c != drop_c] + [cidx]
                _swap_cards_into_hand(st, target_side, wanted)
            prev = _env.state.clone()
            _env.step(cidx)
            _recorder.record_step(prev, cidx, _env.state)
        except Exception as exc:
            _restore_snapshot(_undo_stack.pop())
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _serialize_state()


@app.post("/api/companion/edit_state")
def companion_edit_state(req: EditStateRequest) -> Dict[str, Any]:
    """Manual emergency board tweak for Steam companion sync."""
    with _session_lock:
        _push_undo()
        st = _env.state
        if req.vp is not None:
            st.vp = int(max(-20, min(20, req.vp)))
        if req.defcon is not None:
            st.defcon = int(max(1, min(5, req.defcon)))
        if req.milops_us is not None:
            st.milops[Side.US] = int(max(0, min(5, req.milops_us)))
        if req.milops_ussr is not None:
            st.milops[Side.USSR] = int(max(0, min(5, req.milops_ussr)))
        if req.space_us is not None:
            st.space_race[Side.US] = int(max(0, min(8, req.space_us)))
        if req.space_ussr is not None:
            st.space_race[Side.USSR] = int(max(0, min(8, req.space_ussr)))
        if req.china_owner in ("US", "USSR"):
            st.china_owner = Side.US if req.china_owner == "US" else Side.USSR
        if req.china_face_up is not None:
            st.china_face_up = bool(req.china_face_up)
        if req.country_idx is not None and 0 <= req.country_idx < NUM_COUNTRIES:
            if req.us_inf is not None:
                st.influence[Side.US, req.country_idx] = int(max(0, min(20, req.us_inf)))
            if req.ussr_inf is not None:
                st.influence[Side.USSR, req.country_idx] = int(max(0, min(20, req.ussr_inf)))
        st.event_log.append("[Steam Edit] Manual board state adjustment applied.")
        return _serialize_state()


@app.post("/api/advise")
def advise_board(req: AdviseRequest) -> Dict[str, Any]:
    """Non-mutating AI Advisor: returns Belief-Sampled Asymmetric Critic Value (Win% bar),
    Top-6 Recommended Legal Actions, and Top-8 Predicted Opponent Hand Cards!
    """
    with _session_lock:
        st = _env.state
        if st.game_over:
            w_val = 1.0 if st.winner == Side.US else (-1.0 if st.winner == Side.USSR else 0.0)
            return {
                "bot": "Game Over",
                "observer": st.active_player.name,
                "value_perspective": w_val,
                "value_us": w_val,
                "us_win_prob": round(50.0 + 50.0 * w_val, 1),
                "value_std": 0.0,
                "top_candidates": [],
                "top_beliefs": [],
            }
        try:
            policy, ckpt_label = _ckpts.load(req.checkpoint)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        obs_side = (
            Side.US if req.observer == "US" else (Side.USSR if req.observer == "USSR" else st.active_player)
        )
        opp_side = obs_side.opponent()
        vec, mask, pids, psides = encode_actor_obs(st, observer=obs_side, max_len=HIST_LEN)
        unseen_pool = list(st.draw_pile) + list(st.hands[opp_side])
        opp_hl = st.pending_headline[opp_side]
        if opp_hl is not None:
            unseen_pool.append(opp_hl)
        opp_hand_sz = len(st.hands[opp_side]) + (1 if opp_hl is not None else 0)
        state_t = torch.from_numpy(vec).unsqueeze(0).to(_device)
        mask_t = torch.from_numpy(mask).unsqueeze(0).to(_device)
        pids_t = torch.from_numpy(pids).unsqueeze(0).to(_device)
        psides_t = torch.from_numpy(psides).unsqueeze(0).to(_device)

        out, mean_val, std_val, masked_bp = policy.advise_with_belief_value(
            state_t,
            mask_t,
            pids_t,
            psides_t,
            unseen_card_indices=unseen_pool,
            opp_hand_size=opp_hand_sz,
            num_samples=req.samples,
            opp_bucket_idx=0,  # self-play / strong human opponent prior
        )
        val_us = mean_val if obs_side == Side.US else -mean_val
        us_win_prob = round(float(50.0 + 50.0 * np.clip(val_us / 1.05, -0.99, 0.99)), 1)

        # Top-6 legal actions (only meaningful when obs_side == active_player)
        top_candidates = []
        if obs_side == st.active_player:
            probs = out.probs[0].cpu().numpy()
            for a in np.argsort(probs)[::-1][:6]:
                if probs[a] > 0.001:
                    top_candidates.append(
                        {"action_id": int(a), "label": action_name(int(a)), "prob": float(probs[a])}
                    )
        bp_np = masked_bp.numpy()
        top_beliefs = []
        for c in np.argsort(bp_np)[::-1][:8]:
            if bp_np[c] > 0.01:
                top_beliefs.append(
                    {"card_num": CARDS[int(c)].card_num, "card": f"#{CARDS[int(c)].card_num} {CARDS[int(c)].name}", "prob": float(bp_np[c])}
                )
        return {
            "bot": f"{Path(ckpt_label).name}",
            "observer": obs_side.name,
            "value_perspective": round(mean_val, 3),
            "value_us": round(val_us, 3),
            "us_win_prob": us_win_prob,
            "value_std": round(std_val, 3),
            "top_candidates": top_candidates,
            "top_beliefs": top_beliefs,
        }


@app.get("/api/replay_markdown")
def get_replay_markdown() -> Dict[str, str]:
    with _session_lock:
        return {"markdown": _recorder.to_markdown(_env.state)}


def _run_one_bot_step(bot_type: str, checkpoint: Optional[str], greedy: bool) -> Optional[Dict[str, Any]]:
    if _env.state.game_over:
        return None
    if bot_type not in ("llm",) + _ALLOWED_RULE_BOTS:
        raise HTTPException(status_code=400, detail=f"Unknown bot_type: {bot_type}")

    st = _env.state
    if bot_type == "llm":
        try:
            policy, ckpt_label = _ckpts.load(checkpoint)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        vec, mask, pids, psides = encode_actor_obs(st, observer=st.active_player, max_len=HIST_LEN)
        acts, _, out = batched_policy_step(
            policy, _device, [vec], [mask], [pids], [psides], greedy=greedy
        )
        chosen_id = int(acts[0])
        probs = out.probs[0].cpu().numpy()
        top_idx = np.argsort(probs)[::-1][:5]
        top_candidates = [
            {"action_id": int(a), "label": action_name(int(a)), "prob": float(probs[a])}
            for a in top_idx
            if probs[a] > 0.0
        ]
        belief_probs = torch.sigmoid(out.opp_hand_logits[0]).cpu().numpy()
        top_b = np.argsort(belief_probs)[::-1][:5]
        top_beliefs = [
            {"card": f"#{CARDS[int(c)].card_num} {CARDS[int(c)].name}", "prob": float(belief_probs[int(c)])}
            for c in top_b
        ]
        bot_info = {
            "bot": f"LLM [{ckpt_label}] ({_device.type.upper()})",
            "chosen_action": action_name(chosen_id),
            "value_estimate": float(out.value[0].item()),
            "top_candidates": top_candidates,
            "top_beliefs": top_beliefs,
        }
    else:
        if bot_type in ALL_STYLE_BOTS:
            chosen_id, top_list = style_bot_action_scores(st, bot_type)
            bot_lbl = STYLE_PROFILES[bot_type].label
        elif bot_type == "heuristic_v3":
            chosen_id, top_list = heuristic_v3_action_scores(st)
            bot_lbl = "Held-Out Balanced Grandmaster"
        elif bot_type == "heuristic_v2":
            chosen_id, top_list = heuristic_v2_action_scores(st)
            bot_lbl = "Legacy Heuristic v2"
        else:
            chosen_id, top_list = heuristic_action_scores(st)
            bot_lbl = "Legacy Heuristic v1"
        bot_info = {
            "bot": bot_lbl,
            "chosen_action": action_name(chosen_id),
            "value_estimate": float(np.clip(st.vp / 20.0, -1.0, 1.0)),
            "top_candidates": [
                {"action_id": int(a), "label": action_name(int(a)), "prob": float(p)}
                for a, p in top_list
            ],
            "top_beliefs": [],
        }

    prev = _env.state.clone()
    _env.step(chosen_id)
    _recorder.record_step(prev, chosen_id, _env.state)
    return bot_info


@app.post("/api/bot_step")
def bot_step(req: BotStepRequest) -> Dict[str, Any]:
    with _session_lock:
        _push_undo()
        info = _run_one_bot_step(req.bot_type, req.checkpoint, req.greedy)
        return {"state": _serialize_state(), "bot_info": info}


@app.post("/api/bot_play_turn")
def bot_play_turn(req: BotPlaySideRequest) -> Dict[str, Any]:
    """Let the bot play all consecutive atomic steps while it is `bot_side`'s turn."""
    with _session_lock:
        _push_undo()
        last_info = None
        steps_taken = 0
        log_start = len(_env.state.event_log)
        while (
            not _env.state.game_over
            and _env.state.active_player.name == req.bot_side
            and steps_taken < req.max_steps
        ):
            last_info = _run_one_bot_step(req.bot_type, req.checkpoint, req.greedy)
            steps_taken += 1
        bot_log_delta = _env.state.event_log[log_start:]
        return {
            "state": _serialize_state(),
            "bot_info": last_info,
            "steps_taken": steps_taken,
            "bot_log_delta": bot_log_delta,
        }
