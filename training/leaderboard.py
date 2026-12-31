"""Live Training Leaderboard, Atomic Telemetry Store & Periodic Checkpoint Pruner.

Persists atomic JSON state to `checkpoints/leaderboard.json` using cross-process safe
temp-file replacement (with Windows sharing-violation retries) so the FastAPI Live
Dashboard (`/dashboard`) and concurrent training/tournament workers never race or corrupt state.
"""

from __future__ import annotations

from contextlib import contextmanager
import csv
import json
import os
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

if os.name == "nt":
    import msvcrt
else:
    import fcntl

from eval.elo import estimate_anchor_elo, solve_global_elo  # Single source of truth (re-exported for callers)
from model.heuristics import ALL_STYLE_BOTS, HELDOUT_STYLE_BOT, STYLE_PROFILES, TRAIN_STYLE_BOTS

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STORE_PATH = REPO_ROOT / "checkpoints" / "leaderboard.json"
_STORE_LOCK = threading.RLock()
_LOCK_DEPTH = threading.local()


@contextmanager
def _leaderboard_lock(path: Path = DEFAULT_STORE_PATH, timeout_s: float = 30.0) -> Iterator[None]:
    """Reentrant intra-process + cross-process OS file lock preventing concurrent RMW clobbers
    between `training/ppo.py` (GPU) and `eval/async_gate.py` (CPU)."""
    with _STORE_LOCK:
        depth = getattr(_LOCK_DEPTH, "n", 0)
        if depth > 0:
            _LOCK_DEPTH.n = depth + 1
            try:
                yield
            finally:
                _LOCK_DEPTH.n = depth
            return

        path.parent.mkdir(parents=True, exist_ok=True)
        lock_file = path.parent / f".{path.name}.lock"
        fh = lock_file.open("a+b")
        locked = False
        try:
            deadline = time.monotonic() + timeout_s
            while True:
                try:
                    if os.name == "nt":
                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out acquiring cross-process lock {lock_file}")
                    time.sleep(0.02)
            _LOCK_DEPTH.n = 1
            try:
                yield
            finally:
                _LOCK_DEPTH.n = 0
        finally:
            if locked:
                try:
                    if os.name == "nt":
                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
            try:
                fh.close()
            except OSError:
                pass

PROTECTED_NAMES = {
    "sft_best.pt",
    "sft_qwen05b.pt",
    "sft_28m.pt",
    "sft_110m.pt",
    "sft_05b_full.pt",
    "rest_champion.pt",
    "rl_champion.pt",
    "rl_28m_champion.pt",
    "rl_110m_champion.pt",
    "rl_05b_full_champion.pt",
    "rl_latest.pt",
    "rl_28m_latest.pt",
    "rl_110m_latest.pt",
    "rl_05b_full_latest.pt",
    "untrained_qwen05b.pt",
}

BASELINES = ("random", "heuristic", "heuristic_v2", "heuristic_v3") + ALL_STYLE_BOTS


def baseline_status(key: str) -> str:
    if key == HELDOUT_STYLE_BOT:
        return "HELDOUT"
    if key in TRAIN_STYLE_BOTS:
        return "TRAIN_STYLE"
    return "BASELINE"


def is_milestone_key(key: str) -> bool:
    """Return True if this checkpoint belongs to the permanent Hall-of-Fame milestone ladder."""
    norm = key.replace("\\", "/")
    return (
        "/milestones/" in norm
        or norm.startswith("checkpoints/milestones/")
        or Path(norm).name.startswith("milestone_")
    )


def _normalize_key(ckpt_path: str, base_dir: Path = REPO_ROOT) -> str:
    """Normalize checkpoint paths to clean repo-relative forward-slash keys."""
    if ckpt_path in BASELINES or ckpt_path in STYLE_PROFILES:
        return ckpt_path
    p = Path(ckpt_path)
    try:
        resolved = p.resolve() if p.is_absolute() else (base_dir / p).resolve()
        return str(resolved.relative_to(base_dir.resolve())).replace("\\", "/")
    except ValueError:
        return ckpt_path.replace("\\", "/")


def format_checkpoint_label(key: str, stage: str = "", total_games: Optional[int] = None) -> str:
    """Produce a clear, human-readable leaderboard name including architecture & game count."""
    norm = key.replace("\\", "/")
    if norm in STYLE_PROFILES:
        return STYLE_PROFILES[norm].label
    if norm == "heuristic":
        return "Legacy Heuristic v1 (1492 Anchor)"
    if norm == "heuristic_v2":
        return "Legacy Heuristic v2 (Baseline)"
    if norm == "heuristic_v3":
        return "Legacy Heuristic v3 (Baseline)"
    if norm == "random":
        return "Uniform Legal Random (Baseline)"
    fname = Path(norm).name
    g_suffix = f" · {total_games:,}g" if (total_games is not None and total_games > 0) else ""

    mm = re.match(r"milestone_(\d+)k(?:_elo(\d+))?\.pt$", fname)
    if mm:
        elo_s = f" (Elo {mm.group(2)})" if mm.group(2) else ""
        return f"Hall-of-Fame Milestone · {mm.group(1)}k{elo_s}"
    if is_milestone_key(norm):
        return f"Hall-of-Fame Milestone · {Path(norm).stem}{g_suffix}"

    if fname == "rl_110m_champion.pt":
        return f"98M Full-RL+GNN Champion{g_suffix}"
    if fname == "sft_110m.pt":
        return "98M Full-RL+GNN SFT Warm-Start"
    if fname == "rl_28m_champion.pt":
        return "35M Full-RL Champion"
    if fname == "sft_28m.pt":
        return "35M Full-RL SFT Warm-Start"
    if fname == "rl_05b_full_champion.pt":
        return f"Qwen2.5-0.5B Full-RL Champion{g_suffix}"
    if fname == "sft_05b_full.pt":
        return "Qwen2.5-0.5B Full-Param SFT"
    if fname == "rest_champion.pt":
        return "Qwen2.5-0.5B LoRA ReST Champion"
    if fname == "sft_qwen05b.pt":
        return "Qwen2.5-0.5B LoRA SFT Baseline"
    if fname == "untrained_qwen05b.pt":
        return "Qwen2.5-0.5B Untrained (0g)"

    m = re.match(r"ppo_iter_(\d+)_(\d+)g\.pt$", fname)
    if m:
        it_num, g_num = int(m.group(1)), int(m.group(2))
        return f"PPO Snapshot · {g_num:,}g (Iter {it_num})"
    m2 = re.match(r"rest_r(\d+)\.pt$", fname)
    if m2:
        return f"LoRA ReST Round {int(m2.group(1))}"
    return fname


def _ranking_score(entry: Dict[str, Any]) -> float:
    """Consistent comparable score: Elo if rated, else win-rate converted onto an Elo-like floor."""
    elo = entry.get("elo")
    if elo is not None:
        return float(elo)
    wr = entry.get("vs_heur_wr")
    if wr is not None:
        # Rough Elo-scale fallback around heuristic=1492 without clobbering 0.0% via `or`
        return 1100.0 + float(wr) * 6.0
    return -1e6


def _sync_global_champion(data: Dict[str, Any], root_dir: Optional[Path] = None) -> None:
    """Strictly ensure the global 👑 WINNER is ALWAYS the #1 highest-Elo active non-baseline model."""
    base_dir = root_dir or REPO_ROOT
    best_key = None
    best_tuple = (-1e9, -1e9, -1, -1e9)

    for k, entry in data.get("checkpoints", {}).items():
        if k in BASELINES or entry.get("status") in ("BASELINE", "HELDOUT", "TRAIN_STYLE"):
            entry["is_champion"] = False
            entry["status"] = baseline_status(k)
            continue
        p = Path(k) if Path(k).is_absolute() else (base_dir / k)
        if not p.exists():
            entry["status"] = "PRUNED"
            entry["is_champion"] = False
            entry["size_mb"] = 0.0
            continue
        entry["size_mb"] = round(p.stat().st_size / (1024 * 1024), 2)
        entry["is_champion"] = False
        is_ms = is_milestone_key(k)
        entry["status"] = "MILESTONE" if is_ms else "ACTIVE"
        if entry.get("elo") is None and entry.get("vs_heur_wr") is None:
            continue
        score = _ranking_score(entry)
        wr = float(entry["vs_heur_wr"]) if entry.get("vs_heur_wr") is not None else -1.0
        champ_tiebreak = 2 if "champion" in Path(k).name else (1 if is_ms else 0)
        cand = (score, champ_tiebreak, wr, float(entry.get("updated_at", 0.0)))
        if cand > best_tuple:
            best_tuple = cand
            best_key = k

    if best_key is not None:
        data["checkpoints"][best_key]["is_champion"] = True
        data["checkpoints"][best_key]["status"] = "CHAMPION"
        data["champion"] = best_key
    else:
        data["champion"] = None


def _default_state() -> Dict[str, Any]:
    return {
        "updated_at": time.time(),
        "active_run": {
            "status": "IDLE",
            "stage": "None",
            "round": 0,
            "total_rounds": 0,
            "message": "No active training run",
            "started_at": None,
        },
        "champion": None,
        "checkpoints": {},
        "history": [],
        "rl_step_history": [],
        "match_ledger": {},
        "tournament": {
            "updated_at": None,
            "ranked": [],
            "elos": {},
            "matrix": {},
            "games_matrix": {},
        },
        "prune_log": [],
    }


def behavioral_fingerprint(entry: Dict[str, Any]) -> Optional[List[float]]:
    """Build a normalized 9D playstyle fingerprint purely from passive eval telemetry (zero hardcoding):
    [pace (turn), space priority, trap/special-win rate, MilOps intensity, US-vs-USSR skew,
     Ops efficiency (anti-overcontrol/2-for-1), BG+Thailand/SE-Asia focus, Coup/Realign aggression,
     AR6/7 walk-in & 3rd-World tempo].
    """
    avg_turn = entry.get("avg_turn")
    if avg_turn is None:
        return None
    pace = min(1.0, max(0.0, (float(avg_turn) - 4.0) / 6.0))
    sp_us = float(entry.get("avg_space_us") or 0.0)
    sp_su = float(entry.get("avg_space_ussr") or 0.0)
    space = min(1.0, max(0.0, (sp_us + sp_su) / 14.0))
    win_r = entry.get("win_reasons") or {}
    tot_r = sum(int(v) for v in (entry.get("stop_reasons") or entry.get("reasons") or {}).values())
    special_w_pct = 100.0 * (int(win_r.get("WARGAMES", 0)) + int(win_r.get("CUBAN_MISSILE_CRISIS", 0))) / max(1, tot_r)
    traps = min(1.0, max(0.0, (float(entry.get("forced_d1_pct") or 0.0) + special_w_pct) / 25.0))
    mil_us = float(entry.get("avg_milops_loss_us") or 0.0)
    mil_su = float(entry.get("avg_milops_loss_ussr") or 0.0)
    milops = min(1.0, max(0.0, (mil_us + mil_su) / 10.0))
    h_us = entry.get("vs_heldout_us")
    h_su = entry.get("vs_heldout_ussr")
    if h_us is None:
        h_us = entry.get("vs_heur_us")
    if h_su is None:
        h_su = entry.get("vs_heur_ussr")
    skew = 0.5 if (h_us is None or h_su is None) else min(1.0, max(0.0, 0.5 + (float(h_us) - float(h_su)) / 60.0))

    ss = entry.get("style_stats") or {}
    if ss:
        ovp = float(ss.get("overprotect_ops_pct", 15.0))
        dbl = float(ss.get("double_cost_ops_pct", 15.0))
        ops_eff = min(1.0, max(0.0, 1.0 - (ovp + dbl) / 60.0))
        bg_p = float(ss.get("bg_ops_pct", 45.0))
        thai_p = float(ss.get("thailand_ctrl_pct", 50.0))
        bg_se = min(1.0, max(0.0, 0.5 * (bg_p / 80.0) + 0.5 * (thai_p / 100.0)))
        coup_p = float(ss.get("coup_pct", 18.0))
        real_p = float(ss.get("realign_pct", 6.0))
        op_aggr = min(1.0, max(0.0, (coup_p + 1.5 * real_p) / 55.0))
        late_f = float(ss.get("late_ar_bg_flips", 1.0))
        tw_p = float(ss.get("third_world_ops_pct", 25.0))
        tempo_3w = min(1.0, max(0.0, 0.5 * (late_f / 2.5) + 0.5 * (tw_p / 50.0)))
    else:
        ops_eff = bg_se = op_aggr = tempo_3w = 0.5
    return [pace, space, traps, milops, skew, ops_eff, bg_se, op_aggr, tempo_3w]


def select_diverse_winners(
    candidates: List[tuple],
    seed_entries: List[Dict[str, Any]],
    max_extra: int = 3,
) -> List[str]:
    """Automatic Farthest-Point Sampling in 5D behavioral playstyle space.

    Args:
        candidates: list of `(key, entry_dict, elo_float)` for competitive strong checkpoints.
        seed_entries: entry dicts already selected (e.g. reigning Champion & Milestones).
        max_extra: maximum number of distinct-style winners to pick.
    """
    if max_extra <= 0 or not candidates:
        return []
    seed_fps = [fp for e in seed_entries if (fp := behavioral_fingerprint(e)) is not None]
    pool_items = []
    for key, ent, elo in candidates:
        fp = behavioral_fingerprint(ent)
        if fp is not None:
            pool_items.append((key, fp, float(elo)))
    if not pool_items:
        return []

    def _dist(a: List[float], b: List[float]) -> float:
        return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5

    chosen_keys: List[str] = []
    chosen_fps: List[List[float]] = list(seed_fps)
    remaining = list(pool_items)
    while len(chosen_keys) < max_extra and remaining:
        if not chosen_fps:
            # No seed fingerprint yet: pick highest-Elo first
            best_i = max(range(len(remaining)), key=lambda i: remaining[i][2])
        else:
            best_i = max(
                range(len(remaining)),
                key=lambda i: (min(_dist(remaining[i][1], sf) for sf in chosen_fps), remaining[i][2]),
            )
        k_pick, fp_pick, _ = remaining.pop(best_i)
        chosen_keys.append(k_pick)
        chosen_fps.append(fp_pick)
    return chosen_keys


def _active_bt_node_set(data: Dict[str, Any], extra_ids: Optional[set] = None) -> Optional[set]:
    """Return active Bradley-Terry node IDs (current leaderboard baselines + active RL checkpoints).
    Returns None when `checkpoints` is empty (preserving standalone unit tests of `record_match_results`).
    """
    ckpts = data.get("checkpoints") or {}
    if not ckpts:
        return None
    active: set = set(extra_ids or ())
    for k, ent in ckpts.items():
        if ent.get("status") == "PRUNED":
            continue
        active.add(k)
        if ent.get("source_key"):
            active.add(str(ent["source_key"]))
    return active


def _prune_stale_ledger_locked(data: Dict[str, Any]) -> int:
    """Drop `match_ledger` records referencing deleted/pruned nodes no longer on the active leaderboard."""
    active_ids = _active_bt_node_set(data)
    if not active_ids:
        return 0
    ledger = data.get("match_ledger") or {}
    removed = 0
    for lk in list(ledger.keys()):
        rec = ledger[lk]
        if rec.get("a") not in active_ids or rec.get("b") not in active_ids:
            del ledger[lk]
            removed += 1
    return removed


def _recompute_global_elos_locked(
    data: Dict[str, Any],
    base_dir: Path = REPO_ROOT,
    extra_active_ids: Optional[set] = None,
) -> Dict[str, float]:
    """Solve Global Joint Bradley-Terry Elo strictly across active/recent leaderboard participants.

    Guarantees zero anchor drift whenever anchors or Champions update, prevents obsolete pruned
    checkpoints from distorting modern Elos, computes analytical ±SE and exact `eval_games`,
    and updates the live Global H2H Matrix for active models & baselines.
    """
    ledger = data.get("match_ledger") or {}
    if not ledger:
        return {}

    active_ids = _active_bt_node_set(data, extra_ids=extra_active_ids)
    pair_stats: Dict[tuple, List[float]] = {}  # (a < b) -> [wins_a, games]
    for rec in ledger.values():
        a = rec.get("a")
        b = rec.get("b")
        g = int(rec.get("games") or 0)
        if not a or not b or a == b or g <= 0:
            continue
        if active_ids is not None and (a not in active_ids or b not in active_ids):
            continue
        w_a = float(rec.get("wins_a") or 0.0)
        if a > b:
            a, b = b, a
            w_a = float(g) - w_a
        cur = pair_stats.get((a, b))
        if cur is None:
            pair_stats[(a, b)] = [w_a, float(g)]
        else:
            cur[0] += w_a
            cur[1] += float(g)

    pair_tuples = {k: (v[0], int(round(v[1]))) for k, v in pair_stats.items()}
    elos, se_map, games_map = solve_global_elo(pair_tuples)
    if not elos:
        return {}

    # Build quick lookup of head-to-head (wr_pct, games) for every directed pair (x, y)
    h2h_wr: Dict[tuple, float] = {}
    h2h_g: Dict[tuple, int] = {}
    for (a, b), (w_a, g) in pair_tuples.items():
        if g <= 0:
            continue
        pct_a = round(100.0 * w_a / g, 1)
        h2h_wr[(a, b)] = pct_a
        h2h_wr[(b, a)] = round(100.0 - pct_a, 1)
        h2h_g[(a, b)] = g
        h2h_g[(b, a)] = g

    ckpts = data.setdefault("checkpoints", {})
    # Update every checkpoint present in the global BT graph
    for k, entry in ckpts.items():
        # Mutable champion alias delegates its BT identity to its immutable `source_key` if set!
        bt_key = entry.get("source_key") if (entry.get("source_key") in elos) else k
        if bt_key not in elos:
            continue
        entry["elo"] = elos[bt_key]
        entry["elo_se"] = se_map[bt_key]
        entry["eval_games"] = games_map[bt_key]
        if (bt_key, "heuristic") in h2h_wr:
            entry["vs_heur_v1_wr"] = h2h_wr[(bt_key, "heuristic")]
        elif bt_key == "heuristic":
            entry["vs_heur_v1_wr"] = 50.0
        if (bt_key, "heuristic_v2") in h2h_wr:
            entry["vs_heur_v2_wr"] = h2h_wr[(bt_key, "heuristic_v2")]
        elif bt_key == "heuristic_v2":
            entry["vs_heur_v2_wr"] = 50.0
        if (bt_key, HELDOUT_STYLE_BOT) in h2h_wr:
            entry["vs_heldout_wr"] = h2h_wr[(bt_key, HELDOUT_STYLE_BOT)]
        elif bt_key == HELDOUT_STYLE_BOT:
            entry["vs_heldout_wr"] = 50.0
        s_map = {}
        for sb in TRAIN_STYLE_BOTS:
            if (bt_key, sb) in h2h_wr:
                s_map[sb] = h2h_wr[(bt_key, sb)]
        if s_map:
            entry["vs_style_map"] = s_map
            entry["vs_styles_wr"] = round(sum(s_map.values()) / len(s_map), 1)

    # Refresh global tournament matrix view across all active (non-pruned) rated nodes so dashboard matrix stays live!
    active_keys = []
    for k, entry in ckpts.items():
        if entry.get("status") == "PRUNED":
            continue
        bt_key = entry.get("source_key") if (entry.get("source_key") in elos) else k
        if bt_key in elos:
            active_keys.append((k, bt_key, elos[bt_key]))
    # Avoid duplicating Champion or Milestone aliases alongside their identical raw snapshot in the matrix
    preferred_alias: Dict[str, str] = {}
    for k, entry in ckpts.items():
        if entry.get("status") == "PRUNED" or not entry.get("source_key"):
            continue
        src = str(entry["source_key"])
        if "champion" in Path(k).name:
            preferred_alias[src] = k
        elif is_milestone_key(k) and src not in preferred_alias:
            preferred_alias[src] = k
    filtered = [
        (k, btk, r) for (k, btk, r) in active_keys
        if not (btk in preferred_alias and preferred_alias[btk] != k)
    ]
    filtered.sort(key=lambda x: x[2], reverse=True)
    # Show top 10 active models + baselines in matrix for readability
    top_nodes = filtered[:10]
    mat: Dict[str, float] = {}
    g_mat: Dict[str, int] = {}
    ranked_keys = [k for k, _, _ in top_nodes]
    ranked_elos = {k: r for k, _, r in top_nodes}
    for ka, bta, _ in top_nodes:
        for kb, btb, _ in top_nodes:
            if ka == kb or bta == btb:
                continue
            if (bta, btb) in h2h_wr:
                mat[f"{ka}||{kb}"] = h2h_wr[(bta, btb)]
                g_mat[f"{ka}||{kb}"] = h2h_g[(bta, btb)]

    data["tournament"] = {
        "updated_at": time.time(),
        "ranked": ranked_keys,
        "elos": ranked_elos,
        "matrix": mat,
        "games_matrix": g_mat,
    }
    _sync_global_champion(data, root_dir=base_dir)
    return elos


def record_match_results(
    matches: List[Dict[str, Any]],
    recompute: bool = True,
    path: Path = DEFAULT_STORE_PATH,
) -> Dict[str, float]:
    """Record one or more immutable pairwise match outcomes into `match_ledger` & re-solve Global BT Elo.

    Each item in `matches` has:
      `a`, `b`: agent specs (immutable snapshot/milestone/baseline keys!)
      `wins_a`: float wins (draws = 0.5) for `a`
      `games`: int total games played
      `match_id`: deterministic key (e.g. `f"gate_{seed}"` or `f"rr_{base_seed}"`) so retries are idempotent!
    """
    with _leaderboard_lock(path):
        base_dir = path.parent.parent
        data = load_leaderboard(path, strict=path.exists())
        ledger = data.setdefault("match_ledger", {})
        now_ts = time.time()
        extra_ids: set = set()
        for m in matches:
            a = _normalize_key(str(m["a"]), base_dir=base_dir)
            b = _normalize_key(str(m["b"]), base_dir=base_dir)
            g = int(m.get("games") or 0)
            if a == b or g <= 0:
                continue
            extra_ids.add(a)
            extra_ids.add(b)
            w_a = float(m["wins_a"])
            if a > b:
                a, b = b, a
                w_a = float(g) - w_a
            mid = str(m.get("match_id") or f"m_{int(now_ts)}")
            lkey = f"{a}||{b}||{mid}"
            ledger[lkey] = {
                "a": a,
                "b": b,
                "wins_a": round(w_a, 2),
                "games": g,
                "updated_at": now_ts,
            }
        elos = _recompute_global_elos_locked(data, base_dir=base_dir, extra_active_ids=extra_ids) if recompute else {}
        save_leaderboard(data, path)
        return elos


def get_global_elo_map(path: Path = DEFAULT_STORE_PATH) -> Dict[str, float]:
    """Return current global Bradley-Terry Elo estimates across active leaderboard agents."""
    data = load_leaderboard(path)
    ledger = data.get("match_ledger") or {}
    if not ledger:
        return {k: float(v["elo"]) for k, v in (data.get("checkpoints") or {}).items() if v.get("elo") is not None}
    active_ids = _active_bt_node_set(data)
    pair_stats: Dict[tuple, List[float]] = {}
    for rec in ledger.values():
        a, b, g = rec.get("a"), rec.get("b"), int(rec.get("games") or 0)
        if not a or not b or a == b or g <= 0:
            continue
        if active_ids is not None and (a not in active_ids or b not in active_ids):
            continue
        w_a = float(rec.get("wins_a") or 0.0)
        if a > b:
            a, b = b, a
            w_a = float(g) - w_a
        cur = pair_stats.get((a, b))
        if cur is None:
            pair_stats[(a, b)] = [w_a, float(g)]
        else:
            cur[0] += w_a
            cur[1] += float(g)
    elos, _, _ = solve_global_elo({k: (v[0], int(round(v[1]))) for k, v in pair_stats.items()})
    return elos


def load_leaderboard(path: Path = DEFAULT_STORE_PATH, strict: bool = False) -> Dict[str, Any]:
    """Read leaderboard.json safely with retries for Windows transient sharing violations.
    When `strict=True` (used before write-back), raises instead of wiping data on transient error.
    """
    if not path.exists():
        return _default_state()
    last_err: Optional[Exception] = None
    for _ in range(10):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (PermissionError, OSError, json.JSONDecodeError) as exc:
            last_err = exc
            time.sleep(0.025)
    if strict:
        raise RuntimeError(f"Failed to read {path} after retries: {last_err}") from last_err
    return _default_state()


def save_leaderboard(data: Dict[str, Any], path: Path = DEFAULT_STORE_PATH) -> None:
    """Atomically persist leaderboard.json using a unique temp file + Windows retry loop."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data["updated_at"] = time.time()
    payload = json.dumps(data, indent=2)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".lb_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
        for attempt in range(12):
            try:
                os.replace(tmp_name, str(path))
                return
            except PermissionError:
                if attempt == 11:
                    raise
                time.sleep(0.03)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def update_active_run(
    status: str,
    stage: str,
    round_num: int,
    total_rounds: int,
    message: str,
    rollout_stats: Optional[Dict[str, Any]] = None,
    path: Path = DEFAULT_STORE_PATH,
) -> None:
    with _leaderboard_lock(path):
        data = load_leaderboard(path, strict=path.exists())
        prev_run = data.get("active_run", {})
        prev_start = prev_run.get("started_at")
        data["active_run"] = {
            "status": status,
            "stage": stage,
            "round": round_num,
            "total_rounds": total_rounds,
            "message": message,
            "started_at": prev_start if (status == "RUNNING" and prev_start) else time.time(),
            "rollout_stats": rollout_stats if rollout_stats is not None else prev_run.get("rollout_stats"),
        }
        save_leaderboard(data, path)


def record_rl_step(
    round_num: int,
    total_games: int,
    games: int,
    avg_turn: float,
    avg_space_us: float,
    avg_space_ussr: float,
    stop_reasons: Dict[str, int],
    avg_milops_loss_us: float = 0.0,
    avg_milops_loss_ussr: float = 0.0,
    roll_h_wr: Optional[float] = None,
    roll_lg_wr: Optional[float] = None,
    roll_us_wr: float = 0.0,
    roll_ussr_wr: float = 0.0,
    defcon1_pct: float = 0.0,
    unforced_d1_pct: float = 0.0,
    forced_d1_pct: float = 0.0,
    held_sc_pct: float = 0.0,
    vf_loss: float = 0.0,
    kl: float = 0.0,
    ent: float = 0.0,
    path: Path = DEFAULT_STORE_PATH,
) -> None:
    """Append per-RL-step rollout metrics (win rates, turns, Space, MilOps, D1, stop reasons, PPO losses)."""
    with _leaderboard_lock(path):
        data = load_leaderboard(path, strict=path.exists())
        hist = data.setdefault("rl_step_history", [])
        now_ts = time.time()
        rec = {
            "step": len(hist) + 1,
            "iter": int(round_num),
            "total_games": int(total_games),
            "label": f"S{len(hist) + 1}",
            "games_label": f"{int(total_games):,}g",
            "games": int(games),
            "avg_turn": round(float(avg_turn), 2),
            "avg_space_us": round(float(avg_space_us), 2),
            "avg_space_ussr": round(float(avg_space_ussr), 2),
            "avg_milops_loss_us": round(float(avg_milops_loss_us), 2),
            "avg_milops_loss_ussr": round(float(avg_milops_loss_ussr), 2),
            "stop_reasons": {k: int(v) for k, v in stop_reasons.items()},
            "roll_h_wr": round(float(roll_h_wr), 1) if roll_h_wr is not None else None,
            "roll_lg_wr": round(float(roll_lg_wr), 1) if roll_lg_wr is not None else None,
            "roll_us_wr": round(float(roll_us_wr), 1),
            "roll_ussr_wr": round(float(roll_ussr_wr), 1),
            "defcon1_pct": round(float(defcon1_pct), 1),
            "unforced_d1_pct": round(float(unforced_d1_pct), 1),
            "forced_d1_pct": round(float(forced_d1_pct), 1),
            "held_sc_pct": round(float(held_sc_pct), 1),
            "vf_loss": round(float(vf_loss), 4),
            "kl": round(float(kl), 4),
            "ent": round(float(ent), 4),
            "timestamp": now_ts,
        }
        hist.append(rec)
        if len(hist) > 1000:
            data["rl_step_history"] = hist[-1000:]
        save_leaderboard(data, path)

        csv_path = path.parent / "rl_step_metrics.csv"
        write_hdr = not csv_path.exists()
        sr_keys = (
            "VP_TRACK", "FINAL_SCORING", "DEFCON_FORCED", "DEFCON_UNFORCED",
            "WARGAMES", "EUROPE_CONTROL", "HELD_SCORING_CARD", "CUBAN_MISSILE_CRISIS",
        )
        with csv_path.open("a", encoding="utf-8", newline="") as cf:
            w = csv.writer(cf)
            if write_hdr:
                w.writerow([
                    "timestamp", "step", "iter", "total_games", "games", "avg_turn",
                    "avg_space_us", "avg_space_ussr", "avg_milops_loss_us", "avg_milops_loss_ussr",
                    "roll_h_wr", "roll_lg_wr", "roll_us_wr", "roll_ussr_wr",
                    "defcon1_pct", "unforced_d1_pct", "forced_d1_pct", "held_sc_pct",
                    "vf_loss", "kl", "ent", *sr_keys,
                ])
            w.writerow([
                int(now_ts), int(rec["step"]), int(round_num), int(total_games), int(games),
                round(float(avg_turn), 2), round(float(avg_space_us), 2), round(float(avg_space_ussr), 2),
                round(float(avg_milops_loss_us), 2), round(float(avg_milops_loss_ussr), 2),
                "" if roll_h_wr is None else round(float(roll_h_wr), 1),
                "" if roll_lg_wr is None else round(float(roll_lg_wr), 1),
                round(float(roll_us_wr), 1), round(float(roll_ussr_wr), 1),
                round(float(defcon1_pct), 1), round(float(unforced_d1_pct), 1),
                round(float(forced_d1_pct), 1), round(float(held_sc_pct), 1),
                round(float(vf_loss), 4), round(float(kl), 4), round(float(ent), 4),
                *[int(stop_reasons.get(k, 0)) for k in sr_keys],
            ])


def register_checkpoint(
    ckpt_path: str,
    stage: str,
    round_num: int,
    vs_heur_wr: Optional[float] = None,
    vs_heur_us: Optional[float] = None,
    vs_heur_ussr: Optional[float] = None,
    vs_champ_wr: Optional[float] = None,
    defcon1_pct: Optional[float] = None,
    unforced_d1_pct: Optional[float] = None,
    trapped_d1_pct: Optional[float] = None,
    forced_d1_pct: Optional[float] = None,
    opp_d1_pct: Optional[float] = None,
    held_sc_pct: Optional[float] = None,
    avg_turn: Optional[float] = None,
    avg_space_us: Optional[float] = None,
    avg_space_ussr: Optional[float] = None,
    avg_milops_loss_us: Optional[float] = None,
    avg_milops_loss_ussr: Optional[float] = None,
    reasons: Optional[Dict[str, int]] = None,
    stop_reasons: Optional[Dict[str, int]] = None,
    win_reasons: Optional[Dict[str, int]] = None,
    loss_reasons: Optional[Dict[str, int]] = None,
    elo: Optional[float] = None,
    total_games: Optional[int] = None,
    eval_anchor: Optional[str] = None,
    source_key: Optional[str] = None,
    vs_styles_wr: Optional[float] = None,
    vs_style_map: Optional[Dict[str, float]] = None,
    style_stats: Optional[Dict[str, float]] = None,
    is_champion: bool = False,  # Retained for caller compatibility; global #1 computed strictly by Elo
    promoted: bool = False,
    record_history: bool = True,
    path: Path = DEFAULT_STORE_PATH,
) -> None:
    with _leaderboard_lock(path):
        base_dir = path.parent.parent
        data = load_leaderboard(path, strict=path.exists())
        norm_key = _normalize_key(ckpt_path, base_dir=base_dir)
        p = Path(norm_key) if Path(norm_key).is_absolute() else (base_dir / norm_key)
        size_mb = round(p.stat().st_size / (1024 * 1024), 2) if p.exists() else 0.0

        prev = data["checkpoints"].get(norm_key, {})
        eff_games = total_games if total_games is not None else prev.get("total_games")
        eff_anchor = eval_anchor if eval_anchor is not None else prev.get("eval_anchor", HELDOUT_STYLE_BOT)
        eff_source = (
            _normalize_key(source_key, base_dir=base_dir)
            if source_key is not None
            else prev.get("source_key")
        )
        now_ts = time.time()
        file_mtime = p.stat().st_mtime if p.exists() else now_ts
        created_ts = file_mtime if ("champion" in p.name or not prev.get("created_at")) else prev["created_at"]
        is_ms = is_milestone_key(norm_key)
        entry = {
            "key": norm_key,
            "name": format_checkpoint_label(norm_key, stage=stage, total_games=eff_games),
            "file": p.name,
            "path": norm_key,
            "stage": stage,
            "round": round_num,
            "total_games": eff_games,
            "eval_anchor": eff_anchor,
            "source_key": eff_source,
            "vs_heur_wr": vs_heur_wr if vs_heur_wr is not None else prev.get("vs_heur_wr"),
            "vs_heldout_wr": (vs_heur_wr if (eff_anchor == HELDOUT_STYLE_BOT and vs_heur_wr is not None) else prev.get("vs_heldout_wr")),
            "vs_heldout_us": (vs_heur_us if (eff_anchor == HELDOUT_STYLE_BOT and vs_heur_us is not None) else prev.get("vs_heldout_us")),
            "vs_heldout_ussr": (vs_heur_ussr if (eff_anchor == HELDOUT_STYLE_BOT and vs_heur_ussr is not None) else prev.get("vs_heldout_ussr")),
            "vs_styles_wr": vs_styles_wr if vs_styles_wr is not None else prev.get("vs_styles_wr"),
            "vs_style_map": vs_style_map if vs_style_map is not None else prev.get("vs_style_map"),
            "style_stats": style_stats if style_stats is not None else prev.get("style_stats"),
            "vs_heur_us": vs_heur_us if vs_heur_us is not None else prev.get("vs_heur_us"),
            "vs_heur_ussr": vs_heur_ussr if vs_heur_ussr is not None else prev.get("vs_heur_ussr"),
            "vs_champ_wr": vs_champ_wr if vs_champ_wr is not None else prev.get("vs_champ_wr"),
            "defcon1_pct": defcon1_pct if defcon1_pct is not None else prev.get("defcon1_pct"),
            "unforced_d1_pct": unforced_d1_pct if unforced_d1_pct is not None else prev.get("unforced_d1_pct"),
            "trapped_d1_pct": trapped_d1_pct if trapped_d1_pct is not None else prev.get("trapped_d1_pct"),
            "forced_d1_pct": forced_d1_pct if forced_d1_pct is not None else prev.get("forced_d1_pct"),
            "opp_d1_pct": opp_d1_pct if opp_d1_pct is not None else prev.get("opp_d1_pct"),
            "held_sc_pct": held_sc_pct if held_sc_pct is not None else prev.get("held_sc_pct"),
            "avg_turn": avg_turn if avg_turn is not None else prev.get("avg_turn"),
            "avg_space_us": avg_space_us if avg_space_us is not None else prev.get("avg_space_us"),
            "avg_space_ussr": avg_space_ussr if avg_space_ussr is not None else prev.get("avg_space_ussr"),
            "avg_milops_loss_us": avg_milops_loss_us if avg_milops_loss_us is not None else prev.get("avg_milops_loss_us"),
            "avg_milops_loss_ussr": avg_milops_loss_ussr if avg_milops_loss_ussr is not None else prev.get("avg_milops_loss_ussr"),
            "reasons": reasons if reasons is not None else prev.get("reasons"),
            "stop_reasons": stop_reasons if stop_reasons is not None else prev.get("stop_reasons"),
            "win_reasons": win_reasons if win_reasons is not None else prev.get("win_reasons"),
            "loss_reasons": loss_reasons if loss_reasons is not None else prev.get("loss_reasons"),
            "elo": elo if elo is not None else prev.get("elo"),
            "elo_se": prev.get("elo_se"),
            "eval_games": prev.get("eval_games"),
            "is_champion": False,
            "promoted": promoted or prev.get("promoted", False),
            "status": ("MILESTONE" if is_ms else "ACTIVE") if p.exists() else "PRUNED",
            "size_mb": size_mb,
            "created_at": created_ts,
            "updated_at": now_ts,
        }
        data["checkpoints"][norm_key] = entry
        if data.get("match_ledger"):
            _recompute_global_elos_locked(data, base_dir=base_dir)
        else:
            _sync_global_champion(data, root_dir=base_dir)
        eff_elo = data["checkpoints"][norm_key].get("elo")

        if record_history and (vs_heur_wr is not None or elo is not None):
            lbl = f"{total_games:,}g" if total_games is not None else f"{stage} R{round_num}"
            data["history"].append(
                {
                    "step": len(data["history"]) + 1,
                    "label": lbl,
                    "stage": stage,
                    "checkpoint": p.name,
                    "total_games": total_games,
                    "eval_anchor": eff_anchor,
                    "elo": round(eff_elo, 1) if eff_elo is not None else (round(elo, 1) if elo is not None else None),
                    "vs_heur_wr": round(vs_heur_wr, 1) if vs_heur_wr is not None else None,
                    "vs_heldout_wr": round(vs_heur_wr, 1) if (eff_anchor == HELDOUT_STYLE_BOT and vs_heur_wr is not None) else None,
                    "vs_styles_wr": round(vs_styles_wr, 1) if vs_styles_wr is not None else None,
                    "vs_heur_us": round(vs_heur_us, 1) if vs_heur_us is not None else None,
                    "vs_heur_ussr": round(vs_heur_ussr, 1) if vs_heur_ussr is not None else None,
                    "vs_champ_wr": round(vs_champ_wr, 1) if vs_champ_wr is not None else None,
                    "defcon1_pct": round(defcon1_pct, 1) if defcon1_pct is not None else None,
                    "unforced_d1_pct": round(unforced_d1_pct, 1) if unforced_d1_pct is not None else None,
                    "forced_d1_pct": round(forced_d1_pct, 1) if forced_d1_pct is not None else None,
                    "opp_d1_pct": round(opp_d1_pct, 1) if opp_d1_pct is not None else None,
                    "held_sc_pct": round(held_sc_pct, 1) if held_sc_pct is not None else None,
                    "avg_turn": round(avg_turn, 2) if avg_turn is not None else None,
                    "avg_space_us": round(avg_space_us, 2) if avg_space_us is not None else None,
                    "avg_space_ussr": round(avg_space_ussr, 2) if avg_space_ussr is not None else None,
                    "avg_milops_loss_us": round(avg_milops_loss_us, 2) if avg_milops_loss_us is not None else None,
                    "avg_milops_loss_ussr": round(avg_milops_loss_ussr, 2) if avg_milops_loss_ussr is not None else None,
                    "reasons": reasons,
                    "stop_reasons": stop_reasons,
                    "promoted": promoted,
                    "timestamp": time.time(),
                }
            )
            if elo is not None:
                csv_path = path.parent / "elo_history.csv"
                write_hdr = not csv_path.exists()
                with csv_path.open("a", encoding="utf-8", newline="") as cf:
                    w = csv.writer(cf)
                    if write_hdr:
                        w.writerow([
                            "timestamp", "total_games", "stage", "round", "checkpoint", "elo",
                            "vs_heur_wr", "vs_heur_us", "vs_heur_ussr", "vs_champ_wr",
                            "defcon1_pct", "held_sc_pct", "avg_turn", "promoted",
                        ])
                    w.writerow([
                        int(time.time()),
                        "" if total_games is None else total_games,
                        stage,
                        round_num,
                        p.name,
                        round(elo, 1),
                        "" if vs_heur_wr is None else round(vs_heur_wr, 1),
                        "" if vs_heur_us is None else round(vs_heur_us, 1),
                        "" if vs_heur_ussr is None else round(vs_heur_ussr, 1),
                        "" if vs_champ_wr is None else round(vs_champ_wr, 1),
                        "" if defcon1_pct is None else round(defcon1_pct, 1),
                        "" if held_sc_pct is None else round(held_sc_pct, 1),
                        "" if avg_turn is None else round(avg_turn, 2),
                        int(bool(promoted)),
                    ])

        save_leaderboard(data, path)


def record_tournament_results(
    ranked: List[str],
    elos: Dict[str, float],
    matrix: Dict[tuple, float],
    defcon_map: Dict[str, float],
    held_map: Dict[str, float],
    heur_us_map: Optional[Dict[str, float]] = None,
    heur_ussr_map: Optional[Dict[str, float]] = None,
    heur_v2_us_map: Optional[Dict[str, float]] = None,
    heur_v2_ussr_map: Optional[Dict[str, float]] = None,
    heldout_us_map: Optional[Dict[str, float]] = None,
    heldout_ussr_map: Optional[Dict[str, float]] = None,
    games_per_pair: int = 30,
    base_seed: int = 200000,
    path: Path = DEFAULT_STORE_PATH,
) -> None:
    with _leaderboard_lock(path):
        base_dir = path.parent.parent
        data = load_leaderboard(path, strict=path.exists())
        norm_ranked = [_normalize_key(r, base_dir=base_dir) for r in ranked]
        norm_elos = {_normalize_key(k, base_dir=base_dir): round(float(v), 1) for k, v in elos.items()}
        norm_mat = {
            f"{_normalize_key(a, base_dir=base_dir)}||{_normalize_key(b, base_dir=base_dir)}": round(float(v), 1)
            for (a, b), v in matrix.items()
        }
        norm_d1 = {_normalize_key(k, base_dir=base_dir): float(v) for k, v in defcon_map.items()}
        norm_hs = {_normalize_key(k, base_dir=base_dir): float(v) for k, v in held_map.items()}
        norm_us = {_normalize_key(k, base_dir=base_dir): round(float(v), 1) for k, v in (heur_us_map or {}).items()}
        norm_ussr = {_normalize_key(k, base_dir=base_dir): round(float(v), 1) for k, v in (heur_ussr_map or {}).items()}
        norm_v2_us = {_normalize_key(k, base_dir=base_dir): round(float(v), 1) for k, v in (heur_v2_us_map or {}).items()}
        norm_v2_ussr = {_normalize_key(k, base_dir=base_dir): round(float(v), 1) for k, v in (heur_v2_ussr_map or {}).items()}
        norm_ho_us = {_normalize_key(k, base_dir=base_dir): round(float(v), 1) for k, v in (heldout_us_map or {}).items()}
        norm_ho_ussr = {_normalize_key(k, base_dir=base_dir): round(float(v), 1) for k, v in (heldout_ussr_map or {}).items()}

        # Map mutable `rl_*_champion.pt` to its immutable `source_key` in match_ledger so weights never collide!
        def _ledger_id(nk: str) -> str:
            ent = data.get("checkpoints", {}).get(nk, {})
            if "champion" in Path(nk).name:
                if ent.get("source_key"):
                    return str(ent["source_key"])
                tg = ent.get("total_games")
                if tg is not None:
                    return f"champ@{int(tg)}g"
            return nk

        for k in norm_ranked:
            heur_wr = 50.0 if k == "heuristic" else norm_mat.get(f"{k}||heuristic")
            heur_v2_wr = 50.0 if k == "heuristic_v2" else norm_mat.get(f"{k}||heuristic_v2")
            ho_wr = 50.0 if k == HELDOUT_STYLE_BOT else norm_mat.get(f"{k}||{HELDOUT_STYLE_BOT}")
            is_baseline = k in BASELINES
            is_ms = is_milestone_key(k)
            p = Path(k) if Path(k).is_absolute() else (base_dir / k)
            prev = data["checkpoints"].get(k, {})
            src_k = prev.get("source_key")
            if "champion" in Path(k).name and not src_k and prev.get("total_games") is not None:
                src_k = f"champ@{int(prev['total_games'])}g"
            b_stage = "Held-Out Eval" if k == HELDOUT_STYLE_BOT else ("Train Style" if k in TRAIN_STYLE_BOTS else "Baseline")
            data["checkpoints"][k] = {
                **prev,
                "key": k,
                "name": format_checkpoint_label(
                    k,
                    stage=b_stage if is_baseline else ("Hall-of-Fame Milestone" if is_ms else prev.get("stage", "Tournament")),
                    total_games=prev.get("total_games"),
                ),
                "file": k if is_baseline else p.name,
                "path": k,
                "stage": b_stage if is_baseline else ("Hall-of-Fame Milestone" if is_ms else prev.get("stage", "Tournament")),
                "round": prev.get("round", 0),
                "source_key": src_k,
                "elo": norm_elos.get(k),
                "eval_anchor": HELDOUT_STYLE_BOT if ho_wr is not None else ("heuristic" if heur_wr is not None else prev.get("eval_anchor", HELDOUT_STYLE_BOT)),
                "vs_heur_wr": round(float(ho_wr), 1) if (ho_wr is not None and k != HELDOUT_STYLE_BOT) else (round(float(heur_wr), 1) if heur_wr is not None else prev.get("vs_heur_wr")),
                "vs_heldout_wr": round(float(ho_wr), 1) if ho_wr is not None else prev.get("vs_heldout_wr"),
                "vs_heldout_us": norm_ho_us.get(k, prev.get("vs_heldout_us")),
                "vs_heldout_ussr": norm_ho_ussr.get(k, prev.get("vs_heldout_ussr")),
                "vs_heur_v1_wr": round(float(heur_wr), 1) if heur_wr is not None else prev.get("vs_heur_v1_wr"),
                "vs_heur_v2_wr": round(float(heur_v2_wr), 1) if heur_v2_wr is not None else prev.get("vs_heur_v2_wr"),
                "vs_heur_us": norm_ho_us.get(k, norm_v2_us.get(k, norm_us.get(k, prev.get("vs_heur_us")))),
                "vs_heur_ussr": norm_ho_ussr.get(k, norm_v2_ussr.get(k, norm_ussr.get(k, prev.get("vs_heur_ussr")))),
                "vs_v1_us": norm_us.get(k, prev.get("vs_v1_us")),
                "vs_v1_ussr": norm_ussr.get(k, prev.get("vs_v1_ussr")),
                "vs_v2_us": norm_v2_us.get(k, prev.get("vs_v2_us")),
                "vs_v2_ussr": norm_v2_ussr.get(k, prev.get("vs_v2_ussr")),
                "defcon1_pct": round(float(norm_d1.get(k, prev.get("defcon1_pct", 0.0))), 1),
                "held_sc_pct": round(float(norm_hs.get(k, prev.get("held_sc_pct", 0.0))), 1),
                "is_champion": False,
                "status": baseline_status(k) if is_baseline else (("MILESTONE" if is_ms else "ACTIVE") if p.exists() else "PRUNED"),
                "size_mb": 0.0 if is_baseline else (round(p.stat().st_size / (1024 * 1024), 2) if p.exists() else 0.0),
                "updated_at": time.time(),
            }

        # Persist every tournament matchup into match_ledger & solve Global Joint Bradley-Terry Elo!
        ledger = data.setdefault("match_ledger", {})
        now_ts = time.time()
        seen_pairs = set()
        for (raw_a, raw_b), wr_pct in matrix.items():
            na = _ledger_id(_normalize_key(raw_a, base_dir=base_dir))
            nb = _ledger_id(_normalize_key(raw_b, base_dir=base_dir))
            if na == nb:
                continue
            pair = (na, nb) if na < nb else (nb, na)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            w_first = (wr_pct / 100.0) * games_per_pair if na < nb else ((100.0 - wr_pct) / 100.0) * games_per_pair
            ledger[f"{pair[0]}||{pair[1]}||rr_{base_seed}"] = {
                "a": pair[0],
                "b": pair[1],
                "wins_a": round(float(w_first), 2),
                "games": int(games_per_pair),
                "updated_at": now_ts,
            }

        _recompute_global_elos_locked(data, base_dir=base_dir)
        save_leaderboard(data, path)


def freeze_milestone_checkpoint(
    src_ckpt: str,
    milestone_name: str,
    elo: Optional[float] = None,
    total_games: Optional[int] = None,
    extra_metrics: Optional[Dict[str, Any]] = None,
    path: Path = DEFAULT_STORE_PATH,
) -> str:
    """Permanently copy a Champion checkpoint into `checkpoints/milestones/` (never pruned)."""
    with _leaderboard_lock(path):
        base_dir = path.parent.parent
        src_p = Path(src_ckpt) if Path(src_ckpt).is_absolute() else (base_dir / src_ckpt)
        if not src_p.exists():
            raise FileNotFoundError(f"Source checkpoint not found: {src_p}")
        fname = milestone_name if milestone_name.endswith(".pt") else f"{milestone_name}.pt"
        ms_dir = path.parent / "milestones"
        ms_dir.mkdir(parents=True, exist_ok=True)
        dst_p = ms_dir / fname
        shutil.copy2(str(src_p), str(dst_p))

        data = load_leaderboard(path, strict=path.exists())
        src_key = _normalize_key(src_ckpt, base_dir=base_dir)
        src_entry = data.get("checkpoints", {}).get(src_key, {})
        merged = {**src_entry, **(extra_metrics or {})}
        dst_rel = _normalize_key(str(dst_p), base_dir=base_dir)
        ms_source_key = merged.get("source_key") or (src_key if "champion" not in Path(src_key).name else None)
        register_checkpoint(
            dst_rel,
            stage="Hall-of-Fame Milestone",
            round_num=int(merged.get("round") or 0),
            source_key=ms_source_key,
            vs_heur_wr=merged.get("vs_heur_wr"),
            vs_heur_us=merged.get("vs_heur_us"),
            vs_heur_ussr=merged.get("vs_heur_ussr"),
            vs_champ_wr=merged.get("vs_champ_wr"),
            defcon1_pct=merged.get("defcon1_pct"),
            unforced_d1_pct=merged.get("unforced_d1_pct"),
            trapped_d1_pct=merged.get("trapped_d1_pct"),
            forced_d1_pct=merged.get("forced_d1_pct"),
            opp_d1_pct=merged.get("opp_d1_pct"),
            held_sc_pct=merged.get("held_sc_pct"),
            avg_turn=merged.get("avg_turn"),
            avg_space_us=merged.get("avg_space_us"),
            avg_space_ussr=merged.get("avg_space_ussr"),
            avg_milops_loss_us=merged.get("avg_milops_loss_us"),
            avg_milops_loss_ussr=merged.get("avg_milops_loss_ussr"),
            reasons=merged.get("reasons"),
            stop_reasons=merged.get("stop_reasons"),
            win_reasons=merged.get("win_reasons"),
            loss_reasons=merged.get("loss_reasons"),
            elo=elo if elo is not None else merged.get("elo"),
            total_games=total_games if total_games is not None else merged.get("total_games"),
            eval_anchor=merged.get("eval_anchor"),
            promoted=False,
            record_history=False,
            path=path,
        )
        if merged.get("vs_heur_v2_wr") is not None:
            d2 = load_leaderboard(path, strict=path.exists())
            if dst_rel in d2.get("checkpoints", {}):
                d2["checkpoints"][dst_rel]["vs_heur_v2_wr"] = merged["vs_heur_v2_wr"]
                save_leaderboard(d2, path)
        return dst_rel


def cleanup_leaderboard(
    remove_unrated: bool = True,
    remove_pruned_rows: bool = True,
    path: Path = DEFAULT_STORE_PATH,
) -> int:
    """Clean stale/unrated/pruned clutter, refresh informative labels, and lock #1 WINNER to #1 Elo."""
    with _leaderboard_lock(path):
        base_dir = path.parent.parent
        data = load_leaderboard(path, strict=path.exists())
        removed = 0

        for k in list(data["checkpoints"].keys()):
            entry = data["checkpoints"][k]
            is_base = k in BASELINES or entry.get("status") in ("BASELINE", "HELDOUT", "TRAIN_STYLE")
            if is_base:
                entry["name"] = format_checkpoint_label(k, stage="Baseline")
                entry["file"] = k
                entry["status"] = baseline_status(k)
                continue

            p = Path(k) if Path(k).is_absolute() else (base_dir / k)
            if not p.exists():
                if remove_pruned_rows:
                    del data["checkpoints"][k]
                    removed += 1
                else:
                    entry["status"] = "PRUNED"
                    entry["size_mb"] = 0.0
                continue

            if remove_unrated and not is_milestone_key(k) and entry.get("elo") is None and entry.get("vs_heur_wr") is None:
                del data["checkpoints"][k]
                removed += 1
                continue

            entry["file"] = p.name
            entry["name"] = format_checkpoint_label(k, stage=entry.get("stage", ""), total_games=entry.get("total_games"))

        _sync_global_champion(data, root_dir=base_dir)
        save_leaderboard(data, path)
        return removed


def prune_loser_checkpoints(
    keep_top_k: int = 3,
    keep_recent: int = 4,
    clear_loser_elo_gap: float = 45.0,
    max_age_games: int = 28_000,
    min_vs_heur_wr: float = 35.0,
    ckpt_root: Optional[Path] = None,
    path: Path = DEFAULT_STORE_PATH,
) -> List[str]:
    """Delete legacy/loser .pt files while keeping Champion, Milestones, anchors, top-k best & most recent n snapshots."""
    with _leaderboard_lock(path):
        root = ckpt_root or path.parent
        base_dir = root.parent
        data = load_leaderboard(path, strict=path.exists())
        _sync_global_champion(data, root_dir=base_dir)
        champ_key = data.get("champion")
        champ_entry = data["checkpoints"].get(champ_key, {}) if champ_key else {}
        champ_elo = champ_entry.get("elo")
        champ_games = champ_entry.get("total_games")

        if root.exists():
            for pt in root.rglob("*.pt"):
                if pt.name.startswith("sft_") or pt.name.endswith("_latest.pt") or "exploiters" in pt.parts:
                    continue
                rel = _normalize_key(str(pt), base_dir=base_dir)
                if rel not in data["checkpoints"]:
                    # Only auto-register permanent Milestones or legacy temp artifacts — keep unrated league files off the LB until evaluated!
                    is_ms = is_milestone_key(rel)
                    is_leg = ("_cand_" in pt.name)
                    if not (is_ms or is_leg):
                        continue
                    data["checkpoints"][rel] = {
                        "key": rel,
                        "name": format_checkpoint_label(rel),
                        "file": pt.name,
                        "path": rel,
                        "stage": "Hall-of-Fame Milestone" if is_ms else "legacy",
                        "round": 0,
                        "vs_heur_wr": None,
                        "elo": None,
                        "is_champion": rel == champ_key,
                        "promoted": False,
                        "status": "CHAMPION" if rel == champ_key else ("MILESTONE" if is_ms else "ACTIVE"),
                        "size_mb": round(pt.stat().st_size / (1024 * 1024), 2),
                        "created_at": pt.stat().st_mtime,
                        "updated_at": pt.stat().st_mtime,
                    }

        healthy = []
        to_prune = []
        for k in list(data["checkpoints"].keys()):
            entry = data["checkpoints"][k]
            if k in BASELINES or entry.get("status") in ("BASELINE", "HELDOUT", "TRAIN_STYLE"):
                continue
            p = Path(k) if Path(k).is_absolute() else (base_dir / k)
            if not p.exists():
                del data["checkpoints"][k]
                continue
            if k == champ_key or entry.get("is_champion") or p.name in PROTECTED_NAMES or is_milestone_key(k):
                continue

            score = _ranking_score(entry)
            ts = float(entry.get("created_at") or entry.get("updated_at") or p.stat().st_mtime)
            elo = entry.get("elo")
            wr = entry.get("vs_heur_wr")
            eff_min_wr = (
                (min_vs_heur_wr - 25.0)
                if entry.get("eval_anchor") == HELDOUT_STYLE_BOT
                else ((min_vs_heur_wr - 15.0) if entry.get("eval_anchor") == "heuristic_v2" else min_vs_heur_wr)
            )

            is_legacy = ("_cand_" in p.name)
            t_games = entry.get("total_games")
            is_too_old = (
                max_age_games > 0
                and champ_games is not None
                and t_games is not None
                and int(t_games) > 0
                and int(t_games) < int(champ_games) - int(max_age_games)
            )
            is_clear_loser = (
                (elo is not None and champ_elo is not None and float(elo) < float(champ_elo) - clear_loser_elo_gap)
                or (wr is not None and float(wr) < eff_min_wr)
            )
            if is_legacy or is_too_old or is_clear_loser:
                to_prune.append((k, p))
            else:
                healthy.append((score, ts, k, p))

        # Keep union of: top-k highest-Elo, most recent `keep_recent`, #1 per-style specialist (within 30 Elo),
        # AND up to 2 behaviorally diverse strong winners (within 30 Elo)!
        by_score = sorted(healthy, key=lambda x: (x[0], x[1]), reverse=True)
        by_recent = sorted(healthy, key=lambda x: x[1], reverse=True)
        keep_keys = {x[2] for x in by_score[:keep_top_k]} | {x[2] for x in by_recent[:keep_recent]}
        for sb in TRAIN_STYLE_BOTS:
            best_sb = None
            for score, ts, k, _ in healthy:
                ent = data["checkpoints"].get(k) or {}
                s_wr = (ent.get("vs_style_map") or {}).get(sb)
                if s_wr is None:
                    continue
                if champ_elo is not None and ent.get("elo") is not None and float(ent["elo"]) < float(champ_elo) - 30.0:
                    continue
                cand = (float(s_wr), score, ts, k)
                if best_sb is None or cand > best_sb:
                    best_sb = cand
            if best_sb is not None:
                keep_keys.add(best_sb[3])
        div_cands = []
        for score, _, k, _ in healthy:
            ent = data["checkpoints"].get(k) or {}
            e_val = ent.get("elo")
            if champ_elo is not None and e_val is not None and float(e_val) < float(champ_elo) - 30.0:
                continue
            div_cands.append((k, ent, float(e_val) if e_val is not None else score))
        for dk in select_diverse_winners(div_cands, [champ_entry] if champ_entry else [], max_extra=2):
            keep_keys.add(dk)
        for _, _, k, p in healthy:
            if k not in keep_keys:
                to_prune.append((k, p))

        pruned_names: List[str] = []
        for k, p in to_prune:
            try:
                p.unlink()
                data["checkpoints"].pop(k, None)
                pruned_names.append(k)
            except OSError:
                pass

        if pruned_names:
            data["prune_log"].append(
                {
                    "timestamp": time.time(),
                    "pruned": pruned_names,
                    "kept_top_k": keep_top_k,
                    "kept_recent": keep_recent,
                }
            )
            data["prune_log"] = data["prune_log"][-20:]

        if _prune_stale_ledger_locked(data) > 0 or pruned_names:
            _recompute_global_elos_locked(data, base_dir=base_dir)
        _sync_global_champion(data, root_dir=base_dir)
        save_leaderboard(data, path)
        return pruned_names
