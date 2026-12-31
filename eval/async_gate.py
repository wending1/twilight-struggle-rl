"""Asynchronous CPU Arena Gate Worker — Pure RL-vs-RL Elo evaluation without stalling the GPU!

Spawned non-blocking by `training/ppo.py` (with `CUDA_VISIBLE_DEVICES=""` and BELOW_NORMAL priority)
every `eval_every` iterations. Runs:
  1/3: 40g mirror H2H vs Reigning Champion (primary RL gameplay telemetry + Elo)
  2/3: 20g each vs up to 2 Top RL Peers (builds dense Pure RL-vs-RL Elo graph & H2H matrix)
  3/3: Lightweight 16g regression sanity check vs sunsetted Held-Out GM (NEVER enters Elo/leaderboard!)
Updates the immutable Pure-RL `match_ledger`, re-solves Global Joint Bradley-Terry Elo, atomically
promotes `rl_*_champion.pt`, records Champion-vs-Prev-Champion traces, and prunes beyond Top 8.
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from eval.arena import LoadedAgent, run_arena
from eval.elo import estimate_anchor_elo
from eval.replay import play_and_format_match
from model.heuristics import HELDOUT_STYLE_BOT
from model.hf_policy import TwilightStruggleLLMPolicy
from training.leaderboard import (
    _normalize_key,
    get_global_elo_map,
    load_leaderboard,
    prune_loser_checkpoints,
    record_drift_gate_outcome,
    record_match_results,
    register_checkpoint,
)


def _atomic_copy(src: Path, dst: Path) -> None:
    """Atomically replace `dst` with a copy of `src` so concurrent GPU loaders never read partial files."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dst.parent), prefix=".champ_", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as out_f, src.open("rb") as in_f:
            while True:
                buf = in_f.read(4 * 1024 * 1024)
                if not buf:
                    break
                out_f.write(buf)
            out_f.flush()
        for attempt in range(12):
            try:
                os.replace(tmp_name, str(dst))
                return
            except PermissionError:
                if attempt == 11:
                    raise
                time.sleep(0.05)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _pin_gate_to_ecores() -> None:
    """On hybrid 24C/32T Intel CPUs (e.g. i9-14900K: CPUs 0..15 = 8 P-cores, 16..31 = 16 E-cores),
    pin the background CPU gate strictly to dedicated physical E-cores 20..31 (`0xFFF00000`) so it
    gets 12 preemption-free cores with zero P-core interference against GPU rollout workers.
    """
    if os.name != "nt" or (os.cpu_count() or 0) < 32:
        return
    try:
        import ctypes

        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.SetProcessAffinityMask.restype = ctypes.c_int
        k32.SetProcessAffinityMask(k32.GetCurrentProcess(), ctypes.c_size_t(0xFFF00000))
    except Exception:
        pass


def _gate_ckpt_kwargs(
    ev_c: Dict[str, Any],
    ev_gm: Optional[Dict[str, Any]],
    gm_games: int,
    vs_peer_wr: Optional[float],
) -> Dict[str, Any]:
    """Extract Pure-RL gameplay telemetry from Champion H2H (`ev_c`) + standalone GM sanity regression number."""
    return {
        "vs_champ_wr": ev_c["a_win_rate"],
        "vs_champ_us": ev_c["a_win_rate_us"],
        "vs_champ_ussr": ev_c["a_win_rate_ussr"],
        "vs_peer_wr": vs_peer_wr,
        "gm_regression_wr": ev_gm["a_win_rate"] if ev_gm is not None else None,
        "gm_regression_us": ev_gm["a_win_rate_us"] if ev_gm is not None else None,
        "gm_regression_ussr": ev_gm["a_win_rate_ussr"] if ev_gm is not None else None,
        "gm_regression_games": gm_games if ev_gm is not None else None,
        "defcon1_pct": ev_c["a_defcon_suicide_pct"],
        "unforced_d1_pct": ev_c["a_unforced_d1_pct"],
        "trapped_d1_pct": ev_c["a_trapped_d1_pct"],
        "forced_d1_pct": ev_c["forced_opp_d1_pct"],
        "opp_d1_pct": ev_c["opp_d1_pct"],
        "held_sc_pct": ev_c["a_held_scoring_pct"],
        "avg_turn": ev_c["avg_turn"],
        "avg_space_us": ev_c["avg_space_us"],
        "avg_space_ussr": ev_c["avg_space_ussr"],
        "avg_milops_loss_us": ev_c["avg_milops_loss_us"],
        "avg_milops_loss_ussr": ev_c["avg_milops_loss_ussr"],
        "reasons": ev_c["reasons"],
        "stop_reasons": ev_c["stop_reasons"],
        "win_reasons": ev_c["a_win_reasons"],
        "loss_reasons": ev_c["a_loss_reasons"],
        "style_stats": ev_c.get("a_style_stats"),
    }


def run_cpu_gate(
    snap_path: str,
    champ_path: str,
    eval_anchor: str = HELDOUT_STYLE_BOT,
    eval_pairs: int = 20,
    style_pairs: int = 0,
    batch_size: int = 40,
    iteration: int = 0,
    cum_games: int = 0,
    stage_label: str = "League PPO (102M)",
    milestone_elo_step: float = 20.0,
    milestone_min_games: int = 8_000,
    cpu_threads: int = 0,
    skip_prune: bool = False,
    skip_replays: bool = False,
    lb_path: Optional[Path] = None,
) -> dict:
    del style_pairs, milestone_elo_step, milestone_min_games  # Retained for caller CLI compatibility
    t0 = time.time()
    n_cpu = os.cpu_count() or 8
    if cpu_threads <= 0:
        _pin_gate_to_ecores()
    threads = cpu_threads if cpu_threads > 0 else (12 if n_cpu >= 32 else max(2, min(12, n_cpu // 3)))
    torch.set_num_threads(threads)
    device = torch.device("cpu")
    lb_kw = {"path": lb_path} if lb_path is not None else {}

    snap_p = Path(snap_path)
    champ_p = Path(champ_path)
    if not snap_p.exists():
        raise FileNotFoundError(f"Snapshot missing for async gate: {snap_p}")

    snap_norm = _normalize_key(str(snap_p))
    champ_norm = _normalize_key(str(champ_p))
    lb_cur = load_leaderboard(**lb_kw)
    ckpts_cur = lb_cur.get("checkpoints") or {}
    g_elos = get_global_elo_map(**lb_kw)
    champ_ent = ckpts_cur.get(champ_norm) or {}
    champ_source_key = champ_ent.get("source_key") or f"champ@{int(champ_ent.get('total_games') or 0)}g"
    best_elo = float(g_elos.get(champ_source_key, champ_ent.get("elo") or 1500.0))

    print(
        f"[Async CPU Gate] Start Iter {iteration} ({cum_games:,}g) | Pure-RL Mode | snap={snap_p.name} | "
        f"threads={threads}/{n_cpu} | champ={champ_source_key}@{best_elo:.0f}",
        flush=True,
    )

    cand_model, _ = TwilightStruggleLLMPolicy.load_checkpoint(str(snap_p), device=device)
    cand_model.eval()
    champ_model, _ = TwilightStruggleLLMPolicy.load_checkpoint(str(champ_p), device=device)
    champ_model.eval()

    eval_cache: Dict[str, LoadedAgent] = {
        "__cand__": LoadedAgent("__cand__", device=device, model=cand_model),
        "__champ__": LoadedAgent("__champ__", device=device, model=champ_model),
    }

    # Stage 1/3: Primary 40g mirror H2H vs Reigning Champion (Pure-RL Elo + full gameplay telemetry)
    t_a = time.time()
    champ_pairs = 20 if eval_pairs >= 16 else max(1, eval_pairs)
    c_seed = 92000 + (cum_games % 50000)
    ev_c = run_arena(
        "__cand__", "__champ__", pairs=champ_pairs, greedy=False, temperature=1.0,
        base_seed=c_seed, batch_size=min(40, max(batch_size, champ_pairs * 2)), loaded_cache=eval_cache, quiet=True,
    )
    print(
        f"  [Async CPU Gate 1/3] vs champ ({champ_pairs*2}g, T=1.0) = {ev_c['a_win_rate']:.1f}% "
        f"(US {ev_c['a_win_rate_us']:.0f}%/SU {ev_c['a_win_rate_ussr']:.0f}%, "
        f"unforcedD1={ev_c['a_unforced_d1_pct']:.0f}%, trap={ev_c['forced_opp_d1_pct']:.0f}%) [{time.time()-t_a:.0f}s]",
        flush=True,
    )

    anchor_obs = [(best_elo, ev_c["a_win_rate"], champ_pairs * 2)]
    gate_matches = [
        {
            "a": snap_norm,
            "b": champ_source_key,
            "wins_a": (ev_c["a_win_rate"] / 100.0) * (champ_pairs * 2),
            "games": champ_pairs * 2,
            "match_id": f"gate_{cum_games}_c_{c_seed}",
        },
    ]

    # Stage 2/3: Direct H2H vs up to 2 strongest distinct RL Peers (dense Pure RL-vs-RL Elo graph!)
    peer_str_parts: List[str] = []
    peer_wrs: List[float] = []
    seen_bt = {champ_source_key, snap_norm}
    peer_cands = []
    for k_p, ent_p in ckpts_cur.items():
        if ent_p.get("status") in ("PRUNED", "BASELINE", "HELDOUT", "TRAIN_STYLE"):
            continue
        bt_p = str(ent_p.get("source_key") or k_p)
        if bt_p in seen_bt or k_p in (champ_norm, snap_norm):
            continue
        p_path = Path(k_p) if Path(k_p).is_absolute() else (champ_p.parent.parent / k_p)
        if not p_path.exists():
            continue
        seen_bt.add(bt_p)
        p_elo = float(g_elos.get(bt_p, g_elos.get(k_p, ent_p.get("elo") or 0.0)))
        peer_cands.append((p_elo, int(ent_p.get("total_games") or 0), p_path, bt_p))
    peer_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
    max_peers = 2 if eval_pairs >= 16 else 1
    peer_pairs = 10 if eval_pairs >= 16 else max(1, eval_pairs)  # 20g each vs Top 2 RL Peers
    for p_idx, (peer_elo, _, peer_path, peer_bt) in enumerate(peer_cands[:max_peers]):
        t_a = time.time()
        p_seed = 93000 + p_idx * 500 + (cum_games % 50000)
        peer_model, _ = TwilightStruggleLLMPolicy.load_checkpoint(str(peer_path), device=device)
        peer_model.eval()
        eval_cache["__peer__"] = LoadedAgent("__peer__", device=device, model=peer_model)
        ev_p = run_arena(
            "__cand__", "__peer__", pairs=peer_pairs, greedy=False, temperature=1.0,
            base_seed=p_seed, batch_size=min(batch_size, peer_pairs * 2), loaded_cache=eval_cache, quiet=True,
        )
        print(
            f"  [Async CPU Gate 2/3.{p_idx+1}] vs peer {peer_path.stem} ({peer_pairs*2}g) = "
            f"{ev_p['a_win_rate']:.1f}% [{time.time()-t_a:.0f}s]",
            flush=True,
        )
        anchor_obs.append((peer_elo, ev_p["a_win_rate"], peer_pairs * 2))
        gate_matches.append({
            "a": snap_norm,
            "b": peer_bt,
            "wins_a": (ev_p["a_win_rate"] / 100.0) * (peer_pairs * 2),
            "games": peer_pairs * 2,
            "match_id": f"gate_{cum_games}_p{p_idx}_{p_seed}",
        })
        peer_wrs.append(float(ev_p["a_win_rate"]))
        peer_str_parts.append(f"vs_{peer_path.stem}={ev_p['a_win_rate']:.1f}%")
        del eval_cache["__peer__"]
        del peer_model
    vs_peer_wr = round(sum(peer_wrs) / len(peer_wrs), 1) if peer_wrs else None

    # Stage 3/3: Lightweight GM Regression Sanity Check ONLY (sunsetted from Elo & leaderboard!)
    ev_gm: Optional[Dict[str, Any]] = None
    gm_pairs = 8 if eval_pairs >= 16 else max(1, min(4, eval_pairs))  # 16g quick sanity check
    gm_games = gm_pairs * 2
    if eval_anchor == HELDOUT_STYLE_BOT:
        t_a = time.time()
        eval_cache[HELDOUT_STYLE_BOT] = LoadedAgent(HELDOUT_STYLE_BOT, device=device)
        ev_gm = run_arena(
            "__cand__", HELDOUT_STYLE_BOT, pairs=gm_pairs, greedy=False, temperature=1.0,
            base_seed=91000, batch_size=min(batch_size, gm_games), loaded_cache=eval_cache, quiet=True,
        )
        warn_tag = " [REGRESSION WARN <70%!]" if ev_gm["a_win_rate"] < 70.0 else ""
        print(
            f"  [Async CPU Gate 3/3] GM Regression Sanity ({gm_games}g, NOT in Elo) = {ev_gm['a_win_rate']:.1f}% "
            f"(US {ev_gm['a_win_rate_us']:.0f}%/SU {ev_gm['a_win_rate_ussr']:.0f}%){warn_tag} [{time.time()-t_a:.0f}s]",
            flush=True,
        )

    global_elos = record_match_results(gate_matches, **lb_kw)
    if champ_source_key in global_elos:
        best_elo = float(global_elos[champ_source_key])
    lb_latest = load_leaderboard(**lb_kw)
    live_champ_ent = (lb_latest.get("checkpoints") or {}).get(_normalize_key(str(champ_p))) or {}
    live_champ_src = live_champ_ent.get("source_key") or champ_source_key
    if live_champ_src in global_elos:
        best_elo = max(best_elo, float(global_elos[live_champ_src]))
    elif live_champ_ent.get("elo") is not None:
        best_elo = max(best_elo, float(live_champ_ent["elo"]))
    live_elo = float(global_elos.get(snap_norm, estimate_anchor_elo(anchor_obs, init_elo=best_elo)))

    us_ok = (ev_c["a_win_rate_us"] >= 35.0) or (live_elo >= best_elo + 20.0)
    champ_ok = (ev_c["a_win_rate"] >= 52.5) or (live_elo >= best_elo + 20.0)
    promoted = (live_elo > best_elo + 5.0) and us_ok and champ_ok
    m_kw = _gate_ckpt_kwargs(ev_c, ev_gm, gm_games, vs_peer_wr)

    register_checkpoint(
        str(snap_p), stage=stage_label, round_num=iteration, **m_kw,
        elo=live_elo, total_games=cum_games, eval_anchor="pure_rl",
        promoted=promoted, record_history=True, **lb_kw,
    )

    dt = time.time() - t0
    peer_str = (" | " + " | ".join(peer_str_parts)) if peer_str_parts else ""
    gm_str = f" | gm_sanity={ev_gm['a_win_rate']:.1f}%" if ev_gm is not None else ""
    print(
        f"  >>> [ASYNC CPU GATE Iter {iteration} | {cum_games:,}g | {dt:.0f}s] Pure-RL Elo={live_elo:.0f} (best={best_elo:.0f}) | "
        f"vs_champ={ev_c['a_win_rate']:.1f}% (US {ev_c['a_win_rate_us']:.0f}%/USSR {ev_c['a_win_rate_ussr']:.0f}%, "
        f"turn={ev_c['avg_turn']:.1f}, milLost={ev_c['avg_milops_loss_us']:.1f}/{ev_c['avg_milops_loss_ussr']:.1f}, "
        f"selfD1={ev_c['a_defcon_suicide_pct']:.0f}% [unforced={ev_c['a_unforced_d1_pct']:.0f}%, trap={ev_c['forced_opp_d1_pct']:.0f}%], "
        f"hs={ev_c['a_held_scoring_pct']:.0f}%){peer_str}{gm_str}",
        flush=True,
    )

    if promoted:
        champ_existed = champ_p.exists()
        if not champ_existed:
            _atomic_copy(snap_p, champ_p)
        register_checkpoint(
            str(champ_p), stage=stage_label, round_num=iteration, **m_kw,
            elo=live_elo, total_games=cum_games, eval_anchor="pure_rl",
            source_key=snap_norm, promoted=True, record_history=False, **lb_kw,
        )
        if champ_existed:
            _atomic_copy(snap_p, champ_p)
        print(f"  *** [ASYNC CPU] NEW CHAMPION PROMOTED -> {champ_p} (Pure-RL Elo={live_elo:.0f}, vs_champ={ev_c['a_win_rate']:.1f}%) ***", flush=True)

        if not skip_replays:
            trace_lbl = f"{champ_p.stem} ({cum_games:,}g)"
            prev_lbl = f"prev_champ ({Path(champ_source_key).stem})"
            eval_cache[trace_lbl] = eval_cache["__cand__"]
            eval_cache[prev_lbl] = eval_cache["__champ__"]
            try:
                play_and_format_match(
                    trace_lbl, prev_lbl, seed=400 + iteration, greedy=False, temperature=1.0,
                    out_path=f"replays/inspect_{cum_games}g_elo{int(live_elo)}_us.md",
                    loaded_cache=eval_cache,
                )
                play_and_format_match(
                    prev_lbl, trace_lbl, seed=400 + iteration, greedy=False, temperature=1.0,
                    out_path=f"replays/inspect_{cum_games}g_elo{int(live_elo)}_ussr.md",
                    loaded_cache=eval_cache,
                )
            except Exception as exc:
                print(f"  [Async CPU Warn] Inspection trace skipped: {exc}", flush=True)

    if not skip_prune:
        prune_loser_checkpoints(keep_top_k=8, **lb_kw)

    # 2-Strike Severe-Drift Guard: requires BOTH >60 Elo collapse AND <42.5% H2H vs Champion on 2 consecutive gates
    severe_drift = (not promoted) and (live_elo < best_elo - 60.0) and (ev_c["a_win_rate"] < 42.5)
    drift_strikes, rollback_triggered = record_drift_gate_outcome(severe_drift=severe_drift, strike_limit=2, **lb_kw)
    if rollback_triggered:
        print(
            f"  *** [ASYNC CPU] 2-STRIKE SEVERE DRIFT ({live_elo:.0f} vs {best_elo:.0f}, H2H={ev_c['a_win_rate']:.1f}%) "
            f"-> REQUESTING LEARNER ROLLBACK TO CHAMPION ***",
            flush=True,
        )
    elif severe_drift:
        print(
            f"  [Async CPU Warn] Drift strike {drift_strikes}/2 ({live_elo:.0f} vs {best_elo:.0f}, H2H={ev_c['a_win_rate']:.1f}%)",
            flush=True,
        )

    return {
        "live_elo": live_elo,
        "promoted": promoted,
        "vs_anchor": ev_gm["a_win_rate"] if ev_gm is not None else ev_c["a_win_rate"],
        "vs_champ": ev_c["a_win_rate"],
        "vs_peer": vs_peer_wr,
        "rollback_triggered": rollback_triggered,
        "elapsed_s": round(dt, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Asynchronous CPU Arena Gate Worker")
    parser.add_argument("--snap", type=str, required=True)
    parser.add_argument("--champ", type=str, required=True)
    parser.add_argument("--eval-anchor", type=str, default=HELDOUT_STYLE_BOT, choices=["pure_rl", "heuristic", "heuristic_v2", HELDOUT_STYLE_BOT])
    parser.add_argument("--eval-pairs", type=int, default=20)
    parser.add_argument("--style-pairs", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--iter", type=int, default=0)
    parser.add_argument("--cum-games", type=int, default=0)
    parser.add_argument("--stage-label", type=str, default="League PPO (102M)")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--skip-prune", action="store_true")
    parser.add_argument("--skip-replays", action="store_true")
    args = parser.parse_args()
    run_cpu_gate(
        snap_path=args.snap,
        champ_path=args.champ,
        eval_anchor=args.eval_anchor,
        eval_pairs=args.eval_pairs,
        style_pairs=args.style_pairs,
        batch_size=args.batch_size,
        iteration=args.iter,
        cum_games=args.cum_games,
        stage_label=args.stage_label,
        cpu_threads=args.threads,
        skip_prune=args.skip_prune,
        skip_replays=args.skip_replays,
    )


if __name__ == "__main__":
    main()
