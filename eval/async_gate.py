"""Asynchronous CPU Arena Gate Worker — evaluates PPO snapshots in parallel without stalling the GPU!

Spawned non-blocking by `training/ppo.py` (with `CUDA_VISIBLE_DEVICES=""` and BELOW_NORMAL priority)
every `eval_every` iterations. Runs the full 3-anchor Arena Gate (`eval_anchor` + reigning Champion +
top permanent Milestone) on CPU, updates the immutable `match_ledger`, re-solves Global Joint
Bradley-Terry Elo, atomically promotes `rl_*_champion.pt` when a genuine `+8 Elo` gain is achieved,
freezes Hall-of-Fame milestones, records US/USSR inspection traces, and prunes loser checkpoints.
"""

from __future__ import annotations

import argparse
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Optional, Tuple

import torch

from eval.arena import LoadedAgent, run_arena
from eval.elo import HELDOUT_GM_ANCHOR_ELO, HEURISTIC_ANCHOR_ELO, estimate_anchor_elo
from eval.replay import play_and_format_match
from model.heuristics import HELDOUT_STYLE_BOT, TRAIN_STYLE_BOTS
from model.hf_policy import TwilightStruggleLLMPolicy
from training.leaderboard import (
    _normalize_key,
    freeze_milestone_checkpoint,
    get_global_elo_map,
    load_leaderboard,
    prune_loser_checkpoints,
    record_match_results,
    register_checkpoint,
)


def _snap_sort_key(p_str: str) -> int:
    m = re.search(r"_(\d+)g\.pt$", p_str)
    if m:
        return int(m.group(1))
    m2 = re.search(r"milestone_(\d+)k", p_str)
    return int(m2.group(1)) * 1000 if m2 else 0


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


def _get_top_milestone(
    milestones_dir: Path,
    fallback_elo: float,
    lb_path: Optional[Path] = None,
    exclude_source_key: Optional[str] = None,
) -> Tuple[Optional[str], float, int]:
    kw = {"path": lb_path} if lb_path is not None else {}
    lb_now = load_leaderboard(**kw)
    g_e = get_global_elo_map(**kw)
    t_e = (lb_now.get("tournament") or {}).get("elos") or {}
    c_map = lb_now.get("checkpoints") or {}
    best_ms: Tuple[Optional[str], float, int] = (None, 0.0, 0)
    if not milestones_dir.exists():
        return best_ms
    for mp in sorted(milestones_dir.glob("*.pt"), key=lambda x: _snap_sort_key(str(x))):
        rel = _normalize_key(str(mp))
        ent = c_map.get(rel) or next((v for k, v in c_map.items() if k.endswith("/" + mp.name)), {})
        ms_bt_key = ent.get("source_key") or rel
        if exclude_source_key and ms_bt_key == exclude_source_key:
            continue
        m_elo = float(g_e.get(ms_bt_key, g_e.get(rel, t_e.get(rel, ent.get("elo") or 0.0))))
        if m_elo <= 0.0:
            m_re = re.search(r"_elo(\d+)", mp.name)
            m_elo = float(m_re.group(1)) if m_re else fallback_elo
        m_g = int(ent.get("total_games") or _snap_sort_key(mp.name))
        if m_elo > best_ms[1] or (m_elo == best_ms[1] and m_g > best_ms[2]):
            best_ms = (rel, m_elo, m_g)
    return best_ms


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
        k32.SetProcessAffinityMask(k32.GetCurrentProcess(), ctypes.c_size_t(0xFFF00000))
    except Exception:
        pass


def run_cpu_gate(
    snap_path: str,
    champ_path: str,
    eval_anchor: str = HELDOUT_STYLE_BOT,
    eval_pairs: int = 20,
    style_pairs: int = 4,
    batch_size: int = 40,
    iteration: int = 0,
    cum_games: int = 0,
    stage_label: str = "League PPO (98M)",
    milestone_elo_step: float = 20.0,
    milestone_min_games: int = 8_000,
    cpu_threads: int = 0,
    skip_prune: bool = False,
    skip_replays: bool = False,
    lb_path: Optional[Path] = None,
) -> dict:
    t0 = time.time()
    n_cpu = os.cpu_count() or 8
    if cpu_threads <= 0:
        _pin_gate_to_ecores()
    # Use 12 dedicated E-core threads on 32T hybrid CPUs (or up to n_cpu // 3 otherwise)
    threads = cpu_threads if cpu_threads > 0 else (12 if n_cpu >= 32 else max(2, min(12, n_cpu // 3)))
    torch.set_num_threads(threads)
    device = torch.device("cpu")
    lb_kw = {"path": lb_path} if lb_path is not None else {}

    snap_p = Path(snap_path)
    champ_p = Path(champ_path)
    if not snap_p.exists():
        raise FileNotFoundError(f"Snapshot missing for async gate: {snap_p}")
    milestones_dir = champ_p.parent / "milestones"
    milestones_dir.mkdir(parents=True, exist_ok=True)

    snap_norm = _normalize_key(str(snap_p))
    champ_norm = _normalize_key(str(champ_p))
    lb_cur = load_leaderboard(**lb_kw)
    ckpts_cur = lb_cur.get("checkpoints") or {}
    g_elos = get_global_elo_map(**lb_kw)
    champ_ent = ckpts_cur.get(champ_norm) or {}
    champ_source_key = champ_ent.get("source_key") or f"champ@{int(champ_ent.get('total_games') or 0)}g"
    default_anchor_elo = HELDOUT_GM_ANCHOR_ELO if eval_anchor == HELDOUT_STYLE_BOT else ((HEURISTIC_ANCHOR_ELO + 120.0) if eval_anchor == "heuristic_v2" else HEURISTIC_ANCHOR_ELO)
    heur_anchor_elo = float(g_elos.get(eval_anchor, (ckpts_cur.get(eval_anchor) or {}).get("elo", default_anchor_elo)))
    best_elo = float(g_elos.get(champ_source_key, champ_ent.get("elo") or heur_anchor_elo))
    _raw_us = (
        champ_ent.get("vs_heldout_us")
        if eval_anchor == HELDOUT_STYLE_BOT
        else (champ_ent.get("vs_v2_us") if eval_anchor == "heuristic_v2" else champ_ent.get("vs_v1_us"))
    )
    if _raw_us is None:
        _raw_us = champ_ent.get("vs_heur_us")
    best_us_wr = float(_raw_us) if _raw_us is not None else 35.0
    anchor_tag = "heldout_gm" if eval_anchor == HELDOUT_STYLE_BOT else ("heur_v2" if eval_anchor == "heuristic_v2" else "heur")

    print(
        f"[Async CPU Gate] Start Iter {iteration} ({cum_games:,}g) | snap={snap_p.name} | "
        f"threads={threads}/{n_cpu} | anchor={eval_anchor}@{heur_anchor_elo:.0f} | champ={champ_source_key}@{best_elo:.0f}",
        flush=True,
    )

    cand_model, _ = TwilightStruggleLLMPolicy.load_checkpoint(str(snap_p), device=device)
    cand_model.eval()
    champ_model, _ = TwilightStruggleLLMPolicy.load_checkpoint(str(champ_p), device=device)
    champ_model.eval()

    eval_cache = {
        eval_anchor: LoadedAgent(eval_anchor, device=device),
        "__cand__": LoadedAgent("__cand__", device=device, model=cand_model),
        "__champ__": LoadedAgent("__champ__", device=device, model=champ_model),
    }
    for sb in TRAIN_STYLE_BOTS:
        eval_cache[sb] = LoadedAgent(sb, device=device)

    t_a = time.time()
    ev_h = run_arena(
        "__cand__", eval_anchor, pairs=eval_pairs, greedy=False, temperature=1.0,
        base_seed=91000, batch_size=batch_size, loaded_cache=eval_cache, quiet=True,
    )
    print(f"  [Async CPU Gate 1/4] vs {eval_anchor} ({eval_pairs*2}g, T=1.0) = {ev_h['a_win_rate']:.1f}% (US {ev_h['a_win_rate_us']:.0f}%/SU {ev_h['a_win_rate_ussr']:.0f}%, D1={ev_h['a_defcon_suicide_pct']:.0f}%) [{time.time()-t_a:.0f}s]", flush=True)
    t_a = time.time()
    champ_pairs = 20 if eval_pairs >= 16 else max(1, eval_pairs)  # 40g mirror H2H vs Champion (SE +-7.9%, matches 1/4!)
    c_seed = 92000 + (cum_games % 50000)
    ev_c = run_arena(
        "__cand__", "__champ__", pairs=champ_pairs, greedy=False, temperature=1.0,
        base_seed=c_seed, batch_size=min(40, max(batch_size, champ_pairs * 2)), loaded_cache=eval_cache, quiet=True,
    )
    print(f"  [Async CPU Gate 2/4] vs champ ({champ_pairs*2}g) = {ev_c['a_win_rate']:.1f}% [{time.time()-t_a:.0f}s]", flush=True)

    anchor_obs = [
        (heur_anchor_elo, ev_h["a_win_rate"], eval_pairs * 2),
        (best_elo, ev_c["a_win_rate"], champ_pairs * 2),
    ]
    gate_matches = [
        {
            "a": snap_norm,
            "b": eval_anchor,
            "wins_a": (ev_h["a_win_rate"] / 100.0) * (eval_pairs * 2),
            "games": eval_pairs * 2,
            "match_id": f"gate_{cum_games}_{eval_anchor}",
        },
        {
            "a": snap_norm,
            "b": champ_source_key,
            "wins_a": (ev_c["a_win_rate"] / 100.0) * (champ_pairs * 2),
            "games": champ_pairs * 2,
            "match_id": f"gate_{cum_games}_c_{c_seed}",
        },
    ]

    # Evaluate against all 4 Seen Training Styles (fast NN-vs-CPU!) to measure Held-Out vs Seen generalization gap!
    t_a = time.time()
    vs_style_map = {}
    if style_pairs > 0:
        for s_idx, sb in enumerate(TRAIN_STYLE_BOTS):
            ev_s = run_arena(
                "__cand__", sb, pairs=style_pairs, greedy=False, temperature=1.0,
                base_seed=94000 + s_idx * 500, batch_size=min(batch_size, style_pairs * 2),
                loaded_cache=eval_cache, quiet=True,
            )
            vs_style_map[sb] = round(ev_s["a_win_rate"], 1)
            sb_elo = float(g_elos.get(sb, heur_anchor_elo))
            anchor_obs.append((sb_elo, ev_s["a_win_rate"], style_pairs * 2))
            gate_matches.append({
                "a": snap_norm,
                "b": sb,
                "wins_a": (ev_s["a_win_rate"] / 100.0) * (style_pairs * 2),
                "games": style_pairs * 2,
                "match_id": f"gate_{cum_games}_{sb}",
            })
    vs_styles_wr = round(sum(vs_style_map.values()) / len(vs_style_map), 1) if vs_style_map else None
    if vs_styles_wr is not None:
        print(f"  [Async CPU Gate 3/4] vs {len(TRAIN_STYLE_BOTS)} train styles ({style_pairs * 2 * len(TRAIN_STYLE_BOTS)}g) = {vs_styles_wr:.1f}% {vs_style_map} [{time.time()-t_a:.0f}s]", flush=True)

    ms_path, ms_elo, ms_games = _get_top_milestone(
        milestones_dir, heur_anchor_elo, lb_path=lb_path, exclude_source_key=champ_source_key
    )
    ms_wr_str = ""
    if ms_path is not None and Path(ms_path).exists():
        t_a = time.time()
        ms_pairs = 10 if eval_pairs >= 16 else max(1, eval_pairs)  # 20g mirror H2H vs Top Hall-of-Fame Milestone!
        m_seed = 93000 + (cum_games % 50000)
        ms_model, _ = TwilightStruggleLLMPolicy.load_checkpoint(ms_path, device=device)
        ms_model.eval()
        eval_cache["__milestone__"] = LoadedAgent("__milestone__", device=device, model=ms_model)
        ev_m = run_arena(
            "__cand__", "__milestone__", pairs=ms_pairs, greedy=False, temperature=1.0,
            base_seed=m_seed, batch_size=min(batch_size, ms_pairs * 2), loaded_cache=eval_cache, quiet=True,
        )
        print(f"  [Async CPU Gate 4/4] vs {Path(ms_path).stem} ({ms_pairs*2}g) = {ev_m['a_win_rate']:.1f}% [{time.time()-t_a:.0f}s]", flush=True)
        ms_norm = _normalize_key(ms_path)
        ms_bt_key = (ckpts_cur.get(ms_norm) or {}).get("source_key") or ms_norm
        anchor_obs.append((ms_elo, ev_m["a_win_rate"], ms_pairs * 2))
        gate_matches.append({
            "a": snap_norm,
            "b": ms_bt_key,
            "wins_a": (ev_m["a_win_rate"] / 100.0) * (ms_pairs * 2),
            "games": ms_pairs * 2,
            "match_id": f"gate_{cum_games}_m_{m_seed}",
        })
        ms_wr_str = f" | vs_{Path(ms_path).stem}={ev_m['a_win_rate']:.1f}%"
        del eval_cache["__milestone__"]
        del ms_model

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

    us_ok = (ev_h["a_win_rate_us"] >= best_us_wr - 10.0) or (live_elo >= best_elo + 20.0)
    champ_ok = (ev_c["a_win_rate"] >= 52.5) or (live_elo >= best_elo + 20.0)
    promoted = (live_elo > best_elo + 8.0) and us_ok and champ_ok

    register_checkpoint(
        str(snap_p), stage=stage_label, round_num=iteration,
        vs_heur_wr=ev_h["a_win_rate"], vs_heur_us=ev_h["a_win_rate_us"], vs_heur_ussr=ev_h["a_win_rate_ussr"],
        vs_champ_wr=ev_c["a_win_rate"],
        defcon1_pct=ev_h["a_defcon_suicide_pct"],
        unforced_d1_pct=ev_h["a_unforced_d1_pct"],
        trapped_d1_pct=ev_h["a_trapped_d1_pct"],
        forced_d1_pct=ev_h["forced_opp_d1_pct"],
        opp_d1_pct=ev_h["opp_d1_pct"],
        held_sc_pct=ev_h["a_held_scoring_pct"],
        avg_turn=ev_h["avg_turn"],
        avg_space_us=ev_h["avg_space_us"],
        avg_space_ussr=ev_h["avg_space_ussr"],
        avg_milops_loss_us=ev_h["avg_milops_loss_us"],
        avg_milops_loss_ussr=ev_h["avg_milops_loss_ussr"],
        reasons=ev_h["reasons"], stop_reasons=ev_h["stop_reasons"],
        win_reasons=ev_h["a_win_reasons"], loss_reasons=ev_h["a_loss_reasons"],
        elo=live_elo, total_games=cum_games, eval_anchor=eval_anchor,
        vs_styles_wr=vs_styles_wr, vs_style_map=vs_style_map or None,
        style_stats=ev_h.get("a_style_stats"),
        promoted=promoted, record_history=True, **lb_kw,
    )

    dt = time.time() - t0
    styles_str = f" | vs_styles={vs_styles_wr:.1f}% {vs_style_map}" if vs_styles_wr is not None else ""
    print(
        f"  >>> [ASYNC CPU GATE Iter {iteration} | {cum_games:,}g | {dt:.0f}s] Live Elo={live_elo:.0f} (best={best_elo:.0f}) | "
        f"vs_{anchor_tag}={ev_h['a_win_rate']:.1f}% (US {ev_h['a_win_rate_us']:.0f}%/USSR {ev_h['a_win_rate_ussr']:.0f}%, "
        f"turn={ev_h['avg_turn']:.1f}, milLost={ev_h['avg_milops_loss_us']:.1f}/{ev_h['avg_milops_loss_ussr']:.1f}, "
        f"selfD1={ev_h['a_defcon_suicide_pct']:.0f}% [unforced={ev_h['a_unforced_d1_pct']:.0f}%], hs={ev_h['a_held_scoring_pct']:.0f}%) | "
        f"vs_champ={ev_c['a_win_rate']:.1f}%{ms_wr_str}{styles_str}",
        flush=True,
    )

    if promoted:
        # Register promoted Champion metadata in leaderboard.json BEFORE updating champ_p's mtime
        # (when champ_p already exists) so train_ppo's mtime hot-sync ALWAYS reads the new Elo & source_key!
        champ_existed = champ_p.exists()
        if not champ_existed:
            _atomic_copy(snap_p, champ_p)
        register_checkpoint(
            str(champ_p), stage=stage_label, round_num=iteration,
            vs_heur_wr=ev_h["a_win_rate"], vs_heur_us=ev_h["a_win_rate_us"], vs_heur_ussr=ev_h["a_win_rate_ussr"],
            vs_champ_wr=ev_c["a_win_rate"],
            defcon1_pct=ev_h["a_defcon_suicide_pct"],
            unforced_d1_pct=ev_h["a_unforced_d1_pct"],
            trapped_d1_pct=ev_h["a_trapped_d1_pct"],
            forced_d1_pct=ev_h["forced_opp_d1_pct"],
            opp_d1_pct=ev_h["opp_d1_pct"],
            held_sc_pct=ev_h["a_held_scoring_pct"],
            avg_turn=ev_h["avg_turn"],
            avg_space_us=ev_h["avg_space_us"],
            avg_space_ussr=ev_h["avg_space_ussr"],
            avg_milops_loss_us=ev_h["avg_milops_loss_us"],
            avg_milops_loss_ussr=ev_h["avg_milops_loss_ussr"],
            reasons=ev_h["reasons"], stop_reasons=ev_h["stop_reasons"],
            win_reasons=ev_h["a_win_reasons"], loss_reasons=ev_h["a_loss_reasons"],
            elo=live_elo, total_games=cum_games, eval_anchor=eval_anchor,
            vs_styles_wr=vs_styles_wr, vs_style_map=vs_style_map or None,
            style_stats=ev_h.get("a_style_stats"),
            source_key=snap_norm, promoted=True, record_history=False, **lb_kw,
        )
        if champ_existed:
            _atomic_copy(snap_p, champ_p)
        print(f"  *** [ASYNC CPU] NEW CHAMPION PROMOTED -> {champ_p} (Global BT Elo={live_elo:.0f}, vs_champ={ev_c['a_win_rate']:.1f}%) ***", flush=True)

        top_ms_path, top_ms_elo, top_ms_games = _get_top_milestone(
            milestones_dir, heur_anchor_elo, lb_path=lb_path
        )
        should_freeze = (
            (top_ms_path is None and cum_games >= milestone_min_games)
            or (
                top_ms_path is not None
                and (
                    (live_elo >= top_ms_elo + milestone_elo_step and cum_games >= top_ms_games + milestone_min_games)
                    or (cum_games >= top_ms_games + 12_000)
                )
            )
        )
        if should_freeze:
            ms_name = f"milestone_{cum_games // 1000}k_elo{int(round(live_elo))}.pt"
            new_ms = freeze_milestone_checkpoint(str(champ_p), ms_name, elo=live_elo, total_games=cum_games, **lb_kw)
            print(f"  *** [ASYNC CPU] HALL-OF-FAME MILESTONE FROZEN -> {new_ms} (Elo {live_elo:.0f}) ***", flush=True)
            # Keep only the 2 most recent milestones on disk so obsolete generations retire cleanly!
            ms_files = sorted(milestones_dir.glob("*.pt"), key=lambda x: _snap_sort_key(str(x)))
            for old_ms in ms_files[:-2]:
                try:
                    old_ms.unlink()
                    print(f"  [Async CPU] Retired older milestone: {old_ms.name}", flush=True)
                except OSError:
                    pass

        if not skip_replays:
            trace_lbl = f"{champ_p.stem} ({cum_games:,}g)"
            eval_cache[trace_lbl] = eval_cache["__cand__"]
            try:
                play_and_format_match(
                    trace_lbl, eval_anchor, seed=400 + iteration, greedy=False, temperature=1.0,
                    out_path=f"replays/inspect_{cum_games}g_elo{int(live_elo)}_us.md",
                    loaded_cache=eval_cache,
                )
                play_and_format_match(
                    eval_anchor, trace_lbl, seed=400 + iteration, greedy=False, temperature=1.0,
                    out_path=f"replays/inspect_{cum_games}g_elo{int(live_elo)}_ussr.md",
                    loaded_cache=eval_cache,
                )
            except Exception as exc:
                print(f"  [Async CPU Warn] Inspection trace skipped: {exc}", flush=True)

    if not skip_prune:
        prune_loser_checkpoints(keep_top_k=3, keep_recent=4, **lb_kw)

    return {"live_elo": live_elo, "promoted": promoted, "vs_anchor": ev_h["a_win_rate"], "vs_champ": ev_c["a_win_rate"], "elapsed_s": round(dt, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Asynchronous CPU Arena Gate Worker")
    parser.add_argument("--snap", type=str, required=True)
    parser.add_argument("--champ", type=str, required=True)
    parser.add_argument("--eval-anchor", type=str, default=HELDOUT_STYLE_BOT, choices=["heuristic", "heuristic_v2", HELDOUT_STYLE_BOT])
    parser.add_argument("--eval-pairs", type=int, default=20)
    parser.add_argument("--style-pairs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--iter", type=int, default=0)
    parser.add_argument("--cum-games", type=int, default=0)
    parser.add_argument("--stage-label", type=str, default="League PPO (98M)")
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
