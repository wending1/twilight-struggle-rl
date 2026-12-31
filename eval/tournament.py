"""Round-Robin Multi-Checkpoint Arena Tournament & Regularized Elo Leaderboard.

Plays paired US/USSR mirror games across all unique agents using fast batched GPU
evaluation, computes Laplace-smoothed Bradley-Terry Elo ratings (`eval/elo.py`),
prints the Head-to-Head Win-Rate Matrix, and updates `checkpoints/leaderboard.json`.

Usage:
  python -m eval.tournament --pairs 15 --agents random heuristic checkpoints/sft_110m.pt checkpoints/rl_110m_champion.pt
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from eval.arena import LoadedAgent, run_arena
from eval.elo import compute_tournament_elo
from model.heuristics import ALL_STYLE_BOTS, HELDOUT_STYLE_BOT
from model.inference import resolve_device
from training.leaderboard import prune_loser_checkpoints, record_tournament_results

_NON_NN = ("random", "heuristic", "heuristic_v2", "heuristic_v3") + ALL_STYLE_BOTS


def short_label(spec: str) -> str:
    if spec in _NON_NN:
        return spec
    return Path(spec).stem


# Backwards-compatible alias
compute_elo = compute_tournament_elo


def run_tournament(
    agents: List[str],
    pairs: int = 10,
    batch_size: int = 32,
    base_seed: int = 200000,
    auto_prune: bool = False,
) -> Dict:
    t0 = time.time()
    # Normalize & deduplicate while preserving order
    unique_agents = list(dict.fromkeys(a.replace("\\", "/") for a in agents))
    if len(unique_agents) < 2:
        raise ValueError("Tournament requires at least 2 distinct agents.")

    device = resolve_device()
    cache: Dict[str, LoadedAgent] = {spec: LoadedAgent(spec, device=device) for spec in unique_agents}

    score_mat: Dict[tuple, float] = {}
    heur_us_map: Dict[str, float] = {}
    heur_ussr_map: Dict[str, float] = {}
    heur_v2_us_map: Dict[str, float] = {}
    heur_v2_ussr_map: Dict[str, float] = {}
    heldout_us_map: Dict[str, float] = {}
    heldout_ussr_map: Dict[str, float] = {}
    defcon_totals: Dict[str, List[float]] = {a: [] for a in unique_agents}
    held_totals: Dict[str, List[float]] = {a: [] for a in unique_agents}

    n = len(unique_agents)
    total_matchups = n * (n - 1) // 2
    done = 0
    for i in range(n):
        for j in range(i + 1, n):
            done += 1
            a, b = unique_agents[i], unique_agents[j]
            res = run_arena(
                a,
                b,
                pairs=pairs,
                greedy=False,
                temperature=1.0,
                base_seed=base_seed + done * 1000,  # Disjoint from PPO Arena 91000/92000!
                batch_size=batch_size,
                loaded_cache=cache,
                quiet=True,
            )
            score_mat[(a, b)] = res["a_win_rate"]
            score_mat[(b, a)] = 100.0 - res["a_win_rate"]
            if b == "heuristic":
                heur_us_map[a] = res["a_win_rate_us"]
                heur_ussr_map[a] = res["a_win_rate_ussr"]
            elif a == "heuristic":
                heur_us_map[b] = 100.0 - res["a_win_rate_ussr"]
                heur_ussr_map[b] = 100.0 - res["a_win_rate_us"]
            if b == "heuristic_v2":
                heur_v2_us_map[a] = res["a_win_rate_us"]
                heur_v2_ussr_map[a] = res["a_win_rate_ussr"]
            elif a == "heuristic_v2":
                heur_v2_us_map[b] = 100.0 - res["a_win_rate_ussr"]
                heur_v2_ussr_map[b] = 100.0 - res["a_win_rate_us"]
            if b == HELDOUT_STYLE_BOT:
                heldout_us_map[a] = res["a_win_rate_us"]
                heldout_ussr_map[a] = res["a_win_rate_ussr"]
            elif a == HELDOUT_STYLE_BOT:
                heldout_us_map[b] = 100.0 - res["a_win_rate_ussr"]
                heldout_ussr_map[b] = 100.0 - res["a_win_rate_us"]
            defcon_totals[a].append(res["a_defcon_suicide_pct"])
            defcon_totals[b].append(res["b_defcon_suicide_pct"])
            held_totals[a].append(res["a_held_scoring_pct"])
            held_totals[b].append(res["b_held_scoring_pct"])
            print(
                f"  [{done}/{total_matchups}] {short_label(a):22s} vs {short_label(b):22s} -> "
                f"{res['a_win_rate']:5.1f}% (US {res['a_win_rate_us']:4.0f}% / USSR {res['a_win_rate_ussr']:4.0f}%) "
                f"| turn={res['avg_turn']:.1f}"
            )

    # Release cached models from VRAM cleanly
    cache.clear()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    elos = compute_tournament_elo(unique_agents, score_mat, games_per_pair=pairs * 2)
    ranked = sorted(unique_agents, key=lambda x: elos[x], reverse=True)

    print(f"\n================ ROUND-ROBIN TOURNAMENT LEADERBOARD ({time.time()-t0:.1f}s) ================")
    print(f"{'Rank':<5} {'Agent':<26} {'Elo':>6} {'Avg WR':>8} {'DEFCON-1':>10} {'Held-SC':>9}")
    print("-" * 70)
    for rk, a in enumerate(ranked, 1):
        avg_wr = float(np.mean([score_mat[(a, b)] for b in unique_agents if b != a]))
        d1 = float(np.mean(defcon_totals[a]))
        hs = float(np.mean(held_totals[a]))
        print(f"#{rk:<4} {short_label(a):<26} {elos[a]:6.0f} {avg_wr:7.1f}% {d1:9.1f}% {hs:8.1f}%")

    print("\n--- Head-to-Head Win Rate Matrix (Row vs Col, %) ---")
    labels = [short_label(a)[:14] for a in ranked]
    hdr = f"{'Row \\ Col':<16}" + "".join(f"{lb:>15}" for lb in labels)
    print(hdr)
    print("-" * len(hdr))
    for a, lb_a in zip(ranked, labels):
        row = f"{lb_a:<16}"
        for b in ranked:
            row += f"{'---':>15}" if a == b else f"{score_mat[(a, b)]:14.1f}%"
        print(row)

    best_nn = next((a for a in ranked if a not in _NON_NN), None)
    if best_nn:
        print(f"\n>>> TOP NEURAL CHECKPOINT: {best_nn} (Elo {elos[best_nn]:.0f})")
    defcon_avg = {a.replace("\\", "/"): float(np.mean(defcon_totals[a])) for a in unique_agents}
    held_avg = {a.replace("\\", "/"): float(np.mean(held_totals[a])) for a in unique_agents}
    record_tournament_results(
        ranked,
        elos,
        score_mat,
        defcon_avg,
        held_avg,
        heur_us_map=heur_us_map,
        heur_ussr_map=heur_ussr_map,
        heur_v2_us_map=heur_v2_us_map,
        heur_v2_ussr_map=heur_v2_ussr_map,
        heldout_us_map=heldout_us_map,
        heldout_ussr_map=heldout_ussr_map,
        games_per_pair=pairs * 2,
        base_seed=base_seed,
    )
    if auto_prune:
        pruned = prune_loser_checkpoints(keep_top_k=6, keep_recent=10)
        if pruned:
            print(f"Auto-pruned {len(pruned)} loser/legacy checkpoint(s): {pruned}")
    return {"elos": elos, "ranked": ranked, "matrix": score_mat, "best_nn": best_nn}


def main() -> None:
    parser = argparse.ArgumentParser(description="Round-Robin Multi-Checkpoint Tournament")
    parser.add_argument("--agents", nargs="+", required=True)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--auto-prune", action="store_true")
    args = parser.parse_args()
    run_tournament(args.agents, pairs=args.pairs, batch_size=args.batch_size, auto_prune=args.auto_prune)


if __name__ == "__main__":
    main()
