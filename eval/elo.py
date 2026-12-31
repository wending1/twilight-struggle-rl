"""Single source of truth for Laplace-smoothed Bradley-Terry Elo ratings.

Used consistently by BOTH live PPO gating (`estimate_anchor_elo`) and Round-Robin
tournaments (`compute_tournament_elo`), preventing divergence on 0%/100% sweeps.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

HEURISTIC_ANCHOR_ELO = 1492.0
HELDOUT_GM_ANCHOR_ELO = 1500.0
RANDOM_ANCHOR_ELO = 800.0


def estimate_anchor_elo(
    matchups: List[Tuple[float, float, int]],
    init_elo: float = 1450.0,
    iters: int = 200,
) -> float:
    """Estimate Bradley-Terry Elo for a single candidate against fixed-Elo anchors.

    Args:
        matchups: list of `(anchor_elo, win_rate_pct_0_to_100, num_games)`.
    """
    if not matchups:
        return round(float(init_elo), 1)
    r = float(init_elo)
    k = float(np.log(10.0) / 400.0)
    for _ in range(iters):
        grad = 0.0
        hess = 0.0
        for opp_elo, wr_pct, n_games in matchups:
            if n_games <= 0:
                continue
            # Laplace smoothing prevents infinite Elo on 0% / 100% sweeps
            s = (wr_pct / 100.0 * n_games + 0.5) / (n_games + 1.0)
            p = 1.0 / (1.0 + 10.0 ** ((opp_elo - r) / 400.0))
            w = float(n_games + 1.0)
            grad += w * k * (s - p)
            hess += w * (k ** 2) * p * (1.0 - p)
        if hess < 1e-12:
            break
        step = float(np.clip(grad / hess, -100.0, 100.0))
        r += step
        if abs(step) < 1e-4:
            break
    return round(r, 1)


def compute_tournament_elo(
    agents: List[str],
    win_matrix: Dict[Tuple[str, str], float],
    games_per_pair: int,
    heuristic_anchor: float = HEURISTIC_ANCHOR_ELO,
    random_anchor: float = RANDOM_ANCHOR_ELO,
    default_mean: float = 1500.0,
    iters: int = 500,
) -> Dict[str, float]:
    """Fit regularized Bradley-Terry Elo across a full Round-Robin win-rate matrix.

    Uses Laplace smoothing (`+0.5 / (n+1)`) so 0%/100% sweeps remain finite and stable,
    and anchors cleanly to `heldout_gm = 1500.0` / `heuristic = 1492.0` / `random = 800.0`
    (else pure-RL mean `default_mean = 1500.0`).
    """
    n = len(agents)
    if n == 0:
        return {}
    if n == 1:
        a = agents[0]
        val = (
            HELDOUT_GM_ANCHOR_ELO
            if a == "heldout_gm"
            else (heuristic_anchor if a == "heuristic" else (random_anchor if a == "random" else default_mean))
        )
        return {a: val}

    idx = {a: i for i, a in enumerate(agents)}
    ratings = np.full(n, default_mean, dtype=np.float64)
    score_mat = np.full((n, n), np.nan, dtype=np.float64)
    g = max(1, int(games_per_pair))

    for (a, b), wr_pct in win_matrix.items():
        if a in idx and b in idx and a != b:
            # Laplace-smoothed win fraction in (0, 1)
            score_mat[idx[a], idx[b]] = (wr_pct / 100.0 * g + 0.5) / (g + 1.0)

    k = float(np.log(10.0) / 400.0)
    for _ in range(iters):
        grad = np.zeros(n, dtype=np.float64)
        for i in range(n):
            for j in range(n):
                if i == j or np.isnan(score_mat[i, j]):
                    continue
                p_ij = 1.0 / (1.0 + 10.0 ** ((ratings[j] - ratings[i]) / 400.0))
                grad[i] += score_mat[i, j] - p_ij
        # Mild L2 prior toward mean prevents unbounded spread across disconnected tiers
        grad -= 1e-4 * (ratings - ratings.mean()) * k
        ratings += 25.0 * grad
        ratings -= ratings.mean() - default_mean

    # Anchor stably to Held-Out GM (1500.0) if present, else Legacy Heuristic (1492.0), else Random (800.0)
    if "heldout_gm" in idx:
        ratings += HELDOUT_GM_ANCHOR_ELO - ratings[idx["heldout_gm"]]
    elif "heuristic" in idx:
        ratings += heuristic_anchor - ratings[idx["heuristic"]]
    elif "random" in idx:
        ratings += random_anchor - ratings[idx["random"]]

    return {a: round(float(ratings[idx[a]]), 1) for a in agents}


def solve_global_elo(
    pair_stats: Dict[Tuple[str, str], Tuple[float, int]],
    heuristic_anchor: float = HEURISTIC_ANCHOR_ELO,
    random_anchor: float = RANDOM_ANCHOR_ELO,
    default_mean: float = 1500.0,
    iters: int = 400,
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, int]]:
    """Solve globally consistent Bradley-Terry Elo + analytical ±SE across an arbitrary match graph.

    Args:
        pair_stats: mapping `(agent_a, agent_b)` with `agent_a < agent_b` -> `(wins_a, total_games)`.
                    Uses exact game counts as weights so Round-Robins and Arena Gates combine
                    with mathematically exact inverse-variance weighting.
    Returns:
        `(elos, se_map, games_map)` anchored to any baseline if present, else mean-centered at `default_mean`.
    """
    agents_set = set()
    for (a, b), (_, g) in pair_stats.items():
        if a != b and g > 0:
            agents_set.add(a)
            agents_set.add(b)
    agents = sorted(agents_set)
    n = len(agents)
    if n == 0:
        return {}, {}, {}
    if n == 1:
        a = agents[0]
        val = heuristic_anchor if a == "heuristic" else (random_anchor if a == "random" else default_mean)
        return {a: val}, {a: 250.0}, {a: 0}

    idx = {a: i for i, a in enumerate(agents)}
    # Aggregate unordered pairs symmetrically
    edges: List[Tuple[int, int, float, float]] = []
    games_cnt = np.zeros(n, dtype=np.int64)
    for (a, b), (w_a, g) in pair_stats.items():
        if a == b or g <= 0:
            continue
        ia, ib = idx[a], idx[b]
        w_clamped = float(np.clip(w_a, 0.0, float(g)))
        edges.append((ia, ib, w_clamped + 0.5, float(g) + 1.0))
        games_cnt[ia] += int(g)
        games_cnt[ib] += int(g)

    ratings = np.full(n, default_mean, dtype=np.float64)
    if "random" in idx:
        ratings[idx["random"]] = random_anchor
    k = float(np.log(10.0) / 400.0)
    prior_prec = 1e-6  # Tiny ridge prior keeps disconnected nodes finite without biasing connected ratings

    if "heldout_gm" in idx:
        anchor_idx, anchor_val = idx["heldout_gm"], HELDOUT_GM_ANCHOR_ELO
    elif "heuristic" in idx:
        anchor_idx, anchor_val = idx["heuristic"], heuristic_anchor
    elif "random" in idx:
        anchor_idx, anchor_val = idx["random"], random_anchor
    else:
        anchor_idx, anchor_val = None, default_mean

    for _ in range(iters):
        grad = np.zeros(n, dtype=np.float64)
        hess = np.zeros(n, dtype=np.float64)
        for ia, ib, w_ab, n_ab in edges:
            diff = np.clip((ratings[ib] - ratings[ia]) / 400.0, -15.0, 15.0)
            p_ab = 1.0 / (1.0 + 10.0 ** diff)
            g_ab = k * (w_ab - n_ab * p_ab)
            h_ab = (k ** 2) * n_ab * p_ab * (1.0 - p_ab)
            grad[ia] += g_ab
            grad[ib] -= g_ab
            hess[ia] += h_ab
            hess[ib] += h_ab

        r_mean = float(ratings.mean())
        grad -= prior_prec * (ratings - r_mean)
        hess += prior_prec

        step = np.clip(0.5 * grad / np.maximum(hess, 1e-12), -80.0, 80.0)
        ratings += step
        if anchor_idx is not None:
            ratings += anchor_val - ratings[anchor_idx]
        else:
            ratings -= ratings.mean() - default_mean
        if float(np.max(np.abs(step))) < 1e-4:
            break

    # Final exact Fisher curvature for per-agent Elo Standard Error (±SE)
    info = np.zeros(n, dtype=np.float64)
    for ia, ib, _, n_ab in edges:
        diff = np.clip((ratings[ib] - ratings[ia]) / 400.0, -15.0, 15.0)
        p_ab = 1.0 / (1.0 + 10.0 ** diff)
        h_ab = (k ** 2) * n_ab * p_ab * (1.0 - p_ab)
        info[ia] += h_ab
        info[ib] += h_ab

    elos = {a: round(float(ratings[idx[a]]), 1) for a in agents}
    se_map = {
        a: round(float(min(250.0, 1.0 / np.sqrt(max(info[idx[a]], 1e-6)))), 1)
        for a in agents
    }
    if anchor_idx is not None:
        se_map[agents[anchor_idx]] = 0.0  # Fixed reference zero-point
    games_map = {a: int(games_cnt[idx[a]]) for a in agents}
    return elos, se_map, games_map
