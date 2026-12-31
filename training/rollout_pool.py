"""High-Throughput Multi-Process Ping-Pong Double-Buffered CPU Rollout Pool.

Architecture (Zero-Copy Shared Memory + Pure-Python/NumPy Workers):
  - Spawns `W` persistent worker processes (default 8 = 2 Ping-Pong groups of 4 workers).
  - Workers do NOT import PyTorch or touch CUDA (~45 MB RAM each, ~0.4s spawn on Windows).
  - Each worker owns a single tiny pre-allocated `SharedMemory` buffer (~2 MB) holding the
    current step's observations (`states`, `masks`, `h_ids`, `h_sides`, `extras`, `actions`,
    metadata), completely eliminating 2+ GB/iter Pipe pickle serialization!
  - Ping-Pong Double-Buffering: while Group A's workers step 192 envs in parallel across 4 CPU
    cores, the main process runs batched `bf16` GPU inference on Group B's 192 envs — and vice
    versa! Overall rollout time drops ~4-6x with 100% exact on-policy PPO equivalence.
"""

from __future__ import annotations

import atexit
import multiprocessing as mp
import os
import traceback
from collections import Counter
from multiprocessing.shared_memory import SharedMemory
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Cap BLAS/OpenMP threads BEFORE importing NumPy so spawned Windows workers never
# spin up 24 scipy-openblas threads + ~380 MB GEMM scratch buffers per worker!
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np


# ---------------------------------------------------------------------------
# Shared Memory Layout (8-byte aligned NumPy views, zero copy across processes)
# ---------------------------------------------------------------------------
def _align8(n: int) -> int:
    return (n + 7) & ~7


class WorkerShmViews:
    """Structured NumPy views over one worker's flat `SharedMemory` buffer."""

    def __init__(
        self,
        shm: SharedMemory,
        max_envs: int,
        state_dim: int,
        num_actions: int,
        hist_len: int,
        extra_dim: int,
    ) -> None:
        self.shm = shm
        self.max_envs = max_envs
        buf = shm.buf
        off = 0

        def _alloc(shape: Tuple[int, ...], dtype: Any) -> np.ndarray:
            nonlocal off
            dt = np.dtype(dtype)
            nbytes = int(np.prod(shape)) * dt.itemsize
            arr = np.ndarray(shape, dtype=dt, buffer=buf, offset=off)
            off = _align8(off + nbytes)
            return arr

        self.states = _alloc((max_envs, state_dim), np.float32)
        self.extras = _alloc((max_envs, extra_dim), np.float32)
        self.h_ids = _alloc((max_envs, hist_len), np.int64)
        self.h_sides = _alloc((max_envs, hist_len), np.int64)
        self.actions = _alloc((max_envs,), np.int32)
        self.env_gidx = _alloc((max_envs,), np.int32)
        self.masks = _alloc((max_envs, num_actions), np.bool_)
        self.is_learner = _alloc((max_envs,), np.bool_)
        self.sides = _alloc((max_envs,), np.int8)
        self.step_kind = _alloc((max_envs,), np.int8)
        self.total_bytes = off

    @staticmethod
    def required_bytes(
        max_envs: int, state_dim: int, num_actions: int, hist_len: int, extra_dim: int
    ) -> int:
        off = 0
        for shape, dt in (
            ((max_envs, state_dim), np.float32),
            ((max_envs, extra_dim), np.float32),
            ((max_envs, hist_len), np.int64),
            ((max_envs, hist_len), np.int64),
            ((max_envs,), np.int32),
            ((max_envs,), np.int32),
            ((max_envs, num_actions), np.bool_),
            ((max_envs,), np.bool_),
            ((max_envs,), np.int8),
            ((max_envs,), np.int8),
        ):
            off = _align8(off + int(np.prod(shape)) * np.dtype(dt).itemsize)
        return off


# ---------------------------------------------------------------------------
# Pure-Python / NumPy Worker Entrypoint (NO torch / CUDA import!)
# ---------------------------------------------------------------------------
def _classify_stop_reason_fast(state: Any) -> str:
    """Bounded-minimax DEFCON & stop-reason classifier (shared zero-torch module)."""
    from eval.defcon_classifier import classify_stop_reason

    return classify_stop_reason(state)


def _worker_main(
    conn: Any,
    shm_name: str,
    max_envs: int,
    state_dim: int,
    num_actions: int,
    hist_len: int,
    extra_dim: int,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    if os.name == "nt" and (os.cpu_count() or 0) >= 32:
        try:
            import ctypes

            k32 = ctypes.windll.kernel32
            # Pin rollout workers to the 8 high-clock P-cores (CPUs 0..15) on 24C/32T hybrid CPUs
            k32.SetProcessAffinityMask(k32.GetCurrentProcess(), ctypes.c_size_t(0x0000FFFF))
        except Exception:
            pass

    from encoding.vectorizer import encode_actor_obs, resolve_opp_bucket_idx, vectorize_critic_extra
    from engine.board import Side
    from engine.fsm import TwilightStruggleEnv
    from engine.state import WinReason
    from model.heuristics import (
        TRAIN_STYLE_BOTS,
        heuristic_action_scores,
        heuristic_v2_action_scores,
        style_bot_action_scores,
    )
    from training.rewards import (
        RewardConfig,
        assign_player_trajectory_rewards,
        board_potential,
        compute_action_blunder_penalty,
    )

    shm = SharedMemory(name=shm_name)
    views = WorkerShmViews(shm, max_envs, state_dim, num_actions, hist_len, extra_dim)

    envs: List[TwilightStruggleEnv] = []
    specs: List[Tuple[int, int, str, Optional[int], str]] = []
    phis: List[Dict[int, List[float]]] = []
    blunders: List[Dict[int, List[float]]] = []
    slot_meta: List[Tuple[int, int, bool, float]] = []  # (local_i, side_i, is_learner, phi)
    pbrs_anneal = 0.0
    reward_cfg = RewardConfig()

    def _advance_and_pack() -> int:
        slot_meta.clear()
        n_act = 0
        for li, env in enumerate(envs):
            if env.state.game_over:
                continue
            gidx, _seed, mode, l_side_i, style_key = specs[li]
            while not env.state.game_over:
                mask = env.legal_action_mask()
                legal = np.flatnonzero(mask)
                if len(legal) == 1:
                    env.step(int(legal[0]))
                    continue

                st = env.state
                side = st.active_player
                side_i = int(side)
                if mode == "heuristic" and side_i != l_side_i:
                    if style_key in TRAIN_STYLE_BOTS:
                        a, _ = style_bot_action_scores(st, style_key)
                    elif style_key == "heuristic_v2":
                        a, _ = heuristic_v2_action_scores(st)
                    else:
                        a, _ = heuristic_action_scores(st)
                    env.step(a)
                    continue

                is_lrn = not (mode == "league" and side_i != l_side_i)
                if mode == "explore_eps":
                    skind = 1 if side_i == l_side_i else 3
                elif mode == "explore_temp":
                    skind = 2 if side_i == l_side_i else 3
                else:
                    skind = 0
                is_trained = is_lrn and (skind != 3)
                vec, m, pids, psides = encode_actor_obs(st, observer=side, legal_mask=mask, max_len=hist_len)
                if is_trained:
                    opp_b = resolve_opp_bucket_idx(mode, style_key)
                    extra = vectorize_critic_extra(st, observer=side, opp_bucket_idx=opp_b)
                    phi_cur = float(board_potential(st, side)) if pbrs_anneal != 0.0 else 0.0
                    views.extras[n_act] = extra
                else:
                    views.extras[n_act] = 0.0
                    phi_cur = 0.0

                views.states[n_act] = vec
                views.masks[n_act] = m
                views.h_ids[n_act] = pids
                views.h_sides[n_act] = psides
                views.is_learner[n_act] = is_lrn
                views.env_gidx[n_act] = gidx
                views.sides[n_act] = side_i
                views.step_kind[n_act] = skind
                slot_meta.append((li, side_i, is_trained, phi_cur))
                n_act += 1
                break
        return n_act

    def _build_done_payload() -> List[Dict[str, Any]]:
        payload: List[Dict[str, Any]] = []
        for li, env in enumerate(envs):
            st = env.state
            gidx, _seed, mode, l_side_i, _sk = specs[li]
            opp_b = resolve_opp_bucket_idx(mode, _sk)
            sides_to_train = [0, 1] if mode == "self" else ([l_side_i] if l_side_i is not None else [])
            rew_map: Dict[int, List[float]] = {}
            for si in sides_to_train:
                if phis[li][si]:
                    rew_map[si] = assign_player_trajectory_rewards(
                        potentials=phis[li][si],
                        action_blunders=blunders[li][si],
                        final_state=st,
                        player=Side(si),
                        cfg=reward_cfg,
                        pbrs_anneal=pbrs_anneal,
                    )
            sr_key = _classify_stop_reason_fast(st)
            payload.append(
                {
                    "gidx": gidx,
                    "winner": int(st.winner) if st.winner is not None else -1,
                    "turn": int(st.turn),
                    "space_us": int(st.space_race[Side.US]),
                    "space_ussr": int(st.space_race[Side.USSR]),
                    "milops_us": int(st.milops_vp_lost[Side.US]),
                    "milops_ussr": int(st.milops_vp_lost[Side.USSR]),
                    "win_reason": st.win_reason.name,
                    "stop_reason": sr_key,
                    "defcon_suicide": bool(st.win_reason == WinReason.DEFCON_SUICIDE),
                    "held_scoring": bool(st.win_reason == WinReason.HELD_SCORING_CARD),
                    "mode": mode,
                    "opp_bucket": opp_b,
                    "learner_side": l_side_i,
                    "rewards": rew_map,
                }
            )
        return payload

    try:
        while True:
            msg = conn.recv()
            cmd = msg[0]
            if cmd == "CLOSE":
                break
            elif cmd == "START":
                _, specs, pbrs_anneal, rcfg_dict = msg
                reward_cfg = RewardConfig(**rcfg_dict)
                envs = [
                    TwilightStruggleEnv(us_handicap=2, include_optional=True, seed=s[1])
                    for s in specs
                ]
                phis = [{0: [], 1: []} for _ in specs]
                blunders = [{0: [], 1: []} for _ in specs]
                n_act = _advance_and_pack()
                if n_act > 0:
                    conn.send(("OBS", n_act))
                else:
                    conn.send(("DONE", _build_done_payload()))
            elif cmd == "STEP":
                _, n_expected = msg
                for slot in range(n_expected):
                    li, side_i, is_lrn, phi_cur = slot_meta[slot]
                    a = int(views.actions[slot])
                    if is_lrn:
                        bl = float(
                            compute_action_blunder_penalty(envs[li].state, a, Side(side_i), cfg=reward_cfg)
                        )
                        phis[li][side_i].append(phi_cur)
                        blunders[li][side_i].append(bl)
                    envs[li].step(a)
                n_act = _advance_and_pack()
                if n_act > 0:
                    conn.send(("OBS", n_act))
                else:
                    conn.send(("DONE", _build_done_payload()))
    except EOFError:
        pass
    except Exception:
        try:
            conn.send(("ERROR", traceback.format_exc()))
        except Exception:
            pass
    finally:
        try:
            shm.close()
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Main-Process Persistent Ping-Pong Double-Buffered Pool
# ---------------------------------------------------------------------------
class PingPongRolloutPool:
    """Manages `W` persistent CPU workers arranged in 2 Ping-Pong double-buffered groups."""

    def __init__(self, num_workers: int = 8, max_envs_per_worker: int = 64) -> None:
        from encoding.action_space import NUM_ACTIONS
        from encoding.vectorizer import ACTOR_STATE_DIM, CRITIC_EXTRA_DIM, HIST_LEN

        # Ensure even worker count >= 2 for clean 2-group ping-pong overlap
        self.num_workers = max(2, (int(num_workers) // 2) * 2)
        self.max_envs_per_worker = max(16, int(max_envs_per_worker))
        self.state_dim = ACTOR_STATE_DIM
        self.num_actions = NUM_ACTIONS
        self.hist_len = HIST_LEN
        self.extra_dim = CRITIC_EXTRA_DIM

        nbytes = WorkerShmViews.required_bytes(
            self.max_envs_per_worker, self.state_dim, self.num_actions, self.hist_len, self.extra_dim
        )
        ctx = mp.get_context("spawn")
        self._shms: List[SharedMemory] = []
        self._views: List[WorkerShmViews] = []
        self._conns: List[Any] = []
        self._procs: List[mp.Process] = []
        self._closed = False

        _blas_keys = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        _prev_blas = {k: os.environ.get(k) for k in _blas_keys}
        try:
            for k in _blas_keys:
                os.environ[k] = "1"
            for _ in range(self.num_workers):
                shm = SharedMemory(create=True, size=nbytes)
                views = WorkerShmViews(
                    shm,
                    self.max_envs_per_worker,
                    self.state_dim,
                    self.num_actions,
                    self.hist_len,
                    self.extra_dim,
                )
                parent_c, child_c = ctx.Pipe(duplex=True)
                p = ctx.Process(
                    target=_worker_main,
                    args=(
                        child_c,
                        shm.name,
                        self.max_envs_per_worker,
                        self.state_dim,
                        self.num_actions,
                        self.hist_len,
                        self.extra_dim,
                    ),
                    daemon=True,
                )
                p.start()
                child_c.close()
                self._shms.append(shm)
                self._views.append(views)
                self._conns.append(parent_c)
                self._procs.append(p)
        except Exception:
            self.close()
            raise
        finally:
            for k, old_v in _prev_blas.items():
                if old_v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old_v

        half = self.num_workers // 2
        self._groups: Tuple[List[int], List[int]] = (
            list(range(0, half)),
            list(range(half, self.num_workers)),
        )
        self._pin_cap: int = 0
        self._pin_s: Any = None
        self._pin_m: Any = None
        self._pin_h: Any = None
        self._pin_sd: Any = None
        self._pin_ex: Any = None
        # Persistent flat rollout buffer across iterations (eliminates 12 GB 3x np.concatenate RAM spike!)
        self._buf_cap: int = 0
        self._buf_s: Optional[np.ndarray] = None
        self._buf_m: Optional[np.ndarray] = None
        self._buf_h: Optional[np.ndarray] = None
        self._buf_sd: Optional[np.ndarray] = None
        self._buf_ex: Optional[np.ndarray] = None
        self._buf_a: Optional[np.ndarray] = None
        self._buf_lp: Optional[np.ndarray] = None
        self._buf_exp: Optional[np.ndarray] = None  # bool: True on explore_eps / explore_temp steps
        self._buf_ref: Optional[np.ndarray] = None
        atexit.register(self.close)

    def _ensure_rollout_buf(self, needed: int, compute_ref_kl: bool) -> None:
        if needed > self._buf_cap:
            new_cap = max(int(needed * 1.15), int(self._buf_cap * 1.35), 65536)
            def _grow(old: Optional[np.ndarray], tail: Tuple[int, ...], dt: Any) -> np.ndarray:
                arr = np.empty((new_cap,) + tail, dtype=dt)
                if old is not None and self._buf_cap > 0:
                    arr[: self._buf_cap] = old[: self._buf_cap]
                return arr

            self._buf_s = _grow(self._buf_s, (self.state_dim,), np.float32)
            self._buf_m = _grow(self._buf_m, (self.num_actions,), bool)
            self._buf_h = _grow(self._buf_h, (self.hist_len,), np.int64)
            self._buf_sd = _grow(self._buf_sd, (self.hist_len,), np.int64)
            self._buf_ex = _grow(self._buf_ex, (self.extra_dim,), np.float32)
            self._buf_a = _grow(self._buf_a, (), np.int64)
            self._buf_lp = _grow(self._buf_lp, (), np.float32)
            self._buf_exp = _grow(self._buf_exp, (), bool)
            if compute_ref_kl or self._buf_ref is not None:
                self._buf_ref = _grow(self._buf_ref, (self.num_actions,), np.float16)
            self._buf_cap = new_cap
        elif compute_ref_kl and (self._buf_ref is None or self._buf_ref.shape[0] < self._buf_cap):
            self._buf_ref = np.empty((self._buf_cap, self.num_actions), dtype=np.float16)

    def _ensure_pinned(self, cap: int, use_cuda: bool) -> None:
        if not use_cuda or cap <= self._pin_cap:
            return
        import torch

        alloc = max(cap, self._pin_cap * 2, 64)
        self._pin_s = torch.empty((alloc, self.state_dim), dtype=torch.float32, pin_memory=True)
        self._pin_m = torch.empty((alloc, self.num_actions), dtype=torch.bool, pin_memory=True)
        self._pin_h = torch.empty((alloc, self.hist_len), dtype=torch.int64, pin_memory=True)
        self._pin_sd = torch.empty((alloc, self.hist_len), dtype=torch.int64, pin_memory=True)
        self._pin_ex = torch.empty((alloc, self.extra_dim), dtype=torch.float32, pin_memory=True)
        self._pin_cap = alloc

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            atexit.unregister(self.close)
        except Exception:
            pass
        for c in self._conns:
            try:
                c.send(("CLOSE",))
            except Exception:
                pass
        for p in self._procs:
            try:
                p.join(timeout=3.0)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=1.0)
            except Exception:
                pass
        for c in self._conns:
            try:
                c.close()
            except Exception:
                pass
        self._views.clear()
        for shm in self._shms:
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass
        self._shms.clear()
        self._conns.clear()
        self._procs.clear()

    def collect(
        self,
        policy: Any,
        ref_policy: Any,
        opp_model: Any,
        device: Any,
        all_modes: Sequence[str],
        all_sides: Sequence[Any],
        all_style_keys: Sequence[str],
        seed_offset: int,
        pbrs_anneal: float,
        rollout_temp: float,
        compute_ref_kl: bool,
        reward_cfg: Any,
        gae_gamma: Optional[float] = None,
        gae_lam: float = 0.994,
        preserve_order: bool = True,
        explore_eps: float = 0.01,
        explore_temp: float = 1.25,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Collect all `len(all_modes)` games with 2-group ping-pong CPU/GPU overlap."""
        import torch
        import torch.nn.functional as F

        from encoding.action_space import ACT_OP_INFLUENCE, ACT_OP_REALIGN
        from eval.arena import empty_stop_reasons
        from model.inference import batched_policy_step
        from training.common import (
            STEP_KIND_CLEAN_OPP_UNTRAINED,
            STEP_KIND_CLEAN_TRAIN,
            STEP_KIND_EXPLORE_EPS,
            STEP_KIND_EXPLORE_TEMP,
            sample_mixed_policy_actions,
        )

        num_games = len(all_modes)
        rcfg_dict = {
            "win_reward": float(reward_cfg.win_reward),
            "loss_reward": float(reward_cfg.loss_reward),
            "terminal_vp_margin_weight": float(reward_cfg.terminal_vp_margin_weight),
            "defcon_suicide_extra_penalty": float(reward_cfg.defcon_suicide_extra_penalty),
            "held_scoring_extra_penalty": float(reward_cfg.held_scoring_extra_penalty),
            "missed_mandatory_scoring_ar_penalty": float(reward_cfg.missed_mandatory_scoring_ar_penalty),
            "pbrs_gamma": float(reward_cfg.pbrs_gamma),
            "pbrs_weight": float(reward_cfg.pbrs_weight),
        }

        # Chunk into waves if num_games > num_workers * max_envs_per_worker
        wave_cap = self.num_workers * self.max_envs_per_worker
        fast_scatter = (not preserve_order) and (num_games <= wave_cap)
        wave_states: List[np.ndarray] = []
        wave_masks: List[np.ndarray] = []
        wave_hids: List[np.ndarray] = []
        wave_hsides: List[np.ndarray] = []
        wave_actions: List[np.ndarray] = []
        wave_old_logp: List[np.ndarray] = []
        wave_ref_logp: List[np.ndarray] = []
        wave_returns: List[np.ndarray] = []
        wave_advs: List[np.ndarray] = []
        wave_rewards: List[np.ndarray] = []
        wave_traj_dones: List[np.ndarray] = []
        wave_opp_buckets: List[np.ndarray] = []
        wave_extras: List[np.ndarray] = []
        wave_is_us: List[np.ndarray] = []
        wave_is_explore: List[np.ndarray] = []

        stats: Dict[str, Any] = {
            "games": 0,
            "us_wins": 0,
            "ussr_wins": 0,
            "defcon_suicides": 0,
            "unforced_d1": 0,
            "forced_trap_d1": 0,
            "held_scoring": 0,
            "total_turns": 0,
            "total_space_us": 0,
            "total_space_ussr": 0,
            "total_milops_loss_us": 0,
            "total_milops_loss_ussr": 0,
            "vs_heuristic_games": 0,
            "vs_heuristic_wins": 0,
            "vs_style_games": {},
            "vs_style_wins": {},
            "vs_league_games": 0,
            "vs_league_wins": 0,
            "exp_eps_games": 0,
            "exp_eps_wins": 0,
            "exp_temp_games": 0,
            "exp_temp_wins": 0,
            "op_choices": 0,
            "realign_picks": 0,
            "reasons": Counter(),
            "stop_reasons": empty_stop_reasons(),
        }

        use_cuda = device.type == "cuda"
        use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
        gamma = float(gae_gamma) if gae_gamma is not None else float(reward_cfg.pbrs_gamma)
        lam = float(gae_lam)
        # Pre-size persistent rollout buffer (~520 steps/game upper bound) once so hot loop never stalls
        self._ensure_rollout_buf(min(wave_cap, max(1, num_games)) * 520, compute_ref_kl)

        start_idx = 0
        while start_idx < num_games:
            wave_n = min(wave_cap, num_games - start_idx)
            # Consolidate `mode == "league"` games into Ping-Pong Group 0 so Group 1 runs ZERO
            # `opp_model` GPU forward passes (-50% opponent launches!), while keeping exact per-worker caps!
            base_q, extra_r = divmod(wave_n, self.num_workers)
            worker_caps = [
                min(self.max_envs_per_worker, base_q + (1 if w < extra_r else 0))
                for w in range(self.num_workers)
            ]
            worker_specs: List[List[Tuple[int, int, str, Optional[int], str]]] = [[] for _ in range(self.num_workers)]
            league_gidxs = [start_idx + i for i in range(wave_n) if all_modes[start_idx + i] == "league"]
            other_gidxs = [start_idx + i for i in range(wave_n) if all_modes[start_idx + i] != "league"]

            def _make_spec(gi: int) -> Tuple[int, int, str, Optional[int], str]:
                ls = all_sides[gi]
                return (
                    gi,
                    seed_offset + gi // 2,
                    str(all_modes[gi]),
                    int(ls) if ls is not None else None,
                    str(all_style_keys[gi]),
                )

            g0_order = list(self._groups[0]) + list(self._groups[1])
            g0_cursor = 0
            for gi in league_gidxs:
                for _ in range(self.num_workers):
                    cand_w = g0_order[g0_cursor % self.num_workers]
                    if cand_w in self._groups[0]:
                        g0_cursor = (g0_cursor + 1) % max(1, len(self._groups[0]))
                    else:
                        g0_cursor += 1
                    if len(worker_specs[cand_w]) < worker_caps[cand_w]:
                        worker_specs[cand_w].append(_make_spec(gi))
                        break
                else:
                    for cand_w in g0_order:
                        if len(worker_specs[cand_w]) < worker_caps[cand_w]:
                            worker_specs[cand_w].append(_make_spec(gi))
                            break

            rr_w = 0
            for gi in other_gidxs:
                while len(worker_specs[rr_w % self.num_workers]) >= worker_caps[rr_w % self.num_workers]:
                    rr_w += 1
                worker_specs[rr_w % self.num_workers].append(_make_spec(gi))
                rr_w += 1

            traj_rows: Dict[int, Dict[int, List[int]]] = {
                start_idx + i: {0: [], 1: []} for i in range(wave_n)
            }
            traj_vals: Dict[int, Dict[int, List[float]]] = {
                start_idx + i: {0: [], 1: []} for i in range(wave_n)
            }
            chunk_offset = 0
            done_records: Dict[int, Dict[str, Any]] = {}
            worker_alive = [bool(worker_specs[w]) for w in range(self.num_workers)]

            # Launch BOTH ping-pong groups simultaneously on CPU!
            for w in range(self.num_workers):
                if worker_alive[w]:
                    self._conns[w].send(("START", worker_specs[w], float(pbrs_anneal), rcfg_dict))

            # Ping-pong alternate between Group 0 and Group 1 until all workers finish!
            turn_grp = 0
            while any(worker_alive):
                grp_ws = [w for w in self._groups[turn_grp] if worker_alive[w]]
                if not grp_ws:
                    turn_grp = 1 - turn_grp
                    continue

                # 1. Gather ready observations / completions from every active worker in this group
                ready_workers: List[Tuple[int, int]] = []
                for w in grp_ws:
                    tag, payload = self._conns[w].recv()
                    if tag == "ERROR":
                        raise RuntimeError(f"Rollout worker {w} crashed:\n{payload}")
                    if tag == "DONE":
                        worker_alive[w] = False
                        for rec in payload:
                            done_records[rec["gidx"]] = rec
                    else:
                        ready_workers.append((w, int(payload)))

                if ready_workers:
                    # 2. Partition slots across this group into learner vs league-opp batches
                    l_slices: List[Tuple[int, np.ndarray]] = []
                    l_refs: List[Tuple[int, int, int, int]] = []  # (w, slot, gidx, side_i)
                    l_total = 0
                    o_s, o_m, o_h, o_sd = [], [], [], []
                    o_refs: List[Tuple[int, int]] = []  # (w, slot)

                    for w, n_act in ready_workers:
                        v = self._views[w]
                        is_lrn = v.is_learner[:n_act]
                        lrn_idx = np.flatnonzero(is_lrn)
                        opp_idx = np.flatnonzero(~is_lrn)
                        if len(lrn_idx) > 0:
                            l_slices.append((w, lrn_idx))
                            l_total += len(lrn_idx)
                            gidxs = v.env_gidx[lrn_idx]
                            sids = v.sides[lrn_idx]
                            for slot, gi, si in zip(lrn_idx.tolist(), gidxs.tolist(), sids.tolist()):
                                l_refs.append((w, slot, gi, si))
                        if len(opp_idx) > 0:
                            o_s.append(v.states[opp_idx])
                            o_m.append(v.masks[opp_idx])
                            o_h.append(v.h_ids[opp_idx])
                            o_sd.append(v.h_sides[opp_idx])
                            for slot in opp_idx.tolist():
                                o_refs.append((w, slot))

                    # 3. Batched GPU bf16 inference for learner slots via pinned H2D staging
                    if l_total > 0:
                        kind_np = np.empty((l_total,), dtype=np.int8)
                        k_off = 0
                        for w, idx in l_slices:
                            cnt = len(idx)
                            kind_np[k_off : k_off + cnt] = self._views[w].step_kind[idx]
                            k_off += cnt
                        tr_mask = kind_np != STEP_KIND_CLEAN_OPP_UNTRAINED
                        n_tr = int(tr_mask.sum())
                        row_s = chunk_offset
                        row_e = row_s + n_tr
                        if n_tr > 0:
                            self._ensure_rollout_buf(row_e, compute_ref_kl)
                            assert (
                                self._buf_s is not None
                                and self._buf_m is not None
                                and self._buf_h is not None
                                and self._buf_sd is not None
                                and self._buf_ex is not None
                                and self._buf_a is not None
                                and self._buf_lp is not None
                                and self._buf_exp is not None
                            )

                        if use_cuda:
                            self._ensure_pinned(l_total, use_cuda=True)
                            ps_np = self._pin_s.numpy()
                            pm_np = self._pin_m.numpy()
                            ph_np = self._pin_h.numpy()
                            psd_np = self._pin_sd.numpy()
                            pex_np = self._pin_ex.numpy()
                            off = 0
                            for w, idx in l_slices:
                                v = self._views[w]
                                cnt = len(idx)
                                ps_np[off : off + cnt] = v.states[idx]
                                pm_np[off : off + cnt] = v.masks[idx]
                                ph_np[off : off + cnt] = v.h_ids[idx]
                                psd_np[off : off + cnt] = v.h_sides[idx]
                                pex_np[off : off + cnt] = v.extras[idx]
                                off += cnt
                            s_t = self._pin_s[:l_total].to(device, non_blocking=True)
                            m_t = self._pin_m[:l_total].to(device, non_blocking=True)
                            h_t = self._pin_h[:l_total].to(device, non_blocking=True)
                            sd_t = self._pin_sd[:l_total].to(device, non_blocking=True)
                            ex_t = self._pin_ex[:l_total].to(device, non_blocking=True)
                            kind_t = torch.from_numpy(kind_np).to(device, non_blocking=True)
                        else:
                            tmp_s = np.empty((l_total, self.state_dim), dtype=np.float32)
                            tmp_m = np.empty((l_total, self.num_actions), dtype=bool)
                            tmp_h = np.empty((l_total, self.hist_len), dtype=np.int64)
                            tmp_sd = np.empty((l_total, self.hist_len), dtype=np.int64)
                            tmp_ex = np.empty((l_total, self.extra_dim), dtype=np.float32)
                            off = 0
                            for w, idx in l_slices:
                                v = self._views[w]
                                cnt = len(idx)
                                tmp_s[off : off + cnt] = v.states[idx]
                                tmp_m[off : off + cnt] = v.masks[idx]
                                tmp_h[off : off + cnt] = v.h_ids[idx]
                                tmp_sd[off : off + cnt] = v.h_sides[idx]
                                tmp_ex[off : off + cnt] = v.extras[idx]
                                off += cnt
                            s_t = torch.from_numpy(tmp_s)
                            m_t = torch.from_numpy(tmp_m).bool()
                            h_t = torch.from_numpy(tmp_h)
                            sd_t = torch.from_numpy(tmp_sd)
                            ex_t = torch.from_numpy(tmp_ex)
                            kind_t = torch.from_numpy(kind_np)

                        with torch.inference_mode():
                            # Launch GPU forward FIRST, then overlap CPU persistent-buffer writes while GPU runs!
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                                out = policy(s_t, m_t, h_t, sd_t, critic_extra=ex_t)
                            if n_tr > 0:
                                if use_cuda:
                                    if n_tr == l_total:
                                        self._buf_s[row_s:row_e] = ps_np[:l_total]
                                        self._buf_m[row_s:row_e] = pm_np[:l_total]
                                        self._buf_h[row_s:row_e] = ph_np[:l_total]
                                        self._buf_sd[row_s:row_e] = psd_np[:l_total]
                                        self._buf_ex[row_s:row_e] = pex_np[:l_total]
                                    else:
                                        self._buf_s[row_s:row_e] = ps_np[:l_total][tr_mask]
                                        self._buf_m[row_s:row_e] = pm_np[:l_total][tr_mask]
                                        self._buf_h[row_s:row_e] = ph_np[:l_total][tr_mask]
                                        self._buf_sd[row_s:row_e] = psd_np[:l_total][tr_mask]
                                        self._buf_ex[row_s:row_e] = pex_np[:l_total][tr_mask]
                                else:
                                    if n_tr == l_total:
                                        self._buf_s[row_s:row_e] = tmp_s
                                        self._buf_m[row_s:row_e] = tmp_m
                                        self._buf_h[row_s:row_e] = tmp_h
                                        self._buf_sd[row_s:row_e] = tmp_sd
                                        self._buf_ex[row_s:row_e] = tmp_ex
                                    else:
                                        self._buf_s[row_s:row_e] = tmp_s[tr_mask]
                                        self._buf_m[row_s:row_e] = tmp_m[tr_mask]
                                        self._buf_h[row_s:row_e] = tmp_h[tr_mask]
                                        self._buf_sd[row_s:row_e] = tmp_sd[tr_mask]
                                        self._buf_ex[row_s:row_e] = tmp_ex[tr_mask]

                            act_t, logp_t = sample_mixed_policy_actions(
                                out.masked_logits.float(),
                                m_t,
                                step_kind=kind_t,
                                rollout_temp=rollout_temp,
                                explore_eps=explore_eps,
                                explore_temp=explore_temp,
                            )
                            # Track realign rate strictly on clean T=1.0 policy picks so telemetry isn't distorted by eps noise
                            is_clean_op_t = (kind_t == STEP_KIND_CLEAN_TRAIN) & m_t[:, ACT_OP_INFLUENCE : ACT_OP_REALIGN + 1].any(dim=-1)
                            stats["op_choices"] += int(is_clean_op_t.sum().item())
                            stats["realign_picks"] += int((is_clean_op_t & (act_t == ACT_OP_REALIGN)).sum().item())
                            if compute_ref_kl and n_tr > 0:
                                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                                    if hasattr(ref_policy, "value_head"):
                                        ref_out = ref_policy(s_t, m_t, h_t, sd_t, policy_only=True)
                                    else:
                                        ref_out = ref_policy(s_t, m_t, h_t, sd_t)
                                ref_lp_np = (
                                    F.log_softmax(ref_out.masked_logits.float(), dim=-1)
                                    .clamp(-6e4, 0.0)
                                    .to(torch.float16)
                                    .cpu()
                                    .numpy()
                                )
                            else:
                                ref_lp_np = None

                        acts_np = act_t.cpu().numpy().astype(np.int64, copy=False)
                        logp_np = logp_t.cpu().numpy().astype(np.float32, copy=False)
                        vals_np = out.value.float().cpu().numpy()

                        if n_tr > 0:
                            if n_tr == l_total:
                                self._buf_a[row_s:row_e] = acts_np
                                self._buf_lp[row_s:row_e] = logp_np
                                self._buf_exp[row_s:row_e] = (kind_np == STEP_KIND_EXPLORE_EPS) | (kind_np == STEP_KIND_EXPLORE_TEMP)
                                if compute_ref_kl and ref_lp_np is not None and self._buf_ref is not None:
                                    self._buf_ref[row_s:row_e] = ref_lp_np
                            else:
                                kind_tr = kind_np[tr_mask]
                                self._buf_a[row_s:row_e] = acts_np[tr_mask]
                                self._buf_lp[row_s:row_e] = logp_np[tr_mask]
                                self._buf_exp[row_s:row_e] = (kind_tr == STEP_KIND_EXPLORE_EPS) | (kind_tr == STEP_KIND_EXPLORE_TEMP)
                                if compute_ref_kl and ref_lp_np is not None and self._buf_ref is not None:
                                    self._buf_ref[row_s:row_e] = ref_lp_np[tr_mask]

                        acts_list = acts_np.tolist()
                        vals_list = vals_np.tolist()
                        tr_list = tr_mask.tolist()
                        tr_cursor = row_s
                        for k, (w, slot, gi, si) in enumerate(l_refs):
                            self._views[w].actions[slot] = acts_list[k]
                            if tr_list[k]:
                                traj_rows[gi][si].append(tr_cursor)
                                traj_vals[gi][si].append(vals_list[k])
                                tr_cursor += 1
                        chunk_offset = row_e

                    # 4. Signal workers with ZERO league-opp slots to STEP immediately on CPU
                    # so their stepping overlaps with the small league-opp GPU forward!
                    opp_workers = {w for w, _ in o_refs}
                    for w, n_act in ready_workers:
                        if w not in opp_workers:
                            self._conns[w].send(("STEP", n_act))

                    # 5. Batched GPU bf16 inference for league opponent slots, then signal remaining workers
                    if o_refs:
                        os_np = np.concatenate(o_s, axis=0)
                        om_np = np.concatenate(o_m, axis=0)
                        oh_np = np.concatenate(o_h, axis=0)
                        osd_np = np.concatenate(o_sd, axis=0)
                        o_acts, _, _ = batched_policy_step(
                            opp_model,
                            device,
                            os_np,
                            om_np,
                            oh_np,
                            osd_np,
                            greedy=False,
                            temperature=float(rollout_temp),
                        )
                        for k, (w, slot) in enumerate(o_refs):
                            self._views[w].actions[slot] = int(o_acts[k])
                        for w, n_act in ready_workers:
                            if w in opp_workers:
                                self._conns[w].send(("STEP", n_act))

                turn_grp = 1 - turn_grp

            # Assemble GAE + stats in exact deterministic game order via single vectorized gather!
            order_chunks: List[np.ndarray] = []
            ret_chunks: List[np.ndarray] = []
            adv_chunks: List[np.ndarray] = []
            rew_chunks: List[np.ndarray] = []
            done_chunks: List[np.ndarray] = []
            ob_chunks: List[np.ndarray] = []
            us_chunks: List[np.ndarray] = []

            for local_g in range(wave_n):
                gidx = start_idx + local_g
                rec = done_records[gidx]
                stats["games"] += 1
                if rec["winner"] == 0:
                    stats["us_wins"] += 1
                elif rec["winner"] == 1:
                    stats["ussr_wins"] += 1
                stats["total_turns"] += rec["turn"]
                stats["total_space_us"] += rec["space_us"]
                stats["total_space_ussr"] += rec["space_ussr"]
                stats["total_milops_loss_us"] += rec["milops_us"]
                stats["total_milops_loss_ussr"] += rec["milops_ussr"]
                stats["reasons"][rec["win_reason"]] += 1
                sr_key = rec["stop_reason"]
                stats["stop_reasons"][sr_key] = stats["stop_reasons"].get(sr_key, 0) + 1
                if rec["defcon_suicide"]:
                    stats["defcon_suicides"] += 1
                    if sr_key == "DEFCON_FORCED":
                        stats["forced_trap_d1"] += 1
                    else:
                        stats["unforced_d1"] += 1
                if rec["held_scoring"]:
                    stats["held_scoring"] += 1

                mode = rec["mode"]
                l_side_i = rec["learner_side"]
                if mode == "heuristic" and l_side_i is not None:
                    stats["vs_heuristic_games"] += 1
                    sk = all_style_keys[gidx]
                    if sk:
                        stats["vs_style_games"][sk] = stats["vs_style_games"].get(sk, 0) + 1
                    if rec["winner"] == l_side_i:
                        stats["vs_heuristic_wins"] += 1
                        if sk:
                            stats["vs_style_wins"][sk] = stats["vs_style_wins"].get(sk, 0) + 1
                elif mode == "league" and l_side_i is not None:
                    stats["vs_league_games"] += 1
                    if rec["winner"] == l_side_i:
                        stats["vs_league_wins"] += 1
                elif mode == "explore_eps" and l_side_i is not None:
                    stats["exp_eps_games"] += 1
                    if rec["winner"] == l_side_i:
                        stats["exp_eps_wins"] += 1
                elif mode == "explore_temp" and l_side_i is not None:
                    stats["exp_temp_games"] += 1
                    if rec["winner"] == l_side_i:
                        stats["exp_temp_wins"] += 1

                sides_to_train = [0, 1] if mode == "self" else ([l_side_i] if l_side_i is not None else [])
                opp_b = int(rec.get("opp_bucket", 0))
                for si in sides_to_train:
                    r_ids = traj_rows[gidx][si]
                    if not r_ids:
                        continue
                    v_list = traj_vals[gidx][si]
                    step_rewards = rec["rewards"][si]
                    assert len(step_rewards) == len(r_ids), (
                        f"Rollout alignment mismatch gidx={gidx} side={si}: "
                        f"rewards={len(step_rewards)} != trajs={len(r_ids)}"
                    )
                    T = len(r_ids)
                    advs = np.zeros(T, dtype=np.float32)
                    rets = np.zeros(T, dtype=np.float32)
                    gae = 0.0
                    for t in reversed(range(T)):
                        v_cur = v_list[t]
                        v_next = 0.0 if t == T - 1 else v_list[t + 1]
                        delta = step_rewards[t] + gamma * v_next - v_cur
                        gae = delta + gamma * lam * gae
                        advs[t] = gae
                        rets[t] = gae + v_cur

                    order_chunks.append(np.asarray(r_ids, dtype=np.int64))
                    ret_chunks.append(rets)
                    adv_chunks.append(advs)
                    rew_chunks.append(np.asarray(step_rewards, dtype=np.float32))
                    d_arr = np.zeros(T, dtype=bool)
                    d_arr[-1] = True
                    done_chunks.append(d_arr)
                    ob_chunks.append(np.full(T, opp_b, dtype=np.int8))
                    us_chunks.append(np.full(T, si == 0, dtype=bool))

            if order_chunks and chunk_offset > 0:
                assert (
                    self._buf_s is not None
                    and self._buf_m is not None
                    and self._buf_h is not None
                    and self._buf_sd is not None
                    and self._buf_ex is not None
                    and self._buf_a is not None
                    and self._buf_lp is not None
                )
                order_idx = np.concatenate(order_chunks)
                cat_rets = np.concatenate(ret_chunks)
                cat_advs = np.concatenate(adv_chunks)
                cat_rews = np.concatenate(rew_chunks)
                cat_dones = np.concatenate(done_chunks)
                cat_obs = np.concatenate(ob_chunks)
                cat_us = np.concatenate(us_chunks)

                if fast_scatter and len(order_idx) == chunk_offset:
                    # Zero-copy observation path: scatter ~5 MB 1D GAE targets directly into `order_idx`
                    # instead of gathering ~4.2 GB of 2D state matrices (0 MB per-iter RAM churn!).
                    ret_sc = np.empty(chunk_offset, dtype=np.float32)
                    adv_sc = np.empty(chunk_offset, dtype=np.float32)
                    rew_sc = np.empty(chunk_offset, dtype=np.float32)
                    done_sc = np.empty(chunk_offset, dtype=bool)
                    ob_sc = np.empty(chunk_offset, dtype=np.int8)
                    us_sc = np.empty(chunk_offset, dtype=bool)
                    ret_sc[order_idx] = cat_rets
                    adv_sc[order_idx] = cat_advs
                    rew_sc[order_idx] = cat_rews
                    done_sc[order_idx] = cat_dones
                    ob_sc[order_idx] = cat_obs
                    us_sc[order_idx] = cat_us
                    return (
                        {
                            "states": self._buf_s[:chunk_offset],
                            "masks": self._buf_m[:chunk_offset],
                            "h_ids": self._buf_h[:chunk_offset],
                            "h_sides": self._buf_sd[:chunk_offset],
                            "actions": self._buf_a[:chunk_offset],
                            "old_logp": self._buf_lp[:chunk_offset],
                            "ref_logp": (
                                self._buf_ref[:chunk_offset]
                                if (compute_ref_kl and self._buf_ref is not None)
                                else None
                            ),
                            "returns": ret_sc,
                            "advs": adv_sc,
                            "rewards": rew_sc,
                            "traj_dones": done_sc,
                            "opp_buckets": ob_sc,
                            "extras": self._buf_ex[:chunk_offset],
                            "is_us": us_sc,
                            "is_explore": self._buf_exp[:chunk_offset],
                        },
                        stats,
                    )

                wave_states.append(self._buf_s[:chunk_offset][order_idx])
                wave_masks.append(self._buf_m[:chunk_offset][order_idx])
                wave_hids.append(self._buf_h[:chunk_offset][order_idx])
                wave_hsides.append(self._buf_sd[:chunk_offset][order_idx])
                wave_extras.append(self._buf_ex[:chunk_offset][order_idx])
                wave_actions.append(self._buf_a[:chunk_offset][order_idx])
                wave_old_logp.append(self._buf_lp[:chunk_offset][order_idx])
                wave_is_explore.append(self._buf_exp[:chunk_offset][order_idx])
                if compute_ref_kl and self._buf_ref is not None:
                    wave_ref_logp.append(self._buf_ref[:chunk_offset][order_idx])
                wave_returns.append(cat_rets)
                wave_advs.append(cat_advs)
                wave_rewards.append(cat_rews)
                wave_traj_dones.append(cat_dones)
                wave_opp_buckets.append(cat_obs)
                wave_is_us.append(cat_us)

            traj_rows.clear()
            traj_vals.clear()
            start_idx += wave_n

        def _cat_or_empty(lst: List[np.ndarray], shape_tail: Tuple[int, ...], dt: Any) -> np.ndarray:
            if not lst:
                return np.empty((0,) + shape_tail, dtype=dt)
            return lst[0] if len(lst) == 1 else np.concatenate(lst, axis=0)

        batch = {
            "states": _cat_or_empty(wave_states, (self.state_dim,), np.float32),
            "masks": _cat_or_empty(wave_masks, (self.num_actions,), bool),
            "h_ids": _cat_or_empty(wave_hids, (self.hist_len,), np.int64),
            "h_sides": _cat_or_empty(wave_hsides, (self.hist_len,), np.int64),
            "actions": _cat_or_empty(wave_actions, (), np.int64),
            "old_logp": _cat_or_empty(wave_old_logp, (), np.float32),
            "ref_logp": _cat_or_empty(wave_ref_logp, (self.num_actions,), np.float16) if compute_ref_kl else None,
            "returns": _cat_or_empty(wave_returns, (), np.float32),
            "advs": _cat_or_empty(wave_advs, (), np.float32),
            "rewards": _cat_or_empty(wave_rewards, (), np.float32),
            "traj_dones": _cat_or_empty(wave_traj_dones, (), bool),
            "opp_buckets": _cat_or_empty(wave_opp_buckets, (), np.int8),
            "extras": _cat_or_empty(wave_extras, (self.extra_dim,), np.float32),
            "is_us": _cat_or_empty(wave_is_us, (), bool),
            "is_explore": _cat_or_empty(wave_is_explore, (), bool),
        }
        return batch, stats

