"""Multi-Day / Million-Game Full-RL Campaign Launcher for Twilight Struggle (RTX 3090).

Features:
  - Atomic crash-safe persistent state (`checkpoints/campaign_state.json`), updated after EVERY
    Arena gate mid-wave (zero progress rewind on crash/restart!).
  - Smooth global Cosine LR + Entropy + KL + Rollout-Temp + PBRS schedules across 0 -> target_games
    with 2-iteration linear LR warmup at the start of every wave.
  - Supports Gradient Accumulation (`--batch-size 512 --grad-accum 2` => effective minibatch 1,024)
    and large paired-mirror rollouts (`--games-per-iter 384`).
  - Runs full Round-Robin Elo calibration after every wave and prunes loser checkpoints.

Usage:
  python -m training.run_long_campaign --backbone full_rl_110m --target-games 1000000 \
    --iters-per-wave 30 --games-per-iter 384 --batch-envs 128 --batch-size 512 --grad-accum 2 --eval-every 2
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path

from eval.tournament import run_tournament
from model.heuristics import HELDOUT_STYLE_BOT, TRAIN_STYLE_BOTS
from model.inference import CKPT_DIR, REPO_ROOT
from training.leaderboard import load_leaderboard
from training.ppo import train_ppo
from training.sft import train_sft

STATE_FILE = CKPT_DIR / "campaign_state.json"


def _backbone_tag(backbone: str, no_lora: bool) -> str:
    if backbone == "full_rl_110m":
        return "110m"
    if backbone == "full_rl_28m":
        return "28m"
    if "0.5B" in backbone:
        return "05b_full" if no_lora else "qwen05b"
    slug = re.sub(r"[^A-Za-z0-9]+", "_", backbone.lower()).strip("_")
    return slug[:24] or "custom"


def _load_state(state_file: Path) -> dict:
    if not state_file.exists():
        return {"total_games": 0, "waves_done": 0, "started_at": time.time()}
    last_err = None
    for _ in range(10):
        try:
            return json.loads(state_file.read_text(encoding="utf-8"))
        except (PermissionError, OSError, json.JSONDecodeError) as exc:
            last_err = exc
            time.sleep(0.025)
    raise RuntimeError(f"Failed to read {state_file}: {last_err}") from last_err


def _save_state(st: dict, state_file: Path) -> None:
    """Atomic temp-file replacement with Windows sharing-violation retry loop."""
    state_file.parent.mkdir(parents=True, exist_ok=True)
    st["updated_at"] = time.time()
    payload = json.dumps(st, indent=2)
    fd, tmp_name = tempfile.mkstemp(dir=str(state_file.parent), prefix=".camp_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
        for attempt in range(12):
            try:
                os.replace(tmp_name, str(state_file))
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


def _cos_decay(val_start: float, val_end: float, step: float, horizon: float) -> float:
    p = min(1.0, max(0.0, step / max(1.0, horizon)))
    return val_end + (val_start - val_end) * 0.5 * (1.0 + math.cos(math.pi * p))


def _schedule_for_wave(
    start_games: int,
    wave_games: int,
    total_horizon: int,
    base_lr: float,
    min_lr: float,
    base_ent: float,
    base_kl: float,
    base_temp: float = 0.70,
    min_ent: float = 0.0001,
    min_temp: float = 0.50,
):
    """Smooth global Cosine schedule across 0 -> target_games (zero wave-boundary LR cliffs)."""
    end_games = start_games + wave_games
    mid_games = start_games + 0.5 * wave_games
    horizon = max(total_horizon, end_games, 50_000)

    lr_start = _cos_decay(base_lr, min(base_lr, min_lr), start_games, horizon)
    lr_end = _cos_decay(base_lr, min(base_lr, min_lr), end_games, horizon)
    ent_start = _cos_decay(base_ent, min(base_ent, min_ent), start_games, horizon)
    ent_end = _cos_decay(base_ent, min(base_ent, min_ent), end_games, horizon)
    kl = 0.0 if base_kl <= 0.0 else _cos_decay(base_kl, min(base_kl, 0.001), mid_games, 200_000)
    rollout_temp = _cos_decay(base_temp, min(base_temp, min_temp), mid_games, 150_000)
    # Turn off non-telescoping PBRS shaping once warm-started (>=25k games) so pure 10-turn win/loss drives US credit!
    if start_games >= 25_000:
        pbrs_s, pbrs_e = 0.0, 0.0
    else:
        pbrs_s = _cos_decay(0.50, 0.0, start_games, 25_000)
        pbrs_e = _cos_decay(0.50, 0.0, end_games, 25_000)
    h_frac = 0.25 if start_games < 50_000 else (0.10 if start_games < 200_000 else 0.05)

    return lr_start, lr_end, ent_start, ent_end, kl, rollout_temp, pbrs_s, pbrs_e, h_frac


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Day / Million-Game Full-RL Campaign")
    parser.add_argument("--backbone", type=str, default="full_rl_110m")
    parser.add_argument("--sft-games", type=int, default=1000)
    parser.add_argument("--sft-epochs", type=int, default=3)
    parser.add_argument("--waves", type=int, default=0, help="Fixed number of waves (ignored if --target-games > 0)")
    parser.add_argument("--target-games", type=int, default=0, help="Run until cumulative RL games reaches this (e.g. 1000000)")
    parser.add_argument("--start-games", type=int, default=-1, help="Optional floor to seed campaign_state total_games")
    parser.add_argument("--iters-per-wave", type=int, default=30)
    parser.add_argument("--games-per-iter", type=int, default=384)
    parser.add_argument("--batch-envs", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=512, help="Physical GPU micro-batch size")
    parser.add_argument("--grad-accum", type=int, default=16, help="Gradient accumulation steps (eff batch = batch_size * grad_accum)")
    parser.add_argument("--eval-every", type=int, default=4, help="Compute Live Elo & gate Champion every N iterations")
    parser.add_argument("--eval-pairs", type=int, default=24)
    parser.add_argument("--base-lr", type=float, default=4.5e-5)
    parser.add_argument("--min-lr", type=float, default=1.6e-5)
    parser.add_argument("--warmup-iters", type=int, default=5, help="Linear LR warmup iterations (per period when --lr-period-iters > 0)")
    parser.add_argument("--lr-period-iters", type=int, default=120, help="Iterations per damped cosine period (0 = single global cosine)")
    parser.add_argument("--lr-peak-decay", type=float, default=0.78, help="Multiplicative damping on peak LR per period")
    parser.add_argument("--lr-floor-decay", type=float, default=0.90, help="Multiplicative damping on floor LR per period")
    parser.add_argument("--lr-min-floor", type=float, default=1.0e-5, help="Hard asymptotic floor LR across late periods")
    parser.add_argument("--critic-lr-mult", type=float, default=1.0, help="LR multiplier on Asymmetric Critic & Belief heads")
    parser.add_argument("--base-ent", type=float, default=0.0010)
    parser.add_argument("--min-ent", type=float, default=0.0004)
    parser.add_argument("--ent-target", type=float, default=0.45, help="Target-hinged raw entropy floor in nats")
    parser.add_argument("--base-temp", type=float, default=1.00)
    parser.add_argument("--min-temp", type=float, default=1.00)
    parser.add_argument("--gae-gamma", type=float, default=1.0)
    parser.add_argument("--gae-lam", type=float, default=0.994)
    parser.add_argument("--clip-low", type=float, default=0.14)
    parser.add_argument("--clip-high", type=float, default=0.20)
    parser.add_argument("--kl-coef", type=float, default=0.0)
    parser.add_argument("--target-kl", type=float, default=0.03)
    parser.add_argument("--heur-frac", type=float, default=-1.0, help="Override rollout training-style fraction (-1 = automatic cosine/stage schedule)")
    parser.add_argument("--league-frac", type=float, default=0.15, help="Fraction of rollouts vs era-spaced competitive RL League")
    parser.add_argument("--explore-eps-frac", type=float, default=0.0, help="Fraction of games as paired single-side uniform-eps explorer vs clean self-play")
    parser.add_argument("--explore-eps", type=float, default=0.01, help="Uniform legal-action mixing prob on explore-eps lane")
    parser.add_argument("--explore-temp-frac", type=float, default=0.0, help="Fraction of games as paired single-side mild-temp explorer vs clean self-play")
    parser.add_argument("--explore-temp", type=float, default=1.25, help="Sampling temperature on explore-temp lane")
    parser.add_argument("--rollout-heur", type=str, default="train_styles", choices=["train_styles"] + list(TRAIN_STYLE_BOTS))
    parser.add_argument("--eval-anchor", type=str, default=HELDOUT_STYLE_BOT, choices=[HELDOUT_STYLE_BOT])
    parser.add_argument("--async-cpu-eval", action="store_true", help="Run Arena Gates in a background CPU process so GPU training never stalls")
    parser.add_argument("--rollout-workers", type=int, default=8, help="Persistent CPU workers for Ping-Pong double-buffered rollouts (0/1 = single-process)")
    parser.add_argument("--no-lora", action="store_true", help="Full fine-tuning if using an HF backbone like Qwen/Qwen2.5-0.5B")
    args = parser.parse_args()

    tag = _backbone_tag(args.backbone, args.no_lora)
    state_file = CKPT_DIR / f"campaign_state_{tag}.json"
    sft_path = str((CKPT_DIR / f"sft_{tag}.pt").relative_to(REPO_ROOT)).replace("\\", "/")
    champ_path = str((CKPT_DIR / f"rl_{tag}_champion.pt").relative_to(REPO_ROOT)).replace("\\", "/")
    latest_path = str((CKPT_DIR / f"rl_{tag}_latest.pt").relative_to(REPO_ROOT)).replace("\\", "/")
    optim_path = str((CKPT_DIR / f"rl_{tag}_latest.optim").relative_to(REPO_ROOT)).replace("\\", "/")

    if not (REPO_ROOT / sft_path).exists():
        print(f"=== Stage 1: {args.sft_games}-Game SFT Warm-Start ({args.backbone}) ===")
        is_hf_full = ("0.5B" in args.backbone or "/" in args.backbone) and args.no_lora
        train_sft(
            backbone=args.backbone,
            num_games=args.sft_games,
            epochs=args.sft_epochs,
            batch_size=64 if is_hf_full else 256,
            lr=1e-4 if is_hf_full else 3e-4,
            num_workers=16,
            out_path=sft_path,
            use_lora=not args.no_lora,
        )

    st = _load_state(state_file)
    if args.start_games >= 0 and st["total_games"] < args.start_games:
        st["total_games"] = args.start_games
        _save_state(st, state_file)

    init_ckpt = champ_path if (REPO_ROOT / champ_path).exists() else sft_path
    games_per_wave = args.iters_per_wave * args.games_per_iter
    target_waves = args.waves if args.waves > 0 else 1
    total_horizon = args.target_games if args.target_games > 0 else (target_waves * games_per_wave)

    w = 0
    while True:
        if args.target_games > 0:
            if st["total_games"] >= args.target_games:
                print(f"Target {args.target_games:,} cumulative RL games reached ({st['total_games']:,})! Campaign complete.")
                break
        elif w >= target_waves:
            break
        w += 1
        wave_num = st["waves_done"] + 1
        lr_s, lr_e, ent_s, ent_e, kl, temp, pbrs_s, pbrs_e, h_frac = _schedule_for_wave(
            start_games=st["total_games"],
            wave_games=games_per_wave,
            total_horizon=total_horizon,
            base_lr=args.base_lr,
            min_lr=args.min_lr,
            base_ent=args.base_ent,
            base_kl=args.kl_coef,
            base_temp=args.base_temp,
            min_ent=args.min_ent,
            min_temp=args.min_temp,
        )
        lr_iter_offset = 0
        if args.lr_period_iters > 0:
            # Persist `periodic_origin_games` in campaign_state so periodic cosine phase & damping
            # continue seamlessly across wave boundaries and process restarts!
            if "periodic_origin_games" not in st or st["periodic_origin_games"] is None:
                st["periodic_origin_games"] = int(st["total_games"])
                _save_state(st, state_file)
            origin_g = int(st["periodic_origin_games"])
            lr_iter_offset = max(0, (int(st["total_games"]) - origin_g) // max(1, int(args.games_per_iter)))
            lr_s, lr_e = args.base_lr, args.min_lr
        if args.heur_frac >= 0.0:
            h_frac = args.heur_frac
        lg_frac = max(0.0, min(1.0 - h_frac, args.league_frac))
        exp_eps_f = max(0.0, min(1.0 - h_frac - lg_frac, args.explore_eps_frac))
        exp_temp_f = max(0.0, min(1.0 - h_frac - lg_frac - exp_eps_f, args.explore_temp_frac))
        self_frac = max(0.0, 1.0 - h_frac - lg_frac - exp_eps_f - exp_temp_f)
        lr_mode_str = (
            f"periodic:{args.lr_period_iters}it/off{lr_iter_offset}/w{args.warmup_iters}/d{args.lr_peak_decay:.2f}/critic{args.critic_lr_mult:.1f}x"
            if args.lr_period_iters > 0
            else f"global_cos/critic{args.critic_lr_mult:.1f}x"
        )
        exp_banner = ""
        if exp_eps_f > 0.0:
            exp_banner += f"/eps:{exp_eps_f:.0%}@{args.explore_eps:.3f}"
        if exp_temp_f > 0.0:
            exp_banner += f"/temp:{exp_temp_f:.0%}@{args.explore_temp:.2f}"
        print(
            f"\n================ FULL-RL WAVE #{wave_num} (cum_games={st['total_games']:,}, "
            f"eff_mb={args.batch_size * args.grad_accum}, lr={lr_s:.2e}->{lr_e:.2e}[{lr_mode_str}], "
            f"ent={ent_s:.4f}->{ent_e:.4f}, kl={kl:.4f}, temp={temp:.2f}, pbrs={pbrs_s:.2f}->{pbrs_e:.2f}, "
            f"mix=self:{self_frac:.0%}/league:{lg_frac:.0%}{exp_banner}/{args.rollout_heur}:{h_frac:.0%}, "
            f"eval_anchor={args.eval_anchor}) ================"
        )

        def _persist_mid_wave(cum_g: int) -> None:
            st["total_games"] = max(st["total_games"], cum_g)
            _save_state(st, state_file)

        train_ppo(
            init_ckpt=init_ckpt,
            iterations=args.iters_per_wave,
            games_per_iter=args.games_per_iter,
            batch_envs=args.batch_envs,
            minibatch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=lr_s,
            lr_end=lr_e,
            warmup_iters=args.warmup_iters,
            lr_period_iters=args.lr_period_iters,
            lr_iter_offset=lr_iter_offset,
            lr_peak_decay=args.lr_peak_decay,
            lr_floor_decay=args.lr_floor_decay,
            lr_min_floor=args.lr_min_floor,
            critic_lr_mult=args.critic_lr_mult,
            kl_coef=kl,
            target_kl=args.target_kl,
            ent_coef=ent_s,
            ent_coef_end=ent_e,
            ent_target=args.ent_target,
            clip_low=args.clip_low,
            clip_high=args.clip_high,
            rollout_temp=temp,
            rolling_kl=True,
            heuristic_frac=h_frac,
            league_frac=lg_frac,
            explore_eps_frac=exp_eps_f,
            explore_eps=args.explore_eps,
            explore_temp_frac=exp_temp_f,
            explore_temp=args.explore_temp,
            rollout_heur=args.rollout_heur,
            eval_anchor=args.eval_anchor,
            pbrs_start=pbrs_s,
            pbrs_end=pbrs_e,
            start_games=st["total_games"],
            eval_every=args.eval_every,
            eval_pairs=args.eval_pairs,
            async_cpu_eval=args.async_cpu_eval,
            rollout_workers=args.rollout_workers,
            gae_gamma=args.gae_gamma,
            gae_lam=args.gae_lam,
            out_path=champ_path,
            latest_path=latest_path,
            optim_path=optim_path,
            on_progress=_persist_mid_wave,
        )

        st["waves_done"] = wave_num
        _save_state(st, state_file)
        # If latest diverged (rollback requested since wave start), restart next wave cleanly from Champion!
        init_ckpt = latest_path if (REPO_ROOT / latest_path).exists() else champ_path

        print(f"\n=== Post-Wave #{wave_num} Pure-RL Round-Robin Elo Tournament ({st['total_games']:,} total RL games) ===")
        agents = []
        league_dir = CKPT_DIR / "league"
        if league_dir.exists():
            for lp in sorted(league_dir.glob("ppo_iter_*.pt")):
                rel_lp = str(lp.relative_to(REPO_ROOT)).replace("\\", "/")
                if rel_lp not in agents:
                    agents.append(rel_lp)
        champ_src = ((load_leaderboard().get("checkpoints") or {}).get(champ_path) or {}).get("source_key")
        champ_already_listed = (champ_path in agents) or (
            bool(champ_src) and str(champ_src).replace("\\", "/") in agents
        )
        if not champ_already_listed and (REPO_ROOT / champ_path).exists():
            agents.append(champ_path)
        if len(agents) >= 2:
            run_tournament(
                agents,
                pairs=args.eval_pairs,
                batch_size=min(48, args.batch_envs),
                base_seed=200000 + wave_num * 50000,
                auto_prune=True,
            )


if __name__ == "__main__":
    main()
