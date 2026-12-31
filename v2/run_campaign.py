"""CLI Launcher for Twilight Struggle v2 (~200M Hybrid Causal + Graphormer) RL Campaign."""

from __future__ import annotations

import argparse

from v2.ppo import V2CampaignConfig, run_v2_ppo_campaign


def main() -> None:
    p = argparse.ArgumentParser(description="Run Twilight Struggle v2 ~200M Sequence-PPO Campaign.")
    p.add_argument("--init-ckpt", type=str, default="checkpoints/v2_200m/distill_v2_200m.pt")
    p.add_argument("--save-dir", type=str, default="checkpoints/v2_200m")
    p.add_argument("--v1-benchmark", type=str, default="checkpoints/rl_110m_champion.pt")
    p.add_argument("--target-games", type=int, default=1_000_000)
    p.add_argument("--games-per-iter", type=int, default=384)
    p.add_argument("--batch-envs", type=int, default=64)
    p.add_argument("--mb-trajs", type=int, default=6)
    p.add_argument("--grad-accum", type=int, default=6)
    p.add_argument("--ppo-epochs", type=int, default=1)
    p.add_argument("--base-lr", type=float, default=3.0e-5)
    p.add_argument("--min-lr", type=float, default=1.0e-5)
    p.add_argument("--warmup-iters", type=int, default=5)
    p.add_argument("--lr-period-iters", type=int, default=90)
    p.add_argument("--ent-coef", type=float, default=0.0030)
    p.add_argument("--ent-target", type=float, default=0.50)
    p.add_argument("--vf-coef", type=float, default=0.25)
    p.add_argument("--vf-clip", type=float, default=0.20)
    p.add_argument("--target-kl", type=float, default=0.06)
    p.add_argument("--league-frac", type=float, default=0.05)
    p.add_argument("--explore-eps-frac", type=float, default=0.05)
    p.add_argument("--explore-eps", type=float, default=0.01)
    p.add_argument("--explore-temp-frac", type=float, default=0.05)
    p.add_argument("--explore-temp", type=float, default=1.25)
    p.add_argument("--eval-every", type=int, default=4)
    p.add_argument("--eval-pairs", type=int, default=20)
    p.add_argument("--v1-anchor-elo", type=float, default=1868.0)
    p.add_argument("--v1-bench-every-gates", type=int, default=2)
    p.add_argument("--max-iters", type=int, default=0)
    p.add_argument("--no-grad-ckpt", action="store_true")
    args = p.parse_args()

    cfg = V2CampaignConfig(
        init_ckpt=args.init_ckpt,
        save_dir=args.save_dir,
        v1_benchmark_ckpt=args.v1_benchmark,
        target_games=args.target_games,
        games_per_iter=args.games_per_iter,
        batch_envs=args.batch_envs,
        mb_trajs=args.mb_trajs,
        grad_accum=args.grad_accum,
        ppo_epochs=args.ppo_epochs,
        base_lr=args.base_lr,
        min_lr=args.min_lr,
        warmup_iters=args.warmup_iters,
        lr_period_iters=args.lr_period_iters,
        ent_coef=args.ent_coef,
        ent_target=args.ent_target,
        vf_coef=args.vf_coef,
        vf_clip=args.vf_clip,
        target_kl=args.target_kl,
        league_frac=args.league_frac,
        explore_eps_frac=args.explore_eps_frac,
        explore_eps=args.explore_eps,
        explore_temp_frac=args.explore_temp_frac,
        explore_temp=args.explore_temp,
        eval_every=args.eval_every,
        eval_pairs=args.eval_pairs,
        v1_anchor_elo=args.v1_anchor_elo,
        v1_bench_every_gates=args.v1_bench_every_gates,
        grad_checkpointing=not args.no_grad_ckpt,
        max_iters=args.max_iters,
    )
    run_v2_ppo_campaign(cfg)


if __name__ == "__main__":
    main()
