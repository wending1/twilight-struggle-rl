# Twilight Struggle RL

End-to-end **from-scratch Reinforcement Learning** engine, **v2.1 `196M` Hybrid Causal Time-Series + Spatial Graphormer & Post-Temporal FiLM Refiner** ([`v2/README.md`](v2/README.md)), **v1 `102M` GNN + Qwen2** Masked PPO trainer, and interactive **Web Command Board & Steam Companion Advisor** for **Twilight Struggle** (Deluxe Edition + 7 Optional Cards = 110 cards, US +2 handicap).

> **Note:** This repository contains source code, unit tests, and the interactive web UI only (no binary `.pt`/`.optim` checkpoint files are checked in).

## Key Highlights

- **v2.1 `196M` Hybrid Causal Time-Series + Spatial Graphormer (`v2/`, see [`v2/README.md`](v2/README.md)):**
  - **100% Custom Architecture (Zero HF LLM Dependency, `37.3%` Spatial+Readout / `62.7%` Causal Core):** 4L 512d Pre-Temporal Country Graphormer + 2L Hand↔Board Cross-Attention (`cmat=20` Rule-6.1.1 reachability & smooth `log1p(inf)`), 9L × 1024d uncapped Causal Time-Series Core (`RoPE`, `QK-Norm`, `SwiGLU`), and a 2L+2L Post-Temporal History-Conditioned FiLM + Graphormer + Hand↔Board Refiner feeding 6-mode Bilinear+FiLM Entity Pointers.
  - **Full Uncapped Game History + Headline Reveal Fix:** Streams every visible action from Turn-1 Setup through Turn-10 AR8 (including retroactively revealed Headlines) via hole-free incremental KV-cache during rollouts and 1-pass parallel causal Flash/SDPA during Sequence PPO (`< 1e-5` FP32 parity, zero per-MB CUDA syncs).
  - **774-Action Joint `(Card × PlayMode)`, V-Trace Off-Policy Exploration & Global BT Elo Gate:** Exact chain-rule v1→v2 distillation, decoupled AdamW weight decay, exact behavior `log μ` + V-trace GAE trace-cutting, per-macrobatch clean KL early-stop, `vf_clip=0.20`, and 2-stage 80-game Global Bradley-Terry Elo gating.

- **Complete 110-Card Twilight Struggle Engine (`engine/`):** Exact 84-country adjacency graph, Early/Mid/Late War decks, 48 persistent effect flags, Space Race, MilOps, DEFCON traps, reshuffle & strict 110-card conservation, atomic decision-stack FSM, and a single-source-of-truth 224-action legal mask.
- **102M Full-RL + GNN Architecture (`model/hf_policy.py`):** 12-layer × 768d Qwen2 backbone (100% trainable FP32 master weights, BF16 autocast, fused `F.rms_norm`, zero LoRA) + 84-country `BoardGraphConv` GNN + pure entity-aligned Country/Card Pointer Heads + Asymmetric Privileged MSE Critic + Zone-5 Unseen-Card Belief Head + `ActionClearanceLayer` (zero hardcoded strategy rules in RL).
- **High-Throughput Single-GPU League PPO (`training/`):**
  - Persistent `PingPongRolloutPool` (multi-process zero-copy `SharedMemory` workers overlapped with batched GPU inference via Selective-BF16-Linear rollout shadow policy).
  - Macro-batch gradient accumulation (`eff_mb = 8,192`), Damped Multi-Period Cosine LR with `2×` Asymmetric Critic/Belief Head LR, branching-aware hinged analytical entropy, and a clean **Top-3 Elo League** (95% self-play / 5% league).
  - Non-blocking background CPU 3-stage Elo gates (`eval/async_gate.py`) calibrated via Global Joint Bradley-Terry Elo (`eval/elo.py`) against 5 distinct style bots and a strictly held-out Grandmaster benchmark (`heldout_gm`, 0% in training).
- **Interactive Board, Steam Companion Mode & Live Dashboard (`server/`, `web/`):**
  - Play against RL/heuristic bots or mirror a live Steam game with 32-sample belief-weighted Monte-Carlo value evaluation, manual die/card injection, and 60-step Undo/Redo at `/`.
  - Live training metrics, ranked Global BT Elo leaderboard, 9D Playstyle breakdown, and interactive Markdown game trace viewer at `/dashboard`.

## Repository Layout

```text
engine/
  board.py          # 84 countries, canonical adjacency graph, regions, stability, SVG coords
  cards.py          # All 110 Deluxe + Optional cards (Early / Mid / Late War)
  state.py          # GameState, 48 persistent effect flags, deep-copy clone, 110-card conservation
  rules.py          # Scoring, ops modifiers, coups, realignments, Space Race, reshuffle, NORAD
  events.py         # All 110 card event scripts & sub-decision handlers
  fsm.py            # Atomic decision-stack FSM & single-source-of-truth 224-action legal mask
encoding/
  action_space.py   # Fixed 224-action atomic vocabulary
  vectorizer.py     # Pure-NumPy actor vectorizer, privileged critic extra & action-history encoder
model/
  hf_policy.py      # BoardGraphConv + 18-token Prefix Adapter + Qwen2 + Entity Pointers + Asymmetric Critic
  heuristics.py     # 5 v4 training-style bots + strictly held-out Grandmaster benchmark (`heldout_gm`)
  inference.py      # Shared batched GPU/CPU inference & mtime-aware CheckpointManager
training/
  common.py         # Backbone factory, supervised loss & paired US/USSR mirror mode assignment
  rewards.py        # Zero-sum terminal rewards, VP margin shaping & telemetry helpers
  sft.py            # Parallel heuristic SFT warm-start
  rollout_pool.py   # Zero-copy SharedMemory Ping-Pong multi-process rollout pool
  ppo.py            # Top-3 League Self-Play Masked PPO (periodic LR, 2x critic LR, macro-batching, pinned H2D)
  leaderboard.py    # Atomic cross-process leaderboard store & Top-3 Elo checkpoint pruner
  run_long_campaign.py # Crash-safe million-game campaign launcher
eval/
  elo.py            # Unified Laplace-smoothed Global Joint Bradley-Terry Elo engine
  arena.py          # Batched paired US/USSR mirror evaluator (`temp = 1.0`)
  async_gate.py     # Background CPU 3-stage gating evaluator (zero GPU stall)
  tournament.py     # Round-Robin tournament & Head-to-Head matrix
  replay.py         # Non-mutating Turn-by-Turn Markdown match transcript generator
server/ & web/
  app.py            # Thread-safe CPU FastAPI server (`/` Command Board & Steam Companion, `/dashboard`)
  index.html        # Interactive 84-country Cold War SVG board, Advisor bar & 60-step Undo/Redo
  dashboard.html    # Live Elo curve, ranked leaderboard & Game Trace Inspector
tests/
  test_prototype.py           # Core engine & policy smoke tests
  test_audit_regressions.py   # Rules, 110-card conservation, non-leakage, PPO/Elo/server regressions
  test_rollout_pool.py        # Bit-for-bit PingPongRolloutPool equivalence tests
  test_lr_and_oom_guard.py    # Damped periodic LR, 2x critic LR migration & fast-scatter tests
  test_v2_architecture.py     # v2 Headline reveal, Joint AR, Rule-6.1.1, KV-vs-Parallel parity & audit tests
v2/                           # Custom 202M Hybrid Causal Time-Series + Spatial Graphormer (see v2/README.md)
```

## Quick Start

```bash
# 1. Install dependencies (install PyTorch matching your CUDA version first if using a GPU)
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Run the full test suite (56 tests: 44 v1 + 12 v2)
python -m pytest -v tests/

# 3. Launch the interactive Board & Steam Companion (/) + Live Dashboard (/dashboard)
python -m uvicorn server.app:app --host 127.0.0.1 --port 8000

# 4. Train a 102M Full-RL+GNN agent with Ping-Pong Rollouts & Async CPU Elo Gating
python -m training.run_long_campaign \
  --backbone full_rl_110m --target-games 1000000 \
  --iters-per-wave 2000 --games-per-iter 768 --batch-envs 768 \
  --rollout-workers 16 --batch-size 512 --grad-accum 16 \
  --eval-every 4 --eval-pairs 20 --async-cpu-eval \
  --heur-frac 0.0 --league-frac 0.05 --rollout-heur train_styles --eval-anchor heldout_gm \
  --base-lr 4.2e-5 --min-lr 1.5e-5 --warmup-iters 5 --lr-period-iters 90 \
  --critic-lr-mult 2.0 --base-ent 0.0035 --min-ent 0.0020 --ent-target 0.50 \
  --clip-low 0.50 --clip-high 1.00 --kl-coef 0.0 --target-kl 0.25
```

## Disclaimer

*Twilight Struggle* is a board game designed by Ananda Gupta and Jason Matthews and published by GMT Games. This project is an independent, non-commercial research and reinforcement learning implementation.

## License

MIT — see [LICENSE](LICENSE).
