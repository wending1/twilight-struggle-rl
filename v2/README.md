# Twilight Struggle RL — v2.1 Architecture (`195.67M` Hybrid Causal Time-Series + Spatial Graphormer & Post-Temporal FiLM Refiner)

> **TL;DR:** v2.1 replaces v1's HuggingFace-shaped `102M` stateless 32-step sliding-window Transformer with a **from-scratch `195.67M` Hybrid Causal Time-Series + Spatial Entity-Graphormer** (`ZERO` HuggingFace LLM dependency) that reads the **100% uncapped full game history from Turn-1 Setup through Turn-10 AR8** and feeds history-informed strategic intent back into a **Post-Temporal FiLM + Country Graphormer + Hand↔Board Refiner** (`37.3%` Spatial + Post-Temporal Readout / `62.7%` 9-Layer Causal Core).

---

## Why v2.1? (Key Upgrades Over v1)

| Dimension | v1 (`102M` Full-RL + GNN) | v2.1 (`195.67M` Hybrid Causal + Graphormer + Post-FiLM) |
|---|---|---|
| **Backbone** | 12L × 768d Qwen2 (HF dependency) | **100% Custom PyTorch** (zero HF LLM dependency) |
| **Game History Horizon** | Sliding window of last **32** actions | **100% Uncapped Full-Game Causal Stream** (Turn-1 Setup → Turn-10 AR8, dynamic RoPE) |
| **Headline History Visibility** | Simultaneous Headlines stayed `public=False` | **Clone-safe Headline Reveal Fix (`engine/fsm.py`)** + `PlayerEventCursor` retroactively emits revealed Headlines (zero pre-reveal leakage) |
| **Action Space** | 224 atomic actions (2 full passes per AR) | **774 Actions with Single-Step Joint `(Card × PlayMode)`** (`224..773` merges AR card + mode, ~20% shorter rollouts, no split GAE boundary) |
| **Board + Hand Spatial Reasoning** | 2L 64d `BoardGraphConv` (`cmat=18`, inf clamped at 10) | **6 Total Graphormer Hops (`4L` Pre + `2L` Post-Temporal History-Conditioned)** + **4 Total Hand↔Board Cross-Attention Layers (`2L` Pre + `2L` Post)** (`cmat=20`: Rule-6.1.1 AR-start `my_reach`, live `opp_reach`, smooth `log1p(inf)`) |
| **Post-Temporal Readout** | Single additive 128d pointer MLP | **History-Conditioned Multiplicative FiLM + 4 Strategy Tokens + 2L Country/Hand Refiner + 6-Mode Bilinear Dot-Product & MLP Pointers (`ptr_dim=512`)** |
| **Rollout / PPO Parity** | Re-encodes 32-step window every step | **Zero-Initialized Hole-Free KV-Cache (`step_kv`)** during rollouts (25% less KV VRAM at 9L) & **1-Pass Parallel Flash/SDPA (`forward_sequence`)** during PPO (`< 1e-5` FP32 parity, zero per-MB CUDA syncs) |
| **RL Stability & Gating** | Flat WD, plain GAE on explore probes | **Decoupled AdamW (`wd=0` on Norms/QK-Norm/Biases/Embeds)**, **exact behavior `log μ` + V-trace GAE trace-cutting**, **per-macrobatch clean KL early-stop**, **`vf_clip=0.20` (`vf_coef=0.25`)**, **2-stage 80g Global Bradley-Terry Elo gate** anchored to frozen v1 Champion |

---

## Rebalanced Parameter Allocation (`195,672,488` Parameters)

```text
1. Pre-Temporal SpatialBoardHandEncoder (36.64M — 18.7%)
   • 4L × 512d CountryGraphormerLayer (8 heads × 64d, SwiGLU 1664)
       - Off-diagonal true-topology PNA/GIN: [self || a_norm_off @ h || sparse_max || a_sum @ h] + deg_norm
       - Global 84×84 Graphormer Self-Attn with QK-Norm + 12-bucket (shortest-path hop 0..5 × same-region) bias
   • CardEntityEncoder (110 × 512, exact 1-to-1 warm-init from v1 card_semantic_embed — zero HF download)
   • 2L × 512d ContextCrossSelfLayer (28 queries [2 global/aux, 7 regions, 3 eras, 16 live cards] ↔ 84 countries)
   • Multi-scale pool -> x_dec[1024] + tok_type=DECISION

2. Uncapped Causal Time-Series Core (122.70M — 62.7%)
   • 9L × 1024d Pre-RMSNorm Causal Transformer (16 heads × 64d, QK-Norm, Dynamic RoPE, SwiGLU 3072)
   • Interleaves all visible Action-Event tokens (both sides, Setup → Turn 10) with per-decision x_dec tokens
   • 25% smaller KV-cache than 12L (~4.5 GB for 64 concurrent 1024-token games)

3. Post-Temporal History-Conditioned Spatial+Hand Refiner (28.07M — 14.3%)
   • Breaks the single-vector x_dec bottleneck!
   • Multiplicative FiLM gates (1 + gamma, beta) from h_dec[1024] into all 84 countries & 110 cards + 4 Strategy Tokens
   • 2L × 512d PostCountryGraphormerLayer (countries cross-attend to [4 strategy tokens || 16 live cards] + PNA/GIN + Graphormer)
   • 2L × 512d History-Conditioned Hand↔Board Cross-Attention over the history-refined 84 countries
   • Residual strategy consensus fusion -> h_final[1024]

4. Rich Bilinear + FiLM Output Heads & Embeddings (8.26M — 4.2%)
   • Country Entity Pointer (110..193): scaled bilinear dot-product + FiLM MLP (ptr_dim=512)
   • 6-Mode Joint (Card × PlayMode) + Single-Card Pointer (0..109 & 224..773): 6 distinct mode queries + MLP
   • Strict FP32 ActionClearanceLayer (100% legal distribution, exact 0.0 gradient on illegal actions)
   • Asymmetric Privileged Critic V(s) (critic_lr_mult=1.0, vf_clip=0.20, value_scale=2.0) + 110-Card Belief Head

Summary Split: 72.97M (37.3%) Spatial + Post-Temporal Readout  |  122.70M (62.7%) Uncapped Causal Core
```

---

## Core Technical Highlights

1. **Exact Rule-6.1.1 Board Matrix (`cmat = 20`, `v2/vectorizer.py`):**
   - `log1p(inf) / log1p(12)` & `tanh(diff / 6)` (separates 10 vs. 14 influence without hard clamping).
   - Col `18` (`my_ar_reach`) snapshots exact GMT Rule-6.1.1 `dec.meta["started_with_influence"]`; Col `19` (`opp_reach`) gives live opponent 1-hop reachability.
2. **Exact Chain-Rule v1 → v2 Streaming Distillation (`v2/distill.py`):**
   - Distills frozen v1 Elo `1868` Champion (`checkpoints/rl_110m_champion.pt`) using exact chain-rule factorization $P_{\text{v2}}(c, m \mid s) = P_{\text{v1}}(c \mid s) \cdot P_{\text{v1}}(m \mid s, c)$ on `CHOOSE_AR_CARD`, 50/50 blended teacher+terminal critic targets, and ground-truth opponent-hand belief targets.
3. **Principled Off-Policy Exploration & Sequence PPO (`v2/rollout.py`, `v2/ppo.py`):**
   - Exact behavior `log μ(a | s)` for paired `explore_eps` / `explore_temp` games + exact **V-trace GAE trace-cutting** $c_t = \min(1, \pi_{\text{old}}/\mu)$ so Turn-5 random blunders never poison Turn-1 clean moves.
   - Standard `[0.50, 2.00]` PPO clip + `log_ratio.clamp(-20.0, 2.0)` (**NO Dual-Clip**), `vf_clip=0.20` (`vf_coef=0.25`, `critic_lr_mult=1.0`), instantaneous per-macrobatch clean KL early-stop, decoupled AdamW (`wd=0.0` on Norms/QK-Norm/Biases/Embeddings), and 5-iter LR warmup after 2-strike rollback.
   - **2-Stage 80-Game Promotion Gate** (`>=55%` on 40g → confirm on +40g, promote if `>=56.25%` + safety guards) + **Global Bradley-Terry Elo (`eval/elo.py`)** anchored to the frozen v1 Champion so `V2Top3League` ranks by true Elo rather than collapsing into FIFO.

---

## Quick Start

```bash
# 1. Run all unit, parity & audit regression tests (56 tests: 44 v1 + 12 v2)
python -m pytest -v tests/

# 2. Distill frozen v1 Champion into v2.1 (~195.67M) & benchmark head-to-head vs v1
python -m v2.distill \
  --teacher checkpoints/rl_110m_champion.pt \
  --save checkpoints/v2_200m/distill_v2_200m.pt \
  --waves 5 --games-per-wave 512 --epochs-per-wave 2 \
  --batch-envs 64 --mb-trajs 6 --grad-accum 6 --eval-pairs 20

# 3. Launch v2.1 Sequence-PPO RL Campaign (isolated under checkpoints/v2_200m/)
python -m v2.run_campaign \
  --init-ckpt checkpoints/v2_200m/distill_v2_200m.pt \
  --save-dir checkpoints/v2_200m \
  --v1-benchmark checkpoints/rl_110m_champion.pt --v1-anchor-elo 1868.0 \
  --games-per-iter 384 --batch-envs 64 --mb-trajs 6 --grad-accum 6 \
  --base-lr 3.0e-5 --min-lr 1.0e-5 --eval-every 4 --eval-pairs 20
```
