# Twilight Struggle RL — v2 Architecture (`202.19M` Hybrid Causal Time-Series + Spatial Entity-Graphormer)

> **TL;DR:** v2 replaces v1's HuggingFace-shaped `102M` stateless 32-step sliding-window Transformer with a **from-scratch `202.19M` Hybrid Causal Time-Series + Spatial Entity-Graphormer** (`ZERO` HuggingFace LLM dependency) that reads the **100% uncapped full game history from Turn-1 Setup through Turn-10 AR8** via a hole-free incremental KV-cache during rollouts and 1-pass-per-game parallel Flash/SDPA causal attention during training.

---

## Why v2? (Key Upgrades Over v1)

| Dimension | v1 (`102M` Full-RL + GNN) | v2 (`202.19M` Hybrid Causal + Graphormer) |
|---|---|---|
| **Backbone** | 12L × 768d Qwen2 (HF dependency) | **100% Custom PyTorch** (zero HF LLM dependency) |
| **Game History Horizon** | Sliding window of last **32** actions (forgets Turn-1 openings, earlier headlines & playstyles) | **100% Uncapped Full-Game Causal Stream** (Turn-1 Setup → Turn-10 AR8, dynamic RoPE — even 100-turn games never truncate!) |
| **Headline History Visibility** | Simultaneous Headlines logged `public=False` and never flipped after reveal | **Clone-safe Headline Reveal Fix (`engine/fsm.py`)** + `PlayerEventCursor` retroactively emits opponent Headlines the instant they reveal (zero pre-reveal leakage) |
| **Action Space** | 224 atomic actions (2 full passes per AR: `CHOOSE_AR_CARD` → `CHOOSE_PLAY_MODE`) | **774 Actions with Single-Step Joint `(Card × PlayMode)`** (`224..773` merges AR card + play mode into 1 decision, ~20% shorter rollouts, no split GAE boundary) |
| **Board Spatial Encoder** | 2-layer 64d `BoardGraphConv` (`cmat=18`, influence clamped at `10.0`) | **4-layer 512d Country Graphormer + Off-Diag PNA/GIN** (`cmat=20`: exact Rule-6.1.1 AR-start `my_reach`, live `opp_reach`, smooth uncapped `log1p(inf)/log1p(12)`, 84×84 shortest-path distance + same-region attention bias) |
| **Hand ↔ Board Reasoning** | Mean-pooled hand vector concatenated to prefix tokens | **2-layer 512d Bidirectional Hand-to-Board Cross-Attention** (up to 16 live hand/China/resolving/known cards + 7 regions + 3 war eras cross-attending to all 84 countries, then enriching card pointer embeddings) |
| **Rollout / PPO Parity** | Re-encodes full 32-step window from scratch on every step | **Hole-Free Vectorized KV-Cache (`step_kv`)** during rollouts & **1-Pass Parallel Causal Forward (`forward_sequence`)** during PPO — verified `< 1e-5` FP32 (`approx_kl < 1e-6` BF16) parity |
| **Serialization** | `.pt` / `.safetensors` | **100% Pickle-Free** `.safetensors` and `torch.load(..., weights_only=True)` `.pt` with Windows-safe atomic replace |

---

## Architecture Breakdown (`202,194,024` Parameters)

```text
At each decision t for player p:
  1. New visible events since t-1 (both sides, incl. retroactively revealed Headlines)
       └─► EventEmbedding (action_id 0..773 + rel_side + turn + ar + dec_type + tok_type=EVENT)
  2. Current exact observation state_vec[3856] (cmat[84,20], kmat[110,16], rmat[7,14], global, effects, aux, turn_hist)
       └─► SpatialBoardHandEncoder (34.28M):
             • 4L × 512d CountryGraphormerLayer (8 heads × 64d, SwiGLU 1408)
                 - Off-diagonal true-topology PNA/GIN: [self || a_norm_off @ h || sparse_max || a_sum @ h] + deg_norm
                 - Global 84×84 Graphormer Self-Attn with QK-Norm + 12-bucket (shortest-path hop 0..5 × same-region) bias
             • CardEntityEncoder (110 × 512, warm-initialized from v1 card_semantic_embed — zero HF download)
             • 2L × 512d ContextCrossSelfLayer:
                 - 28 queries [2 global/aux, 7 regions, 3 war eras, up to 16 live hand/active/known cards]
                 - Cross-Attn to all 84 Country Graphormer nodes + masked Self-Attn across all 28 queries
                 - Residual scatter_add of live card embeddings back into k_emb[110, 512]
             • Multi-scale pooling -> x_dec[1024] + tok_type=DECISION
  3. Interleaved Causal Stream [e_0, ..., x_dec(0), e_..., x_dec(t)] (uncapped length L)
       └─► 12L × 1024d Causal Time-Series Core (163.60M):
             • Pre-RMSNorm (FP32 compute), 16 heads × 64d, QK-Norm, Dynamic RoPE, SwiGLU (3072)
             • Rollout/Eval: step_kv(...) with zero-initialized hole-free dynamic KVCache
             • Distill/PPO:  forward_sequence(...) with Flash/SDPA is_causal=True (O(L) memory)
  4. Full-Resolution Output Heads (4.31M):
       • Base Policy Linear (1024 -> 774)
       • Country Entity Pointer (110..193) over [c_emb(512) || cmat(20) || legal(1)]
       • 6-Channel Joint (Card × PlayMode) + Single-Card Pointer (0..109 & 224..773) over [k_emb(512) || kmat(16) || legal(6)]
       • Strict FP32 ActionClearanceLayer (100% legal distribution, exact 0.0 gradient on illegal actions)
       • Asymmetric Privileged Critic V(s) (critic_lr_mult = 1.0, value_scale = 2.0)
       • Auxiliary 110-Card Opponent-Hand Belief Head
```

---

## Core Technical Details

### 1. Exact Rule-6.1.1 Board Matrix (`cmat = 20`, `v2/vectorizer.py`)
- **Cols `0..2` (Smooth Uncapped Influence):** `log1p(my_inf) / log1p(12)`, `log1p(opp_inf) / log1p(12)`, and `tanh((my_inf - opp_inf) / 6.0)` — smoothly separates 10 vs. 14 influence in critical Europe/Middle East standoffs without v1's hard `/ 10.0` clamp.
- **Col `18` (`my_ar_reach`):** Exact GMT Rule-6.1.1 1-hop reachability computed from `dec.meta["started_with_influence"]` whenever mid-AR `PLACE_INFLUENCE` is active (prevents GNN layers from hallucinating multi-hop placement access through a country entered earlier in the same AR).
- **Col `19` (`opp_reach`):** Live 1-hop opponent reachability (self, superpower-adjacent, or adjacent to opponent presence).

### 2. Joint `(Card × PlayMode)` 774-Action Space (`v2/action_space.py`)
- **`0..109`**: Single-card selection (Headline, Quagmire/Bear Trap escape discard, Blockade, SALT, Ask Not, etc.).
- **`110..193`**: 84-country selection (Setup, Influence, Coup, Realignment, Event targets).
- **`194..223`**: Meta actions (`199` Influence / `200` Coup / `201` Realign, `202` Confirm/Pass, `203/204` Yes/No, Regions, DEFCON). Keeping `CHOOSE_OP_TYPE` (`N = 3`) separate preserves concentrated gradients for Realignment vs. Coup vs. Influence and handles free-Op events uniformly.
- **`224..773`**: `5 × 110 = 550` joint AR actions (`224 + mode_slot * 110 + card_idx`) for `Event`, `Ops`, `Ops (Opp Event 1st)`, `Ops (Opp Event After)`, and `Space Race`.

### 3. Exact Chain-Rule v1 → v2 Streaming Distillation (`v2/distill.py`)
Instead of cold-starting from heuristic SFT (which had `0.0%` Realignment labels in v1), v2 distills directly from a frozen high-Elo v1 champion (`checkpoints/rl_110m_champion.pt`, Pure-RL Elo `1854`) with exact chain-rule factorization on every `CHOOSE_AR_CARD` decision:
$$P_{\text{v2}}(c, m \mid s) = P_{\text{v1}}(c \mid s) \cdot P_{\text{v1}}(m \mid s, c)$$
- Non-AR steps (`0..223`) copy exact `P_v1(a | s)`.
- Critic targets blend 50% teacher privileged `V_v1(s)` + 50% exact zero-sum terminal return; Belief head trains directly on ground-truth opponent hand bits.
- Streaming waves keep system RAM `< 4 GB` while training on fresh games every wave.

### 4. Sequence-Batched Masked PPO & Single-GPU RTX 3090 Profile (`v2/ppo.py`)
- **Clean, zero-legacy PPO:** Standard `[0.50, 2.00]` clipping (`log_ratio <= 4.0`, **NO Dual-Clip**), plain unmasked MSE critic (`critic_lr_mult = 1.0`), hinged branching-aware entropy (`ent_target = 0.50`), clean-only Schulman k3 `pkl` (zero per-microbatch CUDA syncs), damped multi-period cosine LR, Top-3 RL Champion League, 2-strike severe-drift rollback, and periodic head-to-head benchmarking directly against the frozen v1 `1854` Champion via `run_v2_arena`.
- **Verified RTX 3090 (24 GB) Peak VRAM:**
  - Sequence PPO backward (`mb_trajs = 6`, `grad_accum = 6`, `grad_checkpointing = True`): **~12.9 GB**
  - Batched KV-Cache Rollouts (`batch_envs = 64`, compact league `opp_cache`, sequential K-then-V linear `+256` growth): **~13.5 GB**

---

## Module Layout

```text
v2/
  action_space.py   # 774-action Joint (Card x PlayMode) masks & atomic step_env_v2
  vectorizer.py     # cmat=20 Rule-6.1.1 vectorizer & lossless PlayerEventCursor
  model.py          # 202.19M TwilightStruggleV2Policy, Graphormer, KVCache, step_kv & forward_sequence
  rollout.py        # Batched GPU KV-cache rollout collector & universal v2-vs-v2/v1/bot Arena
  distill.py        # Streaming exact chain-rule v1 -> v2 distillation pipeline
  ppo.py            # Sequence-batched Masked PPO trainer, Top-3 League & 2-strike rollback
  run_campaign.py   # CLI launcher for v2 RL campaigns
tests/
  test_v2_architecture.py  # 11 targeted v2 unit, parity, non-leakage & audit regression tests
```

---

## Quick Start

```bash
# 1. Run all unit & parity tests (55 tests: 44 v1 + 11 v2)
python -m pytest -v tests/

# 2. Distill frozen v1 Champion into v2 (~202M) & benchmark head-to-head vs v1
python -m v2.distill \
  --teacher checkpoints/rl_110m_champion.pt \
  --save checkpoints/v2_200m/distill_v2_200m.pt \
  --waves 5 --games-per-wave 512 --epochs-per-wave 2 \
  --batch-envs 64 --mb-trajs 6 --grad-accum 6 --eval-pairs 20

# 3. Launch v2 Sequence-PPO RL Campaign (isolated under checkpoints/v2_200m/)
python -m v2.run_campaign \
  --init-ckpt checkpoints/v2_200m/distill_v2_200m.pt \
  --save-dir checkpoints/v2_200m \
  --v1-benchmark checkpoints/rl_110m_champion.pt \
  --games-per-iter 384 --batch-envs 64 --mb-trajs 6 --grad-accum 6 \
  --base-lr 3.0e-5 --min-lr 1.0e-5 --eval-every 4 --eval-pairs 20
```
