"""Twilight Struggle v2: Custom ~200M Hybrid Causal Time-Series + Spatial Entity-Graphormer.

Architecture (ZERO HuggingFace LLM dependency, 100% trainable FP32 master weights, BF16 autocast):
  1. Spatial Board-Hand Encoder (~30M):
       - 4-layer 512d Country Graphormer + True-Topology Off-Diagonal PNA/GIN over exact 84-country map
         (`cmat = 20` with Rule-6.1.1 AR-start `my_reach`, live `opp_reach`, smooth `log1p(inf)`):
         * Local PNA/GIN: `[self || a_norm_off @ h || sparse_max_nb || a_sum @ h]` + `deg_norm`
         * Global Map Self-Attention with QK-Norm + learned 84x84 shortest-path distance & same-region bias
       - CardEntityEncoder (`110 x 512`, optionally warm-initialized from v1 `card_semantic_embed`)
       - 2-layer 512d Bidirectional Hand-to-Board Cross-Attention + Context Self-Attention
         (2 global/decision + 7 regions + 3 war eras + up to 16 live hand/resolving/known cards
          cross-attending to all 84 country nodes, then enriching live card embeddings for pointer heads)
  2. Full Uncapped Causal Time-Series Core (~164M):
       - 12-layer x 1024d Pre-RMSNorm Causal Transformer (16 heads x 64d, RoPE, QK-Norm, SwiGLU 3072)
       - Interleaves compact visible Action-Event Tokens (Turn-1 Setup -> Turn-10 AR8, both sides,
         including retroactively revealed Headlines) with exact per-decision Spatial Board-Hand Tokens.
       - Supports BOTH:
         * `forward_sequence(...)`: 1-pass-per-game parallel Flash/SDPA causal forward (PPO & distillation)
         * `step_kv(...)`: Hole-free vectorized incremental KV-cache decoding (exact 0.0 FP32 parity!)
  3. Full-Resolution Output Heads (~6M):
       - Country Entity Pointer (`110..193`)
       - 6-Channel Joint `(Card x PlayMode)` + Single-Card Pointer (`0..109` & `224..773`)
       - FP32 `ActionClearanceLayer` (100% legal action distribution, zero gradient on illegal actions)
       - Asymmetric Privileged Critic `V(s)` (`value_scale = 2.0`)
       - Auxiliary 110-Card Opponent-Hand Belief Head
"""

from __future__ import annotations

import copy
import json
import math
import os
import tempfile
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from encoding.action_space import COUNTRY_ACTION_OFFSET
from encoding.vectorizer import (
    BASE_CRITIC_EXTRA_DIM,
    CARD_FEAT_DIM,
    DECISION_AUX_DIM,
    EFFECTS_DIM,
    GLOBAL_DIM,
    OPP_MODE_DIM,
    REGION_FEAT_DIM,
    TURN_PLAY_HIST_DIM,
)
from engine.board import (
    ADJACENCY,
    COUNTRIES,
    NUM_COUNTRIES,
    REGION_COUNTRIES,
    SE_ASIA_COUNTRIES,
    Region,
)
from engine.cards import EARLY_WAR_DECK_IDS, LATE_WAR_DECK_IDS, MID_WAR_DECK_IDS, NUM_CARDS
from model.hf_policy import ActionClearanceLayer, _sanitize_for_json
from v2.action_space import JOINT_AR_OFFSET, NUM_ACTIONS_V2, NUM_JOINT_MODES
from v2.vectorizer import ACTOR_STATE_DIM_V2, COUNTRY_FEAT_DIM_V2, SCHEMA_V2

# Fixed max live card slots fed into Hand-to-Board Cross-Attention (covers 100% of max hand + China + active + known)
NUM_LIVE_CARD_SLOTS = 16
NUM_DECISION_TYPES = 14


def atomic_replace(tmp_path: str, dst_path: str, attempts: int = 12) -> None:
    """Windows-safe atomic file replace with brief PermissionError retry on transient file locks."""
    last_err: Optional[OSError] = None
    for attempt in range(attempts):
        try:
            os.replace(tmp_path, dst_path)
            return
        except PermissionError as exc:
            last_err = exc
            time.sleep(0.05 * (attempt + 1))
    assert last_err is not None
    raise last_err


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x.float(), (weight.shape[0],), weight.float(), eps).to(dtype=x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms_norm(x, self.weight, self.eps)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.gate_up = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class RotaryEmbedding(nn.Module):
    """Exact RoPE with dynamic length growth (zero truncation even for 100-turn games!)."""

    def __init__(self, head_dim: int, max_seq_len: int = 4096, base: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0
        self.head_dim = head_dim
        self.base = float(base)
        inv_freq = 1.0 / (self.base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device=device))
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def get_cos_sin(
        self, positions: torch.Tensor, dtype: torch.dtype, max_pos: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        req_pos = int(max_pos) if max_pos is not None else (int(positions.max().item()) + 1 if positions.numel() > 0 else 1)
        if req_pos > self.cos_cached.shape[0] or self.cos_cached.device != positions.device:
            new_len = max(req_pos, self.cos_cached.shape[0] * 2 if req_pos > self.cos_cached.shape[0] else self.cos_cached.shape[0])
            self._build_cache(new_len, device=positions.device)
        cos = self.cos_cached[positions].to(dtype=dtype)
        sin = self.sin_cached[positions].to(dtype=dtype)
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat([-x[..., d2:], x[..., :d2]], dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, S, D], cos/sin: [B, 1, S, D] or [1, 1, S, D]
    return (x * cos) + (_rotate_half(x) * sin)


def _build_map_topology_tensors() -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """Precompute exact 84-country Twilight Struggle graph buffers (all off-diagonal, zero self redundancy)."""
    adj_off = torch.zeros((NUM_COUNTRIES, NUM_COUNTRIES), dtype=torch.float32)
    edge_src: List[int] = []
    edge_dst: List[int] = []
    for u in range(NUM_COUNTRIES):
        for v in ADJACENCY[u]:
            adj_off[u, v] = 1.0
            edge_src.append(v)
            edge_dst.append(u)
    deg_off = adj_off.sum(dim=1, keepdim=True).clamp_min(1.0)
    a_norm_off = adj_off / deg_off
    a_sum = adj_off / 4.0
    deg_norm = deg_off / deg_off.max().clamp_min(1.0)

    # Exact shortest-path hop distance (0..5) + same-region indicator -> 12 structural attention bias buckets
    # Computed in pure Python ints so `with torch.device("meta"):` works cleanly!
    dist_rows = [[5] * NUM_COUNTRIES for _ in range(NUM_COUNTRIES)]
    for src in range(NUM_COUNTRIES):
        dist_rows[src][src] = 0
        q: deque[int] = deque([src])
        while q:
            u = q.popleft()
            du = dist_rows[src][u]
            if du >= 5:
                continue
            for v in ADJACENCY[u]:
                if dist_rows[src][v] > du + 1:
                    dist_rows[src][v] = du + 1
                    q.append(v)

    dist_mat = torch.tensor(dist_rows, dtype=torch.long)
    regions = torch.tensor([int(c.region) for c in COUNTRIES], dtype=torch.long)
    same_reg = (regions.unsqueeze(1) == regions.unsqueeze(0)).long()
    bias_bucket = dist_mat * 2 + same_reg  # 0..11

    return (
        a_norm_off,
        a_sum,
        deg_norm,
        torch.tensor(edge_src, dtype=torch.long),
        torch.tensor(edge_dst, dtype=torch.long),
        bias_bucket,
    )


class CountryGraphormerLayer(nn.Module):
    """True-topology PNA/GIN local message passing + Global 84-country Graphormer attention + SwiGLU."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # 1. Local True-Topology PNA/GIN block (`[self || mean_off || max_off || sum_off]`)
        self.gnn_norm = RMSNorm(dim)
        self.gnn_proj = nn.Linear(dim * 4, dim, bias=False)

        # 2. Global 84x84 Graphormer Attention with QK-Norm & Structural Distance+Region Bias
        self.attn_norm = RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.struct_bias = nn.Embedding(12, num_heads)
        nn.init.normal_(self.struct_bias.weight, std=0.02)

        # 3. SwiGLU FFN
        self.ffn_norm = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_dim)

    def forward(
        self,
        h: torch.Tensor,            # [N, 84, D]
        a_norm_off: torch.Tensor,   # [84, 84]
        a_sum: torch.Tensor,        # [84, 84]
        edge_src: torch.Tensor,     # [224]
        edge_dst: torch.Tensor,     # [224]
        bias_bucket: torch.Tensor,  # [84, 84]
    ) -> torch.Tensor:
        N, C, D = h.shape
        # 1. Off-diagonal PNA/GIN message passing
        hn = self.gnn_norm(h)
        nb_mean = torch.matmul(a_norm_off.to(dtype=hn.dtype), hn)
        nb_sum = torch.matmul(a_sum.to(dtype=hn.dtype), hn)
        src_h = hn.index_select(1, edge_src)
        idx = edge_dst.view(1, -1, 1).expand(N, -1, D)
        nb_max = torch.full_like(hn, float("-inf"))
        nb_max.scatter_reduce_(1, idx, src_h, reduce="amax", include_self=False)
        h = h + self.gnn_proj(torch.cat([hn, nb_mean, nb_max, nb_sum], dim=-1))

        # 2. Global 84-country Graphormer attention with structural bias
        an = self.attn_norm(h)
        q, k, v = self.qkv(an).chunk(3, dim=-1)
        q = self.q_norm(q.view(N, C, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k.view(N, C, self.num_heads, self.head_dim)).transpose(1, 2)
        v = v.view(N, C, self.num_heads, self.head_dim).transpose(1, 2)
        # [84, 84, H] -> [1, H, 84, 84]
        attn_bias = self.struct_bias(bias_bucket).permute(2, 0, 1).unsqueeze(0).to(dtype=q.dtype)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        attn_out = attn_out.transpose(1, 2).contiguous().view(N, C, D)
        h = h + self.o_proj(attn_out)

        # 3. SwiGLU FFN
        h = h + self.ffn(self.ffn_norm(h))
        return h


class ContextCrossSelfLayer(nn.Module):
    """Bidirectional Hand/Region/Global <-> 84-Country Cross-Attention + Context Self-Attention + SwiGLU."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # 1. Cross-Attention: queries [N, Q, D] attend to 84 Country Graphormer nodes [N, 84, D]
        self.x_q_norm = RMSNorm(dim)
        self.x_kv_norm = RMSNorm(dim)
        self.x_q = nn.Linear(dim, dim, bias=False)
        self.x_kv = nn.Linear(dim, dim * 2, bias=False)
        self.x_qn = RMSNorm(self.head_dim)
        self.x_kn = RMSNorm(self.head_dim)
        self.x_o = nn.Linear(dim, dim, bias=False)

        # 2. Self-Attention across all valid context tokens (global, regions, eras, live cards)
        self.s_norm = RMSNorm(dim)
        self.s_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.s_qn = RMSNorm(self.head_dim)
        self.s_kn = RMSNorm(self.head_dim)
        self.s_o = nn.Linear(dim, dim, bias=False)

        # 3. SwiGLU FFN
        self.ffn_norm = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_dim)

    def forward(
        self,
        q_tok: torch.Tensor,          # [N, Q, D]
        c_emb: torch.Tensor,          # [N, 84, D]
        self_attn_mask: torch.Tensor, # [N, 1, 1, Q] bool (True = valid key)
    ) -> torch.Tensor:
        N, Q, D = q_tok.shape
        C = c_emb.shape[1]

        # 1. Cross-Attn to 84 countries
        qn = self.x_q_norm(q_tok)
        kvn = self.x_kv_norm(c_emb)
        q = self.x_qn(self.x_q(qn).view(N, Q, self.num_heads, self.head_dim)).transpose(1, 2)
        k, v = self.x_kv(kvn).chunk(2, dim=-1)
        k = self.x_kn(k.view(N, C, self.num_heads, self.head_dim)).transpose(1, 2)
        v = v.view(N, C, self.num_heads, self.head_dim).transpose(1, 2)
        xo = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(N, Q, D)
        q_tok = q_tok + self.x_o(xo)

        # 2. Masked Self-Attn among context tokens (empty hand-card slots masked out cleanly)
        sn = self.s_norm(q_tok)
        sq, sk, sv = self.s_qkv(sn).chunk(3, dim=-1)
        sq = self.s_qn(sq.view(N, Q, self.num_heads, self.head_dim)).transpose(1, 2)
        sk = self.s_kn(sk.view(N, Q, self.num_heads, self.head_dim)).transpose(1, 2)
        sv = sv.view(N, Q, self.num_heads, self.head_dim).transpose(1, 2)
        so = F.scaled_dot_product_attention(sq, sk, sv, attn_mask=self_attn_mask).transpose(1, 2).contiguous().view(N, Q, D)
        q_tok = q_tok + self.s_o(so)

        # 3. SwiGLU FFN
        q_tok = q_tok + self.ffn(self.ffn_norm(q_tok))
        return q_tok


class SpatialBoardHandEncoder(nn.Module):
    """Encodes a batch of v2 decision states `[N, 3856]` into:
      - `x_dec [N, d_model]`: unified board+hand+decision token fed into the Causal Time-Series Core
      - `c_emb [N, 84, spatial_dim]`: Graphormer-enriched country entity embeddings
      - `k_emb [N, 110, spatial_dim]`: Board-and-hand-aware card entity embeddings
    """

    def __init__(
        self,
        spatial_dim: int,
        spatial_heads: int,
        spatial_gnn_layers: int,
        spatial_xattn_layers: int,
        spatial_ffn_dim: int,
        d_model: int,
    ):
        super().__init__()
        self.spatial_dim = spatial_dim
        self.d_model = d_model
        self.gradient_checkpointing: bool = False

        a_norm_off, a_sum, deg_norm, edge_src, edge_dst, bias_bucket = _build_map_topology_tensors()
        self.register_buffer("a_norm_off", a_norm_off, persistent=False)
        self.register_buffer("a_sum", a_sum, persistent=False)
        self.register_buffer("deg_norm", deg_norm, persistent=False)
        self.register_buffer("edge_src", edge_src, persistent=False)
        self.register_buffer("edge_dst", edge_dst, persistent=False)
        self.register_buffer("bias_bucket", bias_bucket, persistent=False)

        region_lists = [REGION_COUNTRIES[r] for r in Region] + [SE_ASIA_COUNTRIES]
        era_lists = [EARLY_WAR_DECK_IDS, MID_WAR_DECK_IDS, LATE_WAR_DECK_IDS]
        self._num_regions = len(region_lists)
        self._num_eras = len(era_lists)
        for r_i, cids in enumerate(region_lists):
            self.register_buffer(f"_reg_idx_{r_i}", torch.tensor(cids, dtype=torch.long), persistent=False)
        for e_i, kids in enumerate(era_lists):
            self.register_buffer(f"_era_idx_{e_i}", torch.tensor(kids, dtype=torch.long), persistent=False)

        # 1. Country Graphormer (exact 1-hop neighbor sum + map degree + 4L PNA/GIN + Graphormer)
        self.country_in = nn.Sequential(
            nn.Linear(COUNTRY_FEAT_DIM_V2 * 2 + 1, spatial_dim),
            nn.SiLU(),
            nn.Linear(spatial_dim, spatial_dim),
        )
        self.country_id_embed = nn.Embedding(NUM_COUNTRIES, spatial_dim)
        nn.init.normal_(self.country_id_embed.weight, std=0.02)
        self.gnn_layers = nn.ModuleList(
            [CountryGraphormerLayer(spatial_dim, spatial_heads, spatial_ffn_dim) for _ in range(spatial_gnn_layers)]
        )
        self.country_out_norm = RMSNorm(spatial_dim)

        # 2. Card Entity Encoder (110 cards, initialized with semantic table + dynamic zone/ops features)
        self.card_sem_embed = nn.Embedding(NUM_CARDS, spatial_dim)
        nn.init.normal_(self.card_sem_embed.weight, std=0.02)
        self.card_encoder = nn.Sequential(
            nn.Linear(spatial_dim + CARD_FEAT_DIM, spatial_dim),
            nn.SiLU(),
            nn.Linear(spatial_dim, spatial_dim),
        )

        # 3. Context query token constructors (2 global/decision + 7 regions + 3 eras + 16 live cards = 28)
        global_in_dim = GLOBAL_DIM + EFFECTS_DIM + (DECISION_AUX_DIM - 1) + TURN_PLAY_HIST_DIM + spatial_dim
        self.global_tok_proj = nn.Sequential(
            nn.LayerNorm(global_in_dim),
            nn.Linear(global_in_dim, spatial_dim),
            nn.SiLU(),
            nn.Linear(spatial_dim, spatial_dim * 2),
        )
        self.region_tok_proj = nn.Sequential(
            nn.LayerNorm(REGION_FEAT_DIM + spatial_dim * 2),
            nn.Linear(REGION_FEAT_DIM + spatial_dim * 2, spatial_dim),
        )
        self.region_id_embed = nn.Embedding(self._num_regions, spatial_dim)
        self.era_tok_proj = nn.Sequential(
            nn.LayerNorm(spatial_dim * 4),
            nn.Linear(spatial_dim * 4, spatial_dim),
        )
        self.era_id_embed = nn.Embedding(self._num_eras, spatial_dim)
        self.live_card_type_embed = nn.Parameter(torch.randn(1, 1, spatial_dim) * 0.02)

        # 4. 2-layer Bidirectional Hand-to-Board Cross-Attention + Context Self-Attention
        self.xattn_layers = nn.ModuleList(
            [ContextCrossSelfLayer(spatial_dim, spatial_heads, spatial_ffn_dim) for _ in range(spatial_xattn_layers)]
        )
        self.ctx_out_norm = RMSNorm(spatial_dim)

        # 5. Summary projection into Causal Time-Series Core dimension `d_model`
        # Pools: [2 global, mean(7 regions), mean(3 eras), mean(valid live cards), max(valid live cards), mean(84 c), max(84 c)]
        # = 8 * spatial_dim -> d_model
        self.to_temporal = nn.Sequential(
            nn.Linear(spatial_dim * 8, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def _select_live_cards(
        self, kmat: torch.Tensor, active_cidx: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Deterministically pick up to `NUM_LIVE_CARD_SLOTS=16` live cards per state without Python loops.

        Priority strictly guarantees 100% inclusion of:
          1. Active `dec.card_idx` (priority 4)
          2. My Hand / China Card / Pending Headline (`zones 0, 7`, priority 3)
          3. Resolving / Revealed Headline cards (`zone 4`, priority 2)
          4. Known Opponent Hand cards (`zone 1`, priority 1)
        Tie-broken cleanly by ascending `card_idx` for 100% determinism.
        Returns `(card_ids [N, 16] long, valid_mask [N, 16] bool)`.
        """
        N = kmat.shape[0]
        device = kmat.device
        # Compute exact scalar priority per card (strictly descending tie-broken by card_idx)
        in_hand_or_hl = (kmat[:, :, 0] > 0.5) | (kmat[:, :, 7] > 0.5)
        in_resolving = kmat[:, :, 4] > 0.5
        in_known_opp = kmat[:, :, 1] > 0.5
        prio = torch.zeros((N, NUM_CARDS), dtype=torch.int32, device=device)
        prio = torch.where(in_known_opp, torch.full_like(prio, 1), prio)
        prio = torch.where(in_resolving, torch.full_like(prio, 2), prio)
        prio = torch.where(in_hand_or_hl, torch.full_like(prio, 3), prio)

        # Branchless priority-4 assignment for active dec.card_idx (zero .any() CUDA sync!)
        has_act = (active_cidx >= 0) & (active_cidx < NUM_CARDS)
        safe_act = active_cidx.clamp(0, NUM_CARDS - 1)
        act_mask = (torch.arange(NUM_CARDS, device=device).unsqueeze(0) == safe_act.unsqueeze(1)) & has_act.unsqueeze(1)
        prio = torch.where(act_mask, torch.full_like(prio, 4), prio)

        # Combine priority with inverse card_idx so topk is deterministic & ascending within each priority tier
        card_tie = torch.arange(NUM_CARDS, 0, -1, dtype=torch.int32, device=device).unsqueeze(0)
        score = torch.where(prio > 0, prio * 256 + card_tie, torch.zeros_like(prio))
        top_scores, top_ids = torch.topk(score, k=NUM_LIVE_CARD_SLOTS, dim=1, largest=True, sorted=True)
        valid = top_scores > 0
        # Clamp unused padding slot IDs to 0 safely (always masked out by `valid`)
        top_ids = torch.where(valid, top_ids, torch.zeros_like(top_ids))
        return top_ids.long(), valid

    def forward(
        self, state_vec: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode `[N, 3856]` -> `(x_dec, c_emb, k_emb, cmat, kmat, live_ids, live_valid)`."""
        N = state_vec.shape[0]
        S = self.spatial_dim

        g = state_vec[:, SCHEMA_V2.global_slice]
        eff = state_vec[:, SCHEMA_V2.effects_slice]
        cmat = state_vec[:, SCHEMA_V2.countries_slice].view(N, NUM_COUNTRIES, COUNTRY_FEAT_DIM_V2)
        kmat = state_vec[:, SCHEMA_V2.cards_slice].view(N, NUM_CARDS, CARD_FEAT_DIM)
        rmat = state_vec[:, SCHEMA_V2.regions_slice].view(N, 7, REGION_FEAT_DIM)
        aux = state_vec[:, SCHEMA_V2.decision_aux_slice]
        thist = state_vec[:, SCHEMA_V2.turn_play_hist_slice]

        # 1. Country Graphormer (exact off-diag 1-hop neighbor sum + deg_norm + country identity)
        deg_f = self.deg_norm.to(dtype=cmat.dtype).unsqueeze(0).expand(N, -1, -1)
        nb_raw_sum = torch.matmul(self.a_sum.to(dtype=cmat.dtype), cmat)
        c_h = self.country_in(torch.cat([cmat, deg_f, nb_raw_sum], dim=-1))
        c_h = c_h + self.country_id_embed.weight.to(dtype=c_h.dtype).unsqueeze(0)

        for layer in self.gnn_layers:
            if self.gradient_checkpointing and self.training:
                c_h = grad_checkpoint(
                    layer,
                    c_h,
                    self.a_norm_off,
                    self.a_sum,
                    self.edge_src,
                    self.edge_dst,
                    self.bias_bucket,
                    use_reentrant=False,
                )
            else:
                c_h = layer(c_h, self.a_norm_off, self.a_sum, self.edge_src, self.edge_dst, self.bias_bucket)
        c_emb = self.country_out_norm(c_h)  # [N, 84, S]

        # 2. Base Card Entity Embeddings (`[N, 110, S]`)
        card_sem = self.card_sem_embed.weight.to(dtype=kmat.dtype).unsqueeze(0).expand(N, -1, -1)
        k_base = self.card_encoder(torch.cat([card_sem, kmat], dim=-1))

        # Active card embedding (`aux[:, 0]` stores `dec.card_idx` or `-1.0`)
        active_cidx = aux[:, 0].round().long()
        has_act = (active_cidx >= 0) & (active_cidx < NUM_CARDS)
        safe_act = active_cidx.clamp(0, NUM_CARDS - 1)
        act_card_emb = k_base[torch.arange(N, device=state_vec.device), safe_act] * has_act.unsqueeze(-1).to(dtype=k_base.dtype)

        # 3. Assemble 28 context queries: [2 Global+Aux, 7 Regions, 3 War-Era Pools, 16 Live Cards]
        g_tok = self.global_tok_proj(torch.cat([g, eff, aux[:, 1:], thist, act_card_emb], dim=-1)).view(N, 2, S)

        reg_toks = []
        for r_i in range(self._num_regions):
            cids = getattr(self, f"_reg_idx_{r_i}")
            rc = c_emb.index_select(1, cids)
            rc_mean = rc.mean(dim=1)
            rc_max = rc.max(dim=1).values
            rt = self.region_tok_proj(torch.cat([rmat[:, r_i, :], rc_mean, rc_max], dim=-1))
            reg_toks.append(rt)
        r_tok = torch.stack(reg_toks, dim=1) + self.region_id_embed.weight.to(dtype=c_emb.dtype).unsqueeze(0)  # [N, 7, S]

        era_toks = []
        for e_i in range(self._num_eras):
            kids = getattr(self, f"_era_idx_{e_i}")
            ek = k_base.index_select(1, kids)
            ek_mat = kmat.index_select(1, kids)
            # Pool separately over (in_my_hand, unseen_deck, discard, removed) -> captures reshuffle & deck cycle!
            w_hand = ek_mat[:, :, 0:1]
            w_unseen = ek_mat[:, :, 5:6]
            w_disc = ek_mat[:, :, 2:3]
            w_rem = ek_mat[:, :, 3:4]
            p_hand = (ek * w_hand).sum(dim=1) / w_hand.sum(dim=1).clamp_min(1.0)
            p_unseen = (ek * w_unseen).sum(dim=1) / w_unseen.sum(dim=1).clamp_min(1.0)
            p_disc = (ek * w_disc).sum(dim=1) / w_disc.sum(dim=1).clamp_min(1.0)
            p_rem = (ek * w_rem).sum(dim=1) / w_rem.sum(dim=1).clamp_min(1.0)
            era_toks.append(self.era_tok_proj(torch.cat([p_hand, p_unseen, p_disc, p_rem], dim=-1)))
        e_tok = torch.stack(era_toks, dim=1) + self.era_id_embed.weight.to(dtype=k_base.dtype).unsqueeze(0)  # [N, 3, S]

        live_ids, live_valid = self._select_live_cards(kmat, active_cidx)  # [N, 16], [N, 16]
        live_idx_exp = live_ids.unsqueeze(-1).expand(-1, -1, S)
        live_tok = torch.gather(k_base, 1, live_idx_exp) + self.live_card_type_embed.to(dtype=k_base.dtype)
        live_tok = live_tok * live_valid.unsqueeze(-1).to(dtype=live_tok.dtype)

        q_tok = torch.cat([g_tok, r_tok, e_tok, live_tok], dim=1)  # [N, 28, S]
        fixed_valid = torch.ones((N, 12), dtype=torch.bool, device=state_vec.device)
        all_valid = torch.cat([fixed_valid, live_valid], dim=1)  # [N, 28]
        self_attn_mask = all_valid[:, None, None, :]  # [N, 1, 1, 28]

        # 4. Bidirectional Hand-to-Board Cross-Attention + Context Self-Attention
        for layer in self.xattn_layers:
            if self.gradient_checkpointing and self.training:
                q_tok = grad_checkpoint(layer, q_tok, c_emb, self_attn_mask, use_reentrant=False)
            else:
                q_tok = layer(q_tok, c_emb, self_attn_mask)
        q_tok = self.ctx_out_norm(q_tok)

        # Out-of-place scatter_add of board-aware live card embeddings into k_emb (`[N, 110, S]`).
        # Using scatter_add (not scatter) ensures padded slots with dummy id=0 add +0.0 instead of
        # overwriting Card 0 (Asia Scoring) when Card 0 is in hand!
        live_out = q_tok[:, 12:, :]
        lv_f = live_valid.unsqueeze(-1).to(dtype=live_out.dtype)
        k_delta = torch.zeros_like(k_base).scatter_add(1, live_idx_exp, live_out * lv_f)
        k_emb = k_base + k_delta

        # 5. Summary Pool -> `x_dec [N, d_model]`
        g0 = q_tok[:, 0, :]
        g1 = q_tok[:, 1, :]
        r_mean = q_tok[:, 2:9, :].mean(dim=1)
        e_mean = q_tok[:, 9:12, :].mean(dim=1)

        lv_sum = lv_f.sum(dim=1).clamp_min(1.0)
        l_mean = (live_out * lv_f).sum(dim=1) / lv_sum
        has_any_live = live_valid.any(dim=1, keepdim=True)
        l_max_raw = live_out.masked_fill(~live_valid.unsqueeze(-1), float("-inf")).max(dim=1).values
        l_max = torch.where(has_any_live, l_max_raw, torch.zeros_like(l_max_raw))

        c_mean = c_emb.mean(dim=1)
        c_max = c_emb.max(dim=1).values

        x_dec = self.to_temporal(torch.cat([g0, g1, r_mean, e_mean, l_mean, l_max, c_mean, c_max], dim=-1))
        return x_dec, c_emb, k_emb, cmat, kmat, live_ids, live_valid


class PostCountryGraphormerLayer(nn.Module):
    """History-conditioned Country Graphormer layer:
      1. Cross-Attention from all 84 countries to `[h_strat (K) || live_cards (16)]`
      2. True-Topology Off-Diagonal PNA/GIN + 84x84 Structural-Bias Graphormer Self-Attention
      3. SwiGLU FFN
    """

    def __init__(self, dim: int, num_heads: int, ffn_dim: int):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # 1. Cross-Attention: 84 countries attend to history strategy tokens + live hand cards
        self.x_q_norm = RMSNorm(dim)
        self.x_kv_norm = RMSNorm(dim)
        self.x_q = nn.Linear(dim, dim, bias=False)
        self.x_kv = nn.Linear(dim, dim * 2, bias=False)
        self.x_qn = RMSNorm(self.head_dim)
        self.x_kn = RMSNorm(self.head_dim)
        self.x_o = nn.Linear(dim, dim, bias=False)

        # 2. Local Off-Diag PNA/GIN + Global 84x84 Structural Graphormer + SwiGLU
        self.graphormer = CountryGraphormerLayer(dim, num_heads, ffn_dim)

    def forward(
        self,
        c_h: torch.Tensor,            # [N, 84, D]
        ctx_kv: torch.Tensor,         # [N, K+16, D]
        ctx_mask: torch.Tensor,       # [N, 1, 1, K+16] bool
        a_norm_off: torch.Tensor,
        a_sum: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        bias_bucket: torch.Tensor,
    ) -> torch.Tensor:
        N, C, D = c_h.shape
        M = ctx_kv.shape[1]
        qn = self.x_q_norm(c_h)
        kvn = self.x_kv_norm(ctx_kv)
        q = self.x_qn(self.x_q(qn).view(N, C, self.num_heads, self.head_dim)).transpose(1, 2)
        k, v = self.x_kv(kvn).chunk(2, dim=-1)
        k = self.x_kn(k.view(N, M, self.num_heads, self.head_dim)).transpose(1, 2)
        v = v.view(N, M, self.num_heads, self.head_dim).transpose(1, 2)
        xo = F.scaled_dot_product_attention(q, k, v, attn_mask=ctx_mask).transpose(1, 2).contiguous().view(N, C, D)
        c_h = c_h + self.x_o(xo)
        return self.graphormer(c_h, a_norm_off, a_sum, edge_src, edge_dst, bias_bucket)


class PostTemporalSpatialRefiner(nn.Module):
    """Breaks the single-vector `x_dec` bottleneck by feeding `h_dec [N, d_model]` back into
    multiplicative FiLM + history-conditioned Country Graphormer + Hand<->Board Cross-Attention!
    """

    def __init__(
        self,
        d_model: int,
        spatial_dim: int,
        spatial_heads: int,
        post_gnn_layers: int,
        post_xattn_layers: int,
        spatial_ffn_dim: int,
        num_strat_tokens: int = 4,
    ):
        super().__init__()
        self.d_model = d_model
        self.spatial_dim = spatial_dim
        self.num_strat_tokens = num_strat_tokens
        self.gradient_checkpointing: bool = False

        # Multiplicative FiLM gates (zero-init so initial 1+gamma == 1.0 cleanly) + strategy query tokens
        self.film_norm = RMSNorm(d_model)
        self.c_film = nn.Linear(d_model, spatial_dim * 2)
        self.k_film = nn.Linear(d_model, spatial_dim * 2)
        self.strat_proj = nn.Linear(d_model, num_strat_tokens * spatial_dim)
        self.strat_pos = nn.Parameter(torch.randn(1, num_strat_tokens, spatial_dim) * 0.02)

        self.post_gnn_layers = nn.ModuleList(
            [PostCountryGraphormerLayer(spatial_dim, spatial_heads, spatial_ffn_dim) for _ in range(post_gnn_layers)]
        )
        self.post_c_norm = RMSNorm(spatial_dim)

        self.post_xattn_layers = nn.ModuleList(
            [ContextCrossSelfLayer(spatial_dim, spatial_heads, spatial_ffn_dim) for _ in range(post_xattn_layers)]
        )
        self.post_ctx_norm = RMSNorm(spatial_dim)

        self.strat_to_dmodel = nn.Sequential(
            nn.Linear(num_strat_tokens * spatial_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.final_h_norm = RMSNorm(d_model)

    def forward(
        self,
        h_dec: torch.Tensor,          # [N, d_model]
        c_emb: torch.Tensor,          # [N, 84, S]
        k_emb: torch.Tensor,          # [N, 110, S]
        live_ids: torch.Tensor,       # [N, 16] long
        live_valid: torch.Tensor,     # [N, 16] bool
        a_norm_off: torch.Tensor,
        a_sum: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        bias_bucket: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        N = h_dec.shape[0]
        S = self.spatial_dim
        K = self.num_strat_tokens

        hn = self.film_norm(h_dec)
        c_gamma, c_beta = self.c_film(hn).chunk(2, dim=-1)
        k_gamma, k_beta = self.k_film(hn).chunk(2, dim=-1)

        c_ref = c_emb.to(dtype=hn.dtype) * (1.0 + c_gamma.unsqueeze(1)) + c_beta.unsqueeze(1)
        k_ref = k_emb.to(dtype=hn.dtype) * (1.0 + k_gamma.unsqueeze(1)) + k_beta.unsqueeze(1)

        h_strat = self.strat_proj(hn).view(N, K, S) + self.strat_pos.to(dtype=hn.dtype)
        live_idx_exp = live_ids.unsqueeze(-1).expand(-1, -1, S)
        live_k = torch.gather(k_ref, 1, live_idx_exp) * live_valid.unsqueeze(-1).to(dtype=k_ref.dtype)
        ctx = torch.cat([h_strat, live_k], dim=1)  # [N, K+16, S]

        strat_valid = torch.ones((N, K), dtype=torch.bool, device=h_dec.device)
        ctx_valid = torch.cat([strat_valid, live_valid], dim=1)
        ctx_mask = ctx_valid[:, None, None, :]  # [N, 1, 1, K+16]

        # 1. History-conditioned Country Graphormer (countries attend to history strategy + live hand cards!)
        for layer in self.post_gnn_layers:
            if self.gradient_checkpointing and self.training:
                c_ref = grad_checkpoint(
                    layer,
                    c_ref,
                    ctx,
                    ctx_mask,
                    a_norm_off,
                    a_sum,
                    edge_src,
                    edge_dst,
                    bias_bucket,
                    use_reentrant=False,
                )
            else:
                c_ref = layer(c_ref, ctx, ctx_mask, a_norm_off, a_sum, edge_src, edge_dst, bias_bucket)
        c_ref = self.post_c_norm(c_ref)

        # 2. History-conditioned Hand<->Board Cross-Attention over the history-refined 84 countries!
        for layer in self.post_xattn_layers:
            if self.gradient_checkpointing and self.training:
                ctx = grad_checkpoint(layer, ctx, c_ref, ctx_mask, use_reentrant=False)
            else:
                ctx = layer(ctx, c_ref, ctx_mask)
        ctx = self.post_ctx_norm(ctx)

        strat_out = ctx[:, :K, :]
        live_out = ctx[:, K:, :]
        lv_f = live_valid.unsqueeze(-1).to(dtype=live_out.dtype)
        k_delta = torch.zeros_like(k_ref).scatter_add(1, live_idx_exp, live_out * lv_f)
        k_ref = k_ref + k_delta

        h_final = self.final_h_norm(h_dec + self.strat_to_dmodel(strat_out.reshape(N, K * S)))
        return h_final, c_ref, k_ref


@dataclass
class KVCache:
    """Dynamic hole-free KV-cache for vectorized multi-stream rollout decoding.

    Invariant: for every stream `b in [0..pool_size-1]`, slots `[0 .. lengths[b]-1]` hold
    exact contiguous valid KV states with zero padding holes.
    """

    k: torch.Tensor        # [num_layers, pool_size, num_heads, cap, head_dim]
    v: torch.Tensor        # [num_layers, pool_size, num_heads, cap, head_dim]
    lengths: torch.Tensor  # [pool_size] long

    @property
    def cap(self) -> int:
        return int(self.k.shape[3])

    def ensure_capacity(self, needed: int, chunk: int = 256) -> None:
        if needed <= self.cap:
            return
        # Grow linearly by `chunk` once `cap >= 512` and resize K before V sequentially so peak
        # VRAM never spikes from holding both old+new K and old+new V simultaneously!
        # Always zero-initialize new capacity so masked SDPA columns never see stale NaN/Inf memory!
        if self.cap < 512:
            new_cap = max(needed, self.cap * 2)
        else:
            new_cap = max(needed, self.cap + chunk)
        new_cap = ((new_cap + chunk - 1) // chunk) * chunk
        L, B, H, old_cap, D = self.k.shape

        new_k = torch.zeros((L, B, H, new_cap, D), dtype=self.k.dtype, device=self.k.device)
        new_k[:, :, :, :old_cap, :] = self.k
        self.k = new_k
        del new_k

        new_v = torch.zeros((L, B, H, new_cap, D), dtype=self.v.dtype, device=self.v.device)
        new_v[:, :, :, :old_cap, :] = self.v
        self.v = new_v
        del new_v

    def reset_streams(self, stream_ids: torch.Tensor) -> None:
        if stream_ids.numel() > 0:
            self.lengths[stream_ids] = 0


class CausalTimeSeriesBlock(nn.Module):
    """Pre-RMSNorm Causal Transformer Block with RoPE, QK-Norm, and SwiGLU.

    Guarantees exact mathematical parity between:
      - `forward_parallel` (Flash/SDPA `is_causal=True` over full game trajectories)
      - `forward_kv_step` (vectorized hole-free KV-cache decode over variable-length bursts)
    """

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.attn_norm = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_dim)

    def forward_parallel(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        # x: [B, L, D]; cos/sin: [1, 1, L, head_dim]
        B, L, D = x.shape
        xn = self.attn_norm(x)
        q, k, v = self.qkv(xn).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, L, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k.view(B, L, self.num_heads, self.head_dim)).transpose(1, 2)
        v = v.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.o_proj(out)
        x = x + self.ffn(self.ffn_norm(x))
        return x

    def forward_kv_step(
        self,
        x: torch.Tensor,              # [B_act, S_max, D]
        cos: torch.Tensor,            # [B_act, 1, S_max, head_dim]
        sin: torch.Tensor,            # [B_act, 1, S_max, head_dim]
        k_layer: torch.Tensor,        # [pool_size, H, cap, head_dim] (updated sparsely in-place)
        v_layer: torch.Tensor,        # [pool_size, H, cap, head_dim] (updated sparsely in-place)
        stream_ids: torch.Tensor,     # [B_act] long
        write_pos: torch.Tensor,      # [B_act, S_max] long (strictly < M_write)
        m_write: int,
        attn_mask: torch.Tensor,      # [B_act, 1, S_max, M_write] bool
    ) -> torch.Tensor:
        B, S, D = x.shape
        xn = self.attn_norm(x)
        q, k_new, v_new = self.qkv(xn).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, S, self.num_heads, self.head_dim)).transpose(1, 2)
        k_new = self.k_norm(k_new.view(B, S, self.num_heads, self.head_dim)).transpose(1, 2)
        v_new = v_new.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k_new = _apply_rope(k_new, cos, sin)

        # Write ONLY the S_max new tokens directly into cache (eliminates copying full M_write prefix back!).
        # Advanced indices at dims (0, 2) separated by `:` at dim 1 produce target view [B, S, H, D].
        k_layer[stream_ids[:, None], :, write_pos, :] = k_new.transpose(1, 2).to(dtype=k_layer.dtype)
        v_layer[stream_ids[:, None], :, write_pos, :] = v_new.transpose(1, 2).to(dtype=v_layer.dtype)

        k_sub = k_layer[stream_ids, :, :m_write, :].to(dtype=q.dtype)
        v_sub = v_layer[stream_ids, :, :m_write, :].to(dtype=q.dtype)
        out = F.scaled_dot_product_attention(q, k_sub, v_sub, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(B, S, D)
        x = x + self.o_proj(out)
        x = x + self.ffn(self.ffn_norm(x))
        return x


@dataclass
class V2ModelConfig:
    d_model: int = 1024
    num_layers: int = 9
    num_heads: int = 16
    ffn_dim: int = 3072
    spatial_dim: int = 512
    spatial_heads: int = 8
    spatial_gnn_layers: int = 4
    spatial_xattn_layers: int = 2
    spatial_ffn_dim: int = 1664
    post_gnn_layers: int = 2
    post_xattn_layers: int = 2
    num_strat_tokens: int = 4
    ptr_dim: int = 512
    max_seq_len: int = 4096
    value_scale: float = 2.0
    arch_version: str = "v2.1_hybrid_causal_graphormer_film"


@dataclass
class V2PolicyOutput:
    masked_logits: torch.Tensor    # [N, 774] fp32
    probs: torch.Tensor            # [N, 774] fp32
    value: torch.Tensor            # [N] fp32
    opp_hand_logits: torch.Tensor  # [N, 110] fp32


class TwilightStruggleV2Policy(nn.Module):
    """Custom ~200M Hybrid Causal Time-Series + Spatial Entity-Graphormer Policy."""

    def __init__(self, cfg: V2ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.value_scale = float(cfg.value_scale)
        self.gradient_checkpointing: bool = False

        # 1. Spatial Board-Hand Encoder
        self.spatial_encoder = SpatialBoardHandEncoder(
            spatial_dim=cfg.spatial_dim,
            spatial_heads=cfg.spatial_heads,
            spatial_gnn_layers=cfg.spatial_gnn_layers,
            spatial_xattn_layers=cfg.spatial_xattn_layers,
            spatial_ffn_dim=cfg.spatial_ffn_dim,
            d_model=cfg.d_model,
        )

        # 2. Temporal Event & Token-Metadata Embeddings (shared across event & decision tokens)
        # action_id: 0..773 valid, 774 = PAD/DECISION
        self.event_action_embed = nn.Embedding(NUM_ACTIONS_V2 + 1, cfg.d_model, padding_idx=NUM_ACTIONS_V2)
        self.event_side_embed = nn.Embedding(3, cfg.d_model, padding_idx=0)   # 0=PAD, 1=ME, 2=OPP
        self.turn_embed = nn.Embedding(11, cfg.d_model)                       # 0=Setup, 1..10=Turn
        self.ar_embed = nn.Embedding(9, cfg.d_model)                          # 0=Setup/HL, 1..8=AR
        self.dec_type_embed = nn.Embedding(NUM_DECISION_TYPES, cfg.d_model)   # 0..13
        self.tok_type_embed = nn.Embedding(2, cfg.d_model)                    # 0=EVENT, 1=DECISION
        self.temporal_in_norm = RMSNorm(cfg.d_model)

        # 3. Full Uncapped Causal Time-Series Core
        self.rope = RotaryEmbedding(cfg.d_model // cfg.num_heads, max_seq_len=cfg.max_seq_len)
        self.temporal_layers = nn.ModuleList(
            [CausalTimeSeriesBlock(cfg.d_model, cfg.num_heads, cfg.ffn_dim) for _ in range(cfg.num_layers)]
        )
        self.temporal_out_norm = RMSNorm(cfg.d_model)

        # 3b. Post-Temporal History-Conditioned Spatial + Hand Refiner (breaks single-vector x_dec bottleneck!)
        self.post_refiner = PostTemporalSpatialRefiner(
            d_model=cfg.d_model,
            spatial_dim=cfg.spatial_dim,
            spatial_heads=cfg.spatial_heads,
            post_gnn_layers=cfg.post_gnn_layers,
            post_xattn_layers=cfg.post_xattn_layers,
            spatial_ffn_dim=cfg.spatial_ffn_dim,
            num_strat_tokens=cfg.num_strat_tokens,
        )

        # 4. Output Heads: Base Policy + Bilinear/FiLM Country Pointer + 6-Mode Bilinear/FiLM Card Pointer
        self.policy_head = nn.Linear(cfg.d_model, NUM_ACTIONS_V2)

        self.country_ptr_q = nn.Linear(cfg.d_model, cfg.ptr_dim)
        self.country_ptr_feat = nn.Sequential(
            nn.LayerNorm(cfg.spatial_dim + COUNTRY_FEAT_DIM_V2 + 1),
            nn.Linear(cfg.spatial_dim + COUNTRY_FEAT_DIM_V2 + 1, cfg.ptr_dim),
        )
        self.country_ptr_out = nn.Linear(cfg.ptr_dim, 1)

        # 6 channels = 1 single-card select (0..109) + 5 joint AR play modes (224..773),
        # each with its own mode-conditioned bilinear query + nonlinear residual!
        self.card_ptr_q = nn.Linear(cfg.d_model, (1 + NUM_JOINT_MODES) * cfg.ptr_dim)
        self.card_ptr_ctx = nn.Linear(cfg.d_model, cfg.ptr_dim)
        self.card_ptr_feat = nn.Sequential(
            nn.LayerNorm(cfg.spatial_dim + CARD_FEAT_DIM + 1 + NUM_JOINT_MODES),
            nn.Linear(cfg.spatial_dim + CARD_FEAT_DIM + 1 + NUM_JOINT_MODES, cfg.ptr_dim),
        )
        self.card_ptr_out = nn.Linear(cfg.ptr_dim, 1 + NUM_JOINT_MODES)

        self.action_clearance = ActionClearanceLayer()

        # 5. Asymmetric Privileged Critic (`critic_lr_mult = 1.0`)
        self.critic_priv_proj = nn.Sequential(
            nn.Linear(BASE_CRITIC_EXTRA_DIM, 512),
            nn.SiLU(),
            nn.Linear(512, cfg.d_model),
        )
        self.critic_opp_proj = nn.Sequential(
            nn.Linear(OPP_MODE_DIM, 128),
            nn.SiLU(),
            nn.Linear(128, cfg.d_model),
        )
        self.value_head = nn.Sequential(
            RMSNorm(cfg.d_model),
            nn.Linear(cfg.d_model, 512),
            nn.SiLU(),
            nn.Linear(512, 1),
            nn.Tanh(),
        )

        # 6. Auxiliary 110-Card Opponent-Hand Belief Head
        self.belief_head = nn.Sequential(
            RMSNorm(cfg.d_model),
            nn.Linear(cfg.d_model, 512),
            nn.SiLU(),
            nn.Linear(512, NUM_CARDS),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.padding_idx is not None:
                    with torch.no_grad():
                        mod.weight[mod.padding_idx].zero_()
        # Scale residual output projections by 1/sqrt(2*L) for smooth deep training from step 0
        t_scale = 1.0 / math.sqrt(2.0 * max(1, self.cfg.num_layers))
        for blk in self.temporal_layers:
            nn.init.normal_(blk.o_proj.weight, std=0.02 * t_scale)
            nn.init.normal_(blk.ffn.down.weight, std=0.02 * t_scale)
        s_scale = 1.0 / math.sqrt(2.0 * max(1, self.cfg.spatial_gnn_layers + self.cfg.spatial_xattn_layers))
        for blk in self.spatial_encoder.gnn_layers:
            nn.init.normal_(blk.gnn_proj.weight, std=0.02 * s_scale)
            nn.init.normal_(blk.o_proj.weight, std=0.02 * s_scale)
            nn.init.normal_(blk.ffn.down.weight, std=0.02 * s_scale)
        for blk in self.spatial_encoder.xattn_layers:
            nn.init.normal_(blk.x_o.weight, std=0.02 * s_scale)
            nn.init.normal_(blk.s_o.weight, std=0.02 * s_scale)
            nn.init.normal_(blk.ffn.down.weight, std=0.02 * s_scale)
        # Zero-init FiLM gates so initial (1 + gamma) == 1.0 & scale post-refiner residuals smoothly
        nn.init.zeros_(self.post_refiner.c_film.weight)
        nn.init.zeros_(self.post_refiner.c_film.bias)
        nn.init.zeros_(self.post_refiner.k_film.weight)
        nn.init.zeros_(self.post_refiner.k_film.bias)
        p_scale = 1.0 / math.sqrt(2.0 * max(1, self.cfg.post_gnn_layers + self.cfg.post_xattn_layers))
        for blk in self.post_refiner.post_gnn_layers:
            nn.init.normal_(blk.x_o.weight, std=0.02 * p_scale)
            nn.init.normal_(blk.graphormer.gnn_proj.weight, std=0.02 * p_scale)
            nn.init.normal_(blk.graphormer.o_proj.weight, std=0.02 * p_scale)
            nn.init.normal_(blk.graphormer.ffn.down.weight, std=0.02 * p_scale)
        for blk in self.post_refiner.post_xattn_layers:
            nn.init.normal_(blk.x_o.weight, std=0.02 * p_scale)
            nn.init.normal_(blk.s_o.weight, std=0.02 * p_scale)
            nn.init.normal_(blk.ffn.down.weight, std=0.02 * p_scale)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.gradient_checkpointing = bool(enabled)
        self.spatial_encoder.gradient_checkpointing = bool(enabled)
        self.post_refiner.gradient_checkpointing = bool(enabled)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @classmethod
    def create_v2_200m(cls) -> "TwilightStruggleV2Policy":
        return cls(V2ModelConfig())

    @classmethod
    def create_small_test_model(cls) -> "TwilightStruggleV2Policy":
        """Compact ~2.5M preset for fast deterministic CPU unit tests."""
        return cls(
            V2ModelConfig(
                d_model=128,
                num_layers=2,
                num_heads=4,
                ffn_dim=256,
                spatial_dim=64,
                spatial_heads=4,
                spatial_gnn_layers=2,
                spatial_xattn_layers=1,
                spatial_ffn_dim=128,
                post_gnn_layers=1,
                post_xattn_layers=1,
                num_strat_tokens=2,
                ptr_dim=64,
                max_seq_len=512,
                value_scale=2.0,
            )
        )

    @torch.no_grad()
    def init_card_semantics_from_v1_checkpoint(self, v1_ckpt_path: str) -> bool:
        """Warm-initialize `card_sem_embed` directly from a v1 checkpoint (zero HF download!)."""
        p = Path(v1_ckpt_path)
        if not p.exists():
            return False
        if p.suffix.lower() == ".safetensors":
            from safetensors.torch import safe_open

            with safe_open(str(p), framework="pt", device="cpu") as f:
                if "prefix_adapter.card_semantic_embed.weight" not in f.keys():
                    return False
                w = f.get_tensor("prefix_adapter.card_semantic_embed.weight").float()
        else:
            payload = torch.load(str(p), map_location="cpu", weights_only=True)
            sd = payload.get("state_dict", payload)
            w = sd.get("prefix_adapter.card_semantic_embed.weight")
            if w is None:
                return False
            w = w.float()
        S = self.cfg.spatial_dim
        if w.shape == (NUM_CARDS, S):
            self.spatial_encoder.card_sem_embed.weight.data.copy_(
                w.to(device=self.spatial_encoder.card_sem_embed.weight.device)
            )
            return True
        if w.shape[0] == NUM_CARDS:
            w = w - w.mean(dim=0, keepdim=True)
            u, sv, _ = torch.linalg.svd(w, full_matrices=False)
            k = min(S, u.shape[1])
            proj = torch.zeros((NUM_CARDS, S), dtype=torch.float32)
            proj[:, :k] = u[:, :k] * sv[:k].unsqueeze(0)
            proj = proj / proj.std().clamp_min(1e-6) * 0.1
            self.spatial_encoder.card_sem_embed.weight.data.copy_(
                proj.to(device=self.spatial_encoder.card_sem_embed.weight.device)
            )
            return True
        return False

    def _embed_events(
        self,
        act_ids: torch.Tensor,
        sides: torch.Tensor,
        turns: torch.Tensor,
        ars: torch.Tensor,
        dec_types: torch.Tensor,
    ) -> torch.Tensor:
        tok_t = torch.zeros_like(turns)
        return (
            self.event_action_embed(act_ids)
            + self.event_side_embed(sides)
            + self.turn_embed(turns)
            + self.ar_embed(ars)
            + self.dec_type_embed(dec_types)
            + self.tok_type_embed(tok_t)
        )

    def _embed_decision_meta(
        self,
        x_dec: torch.Tensor,
        turns: torch.Tensor,
        ars: torch.Tensor,
        dec_types: torch.Tensor,
    ) -> torch.Tensor:
        tok_t = torch.ones_like(turns)
        return (
            x_dec
            + self.turn_embed(turns).to(dtype=x_dec.dtype)
            + self.ar_embed(ars).to(dtype=x_dec.dtype)
            + self.dec_type_embed(dec_types).to(dtype=x_dec.dtype)
            + self.tok_type_embed(tok_t).to(dtype=x_dec.dtype)
        )

    def _decode_heads(
        self,
        h_dec: torch.Tensor,             # [N, d_model]
        c_emb: torch.Tensor,             # [N, 84, S]
        k_emb: torch.Tensor,             # [N, 110, S]
        cmat: torch.Tensor,              # [N, 84, 20]
        kmat: torch.Tensor,              # [N, 110, 16]
        live_ids: torch.Tensor,          # [N, 16] long
        live_valid: torch.Tensor,        # [N, 16] bool
        legal_mask: torch.Tensor,        # [N, 774] bool
        critic_extra: Optional[torch.Tensor] = None,
        policy_only: bool = False,
    ) -> V2PolicyOutput:
        N = h_dec.shape[0]
        se = self.spatial_encoder
        # 1. Post-Temporal History-Conditioned FiLM + Country Graphormer + Hand<->Board Refiner
        h_final, c_ref, k_ref = self.post_refiner(
            h_dec=h_dec,
            c_emb=c_emb,
            k_emb=k_emb,
            live_ids=live_ids,
            live_valid=live_valid,
            a_norm_off=se.a_norm_off,
            a_sum=se.a_sum,
            edge_src=se.edge_src,
            edge_dst=se.edge_dst,
            bias_bucket=se.bias_bucket,
        )
        hd = h_final.dtype
        inv_sqrt_ptr = 1.0 / math.sqrt(float(self.cfg.ptr_dim))

        raw_logits = self.policy_head(h_final)  # [N, 774]

        # 2. Bilinear + FiLM Country Entity Pointer (`110..193`)
        c_legal = legal_mask[:, COUNTRY_ACTION_OFFSET : COUNTRY_ACTION_OFFSET + NUM_COUNTRIES].to(dtype=hd).unsqueeze(-1)
        c_in = torch.cat([c_ref.to(dtype=hd), cmat.to(dtype=hd), c_legal], dim=-1)
        c_key = self.country_ptr_feat(c_in)                 # [N, 84, ptr_dim]
        c_q = self.country_ptr_q(h_final).unsqueeze(1)      # [N, 1, ptr_dim]
        c_dot = (c_q * c_key).sum(dim=-1) * inv_sqrt_ptr    # [N, 84]
        c_mlp = self.country_ptr_out(F.silu(c_q + c_key)).squeeze(-1)
        c_delta = c_dot + c_mlp

        # 3. 6-Mode Bilinear + FiLM Joint `(Card x PlayMode)` + Single-Card Pointer (`0..109` & `224..773`)
        k_sel_legal = legal_mask[:, :NUM_CARDS].to(dtype=hd).unsqueeze(-1)
        k_mode_legal = (
            legal_mask[:, JOINT_AR_OFFSET : JOINT_AR_OFFSET + NUM_JOINT_MODES * NUM_CARDS]
            .view(N, NUM_JOINT_MODES, NUM_CARDS)
            .transpose(1, 2)
            .to(dtype=hd)
        )
        k_in = torch.cat([k_ref.to(dtype=hd), kmat.to(dtype=hd), k_sel_legal, k_mode_legal], dim=-1)
        k_key = self.card_ptr_feat(k_in)                                                    # [N, 110, ptr_dim]
        k_q = self.card_ptr_q(h_final).view(N, 1 + NUM_JOINT_MODES, self.cfg.ptr_dim)       # [N, 6, ptr_dim]
        k_dot = torch.matmul(k_key, k_q.transpose(1, 2)) * inv_sqrt_ptr                     # [N, 110, 6]
        k_ctx = self.card_ptr_ctx(h_final).unsqueeze(1)
        k_deltas = k_dot + self.card_ptr_out(F.silu(k_ctx + k_key))                         # [N, 110, 6]
        k_sel_delta = k_deltas[:, :, 0]                                                     # [N, 110]
        k_joint_delta = k_deltas[:, :, 1:].transpose(1, 2).reshape(N, NUM_JOINT_MODES * NUM_CARDS)

        delta_full = torch.cat(
            [
                k_sel_delta,
                c_delta,
                raw_logits.new_zeros((N, JOINT_AR_OFFSET - COUNTRY_ACTION_OFFSET - NUM_COUNTRIES)),
                k_joint_delta,
            ],
            dim=-1,
        )
        raw_logits = raw_logits + delta_full

        if policy_only:
            value = h_final.new_zeros((N,), dtype=torch.float32)
            opp_hand_logits = h_final.new_zeros((N, NUM_CARDS), dtype=torch.float32)
        else:
            if critic_extra is not None:
                ce = critic_extra.to(dtype=hd)
                critic_h = h_final + self.critic_priv_proj(ce[:, :BASE_CRITIC_EXTRA_DIM])
                if ce.shape[1] >= BASE_CRITIC_EXTRA_DIM + OPP_MODE_DIM:
                    critic_h = critic_h + self.critic_opp_proj(
                        ce[:, BASE_CRITIC_EXTRA_DIM : BASE_CRITIC_EXTRA_DIM + OPP_MODE_DIM]
                    )
            else:
                critic_h = h_final
            value = self.value_head(critic_h).squeeze(-1).float() * self.value_scale
            opp_hand_logits = self.belief_head(h_final).float()

        masked_logits, probs = self.action_clearance(raw_logits.float(), legal_mask)
        return V2PolicyOutput(
            masked_logits=masked_logits,
            probs=probs,
            value=value,
            opp_hand_logits=opp_hand_logits,
        )

    def forward_sequence(
        self,
        tok_is_dec: torch.Tensor,         # [B, L] bool (True strictly at valid decision positions)
        ev_act_ids: torch.Tensor,         # [B, L] long (0..774; ignored where tok_is_dec=True)
        ev_sides: torch.Tensor,           # [B, L] long (0..2)
        tok_turns: torch.Tensor,          # [B, L] long (0..10)
        tok_ars: torch.Tensor,            # [B, L] long (0..8)
        tok_dec_types: torch.Tensor,      # [B, L] long (0..13)
        dec_states: torch.Tensor,         # [N_dec, 3856] float32 (flattened in row-major order of tok_is_dec!)
        dec_legal_masks: torch.Tensor,    # [N_dec, 774] bool
        dec_critic_extra: Optional[torch.Tensor] = None,  # [N_dec, 228] float32
        policy_only: bool = False,
    ) -> V2PolicyOutput:
        """1-pass-per-game parallel causal forward across batched variable-length trajectories.

        Uses native Flash/SDPA `is_causal=True` (right-padding never contaminates valid causal positions!).
        Returns `V2PolicyOutput` aligned 1-to-1 with the `N_dec` decision steps.
        """
        B, L = tok_is_dec.shape
        device = tok_is_dec.device

        # 1. Run Spatial Board-Hand Encoder ONLY on actual decision tokens (zero waste on events/padding!)
        x_dec_raw, c_emb, k_emb, cmat, kmat, live_ids, live_valid = self.spatial_encoder(dec_states)

        # 2. Build full interleaved sequence `[B, L, d_model]`
        seq = self._embed_events(ev_act_ids, ev_sides, tok_turns, tok_ars, tok_dec_types)
        dec_meta_emb = self._embed_decision_meta(
            x_dec_raw,
            tok_turns[tok_is_dec],
            tok_ars[tok_is_dec],
            tok_dec_types[tok_is_dec],
        )
        seq = seq.to(dtype=dec_meta_emb.dtype)
        # Out-of-place masked scatter of decision tokens into the interleaved stream
        flat_dec_idx = torch.nonzero(tok_is_dec.reshape(-1), as_tuple=False).squeeze(-1)
        seq_flat = seq.reshape(B * L, self.d_model).index_copy(0, flat_dec_idx, dec_meta_emb)
        h = self.temporal_in_norm(seq_flat.view(B, L, self.d_model))

        # 3. Causal Time-Series Core (exact RoPE positions `0..L-1`, zero CUDA sync via max_pos=L)
        pos = torch.arange(L, device=device, dtype=torch.long)
        cos, sin = self.rope.get_cos_sin(pos, dtype=h.dtype, max_pos=L)
        cos = cos[None, None, :, :]  # [1, 1, L, head_dim]
        sin = sin[None, None, :, :]
        for blk in self.temporal_layers:
            if self.gradient_checkpointing and self.training:
                h = grad_checkpoint(blk.forward_parallel, h, cos, sin, use_reentrant=False)
            else:
                h = blk.forward_parallel(h, cos, sin)
        h = self.temporal_out_norm(h)

        # 4. Extract decision hidden states & decode Post-Temporal Spatial/Hand Refiner + Pointer Heads
        h_dec = h[tok_is_dec]  # [N_dec, d_model]
        return self._decode_heads(
            h_dec=h_dec,
            c_emb=c_emb,
            k_emb=k_emb,
            cmat=cmat,
            kmat=kmat,
            live_ids=live_ids,
            live_valid=live_valid,
            legal_mask=dec_legal_masks,
            critic_extra=dec_critic_extra,
            policy_only=policy_only,
        )

    def allocate_kv_cache(
        self,
        pool_size: int,
        init_cap: int = 256,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> KVCache:
        dev = device if device is not None else next(self.parameters()).device
        dt = dtype if dtype is not None else (
            torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        )
        head_dim = self.cfg.d_model // self.cfg.num_heads
        # Zero-initialize K/V caches so masked SDPA columns never encounter stale NaN/Inf allocator memory!
        return KVCache(
            k=torch.zeros((self.cfg.num_layers, pool_size, self.cfg.num_heads, init_cap, head_dim), dtype=dt, device=dev),
            v=torch.zeros((self.cfg.num_layers, pool_size, self.cfg.num_heads, init_cap, head_dim), dtype=dt, device=dev),
            lengths=torch.zeros((pool_size,), dtype=torch.long, device=dev),
        )

    @torch.no_grad()
    def step_kv(
        self,
        cache: KVCache,
        stream_ids: torch.Tensor,          # [B_act] long indices into `cache`
        ev_act_ids: torch.Tensor,          # [B_act, E_max] long (0..774; E_max can be 0)
        ev_sides: torch.Tensor,            # [B_act, E_max] long
        ev_turns: torch.Tensor,            # [B_act, E_max] long
        ev_ars: torch.Tensor,              # [B_act, E_max] long
        ev_dec_types: torch.Tensor,        # [B_act, E_max] long
        ev_counts: torch.Tensor,           # [B_act] long (# valid new events per stream in [0..E_max])
        dec_states: torch.Tensor,          # [B_act, 3856] float32
        dec_turns: torch.Tensor,           # [B_act] long
        dec_ars: torch.Tensor,             # [B_act] long
        dec_types: torch.Tensor,           # [B_act] long
        dec_legal_masks: torch.Tensor,     # [B_act, 774] bool
        dec_critic_extra: Optional[torch.Tensor] = None,
        policy_only: bool = False,
    ) -> V2PolicyOutput:
        """Vectorized hole-free KV-cache decode for `B_act` active streams with variable event bursts.

        For each stream `b`, appends its `ev_counts[b]` new event tokens followed by its 1 new decision
        token into `cache` contiguously with ZERO holes, and returns `V2PolicyOutput` for all `B_act`
        decision tokens — mathematically identical (0.0 FP32 parity) to `forward_sequence`!
        """
        B = stream_ids.shape[0]
        device = stream_ids.device
        E_max = ev_act_ids.shape[1]
        S_max = E_max + 1

        # 1. Spatial Board-Hand encode for the `B` new decision states
        x_dec_raw, c_emb, k_emb, cmat, kmat, live_ids, live_valid = self.spatial_encoder(dec_states)
        dec_tok = self._embed_decision_meta(x_dec_raw, dec_turns, dec_ars, dec_types)  # [B, D]

        # 2. Pack `[ev_0, ..., ev_{k-1}, dec_tok, pad...]` per stream into `[B, S_max, D]`
        chunk = dec_tok.new_zeros((B, S_max, self.d_model))
        if E_max > 0:
            ev_emb = self._embed_events(ev_act_ids, ev_sides, ev_turns, ev_ars, ev_dec_types).to(dtype=dec_tok.dtype)
            chunk[:, :E_max, :] = ev_emb
        b_arange = torch.arange(B, device=device)
        chunk[b_arange, ev_counts] = dec_tok
        h = self.temporal_in_norm(chunk)

        # 3. Compute exact hole-free RoPE positions, scatter positions, and causal mask
        cur_lens = cache.lengths[stream_ids]  # [B]
        step_lens = ev_counts + 1             # [B]
        max_cur_len = int(cur_lens.max().item()) if B > 0 else 0
        M_write = max_cur_len + S_max
        cache.ensure_capacity(M_write)

        rel_j = torch.arange(S_max, device=device, dtype=torch.long)
        write_pos = cur_lens.unsqueeze(1) + rel_j.unsqueeze(0)  # [B, S_max], strictly < M_write!
        cos, sin = self.rope.get_cos_sin(write_pos, dtype=h.dtype, max_pos=M_write)
        cos = cos.unsqueeze(1)  # [B, 1, S_max, head_dim]
        sin = sin.unsqueeze(1)

        k_idx = torch.arange(M_write, device=device, dtype=torch.long)[None, None, :]  # [1, 1, M_write]
        attn_mask = (k_idx <= write_pos.unsqueeze(2)).unsqueeze(1)  # [B, 1, S_max, M_write]

        # 4. Run Causal layers, sparsely writing only the S_max new tokens directly into `cache`
        for l_idx, blk in enumerate(self.temporal_layers):
            h = blk.forward_kv_step(
                h, cos, sin, cache.k[l_idx], cache.v[l_idx], stream_ids, write_pos, M_write, attn_mask
            )

        # Advance lengths ONLY by exact valid counts (`ev_counts + 1`), so any right-padding beyond
        # `cur_lens + step_lens` is overwritten cleanly on the very next call!
        cache.lengths[stream_ids] = cur_lens + step_lens

        h = self.temporal_out_norm(h)
        h_dec = h[b_arange, ev_counts]  # [B, D] — exact decision token position per stream!
        return self._decode_heads(
            h_dec=h_dec,
            c_emb=c_emb,
            k_emb=k_emb,
            cmat=cmat,
            kmat=kmat,
            live_ids=live_ids,
            live_valid=live_valid,
            legal_mask=dec_legal_masks,
            critic_extra=dec_critic_extra,
            policy_only=policy_only,
        )

    def create_rollout_shadow(self, device: torch.device) -> "TwilightStruggleV2Policy":
        """Create a fast eval rollout shadow with BF16 Linear weights on CUDA (norms/heads stay FP32).

        Call under `torch.amp.autocast("cuda", dtype=torch.bfloat16)` when `device.type == "cuda"`.
        """
        use_bf16 = (device.type == "cuda") and torch.cuda.is_bf16_supported()
        shadow = copy.deepcopy(self).to(device).eval()
        for p in shadow.parameters():
            p.requires_grad_(False)
        if use_bf16:
            for mod in (shadow.spatial_encoder, shadow.temporal_layers, shadow.post_refiner):
                for sub in mod.modules():
                    if isinstance(sub, nn.Linear):
                        sub.weight.data = sub.weight.data.to(torch.bfloat16)
                        if sub.bias is not None:
                            sub.bias.data = sub.bias.data.to(torch.bfloat16)
        return shadow

    @torch.no_grad()
    def sync_rollout_shadow_from(self, master: "TwilightStruggleV2Policy") -> None:
        """Fast parameter sync from FP32 master into BF16 shadow (skips dynamic RoPE cache buffers!)."""
        for p_dst, p_src in zip(self.parameters(), master.parameters()):
            p_dst.data.copy_(p_src.data, non_blocking=True)

    def save_checkpoint(self, path: str, extra_info: Optional[Dict[str, Any]] = None) -> None:
        """Atomic pickle-free checkpoint save (supports both `.safetensors` and `weights_only=True` `.pt`)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        cfg_dict = _sanitize_for_json(asdict(self.cfg))
        info_dict = _sanitize_for_json(extra_info or {})
        sd = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}

        fd, tmp_name = tempfile.mkstemp(prefix=f".{p.stem}.", suffix=p.suffix or ".pt", dir=str(p.parent))
        os.close(fd)
        try:
            if p.suffix.lower() == ".safetensors":
                from safetensors.torch import save_file

                save_file(
                    sd,
                    tmp_name,
                    metadata={
                        "model_cfg": json.dumps(cfg_dict, sort_keys=True),
                        "extra_info": json.dumps(info_dict, sort_keys=True),
                    },
                )
            else:
                torch.save(
                    {"model_cfg": cfg_dict, "extra_info": info_dict, "state_dict": sd},
                    tmp_name,
                )
            atomic_replace(tmp_name, str(p))
        except Exception:
            if os.path.exists(tmp_name):
                try:
                    os.remove(tmp_name)
                except OSError:
                    pass
            raise

    @classmethod
    def from_checkpoint_payload(
        cls,
        cfg_dict: Dict[str, Any],
        sd: Dict[str, torch.Tensor],
        extra_info: Optional[Dict[str, Any]] = None,
        device: torch.device | str = "cuda",
    ) -> Tuple["TwilightStruggleV2Policy", Dict[str, Any]]:
        cfg = V2ModelConfig(**cfg_dict)
        model = cls(cfg)
        model.load_state_dict(sd, strict=True)
        model.to(device)
        return model, (extra_info or {})

    @classmethod
    def load_checkpoint(
        cls, path: str, device: torch.device | str = "cuda"
    ) -> Tuple["TwilightStruggleV2Policy", Dict[str, Any]]:
        """100% pickle-free load (`.safetensors` or `torch.load(..., weights_only=True)`)."""
        p = Path(path)
        if p.suffix.lower() == ".safetensors":
            from safetensors.torch import safe_open

            with safe_open(str(p), framework="pt", device="cpu") as f:
                hdr = f.metadata() or {}
                cfg_dict = json.loads(hdr.get("model_cfg", "{}"))
                extra_info = json.loads(hdr.get("extra_info", "{}"))
                sd = {k: f.get_tensor(k) for k in f.keys()}
        else:
            payload = torch.load(str(p), map_location="cpu", weights_only=True)
            cfg_dict = payload["model_cfg"]
            extra_info = payload.get("extra_info", {})
            sd = dict(payload["state_dict"])

        return cls.from_checkpoint_payload(cfg_dict, sd, extra_info, device=device)


def build_v2_param_groups(
    model: nn.Module, lr: float, weight_decay: float = 1e-2
) -> List[Dict[str, Any]]:
    """Decoupled AdamW param groups: apply weight decay ONLY to 2D+ Linear weights!

    Strictly excludes (weight_decay=0.0):
      - All Norms (`RMSNorm`, `nn.LayerNorm`, including `q_norm` & `k_norm` so QK logit scale never decays!)
      - All biases & 1D parameter vectors
      - All `nn.Embedding` tables (`event_action_embed`, `card_sem_embed`, `struct_bias`, etc.)
      - Special learnable positional/type token parameters (`live_card_type_embed`, `strat_pos`)
    """
    no_decay_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, (nn.Embedding, nn.LayerNorm, RMSNorm)):
            for p in mod.parameters(recurse=False):
                no_decay_ids.add(id(p))

    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if (
            id(p) in no_decay_ids
            or p.ndim < 2
            or name.endswith(".bias")
            or "embed" in name
            or "strat_pos" in name
        ):
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    groups: List[Dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "lr": lr, "weight_decay": float(weight_decay)})
    if no_decay_params:
        groups.append({"params": no_decay_params, "lr": lr, "weight_decay": 0.0})
    return groups


__all__ = [
    "KVCache",
    "PostCountryGraphormerLayer",
    "PostTemporalSpatialRefiner",
    "V2ModelConfig",
    "V2PolicyOutput",
    "TwilightStruggleV2Policy",
    "atomic_replace",
    "build_v2_param_groups",
]
