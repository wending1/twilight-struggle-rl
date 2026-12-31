"""Hybrid Prefix-Conditioned HuggingFace LLM Policy with 100% Legal Action Clearance.

Architecture:
  Fixed-Length State Vector (3,738 floats)
      --> Modular BoardToPrefixAdapter (18 semantic soft prefix tokens in R^{d_model})
            * 2 Global + War-Stage + Reshuffle + Effects tokens
            * 7 Regional Board + Live Scoring tokens (6 regions + SE Asia)
            * 3 War-Era Card Pool tokens (Early War / Mid War / Late War)
            * 2 Hand & Known-Opponent-Hand tokens (fused with card embeddings)
            * 2 Current Decision & Legal Action Mask tokens
            * 2 Cross-Board Residual Summary tokens
      --> Concatenated with Embedded Action History Sequence (T x d_model)
      --> Open-Source HuggingFace Causal LM Backbone (e.g. Qwen/Qwen2.5-0.5B or 1.5B + LoRA)
      --> Heads:
            1. Policy Head + ActionClearanceLayer -> STRICTLY 100% legal action distribution
            2. Asymmetric Value Head (supports privileged critic state during training)
            3. Auxiliary 110-Card Opponent-Hand Belief Head (card counting / bluffing)
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from encoding.action_space import NUM_ACTIONS
from encoding.vectorizer import (
    ACTOR_STATE_DIM,
    BASE_ACTOR_STATE_DIM,
    BASE_CRITIC_EXTRA_DIM,
    CARD_FEAT_DIM,
    COUNTRY_FEAT_DIM,
    DECISION_AUX_DIM,
    EFFECTS_DIM,
    GLOBAL_DIM,
    LEGAL_MASK_DIM,
    OPP_MODE_DIM,
    REGION_FEAT_DIM,
    SCHEMA,
    TURN_PLAY_HIST_DIM,
)
from engine.board import ADJACENCY, NUM_COUNTRIES, REGION_COUNTRIES, SE_ASIA_COUNTRIES, Region
from engine.cards import EARLY_WAR_DECK_IDS, LATE_WAR_DECK_IDS, MID_WAR_DECK_IDS, NUM_CARDS


class ActionClearanceLayer(nn.Module):
    """Guarantees mathematically 100% legal action outputs from any policy logits.

    - Illegal actions receive -1e9 (fp32) logit masking -> exact 0.0 probability after softmax.
    - Guarantees zero gradient flow into illegal actions during RL/PPO updates.
    - Works identically for greedy argmax, temperature sampling, and PPO log_prob/entropy.
    """

    def __init__(self, neg_inf: float = -1e9):
        super().__init__()
        self.neg_inf = neg_inf

    def forward(
        self, raw_logits: torch.Tensor, legal_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if legal_mask.dtype != torch.bool:
            legal_mask = legal_mask > 0.5
        if legal_mask.device.type == "cpu" and not torch.all(legal_mask.any(dim=-1)):
            raise ValueError("ActionClearanceLayer received a state with ZERO legal actions!")

        logits_fp32 = raw_logits.float()
        masked_logits = torch.where(
            legal_mask,
            logits_fp32,
            torch.full_like(logits_fp32, self.neg_inf),
        )
        probs = F.softmax(masked_logits, dim=-1)
        # Enforce exact IEEE-754 0.0 on illegal entries & renormalize safely
        probs = probs * legal_mask.float()
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return masked_logits, probs


class SlotMLP(nn.Module):
    """Residual 2-layer projection from a structured vector block to k LLM prefix tokens."""

    def __init__(self, in_dim: int, d_model: int, num_tokens: int = 1, hidden_dim: int = 256):
        super().__init__()
        self.num_tokens = num_tokens
        self.d_model = d_model
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_tokens * d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return out.view(x.shape[0], self.num_tokens, self.d_model)


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively convert dicts/lists/NumPy scalars into pure JSON-safe Python primitives
    so both `.safetensors` metadata headers and `torch.load(..., weights_only=True)` stay 100% pickle-free.
    """
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return str(obj)


class BoardGraphConv(nn.Module):
    """2-layer true-topology PNA/GIN graph message passing over the exact 84-country Twilight Struggle map.

    Preserves exact degree-unnormalized neighbor counts alongside mean & sharp max channels:
      - Layer-0 input: `[cmat || deg_norm || (A_offdiag/4 @ cmat)]` (exact 1-hop neighbor sums + map degree)
      - Layers 1 & 2:  `[self || mean_neigh || max_neigh || sum_neigh]` across all 224 directed map borders
    so exact controlled-neighbor counts (realignment modifiers), regional isolation/encirclement, and
    sharp single-neighbor threats are never washed out by per-node `1/deg(u)` averaging.
    """

    def __init__(self, feat_dim: int = COUNTRY_FEAT_DIM, hidden_dim: int = 64):
        super().__init__()
        eye = torch.eye(NUM_COUNTRIES, dtype=torch.float32)
        adj_off = torch.zeros((NUM_COUNTRIES, NUM_COUNTRIES), dtype=torch.float32)
        edge_src: List[int] = []
        edge_dst: List[int] = []
        for u in range(NUM_COUNTRIES):
            for v in ADJACENCY[u]:
                adj_off[u, v] = 1.0
                edge_src.append(v)
                edge_dst.append(u)
        adj = eye + adj_off
        deg = adj.sum(dim=1, keepdim=True).clamp_min(1.0)
        a_norm = adj / deg  # Row-normalized mean aggregator (self + neighbors)
        a_sum = adj_off / 4.0  # Constant-scaled off-diagonal SUM aggregator (preserves exact neighbor counts!)
        deg_off = adj_off.sum(dim=1, keepdim=True)
        deg_norm = deg_off / deg_off.max().clamp_min(1.0)  # Exact map topological degree in [0.2, 1.0]
        self.register_buffer("a_norm", a_norm)
        # Non-persistent static topology buffers (zero checkpoint bloat, 100% backwards-compatible)
        self.register_buffer("a_sum", a_sum, persistent=False)
        self.register_buffer("deg_norm", deg_norm, persistent=False)
        self.register_buffer("edge_src", torch.tensor(edge_src, dtype=torch.long), persistent=False)
        self.register_buffer("edge_dst", torch.tensor(edge_dst, dtype=torch.long), persistent=False)

        self.in_proj = nn.Linear(feat_dim * 2 + 1, hidden_dim)
        self.msg1 = nn.Linear(hidden_dim * 4, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.msg2 = nn.Linear(hidden_dim * 4, feat_dim)
        self.norm2 = nn.LayerNorm(feat_dim)

    def _max_neighbor(self, h: torch.Tensor) -> torch.Tensor:
        # Sparse 224-edge amax gather-scatter (avoids dense [B, 84, 84, H] tensor)
        B, _, H = h.shape
        src_h = h.index_select(1, self.edge_src)
        idx = self.edge_dst.view(1, -1, 1).expand(B, -1, H)
        out = torch.full_like(h, float("-inf"))
        out.scatter_reduce_(1, idx, src_h, reduce="amax", include_self=False)
        return out

    def forward(self, cmat: torch.Tensor) -> torch.Tensor:
        # cmat: [B, 84, F] — torch.matmul broadcasts [84, 84] @ [B, 84, F] cleanly via cuBLAS strided GEMM
        a_sum_c = self.a_sum.to(dtype=cmat.dtype)
        deg_f = self.deg_norm.to(dtype=cmat.dtype).unsqueeze(0).expand(cmat.shape[0], -1, -1)
        cmat_in = torch.cat([cmat, deg_f, torch.matmul(a_sum_c, cmat)], dim=-1)
        h = F.silu(self.in_proj(cmat_in))
        a_norm = self.a_norm.to(dtype=h.dtype)
        a_sum_h = self.a_sum.to(dtype=h.dtype)
        nb1_mean = torch.matmul(a_norm, h)
        nb1_max = self._max_neighbor(h)
        nb1_sum = torch.matmul(a_sum_h, h)
        h = self.norm1(h + F.silu(self.msg1(torch.cat([h, nb1_mean, nb1_max, nb1_sum], dim=-1))))
        nb2_mean = torch.matmul(a_norm, h)
        nb2_max = self._max_neighbor(h)
        nb2_sum = torch.matmul(a_sum_h, h)
        out = self.norm2(cmat + self.msg2(torch.cat([h, nb2_mean, nb2_max, nb2_sum], dim=-1)))
        return out


class BoardToPrefixAdapter(nn.Module):
    """Projects the fixed-length 3,738-dim Twilight Struggle state vector into 18 LLM prefix tokens."""

    NUM_PREFIX_TOKENS = 18

    def __init__(
        self,
        d_model: int,
        hidden_dim: int = 256,
        use_graph_conv: bool = False,
        decision_ctx_v2: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.use_graph_conv = use_graph_conv
        self.decision_ctx_v2 = decision_ctx_v2
        self.graph_conv = BoardGraphConv(COUNTRY_FEAT_DIM, hidden_dim=64) if use_graph_conv else None

        # Precompute fixed index buffers on-device (non-persistent -> zero checkpoint bloat & zero H2D copies per forward!)
        region_lists = [REGION_COUNTRIES[r] for r in Region] + [SE_ASIA_COUNTRIES]
        era_lists = [EARLY_WAR_DECK_IDS, MID_WAR_DECK_IDS, LATE_WAR_DECK_IDS]
        self._num_regions = len(region_lists)
        self._num_eras = len(era_lists)
        for r_i, cids in enumerate(region_lists):
            self.register_buffer(f"_reg_idx_{r_i}", torch.tensor(cids, dtype=torch.long), persistent=False)
        for e_i, kids in enumerate(era_lists):
            self.register_buffer(f"_era_idx_{e_i}", torch.tensor(kids, dtype=torch.long), persistent=False)

        # 1. Global + WarStage + Reshuffle + Effects -> 2 tokens
        self.global_proj = SlotMLP(GLOBAL_DIM + EFFECTS_DIM, d_model, num_tokens=2, hidden_dim=hidden_dim)

        # 2. 6 Regions + SE Asia -> 7 tokens (each sees its countries + its live scoring summary)
        self.region_projs = nn.ModuleList(
            [
                SlotMLP(len(cids) * COUNTRY_FEAT_DIM + REGION_FEAT_DIM, d_model, num_tokens=1, hidden_dim=hidden_dim)
                for cids in region_lists
            ]
        )

        # 3. 3 War-Era Card Pools (EW, MW, LW) -> 3 tokens (captures reshuffle & deck cycle!)
        self.era_projs = nn.ModuleList(
            [
                SlotMLP(len(kids) * CARD_FEAT_DIM, d_model, num_tokens=1, hidden_dim=hidden_dim)
                for kids in era_lists
            ]
        )

        # 3b. Zero-init residual Semantic Card-Counting (Unseen Deck vs Discard) & Full-Turn Play History -> Slot 3
        deck_hist_in_dim = hidden_dim * 5 + TURN_PLAY_HIST_DIM
        self.deck_hist_in = nn.Sequential(
            nn.LayerNorm(deck_hist_in_dim),
            nn.Linear(deck_hist_in_dim, hidden_dim),
            nn.SiLU(),
        )
        self.deck_hist_out = nn.Linear(hidden_dim, 3 * d_model)
        nn.init.zeros_(self.deck_hist_out.weight)
        nn.init.zeros_(self.deck_hist_out.bias)

        # 4. My Hand & Known Opponent Hand summary -> 2 tokens
        # Optional learnable card semantic table (can be initialized from frozen HF LLM card text embeddings!)
        self.card_semantic_embed = nn.Embedding(NUM_CARDS, hidden_dim)
        self.hand_proj = SlotMLP(hidden_dim * 2 + CARD_FEAT_DIM * 2, d_model, num_tokens=2, hidden_dim=hidden_dim)

        # 5. Current Decision & Legal Action Mask -> 2 tokens (LLM directly observes what is legal!)
        self.legal_proj = SlotMLP(LEGAL_MASK_DIM + 20, d_model, num_tokens=2, hidden_dim=hidden_dim)

        # 5b. Zero-init residual Decision Context Adapter (g[86:96] + sub-decision kind/flags + active card embedding)
        dec_aux_in_dim = 10 + (DECISION_AUX_DIM - 1) + hidden_dim
        self.decision_aux_in = nn.Sequential(
            nn.LayerNorm(dec_aux_in_dim),
            nn.Linear(dec_aux_in_dim, hidden_dim),
            nn.SiLU(),
        )
        self.decision_aux_out = nn.Linear(hidden_dim, 2 * d_model)
        nn.init.zeros_(self.decision_aux_out.weight)
        nn.init.zeros_(self.decision_aux_out.bias)

        # 6. Full-vector Global Residual Summary -> 2 tokens (strictly BASE_ACTOR_STATE_DIM=3738 for ckpt compat!)
        self.full_proj = SlotMLP(BASE_ACTOR_STATE_DIM, d_model, num_tokens=2, hidden_dim=hidden_dim)

        # Learnable slot positional embeddings + output LayerNorm matching LLM scale
        self.slot_pos_embed = nn.Parameter(torch.randn(1, self.NUM_PREFIX_TOKENS, d_model) * 0.02)
        self.out_norm = nn.LayerNorm(d_model)

    def forward_with_entities(
        self, state_vec: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convert state_vec [B, 3802 or 3738] -> (prefix [B, 18, d], cmat_raw [B, 84, 18], cmat_gnn [B, 84, 18], kmat [B, 110, 16])."""
        B = state_vec.shape[0]
        base_vec = state_vec[:, :BASE_ACTOR_STATE_DIM]
        g = base_vec[:, SCHEMA.global_slice]
        eff = base_vec[:, SCHEMA.effects_slice]
        cmat_raw = base_vec[:, SCHEMA.countries_slice].view(B, NUM_COUNTRIES, COUNTRY_FEAT_DIM)
        cmat = self.graph_conv(cmat_raw) if self.graph_conv is not None else cmat_raw
        kmat = base_vec[:, SCHEMA.cards_slice].view(B, NUM_CARDS, CARD_FEAT_DIM)
        rmat = base_vec[:, SCHEMA.regions_slice].view(B, 7, REGION_FEAT_DIM)
        lmask = base_vec[:, SCHEMA.legal_mask_slice]

        tokens = []
        # Slot 1: Global + Reshuffle + Effects (2 tokens)
        tokens.append(self.global_proj(torch.cat([g, eff], dim=-1)))

        # Slot 2: 7 Regions (7 tokens)
        for r_i in range(self._num_regions):
            cids = getattr(self, f"_reg_idx_{r_i}")
            r_countries = cmat.index_select(1, cids).reshape(B, -1)
            r_summary = rmat[:, r_i, :]
            tokens.append(self.region_projs[r_i](torch.cat([r_countries, r_summary], dim=-1)))

        # Slot 3: 3 War-Era Card Pools (3 tokens)
        for e_i in range(self._num_eras):
            kids = getattr(self, f"_era_idx_{e_i}")
            e_cards = kmat.index_select(1, kids).reshape(B, -1)
            tokens.append(self.era_projs[e_i](e_cards))

        # Slot 4: My Hand + Known Opponent Hand semantic pooling (2 tokens)
        all_card_sem = self.card_semantic_embed.weight.unsqueeze(0).expand(B, -1, -1)  # [B, 110, H]
        my_hand_w = kmat[:, :, 0:1]        # zone 0 = IN_MY_HAND
        opp_known_w = kmat[:, :, 1:2]      # zone 1 = KNOWN_IN_OPP_HAND
        my_sem = (all_card_sem * my_hand_w).sum(dim=1) / my_hand_w.sum(dim=1).clamp_min(1.0)
        opp_sem = (all_card_sem * opp_known_w).sum(dim=1) / opp_known_w.sum(dim=1).clamp_min(1.0)
        my_feat = (kmat * my_hand_w).sum(dim=1) / my_hand_w.sum(dim=1).clamp_min(1.0)
        opp_feat = (kmat * opp_known_w).sum(dim=1) / opp_known_w.sum(dim=1).clamp_min(1.0)
        tokens.append(self.hand_proj(torch.cat([my_sem, opp_sem, my_feat, opp_feat], dim=-1)))

        # Slot 5: Current Decision context (20 floats) + Legal Action Mask (2 tokens)
        decision_ctx = g[:, 66:86] if self.decision_ctx_v2 else g[:, -20:]
        tokens.append(self.legal_proj(torch.cat([lmask, decision_ctx], dim=-1)))

        # Slot 6: Full-State Cross-Board Summary (2 tokens)
        tokens.append(self.full_proj(base_vec))

        prefix = self.out_norm(torch.cat(tokens, dim=1) + self.slot_pos_embed)  # [B, 18, d_model]

        # Residual Slot-3 Semantic Card-Counting (Unseen Deck/Hand vs Discard Pile + Current-Turn Card Plays)
        unseen_w = kmat[:, :, 5:6]                     # Zone 5 = yet to be drawn in deck OR secret opp hand
        unseen_opp_w = unseen_w * kmat[:, :, 11:12]    # Unseen active opponent event threats
        unseen_sc_w = unseen_w * kmat[:, :, 13:14]     # Unseen active regional scoring cards
        discard_w = kmat[:, :, 2:3]                    # Zone 2 = safely in Discard Pile until reshuffle
        unseen_sem = (all_card_sem * unseen_w).sum(dim=1) / unseen_w.sum(dim=1).clamp_min(1.0)
        unseen_opp_sem = (all_card_sem * unseen_opp_w).sum(dim=1) / unseen_opp_w.sum(dim=1).clamp_min(1.0)
        unseen_sc_sem = (all_card_sem * unseen_sc_w).sum(dim=1) / unseen_sc_w.sum(dim=1).clamp_min(1.0)
        discard_sem = (all_card_sem * discard_w).sum(dim=1) / discard_w.sum(dim=1).clamp_min(1.0)

        aux_end = BASE_ACTOR_STATE_DIM + DECISION_AUX_DIM
        if state_vec.shape[1] >= ACTOR_STATE_DIM:
            turn_hist = state_vec[:, aux_end:ACTOR_STATE_DIM]
        else:
            turn_hist = state_vec.new_zeros((B, TURN_PLAY_HIST_DIM))
        opp_turn_w = (turn_hist > 0.0).unsqueeze(-1).to(all_card_sem.dtype)
        opp_turn_sem = (all_card_sem * opp_turn_w).sum(dim=1) / opp_turn_w.sum(dim=1).clamp_min(1.0)
        deck_hist_full = torch.cat(
            [unseen_sem, unseen_opp_sem, unseen_sc_sem, discard_sem, opp_turn_sem, turn_hist], dim=-1
        )
        slot3_delta = self.deck_hist_out(self.deck_hist_in(deck_hist_full)).view(B, 3, self.d_model)

        # Residual Slot-5 enrichment (exact 0.0 at step 0 when loading pre-upgrade checkpoints!)
        sem_dim = self.card_semantic_embed.embedding_dim
        if state_vec.shape[1] >= aux_end:
            aux = state_vec[:, BASE_ACTOR_STATE_DIM:aux_end]
            act_cidx = torch.round(aux[:, 0]).long()
            has_card = ((act_cidx >= 0) & (act_cidx < NUM_CARDS)).unsqueeze(-1).to(state_vec.dtype)
            act_sem = self.card_semantic_embed(act_cidx.clamp(0, NUM_CARDS - 1)) * has_card
            aux_tail = aux[:, 1:]
        else:
            aux_tail = state_vec.new_zeros((B, DECISION_AUX_DIM - 1))
            act_sem = state_vec.new_zeros((B, sem_dim))
        dec_full = torch.cat([g[:, 86:96], aux_tail, act_sem], dim=-1)
        slot5_delta = self.decision_aux_out(self.decision_aux_in(dec_full)).view(B, 2, self.d_model)
        prefix = torch.cat(
            [
                prefix[:, :9],
                prefix[:, 9:12] + slot3_delta,
                prefix[:, 12:14],
                prefix[:, 14:16] + slot5_delta,
                prefix[:, 16:],
            ],
            dim=1,
        )
        return prefix, cmat_raw, cmat, kmat

    def forward(self, state_vec: torch.Tensor) -> torch.Tensor:
        """Convert state_vec [B, 3802 or 3738] -> soft prefix embeddings [B, 18, d_model]."""
        prefix, _, _, _ = self.forward_with_entities(state_vec)
        return prefix


@dataclass
class PolicyOutput:
    masked_logits: torch.Tensor    # [B, 224] fp32 (-1e9 on illegal)
    probs: torch.Tensor            # [B, 224] fp32 (strictly 0.0 on illegal)
    value: torch.Tensor            # [B] fp32 in [-1, 1]
    opp_hand_logits: torch.Tensor  # [B, 110] fp32 (auxiliary belief head)


class TwilightStruggleLLMPolicy(nn.Module):
    """Open-Source HuggingFace Causal LM wired to Twilight Struggle vector & action sequence."""

    @staticmethod
    def _patch_backbone_fused_rmsnorm(backbone: nn.Module) -> None:
        """Fuse 5-kernel Python Qwen2RMSNorm (which upcasts the [B, L, D] residual stream to fp32
        and wastes ~4.2 GiB of saved activations) into PyTorch's native fused CUDA `F.rms_norm`.
        Preserves FP32 master `self.weight`, FP32 variance accumulation, and identical state_dict keys.
        """
        def _fused_rmsnorm_forward(self_rn: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
            in_dt = hidden_states.dtype
            w = self_rn.weight
            w_cast = w if w.dtype == in_dt else w.to(in_dt)
            return F.rms_norm(hidden_states, (w.shape[0],), w_cast, getattr(self_rn, "variance_epsilon", 1e-6))

        for sub in backbone.modules():
            if (
                sub.__class__.__name__.endswith("RMSNorm")
                and hasattr(sub, "weight")
                and hasattr(sub, "variance_epsilon")
            ):
                sub.forward = types.MethodType(_fused_rmsnorm_forward, sub)

    def __init__(
        self,
        backbone: nn.Module,
        d_model: int,
        adapter_hidden: int = 256,
        model_meta: Optional[Dict] = None,
        use_graph_conv: bool = False,
    ):
        super().__init__()
        self._patch_backbone_fused_rmsnorm(backbone)
        self.backbone = backbone
        self.d_model = d_model
        self.adapter_hidden = adapter_hidden
        self.model_meta: Dict = model_meta or {"backbone_type": "custom", "d_model": d_model, "adapter_hidden": adapter_hidden}
        self.value_scale: float = float(self.model_meta.get("value_scale", 1.0))

        # 1. Fixed-length vector -> 18 structured soft prefix tokens
        self.prefix_adapter = BoardToPrefixAdapter(
            d_model=d_model,
            hidden_dim=adapter_hidden,
            use_graph_conv=use_graph_conv,
            decision_ctx_v2=bool(self.model_meta.get("decision_ctx_v2", False)),
        )

        # 2. Action history sequence embeddings (224 actions + 3 relative sides: PAD/ME/OPP)
        self.action_embed = nn.Embedding(NUM_ACTIONS + 1, d_model, padding_idx=NUM_ACTIONS)
        self.side_embed = nn.Embedding(3, d_model, padding_idx=0)
        self.seq_norm = nn.LayerNorm(d_model)

        # 3. Output heads + zero-init residual Entity-Aligned Card & Country Pointer Heads
        self.policy_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, NUM_ACTIONS),
        )
        ptr_dim = 128
        # Pure raw GNN country node state (18) + legal mask bit (1) = 19 (zero hardcoded cost/margin formulas!)
        country_ptr_in_dim = COUNTRY_FEAT_DIM + 1
        self.country_ptr_ctx = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, ptr_dim))
        self.country_ptr_feat = nn.Sequential(
            nn.LayerNorm(country_ptr_in_dim), nn.Linear(country_ptr_in_dim, ptr_dim)
        )
        self.country_ptr_out = nn.Linear(ptr_dim, 1)
        nn.init.zeros_(self.country_ptr_out.weight)
        nn.init.zeros_(self.country_ptr_out.bias)

        card_ptr_in_dim = CARD_FEAT_DIM + adapter_hidden + 1  # kmat(16) + card_sem(H) + legal
        self.card_ptr_ctx = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, ptr_dim))
        self.card_ptr_feat = nn.Sequential(nn.LayerNorm(card_ptr_in_dim), nn.Linear(card_ptr_in_dim, ptr_dim))
        self.card_ptr_out = nn.Linear(ptr_dim, 1)
        nn.init.zeros_(self.card_ptr_out.weight)
        nn.init.zeros_(self.card_ptr_out.bias)

        self.action_clearance = ActionClearanceLayer()

        # Asymmetric Critic: accepts privileged deck/hand (220) + zero-init residual opponent-bucket conditioning (6)
        self.critic_priv_proj = nn.Sequential(
            nn.Linear(BASE_CRITIC_EXTRA_DIM, adapter_hidden),
            nn.SiLU(),
            nn.Linear(adapter_hidden, d_model),
        )
        self.critic_opp_in = nn.Sequential(nn.Linear(OPP_MODE_DIM, 64), nn.SiLU())
        self.critic_opp_out = nn.Linear(64, d_model)
        nn.init.zeros_(self.critic_opp_out.weight)
        nn.init.zeros_(self.critic_opp_out.bias)
        self.value_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, adapter_hidden),
            nn.SiLU(),
            nn.Linear(adapter_hidden, 1),
            nn.Tanh(),
        )

        # Auxiliary Belief Head: predicts which cards are currently in opponent's hand
        self.belief_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, NUM_CARDS),
        )

    @classmethod
    def from_huggingface(
        cls,
        model_name_or_path: str = "Qwen/Qwen2.5-0.5B",
        use_lora: bool = True,
        lora_r: int = 16,
        lora_alpha: int = 32,
        adapter_hidden: int = 256,
        torch_dtype: torch.dtype = torch.bfloat16,
    ) -> "TwilightStruggleLLMPolicy":
        """Load any open-source HuggingFace Causal LM (e.g. Qwen2.5-0.5B / 1.5B) + LoRA."""
        from transformers import AutoModel

        backbone = AutoModel.from_pretrained(
            model_name_or_path,
            dtype=torch_dtype,
            use_kernels=False,
            attn_implementation="sdpa",
        )
        if use_lora:
            from peft import LoraConfig, get_peft_model

            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=0.0,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                bias="none",
            )
            backbone = get_peft_model(backbone, lora_cfg)

        d_model = int(backbone.config.hidden_size)
        meta = {
            "backbone_type": "hf",
            "model_name": model_name_or_path,
            "use_lora": use_lora,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "adapter_hidden": adapter_hidden,
            "d_model": d_model,
            "decision_ctx_v2": True,
            "value_scale": 2.0,
        }
        return cls(backbone=backbone, d_model=d_model, adapter_hidden=adapter_hidden, model_meta=meta)

    @classmethod
    def create_local_prototype_qwen(
        cls,
        hidden_size: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        adapter_hidden: int = 256,
    ) -> "TwilightStruggleLLMPolicy":
        """Instantiate an exact Qwen2Model architecture offline (zero download) for fast local tests."""
        from transformers import Qwen2Config, Qwen2Model

        cfg = Qwen2Config(
            vocab_size=512,
            hidden_size=hidden_size,
            intermediate_size=hidden_size * 4,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=num_heads,
            max_position_embeddings=512,
        )
        backbone = Qwen2Model(cfg)
        meta = {
            "backbone_type": "local_qwen",
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "adapter_hidden": adapter_hidden,
            "d_model": hidden_size,
            "decision_ctx_v2": True,
            "value_scale": 2.0,
        }
        return cls(backbone=backbone, d_model=hidden_size, adapter_hidden=adapter_hidden, model_meta=meta)

    def save_checkpoint(self, path: str, extra_info: Optional[Dict] = None) -> None:
        """Atomically save a compact, pickle-free checkpoint (`.safetensors` or `weights_only=True`-safe `.pt`)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        full_sd = self.state_dict()
        is_hf_lora = (
            self.model_meta.get("backbone_type") == "hf" and bool(self.model_meta.get("use_lora", True))
        )
        if is_hf_lora:
            compact_sd = {
                k: v.detach().cpu().contiguous()
                for k, v in full_sd.items()
                if (not k.startswith("backbone.")) or ("lora_" in k)
            }
        else:
            compact_sd = {k: v.detach().cpu().contiguous() for k, v in full_sd.items()}
        clean_meta = _sanitize_for_json(self.model_meta)
        clean_extra = _sanitize_for_json(extra_info or {})

        fd, tmp_name = tempfile.mkstemp(dir=str(p.parent), prefix=f".{p.stem}_", suffix=".tmp")
        os.close(fd)
        try:
            if p.suffix.lower() == ".safetensors":
                from safetensors.torch import save_file as st_save_file

                st_save_file(
                    compact_sd,
                    tmp_name,
                    metadata={
                        "model_meta": json.dumps(clean_meta),
                        "extra_info": json.dumps(clean_extra),
                    },
                )
            else:
                payload = {
                    "model_meta": clean_meta,
                    "state_dict": compact_sd,
                    "extra_info": clean_extra,
                }
                torch.save(payload, tmp_name)
            for attempt in range(12):
                try:
                    os.replace(tmp_name, str(p))
                    return
                except PermissionError:
                    if attempt == 11:
                        raise
                    time.sleep(0.04)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

    @classmethod
    def create_full_rl_transformer(
        cls,
        hidden_size: int = 512,
        num_layers: int = 8,
        num_heads: int = 8,
        intermediate_size: Optional[int] = None,
        adapter_hidden: int = 384,
        use_graph_conv: bool = False,
        init_card_semantics_from_hf: Optional[str] = "Qwen/Qwen2.5-0.5B",
        torch_dtype: torch.dtype = torch.float32,
    ) -> "TwilightStruggleLLMPolicy":
        """Dedicated Full-RL Game Transformer (Qwen2 architecture, 100% trainable parameters, NO LoRA!)
        optionally equipped with 84-country Graph Message Passing and initialized with real HuggingFace
        LLM semantic embeddings of all 110 card texts.
        """
        from transformers import Qwen2Config, Qwen2Model

        inter = intermediate_size or (hidden_size * 3)
        cfg = Qwen2Config(
            vocab_size=512,
            hidden_size=hidden_size,
            intermediate_size=inter,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=num_heads,
            max_position_embeddings=512,
        )
        backbone = Qwen2Model(cfg).to(dtype=torch_dtype)
        meta = {
            "backbone_type": "full_rl_qwen",
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "intermediate_size": inter,
            "adapter_hidden": adapter_hidden,
            "use_graph_conv": use_graph_conv,
            "d_model": hidden_size,
            "hf_card_semantics": init_card_semantics_from_hf,
            "decision_ctx_v2": True,
            "value_scale": 2.0,
        }
        policy = cls(
            backbone=backbone,
            d_model=hidden_size,
            adapter_hidden=adapter_hidden,
            model_meta=meta,
            use_graph_conv=use_graph_conv,
        )

        if init_card_semantics_from_hf:
            try:
                from transformers import AutoModel, AutoTokenizer
                from engine.cards import CARDS

                tok = AutoTokenizer.from_pretrained(init_card_semantics_from_hf)
                hf_m = AutoModel.from_pretrained(
                    init_card_semantics_from_hf, dtype=torch.float32, use_kernels=False, attn_implementation="sdpa"
                )
                hf_m.eval()
                texts = [f"{c.name} ({c.ops} Ops, {c.side.name}, {c.era.name}): {c.text}" for c in CARDS]
                enc = tok(texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
                with torch.no_grad():
                    out = hf_m(**enc).last_hidden_state
                    mask = enc["attention_mask"].unsqueeze(-1).float()
                    pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)  # [110, hf_dim]
                    # PCA / SVD projection into adapter_hidden
                    pooled = pooled - pooled.mean(dim=0, keepdim=True)
                    u, s, _ = torch.linalg.svd(pooled, full_matrices=False)
                    k = min(adapter_hidden, u.shape[1])
                    sem = torch.zeros((NUM_CARDS, adapter_hidden), dtype=torch.float32)
                    sem[:, :k] = u[:, :k] * s[:k].unsqueeze(0)
                    sem = sem / sem.std().clamp_min(1e-6) * 0.1
                    policy.prefix_adapter.card_semantic_embed.weight.data.copy_(sem)
                del hf_m
            except Exception:
                pass

        return policy

    @classmethod
    def load_checkpoint(
        cls, path: str, device: torch.device | str = "cuda"
    ) -> Tuple["TwilightStruggleLLMPolicy", Dict]:
        """Reconstruct model safely (pickle-free `.safetensors` or `torch.load(..., weights_only=True)`)."""
        p = Path(path)
        if p.suffix.lower() == ".safetensors":
            from safetensors.torch import safe_open

            with safe_open(str(p), framework="pt", device="cpu") as f:
                hdr = f.metadata() or {}
                meta = json.loads(hdr.get("model_meta", "{}"))
                extra_info = json.loads(hdr.get("extra_info", "{}"))
                sd = {k: f.get_tensor(k) for k in f.keys()}
        else:
            payload = torch.load(str(p), map_location="cpu", weights_only=True)
            meta = payload["model_meta"]
            extra_info = payload.get("extra_info", {})
            sd = dict(payload["state_dict"])
        if meta["backbone_type"] == "hf":
            model = cls.from_huggingface(
                model_name_or_path=meta["model_name"],
                use_lora=meta.get("use_lora", True),
                lora_r=meta.get("lora_r", 16),
                lora_alpha=meta.get("lora_alpha", 32),
                adapter_hidden=meta.get("adapter_hidden", 256),
            )
        elif meta["backbone_type"] == "full_rl_qwen":
            model = cls.create_full_rl_transformer(
                hidden_size=meta.get("hidden_size", 512),
                num_layers=meta.get("num_layers", 8),
                num_heads=meta.get("num_heads", 8),
                intermediate_size=meta.get("intermediate_size"),
                adapter_hidden=meta.get("adapter_hidden", 384),
                use_graph_conv=meta.get("use_graph_conv", False),
                init_card_semantics_from_hf=None,  # Weights already in checkpoint!
            )
        else:
            model = cls.create_local_prototype_qwen(
                hidden_size=meta.get("hidden_size", 256),
                num_layers=meta.get("num_layers", 4),
                num_heads=meta.get("num_heads", 4),
                adapter_hidden=meta.get("adapter_hidden", 256),
            )
        # Seamlessly expand `critic_opp_in.0.weight` when adding new training style buckets (e.g. 6 -> 8)
        opp_w_key = "critic_opp_in.0.weight"
        if opp_w_key in sd:
            old_w = sd[opp_w_key]
            target_w = model.critic_opp_in[0].weight
            if old_w.ndim == 2 and old_w.shape[0] == target_w.shape[0] and old_w.shape[1] < target_w.shape[1]:
                expanded = torch.zeros_like(target_w, dtype=old_w.dtype)
                expanded[:, : old_w.shape[1]] = old_w
                style_mean = old_w[:, 2 : old_w.shape[1]].mean(dim=1, keepdim=True) if old_w.shape[1] > 2 else old_w.mean(dim=1, keepdim=True)
                expanded[:, old_w.shape[1] :] = style_mean
                sd[opp_w_key] = expanded
        # Zero-init expand `BoardGraphConv` input/message weights (`in_proj: F -> 2F+1`,
        # `msg1/msg2: 2H/3H -> 4H`) for exact 0.0 bit-for-bit backwards compatibility!
        named_params = dict(model.named_parameters())
        for gnn_w_key in (
            "prefix_adapter.graph_conv.in_proj.weight",
            "prefix_adapter.graph_conv.msg1.weight",
            "prefix_adapter.graph_conv.msg2.weight",
        ):
            if gnn_w_key in sd and gnn_w_key in named_params:
                old_w = sd[gnn_w_key]
                target_w = named_params[gnn_w_key]
                if (
                    old_w.ndim == 2
                    and target_w.ndim == 2
                    and old_w.shape[0] == target_w.shape[0]
                    and old_w.shape[1] < target_w.shape[1]
                ):
                    expanded = torch.zeros_like(target_w, dtype=old_w.dtype)
                    expanded[:, : old_w.shape[1]] = old_w
                    sd[gnn_w_key] = expanded
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys loading checkpoint {path}: {unexpected[:5]}")
        optional_upgrade_prefixes = (
            "prefix_adapter.decision_aux_",
            "prefix_adapter.deck_hist_",
            "country_ptr_",
            "card_ptr_",
            "critic_opp_",
        )
        is_hf_lora = meta["backbone_type"] == "hf" and bool(meta.get("use_lora", True))
        bad_missing = [
            k
            for k in missing
            if not k.startswith(optional_upgrade_prefixes)
            and ((not is_hf_lora) or (not k.startswith("backbone.") or "lora_" in k))
        ]
        if bad_missing:
            raise RuntimeError(f"Missing required keys loading checkpoint {path}: {bad_missing[:5]}")
        model.model_meta["decision_ctx_v2"] = bool(meta.get("decision_ctx_v2", False))
        model.prefix_adapter.decision_ctx_v2 = model.model_meta["decision_ctx_v2"]
        model.value_scale = float(meta.get("value_scale", 1.0))
        model.model_meta["value_scale"] = model.value_scale
        model = model.to(device)
        return model, extra_info

    def _encode_backbone_and_policy(
        self,
        state_vec: torch.Tensor,
        legal_mask: torch.Tensor,
        action_hist_ids: torch.Tensor,
        action_hist_sides: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Shared single-pass Backbone + GNN + Entity-Aligned Pointer Logits (`h_head, raw_logits`)."""
        B = state_vec.shape[0]
        use_amp = (state_vec.device.type == "cuda") and torch.cuda.is_bf16_supported()
        backbone_dtype = next(self.backbone.parameters()).dtype

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            prefix_embeds, cmat_raw, cmat_gnn, kmat = self.prefix_adapter.forward_with_entities(state_vec.float())
            hist_embeds = self.seq_norm(
                self.action_embed(action_hist_ids) + self.side_embed(action_hist_sides)
            )
            inputs_embeds = torch.cat([prefix_embeds, hist_embeds], dim=1)
            if not use_amp:
                inputs_embeds = inputs_embeds.to(backbone_dtype)

            last_idx = (prefix_embeds.shape[1] + (action_hist_sides > 0).long().sum(dim=1)) - 1
            # Bypass HuggingFace `create_causal_mask` -> `find_packed_sequence_indices` GPU->CPU `.all()` sync
            # (0.0 bit-for-bit identical SDPA `is_causal=True` output, zero stream stalls!).
            attn_mask_arg = (
                {"full_attention": None}
                if (
                    hasattr(self.backbone, "has_sliding_layers")
                    and not getattr(self.backbone, "has_sliding_layers", False)
                )
                else None
            )
            outputs = self.backbone(
                inputs_embeds=inputs_embeds,
                attention_mask=attn_mask_arg,
                use_cache=False,
            )
            hidden = outputs.last_hidden_state
            final_h = hidden[torch.arange(B, device=state_vec.device), last_idx]

        head_dtype = self.policy_head[0].weight.dtype
        h_head = final_h.to(dtype=head_dtype)
        cmat_head = cmat_gnn.to(dtype=head_dtype)
        kmat_head = kmat.to(dtype=head_dtype)
        lmask_f = legal_mask.to(dtype=head_dtype)

        base_logits = self.policy_head(h_head)

        c_ptr_in = torch.cat(
            [
                cmat_head,
                lmask_f[:, NUM_CARDS : NUM_CARDS + NUM_COUNTRIES].unsqueeze(-1),
            ],
            dim=-1,
        )
        c_ptr_h = F.silu(self.country_ptr_ctx(h_head).unsqueeze(1) + self.country_ptr_feat(c_ptr_in))
        country_delta = self.country_ptr_out(c_ptr_h).squeeze(-1)

        card_sem_all = self.prefix_adapter.card_semantic_embed.weight.to(dtype=head_dtype).unsqueeze(0).expand(B, -1, -1)
        k_ptr_in = torch.cat(
            [
                kmat_head,
                card_sem_all,
                lmask_f[:, :NUM_CARDS].unsqueeze(-1),
            ],
            dim=-1,
        )
        k_ptr_h = F.silu(self.card_ptr_ctx(h_head).unsqueeze(1) + self.card_ptr_feat(k_ptr_in))
        card_delta = self.card_ptr_out(k_ptr_h).squeeze(-1)

        raw_logits = torch.cat(
            [
                base_logits[:, :NUM_CARDS] + card_delta,
                base_logits[:, NUM_CARDS : NUM_CARDS + NUM_COUNTRIES] + country_delta,
                base_logits[:, NUM_CARDS + NUM_COUNTRIES :],
            ],
            dim=-1,
        )
        return h_head, raw_logits

    def forward(
        self,
        state_vec: torch.Tensor,         # [B, 3912 or 3738]
        legal_mask: torch.Tensor,        # [B, 224] bool
        action_hist_ids: torch.Tensor,   # [B, T] long (0..223)
        action_hist_sides: torch.Tensor, # [B, T] long (0=PAD, 1=ME, 2=OPP)
        critic_extra: Optional[torch.Tensor] = None,  # [B, 228] optional privileged info
        policy_only: bool = False,
    ) -> PolicyOutput:
        B = state_vec.shape[0]
        h_head, raw_logits = self._encode_backbone_and_policy(
            state_vec, legal_mask, action_hist_ids, action_hist_sides
        )
        head_dtype = h_head.dtype

        if policy_only:
            value = h_head.new_zeros((B,), dtype=torch.float32)
            opp_hand_logits = h_head.new_zeros((B, NUM_CARDS), dtype=torch.float32)
        else:
            if critic_extra is not None:
                ce = critic_extra.to(dtype=head_dtype)
                critic_h = h_head + self.critic_priv_proj(ce[:, :BASE_CRITIC_EXTRA_DIM])
                if ce.shape[1] >= BASE_CRITIC_EXTRA_DIM + OPP_MODE_DIM:
                    opp_m = ce[:, BASE_CRITIC_EXTRA_DIM : BASE_CRITIC_EXTRA_DIM + OPP_MODE_DIM]
                    critic_h = critic_h + self.critic_opp_out(self.critic_opp_in(opp_m))
            else:
                critic_h = h_head
            value = self.value_head(critic_h).squeeze(-1).float() * self.value_scale
            opp_hand_logits = self.belief_head(h_head).float()

        # 5. Strictly FP32 Action Clearance & outputs for exact PPO log-probs and zero underflow
        masked_logits, probs = self.action_clearance(raw_logits.float(), legal_mask)

        return PolicyOutput(
            masked_logits=masked_logits,
            probs=probs,
            value=value,
            opp_hand_logits=opp_hand_logits,
        )

    def create_rollout_shadow(self, device: torch.device) -> "TwilightStruggleLLMPolicy":
        """Create an inference shadow copy with ONLY `prefix_adapter` & `backbone` `nn.Linear` weights
        pre-cast to `bfloat16` (all Norms, Embeddings, and Output Heads remain `float32`).
        Eliminates uncached `inference_mode()` FP32->BF16 weight casts across 100.1M params while
        preserving exact 0.0 bit-for-bit `log_prob` and `value` parity with FP32 master + `autocast(bf16)`.
        """
        use_bf16 = (device.type == "cuda") and torch.cuda.is_bf16_supported()
        shadow = copy.deepcopy(self).to(device).eval()
        for p in shadow.parameters():
            p.requires_grad_(False)
        if use_bf16:
            for mod in (shadow.prefix_adapter, shadow.backbone):
                for sub in mod.modules():
                    if isinstance(sub, nn.Linear):
                        sub.weight.data = sub.weight.data.to(torch.bfloat16)
                        if sub.bias is not None:
                            sub.bias.data = sub.bias.data.to(torch.bfloat16)
        return shadow

    @torch.no_grad()
    def sync_rollout_shadow_from(self, master: "TwilightStruggleLLMPolicy") -> None:
        """Fast once-per-iteration parameter & buffer sync (<1.5 ms on GPU) into `self`."""
        for p_dst, p_src in zip(self.parameters(), master.parameters()):
            p_dst.data.copy_(p_src.data, non_blocking=True)
        for b_dst, b_src in zip(self.buffers(), master.buffers()):
            b_dst.data.copy_(b_src.data, non_blocking=True)

    @torch.no_grad()
    def advise_with_belief_value(
        self,
        state_vec: torch.Tensor,
        legal_mask: torch.Tensor,
        action_hist_ids: torch.Tensor,
        action_hist_sides: torch.Tensor,
        unseen_card_indices: List[int],
        opp_hand_size: int,
        num_samples: int = 32,
        opp_bucket_idx: int = 0,
    ) -> Tuple[PolicyOutput, float, float, torch.Tensor]:
        """Single-pass Actor + Belief Head + fast K-sample Monte-Carlo Asymmetric Critic value.

        Computes the 12-layer Transformer backbone + GNN ONCE (bit-for-bit identical to `forward`),
        uses `belief_head` to sample `num_samples` plausible opponent hands from `unseen_card_indices`
        (exact size `opp_hand_size`), and evaluates the lightweight Critic MLP across all K samples
        in <1ms (zero cheating on unknown hands!).
        Returns `(out, mean_val, std_val, masked_belief_probs)`.
        """
        assert state_vec.shape[0] == 1
        h_head, raw_logits = self._encode_backbone_and_policy(
            state_vec, legal_mask, action_hist_ids, action_hist_sides
        )
        head_dtype = h_head.dtype
        masked_logits, probs = self.action_clearance(raw_logits.float(), legal_mask)
        opp_hand_logits = self.belief_head(h_head).float()

        # Mask belief probabilities strictly to legal unseen Zone-5 cards
        raw_bp = torch.sigmoid(opp_hand_logits[0]).cpu()
        masked_bp = torch.zeros(NUM_CARDS, dtype=torch.float32)
        unseen_list = sorted(set(int(c) for c in unseen_card_indices if 0 <= int(c) < NUM_CARDS))
        for cid in unseen_list:
            masked_bp[cid] = raw_bp[cid]

        # Sample K belief-consistent (opp_hand, draw_pile) splits & evaluate Critic MLP in 1 vectorized batch!
        K = max(1, int(num_samples))
        ce_batch = torch.zeros((K, BASE_CRITIC_EXTRA_DIM + OPP_MODE_DIM), dtype=head_dtype, device=state_vec.device)
        if 0 <= opp_bucket_idx < OPP_MODE_DIM:
            ce_batch[:, BASE_CRITIC_EXTRA_DIM + opp_bucket_idx] = 1.0
        n_pick = max(0, min(int(opp_hand_size), len(unseen_list)))
        if unseen_list:
            w_np = np.array([max(1e-3, float(masked_bp[c].item())) for c in unseen_list], dtype=np.float64)
            w_np /= w_np.sum()
            rng_mc = np.random.default_rng(12345)
            unseen_arr = np.array(unseen_list, dtype=np.int64)
            for k in range(K):
                if n_pick > 0:
                    picked = rng_mc.choice(unseen_arr, size=n_pick, replace=False, p=w_np)
                    picked_set = set(int(x) for x in picked)
                    for c in picked_set:
                        ce_batch[k, c] = 1.0
                    for c in unseen_list:
                        if c not in picked_set:
                            ce_batch[k, NUM_CARDS + c] = 1.0
                else:
                    for c in unseen_list:
                        ce_batch[k, NUM_CARDS + c] = 1.0

        h_rep = h_head.expand(K, -1)
        critic_h = h_rep + self.critic_priv_proj(ce_batch[:, :BASE_CRITIC_EXTRA_DIM])
        critic_h = critic_h + self.critic_opp_out(self.critic_opp_in(ce_batch[:, BASE_CRITIC_EXTRA_DIM :]))
        vals = self.value_head(critic_h).squeeze(-1).float() * self.value_scale
        mean_val = float(vals.mean().item())
        std_val = float(vals.std(unbiased=False).item()) if K > 1 else 0.0

        out = PolicyOutput(
            masked_logits=masked_logits,
            probs=probs,
            value=vals.mean().unsqueeze(0),
            opp_hand_logits=opp_hand_logits,
        )
        return out, mean_val, std_val, masked_bp

    @torch.no_grad()
    def select_action(
        self,
        state_vec: torch.Tensor,
        legal_mask: torch.Tensor,
        action_hist_ids: torch.Tensor,
        action_hist_sides: torch.Tensor,
        greedy: bool = False,
        temperature: float = 1.0,
    ) -> Tuple[int, PolicyOutput]:
        """Select a 100% guaranteed legal action ID for a single state (batch size 1)."""
        out = self.forward(state_vec, legal_mask, action_hist_ids, action_hist_sides)
        if greedy:
            action_id = int(torch.argmax(out.masked_logits[0]).item())
        else:
            m0 = legal_mask[0].bool()
            logits0 = out.masked_logits[0]
            logits0 = logits0 - logits0.masked_fill(~m0, -1e9).max()
            scaled = logits0 / max(1e-4, temperature)
            scaled = torch.where(m0, scaled, torch.full_like(scaled, -1e9))
            dist = torch.distributions.Categorical(logits=scaled)
            action_id = int(dist.sample().item())
        assert bool(legal_mask[0, action_id].item()), "ActionClearance invariant violated!"
        return action_id, out
