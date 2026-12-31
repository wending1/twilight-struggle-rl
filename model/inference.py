"""Shared Model Inference, Device Resolution & Thread-Safe Checkpoint Management.

Eliminates duplicated GPU inference loops, device lookups, and stale checkpoint discovery
across `eval/`, `training/`, and `server/`.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from model.hf_policy import PolicyOutput, TwilightStruggleLLMPolicy

REPO_ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = REPO_ROOT / "checkpoints"


def resolve_device(device: Optional[torch.device | str] = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.inference_mode()
def batched_policy_step(
    model: TwilightStruggleLLMPolicy,
    device: torch.device,
    vecs: Sequence[np.ndarray] | np.ndarray,
    masks: Sequence[np.ndarray] | np.ndarray,
    h_ids: Sequence[np.ndarray] | np.ndarray,
    h_sides: Sequence[np.ndarray] | np.ndarray,
    greedy: bool = True,
    temperature: float = 1.0,
    critic_extras: Optional[Sequence[np.ndarray] | np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, PolicyOutput]:
    """Run one batched bf16-accelerated forward pass + 100%-legal action selection on `device`.

    Returns `(actions_np [B], logp_np [B], PolicyOutput)`.
    """
    use_cuda = device.type == "cuda"
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    s_np = vecs if isinstance(vecs, np.ndarray) else np.stack(vecs)
    m_np = masks if isinstance(masks, np.ndarray) else np.stack(masks)
    h_np = h_ids if isinstance(h_ids, np.ndarray) else np.stack(h_ids)
    sd_np = h_sides if isinstance(h_sides, np.ndarray) else np.stack(h_sides)

    s_t = torch.from_numpy(s_np).to(device, non_blocking=use_cuda)
    m_t = torch.from_numpy(m_np).to(device, non_blocking=use_cuda).bool()
    h_t = torch.from_numpy(h_np.astype(np.int64, copy=False)).to(device, non_blocking=use_cuda)
    sd_t = torch.from_numpy(sd_np.astype(np.int64, copy=False)).to(device, non_blocking=use_cuda)
    if critic_extras is not None:
        ex_np = critic_extras if isinstance(critic_extras, np.ndarray) else np.stack(critic_extras)
        ex_t = torch.from_numpy(ex_np).to(device, non_blocking=use_cuda)
    else:
        ex_t = None

    use_policy_only = (critic_extras is None) and isinstance(model, TwilightStruggleLLMPolicy)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        if use_policy_only:
            out = model(s_t, m_t, h_t, sd_t, critic_extra=None, policy_only=True)
        else:
            out = model(s_t, m_t, h_t, sd_t, critic_extra=ex_t)
    logits = out.masked_logits.float()
    if greedy:
        acts_t = logits.argmax(dim=-1)
        logp_np = np.zeros(acts_t.shape[0], dtype=np.float32)
        return acts_t.cpu().numpy(), logp_np, out
    else:
        temp = max(1e-4, float(temperature))
        if temp != 1.0:
            shifted = logits - logits.masked_fill(~m_t, -1e9).max(dim=-1, keepdim=True).values
            logits = torch.where(m_t, shifted / temp, torch.full_like(shifted, -1e9))
        dist = torch.distributions.Categorical(logits=logits)
        acts_t = dist.sample()
        logp_t = dist.log_prob(acts_t)

    return acts_t.cpu().numpy(), logp_t.cpu().numpy(), out


class CheckpointManager:
    """Thread-safe, mtime-aware checkpoint loader anchored strictly inside `checkpoints/`."""

    def __init__(self, ckpt_dir: Path = CKPT_DIR, device: Optional[torch.device | str] = None):
        self.ckpt_dir = ckpt_dir.resolve()
        self.device = resolve_device(device)
        self._lock = threading.RLock()
        self._cache: Dict[str, Tuple[float, TwilightStruggleLLMPolicy]] = {}

    def list_checkpoints(self) -> List[str]:
        """List all `.pt` checkpoints under `checkpoints/` as normalized relative paths."""
        if not self.ckpt_dir.exists():
            return []
        rels = sorted(
            str(p.relative_to(self.ckpt_dir.parent)).replace("\\", "/")
            for p in self.ckpt_dir.rglob("*.pt")
        )
        return rels

    def resolve_safe_path(self, spec: str) -> Path:
        """Resolve a checkpoint path strictly inside `checkpoints/` (blocks path traversal)."""
        raw = Path(spec)
        if raw.is_absolute():
            candidate = raw.resolve()
        else:
            # Accept either "checkpoints/foo.pt" or bare "foo.pt"
            candidate = (self.ckpt_dir.parent / raw).resolve()
            if not candidate.exists():
                candidate = (self.ckpt_dir / raw).resolve()
        try:
            candidate.relative_to(self.ckpt_dir)
        except ValueError as exc:
            raise ValueError(f"Checkpoint path must reside under checkpoints/: {spec}") from exc
        if candidate.suffix != ".pt" or not candidate.exists():
            raise FileNotFoundError(f"Checkpoint not found: {spec}")
        return candidate

    def get_default_checkpoint(self) -> Optional[Path]:
        """Pick the true #1 champion from `leaderboard.json` if present, else best available `.pt`."""
        from training.leaderboard import load_leaderboard

        lb = load_leaderboard()
        champ_key = lb.get("champion")
        if champ_key:
            try:
                return self.resolve_safe_path(champ_key)
            except (ValueError, FileNotFoundError):
                pass
        for fallback in (
            "checkpoints/rl_110m_champion.pt",
            "checkpoints/rl_28m_champion.pt",
            "checkpoints/rest_champion.pt",
            "checkpoints/sft_110m.pt",
            "checkpoints/sft_qwen05b.pt",
        ):
            try:
                return self.resolve_safe_path(fallback)
            except (ValueError, FileNotFoundError):
                continue
        avail = self.list_checkpoints()
        return self.resolve_safe_path(avail[0]) if avail else None

    def load(self, spec: Optional[str] = None) -> Tuple[TwilightStruggleLLMPolicy, str]:
        """Load (or return cached) model, auto-reloading whenever file `mtime` changes on disk."""
        with self._lock:
            target = self.resolve_safe_path(spec) if spec else self.get_default_checkpoint()
            if target is None:
                # Fallback to lightweight offline prototype when no checkpoints exist yet
                key = "__offline_proto__"
                if key not in self._cache:
                    m = TwilightStruggleLLMPolicy.create_local_prototype_qwen(
                        hidden_size=256, num_layers=4, num_heads=4
                    ).to(self.device)
                    m.eval()
                    self._cache[key] = (0.0, m)
                return self._cache[key][1], "local_qwen_untrained"

            key = str(target.relative_to(self.ckpt_dir.parent)).replace("\\", "/")
            mtime = target.stat().st_mtime
            cached = self._cache.get(key)
            if cached is not None and cached[0] == mtime:
                return cached[1], key

            model, _ = TwilightStruggleLLMPolicy.load_checkpoint(str(target), device=self.device)
            model.eval()
            self._cache[key] = (mtime, model)
            return model, key
