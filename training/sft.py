"""Stage 1: Parallel Heuristic Data Collection & Supervised Fine-Tuning (SFT) Warm-Start.

Trains TwilightStruggleLLMPolicy on RTX 3090 using:
  - Masked Policy Cross-Entropy (100% legal actions)
  - Asymmetric Value MSE (game outcome +1/-1)
  - Auxiliary 110-Card Opponent-Hand Belief BCE
  - Strict game-level train/val split (zero correlated state leakage!)

Usage:
  python -m training.sft --games 1000 --epochs 3 --backbone full_rl_110m --out checkpoints/sft_110m.pt
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from encoding.action_space import NUM_ACTIONS
from encoding.vectorizer import HIST_LEN, encode_actor_obs, pad_history, vectorize_critic_extra
from engine.board import Side
from engine.fsm import TwilightStruggleEnv
from model.heuristics import heuristic_action_scores
from model.inference import resolve_device
from training.common import create_policy_from_backbone, supervised_step_loss
from training.leaderboard import register_checkpoint, update_active_run

# Re-export HIST_LEN & pad_history for backward compatibility with any external scripts
__all__ = ["HIST_LEN", "pad_history", "SFTDataset", "collect_sft_dataset", "train_sft"]


def _collect_game_chunk(args: Tuple[int, int, float, bool]) -> dict:
    """Worker: simulate games with Heuristic Bot (with mild exploration noise) and collect transitions."""
    start_seed, num_games, eps_explore, winner_only = args
    states, masks, h_ids, h_sides, actions, outcomes, extras, game_ids = [], [], [], [], [], [], [], []

    for g in range(num_games):
        seed = start_seed + g
        env = TwilightStruggleEnv(us_handicap=2, include_optional=True, seed=seed)
        rng = np.random.default_rng(seed + 77777)

        traj = []
        while not env.state.game_over:
            st = env.state
            player = st.active_player
            mask = env.legal_action_mask()
            legal = np.flatnonzero(mask)

            best_a, top_cands = heuristic_action_scores(st)
            if len(legal) > 1 and rng.random() < eps_explore:
                c_ids = [c[0] for c in top_cands]
                c_probs = np.array([c[1] for c in top_cands], dtype=np.float64)
                c_probs /= c_probs.sum()
                chosen = int(rng.choice(c_ids, p=c_probs))
            else:
                chosen = best_a

            if len(legal) > 1 or rng.random() < 0.2:
                vec, m, p_ids, p_sides = encode_actor_obs(st, observer=player, legal_mask=mask, max_len=HIST_LEN)
                extra = vectorize_critic_extra(st, observer=player)
                traj.append((player, vec, m, p_ids, p_sides, best_a, extra))

            env.step(chosen)

        winner = env.state.winner
        for player, vec, mask, p_ids, p_sides, target_a, extra in traj:
            if winner_only and winner != Side.NEUTRAL and player != winner:
                continue
            val = 1.0 if winner == player else (-1.0 if winner == player.opponent() else 0.0)
            states.append(vec)
            masks.append(mask)
            h_ids.append(p_ids)
            h_sides.append(p_sides)
            actions.append(target_a)
            outcomes.append(val)
            extras.append(extra)
            game_ids.append(seed)

    if not states:
        return {}
    return {
        "states": np.asarray(states, dtype=np.float32),
        "masks": np.asarray(masks, dtype=bool),
        "h_ids": np.asarray(h_ids, dtype=np.int16),
        "h_sides": np.asarray(h_sides, dtype=np.int8),
        "actions": np.asarray(actions, dtype=np.int16),
        "outcomes": np.asarray(outcomes, dtype=np.float32),
        "extras": np.asarray(extras, dtype=np.float32),
        "game_ids": np.asarray(game_ids, dtype=np.int32),
    }


def collect_sft_dataset(
    num_games: int = 300,
    num_workers: int = 8,
    eps_explore: float = 0.15,
    winner_only: bool = False,
    base_seed: int = 1000,
) -> dict:
    """Collect SFT dataset in parallel across CPU cores."""
    if num_games <= 0:
        raise ValueError("num_games must be >= 1")
    t0 = time.time()
    workers = max(1, min(num_workers, num_games))
    per_w = [num_games // workers + (1 if i < num_games % workers else 0) for i in range(workers)]
    tasks = []
    cur = base_seed
    for n in per_w:
        if n > 0:
            tasks.append((cur, n, eps_explore, winner_only))
            cur += n

    if workers == 1:
        parts = [_collect_game_chunk(tasks[0])]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_collect_game_chunk, tasks))

    parts = [p for p in parts if p]
    if not parts:
        raise RuntimeError(f"Collected 0 SFT transitions from {num_games} games.")
    merged = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0].keys()}
    print(
        f"[SFT Data] Collected {len(merged['actions']):,} transitions from {num_games} games "
        f"in {time.time() - t0:.1f}s ({workers} workers)"
    )
    return merged


class SFTDataset(Dataset):
    def __init__(self, data: dict, indices: np.ndarray):
        self.data = data
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        i = self.indices[idx]
        return (
            self.data["states"][i],
            self.data["masks"][i],
            self.data["h_ids"][i].astype(np.int64),
            self.data["h_sides"][i].astype(np.int64),
            int(self.data["actions"][i]),
            self.data["outcomes"][i],
            self.data["extras"][i],
        )


def train_sft(
    backbone: str = "Qwen/Qwen2.5-0.5B",
    num_games: int = 300,
    epochs: int = 3,
    batch_size: int = 64,
    lr: float = 3e-4,
    num_workers: int = 8,
    out_path: str = "checkpoints/sft_best.pt",
    use_lora: bool = True,
) -> str:
    device = resolve_device()
    print(f"[SFT] Device: {device} | Backbone: {backbone} | Games: {num_games} | Epochs: {epochs}")
    update_active_run("RUNNING", f"SFT ({backbone})", 0, epochs, f"Collecting {num_games} games across {num_workers} CPU workers...")

    data = collect_sft_dataset(num_games=num_games, num_workers=num_workers)
    n_total = len(data["actions"])

    # Strict game-level train/val split (prevents correlated state leakage from the same game!)
    rng = np.random.default_rng(42)
    unique_games = np.unique(data["game_ids"])
    if len(unique_games) >= 4:
        rng.shuffle(unique_games)
        n_val_games = max(1, int(round(0.08 * len(unique_games))))
        val_games = set(unique_games[:n_val_games].tolist())
        is_val = np.isin(data["game_ids"], list(val_games))
        val_idx = np.flatnonzero(is_val)
        train_idx = np.flatnonzero(~is_val)
    else:
        perm = rng.permutation(n_total)
        n_val = max(1, int(0.1 * n_total))
        val_idx, train_idx = perm[:n_val], perm[n_val:]

    pin = device.type == "cuda"
    drop_last = len(train_idx) >= batch_size
    train_loader = DataLoader(SFTDataset(data, train_idx), batch_size=batch_size, shuffle=True, drop_last=drop_last, pin_memory=pin)
    val_loader = DataLoader(SFTDataset(data, val_idx), batch_size=batch_size, shuffle=False, pin_memory=pin)

    policy = create_policy_from_backbone(backbone, device=device, use_lora=use_lora)
    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable_params)
    n_all = sum(p.numel() for p in policy.parameters())
    print(f"[SFT] Trainable params: {n_train/1e6:.2f}M / {n_all/1e6:.2f}M total")

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-2)
    total_steps = max(1, epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    best_val_acc = -1.0
    for epoch in range(1, epochs + 1):
        policy.train()
        t_ep = time.time()
        tr_loss = tr_acc = tr_n = 0

        for states, masks, h_ids, h_sides, actions, outcomes, extras in train_loader:
            states = states.to(device, non_blocking=pin)
            masks = masks.to(device, non_blocking=pin)
            h_ids = h_ids.to(device, non_blocking=pin)
            h_sides = h_sides.to(device, non_blocking=pin)
            actions = actions.to(device, non_blocking=pin)
            outcomes = outcomes.to(device, non_blocking=pin)
            extras = extras.to(device, non_blocking=pin)

            optimizer.zero_grad(set_to_none=True)
            out = policy(states, masks, h_ids, h_sides, critic_extra=extras)
            loss = supervised_step_loss(out, actions, outcomes=outcomes, extras=extras, value_weight=0.5, belief_weight=0.2)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()

            bs = actions.shape[0]
            tr_loss += float(loss.item()) * bs
            tr_acc += int((out.masked_logits.argmax(dim=-1) == actions).sum().item())
            tr_n += bs

        policy.eval()
        val_loss = val_acc = val_top3 = val_n = 0
        with torch.no_grad():
            for states, masks, h_ids, h_sides, actions, outcomes, extras in val_loader:
                states, masks = states.to(device), masks.to(device)
                h_ids, h_sides = h_ids.to(device), h_sides.to(device)
                actions, outcomes, extras = actions.to(device), outcomes.to(device), extras.to(device)

                out = policy(states, masks, h_ids, h_sides, critic_extra=extras)
                loss = supervised_step_loss(out, actions, outcomes=outcomes, extras=extras, value_weight=0.5, belief_weight=0.2)

                bs = actions.shape[0]
                val_loss += float(loss.item()) * bs
                val_acc += int((out.masked_logits.argmax(dim=-1) == actions).sum().item())
                top3 = out.masked_logits.topk(k=min(3, NUM_ACTIONS), dim=-1).indices
                val_top3 += int((top3 == actions.unsqueeze(-1)).any(dim=-1).sum().item())
                val_n += bs

        val_acc_pct = 100.0 * val_acc / max(1, val_n)
        val_top3_pct = 100.0 * val_top3 / max(1, val_n)
        print(
            f"[SFT Epoch {epoch}/{epochs}] ({time.time() - t_ep:.1f}s) "
            f"train_loss={tr_loss/max(1, tr_n):.4f} train_acc={100.0*tr_acc/max(1, tr_n):.1f}% | "
            f"val_loss={val_loss/max(1, val_n):.4f} val_acc={val_acc_pct:.1f}% val_top3={val_top3_pct:.1f}%"
        )

        if val_acc_pct > best_val_acc:
            best_val_acc = val_acc_pct
            policy.save_checkpoint(
                out_path,
                extra_info={"stage": "sft", "val_acc": val_acc_pct, "val_top3": val_top3_pct, "games": num_games},
            )
            register_checkpoint(
                out_path, stage=f"SFT ({backbone})", round_num=epoch, promoted=True, record_history=False
            )
            print(f"  -> Saved best SFT checkpoint to {out_path}")
        update_active_run(
            "RUNNING", f"SFT ({backbone})", epoch, epochs,
            f"Epoch {epoch}/{epochs}: val_acc={val_acc_pct:.1f}% val_top3={val_top3_pct:.1f}%"
        )

    update_active_run("COMPLETED", f"SFT ({backbone})", epochs, epochs, f"Complete! best val_acc={best_val_acc:.1f}%")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="SFT Warm-Start for Twilight Struggle LLM Policy")
    parser.add_argument("--backbone", type=str, default="full_rl_110m")
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=str, default="checkpoints/sft_best.pt")
    parser.add_argument("--no-lora", action="store_true", help="Enable 100% full-parameter training on HF LLMs")
    args = parser.parse_args()
    train_sft(
        backbone=args.backbone,
        num_games=args.games,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.workers,
        out_path=args.out,
        use_lora=not args.no_lora,
    )


if __name__ == "__main__":
    main()
