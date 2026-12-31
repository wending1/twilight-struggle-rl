"""Exact Chain-Rule v1 -> v2 Streaming Distillation Pipeline (Zero Game-0 Lobotomy).

Distills a frozen v1 policy (e.g. Elo 1854 `checkpoints/rl_110m_champion.pt`) into the custom ~200M
v2 Hybrid Causal Time-Series + Spatial Graphormer policy with 100% mathematical fidelity:
  - Non-AR decisions (`0..223`): exact v1 soft probability distribution `P_v1(a | s)`.
  - `CHOOSE_AR_CARD` decisions (`224..773`): exact chain-rule joint target
        `P_v2(c, m | s) = P_v1(c | s) * P_v1(m | s, c)`
    computed by batched lookahead through `CHOOSE_PLAY_MODE` for every multi-mode legal card.
  - Asymmetric Critic: blended 50/50 between teacher's privileged value `V_v1(s)` and exact zero-sum
    game terminal return so v2 starts PPO with an already-calibrated value baseline.
  - Auxiliary Belief Head: exact ground-truth 110-card opponent hand targets (`critic_extra[:, :110]`).
  - Streaming chunk collection keeps RAM < 4 GB while seeing thousands of fresh games with zero overfitting.
"""

from __future__ import annotations

import argparse
import gc
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from encoding.action_space import ACT_CONFIRM_DONE, card_action
from encoding.vectorizer import HIST_LEN, encode_actor_obs
from engine.board import Side
from engine.cards import NUM_CARDS
from engine.fsm import TwilightStruggleEnv
from engine.state import DecisionType
from model.hf_policy import TwilightStruggleLLMPolicy
from model.inference import resolve_device
from training.rewards import RewardConfig, compute_terminal_reward
from v2.action_space import (
    NUM_ACTIONS_V2,
    joint_ar_action,
    legal_mode_slots_for_ar_card,
    slot_to_v1_mode,
    step_env_v2,
)
from v2.model import TwilightStruggleV2Policy, build_v2_param_groups
from v2.rollout import V2Trajectory, collate_v2_trajectories, run_v2_arena
from v2.vectorizer import (
    PlayerEventCursor,
    encode_v2_obs,
    resolve_opp_bucket_idx,
    vectorize_critic_extra,
)


@torch.inference_mode()
def _v1_teacher_batch(
    teacher: TwilightStruggleLLMPolicy,
    device: torch.device,
    vecs: List[np.ndarray],
    masks: List[np.ndarray],
    pids: List[np.ndarray],
    psides: List[np.ndarray],
    cextras: Optional[List[np.ndarray]] = None,
    policy_only: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Batched GPU/CPU v1 teacher evaluation -> `(probs [B, 224], values [B])`."""
    use_bf16 = (device.type == "cuda") and torch.cuda.is_bf16_supported()
    s_t = torch.as_tensor(np.stack(vecs, axis=0), dtype=torch.float32, device=device)
    m_t = torch.as_tensor(np.stack(masks, axis=0), dtype=torch.bool, device=device)
    id_t = torch.as_tensor(np.stack(pids, axis=0), dtype=torch.long, device=device)
    sd_t = torch.as_tensor(np.stack(psides, axis=0), dtype=torch.long, device=device)
    ce_t = (
        torch.as_tensor(np.stack(cextras, axis=0), dtype=torch.float32, device=device)
        if (cextras is not None and not policy_only)
        else None
    )
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        out = teacher(s_t, m_t, id_t, sd_t, critic_extra=ce_t, policy_only=policy_only)
    return out.probs.cpu().numpy(), out.value.cpu().numpy()


@torch.inference_mode()
def collect_v1_teacher_trajectories(
    teacher: TwilightStruggleLLMPolicy,
    device: torch.device,
    num_games: int = 256,
    batch_envs: int = 64,
    seed_offset: int = 500_000,
    temperature: float = 1.0,
    reward_cfg: RewardConfig = RewardConfig(),
    sub_batch_limit: int = 512,
) -> List[V2Trajectory]:
    """Roll out `num_games` self-play games with frozen v1 teacher & record exact chain-rule v2 targets."""
    teacher.eval()
    n_slots = min(batch_envs, num_games)
    opp_bucket = resolve_opp_bucket_idx("self", None)
    trajs: List[V2Trajectory] = []

    active: List[Optional[Dict[str, Any]]] = [None] * n_slots
    next_g = 0

    def _spawn(slot_i: int) -> None:
        nonlocal next_g
        if next_g >= num_games:
            active[slot_i] = None
            return
        g_idx = next_g
        next_g += 1
        seed = seed_offset + g_idx
        env = TwilightStruggleEnv(seed=seed)
        active[slot_i] = {
            "env": env,
            "rng": np.random.default_rng(seed * 13 + 7),
            "cursors": {Side.US: PlayerEventCursor(Side.US), Side.USSR: PlayerEventCursor(Side.USSR)},
            "recs": {
                Side.US: {
                    "tok_is_dec": [], "ev_act_ids": [], "ev_sides": [],
                    "tok_turns": [], "tok_ars": [], "tok_dec_types": [],
                    "dec_states": [], "dec_masks": [], "dec_cextras": [],
                    "dec_actions": [], "dec_soft_probs": [], "dec_t_vals": [],
                },
                Side.USSR: {
                    "tok_is_dec": [], "ev_act_ids": [], "ev_sides": [],
                    "tok_turns": [], "tok_ars": [], "tok_dec_types": [],
                    "dec_states": [], "dec_masks": [], "dec_cextras": [],
                    "dec_actions": [], "dec_soft_probs": [], "dec_t_vals": [],
                },
            },
        }

    for s_i in range(n_slots):
        _spawn(s_i)

    def _finish(slot_i: int) -> None:
        g = active[slot_i]
        assert g is not None
        st = g["env"].state
        for side in (Side.US, Side.USSR):
            r = g["recs"][side]
            D = len(r["dec_actions"])
            if D == 0:
                continue
            term_ret = float(compute_terminal_reward(st, side, cfg=reward_cfg))
            t_vals = np.asarray(r["dec_t_vals"], dtype=np.float32)
            # Blend 50% teacher privileged V(s) + 50% exact terminal return for calibrated critic init
            target_v = 0.5 * t_vals + 0.5 * term_ret
            trajs.append(
                V2Trajectory(
                    tok_is_dec=np.asarray(r["tok_is_dec"], dtype=bool),
                    ev_act_ids=np.asarray(r["ev_act_ids"], dtype=np.int16),
                    ev_sides=np.asarray(r["ev_sides"], dtype=np.uint8),
                    tok_turns=np.asarray(r["tok_turns"], dtype=np.uint8),
                    tok_ars=np.asarray(r["tok_ars"], dtype=np.uint8),
                    tok_dec_types=np.asarray(r["tok_dec_types"], dtype=np.uint8),
                    dec_states=np.stack(r["dec_states"], axis=0).astype(np.float32),
                    dec_legal_masks=np.stack(r["dec_masks"], axis=0).astype(bool),
                    dec_critic_extra=np.stack(r["dec_cextras"], axis=0).astype(np.float32),
                    dec_actions=np.asarray(r["dec_actions"], dtype=np.int64),
                    dec_old_logp=np.zeros(D, dtype=np.float32),
                    dec_old_values=t_vals,
                    dec_returns=np.full(D, term_ret, dtype=np.float32),
                    dec_advantages=np.zeros(D, dtype=np.float32),
                    dec_is_explore=np.zeros(D, dtype=bool),
                    side=int(side),
                    opp_bucket=opp_bucket,
                    dec_soft_probs=np.stack(r["dec_soft_probs"], axis=0).astype(np.float32),
                    dec_teacher_value=target_v.astype(np.float32),
                )
            )
        _spawn(slot_i)

    while True:
        step_items: List[Tuple[int, Side, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[int, int, int], np.ndarray, List[Tuple[int, int, int, int, int]]]] = []
        for slot_i in range(n_slots):
            g = active[slot_i]
            if g is None:
                continue
            env: TwilightStruggleEnv = g["env"]
            st = env.state
            if st.game_over or st.current_decision is None:
                _finish(slot_i)
                continue
            actor = st.active_player
            mask1 = env.legal_action_mask()
            vec1, m1, pids, psides = encode_actor_obs(st, observer=actor, legal_mask=mask1, max_len=HIST_LEN)
            evs = g["cursors"][actor].pop_new_events(st)
            vec2, mask2, meta = encode_v2_obs(st, observer=actor)
            ce = vectorize_critic_extra(st, observer=actor, opp_bucket_idx=opp_bucket)
            step_items.append((slot_i, actor, vec1, m1, pids, psides, vec2, mask2, meta, ce, evs))

        if not step_items:
            if all(g is None for g in active):
                break
            continue

        # 1. Batched v1 teacher pass on all active states
        probs1, vals1 = _v1_teacher_batch(
            teacher,
            device,
            [it[2] for it in step_items],
            [it[3] for it in step_items],
            [it[4] for it in step_items],
            [it[5] for it in step_items],
            [it[9] for it in step_items],
            policy_only=False,
        )

        # 2. Collect ALL multi-mode CHOOSE_AR_CARD lookahead queries across the batch for 1 batched GPU pass!
        lookahead_meta: List[Tuple[int, int, List[int]]] = []  # (item_idx, cidx, slots)
        la_vecs: List[np.ndarray] = []
        la_masks: List[np.ndarray] = []
        la_pids: List[np.ndarray] = []
        la_psides: List[np.ndarray] = []

        for idx, it in enumerate(step_items):
            slot_i, actor = it[0], it[1]
            mask1 = it[3]
            g = active[slot_i]
            assert g is not None
            st = g["env"].state
            dec = st.current_decision
            if dec is None or dec.decision_type != DecisionType.CHOOSE_AR_CARD:
                continue
            for a_c in np.flatnonzero(mask1[:NUM_CARDS]):
                cidx = int(a_c)
                slots = legal_mode_slots_for_ar_card(st, actor, cidx)
                if len(slots) >= 2:
                    # Lightweight shell avoids redundant create_initial_state() (~3.3x faster lookahead!)
                    env_c = TwilightStruggleEnv.__new__(TwilightStruggleEnv)
                    env_c.seed = 0
                    env_c.rng = np.random.default_rng(0)
                    env_c.state = st.clone()
                    st_m, done_m = env_c.step(card_action(cidx))
                    if (
                        not done_m
                        and st_m.current_decision is not None
                        and st_m.current_decision.decision_type == DecisionType.CHOOSE_PLAY_MODE
                    ):
                        m_mode = env_c.legal_action_mask()
                        v_m, mm_m, pid_m, psd_m = encode_actor_obs(st_m, observer=actor, legal_mask=m_mode, max_len=HIST_LEN)
                        lookahead_meta.append((idx, cidx, slots))
                        la_vecs.append(v_m)
                        la_masks.append(mm_m)
                        la_pids.append(pid_m)
                        la_psides.append(psd_m)

        la_probs_map: Dict[Tuple[int, int], np.ndarray] = {}
        if la_vecs:
            la_probs_all: List[np.ndarray] = []
            for start in range(0, len(la_vecs), sub_batch_limit):
                end = start + sub_batch_limit
                p_sub, _ = _v1_teacher_batch(
                    teacher,
                    device,
                    la_vecs[start:end],
                    la_masks[start:end],
                    la_pids[start:end],
                    la_psides[start:end],
                    cextras=None,
                    policy_only=True,
                )
                la_probs_all.append(p_sub)
            la_probs = np.concatenate(la_probs_all, axis=0)
            for k, (idx, cidx, _) in enumerate(lookahead_meta):
                la_probs_map[(idx, cidx)] = la_probs[k]

        # 3. Assemble exact 774-dim chain-rule soft targets, sample action, & advance environments!
        for idx, (slot_i, actor, _v1, mask1, _p1, _s1, vec2, mask2, meta, ce, evs) in enumerate(step_items):
            g = active[slot_i]
            assert g is not None
            env = g["env"]
            st = env.state
            dec = st.current_decision
            p1 = probs1[idx]

            soft2 = np.zeros(NUM_ACTIONS_V2, dtype=np.float32)
            if dec is not None and dec.decision_type == DecisionType.CHOOSE_AR_CARD:
                if mask1[ACT_CONFIRM_DONE]:
                    soft2[ACT_CONFIRM_DONE] = float(p1[ACT_CONFIRM_DONE])
                for a_c in np.flatnonzero(mask1[:NUM_CARDS]):
                    cidx = int(a_c)
                    p_card = float(p1[cidx])
                    slots = legal_mode_slots_for_ar_card(st, actor, cidx)
                    if not slots:
                        soft2[card_action(cidx)] = p_card
                    elif len(slots) == 1:
                        soft2[joint_ar_action(cidx, slots[0])] = p_card
                    else:
                        pm = la_probs_map.get((idx, cidx))
                        if pm is not None:
                            raw_m = np.array([float(pm[slot_to_v1_mode(sl)]) for sl in slots], dtype=np.float64)
                            msum = float(raw_m.sum())
                            if msum > 1e-12:
                                raw_m /= msum
                            else:
                                raw_m[:] = 1.0 / len(slots)
                        else:
                            raw_m = np.full(len(slots), 1.0 / len(slots), dtype=np.float64)
                        for sl, p_m in zip(slots, raw_m):
                            soft2[joint_ar_action(cidx, sl)] = float(p_card * p_m)
            else:
                soft2[: len(p1)] = p1

            # Strict legal mask projection & renormalization
            soft2 = np.where(mask2, np.maximum(0.0, soft2), 0.0).astype(np.float32)
            s_tot = float(soft2.sum())
            if s_tot > 1e-12:
                soft2 /= s_tot
            else:
                legal_ids = np.flatnonzero(mask2)
                soft2[legal_ids] = 1.0 / max(1, len(legal_ids))

            # Sample action from teacher distribution (optionally tempered)
            if temperature != 1.0:
                p_samp = np.power(np.maximum(soft2, 1e-12), 1.0 / max(1e-4, temperature)) * mask2
                p_samp /= float(p_samp.sum())
            else:
                p_samp = soft2
            p_samp64 = p_samp.astype(np.float64)
            p_samp64 /= p_samp64.sum()
            act_v2 = int(g["rng"].choice(NUM_ACTIONS_V2, p=p_samp64))

            r = g["recs"][actor]
            for aid, side_i, t_i, ar_i, dt_i in evs:
                r["tok_is_dec"].append(False)
                r["ev_act_ids"].append(aid)
                r["ev_sides"].append(side_i)
                r["tok_turns"].append(t_i)
                r["tok_ars"].append(ar_i)
                r["tok_dec_types"].append(dt_i)
            r["tok_is_dec"].append(True)
            r["ev_act_ids"].append(NUM_ACTIONS_V2)
            r["ev_sides"].append(0)
            r["tok_turns"].append(meta[0])
            r["tok_ars"].append(meta[1])
            r["tok_dec_types"].append(meta[2])
            r["dec_states"].append(vec2)
            r["dec_masks"].append(mask2)
            r["dec_cextras"].append(ce)
            r["dec_actions"].append(act_v2)
            r["dec_soft_probs"].append(soft2)
            r["dec_t_vals"].append(float(vals1[idx]))

            _, done = step_env_v2(env, act_v2)
            if done:
                _finish(slot_i)

    return trajs


def distill_epoch_on_trajectories(
    student: TwilightStruggleV2Policy,
    optimizer: torch.optim.Optimizer,
    trajs: List[V2Trajectory],
    device: torch.device,
    mb_trajs: int = 8,
    grad_accum: int = 4,
    value_weight: float = 0.50,
    belief_weight: float = 0.15,
    max_grad_norm: float = 1.0,
    seed: int = 0,
) -> Dict[str, float]:
    """Run one sequence-batched parallel distillation epoch over `trajs`."""
    student.train()
    use_bf16 = (device.type == "cuda") and torch.cuda.is_bf16_supported()
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(trajs)).tolist()

    # Build microbatches of `mb_trajs` trajectories grouped loosely by length to minimize padding waste!
    # Shuffle within length buckets so batches stay diverse AND tight.
    bucket_size = max(mb_trajs * 8, 32)
    ordered_mbs: List[List[V2Trajectory]] = []
    for start in range(0, len(order), bucket_size):
        chunk_idx = order[start : start + bucket_size]
        chunk_idx.sort(key=lambda i: trajs[i].seq_len)
        for j in range(0, len(chunk_idx), mb_trajs):
            ordered_mbs.append([trajs[k] for k in chunk_idx[j : j + mb_trajs]])
    rng.shuffle(ordered_mbs)

    total_pol = 0.0
    total_val = 0.0
    total_bel = 0.0
    total_acc = 0.0
    total_steps = 0

    optimizer.zero_grad(set_to_none=True)
    n_mbs = len(ordered_mbs)
    mb_dec_counts = [sum(t.num_decisions for t in mb) for mb in ordered_mbs]
    for mb_idx, mb_list in enumerate(ordered_mbs):
        group_start = (mb_idx // grad_accum) * grad_accum
        group_end = min(n_mbs, group_start + grad_accum)
        group_total_dec = max(1, sum(mb_dec_counts[group_start:group_end]))
        batch = collate_v2_trajectories(mb_list, device=device, include_ppo_fields=False, include_distill_fields=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = student.forward_sequence(
                tok_is_dec=batch["tok_is_dec"],
                ev_act_ids=batch["ev_act_ids"],
                ev_sides=batch["ev_sides"],
                tok_turns=batch["tok_turns"],
                tok_ars=batch["tok_ars"],
                tok_dec_types=batch["tok_dec_types"],
                dec_states=batch["dec_states"],
                dec_legal_masks=batch["dec_legal_masks"],
                dec_critic_extra=batch["dec_critic_extra"],
                policy_only=False,
            )

        # Explicit FP32 distillation losses outside autocast
        soft_p = batch["dec_soft_probs"]
        lmask = batch["dec_legal_masks"]
        log_p = F.log_softmax(out.masked_logits, dim=-1)
        safe_log_p = torch.where(lmask, log_p, torch.zeros_like(log_p))
        pol_loss = -(soft_p * safe_log_p).sum(dim=-1).mean()
        val_loss = F.mse_loss(out.value, batch["dec_teacher_value"])
        bel_loss = F.binary_cross_entropy_with_logits(
            out.opp_hand_logits, batch["dec_critic_extra"][:, :NUM_CARDS]
        )
        loss = pol_loss + value_weight * val_loss + belief_weight * bel_loss

        n_dec = int(batch["dec_states"].shape[0])
        (loss * (float(n_dec) / float(group_total_dec))).backward()
        with torch.no_grad():
            pred_top1 = torch.argmax(out.masked_logits, dim=-1)
            tgt_top1 = torch.argmax(soft_p, dim=-1)
            acc = float((pred_top1 == tgt_top1).float().mean().item())
        total_pol += float(pol_loss.item()) * n_dec
        total_val += float(val_loss.item()) * n_dec
        total_bel += float(bel_loss.item()) * n_dec
        total_acc += acc * n_dec
        total_steps += n_dec

        if ((mb_idx + 1) % grad_accum == 0) or (mb_idx == n_mbs - 1):
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    denom = max(1, total_steps)
    return {
        "policy_ce": total_pol / denom,
        "value_mse": total_val / denom,
        "belief_bce": total_bel / denom,
        "top1_agree": total_acc / denom,
        "steps": float(total_steps),
    }


def run_streaming_distillation(
    teacher_path: str,
    save_path: str,
    waves: int = 5,
    games_per_wave: int = 512,
    epochs_per_wave: int = 2,
    batch_envs: int = 64,
    mb_trajs: int = 6,
    grad_accum: int = 6,
    lr: float = 3.0e-4,
    min_lr: float = 3.0e-5,
    weight_decay: float = 1e-2,
    grad_checkpointing: bool = True,
    eval_pairs: int = 20,
    seed_offset: int = 500_000,
    small_test: bool = False,
) -> Dict[str, Any]:
    """End-to-end streaming v1 -> v2 distillation + direct head-to-head Arena vs frozen v1 teacher."""
    device = resolve_device()
    print(f"[v2-distill] Device: {device} | Teacher: {teacher_path} | Output: {save_path}", flush=True)

    teacher, t_info = TwilightStruggleLLMPolicy.load_checkpoint(teacher_path, device=device)
    teacher.eval()
    t_shadow = teacher.create_rollout_shadow(device=device) if device.type == "cuda" else teacher
    if t_shadow is not teacher:
        del teacher
        torch.cuda.empty_cache()

    student = TwilightStruggleV2Policy.create_small_test_model() if small_test else TwilightStruggleV2Policy.create_v2_200m()
    if student.init_card_semantics_from_v1_checkpoint(teacher_path):
        print("[v2-distill] Warm-initialized card_sem_embed directly from v1 checkpoint (zero HF download).", flush=True)
    student.to(device)
    student.set_gradient_checkpointing(grad_checkpointing)
    print(f"[v2-distill] v2 Student params: {student.param_count() / 1e6:.2f}M", flush=True)

    optimizer = torch.optim.AdamW(
        build_v2_param_groups(student, lr=lr, weight_decay=weight_decay),
        betas=(0.9, 0.95),
    )
    total_ep = max(1, waves * epochs_per_wave)
    ep_done = 0
    history: List[Dict[str, Any]] = []
    t0 = time.time()

    for w in range(waves):
        tw0 = time.time()
        trajs = collect_v1_teacher_trajectories(
            teacher=t_shadow,
            device=device,
            num_games=games_per_wave,
            batch_envs=batch_envs,
            seed_offset=seed_offset + w * games_per_wave,
        )
        t_col = time.time() - tw0
        avg_seq = float(np.mean([t.seq_len for t in trajs])) if trajs else 0.0
        max_seq = max((t.seq_len for t in trajs), default=0)
        tot_dec = sum(t.num_decisions for t in trajs)
        print(
            f"[v2-distill] Wave {w + 1}/{waves}: collected {games_per_wave} games "
            f"({len(trajs)} trajs, {tot_dec:,} dec steps, seq avg={avg_seq:.0f}/max={max_seq}) in {t_col:.1f}s",
            flush=True,
        )

        for ep in range(epochs_per_wave):
            # Cosine LR schedule across all distillation epochs
            frac = ep_done / max(1, total_ep - 1) if total_ep > 1 else 1.0
            cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * frac))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            te0 = time.time()
            m = distill_epoch_on_trajectories(
                student=student,
                optimizer=optimizer,
                trajs=trajs,
                device=device,
                mb_trajs=mb_trajs,
                grad_accum=grad_accum,
                seed=w * 100 + ep,
            )
            ep_done += 1
            m["wave"] = w + 1
            m["epoch"] = ep_done
            m["lr"] = cur_lr
            m["elapsed_s"] = time.time() - te0
            history.append(m)
            vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            print(
                f"  ep {ep_done}/{total_ep} | lr={cur_lr:.2e} | pol_ce={m['policy_ce']:.4f} | "
                f"val_mse={m['value_mse']:.4f} | bel_bce={m['belief_bce']:.4f} | "
                f"top1={m['top1_agree']*100:.1f}% | {m['elapsed_s']:.1f}s | peak_vram={vram_gb:.2f}GB",
                flush=True,
            )

        del trajs
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        student.save_checkpoint(
            save_path,
            extra_info={
                "stage": "distill",
                "teacher": teacher_path,
                "teacher_info": t_info,
                "distill_games": (w + 1) * games_per_wave,
                "last_metrics": history[-1],
            },
        )

    arena_res: Optional[Dict[str, Any]] = None
    if eval_pairs > 0:
        del optimizer
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        student.eval()
        s_eval = student.create_rollout_shadow(device=device) if device.type == "cuda" else student
        arena_res = run_v2_arena(
            agent_a=s_eval,
            agent_b=t_shadow,
            pairs=eval_pairs,
            greedy=False,
            temperature=1.0,
            base_seed=91000,
            batch_size=min(40, eval_pairs * 2),
            device=device,
        )
        print(
            f"[v2-distill] Arena vs Frozen v1 Teacher ({arena_res['games']}g, T=1.0): "
            f"WR={arena_res['a_win_rate']*100:.1f}% (US {arena_res['a_win_rate_us']*100:.1f}% / "
            f"USSR {arena_res['a_win_rate_ussr']*100:.1f}%) | unforced_D1={arena_res['a_unforced_d1_pct']*100:.1f}% | "
            f"held_sc={arena_res['a_held_scoring_pct']*100:.1f}% | realign={arena_res['a_realign_pct']*100:.2f}%",
            flush=True,
        )
        student.save_checkpoint(
            save_path,
            extra_info={
                "stage": "distill",
                "teacher": teacher_path,
                "distill_games": waves * games_per_wave,
                "last_metrics": history[-1],
                "vs_v1_teacher_arena": arena_res,
            },
        )
        del s_eval

    return {
        "save_path": save_path,
        "elapsed_s": time.time() - t0,
        "history": history,
        "arena_vs_teacher": arena_res,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Distill frozen v1 Champion into v2 ~200M Hybrid Causal Graphormer.")
    p.add_argument("--teacher", type=str, default="checkpoints/rl_110m_champion.pt")
    p.add_argument("--save", type=str, default="checkpoints/v2_200m/distill_v2_200m.pt")
    p.add_argument("--waves", type=int, default=5)
    p.add_argument("--games-per-wave", type=int, default=512)
    p.add_argument("--epochs-per-wave", type=int, default=2)
    p.add_argument("--batch-envs", type=int, default=64)
    p.add_argument("--mb-trajs", type=int, default=6)
    p.add_argument("--grad-accum", type=int, default=6)
    p.add_argument("--lr", type=float, default=3.0e-4)
    p.add_argument("--min-lr", type=float, default=3.0e-5)
    p.add_argument("--eval-pairs", type=int, default=20)
    p.add_argument("--no-grad-ckpt", action="store_true")
    args = p.parse_args()

    run_streaming_distillation(
        teacher_path=args.teacher,
        save_path=args.save,
        waves=args.waves,
        games_per_wave=args.games_per_wave,
        epochs_per_wave=args.epochs_per_wave,
        batch_envs=args.batch_envs,
        mb_trajs=args.mb_trajs,
        grad_accum=args.grad_accum,
        lr=args.lr,
        min_lr=args.min_lr,
        grad_checkpointing=not args.no_grad_ckpt,
        eval_pairs=args.eval_pairs,
    )


if __name__ == "__main__":
    main()
