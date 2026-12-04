#!/usr/bin/env python3
"""Controlled 3-arm Bridge A LoRA trainer (T-direct vs T+SelfState vs M+VerifiedState).

Reuses Slurm-aware hardware checks, QLoRA/bf16 encoding, and cosine LR schedule from
`train_stage4_lora.py`, while holding primary `(final + replay)` examples and optimizer
batch schedules strictly identical across all 3 arms and adding optional normalized
auxiliary state supervision `L_final + aux_weight * L_state`.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from train_stage4_lora import check_gpu_idle, encode_row, lr_scale


def plan_primary_batches(n_primary: int, grad_accum: int, epochs: int, seed: int) -> List[Tuple[int, List[int]]]:
    """Deterministically plan primary micro-batches so all 3 arms see identical final+replay updates."""
    rng = random.Random(seed)
    all_batches: List[Tuple[int, List[int]]] = []
    for ep in range(epochs):
        order = list(range(n_primary))
        rng.shuffle(order)
        for i in range(0, len(order), grad_accum):
            all_batches.append((ep, order[i : i + grad_accum]))
    return all_batches


def compute_dual_task_loss(
    final_items: List[Dict[str, Any]],
    state_items: Optional[List[Dict[str, Any]]],
    model_forward_fn: Callable[[Dict[str, Any]], Any],
    aux_weight: float = 0.25,
    backward_fn: bool = True,
) -> Tuple[float, float, float]:
    """Compute token-weighted `L_final + aux_weight * L_state` across accumulation micro-batches."""
    total_sup_final = sum(it["resp_len"] for it in final_items)
    if total_sup_final <= 0:
        raise RuntimeError("ZERO_SUP_TOKENS_IN_FINAL_BATCH")

    final_sum_val = 0.0
    for it in final_items:
        ls = model_forward_fn(it)
        scaled = ls / float(total_sup_final)
        if backward_fn:
            scaled.backward()
        final_sum_val += float(ls.detach()) if hasattr(ls, "detach") else float(ls)
    loss_final = final_sum_val / float(total_sup_final)

    loss_state = 0.0
    if state_items and aux_weight > 0.0:
        total_sup_state = sum(it["resp_len"] for it in state_items)
        if total_sup_state <= 0:
            raise RuntimeError("ZERO_SUP_TOKENS_IN_STATE_BATCH")
        state_sum_val = 0.0
        for it in state_items:
            ls = model_forward_fn(it)
            scaled = (float(aux_weight) * ls) / float(total_sup_state)
            if backward_fn:
                scaled.backward()
            state_sum_val += float(ls.detach()) if hasattr(ls, "detach") else float(ls)
        loss_state = state_sum_val / float(total_sup_state)

    total_loss = loss_final + (float(aux_weight) * loss_state if (state_items and aux_weight > 0.0) else 0.0)
    return total_loss, loss_final, loss_state


def resolve_scheduler_steps(
    n_primary: int,
    grad_accum: int,
    epochs: int,
    scheduler_epochs: int = 0,
    smoke_steps: int = 0,
) -> Tuple[int, int, int, int]:
    """Resolve (effective_sched_epochs, train_steps, sched_total_steps, warmup_steps)."""
    eff_sched_ep = int(scheduler_epochs) if int(scheduler_epochs) > 0 else int(epochs)
    if smoke_steps > 0:
        return eff_sched_ep, int(smoke_steps), int(smoke_steps), max(1, int(0.05 * int(smoke_steps)))
    steps_per_ep = len(plan_primary_batches(n_primary, grad_accum, 1, seed=0))
    train_steps = len(plan_primary_batches(n_primary, grad_accum, epochs, seed=0))
    sched_total = len(plan_primary_batches(n_primary, grad_accum, eff_sched_ep, seed=0))
    warmup = max(1, int(0.05 * sched_total))
    assert steps_per_ep >= 1
    return eff_sched_ep, train_steps, sched_total, warmup


def compute_step_lrs(
    n_primary: int,
    grad_accum: int,
    epochs: int,
    scheduler_epochs: int,
    lr: float,
) -> List[float]:
    """Return exact per-optimizer-step LR sequence for given epochs and scheduler horizon."""
    _, train_steps, sched_total, warmup = resolve_scheduler_steps(n_primary, grad_accum, epochs, scheduler_epochs)
    return [float(lr) * lr_scale(step_i, sched_total, warmup) for step_i in range(train_steps)]


def _read_jsonl(path_str: str) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in Path(path_str).read_text(encoding="utf-8").splitlines() if ln.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["T-direct", "T+SelfState", "M+VerifiedState"])
    ap.add_argument("--final-jsonl", required=True)
    ap.add_argument("--replay-jsonl", default="")
    ap.add_argument("--aux-state-jsonl", default="")
    ap.add_argument("--aux-weight", type=float, default=0.25)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--scheduler-epochs", type=int, default=0, help="Cosine horizon in epochs (0 defaults to --epochs)")
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=3584)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--require-zero-drops", action="store_true")
    ap.add_argument("--smoke-steps", type=int, default=0)
    args = ap.parse_args()

    eff_aux_w = 0.0 if args.arm == "T-direct" else float(args.aux_weight)
    if args.arm in ("T+SelfState", "M+VerifiedState") and eff_aux_w > 0.0 and not args.aux_state_jsonl:
        raise ValueError(f"ARM_{args.arm}_REQUIRES_AUX_STATE_JSONL")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = check_gpu_idle(disk_root=str(out_dir))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import bitsandbytes as bnb
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    adapter_dir = out_dir / "adapter"

    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    final_recs = _read_jsonl(args.final_jsonl)
    replay_recs = _read_jsonl(args.replay_jsonl) if args.replay_jsonl else []
    primary_recs = final_recs + replay_recs

    encoded_primary: List[Dict[str, Any]] = []
    dropped_primary: List[str] = []
    for r in primary_recs:
        it = encode_row(tok, r, max_len=args.max_len)
        if it is None:
            dropped_primary.append(r.get("sample_id", ""))
        else:
            encoded_primary.append(it)
    if args.require_zero_drops and dropped_primary:
        raise RuntimeError(f"DROPPED_PRIMARY_SAMPLES:{len(dropped_primary)}:{dropped_primary[:5]}")
    if len(encoded_primary) < 10:
        raise RuntimeError(f"TOO_FEW_PRIMARY_ENCODED:{len(encoded_primary)}")

    encoded_aux: List[Dict[str, Any]] = []
    dropped_aux: List[str] = []
    if eff_aux_w > 0.0 and args.aux_state_jsonl:
        aux_recs = _read_jsonl(args.aux_state_jsonl)
        for r in aux_recs:
            it = encode_row(tok, r, max_len=args.max_len)
            if it is None:
                dropped_aux.append(r.get("sample_id", ""))
            else:
                encoded_aux.append(it)
        if args.require_zero_drops and dropped_aux:
            raise RuntimeError(f"DROPPED_AUX_SAMPLES:{len(dropped_aux)}:{dropped_aux[:5]}")
        if not encoded_aux:
            raise RuntimeError("EMPTY_AUX_ENCODED")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    aux_rng = random.Random(args.seed + 9999)

    if args.load_in_4bit:
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model, quantization_config=qcfg, attn_implementation="sdpa", device_map={"": 0}
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda:0")
        model.config.use_cache = False
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()

    lcfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lcfg)
    trainable = [p for p in model.parameters() if p.requires_grad]

    opt = bnb.optim.PagedAdamW8bit(trainable, lr=args.lr, weight_decay=0.01)
    planned_batches = plan_primary_batches(len(encoded_primary), args.grad_accum, args.epochs, args.seed)
    eff_sched_epochs, total_steps, sched_total_steps, warmup_steps = resolve_scheduler_steps(
        len(encoded_primary), args.grad_accum, args.epochs, args.scheduler_epochs, args.smoke_steps
    )

    torch.cuda.reset_peak_memory_stats()
    model.train()
    base_lm = model.get_base_model()

    def forward_sum_loss(it: Dict[str, Any]):
        in_ids = torch.tensor([it["input_ids"]], dtype=torch.long, device="cuda:0")
        labels = torch.tensor([it["labels"]], dtype=torch.long, device="cuda:0")
        attn = torch.ones_like(in_ids)
        hidden = base_lm.model(input_ids=in_ids, attention_mask=attn, use_cache=False).last_hidden_state
        s_labels = labels[:, 1:]
        mask = s_labels != -100
        s_logits = base_lm.lm_head(hidden[:, :-1, :][mask].to(base_lm.lm_head.weight.dtype))
        return F.cross_entropy(s_logits.float(), s_labels[mask], reduction="sum")

    curve_path = out_dir / "loss_curve.csv"
    curve_fields = [
        "step", "epoch", "arm", "loss_total", "loss_final", "loss_state",
        "lr", "grad_norm", "final_sup_toks", "state_sup_toks", "wall_s", "peak_mem_mib",
    ]
    with open(curve_path, "w", encoding="utf-8", newline="") as f:
        csv.DictWriter(f, fieldnames=curve_fields).writeheader()

    aux_pool_order: List[int] = []
    aux_cursor = 0

    def next_aux_batch(k: int) -> List[Dict[str, Any]]:
        nonlocal aux_pool_order, aux_cursor
        if not encoded_aux or eff_aux_w <= 0.0:
            return []
        picked: List[Dict[str, Any]] = []
        while len(picked) < k:
            if aux_cursor >= len(aux_pool_order):
                aux_pool_order = list(range(len(encoded_aux)))
                aux_rng.shuffle(aux_pool_order)
                aux_cursor = 0
            picked.append(encoded_aux[aux_pool_order[aux_cursor]])
            aux_cursor += 1
        return picked

    t0 = time.monotonic()
    opt_step = 0
    steps_per_ep = max(1, math.ceil(len(encoded_primary) / args.grad_accum))

    for step_idx, (ep, b_idxs) in enumerate(planned_batches):
        if args.smoke_steps > 0 and opt_step >= args.smoke_steps:
            break
        b_final = [encoded_primary[i] for i in b_idxs]
        b_state = next_aux_batch(len(b_final))

        loss_tot, loss_fin, loss_st = compute_dual_task_loss(
            b_final, b_state, forward_sum_loss, aux_weight=eff_aux_w, backward_fn=True
        )
        if not math.isfinite(loss_tot):
            raise RuntimeError(f"NON_FINITE_LOSS:step={opt_step + 1}:loss={loss_tot}")

        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
        if not math.isfinite(gnorm):
            raise RuntimeError(f"NON_FINITE_GRAD_NORM:step={opt_step + 1}:gnorm={gnorm}")

        cur_lr = args.lr * lr_scale(opt_step, sched_total_steps, warmup_steps)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.step()
        opt.zero_grad(set_to_none=True)
        opt_step += 1

        row = {
            "step": opt_step,
            "epoch": round((opt_step) / float(steps_per_ep), 3),
            "arm": args.arm,
            "loss_total": round(loss_tot, 5),
            "loss_final": round(loss_fin, 5),
            "loss_state": round(loss_st, 5),
            "lr": f"{cur_lr:.6e}",
            "grad_norm": round(gnorm, 4),
            "final_sup_toks": sum(it["resp_len"] for it in b_final),
            "state_sup_toks": sum(it["resp_len"] for it in b_state),
            "wall_s": round(time.monotonic() - t0, 1),
            "peak_mem_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        }
        with open(curve_path, "a", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=curve_fields).writerow(row)
        print(
            f"[{args.arm} step {opt_step}/{total_steps}] L_tot={row['loss_total']} "
            f"L_fin={row['loss_final']} L_st={row['loss_state']} mem={row['peak_mem_mib']}MiB",
            flush=True,
        )

        # Save end-of-epoch checkpoint when epoch boundary crosses
        if args.smoke_steps <= 0 and (step_idx + 1 == len(planned_batches) or planned_batches[step_idx + 1][0] != ep):
            model.save_pretrained(str(out_dir / f"ckpt_ep{ep + 1}"))

    model.save_pretrained(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))

    summary = {
        "hw": hw,
        "arm": args.arm,
        "aux_weight": eff_aux_w,
        "final_jsonl": str(args.final_jsonl),
        "final_sha256": hashlib.sha256(Path(args.final_jsonl).read_bytes()).hexdigest(),
        "replay_jsonl": str(args.replay_jsonl),
        "aux_state_jsonl": str(args.aux_state_jsonl) if eff_aux_w > 0 else "",
        "n_final": len(final_recs),
        "n_replay": len(replay_recs),
        "n_primary_encoded": len(encoded_primary),
        "n_aux_encoded": len(encoded_aux),
        "dropped_primary": len(dropped_primary),
        "dropped_aux": len(dropped_aux),
        "total_steps": opt_step,
        "seed": args.seed,
        "epochs": args.epochs,
        "scheduler_epochs": eff_sched_epochs,
        "sched_total_steps": sched_total_steps,
        "warmup_steps": warmup_steps,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "precision": "nf4_4bit" if args.load_in_4bit else "bf16",
        "wall_s": round(time.monotonic() - t0, 2),
        "peak_mem_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
    }
    (out_dir / "bridge_a_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
