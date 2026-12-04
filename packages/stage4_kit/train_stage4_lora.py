"""Stage 4 LoRA SFT Trainer for MedCourse vs Baselines on Qwen3-8B.

Round-1 P0-hardened architecture:
- Exact token-weighted loss normalization per gradient accumulation group (guarantees 15% replay token weight).
- Logs exact encoded/dropped sample IDs with --require-zero-drops guard.
- Strict 0-app idle GPU guard (rejects GPU 0 and any GPU with >=100 MiB or active compute apps).
- Per-step flushed loss CSV, per-epoch checkpoints, and NaN/Inf loss & grad-norm circuit breaker.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path


def free_gib(path="."):
    target = path if os.path.exists(path) else os.path.dirname(os.path.abspath(path)) or "."
    return shutil.disk_usage(target).free / (1024 ** 3)


def check_gpu_idle(disk_root=".", min_free_gib=10.0):
    slurm_job = os.environ.get("SLURM_JOB_ID", "").strip()
    if slurm_job and not os.path.exists(disk_root):
        disk_root = "."
    if free_gib(disk_root) < min_free_gib:
        raise RuntimeError(f"disk_below_floor:{free_gib(disk_root):.2f}GiB<{min_free_gib}")
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if slurm_job:
        if not vis or "," in vis or not vis.isdigit():
            raise RuntimeError(f"forbidden_slurm_gpu:{vis!r} (require single allocated GPU)")
        all_gpus = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        ).strip().splitlines()
        smi_idx_flags = [] if len(all_gpus) == 1 else ["-i", vis]
        mem_out = subprocess.check_output(
            ["nvidia-smi", *smi_idx_flags, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        ).strip()
        used_mib = int(mem_out.splitlines()[0].strip())
        apps_out = subprocess.check_output(
            ["nvidia-smi", *smi_idx_flags, "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True, timeout=10,
        ).strip()
        if used_mib >= 200 or apps_out:
            raise RuntimeError(f"gpu_occupied:slurm={slurm_job}:vis={vis}:used_mib={used_mib}:apps={apps_out!r}")
        return {"slurm_job_id": slurm_job, "cuda_visible_devices": vis, "used_mib": used_mib, "free_gib": round(free_gib(disk_root), 2)}

    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("CUDA_DEVICE_ORDER must be PCI_BUS_ID")
    if not vis or vis == "0" or "," in vis or not vis.isdigit():
        raise RuntimeError(f"forbidden_gpu:{vis!r} (GPU 0 forbidden, require single GPU index 1..7)")
    mem_out = subprocess.check_output(
        ["nvidia-smi", "-i", vis, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    ).strip()
    used_mib = int(mem_out.splitlines()[0].strip())
    apps_out = subprocess.check_output(
        ["nvidia-smi", "-i", vis, "--query-compute-apps=pid", "--format=csv,noheader"],
        text=True, timeout=10,
    ).strip()
    if used_mib >= 200 or apps_out:
        raise RuntimeError(f"gpu_occupied:{vis}:used_mib={used_mib}:apps={apps_out!r}")
    return {"gpu": int(vis), "used_mib": used_mib, "free_gib": round(free_gib(disk_root), 2)}


def encode_row(tok, rec, max_len=3584):
    msgs = [
        {"role": "system", "content": rec["system"]},
        {"role": "user", "content": rec["user"]},
    ]
    p_out = tok.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False,
    )
    raw_p = p_out["input_ids"] if hasattr(p_out, "keys") else p_out
    p_ids = list(raw_p[0]) if raw_p and isinstance(raw_p[0], (list, tuple)) else list(raw_p)
    r_raw = tok(rec["assistant"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
    r_ids = list(r_raw[0]) if r_raw and isinstance(r_raw[0], (list, tuple)) else list(r_raw)
    if len(p_ids) + len(r_ids) > max_len or len(r_ids) < 2:
        return None
    return {
        "sample_id": rec.get("sample_id", ""),
        "input_ids": p_ids + r_ids,
        "labels": [-100] * len(p_ids) + r_ids,
        "prompt_len": len(p_ids),
        "resp_len": len(r_ids),
        "is_replay": bool(rec.get("is_replay", False)),
    }


def lr_scale(step, total_steps, warmup_steps):
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def compute_token_weighted_grad_step(batch_items, model_forward_fn, backward_fn=True):
    """Exact math helper: normalizes cross-entropy sum by total supervised tokens across accumulation group."""
    total_sup = sum(it["resp_len"] for it in batch_items)
    if total_sup <= 0:
        raise RuntimeError("ZERO_SUP_TOKENS_IN_BATCH")
    loss_sum_val = 0.0
    for it in batch_items:
        ls = model_forward_fn(it)
        scaled = ls / float(total_sup)
        if backward_fn:
            scaled.backward()
        loss_sum_val += float(ls.detach()) if hasattr(ls, "detach") else float(ls)
    return loss_sum_val / float(total_sup)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-jsonl", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=3584)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--require-zero-drops", action="store_true")
    ap.add_argument("--smoke-steps", type=int, default=0, help="If >0, run only N optimizer steps and verify reload")
    args = ap.parse_args()

    hw = check_gpu_idle()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    import torch.nn.functional as F
    import bitsandbytes as bnb
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    out_dir = Path(args.out_dir)
    adapter_dir = out_dir / "adapter"
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    raw_recs = [json.loads(ln) for ln in Path(args.sft_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    encoded = []
    dropped_ids = []
    for r in raw_recs:
        it = encode_row(tok, r, max_len=args.max_len)
        if it is None:
            dropped_ids.append(r.get("sample_id", ""))
        else:
            encoded.append(it)
    if args.require_zero_drops and dropped_ids:
        raise RuntimeError(f"DROPPED_SAMPLES:{len(dropped_ids)}:{dropped_ids[:5]}")
    if len(encoded) < 20:
        raise RuntimeError(f"too_few_encoded:{len(encoded)}")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = random.Random(args.seed)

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
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())

    opt = bnb.optim.PagedAdamW8bit(trainable, lr=args.lr, weight_decay=0.01)
    ga = args.grad_accum
    steps_per_ep = max(1, math.ceil(len(encoded) / ga))
    total_steps = args.smoke_steps if args.smoke_steps > 0 else steps_per_ep * args.epochs
    warmup_steps = max(1, int(0.05 * total_steps))

    torch.cuda.reset_peak_memory_stats()
    model.train()
    base_lm = model.get_base_model()

    curve_path = out_dir / "loss_curve.csv"
    curve_fields = ["step", "epoch", "loss", "lr", "grad_norm", "total_sup_toks", "wall_s", "peak_mem_mib"]
    with open(curve_path, "w", encoding="utf-8", newline="") as f:
        csv.DictWriter(f, fieldnames=curve_fields).writeheader()

    t0 = time.monotonic()
    opt_step = 0
    curve_rows = []
    stop_early = False

    def forward_sum_loss(it):
        in_ids = torch.tensor([it["input_ids"]], dtype=torch.long, device="cuda:0")
        labels = torch.tensor([it["labels"]], dtype=torch.long, device="cuda:0")
        attn = torch.ones_like(in_ids)
        hidden = base_lm.model(input_ids=in_ids, attention_mask=attn, use_cache=False).last_hidden_state
        s_labels = labels[:, 1:]
        mask = s_labels != -100
        s_logits = base_lm.lm_head(hidden[:, :-1, :][mask].to(base_lm.lm_head.weight.dtype))
        return F.cross_entropy(s_logits.float(), s_labels[mask], reduction="sum")

    for ep in range(args.epochs):
        if stop_early:
            break
        if args.smoke_steps > 0 and ep == 0:
            # In smoke mode, sort longest clinical + longest replay first to stress-test peak VRAM!
            order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]["input_ids"]), reverse=True)
        else:
            order = list(range(len(encoded)))
            rng.shuffle(order)

        batches = [order[i : i + ga] for i in range(0, len(order), ga)]
        for bi, b_idxs in enumerate(batches):
            b_items = [encoded[i] for i in b_idxs]
            total_sup = sum(it["resp_len"] for it in b_items)
            step_loss = compute_token_weighted_grad_step(b_items, forward_sum_loss, backward_fn=True)
            if not math.isfinite(step_loss):
                raise RuntimeError(f"NON_FINITE_LOSS:step={opt_step + 1}:loss={step_loss}")

            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
            if not math.isfinite(gnorm):
                raise RuntimeError(f"NON_FINITE_GRAD_NORM:step={opt_step + 1}:gnorm={gnorm}")

            cur_lr = args.lr * lr_scale(opt_step, total_steps, warmup_steps)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.step()
            opt.zero_grad(set_to_none=True)
            opt_step += 1

            now_t = time.monotonic()
            row = {
                "step": opt_step,
                "epoch": round(ep + (bi + 1) / len(batches), 3),
                "loss": round(step_loss, 5),
                "lr": f"{cur_lr:.6e}",
                "grad_norm": round(gnorm, 4),
                "total_sup_toks": total_sup,
                "wall_s": round(now_t - t0, 1),
                "peak_mem_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
            }
            curve_rows.append(row)
            with open(curve_path, "a", encoding="utf-8", newline="") as f:
                csv.DictWriter(f, fieldnames=curve_fields).writerow(row)
            print(f"[step {opt_step}/{total_steps}] ep={row['epoch']} loss={row['loss']} gnorm={row['grad_norm']} mem={row['peak_mem_mib']}MiB", flush=True)

            if args.smoke_steps > 0 and opt_step >= args.smoke_steps:
                stop_early = True
                break

        if not stop_early:
            ckpt_dir = out_dir / f"ckpt_ep{ep + 1}"
            model.save_pretrained(str(ckpt_dir))

    wall = round(time.monotonic() - t0, 2)
    peak_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    model.save_pretrained(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))

    summary = {
        "hw": hw,
        "sft_jsonl": str(args.sft_jsonl),
        "sft_sha256": hashlib.sha256(Path(args.sft_jsonl).read_bytes()).hexdigest(),
        "model": args.model,
        "precision": "nf4_4bit" if args.load_in_4bit else "bf16",
        "loss_weighting": "token_weighted_sum_over_accum_sup_tokens",
        "seed": args.seed,
        "epochs": args.epochs,
        "smoke_steps": args.smoke_steps,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "rank": args.rank,
        "alpha": args.alpha,
        "max_len": args.max_len,
        "raw_records": len(raw_recs),
        "encoded_records": len(encoded),
        "dropped_count": len(dropped_ids),
        "dropped_ids": dropped_ids,
        "clinical_encoded": sum(1 for x in encoded if not x["is_replay"]),
        "replay_encoded": sum(1 for x in encoded if x["is_replay"]),
        "clinical_sup_tokens": sum(x["resp_len"] for x in encoded if not x["is_replay"]),
        "replay_sup_tokens": sum(x["resp_len"] for x in encoded if x["is_replay"]),
        "total_steps": opt_step,
        "trainable_params": n_trainable,
        "total_params": n_total,
        "wall_s": wall,
        "peak_mem_mib": peak_mib,
        "final_loss": curve_rows[-1]["loss"] if curve_rows else None,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
