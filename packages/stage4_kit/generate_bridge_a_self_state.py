#!/usr/bin/env python3
"""Generate unverified `T+SelfState` auxiliary training data from a frozen teacher model.

Parses model outputs solely for syntactic JSON validity, the 5 required top-level
state ledger keys (`cutoff`, `pending_orders`, `reported_results`, `open_medications`,
`discontinued_medications`), and element-level container/key types (string IDs in
order lists; dicts with string `event_id` and `release_id` in `reported_results`),
without checking or repairing semantic correctness against ground truth (`gold`).
Optionally aligns `M+VerifiedState` to the exact accepted `(trajectory_id, snapshot_idx)`
subset so both state arms match in coverage.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from eval_stage4_suite import check_gpu_idle, parse_json_two_layers, run_batched_inference
from train_stage4_lora import encode_row

REQUIRED_STATE_SCHEMA = {
    "cutoff": str,
    "pending_orders": list,
    "reported_results": list,
    "open_medications": list,
    "discontinued_medications": list,
}


def filter_self_state_predictions(
    prompt_rows: List[Dict[str, Any]],
    raw_preds: List[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Filter self-state completions purely by JSON syntax and compact schema types (no oracle check)."""
    if len(prompt_rows) != len(raw_preds):
        raise ValueError(f"LENGTH_MISMATCH:{len(prompt_rows)}!={len(raw_preds)}")

    kept: List[Dict[str, Any]] = []
    n_rejected_parse = 0
    n_rejected_schema = 0
    by_dom: Dict[str, Dict[str, int]] = {}

    for row, raw in zip(prompt_rows, raw_preds):
        dom = str(row.get("domain", "") or "unknown")
        st_d = by_dom.setdefault(dom, {"n_prompts": 0, "n_kept": 0, "n_rejected_parse": 0, "n_rejected_schema": 0})
        st_d["n_prompts"] += 1
        obj, _is_raw = parse_json_two_layers(raw or "")
        if not isinstance(obj, dict):
            n_rejected_parse += 1
            st_d["n_rejected_parse"] += 1
            continue
        top_ok = all(
            (k in obj and isinstance(obj[k], typ))
            for k, typ in REQUIRED_STATE_SCHEMA.items()
        )
        elem_ok = False
        if top_ok:
            str_lists_ok = all(
                isinstance(x, str)
                for k in ("pending_orders", "open_medications", "discontinued_medications")
                for x in obj[k]
            )
            rep_ok = all(
                isinstance(x, dict)
                and isinstance(x.get("event_id"), str)
                and isinstance(x.get("release_id"), str)
                for x in obj["reported_results"]
            )
            elem_ok = str_lists_ok and rep_ok
        if not elem_ok:
            n_rejected_schema += 1
            st_d["n_rejected_schema"] += 1
            continue

        # Preserve model's own predicted state unedited (single-line JSON), never consulting gold.
        st_d["n_kept"] += 1
        kept.append({
            "sample_id": f"{row['trajectory_id']}__s{row['snapshot_idx']}__self_state",
            "trajectory_id": row["trajectory_id"],
            "snapshot_idx": row["snapshot_idx"],
            "snapshot_name": row.get("snapshot_name", ""),
            "domain": row.get("domain", ""),
            "split": row.get("split", ""),
            "system": row["system"],
            "user": row["user"],
            "assistant": json.dumps(obj, ensure_ascii=False),
            "is_replay": False,
            "verified_against_oracle": False,
        })

    per_domain_stats = {
        dom: {
            **vals,
            "kept_rate": round(vals["n_kept"] / max(1, vals["n_prompts"]), 4),
        }
        for dom, vals in sorted(by_dom.items())
    }
    n_tot = len(prompt_rows)
    stats = {
        "n_prompts": n_tot,
        "n_kept": len(kept),
        "n_rejected_parse": n_rejected_parse,
        "n_rejected_schema": n_rejected_schema,
        "kept_rate": round(len(kept) / max(1, n_tot), 4),
        "per_domain": per_domain_stats,
    }
    return kept, stats


def align_verified_state_to_self_state(
    verified_rows: List[Dict[str, Any]],
    self_state_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Filter `verified_rows` to the exact `(trajectory_id, snapshot_idx)` subset accepted in `self_state_rows`."""
    idx_map: Dict[Tuple[str, int], Dict[str, Any]] = {
        (str(r["trajectory_id"]), int(r["snapshot_idx"])): r
        for r in verified_rows
    }
    matched: List[Dict[str, Any]] = []
    for sr in self_state_rows:
        key = (str(sr["trajectory_id"]), int(sr["snapshot_idx"]))
        if key not in idx_map:
            raise KeyError(f"VERIFIED_STATE_MISSING_KEY:{key}")
        matched.append(idx_map[key])
    return matched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts-jsonl", required=True)
    ap.add_argument("--base-model", default="Qwen/Qwen3-8B")
    ap.add_argument("--adapter-dir", default="")
    ap.add_argument("--verified-state-jsonl", default="")
    ap.add_argument("--out-matched-verified-jsonl", default="")
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--summary-json", default="")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--max-input-tokens", type=int, default=3584)
    ap.add_argument("--max-combined-tokens", type=int, default=4096)
    ap.add_argument("--require-zero-drops", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hw = check_gpu_idle()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompt_rows = [
        json.loads(ln)
        for ln in Path(args.prompts_jsonl).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    sys_prompt = prompt_rows[0]["system"] if prompt_rows else ""
    items = [{"item_id": r["sample_id"], "prompt": r["user"]} for r in prompt_rows]

    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0}
    )
    if args.adapter_dir:
        model = PeftModel.from_pretrained(model, args.adapter_dir)
    model.eval()

    raw_preds, diag = run_batched_inference(
        model,
        tok,
        items,
        sys_prompt=sys_prompt,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        max_input_tokens=args.max_input_tokens,
    )
    kept, stats = filter_self_state_predictions(prompt_rows, raw_preds)

    # Audit raw output token length & cap hits across ALL attempted generations (including rejected)
    per_dom_raw_toks: Dict[str, int] = {}
    per_dom_cap_hits: Dict[str, int] = {}
    for row, raw in zip(prompt_rows, raw_preds):
        dom = str(row.get("domain", "") or "unknown")
        out_len = len(tok(raw or "", add_special_tokens=False)["input_ids"])
        per_dom_raw_toks[dom] = max(per_dom_raw_toks.get(dom, 0), out_len)
        if out_len >= args.max_new_tokens - 2:
            per_dom_cap_hits[dom] = per_dom_cap_hits.get(dom, 0) + 1
        else:
            per_dom_cap_hits.setdefault(dom, 0)
    stats["per_domain_max_output_tokens"] = per_dom_raw_toks
    stats["per_domain_raw_cap_hits"] = per_dom_cap_hits

    def _audit_combined_len(rows: List[Dict[str, Any]]) -> Tuple[int, int]:
        drops = 0
        max_len_seen = 0
        for rec in rows:
            enc = encode_row(tok, rec, max_len=args.max_combined_tokens)
            if enc is None:
                drops += 1
            else:
                max_len_seen = max(max_len_seen, len(enc["input_ids"]))
        return drops, max_len_seen

    ss_drops, ss_max_toks = _audit_combined_len(kept)

    out_txt = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
    out_path.write_text(out_txt, encoding="utf-8")
    self_sha = hashlib.sha256(out_txt.encode("utf-8")).hexdigest()

    matched_cnt = None
    matched_sha = None
    vm_drops = None
    vm_max_toks = None
    if args.verified_state_jsonl and args.out_matched_verified_jsonl:
        v_rows = [
            json.loads(ln)
            for ln in Path(args.verified_state_jsonl).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        matched = align_verified_state_to_self_state(v_rows, kept)
        vm_drops, vm_max_toks = _audit_combined_len(matched)
        m_path = Path(args.out_matched_verified_jsonl)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        m_txt = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in matched)
        m_path.write_text(m_txt, encoding="utf-8")
        matched_cnt = len(matched)
        matched_sha = hashlib.sha256(m_txt.encode("utf-8")).hexdigest()

    summary: Dict[str, Any] = {
        "hw": hw,
        "prompts_jsonl": str(args.prompts_jsonl),
        "base_model": args.base_model,
        "adapter_dir": args.adapter_dir or None,
        "out_jsonl": str(out_path),
        "self_state_sha256": self_sha,
        "out_matched_verified_jsonl": args.out_matched_verified_jsonl or None,
        "matched_snapshot_count": matched_cnt,
        "matched_verified_sha256": matched_sha,
        "max_new_tokens": args.max_new_tokens,
        "max_input_tokens": args.max_input_tokens,
        "max_combined_tokens_limit": args.max_combined_tokens,
        "encoded_drops_self_state": ss_drops,
        "max_combined_tokens_self_state": ss_max_toks,
        "encoded_drops_verified_matched": vm_drops,
        "max_combined_tokens_verified_matched": vm_max_toks,
        "diagnostics": diag,
        "filter_stats": stats,
    }
    if args.summary_json:
        Path(args.summary_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.require_zero_drops and (ss_drops > 0 or (vm_drops or 0) > 0):
        raise RuntimeError(f"COMBINED_ENCODING_DROPS:self={ss_drops}:verified={vm_drops}")


if __name__ == "__main__":
    main()
