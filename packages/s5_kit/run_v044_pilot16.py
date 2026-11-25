# -*- coding: utf-8 -*-
"""Standalone v0.4.4-provenance-strict same-dev-set 16-profile verification pilot driver.

Verifies exact 16-profile content equality against sealed v042_pilot16_20261124/sampled_profiles.jsonl,
logs runtime prompt_tokens + max_tokens vs MAX_MODEL_LEN alongside the pre-call character heuristic,
and persists verbatim pre-parse Layer 2 raw responses BEFORE launching Layer 3 writers.
"""
import argparse
import collections
import datetime as dt
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import v04_hybrid_engine as eng


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def main():
    ap = argparse.ArgumentParser(description="Run v0.4.4 same-dev-set 16-profile fix verification.")
    ap.add_argument("--stats", default="/home/weify/pyt/product/derived/m2_f27_v021/stats_v021.json")
    ap.add_argument(
        "--ref-profiles",
        default="/home/weify/pyt/product/s5_r2/generated/v042_pilot16_20261124/sampled_profiles.jsonl",
    )
    ap.add_argument("--allow-missing-ref-profiles", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8107/v1")
    ap.add_argument("--model", default="Qwen3-32B-AWQ")
    ap.add_argument("--n-profiles", type=int, default=16)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--max-doc-tries", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--gpus", default="4,5")
    args = ap.parse_args()

    if eng.V04_VERSION != "v0.4.4-provenance-strict":
        raise RuntimeError(f"ENGINE_VERSION_MISMATCH:{eng.V04_VERSION}")

    out_dir = os.path.abspath(args.out)
    for guard in ("run_config.json", "scripts_and_schedules_pre_writer.jsonl", "pilot16_full_ledger.json"):
        if os.path.exists(os.path.join(out_dir, guard)):
            raise RuntimeError(f"REFUSE_OVERWRITE_EXISTING_OUT_DIR:{os.path.join(out_dir, guard)}")
    os.makedirs(out_dir, exist_ok=True)

    pilot_t0 = time.perf_counter()
    engine_path = os.path.realpath(eng.__file__)
    engine_sha = _sha256_file(engine_path)
    driver_sha = _sha256_file(os.path.realpath(__file__))
    stats_sha = _sha256_file(os.path.realpath(args.stats))

    with open(args.stats, encoding="utf-8") as f:
        stats = json.load(f)
    profiles = eng.sample_macro_profiles(stats, n=args.n_profiles, seed=args.seed, id_prefix="V042A", stratify=True)
    sampled_profiles_path = os.path.join(out_dir, "sampled_profiles.jsonl")
    _write_jsonl(sampled_profiles_path, profiles)
    sampled_profiles_sha = _sha256_file(sampled_profiles_path)

    ref_profiles_path = os.path.abspath(args.ref_profiles) if args.ref_profiles else None
    ref_profiles_sha = None
    same_profiles_verified = False
    if ref_profiles_path and os.path.exists(ref_profiles_path):
        ref_profiles = _read_jsonl(ref_profiles_path)
        ref_profiles_sha = _sha256_file(ref_profiles_path)
        if profiles != ref_profiles:
            raise RuntimeError(
                f"REF_PROFILES_CONTENT_MISMATCH:sampled={len(profiles)},ref={len(ref_profiles)},ref_path={ref_profiles_path}"
            )
        same_profiles_verified = True
    elif not args.allow_missing_ref_profiles:
        raise RuntimeError(f"MISSING_REF_PROFILES_FILE:{ref_profiles_path}")

    run_config = {
        "experiment_type": "same_dev_set_16_profile_fix_verification",
        "engine_version": eng.V04_VERSION,
        "provenance_verifier_version": eng.PROVENANCE_VERIFIER_VERSION,
        "engine_path": engine_path,
        "engine_sha256": engine_sha,
        "driver_path": os.path.realpath(__file__),
        "driver_sha256": driver_sha,
        "stats_path": os.path.realpath(args.stats),
        "stats_sha256": stats_sha,
        "sampled_profiles_sha256": sampled_profiles_sha,
        "ref_profiles_path": ref_profiles_path,
        "ref_profiles_sha256": ref_profiles_sha,
        "same_16_profiles_content_equal": same_profiles_verified,
        "out_dir": out_dir,
        "base_url": args.base_url,
        "model": args.model,
        "gpus": args.gpus,
        "n_profiles": int(args.n_profiles),
        "reps": int(args.reps),
        "max_doc_tries": int(args.max_doc_tries),
        "layer2_max_tokens": int(eng.LAYER2_MAX_TOKENS),
        "max_model_len": int(eng.MAX_MODEL_LEN),
        "seed": int(args.seed),
        "id_prefix": "V042A",
        "stratify": True,
        "concurrency": int(args.concurrency),
        "include_legacy_uncompiled": False,
        "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "reviewer_b_constraints": {
            "ab_measurement_scope": (
                "共享剧本、历史记忆、提示模板及采样配置下，编译器因果截止窗口开关的消融。"
                "cond_A_unmasked 属于编译器机制压力测试，并非正确呈现完整时间线的强基线；"
                "B-A 仅支持该编译器时间过滤策略的作用，不外推为优于所有全剧本方法，亦不估计 LLM 规划器独立贡献。"
            ),
            "oracle_known_limitation": (
                "冻结 oracle2.py 保持不变并作为原始命中保留（stay_raw_O / raw_oracle_O_per_doc）；"
                "外置来源核验仅在严格满足入院前来源线索、无院内时间锚点、剧本前文同模态已知结果句段字面包含匹配、"
                "零未锚定院内新内容与数值、且非辅助检查区段时记为 attributed_pre_admission；"
                "写手重试提示仅引用候选文书自身片段与抽象时序规则（晚于当前文书），完整隐藏结果仅保留在离线审计日志中。"
            ),
            "token_budget_note": (
                "调用前 0.65 * prompt_chars 仅为保守经验估算（非精确分词上限）；"
                "每次调用后实际读取服务端返回的 prompt_tokens 并记录 prompt_tokens + max_tokens <= MAX_MODEL_LEN 是否成立。"
            ),
            "persistence_distinction": (
                "layer2_attempts_verbatim.jsonl 在解析前逐条流式落盘完整原始响应与调用参数，"
                "call_journal.jsonl 在 Layer 3 逐条流式写入并刷新；"
                "failed_jobs.jsonl 与最终结算账本在任务池结束后统一写入，不等同于完整进程崩溃断点续跑。"
            ),
        },
    }
    with open(os.path.join(out_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)

    l2_t0 = time.perf_counter()
    n_sampled = len(profiles)
    script_slots = [None] * n_sampled
    script_errors = []
    l2_events = []
    l2_calls_by_idx = collections.Counter()
    last_val_err_by_idx = {}
    l2_lock = threading.Lock()
    l2_tl = threading.local()
    l2_fh = open(os.path.join(out_dir, "layer2_attempts_verbatim.jsonl"), "w", encoding="utf-8")

    def _record_l2_event(rec):
        line = json.dumps(rec, ensure_ascii=False)
        pidx = int(rec["pair_idx"])
        with l2_lock:
            l2_fh.write(line + "\n")
            l2_fh.flush()
            l2_events.append(rec)
            if rec.get("phase") in ("raw_response", "transport_error"):
                l2_calls_by_idx[pidx] += 1
            if rec.get("phase") in ("validation_result", "transport_error") and not rec.get("passed"):
                last_val_err_by_idx[pidx] = rec

    def _get_l2_cli():
        c = getattr(l2_tl, "client", None)
        if c is None:
            c = eng.Client(base_url=args.base_url, model=args.model, raw=False)
            l2_tl.client = c
        return c

    def _run_l2(prof):
        try:
            sc, _ = eng.generate_case_script(
                _get_l2_cli(),
                prof,
                seed=args.seed,
                max_tries=args.max_doc_tries,
                max_tokens=eng.LAYER2_MAX_TOKENS,
                attempt_recorder=_record_l2_event,
            )
            specs = eng.build_v04_schedule(prof, sc)
            with l2_lock:
                script_slots[prof["idx"]] = (prof, sc, specs)
        except Exception as exc:  # noqa: BLE001
            pidx = int(prof["idx"])
            with l2_lock:
                last_v = last_val_err_by_idx.get(pidx) or {}
                script_errors.append({
                    "pair_idx": pidx,
                    "admission_id": prof["admission_id"],
                    "stratum": prof.get("stratum"),
                    "primary_dx_raw": prof.get("primary_dx_raw"),
                    "surgical": bool(prof.get("surgical")),
                    "n_calls": int(l2_calls_by_idx.get(pidx, 0)),
                    "error_category": last_v.get("error_category") or "contract_error",
                    "error_code": last_v.get("error_code"),
                    "error_field_path": last_v.get("error_field_path"),
                    "error_actual_value": last_v.get("error_actual_value"),
                    "error_allowed_values": last_v.get("error_allowed_values"),
                    "error": str(exc),
                })

    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            list(pool.map(_run_l2, profiles))
    finally:
        l2_fh.close()

    l2_wall_s = round(time.perf_counter() - l2_t0, 2)
    ready_triplets = [s for s in script_slots if s is not None]
    script_errors_sorted = sorted(script_errors, key=lambda x: x["pair_idx"])

    _write_jsonl(
        os.path.join(out_dir, "scripts_and_schedules_pre_writer.jsonl"),
        [{"pair_idx": p["idx"], "profile": p, "script": sc, "specs": sp} for p, sc, sp in ready_triplets],
    )
    _write_jsonl(
        os.path.join(out_dir, "script_generation_failures_pre_writer.jsonl"),
        script_errors_sorted,
    )

    cat_keys = ("length_truncated", "json_syntax_error", "contract_error", "plausibility_error", "llm_transport_error")
    attempt_cat_cnt = collections.Counter()
    attempt_code_cnt = collections.Counter()
    for ev in l2_events:
        if ev.get("phase") == "transport_error":
            attempt_cat_cnt["llm_transport_error"] += 1
            attempt_code_cnt["LLM_TRANSPORT_ERROR"] += 1
        elif ev.get("phase") == "validation_result" and not ev.get("passed"):
            attempt_cat_cnt[ev.get("error_category") or "contract_error"] += 1
            if ev.get("error_code"):
                attempt_code_cnt[ev["error_code"]] += 1

    final_cat_cnt = collections.Counter(e.get("error_category") or "contract_error" for e in script_errors_sorted)
    final_code_cnt = collections.Counter(e.get("error_code") or str(e.get("error") or "").split(":", 1)[0] for e in script_errors_sorted)

    stratum_breakdown = {}
    for st in eng.STRATA_ORDER:
        st_sampled = [p for p in profiles if p.get("stratum") == st]
        st_passed = [p for p, _, _ in ready_triplets if p.get("stratum") == st]
        st_failed = [e for e in script_errors_sorted if e.get("stratum") == st]
        stratum_breakdown[st] = {
            "sampled": len(st_sampled),
            "passed": len(st_passed),
            "failed": len(st_failed),
        }

    raw_resps = [e for e in l2_events if e.get("phase") == "raw_response"]
    trans_errs = [e for e in l2_events if e.get("phase") == "transport_error"]
    obs_prompt_list = [int(r.get("prompt_tokens") or 0) for r in raw_resps if int(r.get("prompt_tokens") or 0) > 0]
    obs_comp_list = [int(r.get("completion_tokens") or 0) for r in raw_resps]
    obs_used_list = [
        int(r.get("prompt_tokens") or 0) + int(r.get("completion_tokens") or 0)
        for r in raw_resps if int(r.get("prompt_tokens") or 0) > 0
    ]
    obs_req_list = [
        int(r["actual_total_requested_tokens"])
        for r in raw_resps if r.get("actual_total_requested_tokens") is not None
    ]
    n_req_exceed = sum(1 for r in raw_resps if r.get("requested_within_max_model_len") is False)

    layer2_summary = {
        "n_profiles_sampled": n_sampled,
        "same_16_profiles_content_equal": same_profiles_verified,
        "sampled_profiles_sha256": sampled_profiles_sha,
        "ref_profiles_sha256": ref_profiles_sha,
        "n_scripts_passed": len(ready_triplets),
        "n_scripts_failed": len(script_errors_sorted),
        "n_passed_first_try": sum(1 for p, _, _ in ready_triplets if l2_calls_by_idx.get(int(p["idx"]), 0) == 1),
        "n_passed_after_retry": sum(1 for p, _, _ in ready_triplets if l2_calls_by_idx.get(int(p["idx"]), 0) > 1),
        "layer2_total_llm_calls": len(raw_resps) + len(trans_errs),
        "layer2_llm_ok_calls": len(raw_resps),
        "layer2_llm_error_calls": len(trans_errs),
        "layer2_finish_length_calls": sum(1 for r in raw_resps if str(r.get("finish") or "").lower() == "length"),
        "max_observed_prompt_tokens": max(obs_prompt_list) if obs_prompt_list else 0,
        "max_observed_completion_tokens": max(obs_comp_list) if obs_comp_list else 0,
        "max_observed_total_tokens_used": max(obs_used_list) if obs_used_list else 0,
        "max_observed_total_tokens_requested": max(obs_req_list) if obs_req_list else 0,
        "n_calls_requested_exceeding_max_model_len": n_req_exceed,
        "layer2_wall_s": l2_wall_s,
        "per_profile_call_counts": {str(k): int(v) for k, v in sorted(l2_calls_by_idx.items())},
        "error_category_counts_all_failed_attempts": {k: int(attempt_cat_cnt.get(k, 0)) for k in cat_keys},
        "error_category_counts_final_failed_profiles": {k: int(final_cat_cnt.get(k, 0)) for k in cat_keys},
        "attempt_error_code_counts": dict(attempt_code_cnt),
        "final_error_code_counts": dict(final_code_cnt),
        "script_errors": script_errors_sorted,
        "stratum_pass_breakdown": stratum_breakdown,
    }
    with open(os.path.join(out_dir, "layer2_summary_pre_writer.json"), "w", encoding="utf-8") as f:
        json.dump(layer2_summary, f, ensure_ascii=False, indent=2)
    print(
        f"V044_L2_PRE_WRITER_SAVED sampled={n_sampled} same_ref={same_profiles_verified} "
        f"passed={len(ready_triplets)} failed={len(script_errors_sorted)} "
        f"calls={layer2_summary['layer2_total_llm_calls']} "
        f"len_trunc={layer2_summary['layer2_finish_length_calls']} wall_s={l2_wall_s}",
        flush=True,
    )

    if len(ready_triplets) == 0:
        full_ledger = {
            "run_config": run_config,
            "layer2_summary": layer2_summary,
            "layer3_denominator_ledger": None,
            "total_wall_s": round(time.perf_counter() - pilot_t0, 2),
        }
        with open(os.path.join(out_dir, "pilot16_full_ledger.json"), "w", encoding="utf-8") as f:
            json.dump(full_ledger, f, ensure_ascii=False, indent=2)
        print("V044_PILOT16_ABORT_NO_PASSED_SCRIPTS", flush=True)
        sys.exit(2)

    l3_ledger = eng.run_v041_abc_ablation(
        stats_path=args.stats,
        out_dir=out_dir,
        base_url=args.base_url,
        model=args.model,
        n_profiles=args.n_profiles,
        reps=args.reps,
        max_doc_tries=args.max_doc_tries,
        seed=args.seed,
        concurrency=args.concurrency,
        preloaded_triplets=ready_triplets,
        include_legacy_uncompiled=False,
    )
    full_ledger = {
        "run_config": run_config,
        "layer2_summary": layer2_summary,
        "layer3_denominator_ledger": l3_ledger,
        "finished_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_wall_s": round(time.perf_counter() - pilot_t0, 2),
    }
    with open(os.path.join(out_dir, "pilot16_full_ledger.json"), "w", encoding="utf-8") as f:
        json.dump(full_ledger, f, ensure_ascii=False, indent=2)
    print(
        f"V044_PILOT16_DONE passed_scripts={len(ready_triplets)}/{n_sampled} "
        f"total_wall_s={full_ledger['total_wall_s']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
