# -*- coding: utf-8 -*-
"""Standalone v0.4.2-singlefactor-strict 16-profile GPU pilot driver.

Does NOT modify v04_hybrid_engine.py (verifies exact SHA-256 parity before run).
Persists sampled profiles, Layer 2 attempts, validated scripts, schedules, and
Layer 2 failures BEFORE starting Layer 3 writers, then calls run_v041_abc_ablation.
"""
import argparse
import collections
import datetime as dt
import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import v04_hybrid_engine as eng

EXPECTED_ENGINE_SHA256 = "0e3613712cf12a4cd6dee52e037634019e69bc5d4c5c14f61e6960713725a974"


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()


class _LoggingClientProxy:
    """Thin pass-through wrapper logging every Layer 2 LLM call verbatim before returning."""

    def __init__(self, inner_client, profile, attempt_cb):
        self._inner = inner_client
        self._profile = profile
        self._attempt_cb = attempt_cb
        self._seq = 0

    def generate(self, **kwargs):
        seq = self._seq
        self._seq += 1
        msgs = kwargs.get("messages") or []
        user_msg = msgs[-1].get("content", "") if msgs else (kwargs.get("prompt") or "")
        m_prev = re.search(r"【上轮剧本校验未通过，请严格修正后重新输出完整 JSON】原因：([^\n]+)", user_msg)
        prev_reject_reason = m_prev.group(1).strip() if m_prev else None
        t0 = time.perf_counter()
        try:
            resp = self._inner.generate(**kwargs)
            self._attempt_cb({
                "pair_idx": int(self._profile["idx"]),
                "admission_id": self._profile["admission_id"],
                "stratum": self._profile.get("stratum"),
                "call_seq": seq,
                "seed": kwargs.get("seed"),
                "max_tokens": kwargs.get("max_tokens"),
                "prev_reject_reason": prev_reject_reason,
                "status": "ok",
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "chars": len(resp.get("text") or ""),
                "finish": resp.get("finish"),
                "prompt_tokens": int(resp.get("prompt_tokens") or 0),
                "completion_tokens": int(resp.get("completion_tokens") or 0),
                "error": None,
            })
            return resp
        except Exception as exc:  # noqa: BLE001
            self._attempt_cb({
                "pair_idx": int(self._profile["idx"]),
                "admission_id": self._profile["admission_id"],
                "stratum": self._profile.get("stratum"),
                "call_seq": seq,
                "seed": kwargs.get("seed"),
                "max_tokens": kwargs.get("max_tokens"),
                "prev_reject_reason": prev_reject_reason,
                "status": "error",
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "chars": 0,
                "finish": None,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "error": str(exc),
            })
            raise


def main():
    ap = argparse.ArgumentParser(description="Run Reviewer-B-approved v0.4.2 16-profile developmental pilot.")
    ap.add_argument("--stats", default="/home/weify/pyt/product/derived/m2_f27_v021/stats_v021.json")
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

    engine_path = os.path.realpath(eng.__file__)
    engine_sha = _sha256_file(engine_path)
    if engine_sha != EXPECTED_ENGINE_SHA256:
        raise RuntimeError(f"ENGINE_SHA256_MISMATCH: expected={EXPECTED_ENGINE_SHA256}, actual={engine_sha}")
    if eng.V04_VERSION != "v0.4.2-singlefactor-strict":
        raise RuntimeError(f"ENGINE_VERSION_MISMATCH: {eng.V04_VERSION}")

    out_dir = os.path.abspath(args.out)
    for guard in ("run_config.json", "scripts_and_schedules_pre_writer.jsonl", "pilot16_full_ledger.json"):
        if os.path.exists(os.path.join(out_dir, guard)):
            raise RuntimeError(f"REFUSE_OVERWRITE_EXISTING_OUT_DIR:{os.path.join(out_dir, guard)}")
    os.makedirs(out_dir, exist_ok=True)

    pilot_t0 = time.perf_counter()
    driver_sha = _sha256_file(os.path.realpath(__file__))
    stats_sha = _sha256_file(os.path.realpath(args.stats))
    run_config = {
        "experiment_type": "developmental_16_profile_gpu_pilot",
        "engine_version": eng.V04_VERSION,
        "engine_path": engine_path,
        "engine_sha256": engine_sha,
        "driver_path": os.path.realpath(__file__),
        "driver_sha256": driver_sha,
        "stats_path": os.path.realpath(args.stats),
        "stats_sha256": stats_sha,
        "out_dir": out_dir,
        "base_url": args.base_url,
        "model": args.model,
        "gpus": args.gpus,
        "n_profiles": int(args.n_profiles),
        "reps": int(args.reps),
        "max_doc_tries": int(args.max_doc_tries),
        "seed": int(args.seed),
        "concurrency": int(args.concurrency),
        "include_legacy_uncompiled": False,
        "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "reviewer_b_constraints": {
            "ab_measurement_scope": (
                "共享剧本、历史记忆、提示模板及采样配置下，编译器因果截止窗口开关的消融。"
                "cond_A_unmasked 在关闭因果截止窗口时会把未发生的未来手术编译为已完成（含负术后天数），"
                "属于编译器机制压力测试，并非正确呈现完整时间线的强基线；"
                "B-A 仅支持该编译器时间过滤策略的作用，不外推为优于所有全剧本方法，亦不估计 LLM 规划器的独立贡献。"
            ),
            "oracle_known_limitation": (
                "oracle2.PAST_SECTIONS 包含现病史，现病史中的手术或未来事件泄漏可能被 oracle2 漏检；"
                "必须对首次输出与交付输出的现病史、入院情况与出院回顾做专项复核，不能只凭 oracle 零命中认定无泄漏。"
            ),
            "persistence_distinction": (
                "call_journal.jsonl 为逐条流式写入并刷新；本驱动在 Layer 3 写手启动前预先落盘 "
                "run_config.json、sampled_profiles.jsonl、layer2_script_attempts.jsonl、"
                "scripts_and_schedules_pre_writer.jsonl、script_generation_failures_pre_writer.jsonl 与 "
                "layer2_summary_pre_writer.json；failed_jobs.jsonl 与最终汇总结算在任务池结束后统一写入，"
                "不等同于完整进程崩溃断点续跑。"
            ),
        },
    }
    with open(os.path.join(out_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)

    with open(args.stats, encoding="utf-8") as f:
        stats = json.load(f)
    profiles = eng.sample_macro_profiles(stats, n=args.n_profiles, seed=args.seed, id_prefix="V042A", stratify=True)
    _write_jsonl(os.path.join(out_dir, "sampled_profiles.jsonl"), profiles)

    l2_t0 = time.perf_counter()
    n_sampled = len(profiles)
    script_slots = [None] * n_sampled
    script_errors = []
    l2_attempts = []
    l2_calls_by_idx = collections.Counter()
    l2_lock = threading.Lock()
    l2_tl = threading.local()
    l2_fh = open(os.path.join(out_dir, "layer2_script_attempts.jsonl"), "w", encoding="utf-8")

    def _record_l2_attempt(rec):
        line = json.dumps(rec, ensure_ascii=False)
        with l2_lock:
            l2_fh.write(line + "\n")
            l2_fh.flush()
            l2_attempts.append(rec)
            l2_calls_by_idx[int(rec["pair_idx"])] += 1

    def _get_l2_cli():
        c = getattr(l2_tl, "client", None)
        if c is None:
            c = eng.Client(base_url=args.base_url, model=args.model, raw=False)
            l2_tl.client = c
        return c

    def _run_l2(prof):
        pcli = _LoggingClientProxy(_get_l2_cli(), prof, _record_l2_attempt)
        try:
            sc, _ = eng.generate_case_script(pcli, prof, seed=args.seed)
            specs = eng.build_v04_schedule(prof, sc)
            with l2_lock:
                script_slots[prof["idx"]] = (prof, sc, specs)
        except Exception as exc:  # noqa: BLE001
            with l2_lock:
                script_errors.append({
                    "pair_idx": int(prof["idx"]),
                    "admission_id": prof["admission_id"],
                    "stratum": prof.get("stratum"),
                    "primary_dx_raw": prof.get("primary_dx_raw"),
                    "surgical": bool(prof.get("surgical")),
                    "n_calls": int(l2_calls_by_idx.get(int(prof["idx"]), 0)),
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

    reject_hist = collections.Counter(
        str(e.get("error") or "").split("LAYER2_SCRIPT_FAILED:", 1)[-1].split(":", 2)[1]
        if str(e.get("error") or "").startswith("LAYER2_SCRIPT_FAILED:")
        else str(e.get("error") or "").split(":", 1)[0]
        for e in script_errors_sorted
    )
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

    layer2_summary = {
        "n_profiles_sampled": n_sampled,
        "n_scripts_passed": len(ready_triplets),
        "n_scripts_failed": len(script_errors_sorted),
        "n_passed_first_try": sum(1 for p, _, _ in ready_triplets if l2_calls_by_idx.get(int(p["idx"]), 0) == 1),
        "n_passed_after_retry": sum(1 for p, _, _ in ready_triplets if l2_calls_by_idx.get(int(p["idx"]), 0) > 1),
        "layer2_total_llm_calls": len(l2_attempts),
        "layer2_llm_ok_calls": sum(1 for r in l2_attempts if r["status"] == "ok"),
        "layer2_llm_error_calls": sum(1 for r in l2_attempts if r["status"] == "error"),
        "layer2_wall_s": l2_wall_s,
        "per_profile_call_counts": {str(k): int(v) for k, v in sorted(l2_calls_by_idx.items())},
        "script_reject_reasons": dict(reject_hist),
        "script_errors": script_errors_sorted,
        "stratum_pass_breakdown": stratum_breakdown,
    }
    with open(os.path.join(out_dir, "layer2_summary_pre_writer.json"), "w", encoding="utf-8") as f:
        json.dump(layer2_summary, f, ensure_ascii=False, indent=2)
    print(
        f"L2_PRE_WRITER_SAVED sampled={n_sampled} passed={len(ready_triplets)} "
        f"failed={len(script_errors_sorted)} calls={len(l2_attempts)} wall_s={l2_wall_s}",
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
        print("PILOT16_ABORT_NO_PASSED_SCRIPTS", flush=True)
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
        f"PILOT16_DONE passed_scripts={len(ready_triplets)}/{n_sampled} "
        f"total_wall_s={full_ledger['total_wall_s']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
