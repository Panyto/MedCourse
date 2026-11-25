# -*- coding: utf-8 -*-
"""Held-out N=32 4-arm formal evaluation driver for v0.4.5-slim.

Samples N=32 stratified profiles (8 per stratum) strictly disjoint from dev16
(v042_pilot16_20261124/sampled_profiles.jsonl), runs Layer 2 with verbatim raw
persistence, then runs 4 paired arms over all passed scripts:
  1. direct_32b       (single-call DIRECT-32B matched baseline)
  2. cond_A_unmasked  (shared prompt & memory, causal cutoff OFF)
  3. cond_B_visible_only (shared prompt & memory, causal cutoff ON)
  4. cond_C_gated     (cond_B + lightweight verifier gate & retry loop)
"""
import argparse
import collections
import datetime as dt
import hashlib
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from s5_common import setup_paths

setup_paths()

from medcourse import kb  # noqa: E402
import v04_hybrid_engine as eng  # noqa: E402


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
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _profile_signature(p):
    return (
        str(p.get("dept") or ""),
        str(p.get("sex") or ""),
        str(p.get("age_text") or ""),
        str(p.get("primary_dx_raw") or ""),
        int(p.get("los") or 0),
        bool(p.get("surgical")),
    )


def sample_disjoint_heldout_profiles(stats, n=32, seed=20261201, id_prefix="V045H", dev_profiles=None, max_per_dx=2):
    """Sample stratified profiles strictly disjoint from dev16 profile tuples."""
    dev_sigs = {_profile_signature(p) for p in (dev_profiles or ())}
    base_q, rem = divmod(n, len(eng.STRATA_ORDER))
    per_stratum = {st: base_q + (1 if i < rem else 0) for i, st in enumerate(eng.STRATA_ORDER)}
    buckets = {st: [] for st in eng.STRATA_ORDER}
    dx_counts = collections.Counter()
    seen_sigs = set()
    attempts = 0
    max_attempts = max(2000, n * 160)
    while sum(len(v) for v in buckets.values()) < n and attempts < max_attempts:
        raw_jid = f"{id_prefix}-{seed}-RAW{attempts:05d}"
        attempts += 1
        prng = random.Random(eng.planner.seed_of(seed, raw_jid, "macro"))
        cand = eng._build_candidate_profile(stats, prng, raw_jid)
        if cand is None:
            continue
        st = cand["stratum"]
        if len(buckets[st]) >= per_stratum[st]:
            continue
        sig = _profile_signature(cand)
        if sig in dev_sigs or sig in seen_sigs:
            continue
        dx_name = cand["primary_dx_raw"]
        if dx_counts[dx_name] >= max_per_dx and attempts < max_attempts * 0.8:
            continue
        seen_sigs.add(sig)
        dx_counts[dx_name] += 1
        buckets[st].append(cand)

    ordered = []
    max_b = max((len(v) for v in buckets.values()), default=0)
    for i in range(max_b):
        for st in eng.STRATA_ORDER:
            if i < len(buckets[st]):
                ordered.append(buckets[st][i])
    if len(ordered) < n:
        got = {st: len(buckets[st]) for st in eng.STRATA_ORDER}
        raise RuntimeError(f"Only sampled {len(ordered)} < {n} disjoint held-out profiles (by_stratum={got})")

    profiles = []
    for idx, prof in enumerate(ordered[:n]):
        jid = f"{id_prefix}-{seed}-{idx:05d}"
        prof_out = dict(prof)
        prof_out["idx"] = idx
        prof_out["admission_id"] = jid
        prof_out["admit_date"] = eng.planner.fictional_date(jid)
        profiles.append(prof_out)
    return profiles


class _AccountingClient:
    """Thin wrapper around eng.Client recording exact per-call prompt/completion tokens & latency."""

    def __init__(self, base_client, on_call=None):
        self._cli = base_client
        self._on_call = on_call
        self.model = getattr(base_client, "model", None)
        self.base_url = getattr(base_client, "base_url", None)

    def generate(self, *args, **kwargs):
        t0 = time.perf_counter()
        resp = self._cli.generate(*args, **kwargs)
        dt_s = round(time.perf_counter() - t0, 3)
        if self._on_call is not None:
            self._on_call({
                "prompt_tokens": int(resp.get("prompt_tokens") or 0),
                "completion_tokens": int(resp.get("completion_tokens") or 0),
                "finish": resp.get("finish"),
                "elapsed_s": dt_s,
            })
        return resp


def main():
    ap = argparse.ArgumentParser(description="Run v0.4.5-slim held-out N=32 4-arm evaluation.")
    ap.add_argument("--stats-mode", choices=("hospital_stats", "public_route_b"), default="hospital_stats")
    ap.add_argument("--stats", default="/home/weify/pyt/product/derived/m2_f27_v021/stats_v021.json")
    ap.add_argument(
        "--dev-profiles",
        default="/home/weify/pyt/product/s5_r2/generated/v042_pilot16_20261124/sampled_profiles.jsonl",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8107/v1")
    ap.add_argument("--model", default="Qwen3-32B-AWQ")
    ap.add_argument("--n-profiles", type=int, default=32)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--max-doc-tries", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--gpus", default="4,5")
    args = ap.parse_args()

    if eng.V04_VERSION != "v0.4.5-slim":
        raise RuntimeError(f"ENGINE_VERSION_MISMATCH:{eng.V04_VERSION}")

    out_dir = os.path.abspath(args.out)
    for guard in ("run_config.json", "scripts_and_schedules_pre_writer.jsonl", "heldout32_full_ledger.json"):
        if os.path.exists(os.path.join(out_dir, guard)):
            raise RuntimeError(f"REFUSE_OVERWRITE_EXISTING_OUT_DIR:{os.path.join(out_dir, guard)}")
    os.makedirs(out_dir, exist_ok=True)

    pilot_t0 = time.perf_counter()
    engine_path = os.path.realpath(eng.__file__)
    engine_sha = _sha256_file(engine_path)
    driver_sha = _sha256_file(os.path.realpath(__file__))

    if args.stats_mode == "public_route_b":
        stats = kb.build_b_only_stats()
        stats_path_desc = "public_nhc_pathways:kb_v22.json"
        stats_sha = "public_kb_v22"
        dev_profiles = []
        dev_sha = None
        dev_path = None
        id_prefix = "V045B"
        max_per_dx = 3
    else:
        stats_path_desc = os.path.realpath(args.stats)
        stats_sha = _sha256_file(stats_path_desc)
        dev_profiles = []
        dev_sha = None
        dev_path = os.path.abspath(args.dev_profiles) if args.dev_profiles else None
        if dev_path and os.path.exists(dev_path):
            dev_profiles = _read_jsonl(dev_path)
            dev_sha = _sha256_file(dev_path)
        elif args.dev_profiles:
            raise RuntimeError(f"MISSING_DEV_PROFILES_FOR_DISJOINT_CHECK:{dev_path}")
        with open(stats_path_desc, encoding="utf-8") as f:
            stats = json.load(f)
        id_prefix = "V045H"
        max_per_dx = 2

    profiles = sample_disjoint_heldout_profiles(
        stats,
        n=args.n_profiles,
        seed=args.seed,
        id_prefix=id_prefix,
        dev_profiles=dev_profiles,
        max_per_dx=max_per_dx,
    )
    dev_sigs = {_profile_signature(p) for p in dev_profiles}
    held_sigs = {_profile_signature(p) for p in profiles}
    assert len(profiles) == args.n_profiles and len(dev_sigs & held_sigs) == 0
    sampled_profiles_path = os.path.join(out_dir, "sampled_profiles.jsonl")
    _write_jsonl(sampled_profiles_path, profiles)
    sampled_profiles_sha = _sha256_file(sampled_profiles_path)

    run_config = {
        "experiment_type": (
            "public_route_b_n32_4arm_formal_evaluation"
            if args.stats_mode == "public_route_b"
            else "heldout_n32_4arm_formal_evaluation"
        ),
        "stats_mode": args.stats_mode,
        "zero_hospital_data": (args.stats_mode == "public_route_b"),
        "engine_version": eng.V04_VERSION,
        "provenance_verifier_version": eng.PROVENANCE_VERIFIER_VERSION,
        "engine_path": engine_path,
        "engine_sha256": engine_sha,
        "driver_path": os.path.realpath(__file__),
        "driver_sha256": driver_sha,
        "stats_path": stats_path_desc,
        "stats_sha256": stats_sha,
        "sampled_profiles_sha256": sampled_profiles_sha,
        "dev_profiles_path": dev_path,
        "dev_profiles_sha256": dev_sha,
        "disjoint_from_dev16_verified": True,
        "stratum_target_counts": dict(collections.Counter(p["stratum"] for p in profiles)),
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
        "id_prefix": id_prefix,
        "stratify": True,
        "concurrency": int(args.concurrency),
        "arms": ["direct_32b", "cond_A_unmasked", "cond_B_visible_only", "cond_C_gated"],
        "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    with open(os.path.join(out_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)

    # Phase 1: Layer 2 causal script generation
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
        stratum_breakdown[st] = {
            "sampled": sum(1 for p in profiles if p.get("stratum") == st),
            "passed": sum(1 for p, _, _ in ready_triplets if p.get("stratum") == st),
            "failed": sum(1 for e in script_errors_sorted if e.get("stratum") == st),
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
    layer2_summary = {
        "stats_mode": args.stats_mode,
        "zero_hospital_data": (args.stats_mode == "public_route_b"),
        "n_profiles_sampled": n_sampled,
        "disjoint_from_dev16_verified": True,
        "sampled_profiles_sha256": sampled_profiles_sha,
        "n_scripts_passed": len(ready_triplets),
        "n_scripts_failed": len(script_errors_sorted),
        "n_passed_first_try": sum(1 for p, _, _ in ready_triplets if l2_calls_by_idx.get(int(p["idx"]), 0) == 1),
        "n_passed_after_retry": sum(1 for p, _, _ in ready_triplets if l2_calls_by_idx.get(int(p["idx"]), 0) > 1),
        "layer2_total_llm_calls": len(raw_resps) + len(trans_errs),
        "layer2_llm_ok_calls": len(raw_resps),
        "layer2_llm_error_calls": len(trans_errs),
        "layer2_finish_length_calls": sum(1 for r in raw_resps if str(r.get("finish") or "").lower() == "length"),
        "sum_prompt_tokens": sum(obs_prompt_list),
        "sum_completion_tokens": sum(obs_comp_list),
        "max_observed_prompt_tokens": max(obs_prompt_list) if obs_prompt_list else 0,
        "max_observed_completion_tokens": max(obs_comp_list) if obs_comp_list else 0,
        "max_observed_total_tokens_used": max(obs_used_list) if obs_used_list else 0,
        "max_observed_total_tokens_requested": max(obs_req_list) if obs_req_list else 0,
        "n_calls_requested_exceeding_max_model_len": sum(
            1 for r in raw_resps if r.get("requested_within_max_model_len") is False
        ),
        "layer2_wall_s": l2_wall_s,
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
        f"V045_L2_PRE_WRITER_SAVED sampled={n_sampled} passed={len(ready_triplets)} "
        f"failed={len(script_errors_sorted)} calls={layer2_summary['layer2_total_llm_calls']} "
        f"len_trunc={layer2_summary['layer2_finish_length_calls']} wall_s={l2_wall_s}",
        flush=True,
    )

    if len(ready_triplets) == 0:
        full_ledger = {
            "run_config": run_config,
            "layer2_summary": layer2_summary,
            "direct_32b_summary": None,
            "layer3_denominator_ledger": None,
            "total_wall_s": round(time.perf_counter() - pilot_t0, 2),
        }
        with open(os.path.join(out_dir, "heldout32_full_ledger.json"), "w", encoding="utf-8") as f:
            json.dump(full_ledger, f, ensure_ascii=False, indent=2)
        print("V045_HELDOUT32_ABORT_NO_PASSED_SCRIPTS", flush=True)
        sys.exit(2)

    # Phase 2A: Layer 3 A / B / C ablation over all ready_triplets (track token usage via AccountingClient)
    abc_tok_stats = collections.Counter()
    abc_lock = threading.Lock()
    abc_tl = threading.local()

    def _abc_client_factory():
        c = getattr(abc_tl, "client", None)
        if c is None:
            raw_c = eng.Client(base_url=args.base_url, model=args.model, raw=False)

            def _on_c(info):
                with abc_lock:
                    abc_tok_stats["calls"] += 1
                    abc_tok_stats["prompt_tokens"] += info["prompt_tokens"]
                    abc_tok_stats["completion_tokens"] += info["completion_tokens"]

            c = _AccountingClient(raw_c, on_call=_on_c)
            abc_tl.client = c
        return c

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
        client_factory=_abc_client_factory,
        preloaded_triplets=ready_triplets,
        include_legacy_uncompiled=False,
    )

    # Phase 2B: DIRECT-32B matched baseline over exact same ready_triplets & specs
    dm_t0 = time.perf_counter()
    dm_dir = os.path.join(out_dir, "direct_32b")
    os.makedirs(dm_dir, exist_ok=True)
    dm_fh = open(os.path.join(dm_dir, "call_journal.jsonl"), "w", encoding="utf-8")
    dm_all = []
    dm_failed = []
    dm_journal = []
    dm_tok_stats = collections.Counter()
    dm_lock = threading.Lock()
    dm_tl = threading.local()

    def _run_direct(triplet):
        prof, _, specs = triplet
        pidx = int(prof["idx"])
        call_logs = []
        raw_c = getattr(dm_tl, "raw_client", None)
        if raw_c is None:
            raw_c = eng.Client(base_url=args.base_url, model=args.model, raw=False)
            dm_tl.raw_client = raw_c

        def _on_dm(info):
            call_logs.append(info)
            rec = {
                "arm": "direct_32b",
                "admission_id": f"{prof['admission_id']}-DM-R0",
                "pair_idx": pidx,
                "attempt": len(call_logs) - 1,
                "status": "ok",
                **info,
            }
            with dm_lock:
                dm_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                dm_fh.flush()
                dm_journal.append(rec)
                dm_tok_stats["calls"] += 1
                dm_tok_stats["prompt_tokens"] += info["prompt_tokens"]
                dm_tok_stats["completion_tokens"] += info["completion_tokens"]

        cli = _AccountingClient(raw_c, on_call=_on_dm)
        try:
            adm = eng.generate_matched_direct_stay(cli, prof, specs, seed=args.seed, rep=0, max_tokens=4800)
            adm["meta"]["llm_calls"] = len(call_logs)
            adm["meta"]["prompt_tokens"] = sum(c["prompt_tokens"] for c in call_logs)
            adm["meta"]["completion_tokens"] = sum(c["completion_tokens"] for c in call_logs)
            with dm_lock:
                dm_all.append(adm)
        except Exception as exc:  # noqa: BLE001
            err_rec = {
                "arm": "direct_32b",
                "admission_id": f"{prof['admission_id']}-DM-R0",
                "pair_idx": pidx,
                "primary_dx_raw": prof.get("primary_dx_raw"),
                "n_calls": len(call_logs),
                "error": str(exc),
            }
            with dm_lock:
                dm_failed.append(err_rec)
                dm_fh.write(json.dumps({**err_rec, "status": "error"}, ensure_ascii=False) + "\n")
                dm_fh.flush()

    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            list(pool.map(_run_direct, ready_triplets))
    finally:
        dm_fh.close()

    dm_wall_s = round(time.perf_counter() - dm_t0, 2)
    dm_all_sorted = sorted(dm_all, key=lambda a: int(a["meta"]["pair_idx"]))
    dm_failed_sorted = sorted(dm_failed, key=lambda r: int(r["pair_idx"]))
    _write_jsonl(os.path.join(dm_dir, "all_candidates.jsonl"), dm_all_sorted)
    _write_jsonl(os.path.join(dm_dir, "delivered_subset.jsonl"), dm_all_sorted)
    _write_jsonl(os.path.join(dm_dir, "failed_jobs.jsonl"), dm_failed_sorted)

    dm_summary = {
        "n_planned_jobs": len(ready_triplets),
        "n_completed_jobs": len(dm_all_sorted),
        "n_failed_jobs": len(dm_failed_sorted),
        "n_delivered": len(dm_all_sorted),
        "llm_calls": int(dm_tok_stats["calls"]),
        "sum_prompt_tokens": int(dm_tok_stats["prompt_tokens"]),
        "sum_completion_tokens": int(dm_tok_stats["completion_tokens"]),
        "mean_docs_delivered": round(
            sum(len(a.get("docs") or []) for a in dm_all_sorted) / max(1, len(dm_all_sorted)), 2
        ),
        "mean_chars_delivered": round(
            sum(sum(len(d.get("text") or "") for d in (a.get("docs") or [])) for a in dm_all_sorted)
            / max(1, len(dm_all_sorted)),
            1,
        ),
        "wall_s": dm_wall_s,
        "errors": dm_failed_sorted,
    }

    full_ledger = {
        "run_config": run_config,
        "layer2_summary": layer2_summary,
        "direct_32b_summary": dm_summary,
        "layer3_abc_token_totals": dict(abc_tok_stats),
        "layer3_denominator_ledger": l3_ledger,
        "finished_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_wall_s": round(time.perf_counter() - pilot_t0, 2),
    }
    with open(os.path.join(out_dir, "heldout32_full_ledger.json"), "w", encoding="utf-8") as f:
        json.dump(full_ledger, f, ensure_ascii=False, indent=2)
    print(
        f"V045_HELDOUT32_DONE passed_scripts={len(ready_triplets)}/{n_sampled} "
        f"direct_del={len(dm_all_sorted)} total_wall_s={full_ledger['total_wall_s']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
