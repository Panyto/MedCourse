# -*- coding: utf-8 -*-
"""MedCourse v1.4.0 4-Arm Ablation & CDSS Tool Ablation Driver."""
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

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import v14_cohort_filter as cohort_filter
import v14_core_engine as eng


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class _AccountingClient:
    def __init__(self, base_client, on_call=None):
        self._cli, self._on_call = base_client, on_call
        self.model = getattr(base_client, "model", None)
        self.base_url = getattr(base_client, "base_url", None)
        self.enable_thinking = bool(getattr(base_client, "enable_thinking", False))

    def _call(self, fn_name, *args, **kwargs):
        t0 = time.perf_counter()
        resp = getattr(self._cli, fn_name)(*args, **kwargs)
        if self._on_call is not None:
            self._on_call({
                "prompt_tokens": int(resp.get("prompt_tokens") or 0),
                "completion_tokens": int(resp.get("completion_tokens") or 0),
                "finish": resp.get("finish"),
                "elapsed_s": round(time.perf_counter() - t0, 3),
            })
        return resp

    def generate(self, *args, **kwargs):
        return self._call("generate", *args, **kwargs)

    def generate_with_tools(self, *args, **kwargs):
        return self._call("generate_with_tools", *args, **kwargs)


def _resolve_api_config(args):
    base_url = os.environ.get("OPENAI_API_BASE", "").strip() or args.base_url
    api_key = os.environ.get("OPENAI_API_KEY", "").strip() or os.environ.get("VLLM_API_KEY", "").strip()
    env_fp = getattr(args, "api_env_file", "") or ""
    if env_fp and os.path.exists(env_fp):
        obj = _read_json(env_fp)
        base_url = str(obj.get("base_url") or base_url).strip()
        api_key = str(obj.get("api_key") or api_key).strip()
    return base_url, api_key


def _make_runtime_client(base_url, model, api_key="", enable_thinking=False, reasoning_effort=None):
    return eng.V07ChatClient(base_url=base_url, model=model, api_key=api_key or "EMPTY", raw=False, enable_thinking=bool(enable_thinking), reasoning_effort=reasoning_effort)


def _get_tls_client(tl, attr, base_url, model, api_key, enable_thinking=False, reasoning_effort=None):
    cli = getattr(tl, attr, None)
    if cli is None:
        cli = _make_runtime_client(base_url, model, api_key, enable_thinking=enable_thinking, reasoning_effort=reasoning_effort)
        setattr(tl, attr, cli)
    return cli


def _validate_and_prepare_profiles(profiles, canonical_route):
    out, kb_matched_count = [], 0
    for idx, raw_p in enumerate(profiles):
        p = dict(raw_p)
        p.setdefault("idx", idx)
        p["profile_id"] = str(p.get("profile_id") or p.get("admission_id") or f"idx_{idx}")
        if not p.get("age_text") and p.get("age") is not None:
            p["age_text"] = eng._age_text(p["age"])
        if not p.get("admit_date") and p.get("admission_id"):
            p["admit_date"] = eng._fictional_date(p["admission_id"])
        ok, reason = cohort_filter.is_eligible_adult_gen_med_surg(p)
        if not ok:
            raise RuntimeError(f"INELIGIBLE_COHORT_PROFILE:{p.get('admission_id') or idx}:{reason}")
        p.pop("hospital_pathway", None)
        p["route_name"], p["use_kb_pathway"] = canonical_route, True
        p["stratum"] = cohort_filter.classify_adult_stratum(p)
        p_card = eng.match_kb_v30_cards(p).get("primary_card") or eng.match_kb_pathway_anchor(p)
        p["matched_kb_pathway"] = p_card["kb_key"] if p_card else None
        kb_matched_count += int(bool(p_card))
        out.append(p)
    return out, kb_matched_count


def _parse_arms_arg(arms_str):
    arms = [a.strip() for a in str(arms_str or "").split(",") if a.strip()]
    if not arms:
        return list(eng.ARMS_V14)
    bad = [a for a in arms if a not in eng.ARMS_V14]
    if bad:
        raise ValueError(f"INVALID_ARMS:{bad}:allowed={eng.ARMS_V14}")
    return list(dict.fromkeys(arms))


def _aggregate_audit_v14(stays):
    audits = [(a.get("meta") or {}).get("audit_v14") for a in stays if (a.get("meta") or {}).get("audit_v14")]
    n = len(audits)
    if n == 0:
        return {"n_audited": 0}
    leak_cnt = sum(1 for au in audits if au.get("explicit_future_exam_leak"))
    dx_app = [au for au in audits if au.get("dx_transition_applicable")]
    dx_clean = sum(1 for au in dx_app if au.get("dx_transition_clean"))
    surg_app = [au for au in audits if au.get("surgical_applicable")]
    surg_clean = sum(1 for au in surg_app if au.get("surgical_boundary_clean"))
    med_clean = sum(1 for au in audits if au.get("med_reconciliation_clean"))
    arith_clean = sum(1 for au in audits if au.get("arithmetic_course_clean"))
    fmt_clean = sum(1 for au in audits if au.get("format_cot_clean"))
    all_clean = sum(1 for au in audits if au.get("all_clean"))
    return {
        "n_audited": n,
        "explicit_future_exam_leak_count": leak_cnt,
        "explicit_future_exam_leak_rate": round(leak_cnt / n, 4),
        "dx_transition_applicable_count": len(dx_app),
        "dx_transition_clean_count": dx_clean,
        "dx_transition_clean_rate": round(dx_clean / len(dx_app), 4) if dx_app else None,
        "surgical_applicable_count": len(surg_app),
        "surgical_boundary_clean_count": surg_clean,
        "surgical_boundary_clean_rate": round(surg_clean / len(surg_app), 4) if surg_app else None,
        "med_reconciliation_clean_count": med_clean,
        "med_reconciliation_clean_rate": round(med_clean / n, 4),
        "arithmetic_course_clean_count": arith_clean,
        "arithmetic_course_clean_rate": round(arith_clean / n, 4),
        "format_cot_clean_count": fmt_clean,
        "format_cot_clean_rate": round(fmt_clean / n, 4),
        "all_clean_count": all_clean,
        "all_clean_rate": round(all_clean / n, 4),
    }


def _load_or_sample_profiles(args):
    canonical_route = args.stats_mode
    fixed_path = os.path.abspath(args.fixed_profiles) if args.fixed_profiles else None
    dev_profiles = _read_jsonl(os.path.abspath(args.dev_profiles)) if (args.dev_profiles and os.path.exists(args.dev_profiles)) else []
    if fixed_path and os.path.exists(fixed_path):
        sha = _sha256_file(fixed_path)
        return _read_jsonl(fixed_path), fixed_path, sha, fixed_path, sha
    if canonical_route == "kb_v30_route_b":
        kb_v30 = eng.load_kb_v30()
        desc = "public_nhc_pathways:kb_v30_nhc100.json"
        sha = _sha256_file(eng._KB_V30_DEFAULT_PATH) if os.path.exists(eng._KB_V30_DEFAULT_PATH) else "public_kb_v30"
        return eng.sample_kb_v30_profiles(kb_v30, n=args.n_profiles, seed=args.seed, id_prefix="V140B", dev_profiles=dev_profiles, max_per_dx=1), desc, sha, None, None
    if not args.stats or not os.path.exists(args.stats):
        raise RuntimeError("THIN_A_STRONG_B_REQUIRES_FIXED_PROFILES_OR_STATS")
    desc = os.path.realpath(args.stats)
    sha = _sha256_file(desc)
    return eng.sample_macro_profiles(_read_json(desc), n=args.n_profiles, seed=args.seed, id_prefix="V140A", stratify=True, dev_profiles=dev_profiles, max_per_dx=1), desc, sha, None, None


def _run_layer2_phase(args, out_dir, selected_arms):
    eff_base_url, eff_api_key = _resolve_api_config(args)
    enable_cdss_tools = not bool(args.no_cdss_tools)
    canonical_route = args.stats_mode
    raw_profiles, stats_path_desc, stats_sha, fixed_path, fixed_sha = _load_or_sample_profiles(args)
    profiles, kb_matched_count = _validate_and_prepare_profiles(raw_profiles, canonical_route)
    sampled_profiles_path = os.path.join(out_dir, "sampled_profiles.jsonl")
    _write_jsonl(sampled_profiles_path, profiles)

    run_config = {
        "experiment_type": f"v140_{canonical_route}_n{len(profiles)}_{len(selected_arms)}arm_ablation",
        "engine_version": eng.V14_VERSION,
        "cohort_filter_version": cohort_filter.COHORT_FILTER_VERSION,
        "engine_path": os.path.realpath(eng.__file__),
        "engine_sha256": _sha256_file(os.path.realpath(eng.__file__)),
        "driver_path": os.path.realpath(__file__),
        "driver_sha256": _sha256_file(os.path.realpath(__file__)),
        "stats_mode": args.stats_mode,
        "cdss_tools_enabled": enable_cdss_tools,
        "cdss_invariants_enabled": bool(args.enable_cdss_invariants),
        "critic_enabled": bool(args.enable_critic),
        "l2_enable_thinking": bool(args.l2_enable_thinking),
        "direct_enable_thinking": bool(args.direct_enable_thinking),
        "reasoning_effort": args.reasoning_effort,
        "include_anes": bool(args.include_anes),
        "kb_matched_profiles": kb_matched_count,
        "fixed_profiles_source": os.path.basename(fixed_path) if fixed_path else None,
        "fixed_profiles_source_sha256": fixed_sha,
        "stats_path": stats_path_desc,
        "stats_sha256": stats_sha,
        "sampled_profiles_sha256": _sha256_file(sampled_profiles_path),
        "stratum_target_counts": dict(collections.Counter(p["stratum"] for p in profiles)),
        "out_dir": out_dir,
        "base_url": eng._redact_base_url(eff_base_url),
        "model": args.model,
        "writer_model": (args.writer_model or "").strip() or args.model,
        "critic_model": (args.critic_model or "").strip() or args.model,
        "n_profiles": len(profiles),
        "reps": int(args.reps),
        "max_doc_tries": int(args.max_doc_tries),
        "max_script_tries": int(args.max_script_tries),
        "seed": int(args.seed),
        "concurrency": int(args.concurrency),
        "arms": selected_arms,
        "decoding_policy": dict(eng.DECODING_POLICY_V140),
        "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    _write_json(os.path.join(out_dir, "run_config.json"), run_config)

    l2_t0, n_sampled = time.perf_counter(), len(profiles)
    script_slots, script_errors, l2_events = [None] * n_sampled, [], []
    l2_calls_by_idx, last_val_err_by_idx = collections.Counter(), {}
    l2_lock, l2_tl = threading.Lock(), threading.local()
    eff_critic_model = (args.critic_model or "").strip()

    with open(os.path.join(out_dir, "layer2_attempts_verbatim.jsonl"), "w", encoding="utf-8") as l2_fh:
        def _record_l2_event(rec):
            line, pidx = json.dumps(rec, ensure_ascii=False), int(rec["pair_idx"])
            with l2_lock:
                l2_fh.write(line + "\n"); l2_fh.flush(); l2_events.append(rec)
                if rec.get("phase") in ("raw_response", "transport_error"):
                    l2_calls_by_idx[pidx] += 1
                if rec.get("phase") in ("validation_result", "transport_error") and not rec.get("passed"):
                    last_val_err_by_idx[pidx] = rec

        def _run_l2(slot_prof):
            slot_i, prof = slot_prof
            try:
                cli = _get_tls_client(l2_tl, "client", eff_base_url, args.model, eff_api_key, enable_thinking=bool(args.l2_enable_thinking), reasoning_effort=args.reasoning_effort)
                c_cli = _get_tls_client(l2_tl, "critic_client", eff_base_url, eff_critic_model, eff_api_key) if (args.enable_critic and eff_critic_model) else None
                sc, resp_meta = eng.generate_case_script(
                    cli, prof, seed=args.seed, max_tries=max(int(args.max_script_tries), int(args.max_doc_tries)),
                    max_tokens=(max(eng.LAYER2_MAX_TOKENS, 12000) if args.l2_enable_thinking else eng.LAYER2_MAX_TOKENS),
                    attempt_recorder=_record_l2_event, enable_clinical_critic=bool(args.enable_critic), critic_client=c_cli,
                    enable_cdss_tools=enable_cdss_tools, enable_cdss_invariants=bool(args.enable_cdss_invariants),
                )
                specs = eng.build_v14_schedule(prof, sc, include_anes=bool(args.include_anes))
                with l2_lock:
                    script_slots[slot_i] = (prof, sc, specs, bool(resp_meta.get("cdss_tools_enabled", enable_cdss_tools)))
            except Exception as exc:  # noqa: BLE001
                pidx = int(prof["idx"])
                with l2_lock:
                    last_v = last_val_err_by_idx.get(pidx) or {}
                    script_errors.append({
                        "pair_idx": pidx, "admission_id": prof["admission_id"], "stratum": prof["stratum"],
                        "primary_dx_raw": prof.get("primary_dx_raw"), "surgical": bool(prof.get("surgical")),
                        "n_calls": int(l2_calls_by_idx.get(pidx, 0)),
                        "error_category": last_v.get("error_category") or "contract_error",
                        "error_code": last_v.get("error_code"), "error": str(exc),
                    })

        with ThreadPoolExecutor(max_workers=max(1, int(args.concurrency))) as pool:
            list(pool.map(_run_l2, enumerate(profiles)))

    ready_triplets = [s for s in script_slots if s is not None]
    _write_jsonl(os.path.join(out_dir, "scripts_and_schedules_pre_writer.jsonl"), [
        {"pair_idx": p["idx"], "profile": p, "script": sc, "specs": sp, "cdss_tools_enabled": cdss_flag}
        for p, sc, sp, cdss_flag in ready_triplets
    ])
    script_errors_sorted = sorted(script_errors, key=lambda x: x["pair_idx"])
    _write_jsonl(os.path.join(out_dir, "script_generation_failures_pre_writer.jsonl"), script_errors_sorted)

    layer2_summary = {
        "stats_mode": args.stats_mode, "cdss_tools_enabled": enable_cdss_tools,
        "n_profiles_sampled": n_sampled, "n_scripts_passed": len(ready_triplets),
        "n_scripts_failed": len(script_errors_sorted),
        "n_passed_first_try": sum(1 for p, _, _, _ in ready_triplets if l2_calls_by_idx.get(int(p["idx"]), 0) == 1),
        "layer2_total_llm_calls": sum(1 for e in l2_events if e.get("phase") == "raw_response"),
        "cdss_tool_events": sum(1 for e in l2_events if e.get("phase") == "cdss_tool_calls"),
        "layer2_wall_s": round(time.perf_counter() - l2_t0, 2),
        "script_errors": script_errors_sorted,
    }
    _write_json(os.path.join(out_dir, "layer2_summary_pre_writer.json"), layer2_summary)
    print(f"V140_L2_DONE [{args.stats_mode}] cdss={enable_cdss_tools} passed={len(ready_triplets)}/{n_sampled}", flush=True)
    return run_config, layer2_summary, [(p, sc, sp) for p, sc, sp, _ in ready_triplets]


def _run_one_arm(arm, args, out_dir, ready_triplets, eff_base_url, eff_api_key):
    arm_t0, arm_dir = time.perf_counter(), os.path.join(out_dir, arm)
    os.makedirs(arm_dir, exist_ok=True)
    all_cands, failed_jobs, tok_stats = [], [], collections.Counter()
    lock, tl = threading.Lock(), threading.local()
    jobs = [(triplet, r_i) for triplet in ready_triplets for r_i in range(max(1, int(args.reps)))]

    with open(os.path.join(arm_dir, "call_journal.jsonl"), "w", encoding="utf-8") as journal_fh:
        def _run_job(job):
            (prof, sc, specs), rep_i = job
            pidx, prof_id, call_logs = int(prof["idx"]), str(prof.get("profile_id") or prof.get("admission_id") or f"idx_{prof['idx']}"), []
            arm_think = bool(args.direct_enable_thinking) if arm == "direct_matched" else False
            eff_writer_model = (args.writer_model or "").strip() or args.model
            arm_model = args.model if arm == "direct_matched" else eff_writer_model
            raw_c = _get_tls_client(tl, f"raw_client_{arm_model}_{int(arm_think)}", eff_base_url, arm_model, eff_api_key, enable_thinking=arm_think, reasoning_effort=args.reasoning_effort)

            def _on_call(info):
                call_logs.append(info)
                with lock:
                    tok_stats["calls"] += 1
                    tok_stats["prompt_tokens"] += info["prompt_tokens"]
                    tok_stats["completion_tokens"] += info["completion_tokens"]

            def _rec(rec):
                with lock:
                    journal_fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); journal_fh.flush()

            cli = _AccountingClient(raw_c, on_call=_on_call)
            try:
                if arm == "direct_matched":
                    adm = eng.generate_matched_direct_stay(cli, prof, specs, seed=args.seed, rep=int(rep_i), script=None)
                    _rec({"arm": arm, "admission_id": adm["admission_id"], "profile_id": prof_id, "pair_idx": pidx, "rep": int(rep_i), "status": "ok", "calls": len(call_logs)})
                elif arm == "cond_A_unmasked":
                    adm = eng.compile_unmasked_stay_v14(cli, prof, sc, seed=args.seed, specs=specs, rep=int(rep_i), call_recorder=_rec)
                elif arm == "cond_P_prefix_only":
                    adm = eng.compile_prefix_only_stay_v14(cli, prof, sc, seed=args.seed, specs=specs, rep=int(rep_i), call_recorder=_rec)
                elif arm == "cond_T_ts_prefix":
                    adm = eng.compile_timestamp_prefix_stay_v14(cli, prof, sc, seed=args.seed, specs=specs, rep=int(rep_i), call_recorder=_rec)
                elif arm == "cond_C_compile_only":
                    adm = eng.compile_compile_only_stay_v14(cli, prof, sc, seed=args.seed, specs=specs, rep=int(rep_i), call_recorder=_rec)
                elif arm == "cond_M_medcourse":
                    adm = eng.compile_medcourse_stay_v14(cli, prof, sc, seed=args.seed, specs=specs, rep=int(rep_i), max_doc_tries=int(args.max_doc_tries), call_recorder=_rec)
                else:
                    raise ValueError(f"UNKNOWN_ARM:{arm}")

                adm["meta"]["profile_id"] = prof_id
                adm["meta"]["llm_model"] = arm_model
                adm["meta"]["llm_calls"] = len(call_logs)
                adm["meta"]["prompt_tokens"] = sum(c["prompt_tokens"] for c in call_logs)
                adm["meta"]["completion_tokens"] = sum(c["completion_tokens"] for c in call_logs)
                with lock:
                    all_cands.append(adm)
            except Exception as exc:  # noqa: BLE001
                err_rec = {
                    "arm": arm, "admission_id": f"{prof['admission_id']}-{arm}-R{rep_i}",
                    "profile_id": prof_id, "pair_idx": pidx, "rep": int(rep_i), "primary_dx_raw": prof.get("primary_dx_raw"),
                    "n_calls": len(call_logs), "error": str(exc),
                }
                with lock:
                    failed_jobs.append(err_rec)
                    journal_fh.write(json.dumps({**err_rec, "status": "error"}, ensure_ascii=False) + "\n"); journal_fh.flush()

        with ThreadPoolExecutor(max_workers=max(1, int(args.concurrency))) as pool:
            list(pool.map(_run_job, jobs))

    all_sorted = sorted(all_cands, key=lambda a: (int(a["meta"]["pair_idx"]), int(a["meta"].get("rep", 0))))
    delivered = [a for a in all_sorted if not (a.get("meta") or {}).get("gate_rejected")]
    failed_sorted = sorted(failed_jobs, key=lambda r: (int(r["pair_idx"]), int(r.get("rep", 0))))
    _write_jsonl(os.path.join(arm_dir, "all_candidates.jsonl"), all_sorted)
    _write_jsonl(os.path.join(arm_dir, "delivered_subset.jsonl"), delivered)
    _write_jsonl(os.path.join(arm_dir, "failed_jobs.jsonl"), failed_sorted)

    first_try_cnt = sum(1 for a in all_sorted if (a.get("meta") or {}).get("first_try_pass"))
    return {
        "n_planned": len(jobs), "n_completed": len(all_sorted), "n_delivered": len(delivered), "n_failed": len(failed_sorted),
        "first_try_pass_count": first_try_cnt,
        "first_try_pass_rate": round(first_try_cnt / max(1, len(all_sorted)), 4),
        "failsafe_retries": sum(int((a.get("meta") or {}).get("failsafe_retries") or 0) for a in all_sorted),
        "llm_calls": int(tok_stats["calls"]), "prompt_tokens": int(tok_stats["prompt_tokens"]),
        "completion_tokens": int(tok_stats["completion_tokens"]), "wall_s": round(time.perf_counter() - arm_t0, 2),
        "audit_v14_summary": _aggregate_audit_v14(all_sorted),
    }


def main():
    ap = argparse.ArgumentParser(description="MedCourse v1.4.0 4-arm ablation & CDSS tool ablation runner.")
    ap.add_argument("--stats-mode", choices=("thin_a_strong_b", "kb_v30_route_b"), default="kb_v30_route_b")
    ap.add_argument("--api-env-file", default="")
    ap.add_argument("--base-url", default="https://api.deepseek.com/v1")
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--writer-model", default="")
    ap.add_argument("--critic-model", default="")
    ap.add_argument("--fixed-profiles", default="")
    ap.add_argument("--stats", default="")
    ap.add_argument("--dev-profiles", default="")
    ap.add_argument("--n-profiles", type=int, default=6)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261401)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--include-anes", dest="include_anes", action="store_true", default=True)
    ap.add_argument("--no-include-anes", dest="include_anes", action="store_false")
    ap.add_argument("--no-cdss-tools", action="store_true", default=False)
    ap.add_argument("--enable-cdss-invariants", dest="enable_cdss_invariants", action="store_true", default=True)
    ap.add_argument("--no-cdss-invariants", dest="enable_cdss_invariants", action="store_false")
    ap.add_argument("--enable-critic", dest="enable_critic", action="store_true", default=False)
    ap.add_argument("--no-critic", dest="enable_critic", action="store_false")
    ap.add_argument("--l2-enable-thinking", dest="l2_enable_thinking", action="store_true", default=False)
    ap.add_argument("--direct-enable-thinking", dest="direct_enable_thinking", action="store_true", default=False)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--arms", default=",".join(eng.ARMS_V14))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-doc-tries", type=int, default=4)
    ap.add_argument("--max-script-tries", type=int, default=6)
    ap.add_argument("--resume-from-pre-writer", action="store_true")
    args = ap.parse_args()

    selected_arms, out_dir, t0 = _parse_arms_arg(args.arms), os.path.abspath(args.out), time.perf_counter()
    if args.resume_from_pre_writer:
        run_config = _read_json(os.path.join(out_dir, "run_config.json"))
        layer2_summary = _read_json(os.path.join(out_dir, "layer2_summary_pre_writer.json"))
        ready_triplets = [(r["profile"], r["script"], r["specs"]) for r in _read_jsonl(os.path.join(out_dir, "scripts_and_schedules_pre_writer.jsonl"))]
    else:
        for guard in ("run_config.json", "scripts_and_schedules_pre_writer.jsonl", "v140_full_ledger.json"):
            if os.path.exists(os.path.join(out_dir, guard)):
                raise RuntimeError(f"REFUSE_OVERWRITE_EXISTING_OUT_DIR:{os.path.join(out_dir, guard)}")
        os.makedirs(out_dir, exist_ok=True)
        run_config, layer2_summary, ready_triplets = _run_layer2_phase(args, out_dir, selected_arms)

    if not ready_triplets:
        sys.exit(2)

    eff_base_url, eff_api_key = _resolve_api_config(args)
    arms_summary = {arm: _run_one_arm(arm, args, out_dir, ready_triplets, eff_base_url, eff_api_key) for arm in selected_arms}
    n_sampled = int(run_config.get("n_profiles") or len(ready_triplets))
    reps_n = max(1, int(run_config.get("reps") or args.reps))
    total_target_stays = n_sampled * reps_n
    full_denominator_summary = {
        "n_profiles_sampled": n_sampled,
        "reps": reps_n,
        "total_target_stays": total_target_stays,
        "l2_passed_profiles": int(layer2_summary.get("n_scripts_passed") or len(ready_triplets)),
        "per_arm_full_delivery": {
            arm: {
                "n_delivered": st["n_delivered"],
                "full_denominator_delivery_rate": round(st["n_delivered"] / max(1, total_target_stays), 4),
            }
            for arm, st in arms_summary.items()
        },
    }
    full_ledger = {
        "run_config": run_config, "layer2_summary": layer2_summary, "arms_summary": arms_summary,
        "full_denominator_summary": full_denominator_summary,
        "finished_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    _write_json(os.path.join(out_dir, "v140_full_ledger.json"), full_ledger)
    print(f"V140_RUN_DONE [{args.stats_mode}] arms={selected_arms} wall_s={full_ledger['total_wall_s']}", flush=True)


if __name__ == "__main__":
    main()
