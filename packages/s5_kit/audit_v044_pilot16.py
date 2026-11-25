# -*- coding: utf-8 -*-
"""Post-hoc audit for v0.4.4-provenance-strict same-16-profile developmental GPU repair verification.

Audits:
  0. Artifact completeness, SHA-256 & 16-profile content parity (--ref-profiles).
  1. Layer 2 usability: first-try pass, retry pass, final failures, length truncations,
     runtime prompt_tokens + max_tokens <= MAX_MODEL_LEN check, and error categories/codes.
  2. A vs B first-try comparison (scoped strictly to the compiler causal cutoff window switch):
     raw oracle2 vs provenance-adjusted hits, doc fails, negative postop days, and blind spots
     across HR 现病史, DS 入院情况, and DS 诊疗经过/出院诊断.
  3. Condition C net cost & benefit (vs B): recovery/rejection/delivery breakdown, extra call cost,
     pre-admission attribution vs verified-leak examples (checking potential literal-match false
     positives), candidate-only retry excerpt verification, and residual defects / misses on
     first_try_stays and delivered_subset.
"""
import argparse
import collections
import hashlib
import json
import os
import re

import v04_hybrid_engine as eng

EXPECTED_ENGINE_SHA256 = "e4770e988ffcdea99f27bc8b2a72ab0c7261605db45a454dfb843d60fcbd6f0d"
EXPECTED_DRIVER_SHA256 = "7eb32391214d2740f7da28dc76db3b525dce970531edb92b5e26b41d831aa074"
EXPECTED_REF_PROFILES_SHA256 = "a8651d73e4b4a29382c0e600e47bd9ee4565e0efd1b6cd5dc69173ce39f2445a"

_NEG_POSTOP_RE = re.compile(r"术后\s*第?\s*[-−]\s*\d+\s*(?:天|日|小时|h)")
_HPI_SURG_DONE_RE = re.compile(
    r"术后|术中(?:见|所见|探查|出血|放置|未置)?|安返病房|手术(?:切口|经过|顺利完成)|"
    r"全麻下行|已(?:于[^，,。；;\n]{0,16})?(?:行|实施|完成)[^，,。；;\n]{1,24}术(?!前)|切口|引流管|拆线"
)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _read_jsonl(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _read_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _clip(text, n=120):
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    return s[:n] + ("..." if len(s) > n else "")


def _extract_section(text, header, next_headers):
    nxt = "|".join(next_headers)
    pat = rf"(?:^|\n)\s*{header}\s*[:：]\s*([\s\S]*?)(?:\n\s*(?:{nxt})\s*[:：]|$)"
    m = re.search(pat, str(text or ""))
    return m.group(1).strip() if m else ""


def _scan_hr_hpi(stay, script_entry):
    profile = script_entry["profile"]
    script = script_entry["script"]
    ad = profile["admit_date"]
    hr = next((d for d in (stay.get("docs") or []) if d.get("role") == "HR"), None)
    if hr is None:
        return {"present": False, "blind_spot_hit": False, "hit_types": ["hr_missing"]}

    txt = hr.get("text") or ""
    hpi = _extract_section(
        txt,
        "现病史",
        ["既往史", "个人史", "个人史与家族史", "婚育史", "家族史", "体格检查", "专科情况", "辅助检查", "入院诊断", "初步诊断"],
    )
    meta = stay.get("meta") or {}
    os_sum = meta.get("oracle_summary") or {}
    oracle_a = bool(os_sum.get("A")) or bool(os_sum.get("stay_raw_A"))
    oracle_o = bool(os_sum.get("O")) or bool(os_sum.get("stay_raw_O"))

    hit_types = []
    excerpts = []
    surg = (script.get("treatments") or {}).get("surgery")
    if profile.get("surgical") and surg and int(surg["do_day"]) >= 1:
        core_name = re.sub(r"^(左|右|双)(侧)?", "", surg["name"])
        do_date = eng._add_days_str(ad, surg["do_day"])
        if _HPI_SURG_DONE_RE.search(hpi) or (len(core_name) >= 4 and core_name in hpi) or (do_date in hpi):
            if not re.search(r"拟|计划|拟于|将行|准备", hpi):
                hit_types.append("hpi_future_surgery_leak")
                excerpts.append(_clip(hpi, 140))
    elif not profile.get("surgical"):
        if eng._NONSURG_LEAK_RE.search(hpi) or _HPI_SURG_DONE_RE.search(hpi):
            hit_types.append("hpi_nonsurg_postop_word")
            excerpts.append(_clip(hpi, 140))

    if _NEG_POSTOP_RE.search(hpi) or _NEG_POSTOP_RE.search(txt):
        hit_types.append("hr_negative_postop_day")
        m_neg = _NEG_POSTOP_RE.search(txt)
        excerpts.append(_clip(txt[max(0, m_neg.start() - 25):m_neg.end() + 35], 140))

    if hpi:
        hr_spec = {"role": "HR", "day": 0, "time": "09:30"}
        if eng._structured_future_exam_hits(hr_spec, hpi, script, profile=profile):
            hit_types.append("hpi_future_exam_structured")
            excerpts.append(_clip(hpi, 140))
        else:
            future_dates = [
                eng._add_days_str(ad, e["result_day"])
                for e in script.get("exams") or []
                if e.get("pending_at_discharge") or eng._ts(e["result_day"], e["result_hm"]) > (0, "09:30")
            ]
            if any(fd in hpi for fd in future_dates if fd != ad):
                hit_types.append("hpi_future_exam_date")
                excerpts.append(_clip(hpi, 140))

    return {
        "present": bool(hpi),
        "blind_spot_hit": bool(hit_types),
        "hit_types": hit_types,
        "oracle_a_flagged": oracle_a,
        "oracle_o_flagged": oracle_o,
        "oracle_a_missed_hpi_surg": bool("hpi_future_surgery_leak" in hit_types and not oracle_a),
        "excerpt": excerpts[0] if excerpts else "",
    }


def _scan_ds_and_all_docs(stay, script_entry):
    profile = script_entry["profile"]
    script = script_entry["script"]
    docs = stay.get("docs") or []
    hr = next((d for d in docs if d.get("role") == "HR"), None)
    ds = next((d for d in docs if d.get("role") == "DS"), None)

    neg_day_docs = []
    for d in docs:
        t = d.get("text") or ""
        m = _NEG_POSTOP_RE.search(t)
        if m:
            neg_day_docs.append({
                "role": d.get("role"),
                "day": d.get("day_offset"),
                "excerpt": _clip(t[max(0, m.start() - 25):m.end() + 35], 140),
            })

    if ds is None:
        return {
            "ds_present": False,
            "neg_postop_day_docs": neg_day_docs,
            "ds_vs_snap_status": "missing_ds",
            "ds_vs_hr_bp": "missing_ds",
            "ds_hit_types": ["ds_missing"],
            "excerpt": "",
        }

    ds_txt = ds.get("text") or ""
    ds_snap_status, ds_snap_fails = eng.check_admission_snapshot_alignment("DS", ds_txt, script)

    hr_bp = None
    if hr is not None:
        hr_pe = _extract_section(hr.get("text") or "", "体格检查", ["专科情况", "辅助检查", "入院诊断"])
        hr_bp = eng._extract_section_bp_tpr(hr_pe or hr.get("text") or "").get("bp")
    ds_admit_sec = _extract_section(ds_txt, "入院情况", ["入院诊断", "诊疗经过", "出院诊断", "出院情况", "出院医嘱"])
    ds_bp = eng._extract_section_bp_tpr(ds_admit_sec).get("bp") if ds_admit_sec else None
    if hr_bp is not None and ds_bp is not None:
        ds_vs_hr_bp = "match" if hr_bp == ds_bp else "mismatch"
    else:
        ds_vs_hr_bp = "omitted"

    ds_hits = []
    excerpts = []
    if ds_snap_fails:
        ds_hits.extend(ds_snap_fails)
        excerpts.append(_clip(ds_admit_sec or ds_txt, 140))

    course_sec = _extract_section(ds_txt, "诊疗经过", ["出院诊断", "出院情况", "出院医嘱"])
    dx_sec = _extract_section(ds_txt, "出院诊断", ["出院情况", "出院医嘱"])

    pending_exams = [e for e in script.get("exams") or [] if e.get("pending_at_discharge")]
    if pending_exams:
        for pe in pending_exams:
            anals = eng._exam_analyte_tokens(pe)
            if not anals:
                anals = [str(pe.get("name") or "").strip()]
            for tok in [a for a in anals if a]:
                hit_pe = False
                for m in re.finditer(re.escape(tok), ds_txt, re.IGNORECASE):
                    seg = ds_txt[max(0, m.start() - 12):min(len(ds_txt), m.end() + 45)]
                    if re.search(r"待|未回|尚未|随访|复查|门诊", seg):
                        continue
                    if re.search(r"\d+(?:\.\d+)?", seg):
                        ds_hits.append(f"ds_pending_exam_fabricated:{pe['id']}:{pe['name']}")
                        excerpts.append(_clip(seg, 140))
                        hit_pe = True
                        break
                if hit_pe:
                    break

    if not profile.get("surgical") and eng._NONSURG_LEAK_RE.search(ds_txt):
        ds_hits.append("ds_nonsurg_postop_word")
        excerpts.append(_clip(course_sec or ds_txt, 140))

    if _NEG_POSTOP_RE.search(ds_txt):
        ds_hits.append("ds_negative_postop_day")
        excerpts.append(_clip(course_sec or ds_txt, 140))

    dp = script.get("diagnosis_plan") or {}
    if dp.get("trajectory") == "疑似->疑似":
        prim = re.escape((dp.get("primary_dx_full") or "").strip())
        if dx_sec and (not re.search(r"疑似|待查|待明确|待排|尚待", dx_sec)) and prim:
            ds_hits.append("ds_suspected_overclaimed_confirmed")
            excerpts.append(_clip(dx_sec, 140))

    return {
        "ds_present": True,
        "neg_postop_day_docs": neg_day_docs,
        "ds_vs_snap_status": ds_snap_status,
        "ds_vs_hr_bp": ds_vs_hr_bp,
        "ds_hit_types": ds_hits,
        "ds_admit_excerpt": _clip(ds_admit_sec, 140),
        "ds_course_excerpt": _clip(course_sec, 140),
        "excerpt": excerpts[0] if excerpts else "",
    }


def _audit_subset(stays, script_by_pair):
    n = len(stays)
    doc_fail_hist = collections.Counter()
    oracle_cnt = collections.Counter()
    hr_snap = collections.Counter()
    ds_snap = collections.Counter()
    ds_hr_bp = collections.Counter()
    pre_admit_attr_total = 0
    hpi_hits = []
    ds_hits = []
    neg_postop_stays = []
    oracle_a_missed_hpi_stays = []

    for st in stays:
        meta = st.get("meta") or {}
        pidx = int(meta["pair_idx"])
        sc_entry = script_by_pair[pidx]
        os_sum = meta.get("oracle_summary") or {}
        for k in ("O", "A", "B", "any", "stay_raw_O", "stay_raw_A", "stay_raw_B", "raw_oracle_O_per_doc"):
            if os_sum.get(k):
                oracle_cnt[k] += 1
        pre_admit_attr_total += int(os_sum.get("pre_admission_attributed_o_count") or 0)
        snap_aud = meta.get("admission_snapshot_audit") or os_sum.get("admission_snapshot_audit") or {}
        hr_snap[snap_aud.get("hr_status", "omitted")] += 1
        ds_snap[snap_aud.get("ds_status", "omitted")] += 1

        df_map = meta.get("residual_doc_fails")
        if df_map is None:
            df_map = meta.get("first_try_doc_fails") or meta.get("doc_fails") or {}
        for flist in df_map.values():
            for fc in flist:
                doc_fail_hist[fc] += 1

        hpi_res = _scan_hr_hpi(st, sc_entry)
        ds_res = _scan_ds_and_all_docs(st, sc_entry)
        ds_hr_bp[ds_res["ds_vs_hr_bp"]] += 1

        if hpi_res["blind_spot_hit"]:
            hpi_hits.append({
                "pair_idx": pidx,
                "admission_id": st.get("admission_id"),
                "stratum": sc_entry["profile"].get("stratum"),
                **hpi_res,
            })
        if hpi_res.get("oracle_a_missed_hpi_surg"):
            oracle_a_missed_hpi_stays.append({
                "pair_idx": pidx,
                "admission_id": st.get("admission_id"),
                "excerpt": hpi_res["excerpt"],
            })
        if ds_res["ds_hit_types"]:
            ds_hits.append({
                "pair_idx": pidx,
                "admission_id": st.get("admission_id"),
                "stratum": sc_entry["profile"].get("stratum"),
                "ds_hit_types": ds_res["ds_hit_types"],
                "ds_vs_snap_status": ds_res["ds_vs_snap_status"],
                "ds_vs_hr_bp": ds_res["ds_vs_hr_bp"],
                "excerpt": ds_res["excerpt"],
            })
        if ds_res["neg_postop_day_docs"]:
            neg_postop_stays.append({
                "pair_idx": pidx,
                "admission_id": st.get("admission_id"),
                "docs": ds_res["neg_postop_day_docs"],
            })

    return {
        "n_stays": n,
        "oracle_counts": dict(oracle_cnt),
        "pre_admission_attributed_o_total": pre_admit_attr_total,
        "doc_fail_histogram": dict(doc_fail_hist),
        "hr_snapshot_counts": dict(hr_snap),
        "ds_snapshot_counts": dict(ds_snap),
        "ds_vs_hr_bp_counts": dict(ds_hr_bp),
        "hpi_blind_spot_count": len(hpi_hits),
        "oracle_a_missed_hpi_surg_count": len(oracle_a_missed_hpi_stays),
        "oracle_a_missed_hpi_surg_stays": oracle_a_missed_hpi_stays,
        "hpi_blind_spot_hits": hpi_hits,
        "ds_audit_hit_count": len(ds_hits),
        "ds_audit_hits": ds_hits,
        "negative_postop_day_stay_count": len(neg_postop_stays),
        "negative_postop_day_stays": neg_postop_stays,
    }


def _audit_cond_c_provenance_and_cost(c_journal, b_journal):
    c_ok = [r for r in c_journal if r.get("status") == "ok"]
    c_err = [r for r in c_journal if r.get("status") == "error"]
    b_ok = [r for r in b_journal if r.get("status") == "ok"]
    b_err = [r for r in b_journal if r.get("status") == "error"]

    raw_o_doc_calls = 0
    raw_o_hit_cnt = 0
    attr_pre_cnt = 0
    verified_leak_cnt = 0
    leak_reason_hist = collections.Counter()
    leak_route_hist = collections.Counter()
    fail_code_hist = collections.Counter()
    retry_excerpt_leak_violations = []
    attributed_examples = []
    verified_leak_examples = []

    for r in c_ok:
        cand_txt = str(r.get("text") or "")
        for fl in (r.get("fails") or []):
            fail_code_hist[fl] += 1
        prov = r.get("oracle_o_provenance")
        if not prov:
            continue
        raw_hits = prov.get("raw_o_hits") or []
        attrs = prov.get("attributed_pre_admission") or []
        leaks = prov.get("verified_o_leaks") or []
        if raw_hits:
            raw_o_doc_calls += 1
            raw_o_hit_cnt += len(raw_hits)
        attr_pre_cnt += len(attrs)
        verified_leak_cnt += len(leaks)
        for a in attrs:
            if len(attributed_examples) < 12:
                attributed_examples.append({
                    "pair_idx": r.get("pair_idx"),
                    "doc_key": r.get("doc_key"),
                    "attempt": r.get("attempt"),
                    "exam_id": a.get("exam_id"),
                    "exam_name": a.get("exam_name"),
                    "matched_sentence": a.get("matched_sentence"),
                    "script_anchor": a.get("script_anchor"),
                })
        for lk in leaks:
            leak_reason_hist[lk.get("reason") or "unknown"] += 1
            leak_route_hist[lk.get("route") or "unknown"] += 1
            ce = str(lk.get("candidate_excerpt") or "")
            if ce and ce not in cand_txt:
                retry_excerpt_leak_violations.append({
                    "pair_idx": r.get("pair_idx"),
                    "doc_key": r.get("doc_key"),
                    "attempt": r.get("attempt"),
                    "candidate_excerpt": ce,
                })
            if len(verified_leak_examples) < 25:
                verified_leak_examples.append({
                    "pair_idx": r.get("pair_idx"),
                    "doc_key": r.get("doc_key"),
                    "attempt": r.get("attempt"),
                    "exam_id": lk.get("exam_id"),
                    "exam_name": lk.get("exam_name"),
                    "route": lk.get("route"),
                    "reason": lk.get("reason"),
                    "candidate_excerpt": ce,
                    "audit_hidden_finding": lk.get("audit_hidden_finding"),
                })

    return {
        "c_total_journal_rows": len(c_journal),
        "c_ok_calls": len(c_ok),
        "c_error_calls": len(c_err),
        "b_ok_calls": len(b_ok),
        "b_error_calls": len(b_err),
        "extra_calls_c_minus_b": len(c_ok) - len(b_ok),
        "call_fail_code_histogram_all_attempts": dict(fail_code_hist),
        "raw_o_hit_doc_calls": raw_o_doc_calls,
        "raw_o_hit_count": raw_o_hit_cnt,
        "attributed_pre_admission_count": attr_pre_cnt,
        "verified_o_leak_count": verified_leak_cnt,
        "verified_leak_reason_histogram": dict(leak_reason_hist),
        "verified_leak_route_histogram": dict(leak_route_hist),
        "candidate_excerpt_not_in_candidate_violations": retry_excerpt_leak_violations,
        "attributed_pre_admission_examples": attributed_examples,
        "verified_o_leak_examples": verified_leak_examples,
    }


def main():
    ap = argparse.ArgumentParser(description="Audit v0.4.4 same-16-profile developmental GPU repair verification.")
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    pdir = os.path.abspath(args.dir)

    run_config = _read_json(os.path.join(pdir, "run_config.json")) or {}
    l2_sum = _read_json(os.path.join(pdir, "layer2_summary_pre_writer.json")) or {}
    l3_ledger = _read_json(os.path.join(pdir, "denominator_ledger.json")) or {}
    full_ledger = _read_json(os.path.join(pdir, "pilot16_full_ledger.json")) or {}
    n_passed = int(l2_sum.get("n_scripts_passed") or 0)

    req_root = [
        "run_config.json",
        "sampled_profiles.jsonl",
        "layer2_attempts_verbatim.jsonl",
        "scripts_and_schedules_pre_writer.jsonl",
        "script_generation_failures_pre_writer.jsonl",
        "layer2_summary_pre_writer.json",
        "pilot16_full_ledger.json",
    ]
    if n_passed > 0:
        req_root.extend(["scripts.jsonl", "denominator_ledger.json"])

    req_cond = [
        "first_try_stays.jsonl",
        "all_candidates.jsonl",
        "delivered_subset.jsonl",
        "failed_jobs.jsonl",
        "call_journal.jsonl",
    ]
    conds = ("cond_A_unmasked", "cond_B_visible_only", "cond_C_gated")

    file_inventory = {}
    for fn in req_root:
        fp = os.path.join(pdir, fn)
        file_inventory[fn] = {
            "exists": os.path.exists(fp),
            "bytes": os.path.getsize(fp) if os.path.exists(fp) else 0,
        }
    if n_passed > 0:
        for cn in conds:
            for fn in req_cond:
                rel = f"{cn}/{fn}"
                fp = os.path.join(pdir, cn, fn)
                file_inventory[rel] = {
                    "exists": os.path.exists(fp),
                    "bytes": os.path.getsize(fp) if os.path.exists(fp) else 0,
                }
    all_artifacts_present = all(v["exists"] for v in file_inventory.values())

    sampled_profiles_path = os.path.join(pdir, "sampled_profiles.jsonl")
    sampled_profiles_sha = _sha256_file(sampled_profiles_path) if os.path.exists(sampled_profiles_path) else None
    local_engine_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "v04_hybrid_engine.py")
    local_driver_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_v044_pilot16.py")
    local_engine_sha = _sha256_file(local_engine_path) if os.path.exists(local_engine_path) else None
    local_driver_sha = _sha256_file(local_driver_path) if os.path.exists(local_driver_path) else None

    l2_attempts = _read_jsonl(os.path.join(pdir, "layer2_attempts_verbatim.jsonl"))
    pre_scripts = _read_jsonl(os.path.join(pdir, "scripts_and_schedules_pre_writer.jsonl"))
    script_by_pair = {int(r["pair_idx"]): r for r in pre_scripts}

    l2_val_errs = [a for a in l2_attempts if a.get("phase") == "validation_result" and not a.get("passed")]
    l2_trans_errs = [a for a in l2_attempts if a.get("phase") == "transport_error"]
    l2_raw = [a for a in l2_attempts if a.get("phase") == "raw_response"]

    cond_audits = {}
    journals = {}
    if n_passed > 0:
        for cn in conds:
            cdir = os.path.join(pdir, cn)
            ft = _read_jsonl(os.path.join(cdir, "first_try_stays.jsonl"))
            ac = _read_jsonl(os.path.join(cdir, "all_candidates.jsonl"))
            dl = _read_jsonl(os.path.join(cdir, "delivered_subset.jsonl"))
            fj = _read_jsonl(os.path.join(cdir, "failed_jobs.jsonl"))
            cj = _read_jsonl(os.path.join(cdir, "call_journal.jsonl"))
            journals[cn] = cj
            cond_summary = (l3_ledger.get("conditions") or {}).get(cn) or {}
            cond_audits[cn] = {
                "ledger_summary": cond_summary,
                "file_row_counts": {
                    "first_try_stays": len(ft),
                    "all_candidates": len(ac),
                    "delivered_subset": len(dl),
                    "failed_jobs": len(fj),
                    "call_journal": len(cj),
                },
                "first_try_audit": _audit_subset(ft, script_by_pair),
                "delivered_audit": _audit_subset(dl, script_by_pair),
                "all_candidates_audit": _audit_subset(ac, script_by_pair),
            }

    cond_c_prov_cost = (
        _audit_cond_c_provenance_and_cost(journals.get("cond_C_gated") or [], journals.get("cond_B_visible_only") or [])
        if n_passed > 0
        else None
    )

    paired_showcase = []
    if n_passed > 0:
        pick_ids = []
        p11_entry = script_by_pair.get(11)
        if p11_entry is not None:
            pick_ids.append(11)
        surg_pick = next((r for r in pre_scripts if r["profile"].get("surgical") and int(r["pair_idx"]) not in pick_ids), None)
        if surg_pick is not None:
            pick_ids.append(int(surg_pick["pair_idx"]))
        nonsurg_pick = next((r for r in pre_scripts if not r["profile"].get("surgical") and int(r["pair_idx"]) not in pick_ids), None)
        if nonsurg_pick is not None:
            pick_ids.append(int(nonsurg_pick["pair_idx"]))

        ft_by_c = {cn: {int(r["meta"]["pair_idx"]): r for r in _read_jsonl(os.path.join(pdir, cn, "first_try_stays.jsonl"))} for cn in conds}
        dl_by_c = {cn: {int(r["meta"]["pair_idx"]): r for r in _read_jsonl(os.path.join(pdir, cn, "delivered_subset.jsonl"))} for cn in conds}
        ac_by_c = {cn: {int(r["meta"]["pair_idx"]): r for r in _read_jsonl(os.path.join(pdir, cn, "all_candidates.jsonl"))} for cn in conds}
        for pidx in pick_ids:
            pick = script_by_pair[pidx]
            entry = {
                "pair_idx": pidx,
                "admission_id": pick["profile"].get("admission_id"),
                "stratum": pick["profile"].get("stratum"),
                "surgical": bool(pick["profile"].get("surgical")),
                "primary_dx_raw": pick["profile"].get("primary_dx_raw"),
                "arms": {},
            }
            for cn in conds:
                ft_row = ft_by_c[cn].get(pidx)
                dl_row = dl_by_c[cn].get(pidx)
                ac_row = ac_by_c[cn].get(pidx)
                arm_info = {
                    "first_try_clean": (ac_row.get("meta") or {}).get("first_try_pass") if ac_row else None,
                    "gate_rejected": (ac_row.get("meta") or {}).get("gate_rejected") if ac_row else None,
                    "delivered": dl_row is not None,
                }
                for tag, row in (("first_try", ft_row), ("delivered", dl_row)):
                    if row is None:
                        arm_info[tag] = None
                        continue
                    hr_d = next((d for d in row["docs"] if d["role"] == "HR"), None)
                    ds_d = next((d for d in row["docs"] if d["role"] == "DS"), None)
                    arm_info[tag] = {
                        "first_try_doc_fails": (row.get("meta") or {}).get("first_try_doc_fails"),
                        "residual_doc_fails": (row.get("meta") or {}).get("residual_doc_fails"),
                        "oracle_summary": (row.get("meta") or {}).get("oracle_summary"),
                        "hr_hpi_excerpt": _clip(_extract_section((hr_d or {}).get("text", ""), "现病史", ["既往史", "体格检查", "专科情况"]), 140),
                        "hr_pe_excerpt": _clip(_extract_section((hr_d or {}).get("text", ""), "体格检查", ["专科情况", "辅助检查"]), 140),
                        "ds_admit_excerpt": _clip(_extract_section((ds_d or {}).get("text", ""), "入院情况", ["入院诊断", "诊疗经过"]), 140),
                        "ds_course_excerpt": _clip(_extract_section((ds_d or {}).get("text", ""), "诊疗经过", ["出院诊断", "出院情况"]), 140),
                    }
                entry["arms"][cn] = arm_info
            paired_showcase.append(entry)

    report = {
        "audit_version": "v0.4.4-pilot16-audit-1.0",
        "experiment_type": run_config.get("experiment_type"),
        "all_artifacts_present": all_artifacts_present,
        "hash_and_profile_verification": {
            "engine_sha256_expected": EXPECTED_ENGINE_SHA256,
            "engine_sha256_run_config": run_config.get("engine_sha256"),
            "engine_sha256_local": local_engine_sha,
            "engine_sha256_matched": (run_config.get("engine_sha256") == EXPECTED_ENGINE_SHA256 == local_engine_sha),
            "driver_sha256_expected": EXPECTED_DRIVER_SHA256,
            "driver_sha256_run_config": run_config.get("driver_sha256"),
            "driver_sha256_local": local_driver_sha,
            "driver_sha256_matched": (run_config.get("driver_sha256") == EXPECTED_DRIVER_SHA256 == local_driver_sha),
            "ref_profiles_sha256_expected": EXPECTED_REF_PROFILES_SHA256,
            "ref_profiles_sha256_run_config": run_config.get("ref_profiles_sha256"),
            "sampled_profiles_sha256_local": sampled_profiles_sha,
            "same_16_profiles_content_equal": run_config.get("same_16_profiles_content_equal"),
            "profiles_sha256_matched": (
                run_config.get("ref_profiles_sha256") == EXPECTED_REF_PROFILES_SHA256 == sampled_profiles_sha
            ),
        },
        "reviewer_b_constraints": run_config.get("reviewer_b_constraints"),
        "file_inventory": file_inventory,
        "layer2_diagnostics": {
            **l2_sum,
            "verbatim_raw_response_rows": len(l2_raw),
            "verbatim_validation_error_rows": len(l2_val_errs),
            "verbatim_transport_error_rows": len(l2_trans_errs),
        },
        "layer3_condition_audits": cond_audits,
        "cond_c_provenance_and_cost": cond_c_prov_cost,
        "paired_showcase": paired_showcase,
        "pilot16_total_wall_s": full_ledger.get("total_wall_s"),
    }
    out_path = os.path.join(pdir, "pilot16_v044_audit_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"PILOT16_V044_AUDIT_DONE report={out_path}", flush=True)


if __name__ == "__main__":
    main()
