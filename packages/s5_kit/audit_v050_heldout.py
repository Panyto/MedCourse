# -*- coding: utf-8 -*-
"""Uniform 4-arm & root-cause verification audit for v0.5.0-core outputs."""
import argparse
import collections
import json
import os
import re

from s5_common import setup_paths

setup_paths()

import v05_hybrid_engine as eng  # noqa: E402

_NEG_POSTOP_RE = re.compile(r"术后\s*第?\s*[-−]\s*\d+\s*(?:天|日|小时|h)")


def _read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _read_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _extract_section(text, header, next_headers):
    nxt = "|".join(next_headers)
    m = re.search(rf"(?:^|\n)\s*{header}\s*[:：]\s*([\s\S]*?)(?:\n\s*(?:{nxt})\s*[:：]|$)", str(text or ""))
    return m.group(1).strip() if m else ""


def _clip(text, n=120):
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    return s[:n] + ("..." if len(s) > n else "")


def _audit_uniform_4arm_subset(stays, script_by_pair):
    """Apply identical v0.5.0 uniform rules to direct_32b, cond_A, cond_B, and cond_C."""
    n = len(stays)
    sched_exact = 0
    max_gap_gt_3 = 0
    hr_ds_bp = collections.Counter()
    hr_ds_temp = collections.Counter()
    hr_vital_tuples = []
    cloned_366_80 = 0
    defects = collections.Counter()
    stays_with_any_defect = 0
    doc_counts, char_counts = [], []
    examples = collections.defaultdict(list)

    for st in stays:
        meta = st.get("meta") or {}
        pidx = int(meta["pair_idx"])
        sc_entry = script_by_pair[pidx]
        profile, script, specs = sc_entry["profile"], sc_entry["script"], sc_entry["specs"]
        docs = st.get("docs") or []
        doc_counts.append(len(docs))
        char_counts.append(sum(len(d.get("text") or "") for d in docs))
        if len(docs) == len(specs):
            sched_exact += 1
        days_sorted = sorted({int(d.get("day_offset") or 0) for d in docs})
        if len(days_sorted) >= 2 and max(b - a for a, b in zip(days_sorted[:-1], days_sorted[1:])) > 3:
            max_gap_gt_3 += 1

        flags = set()
        hr = next((d for d in docs if d.get("role") == "HR"), None)
        ds = next((d for d in docs if d.get("role") == "DS"), None)
        hr_v, ds_v = {}, {}
        if hr is not None:
            hr_pe = _extract_section(hr.get("text") or "", "体格检查", ["专科情况", "辅助检查", "入院诊断"])
            hr_v = eng._extract_section_bp_tpr(hr_pe or hr.get("text") or "")
            vt = (hr_v.get("T"), hr_v.get("P"), hr_v.get("R"), hr_v.get("bp"))
            if all(x is not None for x in vt):
                hr_vital_tuples.append(vt)
                if vt == (36.6, 80, 19, (128, 78)):
                    cloned_366_80 += 1
        if ds is not None:
            ds_ad = _extract_section(ds.get("text") or "", "入院情况", ["入院诊断", "诊疗经过", "出院诊断", "出院情况", "出院医嘱"])
            ds_v = eng._extract_section_bp_tpr(ds_ad or "")

        if hr_v.get("bp") and ds_v.get("bp"):
            if hr_v["bp"] == ds_v["bp"]:
                hr_ds_bp["match"] += 1
            else:
                hr_ds_bp["mismatch"] += 1
                flags.add("hr_ds_bp_mismatch")
        else:
            hr_ds_bp["omitted"] += 1

        if hr_v.get("T") is not None and ds_v.get("T") is not None:
            if abs(float(hr_v["T"]) - float(ds_v["T"])) <= 0.15:
                hr_ds_temp["match"] += 1
            else:
                hr_ds_temp["mismatch"] += 1
                flags.add("hr_ds_temp_mismatch")
        else:
            hr_ds_temp["omitted"] += 1

        sex = str(profile.get("sex") or "")
        surg = (script.get("treatments") or {}).get("surgery")
        surg_day = int(surg["do_day"]) if (profile.get("surgical") and surg and surg.get("do_day") is not None) else None
        surg_post_hm = str(surg.get("post_hm") or "15:00") if surg else "15:00"
        has_meds = bool((script.get("treatments") or {}).get("medications"))

        for d in docs:
            txt = (d.get("text") or "").strip()
            role = str(d.get("role") or "")
            day = int(d.get("day_offset") or 0)
            tm = str(d.get("time") or "09:00")
            if "\u00b7" in txt or "**" in txt or "##" in txt:
                flags.add("markdown_or_middot")
            if eng._META_TALK_RE.search(txt):
                flags.add("meta_talk")
            pos_txt = eng._strip_negated_phrases(txt)
            if sex == "男" and any(w in pos_txt for w in eng._FEMALE_ONLY_DX_WORDS):
                flags.add("sex_anatomy_leak")
            elif sex == "女" and any(w in pos_txt for w in eng._MALE_ONLY_DX_WORDS):
                flags.add("sex_anatomy_leak")
            if not profile.get("pregnant") and any(w in pos_txt for w in eng._PREG_ONLY_DX_WORDS):
                flags.add("pregnancy_mismatch")
            if not profile.get("surgical"):
                t_clean_non = eng._strip_negated_phrases(eng._PAST_SCAR_RE.sub("", txt))
                if eng._NONSURG_CUR_POSTOP_RE.search(t_clean_non):
                    flags.add("nonsurg_postop_word")
            if _NEG_POSTOP_RE.search(txt):
                flags.add("negative_postop_day")
            if profile.get("surgical") and surg_day is not None:
                is_pre = role in ("HR", "FP", "PRE") or (role in ("SUP", "DAILY") and (day, tm) < (surg_day, surg_post_hm))
                if is_pre:
                    t_c = eng._PAST_SCAR_RE.sub("", txt)
                    if eng._PREOP_POST_LEAK_RE.search(t_c) or eng._PREOP_INCISION_RE.search(eng._strip_negated_phrases(t_c)):
                        flags.add("preop_writes_postop")
                        if len(examples["preop_writes_postop"]) < 5:
                            examples["preop_writes_postop"].append({"pair_idx": pidx, "role": role, "excerpt": _clip(txt, 90)})
                elif role in ("OP", "POST") or (role in ("SUP", "DAILY", "DS") and (day, tm) >= (surg_day, surg_post_hm)):
                    pel = day - surg_day
                    if pel >= 0:
                        body_pod = re.split(r"(?:术后处理措施|术后应当特别注意|出院医嘱)[:：]", txt)[0]
                        for m_pod in eng._POSTOP_DAY_ASSERT_RE.finditer(body_pod):
                            prefix = body_pod[max(0, m_pod.start() - 12):m_pod.start()]
                            suffix = body_pod[m_pod.end():min(len(body_pod), m_pod.end() + 12)]
                            if not eng._POSTOP_PLAN_PREFIX_RE.search(prefix) and not eng._POSTOP_ORDER_SUFFIX_RE.search(suffix):
                                if int(m_pod.group(1)) != pel:
                                    flags.add("postop_day_number_mismatch")
                                    if len(examples["postop_day_number_mismatch"]) < 5:
                                        examples["postop_day_number_mismatch"].append({"pair_idx": pidx, "role": role, "got": m_pod.group(0), "expected_pel": pel})
                                    break
            if profile.get("pregnant") and surg and "剖宫产" in (surg.get("name") or "") and role == "DS":
                m_dc_dx = re.search(r"出院诊断[:：]([\s\S]*?)(?:\n\s*出院情况|$)", txt)
                dc_dx_s = m_dc_dx.group(1) if m_dc_dx else ""
                if "待产" in dc_dx_s and "剖宫产术后" not in dc_dx_s and "已分娩" not in dc_dx_s:
                    flags.add("postpartum_stale_antenatal_dx")
            if role == "DS":
                if eng._TOMORROW_DC_RE.search(txt):
                    flags.add("ds_says_tomorrow_discharge")
                if has_meds and eng._DS_FALSE_NO_MED_RE.search(txt):
                    flags.add("ds_false_no_med_claim")
                m_ord = re.search(r"出院医嘱[:：]([\s\S]+)$", txt)
                if m_ord:
                    for ord_ln in m_ord.group(1).splitlines():
                        if eng._IV_TAKEHOME_RE.search(ord_ln) and not re.search(r"停(?:用)?(?:静滴|静脉)|改(?:为|用)口服", ord_ln):
                            flags.add("ds_iv_takehome")
                            break

        for fl in flags:
            defects[fl] += 1
        if flags:
            stays_with_any_defect += 1

    return {
        "n_stays": n, "schedule_len_exact_count": sched_exact, "stays_with_schedule_gap_gt_3d": max_gap_gt_3,
        "mean_docs": round(sum(doc_counts) / n, 2) if n else 0.0,
        "mean_chars": round(sum(char_counts) / n, 1) if n else 0.0,
        "hr_ds_bp_consistency": dict(hr_ds_bp), "hr_ds_temp_consistency": dict(hr_ds_temp),
        "unique_admit_vital_tuples": len(set(hr_vital_tuples)), "total_admit_vital_tuples": len(hr_vital_tuples),
        "cloned_366_80_19_128_78_count": cloned_366_80,
        "stays_with_any_uniform_defect": stays_with_any_defect, "uniform_defect_counts": dict(defects),
        "examples": dict(examples),
    }


def _audit_script_grounded_abc(stays):
    n = len(stays)
    oracle_cnt, doc_fail_hist, hr_snap, ds_snap = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    pre_attr = 0
    for st in stays:
        meta = st.get("meta") or {}
        os_sum = meta.get("oracle_summary") or {}
        for k in ("O", "A", "B", "any", "stay_raw_O", "stay_raw_A", "stay_raw_B", "raw_oracle_O_per_doc"):
            if os_sum.get(k):
                oracle_cnt[k] += 1
        pre_attr += int(os_sum.get("pre_admission_attributed_o_count") or 0)
        snap = meta.get("admission_snapshot_audit") or os_sum.get("admission_snapshot_audit") or {}
        hr_snap[snap.get("hr_status", "omitted")] += 1
        ds_snap[snap.get("ds_status", "omitted")] += 1
        df_map = meta.get("residual_doc_fails")
        if df_map is None:
            df_map = meta.get("first_try_doc_fails") or {}
        for flist in df_map.values():
            for fc in flist:
                doc_fail_hist[fc] += 1
    return {
        "n_stays": n, "oracle_counts": dict(oracle_cnt), "pre_admission_attributed_o_total": pre_attr,
        "doc_fail_histogram": dict(doc_fail_hist), "hr_snapshot_counts": dict(hr_snap), "ds_snapshot_counts": dict(ds_snap),
    }


def main():
    ap = argparse.ArgumentParser(description="Audit v0.5.0-core validation outputs.")
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    pdir = os.path.abspath(args.dir)

    run_config = _read_json(os.path.join(pdir, "run_config.json")) or {}
    l2_sum = _read_json(os.path.join(pdir, "layer2_summary_pre_writer.json")) or {}
    full_ledger = _read_json(os.path.join(pdir, "v050_full_ledger.json")) or {}
    l3_ledger = _read_json(os.path.join(pdir, "denominator_ledger.json")) or {}
    dm_sum = full_ledger.get("direct_32b_summary") or {}
    pre_scripts = _read_jsonl(os.path.join(pdir, "scripts_and_schedules_pre_writer.jsonl"))
    script_by_pair = {int(r["pair_idx"]): r for r in pre_scripts}

    uniform_4arm, grounded_abc = {}, {}
    for arm in ("direct_32b", "cond_A_unmasked", "cond_B_visible_only", "cond_C_gated"):
        cdir = os.path.join(pdir, arm)
        ac = _read_jsonl(os.path.join(cdir, "all_candidates.jsonl"))
        dl = _read_jsonl(os.path.join(cdir, "delivered_subset.jsonl"))
        ft = _read_jsonl(os.path.join(cdir, "first_try_stays.jsonl")) if arm != "direct_32b" else ac
        uniform_4arm[arm] = {
            "first_try_or_all": _audit_uniform_4arm_subset(ft, script_by_pair),
            "delivered": _audit_uniform_4arm_subset(dl, script_by_pair),
        }
        if arm != "direct_32b":
            grounded_abc[arm] = {
                "ledger_summary": (l3_ledger.get("conditions") or {}).get(arm),
                "first_try_grounded": _audit_script_grounded_abc(ft),
                "delivered_grounded": _audit_script_grounded_abc(dl),
            }

    c_journal = _read_jsonl(os.path.join(pdir, "cond_C_gated", "call_journal.jsonl"))
    b_journal = _read_jsonl(os.path.join(pdir, "cond_B_visible_only", "call_journal.jsonl"))
    c_ok = [r for r in c_journal if r.get("status") == "ok"]
    b_ok = [r for r in b_journal if r.get("status") == "ok"]
    fail_hist = collections.Counter()
    for r in c_ok:
        for fl in (r.get("fails") or []):
            fail_hist[fl] += 1

    report = {
        "audit_version": "v0.5.0-heldout-audit-1.0",
        "experiment_type": run_config.get("experiment_type"),
        "stats_mode": run_config.get("stats_mode"),
        "engine_version": run_config.get("engine_version"),
        "engine_sha256": run_config.get("engine_sha256"),
        "layer2_summary": l2_sum,
        "direct_32b_summary": dm_sum,
        "layer3_abc_token_totals": full_ledger.get("layer3_abc_token_totals"),
        "uniform_4arm_comparison": uniform_4arm,
        "script_grounded_abc_comparison": grounded_abc,
        "cond_c_call_stats": {
            "c_ok_calls": len(c_ok), "b_ok_calls": len(b_ok),
            "extra_calls_c_minus_b": len(c_ok) - len(b_ok),
            "all_attempt_fail_histogram": dict(fail_hist),
        },
        "total_wall_s": full_ledger.get("total_wall_s"),
    }
    out_path = os.path.join(pdir, "v050_audit_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"V050_AUDIT_DONE report={out_path}", flush=True)


if __name__ == "__main__":
    main()
