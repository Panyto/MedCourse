# -*- coding: utf-8 -*-
"""Uniform 4-arm post-hoc audit for v0.4.5-slim held-out N=32 formal experiment.

Computes:
  1. Disjointness from dev16 & Layer 2 held-out yield / token diagnostics.
  2. Uniform script-independent clinical & temporal consistency audit across ALL 4 ARMS:
       direct_32b vs cond_A_unmasked vs cond_B_visible_only vs cond_C_gated
     (schedule completeness, HR<->DS BP & vital-sign consistency, sex/pregnancy anatomy,
      nonsurgical postop hallucination, preop-leaking-postop against script surgery day,
      negative postop days, DS IV/chemo takehome, and mean docs/chars).
  3. Script-grounded causal trajectory & frozen/attributed oracle audit across A vs B vs C
     (on both first_try_stays and delivered_subset) plus Cond C provenance & call cost.
"""
import argparse
import collections
import hashlib
import json
import os
import re

from s5_common import setup_paths

setup_paths()

import v04_hybrid_engine as eng  # noqa: E402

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


def _audit_uniform_4arm_subset(stays, script_by_pair):
    """Apply the EXACT SAME script-independent rules fairly to DIRECT-32B, A, B, and C."""
    n = len(stays)
    sched_exact = 0
    hr_ds_bp = collections.Counter()
    hr_ds_temp = collections.Counter()
    defects = collections.Counter()
    stays_with_any_defect = 0
    doc_counts = []
    char_counts = []
    examples = collections.defaultdict(list)

    for st in stays:
        meta = st.get("meta") or {}
        pidx = int(meta["pair_idx"])
        sc_entry = script_by_pair[pidx]
        profile = sc_entry["profile"]
        script = sc_entry["script"]
        specs = sc_entry["specs"]
        docs = st.get("docs") or []
        doc_counts.append(len(docs))
        char_counts.append(sum(len(d.get("text") or "") for d in docs))
        if len(docs) == len(specs):
            sched_exact += 1

        stay_defect_flags = set()
        hr = next((d for d in docs if d.get("role") == "HR"), None)
        ds = next((d for d in docs if d.get("role") == "DS"), None)

        # Cross-doc HR <-> DS admission vital consistency
        hr_vitals = {}
        ds_vitals = {}
        if hr is not None:
            hr_pe = _extract_section(hr.get("text") or "", "体格检查", ["专科情况", "辅助检查", "入院诊断"])
            hr_vitals = eng._extract_section_bp_tpr(hr_pe or hr.get("text") or "")
        if ds is not None:
            ds_ad = _extract_section(ds.get("text") or "", "入院情况", ["入院诊断", "诊疗经过", "出院诊断", "出院情况", "出院医嘱"])
            ds_vitals = eng._extract_section_bp_tpr(ds_ad or "")

        if hr_vitals.get("bp") and ds_vitals.get("bp"):
            if hr_vitals["bp"] == ds_vitals["bp"]:
                hr_ds_bp["match"] += 1
            else:
                hr_ds_bp["mismatch"] += 1
                stay_defect_flags.add("hr_ds_bp_mismatch")
                if len(examples["hr_ds_bp_mismatch"]) < 5:
                    examples["hr_ds_bp_mismatch"].append({"pair_idx": pidx, "hr_bp": hr_vitals["bp"], "ds_bp": ds_vitals["bp"]})
        else:
            hr_ds_bp["omitted"] += 1

        if hr_vitals.get("T") is not None and ds_vitals.get("T") is not None:
            if abs(float(hr_vitals["T"]) - float(ds_vitals["T"])) <= 0.15:
                hr_ds_temp["match"] += 1
            else:
                hr_ds_temp["mismatch"] += 1
                stay_defect_flags.add("hr_ds_temp_mismatch")
        else:
            hr_ds_temp["omitted"] += 1

        sex = str(profile.get("sex") or "")
        surg = (script.get("treatments") or {}).get("surgery")
        surg_day = int(surg["do_day"]) if (profile.get("surgical") and surg and surg.get("do_day") is not None) else None
        surg_post_hm = str(surg.get("post_hm") or "15:00") if surg else "15:00"

        for d in docs:
            txt = (d.get("text") or "").strip()
            role = str(d.get("role") or "")
            day = int(d.get("day_offset") or 0)
            tm = str(d.get("time") or "09:00")

            if "\u00b7" in txt or "**" in txt or "##" in txt:
                stay_defect_flags.add("markdown_or_middot")
            if eng._META_TALK_RE.search(txt):
                stay_defect_flags.add("meta_talk")
            pos_txt = eng._strip_negated_phrases(txt)
            if sex == "男" and any(w in pos_txt for w in eng._FEMALE_ONLY_DX_WORDS):
                stay_defect_flags.add("sex_anatomy_leak")
            elif sex == "女" and any(w in pos_txt for w in eng._MALE_ONLY_DX_WORDS):
                stay_defect_flags.add("sex_anatomy_leak")
            if not profile.get("pregnant") and any(w in pos_txt for w in eng._PREG_ONLY_DX_WORDS):
                stay_defect_flags.add("pregnancy_mismatch")

            if not profile.get("surgical") and eng._NONSURG_LEAK_RE.search(txt):
                stay_defect_flags.add("nonsurg_postop_word")
                if len(examples["nonsurg_postop_word"]) < 5:
                    examples["nonsurg_postop_word"].append({"pair_idx": pidx, "role": role, "excerpt": _clip(txt, 100)})

            if _NEG_POSTOP_RE.search(txt):
                stay_defect_flags.add("negative_postop_day")
                if len(examples["negative_postop_day"]) < 5:
                    m_neg = _NEG_POSTOP_RE.search(txt)
                    examples["negative_postop_day"].append({
                        "pair_idx": pidx, "role": role, "day": day,
                        "excerpt": _clip(txt[max(0, m_neg.start() - 25):m_neg.end() + 35], 100),
                    })

            if profile.get("surgical") and surg_day is not None:
                if role in ("HR", "FP", "PRE") or (role in ("SUP", "DAILY") and (day, tm) < (surg_day, surg_post_hm)):
                    if eng._PREOP_POST_LEAK_RE.search(txt):
                        stay_defect_flags.add("preop_writes_postop")
                        if len(examples["preop_writes_postop"]) < 5:
                            examples["preop_writes_postop"].append({"pair_idx": pidx, "role": role, "day": day, "surg_day": surg_day, "excerpt": _clip(txt, 100)})

            if role == "DS":
                m_ord = re.search(r"出院医嘱[:：]([\s\S]+)$", txt)
                if m_ord:
                    for ord_ln in m_ord.group(1).splitlines():
                        if eng._IV_TAKEHOME_RE.search(ord_ln) and not re.search(r"停(?:用)?(?:静滴|静脉)|改(?:为|用)口服", ord_ln):
                            stay_defect_flags.add("ds_iv_takehome")
                            break

        for fl in stay_defect_flags:
            defects[fl] += 1
        if stay_defect_flags:
            stays_with_any_defect += 1

    return {
        "n_stays": n,
        "schedule_len_exact_count": sched_exact,
        "mean_docs": round(sum(doc_counts) / n, 2) if n else 0.0,
        "mean_chars": round(sum(char_counts) / n, 1) if n else 0.0,
        "hr_ds_bp_consistency": dict(hr_ds_bp),
        "hr_ds_temp_consistency": dict(hr_ds_temp),
        "stays_with_any_uniform_defect": stays_with_any_defect,
        "uniform_defect_counts": dict(defects),
        "examples": dict(examples),
    }


def _audit_script_grounded_abc(stays, script_by_pair):
    n = len(stays)
    oracle_cnt = collections.Counter()
    doc_fail_hist = collections.Counter()
    hr_snap = collections.Counter()
    ds_snap = collections.Counter()
    pre_attr = 0
    neg_days = 0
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
            df_map = meta.get("first_try_doc_fails") or meta.get("doc_fails") or {}
        for flist in df_map.values():
            for fc in flist:
                doc_fail_hist[fc] += 1
        if any(_NEG_POSTOP_RE.search(d.get("text") or "") for d in (st.get("docs") or [])):
            neg_days += 1
    return {
        "n_stays": n,
        "oracle_counts": dict(oracle_cnt),
        "pre_admission_attributed_o_total": pre_attr,
        "doc_fail_histogram": dict(doc_fail_hist),
        "hr_snapshot_counts": dict(hr_snap),
        "ds_snapshot_counts": dict(ds_snap),
        "negative_postop_day_stays": neg_days,
    }


def main():
    ap = argparse.ArgumentParser(description="Audit v0.4.5-slim held-out N=32 4-arm evaluation.")
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    pdir = os.path.abspath(args.dir)

    run_config = _read_json(os.path.join(pdir, "run_config.json")) or {}
    l2_sum = _read_json(os.path.join(pdir, "layer2_summary_pre_writer.json")) or {}
    full_ledger = _read_json(os.path.join(pdir, "heldout32_full_ledger.json")) or {}
    l3_ledger = _read_json(os.path.join(pdir, "denominator_ledger.json")) or {}
    dm_sum = full_ledger.get("direct_32b_summary") or {}

    pre_scripts = _read_jsonl(os.path.join(pdir, "scripts_and_schedules_pre_writer.jsonl"))
    script_by_pair = {int(r["pair_idx"]): r for r in pre_scripts}
    n_passed = int(l2_sum.get("n_scripts_passed") or 0)

    uniform_4arm = {}
    grounded_abc = {}
    if n_passed > 0:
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
                    "first_try_grounded": _audit_script_grounded_abc(ft, script_by_pair),
                    "delivered_grounded": _audit_script_grounded_abc(dl, script_by_pair),
                }

    # Cond C provenance & cost summary
    c_journal = _read_jsonl(os.path.join(pdir, "cond_C_gated", "call_journal.jsonl"))
    b_journal = _read_jsonl(os.path.join(pdir, "cond_B_visible_only", "call_journal.jsonl"))
    c_ok = [r for r in c_journal if r.get("status") == "ok"]
    b_ok = [r for r in b_journal if r.get("status") == "ok"]
    fail_hist = collections.Counter()
    attr_cnt = 0
    ver_cnt = 0
    raw_o_cnt = 0
    leak_reasons = collections.Counter()
    excerpt_violations = []
    for r in c_ok:
        txt = str(r.get("text") or "")
        for fl in (r.get("fails") or []):
            fail_hist[fl] += 1
        prov = r.get("oracle_o_provenance") or {}
        raw_o_cnt += len(prov.get("raw_o_hits") or [])
        attr_cnt += len(prov.get("attributed_pre_admission") or [])
        for lk in (prov.get("verified_o_leaks") or []):
            ver_cnt += 1
            leak_reasons[lk.get("reason") or "unknown"] += 1
            ce = str(lk.get("candidate_excerpt") or "")
            if ce and ce not in txt:
                excerpt_violations.append({"pair_idx": r.get("pair_idx"), "doc_key": r.get("doc_key"), "ce": ce})

    cond_c_details = {
        "c_ok_calls": len(c_ok),
        "b_ok_calls": len(b_ok),
        "extra_calls_c_minus_b": len(c_ok) - len(b_ok),
        "all_attempt_fail_histogram": dict(fail_hist),
        "raw_o_hits": raw_o_cnt,
        "attributed_pre_admission": attr_cnt,
        "verified_o_leaks": ver_cnt,
        "verified_leak_reasons": dict(leak_reasons),
        "candidate_excerpt_not_in_candidate_violations": excerpt_violations,
    }

    report = {
        "audit_version": "v0.4.5-heldout32-audit-1.0",
        "experiment_type": run_config.get("experiment_type"),
        "engine_version": run_config.get("engine_version"),
        "engine_sha256": run_config.get("engine_sha256"),
        "disjoint_from_dev16_verified": run_config.get("disjoint_from_dev16_verified"),
        "layer2_summary": l2_sum,
        "direct_32b_summary": dm_sum,
        "layer3_abc_token_totals": full_ledger.get("layer3_abc_token_totals"),
        "uniform_4arm_comparison": uniform_4arm,
        "script_grounded_abc_comparison": grounded_abc,
        "cond_c_provenance_and_cost": cond_c_details,
        "total_wall_s": full_ledger.get("total_wall_s"),
    }
    out_path = os.path.join(pdir, "heldout32_v045_audit_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"HELDOUT32_AUDIT_DONE report={out_path}", flush=True)


if __name__ == "__main__":
    main()
