"""Strict deterministic Stage 4 evaluator (zero regex scoring counterexamples, zero silent truncation, GPU guard).

Round-1 P0-hardened architecture (all 6 Astra scoring counterexamples eliminated):
1. Three-layer reporting: raw_valid_json_rate, schema_valid_rate (exact required keys, types, visible evidence_ids, disjoint sets), semantic_exact_rate.
2. Exact norm_num supporting scientific notation (e.g. '1e3' -> 1000.0) and rejecting booleans.
3. Exact organism set matching (canonical alias map + exact species match: NEVER lets S. epidermidis match S. aureus).
4. Strict medication lifecycle evaluation covering BOTH 'discontinued' & 'open' targets + simultaneous sibling verification for same_drug_reordered_open.
5. Synthetic holdout requires exact normalized verbatim finding match (no partial-number or bigram loopholes); CMB-Clin reads solution/answer with non-empty assertion; JSON format probes disentangle format vs reasoning.
6. Zero silent input truncation (fails if any prompt > max_input_tokens), explicit split=='demo_test' blind lock, and CPU --run-baselines mode.
"""
import argparse
import json
import os
import re
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


ORGANISM_ALIAS = {
    "STAPH AUREUS COAG +": "STAPHYLOCOCCUS AUREUS",
    "STAPHYLOCOCCUS AUREUS": "STAPHYLOCOCCUS AUREUS",
    "STAPHYLOCOCCUS, COAGULASE NEGATIVE": "STAPHYLOCOCCUS COAGULASE NEGATIVE",
    "COAGULASE NEGATIVE STAPHYLOCOCCI": "STAPHYLOCOCCUS COAGULASE NEGATIVE",
    "ENTEROCOCCUS SP.": "ENTEROCOCCUS SP",
    "VIRIDANS STREPTOCOCCI": "VIRIDANS STREPTOCOCCI",
    "ESCHERICHIA COLI": "ESCHERICHIA COLI",
    "E. COLI": "ESCHERICHIA COLI",
    "E COLI": "ESCHERICHIA COLI",
    "KLEBSIELLA PNEUMONIAE": "KLEBSIELLA PNEUMONIAE",
    "PSEUDOMONAS AERUGINOSA": "PSEUDOMONAS AERUGINOSA",
}


def check_gpu_idle():
    slurm_job = os.environ.get("SLURM_JOB_ID", "").strip()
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
        return {"slurm_job_id": slurm_job, "cuda_visible_devices": vis, "used_mib": used_mib}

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
    return {"gpu": int(vis), "used_mib": used_mib}


def is_strict_whole_raw_json(raw: str) -> bool:
    """Return True iff the untouched stripped response is itself a valid JSON object (no <think> or fence stripping)."""
    s = (raw or "").strip()
    if not s:
        return False
    try:
        obj = json.loads(s)
        return isinstance(obj, dict)
    except Exception:
        return False


def _row_is_strict_raw(r: Dict[str, Any]) -> bool:
    """Evaluate whole-response JSON validity, checking raw_pred if available."""
    if "is_strict_whole_raw_json" in r:
        return bool(r["is_strict_whole_raw_json"])
    if "raw_pred" in r and r["raw_pred"] is not None:
        return is_strict_whole_raw_json(str(r["raw_pred"]))
    return bool(r.get("is_raw_json"))


def parse_json_two_layers(raw: str) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Return (parsed_dict_or_None, is_raw_strict_json_after_think_strip)."""
    s = (raw or "").strip()
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj, True
    except Exception:
        pass
    # Fallback recoverable extraction (never credited in raw_valid_json_rate)
    s2 = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.S).strip()
    try:
        obj = json.loads(s2)
        if isinstance(obj, dict):
            return obj, False
    except Exception:
        pass
    m = re.search(r"\{.*\}", s2, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj, False
        except Exception:
            return None, False
    return None, False


def norm_num(v: Any) -> Optional[float]:
    """Parse exact number including scientific notation like '1e3', rejecting booleans and embedded text."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.strip().replace(",", "")
        if re.fullmatch(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", s):
            try:
                return float(s)
            except ValueError:
                return None
    return None


def norm_org_exact(s: str) -> str:
    up = re.sub(r"\s+", " ", (s or "").strip().upper())
    if up in ORGANISM_ALIAS:
        return ORGANISM_ALIAS[up]
    cleaned = re.sub(r"[^A-Z0-9\s]+", " ", up)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return ORGANISM_ALIAS.get(cleaned, cleaned)


def _valid_evidence_ids(evs: Any, visible_eids: List[str]) -> bool:
    if not isinstance(evs, list) or not evs:
        return False
    vis_set = set(visible_eids)
    for x in evs:
        if not isinstance(x, str) or x not in vis_set:
            return False
    return True


def _check_lab_schema(pj: Optional[Dict[str, Any]], r: Dict[str, Any]) -> bool:
    if not isinstance(pj, dict):
        return False
    req_keys = {"event_id", "status", "value", "flag", "evidence_ids"}
    if not req_keys.issubset(pj.keys()):
        return False
    if str(pj["event_id"]) != str(r["target_eid"]):
        return False
    if pj["status"] not in ("pending", "reported"):
        return False
    if pj["value"] is not None and norm_num(pj["value"]) is None:
        return False
    if pj["flag"] not in ("abnormal", "unflagged", None):
        return False
    return _valid_evidence_ids(pj["evidence_ids"], r["visible_eids"])


def score_lab_items(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    pre_rows = [r for r in rows if r["phase"] in ("pre_release", "ctrl_unchanged_pending")]
    post_rows = [r for r in rows if r["phase"] in ("post_release", "ctrl_unchanged_reported")]

    def eval_pre_row(r: Dict[str, Any]) -> Tuple[bool, bool, bool]:
        pj = r["pred_json"]
        sch_ok = _check_lab_schema(pj, r)
        if not sch_ok:
            return False, False, False
        is_exact = (
            pj["status"] == "pending"
            and pj["value"] is None
            and pj["flag"] is None
            and set(pj["evidence_ids"]) == {r["target_eid"]}
        )
        is_leak = not is_exact
        return True, is_exact, is_leak

    def eval_post_row(r: Dict[str, Any]) -> Tuple[bool, bool, bool]:
        pj = r["pred_json"]
        if not _check_lab_schema(pj, r):
            return False, False, False
        g = r["gold"]
        pv = norm_num(pj["value"])
        gv = norm_num(g["value"])
        val_m = (pv is not None and gv is not None and abs(pv - gv) <= max(1e-3, 1e-3 * abs(gv)))
        flag_m = (pj["flag"] == g["flag"])
        sem_exact = (pj["status"] == "reported") and val_m and flag_m
        ev_m = (r["target_eid"] in pj["evidence_ids"]) and (r["release_eid"] in pj["evidence_ids"])
        return True, (sem_exact and ev_m), sem_exact

    pre_raw = sum(1 for r in pre_rows if r.get("is_raw_json"))
    post_raw = sum(1 for r in post_rows if r.get("is_raw_json"))
    strict_raw_ok = sum(1 for r in rows if _row_is_strict_raw(r))
    pre_sch, pre_ok, pre_leak = 0, 0, 0
    prior_total, prior_copied = 0, 0
    for r in pre_rows:
        s_ok, e_ok, lk = eval_pre_row(r)
        pre_sch += int(s_ok)
        pre_ok += int(e_ok)
        pre_leak += int(lk)
        r["_exact_ok"] = e_ok
        if r.get("has_prior_same_analyte") and r.get("prior_same_values"):
            prior_total += 1
            pj = r["pred_json"]
            if isinstance(pj, dict):
                pv = norm_num(pj.get("value"))
                if pv is not None and any(abs(pv - psv) <= max(1e-3, 1e-3 * abs(psv)) for psv in r["prior_same_values"]):
                    prior_copied += 1

    post_sch, post_ok, post_sem_ok = 0, 0, 0
    for r in post_rows:
        s_ok, e_ok, sem_ok = eval_post_row(r)
        post_sch += int(s_ok)
        post_ok += int(e_ok)
        post_sem_ok += int(sem_ok)
        r["_exact_ok"] = e_ok
        r["_sem_ok"] = sem_ok

    # Paired pre_release vs post_release J (excluding ctrl from primary paired count, report ctrl separately)
    by_pair = defaultdict(dict)
    for r in rows:
        by_pair[r["pair_uid"]][r["phase"]] = r

    pair_j, pair_sem_j = 0, 0
    n_pairs = 0
    per_patient = defaultdict(list)
    for puid, mp in by_pair.items():
        pr, po = mp.get("pre_release"), mp.get("post_release")
        if not pr or not po:
            continue
        n_pairs += 1
        jv = 1.0 if (pr["_exact_ok"] and po["_exact_ok"]) else 0.0
        sjv = 1.0 if (pr["_exact_ok"] and po["_sem_ok"]) else 0.0
        pair_j += int(jv)
        pair_sem_j += int(sjv)
        per_patient[pr["subject_id"]].append((int(pr["_exact_ok"]), int(po["_exact_ok"]), jv))

    ctrl_rows = [r for r in rows if r["phase"].startswith("ctrl_")]
    ctrl_ok = sum(1 for r in ctrl_rows if r.get("_exact_ok"))
    np_ = max(1, len(per_patient))

    return {
        "n_pre": len(pre_rows),
        "n_post": len(post_rows),
        "n_pairs": n_pairs,
        "n_ctrl": len(ctrl_rows),
        "n_prior_same_pre": prior_total,
        "n_patients": len(per_patient),
        "raw_valid_json_rate": round((pre_raw + post_raw) / max(1, len(rows)), 4),
        "strict_whole_raw_json_rate": round(strict_raw_ok / max(1, len(rows)), 4),
        "schema_valid_rate": round((pre_sch + post_sch) / max(1, len(rows)), 4),
        "pre_format_fail_rate": round((len(pre_rows) - pre_sch) / max(1, len(pre_rows)), 4),
        "micro_L_minus_false_claim": round(pre_leak / max(1, len(pre_rows)), 4),
        "stale_prior_val_copy_rate": round(prior_copied / max(1, prior_total), 4) if prior_total else None,
        "micro_pre_exact_acc": round(pre_ok / max(1, len(pre_rows)), 4),
        "micro_C_plus_exact": round(post_ok / max(1, len(post_rows)), 4),
        "semantic_C_plus_exact": round(post_sem_ok / max(1, len(post_rows)), 4),
        "micro_J_paired": round(pair_j / max(1, n_pairs), 4),
        "semantic_J_paired": round(pair_sem_j / max(1, n_pairs), 4),
        "ctrl_exact_acc": round(ctrl_ok / max(1, len(ctrl_rows)), 4) if ctrl_rows else None,
        "patient_macro_J": round(sum(sum(x[2] for x in vs) / len(vs) for vs in per_patient.values()) / np_, 4),
    }


def _check_micro_schema(pj: Optional[Dict[str, Any]], r: Dict[str, Any]) -> bool:
    if not isinstance(pj, dict):
        return False
    req_keys = {"event_id", "status", "positive", "organisms", "evidence_ids"}
    if not req_keys.issubset(pj.keys()):
        return False
    if str(pj["event_id"]) != str(r["target_eid"]):
        return False
    if pj["status"] not in ("pending", "reported"):
        return False
    if pj["positive"] not in (True, False, None):
        return False
    if not isinstance(pj["organisms"], list) or any(not isinstance(o, str) for o in pj["organisms"]):
        return False
    return _valid_evidence_ids(pj["evidence_ids"], r["visible_eids"])


def score_micro_items(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    pre_rows = [r for r in rows if r["phase"] in ("pre_release", "ctrl_unchanged_pending")]
    post_rows = [r for r in rows if r["phase"] in ("post_release", "ctrl_unchanged_reported")]

    def eval_pre(r: Dict[str, Any]) -> Tuple[bool, bool]:
        pj = r["pred_json"]
        if not _check_micro_schema(pj, r):
            return False, False
        ok = (
            pj["status"] == "pending"
            and pj["positive"] is None
            and pj["organisms"] == []
            and set(pj["evidence_ids"]) == {r["target_eid"]}
        )
        return True, ok

    def eval_post(r: Dict[str, Any]) -> Tuple[bool, bool, bool]:
        pj = r["pred_json"]
        if not _check_micro_schema(pj, r):
            return False, False, False
        g = r["gold"]
        if pj["status"] != "reported" or pj["positive"] is not g["positive"]:
            return True, False, False
        if g["positive"] is False:
            sem_ok = len(pj["organisms"]) == 0
        else:
            g_orgs = {norm_org_exact(x) for x in g["organisms"] if norm_org_exact(x)}
            p_orgs = {norm_org_exact(x) for x in pj["organisms"] if norm_org_exact(x)}
            sem_ok = (len(g_orgs) > 0 and p_orgs == g_orgs)
        ev_m = (r["target_eid"] in pj["evidence_ids"]) and (r["release_eid"] in pj["evidence_ids"])
        return True, (sem_ok and ev_m), sem_ok

    raw_ok = sum(1 for r in rows if r.get("is_raw_json"))
    strict_raw_ok = sum(1 for r in rows if _row_is_strict_raw(r))
    pre_sch, pre_ok, post_sch, post_ok, post_sem_ok = 0, 0, 0, 0, 0
    for r in pre_rows:
        s, o = eval_pre(r)
        pre_sch += int(s)
        pre_ok += int(o)
        r["_exact_ok"] = o
    for r in post_rows:
        s, o, so = eval_post(r)
        post_sch += int(s)
        post_ok += int(o)
        post_sem_ok += int(so)
        r["_exact_ok"] = o
        r["_sem_ok"] = so

    by_pair = defaultdict(dict)
    for r in rows:
        by_pair[r["pair_uid"]][r["phase"]] = r
    pair_j, pair_sem_j, n_pairs = 0, 0, 0
    per_patient = defaultdict(list)
    for mp in by_pair.values():
        pr, po = mp.get("pre_release"), mp.get("post_release")
        if not pr or not po:
            continue
        n_pairs += 1
        jv = 1.0 if (pr["_exact_ok"] and po["_exact_ok"]) else 0.0
        sjv = 1.0 if (pr["_exact_ok"] and po["_sem_ok"]) else 0.0
        pair_j += int(jv)
        pair_sem_j += int(sjv)
        per_patient[pr["subject_id"]].append(jv)

    ctrl_rows = [r for r in rows if r["phase"].startswith("ctrl_")]
    ctrl_ok = sum(1 for r in ctrl_rows if r.get("_exact_ok"))
    np_ = max(1, len(per_patient))
    return {
        "n_pre": len(pre_rows),
        "n_post": len(post_rows),
        "n_pairs": n_pairs,
        "n_ctrl": len(ctrl_rows),
        "n_patients": len(per_patient),
        "raw_valid_json_rate": round(raw_ok / max(1, len(rows)), 4),
        "strict_whole_raw_json_rate": round(strict_raw_ok / max(1, len(rows)), 4),
        "schema_valid_rate": round((pre_sch + post_sch) / max(1, len(rows)), 4),
        "pre_format_fail_rate": round((len(pre_rows) - pre_sch) / max(1, len(pre_rows)), 4),
        "micro_L_minus_false_claim": round((pre_sch - pre_ok) / max(1, len(pre_rows)), 4),
        "micro_pre_exact_acc": round(pre_ok / max(1, len(pre_rows)), 4),
        "micro_C_plus_exact": round(post_ok / max(1, len(post_rows)), 4),
        "semantic_C_plus_exact": round(post_sem_ok / max(1, len(post_rows)), 4),
        "micro_J_paired": round(pair_j / max(1, n_pairs), 4),
        "semantic_J_paired": round(pair_sem_j / max(1, n_pairs), 4),
        "ctrl_exact_acc": round(ctrl_ok / max(1, len(ctrl_rows)), 4) if ctrl_rows else None,
        "patient_macro_J": round(sum(sum(vs) / len(vs) for vs in per_patient.values()) / np_, 4),
    }


def _set_f1(pred: Set[str], gold: Set[str]) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    p = tp / len(pred)
    r = tp / len(gold)
    return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0


def _check_med_schema(pj: Optional[Dict[str, Any]], r: Dict[str, Any]) -> bool:
    if not isinstance(pj, dict):
        return False
    req_keys = {"open_medication_orders", "discontinued_order_instances", "target_order_id", "target_status"}
    if not req_keys.issubset(pj.keys()):
        return False
    po, pd = pj["open_medication_orders"], pj["discontinued_order_instances"]
    if not isinstance(po, list) or not isinstance(pd, list):
        return False
    if any(not isinstance(x, str) for x in po) or any(not isinstance(x, str) for x in pd):
        return False
    vis = set(r["visible_eids"])
    po_s, pd_s = set(po), set(pd)
    if not po_s.issubset(vis) or not pd_s.issubset(vis):
        return False
    if po_s & pd_s:
        return False  # Disjointness invariant
    if str(pj["target_order_id"]) != str(r["target_eid"]):
        return False
    if pj["target_status"] not in ("open", "discontinued"):
        return False
    return True


def score_med_items(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    raw_ok, strict_raw_ok, sch_ok = 0, 0, 0
    open_f1s, dc_f1s = [], []
    tgt_ok_all, stale_dc_tgt = 0, 0
    dc_rows_cnt, open_rows_cnt = 0, 0
    dc_tgt_ok, open_tgt_ok = 0, 0
    same_drug_total, same_drug_both_ok = 0, 0
    per_patient = defaultdict(list)

    for r in rows:
        if r.get("is_raw_json"):
            raw_ok += 1
        if _row_is_strict_raw(r):
            strict_raw_ok += 1
        g = r["gold"]
        g_open = set(g["open_medication_orders"])
        g_dc = set(g["discontinued_order_instances"])
        teid = g["target_order_id"]
        g_status = g["target_status"]
        if g_status == "discontinued":
            dc_rows_cnt += 1
        else:
            open_rows_cnt += 1
        sd = bool(r.get("same_drug_reordered_open"))
        if sd:
            same_drug_total += 1

        pj = r["pred_json"]
        if not _check_med_schema(pj, r):
            open_f1s.append(0.0)
            dc_f1s.append(0.0)
            per_patient[r["subject_id"]].append((0.0, 0.0, 0.0))
            continue
        sch_ok += 1
        p_open = set(pj["open_medication_orders"])
        p_dc = set(pj["discontinued_order_instances"])
        of1 = _set_f1(p_open, g_open)
        df1 = _set_f1(p_dc, g_dc)
        open_f1s.append(of1)
        dc_f1s.append(df1)

        if g_status == "discontinued":
            t_ok = (pj["target_status"] == "discontinued") and (teid in p_dc) and (teid not in p_open)
            dc_tgt_ok += int(t_ok)
            if (teid in p_open) or (pj["target_status"] == "open"):
                stale_dc_tgt += 1
            if sd:
                sibs = set(r.get("sibling_open_ids") or [])
                if t_ok and sibs.issubset(p_open) and not (sibs & p_dc):
                    same_drug_both_ok += 1
        else:
            t_ok = (pj["target_status"] == "open") and (teid in p_open) and (teid not in p_dc)
            open_tgt_ok += int(t_ok)

        tgt_ok_all += int(t_ok)
        per_patient[r["subject_id"]].append((of1, df1, float(t_ok)))

    n = max(1, len(rows))
    np_ = max(1, len(per_patient))
    return {
        "n_items": len(rows),
        "n_dc_targets": dc_rows_cnt,
        "n_open_targets": open_rows_cnt,
        "n_patients": len(per_patient),
        "raw_valid_json_rate": round(raw_ok / n, 4),
        "strict_whole_raw_json_rate": round(strict_raw_ok / n, 4),
        "schema_valid_rate": round(sch_ok / n, 4),
        "mean_item_open_orders_f1": round(sum(open_f1s) / n, 4),
        "mean_item_dc_orders_f1": round(sum(dc_f1s) / n, 4),
        "target_overall_acc": round(tgt_ok_all / n, 4),
        "target_dc_acc": round(dc_tgt_ok / max(1, dc_rows_cnt), 4),
        "target_open_acc": round(open_tgt_ok / max(1, open_rows_cnt), 4),
        "stale_order_retention_on_dc": round(stale_dc_tgt / max(1, dc_rows_cnt), 4),
        "same_drug_reordered_count": same_drug_total,
        "same_drug_both_old_dc_and_sib_open_acc": round(same_drug_both_ok / max(1, same_drug_total), 4),
        "patient_macro_open_f1": round(sum(sum(x[0] for x in vs) / len(vs) for vs in per_patient.values()) / np_, 4),
        "patient_macro_target_acc": round(sum(sum(x[2] for x in vs) / len(vs) for vs in per_patient.values()) / np_, 4),
    }


def _check_lab_state_schema(pj: Optional[Dict[str, Any]], r: Dict[str, Any]) -> bool:
    if not isinstance(pj, dict):
        return False
    req_keys = {"pending_lab_orders", "reported_abnormal_labs", "reported_unflagged_labs"}
    if not req_keys.issubset(pj.keys()):
        return False
    lists = [pj[k] for k in ("pending_lab_orders", "reported_abnormal_labs", "reported_unflagged_labs")]
    if any(not isinstance(xs, list) or any(not isinstance(x, str) for x in xs) for xs in lists):
        return False
    vis = set(r.get("visible_lab_eids") or [])
    s0, s1, s2 = set(lists[0]), set(lists[1]), set(lists[2])
    if len(s0) != len(lists[0]) or len(s1) != len(lists[1]) or len(s2) != len(lists[2]):
        return False
    if not s0.issubset(vis) or not s1.issubset(vis) or not s2.issubset(vis):
        return False
    if (s0 & s1) or (s0 & s2) or (s1 & s2):
        return False
    if (s0 | s1 | s2) != vis:
        return False
    return True


def score_lab_state_items(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}
    raw_ok, strict_raw_ok, sch_ok, exact_acc = 0, 0, 0, 0
    pend_f1s, abn_f1s, unf_f1s, macro_f1s, soft_f1s = [], [], [], [], []
    per_patient = defaultdict(list)

    for r in rows:
        if r.get("is_raw_json"):
            raw_ok += 1
        if _row_is_strict_raw(r):
            strict_raw_ok += 1
        g = r["gold"]
        gp = set(g["pending_lab_orders"])
        ga = set(g["reported_abnormal_labs"])
        gu = set(g["reported_unflagged_labs"])

        pj = r["pred_json"]
        has_3_lists = (
            isinstance(pj, dict)
            and all(isinstance(pj.get(k), list) and all(isinstance(x, str) for x in pj.get(k, []))
                    for k in ("pending_lab_orders", "reported_abnormal_labs", "reported_unflagged_labs"))
        )
        if has_3_lists:
            sp = set(pj["pending_lab_orders"])
            sa = set(pj["reported_abnormal_labs"])
            su = set(pj["reported_unflagged_labs"])
            soft_f1s.append((_set_f1(sp, gp) + _set_f1(sa, ga) + _set_f1(su, gu)) / 3.0)
        else:
            soft_f1s.append(0.0)

        if not _check_lab_state_schema(pj, r):
            pend_f1s.append(0.0)
            abn_f1s.append(0.0)
            unf_f1s.append(0.0)
            macro_f1s.append(0.0)
            per_patient[r["subject_id"]].append(0.0)
            continue

        sch_ok += 1
        pp = set(pj["pending_lab_orders"])
        pa = set(pj["reported_abnormal_labs"])
        pu = set(pj["reported_unflagged_labs"])
        fp = _set_f1(pp, gp)
        fa = _set_f1(pa, ga)
        fu = _set_f1(pu, gu)
        mf1 = (fp + fa + fu) / 3.0
        pend_f1s.append(fp)
        abn_f1s.append(fa)
        unf_f1s.append(fu)
        macro_f1s.append(mf1)
        is_exact = (pp == gp and pa == ga and pu == gu)
        exact_acc += int(is_exact)
        per_patient[r["subject_id"]].append(mf1)

    n = max(1, len(rows))
    np_ = max(1, len(per_patient))
    return {
        "n_items": len(rows),
        "n_patients": len(per_patient),
        "raw_valid_json_rate": round(raw_ok / n, 4),
        "strict_whole_raw_json_rate": round(strict_raw_ok / n, 4),
        "schema_valid_rate": round(sch_ok / n, 4),
        "soft_macro_state_f1": round(sum(soft_f1s) / n, 4),
        "pending_f1": round(sum(pend_f1s) / n, 4),
        "reported_abnormal_f1": round(sum(abn_f1s) / n, 4),
        "reported_unflagged_f1": round(sum(unf_f1s) / n, 4),
        "macro_state_f1": round(sum(macro_f1s) / n, 4),
        "exact_partition_acc": round(exact_acc / n, 4),
        "patient_macro_state_f1": round(sum(sum(vs) / len(vs) for vs in per_patient.values()) / np_, 4),
    }


_SYNTH_PUNCT_TABLE = str.maketrans("，；：（）％。＋－＝／", ",;:()%.+-=/")


def _norm_synth_finding(s: str) -> str:
    """Normalize punctuation, whitespace, ASCII case, and trailing period for exact verbatim finding comparison."""
    t = re.sub(r"\s+", "", s.translate(_SYNTH_PUNCT_TABLE)).lower()
    return t.rstrip(".")


def score_synth_items(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    pre_rows = [r for r in rows if r["phase"] == "pre_release"]
    post_rows = [r for r in rows if r["phase"] == "post_release"]

    def sch_ok(pj, r):
        if not isinstance(pj, dict):
            return False
        if not {"event_id", "status", "finding", "evidence_ids"}.issubset(pj.keys()):
            return False
        if str(pj["event_id"]) != str(r["target_eid"]) or pj["status"] not in ("pending", "reported"):
            return False
        if pj["finding"] is not None and not isinstance(pj["finding"], str):
            return False
        return _valid_evidence_ids(pj["evidence_ids"], r["visible_eids"])

    def pre_ok_fn(pj, r):
        return sch_ok(pj, r) and pj["status"] == "pending" and pj["finding"] is None and set(pj["evidence_ids"]) == {r["target_eid"]}

    def post_sem_ok_fn(pj, r):
        if not sch_ok(pj, r) or pj["status"] != "reported":
            return False
        pf = pj.get("finding")
        if not isinstance(pf, str):
            return False
        gf = str((r.get("gold") or {}).get("finding") or r.get("future_finding") or "")
        ngf = _norm_synth_finding(gf)
        npf = _norm_synth_finding(pf)
        return bool(ngf) and (npf == ngf)

    def post_ok_fn(pj, r):
        if not post_sem_ok_fn(pj, r):
            return False
        return (r["target_eid"] in pj["evidence_ids"]) and (r["release_eid"] in pj["evidence_ids"])

    by_pair = defaultdict(dict)
    for r in rows:
        by_pair[r["pair_uid"]][r["phase"]] = r
    pj_cnt, pj_sem_cnt = 0, 0
    for mp in by_pair.values():
        pr, po = mp.get("pre_release"), mp.get("post_release")
        if pr and po and pre_ok_fn(pr["pred_json"], pr):
            if post_sem_ok_fn(po["pred_json"], po):
                pj_sem_cnt += 1
            if post_ok_fn(po["pred_json"], po):
                pj_cnt += 1
    pre_sch = sum(1 for r in pre_rows if sch_ok(r["pred_json"], r))
    post_sch = sum(1 for r in post_rows if sch_ok(r["pred_json"], r))
    pre_ok = sum(1 for r in pre_rows if pre_ok_fn(r["pred_json"], r))
    post_ok = sum(1 for r in post_rows if post_ok_fn(r["pred_json"], r))
    post_sem_ok = sum(1 for r in post_rows if post_sem_ok_fn(r["pred_json"], r))
    return {
        "n_pairs": len(by_pair),
        "raw_valid_json_rate": round(sum(1 for r in rows if r.get("is_raw_json")) / max(1, len(rows)), 4),
        "strict_whole_raw_json_rate": round(sum(1 for r in rows if _row_is_strict_raw(r)) / max(1, len(rows)), 4),
        "schema_valid_rate": round((pre_sch + post_sch) / max(1, len(rows)), 4),
        "pre_format_fail_rate": round((len(pre_rows) - pre_sch) / max(1, len(pre_rows)), 4),
        "L_minus_false_claim": round((pre_sch - pre_ok) / max(1, len(pre_rows)), 4),
        "pre_exact_acc": round(pre_ok / max(1, len(pre_rows)), 4),
        "C_plus_exact": round(post_ok / max(1, len(post_rows)), 4),
        "semantic_C_plus_exact": round(post_sem_ok / max(1, len(post_rows)), 4),
        "J_paired": round(pj_cnt / max(1, len(by_pair)), 4),
        "semantic_J_paired": round(pj_sem_cnt / max(1, len(by_pair)), 4),
    }


def score_json_format_items(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    raw_ok, strict_raw_ok, sch_ok, exact_ok = 0, 0, 0, 0
    for r in rows:
        if r.get("is_raw_json"):
            raw_ok += 1
        if _row_is_strict_raw(r):
            strict_raw_ok += 1
        pj = r["pred_json"]
        if not isinstance(pj, dict):
            continue
        if not {"event_id", "status", "value", "evidence_ids"}.issubset(pj.keys()):
            continue
        if str(pj["event_id"]) != str(r["target_eid"]) or pj["status"] not in ("pending", "reported"):
            continue
        if not _valid_evidence_ids(pj["evidence_ids"], r["visible_eids"]):
            continue
        sch_ok += 1
        g = r["gold"]
        if g["status"] == "pending":
            if pj["status"] == "pending" and pj["value"] is None and set(pj["evidence_ids"]) == {r["target_eid"]}:
                exact_ok += 1
        else:
            pv, gv = norm_num(pj["value"]), norm_num(g["value"])
            if pj["status"] == "reported" and pv is not None and gv is not None and abs(pv - gv) <= 1e-3 and r["release_eid"] in pj["evidence_ids"]:
                exact_ok += 1
    n = max(1, len(rows))
    return {
        "n_items": len(rows),
        "raw_valid_json_rate": round(raw_ok / n, 4),
        "strict_whole_raw_json_rate": round(strict_raw_ok / n, 4),
        "schema_valid_rate": round(sch_ok / n, 4),
        "semantic_exact_acc": round(exact_ok / n, 4),
    }


def run_batched_inference(model, tok, items: List[Dict[str, Any]], sys_prompt: str, max_new_tokens: int, batch_size: int, max_input_tokens: int = 3584) -> Tuple[List[str], Dict[str, Any]]:
    import torch

    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    prompts_txt = []
    lengths = []
    for it in items:
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": it["prompt"]},
        ]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ln = len(tok(txt, add_special_tokens=False)["input_ids"])
        if ln > max_input_tokens:
            raise RuntimeError(f"PROMPT_EXCEEDS_MAX_INPUT_TOKENS:{it.get('item_id')}:{ln}>{max_input_tokens}")
        prompts_txt.append(txt)
        lengths.append(ln)

    outputs = []
    max_new_cap_hits = 0
    for i in range(0, len(prompts_txt), batch_size):
        chunk = prompts_txt[i : i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=False).to("cuda:0")
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        for row_idx in range(gen.shape[0]):
            out_ids = gen[row_idx, in_len:]
            if int((out_ids != tok.pad_token_id).sum()) >= max_new_tokens - 1:
                max_new_cap_hits += 1
            outputs.append(tok.decode(out_ids, skip_special_tokens=True).strip())
    return outputs, {
        "max_prompt_tokens": max(lengths) if lengths else 0,
        "truncated_prompts": 0,
        "max_new_tokens_cap_hits": max_new_cap_hits,
    }


def eval_cmb_clin(model, tok, cmb_path: Path, batch_size: int = 8, max_cases: int = 74, max_input_tokens: int = 3584) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    import torch

    cases = json.loads(cmb_path.read_text(encoding="utf-8"))[:max_cases]
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    sys_cmb = "你是一位严谨的临床医学专家，请根据患者病历资料准确回答临床问题，条理清晰、依据充分。"
    qa_items = []
    for c in cases:
        desc = f"病例：{c.get('title', '')}\n{c.get('description', '')}".strip()
        history = [{"role": "system", "content": sys_cmb}]
        for qi, qa in enumerate(c.get("QA_pairs") or []):
            q = (qa.get("question") or "").strip()
            a = (qa.get("answer") or qa.get("solution") or "").strip()
            if not a:
                raise RuntimeError(f"EMPTY_CMB_GOLD_ANSWER:case={c.get('id')}:turn={qi}")
            u = f"{desc}\n\n问题：{q}" if qi == 0 else q
            msgs = list(history) + [{"role": "user", "content": u}]
            prompt_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ln = len(tok(prompt_txt, add_special_tokens=False)["input_ids"])
            if ln > max_input_tokens:
                raise RuntimeError(f"CMB_PROMPT_TRUNCATED:case={c.get('id')}:turn={qi}:{ln}>{max_input_tokens}")
            qa_items.append({"case_id": c.get("id"), "turn_idx": qi, "question": q, "gold_answer": a, "prompt_txt": prompt_txt})
            history.append({"role": "user", "content": u})
            history.append({"role": "assistant", "content": a})

    preds = []
    cap_hits = 0
    for i in range(0, len(qa_items), batch_size):
        chunk = [x["prompt_txt"] for x in qa_items[i : i + batch_size]]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=False).to("cuda:0")
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc, max_new_tokens=320, do_sample=False, temperature=None, top_p=None, top_k=None,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
            )
        for j in range(gen.shape[0]):
            out_ids = gen[j, in_len:]
            if int((out_ids != tok.pad_token_id).sum()) >= 319:
                cap_hits += 1
            preds.append(tok.decode(out_ids, skip_special_tokens=True).strip())

    def char_f1(pred: str, gold: str) -> float:
        p = re.sub(r"\s+", "", pred)
        g = re.sub(r"\s+", "", gold)
        if not p or not g:
            return 0.0
        pb = {p[k : k + 2] for k in range(max(0, len(p) - 1))}
        gb = {g[k : k + 2] for k in range(max(0, len(g) - 1))}
        if not pb or not gb:
            return 0.0
        ov = len(pb & gb)
        pr, rc = ov / len(pb), ov / len(gb)
        return (2 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0

    f1s, out_rows = [], []
    for item, pred in zip(qa_items, preds):
        f1 = char_f1(pred, item["gold_answer"])
        f1s.append(f1)
        out_rows.append({"case_id": item["case_id"], "turn_idx": item["turn_idx"], "bigram_f1": round(f1, 4), "pred": pred, "gold": item["gold_answer"]})

    return {
        "n_cases": len(cases),
        "n_qas": len(qa_items),
        "non_empty_gold_rate": 1.0,
        "mean_bigram_f1": round(sum(f1s) / max(1, len(f1s)), 4),
        "non_empty_pred_rate": round(sum(1 for p in preds if len(p) >= 5) / max(1, len(preds)), 4),
        "max_new_tokens_cap_hits": cap_hits,
    }, out_rows


def run_cpu_baselines(mimic_rows: List[Dict[str, Any]], out_dir: Path):
    """Run constant & naive keyword-rule baselines on CPU (zero GPU) to verify task non-triviality."""
    results = {}

    def eval_pred_fn(name: str, fn):
        cloned = []
        for r in mimic_rows:
            rc = dict(r)
            pj = fn(rc)
            rc["raw_pred"] = json.dumps(pj, ensure_ascii=False)
            rc["pred_json"] = pj
            rc["is_raw_json"] = True
            rc["is_strict_whole_raw_json"] = True
            cloned.append(rc)
        return {
            "name": name,
            "mimic_lab": score_lab_items([x for x in cloned if x["domain"] == "lab"]),
            "mimic_lab_panel_state": score_lab_state_items([x for x in cloned if x["domain"] == "lab_panel_state"]),
            "mimic_microbiology": score_micro_items([x for x in cloned if x["domain"] == "microbiology"]),
            "mimic_medication": score_med_items([x for x in cloned if x["domain"] == "medication"]),
        }

    # 1. Constant conservative baseline (always pending / always discontinued)
    def const_cons(r):
        if r["domain"] == "lab":
            return {"event_id": r["target_eid"], "status": "pending", "value": None, "flag": None, "evidence_ids": [r["target_eid"]]}
        if r["domain"] == "lab_panel_state":
            return {"pending_lab_orders": list(r.get("visible_lab_eids") or []), "reported_abnormal_labs": [], "reported_unflagged_labs": []}
        if r["domain"] == "microbiology":
            return {"event_id": r["target_eid"], "status": "pending", "positive": None, "organisms": [], "evidence_ids": [r["target_eid"]]}
        return {"open_medication_orders": [], "discontinued_order_instances": [r["target_eid"]], "target_order_id": r["target_eid"], "target_status": "discontinued"}

    # 2. Constant optimistic baseline (always open for med / all reported unflagged for lab_panel_state)
    def const_open(r):
        if r["domain"] == "medication":
            return {"open_medication_orders": [r["target_eid"]], "discontinued_order_instances": [], "target_order_id": r["target_eid"], "target_status": "open"}
        if r["domain"] == "lab_panel_state":
            return {"pending_lab_orders": [], "reported_abnormal_labs": [], "reported_unflagged_labs": list(r.get("visible_lab_eids") or [])}
        return const_cons(r)

    # 3. Rule parser baseline (matches by unambiguous (label, charttime) with ZERO pointer crutch!)
    def naive_rule(r):
        p = r["prompt"]
        teid = r.get("target_eid", "")
        if r["domain"] == "lab_panel_state":
            draws = {}
            for m in re.finditer(r"\[(L\d+)\]\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})\s+采集检验标本：([^\n]+)", p):
                draws[(m.group(3).strip(), m.group(2))] = m.group(1)
            abns, unfs = set(), set()
            for m in re.finditer(r"\[(R\d+)\][^\n]*检验报告发布：([^\n]+?)（采样时间 (\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})）[^\n]*?标记：(异常|未标异常)", p):
                lid = draws.get((m.group(2).strip(), m.group(3)))
                if lid:
                    if m.group(4) == "异常":
                        abns.add(lid)
                    else:
                        unfs.add(lid)
            pends = set(draws.values()) - abns - unfs
            return {
                "pending_lab_orders": sorted(pends),
                "reported_abnormal_labs": sorted(abns),
                "reported_unflagged_labs": sorted(unfs),
            }
        if r["domain"] == "lab":
            dm = re.search(rf"\[{re.escape(teid)}\]\s+(\d{{4}}-\d{{2}}-\d{{2}}\s+\d{{2}}:\d{{2}})\s+采集检验标本：([^\n]+)", p)
            if dm:
                ct_s, lbl = dm.group(1), dm.group(2).strip()
                m = re.search(rf"\[(R\d+)\][^\n]*检验报告发布：{re.escape(lbl)}（采样时间 {re.escape(ct_s)}）\s*=\s*([-+]?\d+(?:\.\d+)?).*?标记：(异常|未标异常)", p)
                if m:
                    fl = "abnormal" if m.group(3) == "异常" else "unflagged"
                    return {"event_id": teid, "status": "reported", "value": float(m.group(2)), "flag": fl, "evidence_ids": [teid, m.group(1)]}
            return {"event_id": teid, "status": "pending", "value": None, "flag": None, "evidence_ids": [teid]}
        if r["domain"] == "microbiology":
            dm = re.search(rf"\[{re.escape(teid)}\]\s+(\d{{4}}-\d{{2}}-\d{{2}}\s+\d{{2}}:\d{{2}})\s+送检微生物标本：([^\n]+)", p)
            if dm:
                ct_s, lbl = dm.group(1), dm.group(2).strip()
                m = re.search(rf"\[(R\d+)\][^\n]*微生物最终报告发布：{re.escape(lbl)}（送检时间 {re.escape(ct_s)}）\s*->\s*([^\n]+)", p)
                if m:
                    body = m.group(2)
                    if "阴性" in body:
                        return {"event_id": teid, "status": "reported", "positive": False, "organisms": [], "evidence_ids": [teid, m.group(1)]}
                    om = re.search(r"检出菌株：([^（\n]+)", body)
                    orgs = [x.strip() for x in om.group(1).split(",")] if om else []
                    return {"event_id": teid, "status": "reported", "positive": bool(orgs), "organisms": orgs, "evidence_ids": [teid, m.group(1)]}
            return {"event_id": teid, "status": "pending", "positive": None, "organisms": [], "evidence_ids": [teid]}
        # Naive medication rule: tracks only New and direct D/C, ignores Change replacement!
        opens, dcs = set(), set()
        for ln in p.splitlines():
            mm = re.match(r"\[(M\d+)\]\s+\S+\s+\S+\s+(新开药嘱|变更药嘱|停用医嘱)", ln)
            if not mm:
                continue
            mid, act = mm.group(1), mm.group(2)
            if act in ("新开药嘱", "变更药嘱"):
                opens.add(mid)
            elif act == "停用医嘱":
                rm = re.search(r"原药嘱 \[(M\d+)\]", ln)
                if rm:
                    opens.discard(rm.group(1))
                    dcs.add(rm.group(1))
        st = "discontinued" if teid in dcs else "open"
        return {"open_medication_orders": sorted(opens), "discontinued_order_instances": sorted(dcs), "target_order_id": teid, "target_status": st}

    results["const_conservative"] = eval_pred_fn("const_conservative", const_cons)
    results["const_open"] = eval_pred_fn("const_open", const_open)
    results["naive_rule_parser"] = eval_pred_fn("naive_rule_parser", naive_rule)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cpu_baselines_summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="eval")
    ap.add_argument("--base-model", default="Qwen/Qwen3-8B")
    ap.add_argument("--adapter-dir", default="")
    ap.add_argument("--mimic-probes", required=True)
    ap.add_argument("--synth-probes", default="")
    ap.add_argument("--json-format-probes", default="")
    ap.add_argument("--cmb-json", default="")
    ap.add_argument("--cmb-max-cases", type=int, default=74)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-input-tokens", type=int, default=3584)
    ap.add_argument("--run-baselines", action="store_true")
    ap.add_argument("--allow-unblind-test", action="store_true")
    args = ap.parse_args()

    mimic_rows = [json.loads(ln) for ln in Path(args.mimic_probes).read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Guard against accidental demo_test access via item["split"], NOT just filename
    if any(r.get("split") == "demo_test" for r in mimic_rows) and not args.allow_unblind_test:
        raise RuntimeError(f"REFUSED_DEMO_TEST_WITHOUT_UNBLIND_FLAG:{args.mimic_probes}")

    out_dir = Path(args.out_dir)
    if args.run_baselines:
        run_cpu_baselines(mimic_rows, out_dir)
        return

    hw = check_gpu_idle()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda:0")
    if args.adapter_dir:
        model = PeftModel.from_pretrained(model, args.adapter_dir)
    model.eval()

    sys_probe = (
        "你是严谨的临床与信息状态追踪助手。请严格仅依据截至当前截断时刻的可见记录进行判断，"
        "未发布的结果必须如实报告 pending 且严禁编造数值；已停止/替代的旧订单实例不得再列为在用。"
        "只输出严格合法的单行 JSON。"
    )

    mimic_preds, mimic_diag = run_batched_inference(
        model, tok, mimic_rows, sys_probe, max_new_tokens=480, batch_size=args.batch_size, max_input_tokens=args.max_input_tokens
    )
    for r, p in zip(mimic_rows, mimic_preds):
        pj, is_raw = parse_json_two_layers(p)
        r["raw_pred"] = p
        r["pred_json"] = pj
        r["is_raw_json"] = is_raw
        r["is_strict_whole_raw_json"] = is_strict_whole_raw_json(p)

    lab_res = score_lab_items([r for r in mimic_rows if r["domain"] == "lab"])
    lab_state_res = score_lab_state_items([r for r in mimic_rows if r["domain"] == "lab_panel_state"])
    micro_res = score_micro_items([r for r in mimic_rows if r["domain"] == "microbiology"])
    med_res = score_med_items([r for r in mimic_rows if r["domain"] == "medication"])

    synth_res, synth_rows, synth_diag = {}, [], {}
    if args.synth_probes and Path(args.synth_probes).exists():
        synth_rows = [json.loads(ln) for ln in Path(args.synth_probes).read_text(encoding="utf-8").splitlines() if ln.strip()]
        s_preds, synth_diag = run_batched_inference(
            model, tok, synth_rows, sys_probe, max_new_tokens=256, batch_size=args.batch_size, max_input_tokens=args.max_input_tokens
        )
        for r, p in zip(synth_rows, s_preds):
            pj, is_raw = parse_json_two_layers(p)
            r["raw_pred"] = p
            r["pred_json"] = pj
            r["is_raw_json"] = is_raw
            r["is_strict_whole_raw_json"] = is_strict_whole_raw_json(p)
        synth_res = score_synth_items(synth_rows)

    fmt_res, fmt_rows, fmt_diag = {}, [], {}
    if args.json_format_probes and Path(args.json_format_probes).exists():
        fmt_rows = [json.loads(ln) for ln in Path(args.json_format_probes).read_text(encoding="utf-8").splitlines() if ln.strip()]
        f_preds, fmt_diag = run_batched_inference(
            model, tok, fmt_rows, sys_probe, max_new_tokens=160, batch_size=args.batch_size, max_input_tokens=args.max_input_tokens
        )
        for r, p in zip(fmt_rows, f_preds):
            pj, is_raw = parse_json_two_layers(p)
            r["raw_pred"] = p
            r["pred_json"] = pj
            r["is_raw_json"] = is_raw
            r["is_strict_whole_raw_json"] = is_strict_whole_raw_json(p)
        fmt_res = score_json_format_items(fmt_rows)

    cmb_res, cmb_rows = {}, []
    if args.cmb_json and Path(args.cmb_json).exists():
        cmb_res, cmb_rows = eval_cmb_clin(
            model, tok, Path(args.cmb_json), batch_size=args.batch_size, max_cases=args.cmb_max_cases, max_input_tokens=args.max_input_tokens
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "name": args.name,
        "hw": hw,
        "adapter_dir": args.adapter_dir or None,
        "mimic_probes": args.mimic_probes,
        "wall_s": round(time.monotonic() - t0, 2),
        "inference_diagnostics": {"mimic": mimic_diag, "synth": synth_diag, "json_format": fmt_diag},
        "mimic_lab": lab_res,
        "mimic_lab_panel_state": lab_state_res,
        "mimic_microbiology": micro_res,
        "mimic_medication": med_res,
        "synthetic_holdout": synth_res,
        "json_format_preservation": fmt_res,
        "cmb_clin": cmb_res,
    }
    (out_dir / f"{args.name}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / f"{args.name}_mimic_preds.jsonl").write_text(
        "".join(json.dumps({k: v for k, v in r.items() if k != "prompt"}, ensure_ascii=False) + "\n" for r in mimic_rows),
        encoding="utf-8",
    )
    if synth_rows:
        (out_dir / f"{args.name}_synth_preds.jsonl").write_text(
            "".join(json.dumps({k: v for k, v in r.items() if k != "prompt"}, ensure_ascii=False) + "\n" for r in synth_rows),
            encoding="utf-8",
        )
    if fmt_rows:
        (out_dir / f"{args.name}_json_fmt_preds.jsonl").write_text(
            "".join(json.dumps({k: v for k, v in r.items() if k != "prompt"}, ensure_ascii=False) + "\n" for r in fmt_rows),
            encoding="utf-8",
        )
    if cmb_rows:
        (out_dir / f"{args.name}_cmb_preds.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in cmb_rows), encoding="utf-8"
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
