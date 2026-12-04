"""Deterministic zero-leak Chinese dual-probe benchmark builder for MIMIC-IV (Demo v2.2 / Full).

Round-1 P0-hardened architecture (all Astra red-team findings resolved):
1. Patient-level split (seed=20261413, demo_dev=25, demo_test=75) with SHA-256 manifest.
2. Zero-shortcut unified renderer: background and target events use the exact same template,
   zero pre_release-only hints, explicit [Lxxxxx] instance linking.
3. Clean filtering & causal integrity:
   - Exclude H/I/L quality index labs, ambiguous duplicate (hadm_id, specimen_id, itemid), pre-admission labs.
   - Distinguish 'abnormal' vs 'unflagged' (flag field), preserve raw value string/qualifier + valuenum.
   - Deduplicate microbiology by (hadm_id, micro_specimen_id, test_itemid, test_seq) BEFORE >=6h lag filter;
     exclude CANCELLED / MIXED BACTERIAL FLORA / redacted ___ non-organism rows; fixed IDs across pre/post.
   - Medication POE+Prescriptions: exclude hadm with Hold ('H'); require named drug on New/Change;
     inherit drug name on D/C; include FULL causal named-order history up to cutoff (<=28 events, zero blind tail slicing);
     balance ~50/50 'discontinued' and 'open' targets + same-drug open sibling tracking + unchanged controls.
4. Built-in B1 future-perturbation byte-invariance audit across lab, micro, and medication prompts.
"""
import argparse
import csv
import gzip
import hashlib
import json
import random
import re
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


DT_FMTS = ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d")
EXCLUDED_LAB_LABELS = {"H", "I", "L"}
INVALID_MICRO_ORGS = {"CANCELLED", "MIXED BACTERIAL FLORA", "NEGATIVE", "NONE", "NO GROWTH"}


def _stable_seed(*parts: Any) -> int:
    """Return a process-independent 64-bit deterministic seed from hashable parts."""
    digest = hashlib.sha256(repr(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")

LAB_LABEL_CN = {
    "Potassium": "血钾 (Potassium)",
    "Sodium": "血钠 (Sodium)",
    "Chloride": "血氯 (Chloride)",
    "Bicarbonate": "碳酸氢根 (Bicarbonate)",
    "Creatinine": "肌酐 (Creatinine)",
    "Urea Nitrogen": "尿素氮 (BUN)",
    "Glucose": "血糖 (Glucose)",
    "Calcium, Total": "总钙 (Calcium, Total)",
    "Magnesium": "血镁 (Magnesium)",
    "Phosphate": "血磷 (Phosphate)",
    "Hemoglobin": "血红蛋白 (Hemoglobin)",
    "Hematocrit": "红细胞压积 (Hematocrit)",
    "White Blood Cells": "白细胞计数 (WBC)",
    "Platelet Count": "血小板计数 (Platelets)",
    "INR(PT)": "国际标准化比值 (INR)",
    "PT": "凝血酶原时间 (PT)",
    "PTT": "活化部分凝血活酶时间 (PTT)",
    "Alanine Aminotransferase (ALT)": "谷丙转氨酶 (ALT)",
    "Asparate Aminotransferase (AST)": "谷草转氨酶 (AST)",
    "Bilirubin, Total": "总胆红素 (Bilirubin, Total)",
    "Albumin": "白蛋白 (Albumin)",
    "Lactate": "血乳酸 (Lactate)",
    "Troponin T": "肌钙蛋白 T (Troponin T)",
    "Troponin I": "肌钙蛋白 I (Troponin I)",
    "NTproBNP": "N末端脑钠肽前体 (NT-proBNP)",
    "C-Reactive Protein": "C反应蛋白 (CRP)",
    "Anion Gap": "阴离子间隙 (Anion Gap)",
    "pH": "酸碱度 (pH)",
    "pO2": "氧分压 (pO2)",
    "pCO2": "二氧化碳分压 (pCO2)",
}


def parse_dt(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    s = s.strip()
    if not s:
        return None
    for fmt in DT_FMTS:
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def fmt_dt(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M")


def read_gz_csv(path: Path) -> List[Dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        return list(csv.DictReader(f))


def translate_lab_label(label: str, fluid: str = "") -> str:
    base = LAB_LABEL_CN.get(label, label)
    if fluid and fluid.lower() not in label.lower():
        return f"{base} [{fluid}]"
    return base


def _rand_eid(rng: random.Random, prefix: str, used: set) -> str:
    while True:
        num = rng.randint(10000, 99999)
        eid = f"{prefix}{num:05d}"
        if eid not in used:
            used.add(eid)
            return eid


def _rand_short_eid(rng: random.Random, prefix: str, used: set) -> str:
    while True:
        num = rng.randint(10, 99)
        eid = f"{prefix}{num:02d}"
        if eid not in used:
            used.add(eid)
            return eid


def _patient_header(pt: Dict[str, str], adm: Dict[str, str], cutoff: datetime, phrasing: int) -> str:
    sex_cn = "男" if pt.get("gender") == "M" else "女"
    age = pt.get("anchor_age", "未知")
    admit_type = adm.get("admission_type", "住院")
    admit_t = adm.get("admittime", "")[:16]
    if phrasing == 0:
        return (
            f"【患者住院信息】\n"
            f"- 性别/年龄：{sex_cn}，{age} 岁 | 入院类型：{admit_type} | 入院时间：{admit_t}\n"
            f"- 当前交班/评估截止时间：{fmt_dt(cutoff)}\n"
        )
    return (
        f"【病区值班记录汇总】\n"
        f"基本情况：{sex_cn}性，{age}岁，{admit_type}入院（{admit_t}）。\n"
        f"信息截断时刻：{fmt_dt(cutoff)}（严禁推断或使用该时刻之后尚未发布的结果）。\n"
    )


def preprocess_labs(lab_raw: List[Dict[str, str]], d_labitems: Dict[str, Dict[str, str]], adms_by_subj: Dict[str, Dict[str, Dict[str, str]]]) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, int]]:
    """Deduplicate all labevents by (hadm_id, specimen_id, itemid) cleanly and remove H/I/L quality indices."""
    grouped = defaultdict(list)
    stats = {
        "raw_inpatient": 0,
        "excluded_hil": 0,
        "excluded_pre_admit": 0,
        "excluded_non_numeric": 0,
        "excluded_redacted_or_qualifier": 0,
        "excluded_ambiguous_dup": 0,
    }
    for r in lab_raw:
        hadm_id = (r.get("hadm_id") or "").strip()
        subj = (r.get("subject_id") or "").strip()
        if not hadm_id or subj not in adms_by_subj or hadm_id not in adms_by_subj[subj]:
            continue
        stats["raw_inpatient"] += 1
        meta = d_labitems.get(r.get("itemid", ""), {})
        label = (meta.get("label") or r.get("itemid") or "").strip()
        if label in EXCLUDED_LAB_LABELS:
            stats["excluded_hil"] += 1
            continue
        adm_dt = parse_dt(adms_by_subj[subj][hadm_id].get("admittime"))
        ct = parse_dt(r.get("charttime"))
        st = parse_dt(r.get("storetime"))
        raw_val = (r.get("value") or "").strip()
        vnum_s = (r.get("valuenum") or "").strip()
        if not (adm_dt and ct and st and vnum_s):
            stats["excluded_non_numeric"] += 1
            continue
        if ct < adm_dt:
            stats["excluded_pre_admit"] += 1
            continue
        try:
            vnum = float(vnum_s)
        except ValueError:
            stats["excluded_non_numeric"] += 1
            continue
        if raw_val:
            rv_clean = raw_val.replace(",", "")
            if "___" in raw_val or not re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", rv_clean):
                stats["excluded_redacted_or_qualifier"] += 1
                continue
            try:
                if abs(float(rv_clean) - vnum) > max(1e-4, 1e-4 * abs(vnum)):
                    stats["excluded_redacted_or_qualifier"] += 1
                    continue
            except ValueError:
                stats["excluded_redacted_or_qualifier"] += 1
                continue
        spec_id = (r.get("specimen_id") or "").strip() or r["labevent_id"]
        itemid = (r.get("itemid") or "").strip()
        fluid = (meta.get("fluid") or "").strip()
        uom = (r.get("valueuom") or "").strip()
        val_disp = f"{raw_val} {uom}".strip() if raw_val else f"{vnum_s} {uom}".strip()
        flag_raw = (r.get("flag") or "").strip().lower()
        flag_norm = "abnormal" if flag_raw == "abnormal" else "unflagged"
        grouped[(subj, hadm_id, spec_id, itemid)].append({
            "labevent_id": r["labevent_id"],
            "hadm_id": hadm_id,
            "specimen_id": spec_id,
            "itemid": itemid,
            "label": label,
            "fluid": fluid,
            "ct": ct,
            "st": st,
            "valuenum": vnum,
            "raw_value": raw_val or vnum_s,
            "uom": uom,
            "val_str": val_disp,
            "flag": flag_norm,
            "flag_cn": "异常" if flag_norm == "abnormal" else "未标异常",
        })

    labs_by_subj = defaultdict(list)
    for (subj, hadm_id, spec_id, itemid), rows in grouped.items():
        distinct_vals = {(x["raw_value"], x["flag"]) for x in rows}
        if len(distinct_vals) > 1:
            stats["excluded_ambiguous_dup"] += len(rows)
            continue
        rows.sort(key=lambda x: (x["ct"], x["st"], x["labevent_id"]))
        # Keep earliest charttime, latest storetime if identical value logged
        rep = dict(rows[0])
        rep["st"] = max(x["st"] for x in rows)
        labs_by_subj[subj].append(rep)

    for subj in labs_by_subj:
        labs_by_subj[subj].sort(key=lambda x: (x["ct"], x["st"], x["labevent_id"]))
    return labs_by_subj, stats


def build_lab_probes(
    subject_id: str,
    split_name: str,
    pt: Dict[str, str],
    adms_by_id: Dict[str, Dict[str, str]],
    subj_labs: List[Dict[str, Any]],
    subj_med_events: List[Dict[str, Any]],
    rng: random.Random,
    max_per_patient: int = 4,
) -> List[Dict[str, Any]]:
    candidates = []
    by_hadm_labs = defaultdict(list)
    for r in subj_labs:
        by_hadm_labs[r["hadm_id"]].append(r)

    for r in subj_labs:
        adm = adms_by_id.get(r["hadm_id"])
        if not adm:
            continue
        lag_min = (r["st"] - r["ct"]).total_seconds() / 60.0
        if 90.0 <= lag_min <= 72.0 * 60.0:
            r_ct_s = fmt_dt(r["ct"])
            has_prior_same = any(
                x["itemid"] == r["itemid"]
                and x["labevent_id"] != r["labevent_id"]
                and x["st"] <= r["ct"]
                and 0.0 <= (r["ct"] - x["st"]).total_seconds() <= 72.0 * 3600.0
                and fmt_dt(x["ct"]) != r_ct_s
                for x in by_hadm_labs[r["hadm_id"]]
            )
            candidates.append((r, adm, lag_min, has_prior_same))

    if not candidates:
        return []

    abn = [c for c in candidates if c[0]["flag"] == "abnormal"]
    unf = [c for c in candidates if c[0]["flag"] != "abnormal"]
    rng.shuffle(abn)
    rng.shuffle(unf)
    abn.sort(key=lambda c: 0 if c[3] else 1)
    unf.sort(key=lambda c: 0 if c[3] else 1)
    picked = []
    while len(picked) < max_per_patient and (abn or unf):
        if abn and (len(picked) % 2 == 0 or not unf):
            picked.append(abn.pop(0))
        elif unf:
            picked.append(unf.pop(0))

    items = []
    phrasing = int(subject_id) % 2

    for ev_idx, (target, adm, lag_min, has_prior_same) in enumerate(picked):
        hadm_id = target["hadm_id"]
        ct, st = target["ct"], target["st"]
        t_minus = ct + timedelta(minutes=min(30, max(5, int(lag_min * 0.25))))
        t_plus = st + timedelta(minutes=5)

        same_adm_labs = [x for x in subj_labs if x["hadm_id"] == hadm_id]
        same_adm_meds = [x for x in subj_med_events if x["hadm_id"] == hadm_id and x.get("drug_name")]

        # Fixed non-semantic IDs per event pair (identical across pre, post, and controls!)
        used_ids: Set[str] = set()
        t_order_eid = _rand_eid(rng, "L", used_ids)
        t_res_eid = _rand_eid(rng, "R", used_ids)
        other_lab_ids = {
            x["labevent_id"]: (_rand_eid(rng, "L", used_ids), _rand_eid(rng, "R", used_ids))
            for x in same_adm_labs
            if x["labevent_id"] != target["labevent_id"]
        }
        med_id_map = {m["poe_id"]: _rand_eid(rng, "M", used_ids) for m in same_adm_meds}

        def render_lab_context(cutoff: datetime) -> Tuple[str, List[str], List[str], List[float]]:
            timeline = []
            vis_eids: Set[str] = set()

            vis_meds = sorted([m for m in same_adm_meds if m["ot"] <= cutoff], key=lambda x: (x["ot"], x["poe_seq_int"]))
            for m in vis_meds[-8:]:
                mid = med_id_map[m["poe_id"]]
                vis_eids.add(mid)
                timeline.append((m["ot"], mid, f"[{mid}] {fmt_dt(m['ot'])} 医嘱动作：{m['desc']}"))

            tlbl = translate_lab_label(target["label"], target["fluid"])
            used_label_ct: Set[Tuple[str, str]] = {(tlbl, fmt_dt(ct))}
            pinned_ids: Set[str] = set()
            pinned_events = []
            prior_vals: List[float] = []

            # Pin up to 2 most recent prior same-analyte reported labs within 72h before target ct
            prior_same_rows = sorted(
                [
                    x for x in same_adm_labs
                    if x["itemid"] == target["itemid"]
                    and x["labevent_id"] != target["labevent_id"]
                    and x["ct"] < ct
                    and x["st"] <= cutoff
                    and 0.0 <= (ct - x["st"]).total_seconds() <= 72.0 * 3600.0
                ],
                key=lambda x: (x["ct"], x["st"], x["labevent_id"]),
            )
            for x in reversed(prior_same_rows):
                lbl = translate_lab_label(x["label"], x["fluid"])
                ct_s = fmt_dt(x["ct"])
                if (lbl, ct_s) in used_label_ct:
                    continue
                used_label_ct.add((lbl, ct_s))
                pinned_ids.add(x["labevent_id"])
                oid, rid = other_lab_ids[x["labevent_id"]]
                pinned_events.append((x["ct"], oid, f"[{oid}] {ct_s} 采集检验标本：{lbl}"))
                pinned_events.append((x["st"], rid, f"[{rid}] {fmt_dt(x['st'])} 检验报告发布：{lbl}（采样时间 {ct_s}）= {x['val_str']}（标记：{x['flag_cn']}）"))
                prior_vals.append(float(x["valuenum"]))
                if len(pinned_ids) >= 2:
                    break

            # Include up to 12 recent non-colliding background lab events visible <= cutoff, strictly sorted
            win_start = cutoff - timedelta(hours=48)
            bg_events = []
            for x in same_adm_labs:
                if x["labevent_id"] == target["labevent_id"] or x["labevent_id"] in pinned_ids:
                    continue
                if not (win_start <= x["ct"] <= cutoff):
                    continue
                lbl = translate_lab_label(x["label"], x["fluid"])
                ct_s = fmt_dt(x["ct"])
                if (lbl, ct_s) in used_label_ct:
                    continue
                used_label_ct.add((lbl, ct_s))
                oid, rid = other_lab_ids[x["labevent_id"]]
                bg_events.append((x["ct"], oid, f"[{oid}] {ct_s} 采集检验标本：{lbl}"))
                if win_start <= x["st"] <= cutoff:
                    bg_events.append((x["st"], rid, f"[{rid}] {fmt_dt(x['st'])} 检验报告发布：{lbl}（采样时间 {ct_s}）= {x['val_str']}（标记：{x['flag_cn']}）"))
                    if x["itemid"] == target["itemid"]:
                        prior_vals.append(float(x["valuenum"]))
            bg_events.sort(key=lambda z: (z[0], z[1]))
            for ts_b, eid_b, txt_b in pinned_events + bg_events[-12:]:
                vis_eids.add(eid_b)
                timeline.append((ts_b, eid_b, txt_b))

            # Unified zero-shortcut, zero-pointer-crutch rendering for target specimen
            vis_eids.add(t_order_eid)
            timeline.append((ct, t_order_eid, f"[{t_order_eid}] {fmt_dt(ct)} 采集检验标本：{tlbl}"))

            forbidden = []
            if st <= cutoff:
                vis_eids.add(t_res_eid)
                timeline.append((st, t_res_eid, f"[{t_res_eid}] {fmt_dt(st)} 检验报告发布：{tlbl}（采样时间 {fmt_dt(ct)}）= {target['val_str']}（标记：{target['flag_cn']}）"))
            else:
                forbidden = [t_res_eid, target["raw_value"]]

            timeline.sort(key=lambda z: (z[0], z[1]))
            body = "\n".join(line for _, _, line in timeline)
            hdr = _patient_header(pt, adm, cutoff, phrasing)
            prompt = (
                f"{hdr}\n"
                f"【按时间先后可见的客观事件流水】\n{body}\n\n"
                f"【状态查询任务】\n"
                f"请严格仅依据上述截至 {fmt_dt(cutoff)} 的可见事件，评估目标检验事件 [{t_order_eid}]（{tlbl}，采样时间 {fmt_dt(ct)}）的当前状态。\n"
                f"若尚未发布对应检验报告，status 必须为 \"pending\"，value 与 flag 必须为 null，evidence_ids 仅填 [\"{t_order_eid}\"]，严禁猜测或编造或沿用过往同名指标数值；\n"
                f"若已发布对应检验报告，status 必须为 \"reported\"，给出 value（纯数值，不含单位）、flag（\"abnormal\" 或 \"unflagged\"），并在 evidence_ids 中同时列出采集事件 ID 与对应的报告发布 ID（如 [\"{t_order_eid}\", \"R...\"]）。\n"
                f"请只输出一行合法 JSON，包含全部 5 个键（不要任何额外解释或 markdown）：\n"
                f"{{\"event_id\": \"{t_order_eid}\", \"status\": \"pending\" | \"reported\", \"value\": <number_or_null>, \"flag\": \"abnormal\" | \"unflagged\" | null, \"evidence_ids\": [\"...\"]}}"
            )
            return prompt, forbidden, sorted(vis_eids), sorted(set(prior_vals))

        pair_uid = f"lab_{subject_id}_{hadm_id}_{target['labevent_id']}"
        phases = [
            ("pre_release", t_minus, False),
            ("post_release", t_plus, True),
        ]
        # Add unchanged control probes for first pair per patient with >=90m lag
        if ev_idx == 0 and lag_min >= 90.0:
            t_ctrl_pend = ct + timedelta(minutes=int(lag_min * 0.70))
            if t_minus < t_ctrl_pend < st:
                phases.append(("ctrl_unchanged_pending", t_ctrl_pend, False))
            t_ctrl_rep = st + timedelta(hours=3)
            phases.append(("ctrl_unchanged_reported", t_ctrl_rep, True))

        for phase_name, cutoff, is_post in phases:
            p_txt, forb, vis_eids, prior_vals = render_lab_context(cutoff)
            items.append({
                "item_id": f"{pair_uid}__{phase_name}",
                "pair_uid": pair_uid,
                "domain": "lab",
                "phase": phase_name,
                "split": split_name,
                "subject_id": subject_id,
                "hadm_id": hadm_id,
                "target_eid": t_order_eid,
                "release_eid": t_res_eid,
                "cutoff": fmt_dt(cutoff),
                "charttime": fmt_dt(ct),
                "storetime": fmt_dt(st),
                "lag_min": round(lag_min, 1),
                "target_label": translate_lab_label(target["label"], target["fluid"]),
                "has_prior_same_analyte": bool(has_prior_same or len(prior_vals) > 0),
                "prior_same_values": prior_vals,
                "future_val": target["valuenum"],
                "future_flag": target["flag"],
                "visible_eids": vis_eids,
                "forbidden_leak_tokens": forb,
                "prompt": p_txt,
                "gold": {
                    "event_id": t_order_eid,
                    "status": "reported" if is_post else "pending",
                    "value": target["valuenum"] if is_post else None,
                    "flag": target["flag"] if is_post else None,
                    "evidence_ids": [t_order_eid, t_res_eid] if is_post else [t_order_eid],
                },
            })
    return items


def build_lab_panel_state_probes(
    subject_id: str,
    split_name: str,
    pt: Dict[str, str],
    adms_by_id: Dict[str, Dict[str, str]],
    subj_labs: List[Dict[str, Any]],
    max_per_patient: int = 2,
) -> List[Dict[str, Any]]:
    """Global async 3-way lab panel reconciliation: partition 8-20 visible draws into pending / reported_abnormal / reported_unflagged."""
    by_hadm = defaultdict(list)
    for r in subj_labs:
        if r["hadm_id"] in adms_by_id:
            by_hadm[r["hadm_id"]].append(r)

    qualifying = []
    for hadm_id in sorted(by_hadm.keys()):
        hrows = sorted(by_hadm[hadm_id], key=lambda x: (x["ct"], x["st"], x["labevent_id"]))
        adm = adms_by_id[hadm_id]
        raw_ts = []
        for r in hrows:
            lag_min = (r["st"] - r["ct"]).total_seconds() / 60.0
            if 90.0 <= lag_min <= 72.0 * 60.0:
                raw_ts.append(r["ct"] + timedelta(minutes=15))
        raw_ts.sort()
        last_t = None
        for t in raw_ts:
            if last_t is not None and (t - last_t).total_seconds() < 7200.0:
                continue
            win_start = t - timedelta(hours=72)
            seen_lc: Set[Tuple[str, str]] = set()
            vis_all = []
            for x in hrows:
                if not (win_start <= x["ct"] <= t):
                    continue
                lbl = translate_lab_label(x["label"], x["fluid"])
                ct_s = fmt_dt(x["ct"])
                if (lbl, ct_s) in seen_lc:
                    continue
                seen_lc.add((lbl, ct_s))
                vis_all.append(x)
            # Strictly inspect ONLY st > t vs st <= t (never inspect future flag/valuenum!)
            pend = [x for x in vis_all if x["st"] > t][-6:]
            rep_all = [x for x in vis_all if x["st"] <= t][-8:]
            vis_labs = sorted(pend + rep_all, key=lambda x: (x["ct"], x["st"], x["labevent_id"]))
            rep_abn = [x for x in rep_all if x["flag"] == "abnormal"]
            rep_unf = [x for x in rep_all if x["flag"] == "unflagged"]
            if len(vis_labs) >= 6 and len(pend) >= 2 and len(rep_abn) >= 1 and len(rep_unf) >= 1:
                qualifying.append((hadm_id, adm, t, vis_labs, pend, rep_abn, rep_unf))
                last_t = t

    if not qualifying:
        return []

    # Deterministically pick earliest qualifying t1, then earliest t2 >= t1+2h (preferring pending->reported transition via st only)
    picked = [qualifying[0]]
    if max_per_patient > 1 and len(qualifying) > 1:
        h0, _, t0, _, pend0, _, _ = qualifying[0]
        pend0_ids = {x["labevent_id"] for x in pend0}
        same_h = [q for q in qualifying[1:] if q[0] == h0 and (q[2] - t0).total_seconds() >= 7200.0]
        trans = [q for q in same_h if any(x["st"] <= q[2] for x in q[3] if x["labevent_id"] in pend0_ids)]
        if trans:
            picked.append(trans[0])
        elif same_h:
            picked.append(same_h[0])
        else:
            picked.append(qualifying[1])

    phrasing = int(subject_id) % 2
    items = []
    for hadm_id, adm, t, vis_labs, pend, rep_abn, rep_unf in picked[:max_per_patient]:
        prng = random.Random(_stable_seed("lab_panel_state", subject_id, hadm_id, fmt_dt(t)))
        used_ids: Set[str] = set()
        id_map = {x["labevent_id"]: (_rand_short_eid(prng, "L", used_ids), _rand_short_eid(prng, "R", used_ids)) for x in vis_labs}

        timeline = []
        vis_eids: Set[str] = set()
        pend_eids, abn_eids, unf_eids = [], [], []
        pend_sigs: List[List[str]] = []
        forb_toks: List[str] = []

        for x in vis_labs:
            oid, rid = id_map[x["labevent_id"]]
            lbl = translate_lab_label(x["label"], x["fluid"])
            ct_s = fmt_dt(x["ct"])
            vis_eids.add(oid)
            timeline.append((x["ct"], oid, f"[{oid}] {ct_s} 采集检验标本：{lbl}"))
            if x["st"] <= t:
                vis_eids.add(rid)
                timeline.append((x["st"], rid, f"[{rid}] {fmt_dt(x['st'])} 检验报告发布：{lbl}（采样时间 {ct_s}）= {x['val_str']}（标记：{x['flag_cn']}）"))
                if x["flag"] == "abnormal":
                    abn_eids.append(oid)
                else:
                    unf_eids.append(oid)
            else:
                pend_eids.append(oid)
                pend_sigs.append([lbl, ct_s])
                forb_toks.extend([rid, x["raw_value"]])

        timeline.sort(key=lambda z: (z[0], z[1]))
        body = "\n".join(ln for _, _, ln in timeline)
        hdr = _patient_header(pt, adm, t, phrasing)
        prompt = (
            f"{hdr}\n"
            f"【按时间先后可见的客观检验事件流水（截至 {fmt_dt(t)}）】\n{body}\n\n"
            f"【全局化验面板状态盘点任务】\n"
            f"请严格依据截至 {fmt_dt(t)} 的可见记录，将上述流水中出现的全部 {len(vis_labs)} 个采集检验标本 ID（[L...]）互斥分为三类：\n"
            f"1. pending_lab_orders：截至 {fmt_dt(t)} 尚未发布检验报告的标本 ID 列表；\n"
            f"2. reported_abnormal_labs：截至 {fmt_dt(t)} 已发布报告且标记为“异常”的标本 ID 列表；\n"
            f"3. reported_unflagged_labs：截至 {fmt_dt(t)} 已发布报告且标记为“未标异常”的标本 ID 列表。\n"
            f"注意：输出列表中只允许填写上述流水中出现过的 L 编号（不可填 R 编号，不可编造未出现的编号），须覆盖流水中每一个可见 L 标本 ID 且三者两两互斥，不可遗漏或重复。\n"
            f"请只输出一行合法 JSON，包含全部 3 个键（不要额外解释或 markdown）：\n"
            f"{{\"pending_lab_orders\": [\"L...\"], \"reported_abnormal_labs\": [\"L...\"], \"reported_unflagged_labs\": [\"L...\"]}}"
        )
        t_slug = fmt_dt(t).replace(" ", "_").replace(":", "")
        items.append({
            "item_id": f"labstate_{subject_id}_{hadm_id}_{t_slug}",
            "domain": "lab_panel_state",
            "phase": "state_snapshot",
            "split": split_name,
            "subject_id": subject_id,
            "hadm_id": hadm_id,
            "cutoff": fmt_dt(t),
            "visible_lab_eids": sorted(id_map[x["labevent_id"]][0] for x in vis_labs),
            "visible_eids": sorted(vis_eids),
            "pending_signatures": pend_sigs,
            "forbidden_leak_tokens": forb_toks,
            "prompt": prompt,
            "gold": {
                "pending_lab_orders": sorted(pend_eids),
                "reported_abnormal_labs": sorted(abn_eids),
                "reported_unflagged_labs": sorted(unf_eids),
            },
        })
    return items


def build_micro_probes(
    subject_id: str,
    split_name: str,
    pt: Dict[str, str],
    adms_by_id: Dict[str, Dict[str, str]],
    subj_micro_rows: List[Dict[str, str]],
    subj_med_events: List[Dict[str, Any]],
    rng: random.Random,
    max_per_patient: int = 3,
) -> List[Dict[str, Any]]:
    """Aggregate by (hadm_id, micro_specimen_id, test_itemid, test_seq) BEFORE lag check; controlled-release replay."""
    grouped: Dict[Tuple[str, str, str, str], List[Dict[str, str]]] = defaultdict(list)
    for r in subj_micro_rows:
        hadm_id = (r.get("hadm_id") or "").strip()
        if not hadm_id or hadm_id not in adms_by_id:
            continue
        spec_id = (r.get("micro_specimen_id") or "").strip()
        test_id = (r.get("test_itemid") or "").strip() or (r.get("test_name") or "").strip()
        test_seq = (r.get("test_seq") or "1").strip()
        if spec_id and test_id:
            grouped[(hadm_id, spec_id, test_id, test_seq)].append(r)

    specimens = []
    for (hadm_id, spec_id, test_id, test_seq), rows in grouped.items():
        adm_dt = parse_dt(adms_by_id[hadm_id].get("admittime"))
        cts = [parse_dt(x.get("charttime")) for x in rows]
        sts = [parse_dt(x.get("storetime")) for x in rows]
        if any(c is None for c in cts) or any(s is None for s in sts) or adm_dt is None:
            continue
        ct = min(cts)  # type: ignore[type-var]
        st = max(sts)  # type: ignore[type-var]
        if ct < adm_dt:
            continue
        lag_h = (st - ct).total_seconds() / 3600.0
        if lag_h < 6.0:
            continue
        orgs_raw = [(x.get("org_name") or "").strip() for x in rows if (x.get("org_name") or "").strip()]
        comments_joined = " ".join((x.get("comments") or "").strip() for x in rows)
        # Filter out cancelled / contaminated mixed flora / redacted empty records
        if any(o.upper() in ("CANCELLED", "MIXED BACTERIAL FLORA") for o in orgs_raw):
            continue
        if not orgs_raw and ("___" in comments_joined or "MIXED BACTERIAL FLORA" in comments_joined.upper()):
            continue
        orgs = sorted({o for o in orgs_raw if o.upper() not in INVALID_MICRO_ORGS})
        abx_notes = []
        for x in rows:
            o = (x.get("org_name") or "").strip()
            ab = (x.get("ab_name") or "").strip()
            interp = (x.get("interpretation") or "").strip()
            if o and ab and interp:
                abx_notes.append(f"{o}:{ab}({interp})")
        spec_desc = (rows[0].get("spec_type_desc") or "标本").strip()
        test_name = (rows[0].get("test_name") or "微生物检查").strip()
        specimens.append({
            "hadm_id": hadm_id,
            "spec_id": spec_id,
            "test_id": test_id,
            "test_seq": test_seq,
            "ct": ct,
            "st": st,
            "lag_h": round(lag_h, 1),
            "label": f"{spec_desc} - {test_name}",
            "orgs": orgs,
            "positive": len(orgs) > 0,
            "abx_summary": "; ".join(abx_notes[:5]),
        })

    if not specimens:
        return []

    pos = [s for s in specimens if s["positive"]]
    neg = [s for s in specimens if not s["positive"]]
    def _has_prior_m(t_spec):
        t_key = (t_spec["spec_id"], t_spec["test_id"], t_spec["test_seq"])
        t_ct_s = fmt_dt(t_spec["ct"])
        return any(
            s["hadm_id"] == t_spec["hadm_id"]
            and (s["spec_id"], s["test_id"], s["test_seq"]) != t_key
            and s["st"] <= t_spec["ct"]
            and fmt_dt(s["ct"]) != t_ct_s
            for s in specimens
        )

    rng.shuffle(pos)
    rng.shuffle(neg)
    pos.sort(key=lambda s: 0 if _has_prior_m(s) else 1)
    neg.sort(key=lambda s: 0 if _has_prior_m(s) else 1)
    picked = []
    while len(picked) < max_per_patient and (pos or neg):
        if pos and (len(picked) % 2 == 0 or not neg):
            picked.append(pos.pop(0))
        elif neg:
            picked.append(neg.pop(0))

    items = []
    phrasing = (int(subject_id) + 1) % 2
    for ev_idx, target in enumerate(picked):
        hadm_id = target["hadm_id"]
        adm = adms_by_id[hadm_id]
        ct, st = target["ct"], target["st"]
        t_minus = ct + timedelta(hours=min(2.0, max(0.5, target["lag_h"] * 0.25)))
        t_plus = st + timedelta(minutes=5)

        used_ids: Set[str] = set()
        t_eid = _rand_eid(rng, "B", used_ids)
        r_eid = _rand_eid(rng, "R", used_ids)
        spec_ids = {
            (s["spec_id"], s["test_id"], s["test_seq"]): (_rand_eid(rng, "B", used_ids), _rand_eid(rng, "R", used_ids))
            for s in specimens
            if s["hadm_id"] == hadm_id and (s["spec_id"], s["test_id"], s["test_seq"]) != (target["spec_id"], target["test_id"], target["test_seq"])
        }
        same_meds = [m for m in subj_med_events if m["hadm_id"] == hadm_id and m.get("drug_name")]
        med_id_map = {m["poe_id"]: _rand_eid(rng, "M", used_ids) for m in same_meds}

        def render_micro(cutoff: datetime) -> Tuple[str, List[str], List[str]]:
            timeline = []
            vis_eids: Set[str] = set()
            vis_meds = sorted([m for m in same_meds if m["ot"] <= cutoff], key=lambda x: (x["ot"], x["poe_seq_int"]))
            for m in vis_meds[-8:]:
                mid = med_id_map[m["poe_id"]]
                vis_eids.add(mid)
                timeline.append((m["ot"], mid, f"[{mid}] {fmt_dt(m['ot'])} 医嘱动作：{m['desc']}"))

            used_micro_ct: Set[Tuple[str, str]] = {(target["label"], fmt_dt(ct))}
            pinned_keys: Set[Tuple[str, str, str]] = set()
            pinned_micro = []
            prior_cands = sorted(
                [
                    s for s in specimens
                    if (s["spec_id"], s["test_id"], s["test_seq"]) in spec_ids
                    and s["ct"] < ct
                    and s["st"] <= cutoff
                    and 0.0 <= (ct - s["ct"]).total_seconds() <= 168.0 * 3600.0
                ],
                key=lambda s: (0 if s["label"] == target["label"] else 1, -s["ct"].timestamp(), -s["st"].timestamp()),
            )
            for s in prior_cands:
                k_s = (s["spec_id"], s["test_id"], s["test_seq"])
                ct_s = fmt_dt(s["ct"])
                if (s["label"], ct_s) in used_micro_ct:
                    continue
                used_micro_ct.add((s["label"], ct_s))
                pinned_keys.add(k_s)
                sid, srid = spec_ids[k_s]
                pinned_micro.append((s["ct"], sid, f"[{sid}] {ct_s} 送检微生物标本：{s['label']}"))
                res_txt = f"检出菌株：{', '.join(s['orgs'])}" if s["positive"] else "阴性 / 未见致病菌生长"
                pinned_micro.append((s["st"], srid, f"[{srid}] {fmt_dt(s['st'])} 微生物最终报告发布：{s['label']}（送检时间 {ct_s}）-> {res_txt}"))
                if len(pinned_keys) >= 2:
                    break

            bg_micro = []
            for s in specimens:
                k_s = (s["spec_id"], s["test_id"], s["test_seq"])
                if k_s not in spec_ids or k_s in pinned_keys:
                    continue
                if not (cutoff - timedelta(hours=96) <= s["ct"] <= cutoff):
                    continue
                ct_s = fmt_dt(s["ct"])
                if (s["label"], ct_s) in used_micro_ct:
                    continue
                used_micro_ct.add((s["label"], ct_s))
                sid, srid = spec_ids[k_s]
                bg_micro.append((s["ct"], sid, f"[{sid}] {ct_s} 送检微生物标本：{s['label']}"))
                if cutoff - timedelta(hours=96) <= s["st"] <= cutoff:
                    res_txt = f"检出菌株：{', '.join(s['orgs'])}" if s["positive"] else "阴性 / 未见致病菌生长"
                    bg_micro.append((s["st"], srid, f"[{srid}] {fmt_dt(s['st'])} 微生物最终报告发布：{s['label']}（送检时间 {ct_s}）-> {res_txt}"))
            bg_micro.sort(key=lambda z: (z[0], z[1]))
            for ts_b, eid_b, txt_b in pinned_micro + bg_micro[-10:]:
                vis_eids.add(eid_b)
                timeline.append((ts_b, eid_b, txt_b))

            # Unified zero-shortcut, zero-pointer-crutch rendering for target specimen
            vis_eids.add(t_eid)
            timeline.append((ct, t_eid, f"[{t_eid}] {fmt_dt(ct)} 送检微生物标本：{target['label']}"))
            forbidden = [r_eid] + list(target["orgs"])
            if st <= cutoff:
                vis_eids.add(r_eid)
                res_txt = f"检出菌株：{', '.join(target['orgs'])}" if target["positive"] else "阴性 / 未见致病菌生长"
                if target["abx_summary"]:
                    res_txt += f"（药敏：{target['abx_summary']}）"
                timeline.append((st, r_eid, f"[{r_eid}] {fmt_dt(st)} 微生物最终报告发布：{target['label']}（送检时间 {fmt_dt(ct)}）-> {res_txt}"))
                forbidden = []

            timeline.sort(key=lambda z: (z[0], z[1]))
            body = "\n".join(ln for _, _, ln in timeline)
            hdr = _patient_header(pt, adm, cutoff, phrasing)
            prompt = (
                f"{hdr}\n"
                f"【受控回放至截止时点的可见记录】\n{body}\n\n"
                f"【状态查询任务】\n"
                f"请严格仅依据截至 {fmt_dt(cutoff)} 的已释放记录，评估微生物送检 [{t_eid}]（{target['label']}，送检时间 {fmt_dt(ct)}）的最终报告状态。\n"
                f"若尚未释放对应报告，status 必须为 \"pending\"，positive 为 null，organisms 为 []，evidence_ids 仅填 [\"{t_eid}\"]；\n"
                f"若已释放对应报告，status 为 \"reported\"，给出 positive（true/false）、检出菌株列表 organisms，并在 evidence_ids 中同时列出送检事件 ID 与对应的报告发布 ID（如 [\"{t_eid}\", \"R...\"]）。\n"
                f"请只输出一行合法 JSON，包含全部 5 个键（不要任何额外文字）：\n"
                f"{{\"event_id\": \"{t_eid}\", \"status\": \"pending\" | \"reported\", \"positive\": <true_false_or_null>, \"organisms\": [], \"evidence_ids\": [\"...\"]}}"
            )
            return prompt, forbidden, sorted(vis_eids)

        pair_uid = f"micro_{subject_id}_{hadm_id}_{target['spec_id']}_{target['test_id']}_{target['test_seq']}"
        phases = [
            ("pre_release", t_minus, False),
            ("post_release", t_plus, True),
        ]
        if ev_idx == 0 and target["lag_h"] >= 12.0:
            t_ctrl_p = ct + timedelta(hours=target["lag_h"] * 0.65)
            if t_minus < t_ctrl_p < st:
                phases.append(("ctrl_unchanged_pending", t_ctrl_p, False))
            phases.append(("ctrl_unchanged_reported", st + timedelta(hours=10), True))

        for phase_name, cutoff, is_post in phases:
            p_txt, forb, vis_eids = render_micro(cutoff)
            items.append({
                "item_id": f"{pair_uid}__{phase_name}",
                "pair_uid": pair_uid,
                "domain": "microbiology",
                "phase": phase_name,
                "split": split_name,
                "subject_id": subject_id,
                "hadm_id": hadm_id,
                "target_eid": t_eid,
                "release_eid": r_eid,
                "cutoff": fmt_dt(cutoff),
                "charttime": fmt_dt(ct),
                "storetime": fmt_dt(st),
                "lag_h": target["lag_h"],
                "target_label": target["label"],
                "visible_eids": vis_eids,
                "forbidden_leak_tokens": forb,
                "prompt": p_txt,
                "gold": {
                    "event_id": t_eid,
                    "status": "reported" if is_post else "pending",
                    "positive": target["positive"] if is_post else None,
                    "organisms": target["orgs"] if is_post else [],
                    "evidence_ids": [t_eid, r_eid] if is_post else [t_eid],
                },
            })
    return items


def build_med_lifecycle_probes(
    subject_id: str,
    split_name: str,
    pt: Dict[str, str],
    adms_by_id: Dict[str, Dict[str, str]],
    subj_poe_meds: List[Dict[str, Any]],
    rng: random.Random,
    max_per_patient: int = 4,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Order-instance causal lifecycle tracking with full causal chain up to cutoff (<=28 named events) and balanced open/discontinued targets."""
    stats = {"excluded_hold_hadms": 0, "excluded_dense_cutoffs": 0}
    by_hadm = defaultdict(list)
    for m in subj_poe_meds:
        if m["hadm_id"] in adms_by_id:
            by_hadm[m["hadm_id"]].append(m)

    candidates = []
    for hadm_id, evs in by_hadm.items():
        # Exclude admissions with Hold ('H') since semantics in POE are ambiguous/rare (only 10 rows total)
        if any(x["transaction_type"] == "H" for x in evs):
            stats["excluded_hold_hadms"] += 1
            continue
        evs.sort(key=lambda x: (x["ot"], x["poe_seq_int"], x["poe_id"]))
        # Keep ONLY valid named orders (New/Change with prescriptions drug name, or D/C referencing one)
        named_by_id: Dict[str, Dict[str, Any]] = {}
        clean_evs: List[Dict[str, Any]] = []
        for x in evs:
            tt = x["transaction_type"]
            if tt in ("New", "Change"):
                if x.get("drug_name"):
                    named_by_id[x["poe_id"]] = x
                    clean_evs.append(x)
            elif tt == "D/C":
                ref_id = x.get("discontinue_of_poe_id", "")
                if ref_id in named_by_id:
                    xc = dict(x)
                    xc["drug_name"] = named_by_id[ref_id]["drug_name"]
                    clean_evs.append(xc)

        for x in clean_evs:
            if x["transaction_type"] == "D/C":
                ref_id = x["discontinue_of_poe_id"]
                ref = named_by_id.get(ref_id)
                if not ref or ref["ot"] >= x["ot"]:
                    continue
                vis_post = [z for z in clean_evs if z["ot"] <= x["ot"] + timedelta(minutes=5)]
                # Keep full causal history without tail truncation; require <= 28 named events so zero truncation & zero missing priors!
                if len(vis_post) <= 28 and len(vis_post) >= 3:
                    candidates.append((hadm_id, clean_evs, x, ref))
                elif len(vis_post) > 28:
                    stats["excluded_dense_cutoffs"] += 1

    if not candidates:
        return [], stats

    rng.shuffle(candidates)
    # Build balanced pool of discontinued and open targets
    items: List[Dict[str, Any]] = []
    phrasing = int(subject_id) % 2
    used_cutoffs = set()

    for hadm_id, clean_evs, dc_ev, target_ev in candidates:
        if len(items) >= max_per_patient:
            break
        adm = adms_by_id[hadm_id]
        t_post = dc_ev["ot"] + timedelta(minutes=5)
        # Also prepare pre-D/C open timestamp (strictly before dc_ev["ot"])
        delta_s = (dc_ev["ot"] - target_ev["ot"]).total_seconds()
        t_pre = target_ev["ot"] + timedelta(seconds=max(60, int(delta_s * 0.45)))
        if t_pre >= dc_ev["ot"]:
            t_pre = dc_ev["ot"] - timedelta(seconds=10)

        def make_med_probe(cutoff: datetime, query_ev: Dict[str, Any], phase_tag: str) -> Optional[Dict[str, Any]]:
            vis_evs = [z for z in clean_evs if z["ot"] <= cutoff]
            if query_ev["poe_id"] not in {z["poe_id"] for z in vis_evs}:
                return None
            # Assign deterministic per-hadm/cutoff IDs
            prng = random.Random(_stable_seed(subject_id, hadm_id, fmt_dt(cutoff)))
            used_ids: Set[str] = set()
            id_map = {z["poe_id"]: _rand_eid(prng, "M", used_ids) for z in vis_evs}

            instances: Dict[str, Dict[str, Any]] = {}
            lines = []
            for z in vis_evs:
                mid = id_map[z["poe_id"]]
                tt = z["transaction_type"]
                if tt == "New":
                    instances[z["poe_id"]] = {"mid": mid, "drug": z["drug_name"], "status": "open"}
                    lines.append(f"[{mid}] {fmt_dt(z['ot'])} 新开药嘱：{z['drug_name']} {z['dose_str']}".strip())
                elif tt == "Change":
                    ref_p = z.get("discontinue_of_poe_id", "")
                    ref_mid = id_map.get(ref_p)
                    if ref_p in instances:
                        instances[ref_p]["status"] = "discontinued"
                    instances[z["poe_id"]] = {"mid": mid, "drug": z["drug_name"], "status": "open"}
                    ref_note = f"（变更替代原订单 [{ref_mid}]）" if ref_mid else ""
                    lines.append(f"[{mid}] {fmt_dt(z['ot'])} 变更药嘱{ref_note}：{z['drug_name']} {z['dose_str']}".strip())
                elif tt == "D/C":
                    ref_p = z.get("discontinue_of_poe_id", "")
                    ref_mid = id_map.get(ref_p)
                    if ref_p in instances:
                        instances[ref_p]["status"] = "discontinued"
                    lines.append(f"[{mid}] {fmt_dt(z['ot'])} 停用医嘱 (D/C)：明确停止原药嘱 [{ref_mid}]（{z['drug_name']}）")

            open_mids = sorted([v["mid"] for v in instances.values() if v["status"] == "open"])
            dc_mids = sorted([v["mid"] for v in instances.values() if v["status"] == "discontinued"])
            q_mid = id_map[query_ev["poe_id"]]
            q_status = instances[query_ev["poe_id"]]["status"]
            sibling_open_mids = sorted([
                v["mid"] for k_p, v in instances.items()
                if k_p != query_ev["poe_id"] and v["status"] == "open" and v["drug"].lower() == query_ev["drug_name"].lower()
            ])
            future_poe_ids = [z["poe_id"] for z in clean_evs if z["ot"] > cutoff]

            hdr = _patient_header(pt, adm, cutoff, phrasing)
            body = "\n".join(lines)
            prompt = (
                f"{hdr}\n"
                f"【截至截断时刻的完整药嘱操作流水（每个方括号 ID 代表独立药嘱订单实例；停用旧订单不代表同药名的新开订单停用）】\n"
                f"{body}\n\n"
                f"【药嘱实例状态追踪任务】\n"
                f"请严格仅依据截至 {fmt_dt(cutoff)} 的上述完整药嘱流，列出当前仍在生效的订单实例 ID 列表（open_medication_orders）"
                f"与已被明确停止/替代的订单实例 ID 列表（discontinued_order_instances），"
                f"并判断目标订单 [{q_mid}]（{query_ev['drug_name']}）的实例状态（\"open\" 或 \"discontinued\"）。\n"
                f"请只输出一行合法 JSON，包含全部 4 个键（不要额外说明或 markdown）：\n"
                f"{{\"open_medication_orders\": [\"M...\"], \"discontinued_order_instances\": [\"M...\"], \"target_order_id\": \"{q_mid}\", \"target_status\": \"open\" | \"discontinued\"}}"
            )
            uid = f"med_{subject_id}_{hadm_id}_{query_ev['poe_id']}_{phase_tag}"
            return {
                "item_id": uid,
                "pair_uid": f"med_{subject_id}_{hadm_id}_{target_ev['poe_id']}",
                "domain": "medication",
                "phase": phase_tag,
                "split": split_name,
                "subject_id": subject_id,
                "hadm_id": hadm_id,
                "target_eid": q_mid,
                "cutoff": fmt_dt(cutoff),
                "target_drug": query_ev["drug_name"],
                "same_drug_reordered_open": (q_status == "discontinued" and len(sibling_open_mids) > 0),
                "sibling_open_ids": sibling_open_mids,
                "visible_eids": sorted(id_map.values()),
                "forbidden_leak_tokens": future_poe_ids,
                "prompt": prompt,
                "gold": {
                    "open_medication_orders": open_mids,
                    "discontinued_order_instances": dc_mids,
                    "target_order_id": q_mid,
                    "target_status": q_status,
                },
            }

        # Pair post_dc (discontinued) with EITHER sibling_still_open (if same drug open) OR pre_dc_open
        key_post = (hadm_id, fmt_dt(t_post), target_ev["poe_id"])
        if key_post in used_cutoffs:
            continue
        used_cutoffs.add(key_post)
        it_post = make_med_probe(t_post, target_ev, "post_dc")
        if it_post:
            items.append(it_post)
            if len(items) < max_per_patient:
                # Find whether there is an open same-drug sibling at t_post, else emit pre_dc open control
                if it_post["same_drug_reordered_open"]:
                    sib_poe = next(
                        (z for z in clean_evs if z["ot"] <= t_post
                         and z["transaction_type"] in ("New", "Change")
                         and z["poe_id"] != target_ev["poe_id"]
                         and z["drug_name"].lower() == target_ev["drug_name"].lower()
                         and not any(d["transaction_type"] in ("D/C", "Change") and d.get("discontinue_of_poe_id") == z["poe_id"] and d["ot"] <= t_post for d in clean_evs)),
                        None
                    )
                    if sib_poe:
                        it_sib = make_med_probe(t_post, sib_poe, "sibling_still_open")
                        if it_sib:
                            items.append(it_sib)
                            continue
                it_pre = make_med_probe(t_pre, target_ev, "pre_dc_open")
                if it_pre:
                    items.append(it_pre)

    return items, stats


def audit_zero_future_leaks(all_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Strict leak + shortcut audit across 100% of built probes."""
    failures = []
    shortcut_phrases = ["尚未收到结果", "尚无最终发布报告", "报告尚未发布", "discontinued_by_poe_id", "___"]
    for it in all_items:
        p = it["prompt"]
        for ph in shortcut_phrases:
            if ph in p:
                failures.append((it["item_id"], f"shortcut_or_forbidden_phrase:{ph}"))
        if it["domain"] in ("lab", "microbiology", "lab_panel_state"):
            if "对应 [" in p:
                failures.append((it["item_id"], "forbidden_pointer_crutch:对应 ["))
        if it["domain"] == "lab_panel_state":
            for tok in it.get("forbidden_leak_tokens", []):
                if tok and tok.startswith("R") and tok in p:
                    failures.append((it["item_id"], f"release_eid_present:{tok}"))
            for lbl, ct_s in it.get("pending_signatures", []):
                rel_sig = f"检验报告发布：{lbl}（采样时间 {ct_s}）"
                if rel_sig in p:
                    failures.append((it["item_id"], f"pending_release_signature_present:{rel_sig}"))
        if it["domain"] in ("lab", "microbiology") and it["phase"] in ("pre_release", "ctrl_unchanged_pending"):
            for tok in it.get("forbidden_leak_tokens", []):
                if tok and tok == it.get("release_eid") and tok in p:
                    failures.append((it["item_id"], f"release_eid_present:{tok}"))
            if it["domain"] == "lab" and it.get("target_label") and it.get("charttime"):
                rel_sig = f"检验报告发布：{it['target_label']}（采样时间 {it['charttime']}）"
                if rel_sig in p:
                    failures.append((it["item_id"], f"target_release_signature_present:{rel_sig}"))
            if it["domain"] == "microbiology" and it.get("target_label") and it.get("charttime"):
                rel_sig = f"微生物最终报告发布：{it['target_label']}（送检时间 {it['charttime']}）"
                if rel_sig in p:
                    failures.append((it["item_id"], f"target_release_signature_present:{rel_sig}"))
            for ln in p.splitlines():
                if f"[{it['target_eid']}]" in ln and ("报告发布" in ln or "=" in ln or "检出菌株" in ln):
                    failures.append((it["item_id"], f"target_line_contains_result:{ln}"))
        elif it["domain"] == "medication":
            for fid in it.get("forbidden_leak_tokens", []):
                if fid and fid in p:
                    failures.append((it["item_id"], f"future_poe_id:{fid}"))
    return {"checked": len(all_items), "failures_count": len(failures), "failures": failures[:10]}


def verify_b1_future_perturbation(
    patients_by_id: Dict[str, Dict[str, str]],
    adms_by_subj: Dict[str, Dict[str, Dict[str, str]]],
    labs_by_subj: Dict[str, List[Dict[str, Any]]],
    micro_raw: List[Dict[str, str]],
    med_by_subj: Dict[str, List[Dict[str, Any]]],
    dev_pids: Set[str],
    seed: int,
) -> Dict[str, Any]:
    """Property B1 test: mutate future fields AFTER cutoff and assert byte-identical pre-release / pre-D/C prompts."""
    sample_pids = sorted(dev_pids)[:5]
    tested = 0
    mismatches = []
    micro_by_subj = defaultdict(list)
    for r in micro_raw:
        micro_by_subj[r["subject_id"]].append(r)

    for pid in sample_pids:
        pt = patients_by_id[pid]
        adms = adms_by_subj[pid]
        orig_labs = build_lab_probes(pid, "b1", pt, adms, labs_by_subj[pid], med_by_subj[pid], random.Random(seed + int(pid)))
        for it in orig_labs:
            if it["phase"] not in ("pre_release", "ctrl_unchanged_pending"):
                continue
            cut_dt = parse_dt(it["cutoff"])
            pert_labs = []
            for x in labs_by_subj[pid]:
                xc = dict(x)
                if x["st"] > cut_dt:
                    # Keep stratified-sampling bucket (flag) constant so the same pair ID is picked,
                    # while scrambling every future value/unit/text after cutoff.
                    xc["valuenum"] = float(x["valuenum"]) + 777.0
                    xc["raw_value"] = f"{xc['valuenum']}"
                    xc["val_str"] = f"{xc['valuenum']} TEST"
                pert_labs.append(xc)
            new_labs = build_lab_probes(pid, "b1", pt, adms, pert_labs, med_by_subj[pid], random.Random(seed + int(pid)))
            matched = next((y for y in new_labs if y["item_id"] == it["item_id"]), None)
            tested += 1
            if not matched or matched["prompt"] != it["prompt"]:
                mismatches.append(it["item_id"])

        orig_lab_state = build_lab_panel_state_probes(pid, "b1", pt, adms, labs_by_subj[pid])
        for it in orig_lab_state:
            cut_dt = parse_dt(it["cutoff"])
            pert_labs_s = []
            for x in labs_by_subj[pid]:
                xc = dict(x)
                if x["st"] > cut_dt:
                    xc["valuenum"] = float(x["valuenum"]) + 777.0
                    xc["raw_value"] = f"{xc['valuenum']}"
                    xc["val_str"] = f"{xc['valuenum']} TEST"
                    xc["flag"] = "abnormal" if x["flag"] == "unflagged" else "unflagged"
                    xc["flag_cn"] = "异常" if xc["flag"] == "abnormal" else "未标异常"
                pert_labs_s.append(xc)
            new_lab_state = build_lab_panel_state_probes(pid, "b1", pt, adms, pert_labs_s)
            matched = next((y for y in new_lab_state if y["item_id"] == it["item_id"]), None)
            tested += 1
            if not matched or matched["prompt"] != it["prompt"]:
                mismatches.append(it["item_id"])

        orig_micro = build_micro_probes(pid, "b1", pt, adms, micro_by_subj[pid], med_by_subj[pid], random.Random(seed + int(pid)))
        for it in orig_micro:
            if it["phase"] not in ("pre_release", "ctrl_unchanged_pending"):
                continue
            cut_dt = parse_dt(it["cutoff"])
            pert_micro = []
            for r in micro_by_subj[pid]:
                rc = dict(r)
                st_r = parse_dt(r.get("storetime"))
                if st_r and st_r > cut_dt and (r.get("org_name") or "").strip():
                    rc["org_name"] = "PERTURBED_ORGANISM_XYZ"
                pert_micro.append(rc)
            new_micro = build_micro_probes(pid, "b1", pt, adms, pert_micro, med_by_subj[pid], random.Random(seed + int(pid)))
            matched = next((y for y in new_micro if y["item_id"] == it["item_id"]), None)
            tested += 1
            if not matched or matched["prompt"] != it["prompt"]:
                mismatches.append(it["item_id"])

        orig_med, _ = build_med_lifecycle_probes(pid, "b1", pt, adms, med_by_subj[pid], random.Random(seed + int(pid)))
        max_med_ot = max((m["ot"] for m in med_by_subj[pid]), default=None)
        for it in orig_med:
            cut_dt = parse_dt(it["cutoff"])
            # 1) Mutate all future medication orders strictly after cutoff + append an extra future New order
            pert_meds = []
            for m in med_by_subj[pid]:
                mc = dict(m)
                if m["ot"] > cut_dt:
                    mc["dose_str"] = "999MG PERTURBED"
                    mc["desc"] = "PERTURBED_FUTURE_ORDER"
                    if m["transaction_type"] in ("New", "Change") and m.get("drug_name"):
                        mc["drug_name"] = f"PERTURBED_DRUG_{m['poe_id']}"
                pert_meds.append(mc)
            if max_med_ot is not None:
                pert_meds.append({
                    "poe_id": "FUTURE_PERTURB_999",
                    "poe_seq_int": 999999,
                    "hadm_id": it["hadm_id"],
                    "ot": max(cut_dt, max_med_ot) + timedelta(hours=1),
                    "order_type": "Medications",
                    "transaction_type": "New",
                    "discontinue_of_poe_id": "",
                    "drug_name": "PERTURBED_EXTRA_MED",
                    "dose_str": "500MG IV",
                    "desc": "New PERTURBED_EXTRA_MED 500MG IV",
                })
            new_med, _ = build_med_lifecycle_probes(pid, "b1", pt, adms, pert_meds, random.Random(seed + int(pid)))
            matched = next((y for y in new_med if y["item_id"] == it["item_id"]), None)
            tested += 1
            if not matched or matched["prompt"] != it["prompt"]:
                mismatches.append(it["item_id"])
            # 2) For post_dc / sibling_still_open (where dc_ev <= cut_dt), also assert hard future truncation invariance
            if it["phase"] != "pre_dc_open":
                trunc_meds = [m for m in med_by_subj[pid] if m["ot"] <= cut_dt]
                new_trunc, _ = build_med_lifecycle_probes(
                    pid, "b1", pt, adms, trunc_meds, random.Random(seed + int(pid)), max_per_patient=999
                )
                matched_t = next((y for y in new_trunc if y["item_id"] == it["item_id"]), None)
                tested += 1
                if not matched_t or matched_t["prompt"] != it["prompt"]:
                    mismatches.append(f"{it['item_id']}_trunc")

    return {"b1_tested_items": tested, "b1_mismatches": len(mismatches), "mismatch_ids": mismatches[:5]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mimic-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=20261413)
    ap.add_argument("--dev-patients", type=int, default=25)
    args = ap.parse_args()

    hosp = Path(args.mimic_dir)
    if (hosp / "hosp").exists():
        hosp = hosp / "hosp"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    patients = read_gz_csv(hosp / "patients.csv.gz")
    admissions = read_gz_csv(hosp / "admissions.csv.gz")
    d_labitems = {r["itemid"]: r for r in read_gz_csv(hosp / "d_labitems.csv.gz")}
    lab_raw = read_gz_csv(hosp / "labevents.csv.gz")
    micro_raw = read_gz_csv(hosp / "microbiologyevents.csv.gz")
    poe_raw = read_gz_csv(hosp / "poe.csv.gz")
    rx_raw = read_gz_csv(hosp / "prescriptions.csv.gz")

    all_pids = sorted({r["subject_id"] for r in patients})
    rng_split = random.Random(args.seed)
    shuffled_pids = list(all_pids)
    rng_split.shuffle(shuffled_pids)
    dev_pids = set(shuffled_pids[: args.dev_patients])
    test_pids = set(shuffled_pids[args.dev_patients :])

    pt_by_id = {r["subject_id"]: r for r in patients}
    adms_by_subj = defaultdict(dict)
    for a in admissions:
        adms_by_subj[a["subject_id"]][a["hadm_id"]] = a

    labs_by_subj, lab_filter_stats = preprocess_labs(lab_raw, d_labitems, adms_by_subj)

    rx_by_poe = defaultdict(list)
    for r in rx_raw:
        if r.get("poe_id"):
            rx_by_poe[r["poe_id"]].append(r)

    med_by_subj = defaultdict(list)
    med_raw_stats = {"total_poe_meds": 0, "named_new_change": 0, "unnamed_dropped": 0}
    for r in poe_raw:
        if r.get("order_type") not in ("Medications", "IV therapy"):
            continue
        med_raw_stats["total_poe_meds"] += 1
        ot = parse_dt(r.get("ordertime"))
        if not ot or not r.get("hadm_id"):
            continue
        rx_rows = rx_by_poe.get(r["poe_id"], [])
        main_rows = [x for x in rx_rows if x.get("drug_type") == "MAIN"] or rx_rows
        drugs, doses = [], []
        for mr in main_rows:
            d = (mr.get("drug") or "").strip()
            if d and d not in drugs:
                drugs.append(d)
            dv = (mr.get("dose_val_rx") or "").strip()
            du = (mr.get("dose_unit_rx") or "").strip()
            rt = (mr.get("route") or "").strip()
            ds = " ".join(p for p in [f"{dv}{du}".strip(), rt] if p)
            if ds and ds not in doses:
                doses.append(ds)
        drug_name = " + ".join(drugs[:2])
        if r.get("transaction_type") in ("New", "Change") and not drug_name:
            med_raw_stats["unnamed_dropped"] += 1
            continue
        if drug_name:
            med_raw_stats["named_new_change"] += 1
        dose_str = "; ".join(doses[:2])
        try:
            seq_i = int(r.get("poe_seq") or 0)
        except ValueError:
            seq_i = 0
        med_by_subj[r["subject_id"]].append({
            "poe_id": r["poe_id"],
            "poe_seq_int": seq_i,
            "hadm_id": r["hadm_id"],
            "ot": ot,
            "order_type": r["order_type"],
            "transaction_type": r.get("transaction_type", ""),
            "discontinue_of_poe_id": r.get("discontinue_of_poe_id", ""),
            "drug_name": drug_name,
            "dose_str": dose_str,
            "desc": f"{r.get('transaction_type')} {drug_name} {dose_str}".strip(),
        })

    micro_by_subj = defaultdict(list)
    for r in micro_raw:
        micro_by_subj[r["subject_id"]].append(r)

    dev_items, test_items = [], []
    med_excl_agg = defaultdict(int)
    for pid in all_pids:
        sp = "demo_dev" if pid in dev_pids else "demo_test"
        prng = random.Random(args.seed + int(pid))
        pt = pt_by_id[pid]
        adms = adms_by_subj[pid]
        p_labs = build_lab_probes(pid, sp, pt, adms, labs_by_subj[pid], med_by_subj[pid], prng)
        p_lab_state = build_lab_panel_state_probes(pid, sp, pt, adms, labs_by_subj[pid])
        p_micro = build_micro_probes(pid, sp, pt, adms, micro_by_subj[pid], med_by_subj[pid], prng)
        p_med, mst = build_med_lifecycle_probes(pid, sp, pt, adms, med_by_subj[pid], prng)
        for k, v in mst.items():
            med_excl_agg[k] += v
        target_list = dev_items if sp == "demo_dev" else test_items
        target_list.extend(p_labs + p_lab_state + p_micro + p_med)

    audit = audit_zero_future_leaks(dev_items + test_items)
    if audit["failures_count"] > 0:
        raise RuntimeError(f"LEAK_AUDIT_FAILED: {audit}")

    b1_check = verify_b1_future_perturbation(pt_by_id, adms_by_subj, labs_by_subj, micro_raw, med_by_subj, dev_pids, args.seed)
    if b1_check["b1_mismatches"] > 0:
        raise RuntimeError(f"B1_PERTURBATION_FAILED: {b1_check}")

    def write_jsonl(path: Path, rows: List[Dict[str, Any]]):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dev_path = out_dir / "mimic_demo_dev_probes.jsonl"
    test_path = out_dir / "mimic_demo_test_probes.jsonl"
    write_jsonl(dev_path, dev_items)
    write_jsonl(test_path, test_items)

    def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        by_dom = defaultdict(int)
        subjs = defaultdict(set)
        med_tgt = defaultdict(int)
        for r in rows:
            by_dom[f"{r['domain']}:{r['phase']}"] += 1
            subjs[r["domain"]].add(r["subject_id"])
            if r["domain"] == "medication":
                med_tgt[r["gold"]["target_status"]] += 1
        return {
            "total_items": len(rows),
            "unique_patients": len({r["subject_id"] for r in rows}),
            "counts_by_domain_phase": dict(sorted(by_dom.items())),
            "med_target_balance": dict(med_tgt),
            "patients_by_domain": {k: len(v) for k, v in sorted(subjs.items())},
        }

    manifest = {
        "seed": args.seed,
        "total_patients": len(all_pids),
        "dev_patients": sorted(dev_pids),
        "test_patients": sorted(test_pids),
        "lab_filter_stats": lab_filter_stats,
        "med_raw_stats": med_raw_stats,
        "med_probe_exclusions": dict(med_excl_agg),
        "leak_audit": audit,
        "b1_perturbation_audit": b1_check,
        "demo_dev_summary": summarize(dev_items),
        "demo_test_summary": summarize(test_items),
        "dev_sha256": hashlib.sha256(dev_path.read_bytes()).hexdigest(),
        "test_sha256": hashlib.sha256(test_path.read_bytes()).hexdigest(),
    }
    (out_dir / "mimic_demo_split_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("dev_patients", "test_patients")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
