# -*- coding: utf-8 -*-
"""3-Arm Privacy-Audited Blind Clinical Evaluation Packager & Statistical Scorer.

Compares three groups (25 stays per arm by default, total 75 stays):
  1) DIRECT-32B     (s5_ext/direct_32b, filtered on ys against folds 2-7 for 0 rare 30-grams & 0 pattern hits)
  2) v0.3.4_s5r1    (s5_r1 Synth-Exported final2k_v15, already 0 rare 30-grams against folds 2-7)
  3) v0.3.7_s5r2    (s5_r2 Synth-Exported final2k_v17, already 0 rare 30-grams against folds 2-7)

Surface normalization removes identifying headers/placeholders and Markdown syntax uniformly
across all arms while preserving clinical metadata (sex, age, department, relative days, HH:MM).
The sealed arm key is written strictly under sealed_do_not_send_to_ai/ so blind raters remain naive.
"""
import argparse
import collections
import datetime as dt
import hashlib
import json
import math
import os
import random
import re
import sys

try:
    from s5_common import setup_paths
    setup_paths()
except ImportError:
    pass


DEFAULT_FOLD27_REFS = [f"/home/weify/pyt/data/deid_run9_fold{k}.jsonl" for k in range(2, 8)]
ARM_ORDER = ("DIRECT-32B", "v0.3.4_s5r1", "v0.3.7_s5r2")
PAIRED3_ARM_ORDER = ("direct_matched", "v04_script_only", "v04_full")
DIM_COLS = (
    "dim1_structure",
    "dim2_temporal_consistency",
    "dim3_diagnosis_evidence",
    "dim4_clinical_appropriateness",
    "dim5_narrative_richness",
)
_AGE_NUM_RE = re.compile(r"(\d{1,3})\s*岁")
_ABS_DATE_RE = re.compile(r"(20\d{2})[-/年](\d{1,2})[-/月](\d{1,2})日?")
_DEID_TOKEN_RE = re.compile(
    r"\[(?:本院|患者|床号|住院号|姓名|医院)\]|"
    r"(?:^|(?<=[\s　]))(?:姓名|床号|住院号|病案号)[:：][^\s　\n]{0,30}[\s　]*|"
    r"(?:第\s*\d+\s*次\s*)?入\s+院\s+记\s+录"
)
_BARE_TITLE_LINE_RE = re.compile(
    r"^(?:入院记录|首次病程记录|上级医师查房记录|术前小结|手术记录|术后首次病程记录|日常病程记录|病程记录)$"
)
_BARE_DS_LINE_RE = re.compile(r"^出院记录$")
_MD_BOLD_RE = re.compile(r"\*\*([^\n*]{1,120}?)\*\*|__([^\n_]{1,120}?)__")
_MD_HEADING_RE = re.compile(r"^#{1,6}\s*")
_MD_BULLET_RE = re.compile(r"^[-*]\s+(?=\S)")

FORBIDDEN_SURFACE_LEAK_TOKENS = (
    "MC2026",
    "D32S0",
    "S52-",
    "S5-2",
    "V04H-",
    "V04P-",
    "PAIR_",
    "v0.4",
    "direct_matched",
    "v04_script_only",
    "v04_full",
    "route_ab",
    "route_b",
    "route_a_only",
    "MedCourse",
    "DIRECT-32B",
    "v0.3.4",
    "v0.3.7",
    "[患者]",
    "[本院]",
    "**",
    "\u00b7",
)


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _iter_fold_records(paths):
    for p in paths:
        if p and os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)


def _assert_no_fold9(paths):
    for p in paths or ():
        if p and "fold9" in str(p).lower():
            raise ValueError(f"FORBIDDEN_FOLD9_PATH: {p}")


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_hr_doc(doc):
    dt_v = (doc.get("doc_type") or "").lower()
    role = (doc.get("role") or "").upper()
    cn = doc.get("doc_type_cn") or ""
    return role == "HR" or dt_v == "hospital_record" or cn == "入院记录"


def _is_ds_doc(doc):
    dt_v = (doc.get("doc_type") or "").lower()
    role = (doc.get("role") or "").upper()
    cn = doc.get("doc_type_cn") or ""
    return role == "DS" or dt_v == "discharge_summary" or cn == "出院记录"


def _doc_label(doc):
    if _is_hr_doc(doc):
        return "入院记录"
    if _is_ds_doc(doc):
        return "出院记录"
    role = (doc.get("role") or "").upper()
    return {
        "FP": "首次病程记录",
        "SUP": "上级医师查房记录",
        "PRE": "术前小结",
        "OP": "手术记录",
        "POST": "术后首次病程记录",
        "DAILY": "日常病程记录",
    }.get(role, doc.get("doc_type_cn") or "日常病程记录")


def _classify_stratum(adm):
    docs = adm.get("docs") or []
    txt = "\n".join(d.get("text") or "" for d in docs)
    meta = adm.get("meta") or {}
    dept = str(meta.get("dept") or "")
    age = meta.get("age")
    if age is None:
        m = _AGE_NUM_RE.search(txt[:400])
        age = int(m.group(1)) if m else 50
    if (isinstance(age, (int, float)) and age < 14) or any(
        w in (dept + txt[:600]) for w in ("儿科", "产科", "妊娠", "剖宫产", "肿瘤", "化疗", "Z51")
    ):
        return "special_pop"
    if any(w in txt[:1200] for w in ("心肌梗死", "心力衰竭", "脑梗死", "急性胰腺炎", "呼吸衰竭", "重症", "ICU", "休克")):
        return "acute_critical"
    if any((d.get("role") or "").upper() in ("PRE", "POST") for d in docs) or "外科" in dept:
        return "surgery"
    return "internal_med"


def _parse_base_date(adm):
    meta_d = (adm.get("meta") or {}).get("admit_date") or ""
    candidates = []
    for txt in [meta_d] + [(d.get("text") or "")[:600] for d in (adm.get("docs") or [])[:2]]:
        for m in _ABS_DATE_RE.finditer(txt):
            try:
                candidates.append(dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
            except ValueError:
                pass
    return candidates[0] if candidates else None


def _clean_doc_text(raw_text, doc_label, base_date):
    raw = (raw_text or "").replace("\r\n", "\n").replace("\u00b7", "-")
    raw = _MD_BOLD_RE.sub(lambda m: m.group(1) if m.group(1) is not None else m.group(2), raw)
    raw = raw.replace("**", "").replace("__", "")

    def _rel_date_repl(m):
        if base_date is None:
            return "[日期已隐去]"
        try:
            cur = dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            delta = (cur - base_date).days
            if -30 <= delta <= 90:
                return f"[入院第+{delta}天]" if delta >= 0 else f"[入院前{abs(delta)}天]"
        except ValueError:
            pass
        return "[日期已隐去]"

    cleaned = []
    for idx, ln in enumerate(raw.splitlines()):
        ln = _MD_HEADING_RE.sub("", ln.strip())
        ln = _MD_BULLET_RE.sub("", ln)
        ln = _DEID_TOKEN_RE.sub("", ln)
        ln = _ABS_DATE_RE.sub(_rel_date_repl, ln)
        ln = re.sub(r"[ \t]{2,}", " ", ln).strip()
        ln = re.sub(r"^[\s　]+", "", ln)
        if not ln:
            continue
        if not cleaned and (_BARE_TITLE_LINE_RE.match(ln) or (_BARE_DS_LINE_RE.match(ln) and doc_label == "出院记录")):
            continue
        cleaned.append(ln)
    return "\n".join(cleaned)


def render_blind_stay(adm, blind_id):
    """Render an admission into a uniform surface-neutral plain-text clinical chart."""
    orig_docs = list(adm.get("docs") or [])
    last_known_day = -1
    order_pairs = []
    for orig_idx, d in enumerate(orig_docs):
        raw_dy = d.get("day_offset")
        if raw_dy is not None:
            last_known_day = int(raw_dy)
            sort_dy = int(raw_dy)
        else:
            sort_dy = max(0, last_known_day)
        order_pairs.append((sort_dy, orig_idx, d))
    order_pairs.sort(key=lambda x: (x[0], int(x[2].get("k") if x[2].get("k") is not None else x[1])))

    base_date = _parse_base_date(adm)
    lines = [
        "=" * 68,
        f"病历编号：{blind_id}（共 {len(order_pairs)} 篇文书）",
        "=" * 68,
    ]
    for idx, (_, _, d) in enumerate(order_pairs):
        raw_dy = d.get("day_offset")
        day_lbl = f"住院第 {int(raw_dy)} 天" if raw_dy is not None else "住院日：未标注"
        label = _doc_label(d)
        lines.append(f"--- 文书 {idx + 1}（{day_lbl} | {label}）---")
        body = _clean_doc_text(d.get("text") or "", label, base_date)
        if body:
            lines.append(body)
    return "\n\n".join(lines) + "\n"


def _privacy_filter_adms(adms, real_fold_paths):
    """Enforce pattern_hits == 0 and zero rare 30-grams against real reference folds."""
    from medcourse.synth_export import pattern_hits, rare_span_counts

    clean_pat = [a for a in adms if not any(pattern_hits(a).values())]
    if not real_fold_paths:
        return clean_pat, {"pattern_dropped": len(adms) - len(clean_pat), "rare30_dropped": 0, "after_rare30": 0}
    rare_map, _ = rare_span_counts(clean_pat, _iter_fold_records(real_fold_paths), grams=(30,), k=11)
    r30 = rare_map.get(30, {})
    kept = [a for a in clean_pat if r30.get(a.get("admission_id"), 0) == 0]
    _, after_stats = rare_span_counts(kept, _iter_fold_records(real_fold_paths), grams=(30,), k=11)
    after_rare = int(after_stats.get("g30_candidates_with_rare", -1))
    if after_rare != 0:
        raise RuntimeError(f"POST_FILTER_RARE30_NONZERO: {after_stats}")
    return kept, {
        "input_n": len(adms),
        "pattern_dropped": len(adms) - len(clean_pat),
        "rare30_dropped": len(clean_pat) - len(kept),
        "kept_n": len(kept),
        "after_rare30": after_rare,
    }


def _sample_three_arms(pools_by_arm, per_arm=25, seed=20261124):
    """Sample disjoint per_arm cases per arm and permute in balanced 5-case-per-arm blocks."""
    if per_arm % 5 != 0:
        raise ValueError("per_arm must be divisible by 5 for 5 balanced groups")
    rng = random.Random(seed)
    c_d32 = list(pools_by_arm["DIRECT-32B"])
    c_v34 = list(pools_by_arm["v0.3.4_s5r1"])
    c_v37 = list(pools_by_arm["v0.3.7_s5r2"])
    rng.shuffle(c_d32)
    rng.shuffle(c_v34)
    rng.shuffle(c_v37)

    if len(c_d32) < per_arm:
        raise RuntimeError(f"Insufficient privacy-clean DIRECT-32B stays: {len(c_d32)} < {per_arm}")

    picked_v37 = c_v37[:per_arm]
    if len(picked_v37) < per_arm:
        raise RuntimeError(f"Insufficient v0.3.7 stays: {len(picked_v37)} < {per_arm}")
    used_s5_ids = {str(a.get("admission_id")) for a in picked_v37}

    picked_v34 = [a for a in c_v34 if str(a.get("admission_id")) not in used_s5_ids][:per_arm]
    if len(picked_v34) < per_arm:
        raise RuntimeError(f"Insufficient disjoint v0.3.4 stays: {len(picked_v34)} < {per_arm}")

    picked_d32 = c_d32[:per_arm]
    by_arm = {
        "DIRECT-32B": picked_d32,
        "v0.3.4_s5r1": picked_v34,
        "v0.3.7_s5r2": picked_v37,
    }

    n_groups = 5
    chunk = per_arm // n_groups
    ordered_items = []
    for g_idx in range(n_groups):
        block = []
        for arm in ARM_ORDER:
            for adm in by_arm[arm][g_idx * chunk:(g_idx + 1) * chunk]:
                block.append((arm, g_idx + 1, adm))
        rng.shuffle(block)
        ordered_items.extend(block)
    return ordered_items


def _audit_blind_texts(texts_map):
    leaks = []
    for fname, txt in texts_map.items():
        for tok in FORBIDDEN_SURFACE_LEAK_TOKENS:
            if tok in txt:
                leaks.append((fname, tok))
    if leaks:
        raise RuntimeError(f"SURFACE_LEAK_DETECTED: {leaks[:10]}")


def build_blind_pack(pools_by_arm, out_dir, per_arm=25, seed=20261124, filter_stats=None):
    ordered = _sample_three_arms(pools_by_arm, per_arm=per_arm, seed=seed)
    cases_dir = os.path.join(out_dir, "cases")
    groups_dir = os.path.join(out_dir, "groups")
    batches_dir = os.path.join(out_dir, "batches")
    sealed_dir = os.path.join(out_dir, "sealed_do_not_send_to_ai")
    for d in (cases_dir, groups_dir, batches_dir, sealed_dir):
        os.makedirs(d, exist_ok=True)

    rendered = []
    key_rows = []
    texts_audit = {}
    for idx, (arm, g_idx, adm) in enumerate(ordered, 1):
        cid = f"CASE_{idx:03d}"
        txt = render_blind_stay(adm, cid)
        texts_audit[f"cases/{cid}.txt"] = txt
        cpath = os.path.join(cases_dir, f"{cid}.txt")
        with open(cpath, "w", encoding="utf-8") as f:
            f.write(txt)
        rendered.append((cid, g_idx, txt))
        key_rows.append({
            "case_id": cid,
            "group_idx": g_idx,
            "batch_idx": (idx - 1) // 5 + 1,
            "arm": arm,
            "orig_admission_id": str(adm.get("admission_id") or ""),
            "stratum": _classify_stratum(adm),
            "n_docs": len(adm.get("docs") or []),
            "rendered_chars": len(txt),
        })

    _audit_blind_texts(texts_audit)

    # Write 5 groups x 15 cases
    group_files = []
    for g_idx in range(1, 6):
        subset = [r for r in rendered if r[1] == g_idx]
        s_id, e_id = subset[0][0], subset[-1][0]
        gname = f"GROUP_{g_idx}_{s_id.replace('CASE_', 'CASE_')}_{e_id.replace('CASE_', '')}.txt"
        gpath = os.path.join(groups_dir, gname)
        body = "\n".join(r[2].rstrip() for r in subset) + "\n"
        with open(gpath, "w", encoding="utf-8") as f:
            f.write(body)
        group_files.append({"file": gname, "cases": [r[0] for r in subset], "sha256": _sha256_file(gpath)})

    # Write 15 batches x 5 cases
    batch_files = []
    n_batches = (len(rendered) + 4) // 5
    for b_idx in range(n_batches):
        subset = rendered[b_idx * 5:(b_idx + 1) * 5]
        s_id, e_id = subset[0][0], subset[-1][0]
        bname = f"BATCH_{b_idx + 1:02d}_{s_id}_{e_id.replace('CASE_', '')}.txt"
        bpath = os.path.join(batches_dir, bname)
        body = "\n".join(r[2].rstrip() for r in subset) + "\n"
        with open(bpath, "w", encoding="utf-8") as f:
            f.write(body)
        batch_files.append({"file": bname, "cases": [r[0] for r in subset], "sha256": _sha256_file(bpath)})

    manifest_obj = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_cases": len(rendered),
        "cases_per_group": len(rendered) // 5,
        "cases_per_batch": 5,
        "groups": group_files,
        "batches": batch_files,
    }
    man_path = os.path.join(out_dir, "BLIND75_MANIFEST.json")
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest_obj, f, ensure_ascii=False, indent=2)

    key_obj = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "seed": seed,
        "per_arm": per_arm,
        "arms": list(ARM_ORDER),
        "privacy_filter_stats": filter_stats or {},
        "mapping": key_rows,
    }
    key_path = os.path.join(sealed_dir, "SEALED_BLIND75_KEY.json")
    with open(key_path, "w", encoding="utf-8") as f:
        json.dump(key_obj, f, ensure_ascii=False, indent=2)
    key_sha = _sha256_file(key_path)
    with open(key_path + ".sha256", "w", encoding="utf-8") as f:
        f.write(f"{key_sha}  SEALED_BLIND75_KEY.json\n")
    return manifest_obj, key_obj


def _slot_and_pathway_of_s52(adm):
    aid = str(adm.get("admission_id") or "")
    slot_suffix = re.sub(r"^S52-route_[a-z_]+-", "", aid)
    pathway = slot_suffix.rsplit("-", 1)[0] if "-" in slot_suffix else slot_suffix
    return slot_suffix, pathway


def _round_robin_pick_s52(adms, need_n, rng, exclude_slots=None, prefer_new_pathways=None):
    exclude_slots = exclude_slots or set()
    prefer_new_pathways = prefer_new_pathways or set()
    by_pw = collections.defaultdict(list)
    for a in adms:
        slot_suffix, pw = _slot_and_pathway_of_s52(a)
        if slot_suffix in exclude_slots:
            continue
        by_pw[pw].append((slot_suffix, pw, a))
    for pw in by_pw:
        rng.shuffle(by_pw[pw])

    pw_new = [pw for pw in by_pw if pw not in prefer_new_pathways]
    pw_old = [pw for pw in by_pw if pw in prefer_new_pathways]
    rng.shuffle(pw_new)
    rng.shuffle(pw_old)
    pw_order = pw_new + pw_old

    picked = []
    used = set(exclude_slots)
    while len(picked) < need_n:
        progressed = False
        for pw in pw_order:
            while by_pw[pw]:
                slot_suffix, pwn, adm = by_pw[pw].pop(0)
                if slot_suffix not in used:
                    used.add(slot_suffix)
                    picked.append((slot_suffix, pwn, adm))
                    progressed = True
                    break
            if len(picked) >= need_n:
                break
        if not progressed:
            break
    return picked


def build_s52_blind_pack(route_ab_adms, route_b_adms, out_dir, per_arm=10, start_index=101, seed=20261125, filter_stats=None):
    """Build 20-case pathway-covered blind pack across S5-2_route_ab and S5-2_route_b."""
    rng = random.Random(seed)
    pick_ab = _round_robin_pick_s52(route_ab_adms, per_arm, rng)
    if len(pick_ab) < per_arm:
        raise RuntimeError(f"Insufficient S5-2 route_ab stays: {len(pick_ab)} < {per_arm}")
    used_slots = {s for s, _, _ in pick_ab}
    used_pws = {pw for _, pw, _ in pick_ab}

    pick_b = _round_robin_pick_s52(
        route_b_adms, per_arm, rng, exclude_slots=used_slots, prefer_new_pathways=used_pws
    )
    if len(pick_b) < per_arm:
        raise RuntimeError(f"Insufficient disjoint S5-2 route_b stays: {len(pick_b)} < {per_arm}")

    rng.shuffle(pick_ab)
    rng.shuffle(pick_b)
    # Partition into batches of 5 cases balancing both arms across pairs of batches
    ordered = []
    i_ab = i_b = 0
    total = per_arm * 2
    n_batches = (total + 4) // 5
    for b_idx in range(n_batches):
        need_ab = min(per_arm - i_ab, 3 if b_idx % 2 == 0 else 2)
        need_b = min(per_arm - i_b, 5 - need_ab)
        while need_ab + need_b < 5 and (i_ab + need_ab < per_arm or i_b + need_b < per_arm):
            if i_ab + need_ab < per_arm:
                need_ab += 1
            elif i_b + need_b < per_arm:
                need_b += 1
        blk = []
        for s, pw, adm in pick_ab[i_ab:i_ab + need_ab]:
            blk.append(("S5-2_route_ab", s, pw, adm))
        i_ab += need_ab
        for s, pw, adm in pick_b[i_b:i_b + need_b]:
            blk.append(("S5-2_route_b", s, pw, adm))
        i_b += need_b
        rng.shuffle(blk)
        ordered.extend(blk)

    cases_dir = os.path.join(out_dir, "cases")
    batches_dir = os.path.join(out_dir, "batches")
    sealed_dir = os.path.join(out_dir, "sealed_do_not_send_to_ai")
    for d in (cases_dir, batches_dir, sealed_dir):
        os.makedirs(d, exist_ok=True)

    rendered = []
    key_rows = []
    texts_audit = {}
    for idx, (arm, slot_suffix, pw, adm) in enumerate(ordered):
        cid = f"CASE_{start_index + idx:03d}"
        txt = render_blind_stay(adm, cid)
        texts_audit[f"cases/{cid}.txt"] = txt
        cpath = os.path.join(cases_dir, f"{cid}.txt")
        with open(cpath, "w", encoding="utf-8") as f:
            f.write(txt)
        rendered.append((cid, txt))
        key_rows.append({
            "case_id": cid,
            "batch_idx": idx // 5 + 1,
            "arm": arm,
            "pathway": pw,
            "slot_suffix": slot_suffix,
            "orig_admission_id": str(adm.get("admission_id") or ""),
            "stratum": _classify_stratum(adm),
            "n_docs": len(adm.get("docs") or []),
            "rendered_chars": len(txt),
        })

    _audit_blind_texts(texts_audit)

    batch_files = []
    for b_idx in range((len(rendered) + 4) // 5):
        subset = rendered[b_idx * 5:(b_idx + 1) * 5]
        s_id, e_id = subset[0][0], subset[-1][0]
        bname = f"BATCH_{b_idx + 1:02d}_{s_id}_{e_id.replace('CASE_', '')}.txt"
        bpath = os.path.join(batches_dir, bname)
        body = "\n".join(r[1].rstrip() for r in subset) + "\n"
        with open(bpath, "w", encoding="utf-8") as f:
            f.write(body)
        batch_files.append({"file": bname, "cases": [r[0] for r in subset], "sha256": _sha256_file(bpath)})

    all_path = os.path.join(out_dir, "ALL_20_BLIND_CASES.txt")
    with open(all_path, "w", encoding="utf-8") as f:
        f.write("\n".join(r[1].rstrip() for r in rendered) + "\n")

    manifest_obj = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_cases": len(rendered),
        "cases_per_batch": 5,
        "case_id_range": [rendered[0][0], rendered[-1][0]],
        "batches": batch_files,
        "all_cases_file": {"file": "ALL_20_BLIND_CASES.txt", "sha256": _sha256_file(all_path)},
    }
    man_path = os.path.join(out_dir, "BLIND20_MANIFEST.json")
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest_obj, f, ensure_ascii=False, indent=2)

    key_arms = ["S5-2_route_ab", "S5-2_route_b"]
    key_obj = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "seed": seed,
        "per_arm": per_arm,
        "start_index": start_index,
        "arms": key_arms,
        "distinct_pathways_covered": len({r["pathway"] for r in key_rows}),
        "privacy_filter_stats": filter_stats or {},
        "mapping": key_rows,
    }
    key_path = os.path.join(sealed_dir, "SEALED_S52_BLIND20_KEY.json")
    with open(key_path, "w", encoding="utf-8") as f:
        json.dump(key_obj, f, ensure_ascii=False, indent=2)
    key_sha = _sha256_file(key_path)
    with open(key_path + ".sha256", "w", encoding="utf-8") as f:
        f.write(f"{key_sha}  SEALED_S52_BLIND20_KEY.json\n")
    return manifest_obj, key_obj


def build_v04_vs_direct_pack(
    v04_adms,
    direct_adms,
    out_dir,
    exclude_direct_ids=None,
    n_v04=20,
    n_direct=10,
    start_index=201,
    seed=20261126,
    filter_stats=None,
):
    """Build 30-case simultaneous blind pack: 20 v0.4_hybrid + 10 unseen DIRECT-32B."""
    excl = set(exclude_direct_ids or ())
    rng = random.Random(seed)
    c_v04 = list(v04_adms)
    c_dir = [a for a in direct_adms if str(a.get("admission_id") or "") not in excl]
    rng.shuffle(c_v04)
    rng.shuffle(c_dir)
    if len(c_v04) < n_v04:
        raise RuntimeError(f"Insufficient privacy-clean v0.4_hybrid stays: {len(c_v04)} < {n_v04}")
    if len(c_dir) < n_direct:
        raise RuntimeError(f"Insufficient unseen privacy-clean DIRECT-32B stays: {len(c_dir)} < {n_direct}")

    pick_v04 = c_v04[:n_v04]
    pick_dir = c_dir[:n_direct]

    # Partition into balanced blocks (e.g. 5 batches of 6 cases: 4 v0.4_hybrid + 2 DIRECT-32B)
    n_batches = 5
    if n_v04 % n_batches != 0 or n_direct % n_batches != 0:
        ordered = [("v0.4_hybrid", a) for a in pick_v04] + [("DIRECT-32B", a) for a in pick_dir]
        rng.shuffle(ordered)
        batch_size = 6
    else:
        ordered = []
        cv = n_v04 // n_batches
        cd = n_direct // n_batches
        batch_size = cv + cd
        for b in range(n_batches):
            blk = [("v0.4_hybrid", a) for a in pick_v04[b * cv:(b + 1) * cv]] + [
                ("DIRECT-32B", a) for a in pick_dir[b * cd:(b + 1) * cd]
            ]
            rng.shuffle(blk)
            ordered.extend(blk)

    cases_dir = os.path.join(out_dir, "cases")
    batches_dir = os.path.join(out_dir, "batches")
    sealed_dir = os.path.join(out_dir, "sealed_do_not_send_to_ai")
    for d in (cases_dir, batches_dir, sealed_dir):
        os.makedirs(d, exist_ok=True)

    rendered = []
    key_rows = []
    texts_audit = {}
    for idx, (arm, adm) in enumerate(ordered):
        cid = f"CASE_{start_index + idx:03d}"
        txt = render_blind_stay(adm, cid)
        texts_audit[f"cases/{cid}.txt"] = txt
        cpath = os.path.join(cases_dir, f"{cid}.txt")
        with open(cpath, "w", encoding="utf-8") as f:
            f.write(txt)
        rendered.append((cid, txt))
        key_rows.append({
            "case_id": cid,
            "batch_idx": idx // batch_size + 1,
            "arm": arm,
            "orig_admission_id": str(adm.get("admission_id") or ""),
            "stratum": _classify_stratum(adm),
            "n_docs": len(adm.get("docs") or []),
            "rendered_chars": len(txt),
        })

    _audit_blind_texts(texts_audit)

    batch_files = []
    for b_idx in range((len(rendered) + batch_size - 1) // batch_size):
        subset = rendered[b_idx * batch_size:(b_idx + 1) * batch_size]
        s_id, e_id = subset[0][0], subset[-1][0]
        bname = f"BATCH_{b_idx + 1:02d}_{s_id}_{e_id.replace('CASE_', '')}.txt"
        bpath = os.path.join(batches_dir, bname)
        body = "\n".join(r[1].rstrip() for r in subset) + "\n"
        with open(bpath, "w", encoding="utf-8") as f:
            f.write(body)
        batch_files.append({"file": bname, "cases": [r[0] for r in subset], "sha256": _sha256_file(bpath)})

    all_path = os.path.join(out_dir, "ALL_30_BLIND_CASES.txt")
    with open(all_path, "w", encoding="utf-8") as f:
        f.write("\n".join(r[1].rstrip() for r in rendered) + "\n")

    manifest_obj = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_cases": len(rendered),
        "cases_per_batch": batch_size,
        "case_id_range": [rendered[0][0], rendered[-1][0]],
        "batches": batch_files,
        "all_cases_file": {"file": "ALL_30_BLIND_CASES.txt", "sha256": _sha256_file(all_path)},
    }
    man_path = os.path.join(out_dir, "BLIND30_MANIFEST.json")
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest_obj, f, ensure_ascii=False, indent=2)

    key_obj = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "seed": seed,
        "n_v04": n_v04,
        "n_direct": n_direct,
        "start_index": start_index,
        "arms": ["DIRECT-32B", "v0.4_hybrid"],
        "privacy_filter_stats": filter_stats or {},
        "mapping": key_rows,
    }
    key_path = os.path.join(sealed_dir, "SEALED_V04_BLIND30_KEY.json")
    with open(key_path, "w", encoding="utf-8") as f:
        json.dump(key_obj, f, ensure_ascii=False, indent=2)
    key_sha = _sha256_file(key_path)
    with open(key_path + ".sha256", "w", encoding="utf-8") as f:
        f.write(f"{key_sha}  SEALED_V04_BLIND30_KEY.json\n")
    return manifest_obj, key_obj


def _select_paired_triplets(adms_by_arm, n_pairs=12, seed=20261126):
    """Select clean paired triplets stratified evenly across the 4 clinical strata."""
    rng = random.Random(seed)
    best_by_pair = collections.defaultdict(dict)
    for arm in PAIRED3_ARM_ORDER:
        grouped = collections.defaultdict(list)
        for a in adms_by_arm.get(arm) or []:
            meta = a.get("meta") or {}
            pidx = meta.get("pair_idx")
            if pidx is not None:
                grouped[int(pidx)].append(a)
        for pidx, cands in grouped.items():
            cands.sort(key=lambda x: (int((x.get("meta") or {}).get("rep", 0)), str(x.get("admission_id") or "")))
            best_by_pair[pidx][arm] = cands[0]

    complete = [
        (pidx, best_by_pair[pidx])
        for pidx in sorted(best_by_pair)
        if all(arm in best_by_pair[pidx] for arm in PAIRED3_ARM_ORDER)
    ]
    if len(complete) < n_pairs:
        raise RuntimeError(f"Insufficient privacy-clean paired triplets: {len(complete)} < {n_pairs}")

    strata_order = ("special_pop", "acute_critical", "surgery", "internal_med")
    by_stratum = collections.defaultdict(list)
    for pidx, trip in complete:
        st = (trip["direct_matched"].get("meta") or {}).get("stratum") or _classify_stratum(trip["direct_matched"])
        if st not in strata_order:
            st = _classify_stratum(trip["direct_matched"])
        by_stratum[st].append((pidx, st, trip))
    for st in by_stratum:
        rng.shuffle(by_stratum[st])

    base_q, rem = divmod(n_pairs, len(strata_order))
    picked = []
    used_pidx = set()
    for i, st in enumerate(strata_order):
        need = base_q + (1 if i < rem else 0)
        for item in by_stratum[st][:need]:
            picked.append(item)
            used_pidx.add(item[0])

    if len(picked) < n_pairs:
        leftover = []
        for st in strata_order:
            for item in by_stratum[st]:
                if item[0] not in used_pidx:
                    leftover.append(item)
        rng.shuffle(leftover)
        picked.extend(leftover[: n_pairs - len(picked)])

    rng.shuffle(picked)
    return picked[:n_pairs]


def build_v04_paired_pack(
    paired_dir,
    real_fold_paths,
    out_dir,
    n_pairs=12,
    start_index=201,
    seed=20261126,
):
    """Build zero-collision paired 3-arm blind pack (12 profiles x 3 arms = 36 cases across 6 batches)."""
    dm_raw = _read_jsonl(os.path.join(paired_dir, "direct_matched.jsonl"))
    so_raw = _read_jsonl(os.path.join(paired_dir, "v04_script_only.jsonl"))
    vf_raw = _read_jsonl(os.path.join(paired_dir, "v04_full.jsonl"))

    vf_gated = [a for a in vf_raw if not (a.get("meta") or {}).get("gate_rejected")]
    dm_clean, dm_fstats = _privacy_filter_adms(dm_raw, real_fold_paths)
    so_clean, so_fstats = _privacy_filter_adms(so_raw, real_fold_paths)
    vf_clean, vf_fstats = _privacy_filter_adms(vf_gated, real_fold_paths)
    vf_fstats["gate_rejected_dropped"] = len(vf_raw) - len(vf_gated)

    triplets = _select_paired_triplets(
        {"direct_matched": dm_clean, "v04_script_only": so_clean, "v04_full": vf_clean},
        n_pairs=n_pairs,
        seed=seed,
    )
    rng = random.Random(seed)

    # Zero-collision balanced batch allocation (every batch has distinct pair_ids & balanced arms)
    if n_pairs == 12:
        n_batches = 6
        batch_slots = [[] for _ in range(n_batches)]
        for p, (pidx, st, trip) in enumerate(triplets):
            pid_label = f"PAIR_{p + 1:02d}"
            b_dm = p % 6
            b_so = (b_dm + 1 + (p // 6)) % 6
            b_vf = (b_dm + 3 + (p // 6)) % 6
            assert len({b_dm, b_so, b_vf}) == 3
            batch_slots[b_dm].append((pid_label, pidx, st, "direct_matched", trip["direct_matched"]))
            batch_slots[b_so].append((pid_label, pidx, st, "v04_script_only", trip["v04_script_only"]))
            batch_slots[b_vf].append((pid_label, pidx, st, "v04_full", trip["v04_full"]))
    elif n_pairs == 6:
        n_batches = 3
        batch_slots = [[] for _ in range(n_batches)]
        for p, (pidx, st, trip) in enumerate(triplets):
            pid_label = f"PAIR_{p + 1:02d}"
            b0 = p % 3
            batch_slots[b0].append((pid_label, pidx, st, "direct_matched", trip["direct_matched"]))
            batch_slots[(b0 + 1) % 3].append((pid_label, pidx, st, "v04_script_only", trip["v04_script_only"]))
            batch_slots[(b0 + 2) % 3].append((pid_label, pidx, st, "v04_full", trip["v04_full"]))
    else:
        n_batches = max(1, (n_pairs * 3 + 5) // 6)
        batch_slots = [[] for _ in range(n_batches)]
        for p, (pidx, st, trip) in enumerate(triplets):
            pid_label = f"PAIR_{p + 1:02d}"
            for offset, arm in enumerate(PAIRED3_ARM_ORDER):
                batch_slots[(p + offset) % n_batches].append((pid_label, pidx, st, arm, trip[arm]))

    for b_idx, blk in enumerate(batch_slots):
        assert len({x[0] for x in blk}) == len(blk), f"Pair collision inside batch {b_idx + 1}"
        if n_pairs in (6, 12):
            arm_cnt = collections.Counter(x[3] for x in blk)
            assert all(arm_cnt[a] == 2 for a in PAIRED3_ARM_ORDER), f"Unbalanced batch {b_idx + 1}: {arm_cnt}"
        rng.shuffle(blk)

    cases_dir = os.path.join(out_dir, "cases")
    batches_dir = os.path.join(out_dir, "batches")
    sealed_dir = os.path.join(out_dir, "sealed_do_not_send_to_ai")
    for d in (cases_dir, batches_dir, sealed_dir):
        os.makedirs(d, exist_ok=True)

    rendered = []
    key_rows = []
    texts_audit = {}
    running_idx = 0
    for b_idx, blk in enumerate(batch_slots):
        b_rendered = []
        for pid_label, pidx, st, arm, adm in blk:
            cid = f"CASE_{start_index + running_idx:03d}"
            running_idx += 1
            txt = render_blind_stay(adm, cid)
            texts_audit[f"cases/{cid}.txt"] = txt
            cpath = os.path.join(cases_dir, f"{cid}.txt")
            with open(cpath, "w", encoding="utf-8") as f:
                f.write(txt)
            rendered.append((cid, txt))
            b_rendered.append((cid, txt))
            key_rows.append({
                "case_id": cid,
                "pair_id": pid_label,
                "pair_idx": pidx,
                "batch_idx": b_idx + 1,
                "arm": arm,
                "orig_admission_id": str(adm.get("admission_id") or ""),
                "stratum": st,
                "n_docs": len(adm.get("docs") or []),
                "rendered_chars": len(txt),
            })

    _audit_blind_texts(texts_audit)

    batch_files = []
    offset_i = 0
    for b_idx, blk in enumerate(batch_slots):
        subset = rendered[offset_i:offset_i + len(blk)]
        offset_i += len(blk)
        s_id, e_id = subset[0][0], subset[-1][0]
        bname = f"BATCH_{b_idx + 1:02d}_{s_id}_{e_id.replace('CASE_', '')}.txt"
        bpath = os.path.join(batches_dir, bname)
        with open(bpath, "w", encoding="utf-8") as f:
            f.write("\n".join(r[1].rstrip() for r in subset) + "\n")
        batch_files.append({"file": bname, "cases": [r[0] for r in subset], "sha256": _sha256_file(bpath)})

    total_n = len(rendered)
    all_name = f"ALL_{total_n}_BLIND_CASES.txt"
    all_path = os.path.join(out_dir, all_name)
    with open(all_path, "w", encoding="utf-8") as f:
        f.write("\n".join(r[1].rstrip() for r in rendered) + "\n")

    manifest_obj = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_cases": total_n,
        "n_pairs": n_pairs,
        "cases_per_batch": len(batch_slots[0]) if batch_slots else 0,
        "case_id_range": [rendered[0][0], rendered[-1][0]],
        "batches": batch_files,
        "all_cases_file": {"file": all_name, "sha256": _sha256_file(all_path)},
    }
    man_name = f"BLIND{total_n}_MANIFEST.json"
    with open(os.path.join(out_dir, man_name), "w", encoding="utf-8") as f:
        json.dump(manifest_obj, f, ensure_ascii=False, indent=2)

    arm_balance = {}
    for arm in PAIRED3_ARM_ORDER:
        arows = [r for r in key_rows if r["arm"] == arm]
        arm_balance[arm] = {
            "n": len(arows),
            "mean_docs": round(sum(r["n_docs"] for r in arows) / len(arows), 2) if arows else 0.0,
            "mean_rendered_chars": round(sum(r["rendered_chars"] for r in arows) / len(arows), 1) if arows else 0.0,
        }

    key_obj = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "seed": seed,
        "n_pairs": n_pairs,
        "start_index": start_index,
        "arms": list(PAIRED3_ARM_ORDER),
        "strata_counts": dict(collections.Counter(r["stratum"] for r in key_rows if r["arm"] == PAIRED3_ARM_ORDER[0])),
        "arm_length_balance": arm_balance,
        "privacy_filter_stats": {
            "direct_matched": dm_fstats,
            "v04_script_only": so_fstats,
            "v04_full": vf_fstats,
        },
        "mapping": key_rows,
    }
    key_name = f"SEALED_V04_PAIRED{total_n}_KEY.json"
    key_path = os.path.join(sealed_dir, key_name)
    with open(key_path, "w", encoding="utf-8") as f:
        json.dump(key_obj, f, ensure_ascii=False, indent=2)
    key_sha = _sha256_file(key_path)
    with open(key_path + ".sha256", "w", encoding="utf-8") as f:
        f.write(f"{key_sha}  {key_name}\n")
    return manifest_obj, key_obj


def _repair_chat_ui_markdown_links(raw_text):
    """Losslessly restore JSON lines mangled by chat UI Markdown auto-linking ([https://...](https://...))."""
    fixed_lines = []
    for line in (raw_text or "").splitlines():
        cur = line
        while True:
            m = re.search(r"\[(https?://[^\n]+?)\]\((https?://)", cur)
            if not m:
                break
            s_start = m.start()
            mid_sep = cur.find("](", s_start)
            if mid_sep < 0:
                break
            s_raw = cur[s_start + 1 : mid_sep]
            s_clean = re.sub(r"\\([\[\]()])", r"\1", s_raw)
            rest = cur[mid_sep + 2 :]
            replaced = False
            for idx, ch in enumerate(rest):
                if ch == ")":
                    t_cand = rest[:idx]
                    if re.sub(r"\\([\[\]()])", r"\1", t_cand) == s_clean:
                        cur = cur[:s_start] + s_clean + rest[idx + 1 :]
                        replaced = True
                        break
            if not replaced:
                break
        fixed_lines.append(cur)
    return "\n".join(fixed_lines)


def _extract_json_records_from_text(raw_text):
    """Extract JSON objects containing case_id from raw AI markdown/jsonl/txt output."""
    cleaned = _repair_chat_ui_markdown_links(raw_text)
    dec = json.JSONDecoder()
    objs = []
    i = 0
    n = len(cleaned)
    while i < n:
        ch = cleaned[i]
        if ch == "{":
            try:
                obj, end_idx = dec.raw_decode(cleaned, i)
                if isinstance(obj, dict) and ("case_id" in obj or "blind_id" in obj):
                    objs.append(obj)
                i = end_idx
                continue
            except json.JSONDecodeError:
                pass
        i += 1
    return objs


def _mann_whitney_u_p(xs, ys):
    """Two-sided Mann-Whitney U test normal-approximation p-value with tie correction."""
    n1, n2 = len(xs), len(ys)
    if n1 == 0 or n2 == 0:
        return 1.0
    combined = [(float(v), 0) for v in xs] + [(float(v), 1) for v in ys]
    combined.sort(key=lambda t: t[0])
    ranks = [0.0] * len(combined)
    tie_sum = 0.0
    i = 0
    while i < len(combined):
        j = i + 1
        while j < len(combined) and abs(combined[j][0] - combined[i][0]) <= 1e-12:
            j += 1
        t = j - i
        if t > 1:
            tie_sum += t ** 3 - t
        avg_r = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[k] = avg_r
        i = j
    r1 = sum(r for r, (_, grp) in zip(ranks, combined) if grp == 0)
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    nt = n1 + n2
    if nt <= 1:
        return 1.0
    var = (n1 * n2 / 12.0) * ((nt + 1) - tie_sum / (nt * (nt - 1)))
    if var <= 1e-12:
        return 1.0
    z = (abs(u1 - mu) - 0.5) / math.sqrt(var)
    if z <= 0:
        return 1.0
    return max(0.0, min(1.0, math.erfc(z / math.sqrt(2.0))))


def _holm_bonferroni(p_vals):
    m = len(p_vals)
    indexed = sorted(enumerate(p_vals), key=lambda x: x[1])
    adj = [0.0] * m
    prev = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        prev = max(prev, val)
        adj[orig_i] = prev
    return adj


def _exact_paired_perm_p(diffs, max_exact_n=16, n_mc=20000, seed=20261126):
    """Exact two-sided sign-flip permutation p-value for paired differences."""
    vals = [float(x) for x in diffs]
    k = len(vals)
    if k == 0 or all(abs(x) <= 1e-12 for x in vals):
        return 1.0
    obs = abs(sum(vals))
    if k <= max_exact_n:
        ge = 0
        tot = 1 << k
        # Recursive DFS computes exact 2^k sign combinations quickly
        def _dfs(idx, acc):
            nonlocal ge
            if idx == k:
                if abs(acc) >= obs - 1e-12:
                    ge += 1
                return
            v = vals[idx]
            _dfs(idx + 1, acc + v)
            _dfs(idx + 1, acc - v)
        _dfs(0, 0.0)
        return max(0.0, min(1.0, ge / float(tot)))
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_mc):
        s = sum(v if rng.random() < 0.5 else -v for v in vals)
        if abs(s) >= obs - 1e-12:
            ge += 1
    return max(0.0, min(1.0, ge / float(n_mc)))


def _wilcoxon_signed_rank_p(diffs):
    """Two-sided Wilcoxon signed-rank p-value (exact over non-zero signs for m<=16)."""
    nz = [float(x) for x in diffs if abs(x) > 1e-12]
    m = len(nz)
    if m == 0:
        return 1.0
    indexed = sorted(enumerate(nz), key=lambda t: abs(t[1]))
    ranks = [0.0] * m
    tie_sum = 0.0
    i = 0
    while i < m:
        j = i + 1
        while j < m and abs(abs(indexed[j][1]) - abs(indexed[i][1])) <= 1e-12:
            j += 1
        t = j - i
        if t > 1:
            tie_sum += t ** 3 - t
        avg_r = (i + 1 + j) / 2.0
        for p_idx in range(i, j):
            ranks[indexed[p_idx][0]] = avg_r
        i = j
    w_pos = sum(r for x, r in zip(nz, ranks) if x > 0)
    mean_w = m * (m + 1) / 4.0
    obs_dev = abs(w_pos - mean_w)
    if m <= 16:
        ge = 0
        tot = 1 << m
        def _dfs_w(idx, cur_w):
            nonlocal ge
            if idx == m:
                if abs(cur_w - mean_w) >= obs_dev - 1e-12:
                    ge += 1
                return
            _dfs_w(idx + 1, cur_w + ranks[idx])
            _dfs_w(idx + 1, cur_w)
        _dfs_w(0, 0.0)
        return max(0.0, min(1.0, ge / float(tot)))
    var_w = (m * (m + 1) * (2 * m + 1) - tie_sum / 2.0) / 24.0
    if var_w <= 1e-12:
        return 1.0
    z = (obs_dev - 0.5) / math.sqrt(var_w)
    if z <= 0:
        return 1.0
    return max(0.0, min(1.0, math.erfc(z / math.sqrt(2.0))))


def _boot_mean_ci(vals, n_boot=2000, seed=20261124):
    if not vals:
        return (None, None, None)
    rng = random.Random(seed)
    n = len(vals)
    means = []
    for _ in range(n_boot):
        s = sum(vals[rng.randrange(n)] for _ in range(n)) / n
        means.append(s)
    means.sort()
    lo = means[int(0.025 * (n_boot - 1))]
    hi = means[int(0.975 * (n_boot - 1))]
    return round(sum(vals) / n, 2), round(lo, 2), round(hi, 2)


def _quantile(sorted_vals, q):
    if not sorted_vals:
        return None
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _summarize_arm_rows(rows):
    scores = sorted(r["total_score"] for _, r in rows)
    n = len(scores)
    mean_v, ci_lo, ci_hi = _boot_mean_ci(scores)
    sd_v = round(math.sqrt(sum((x - (sum(scores) / n)) ** 2 for x in scores) / (n - 1)), 2) if n > 1 else None
    med_v = round(_quantile(scores, 0.5), 2) if n else None
    q25 = round(_quantile(scores, 0.25), 2) if n else None
    q75 = round(_quantile(scores, 0.75), 2) if n else None
    dim_means = {}
    for d in DIM_COLS:
        dvals = [r["dims"][d] for _, r in rows if d in r["dims"]]
        dim_means[d] = round(sum(dvals) / len(dvals), 2) if dvals else None
    return {
        "n": n,
        "mean": mean_v,
        "sd": sd_v,
        "ci95": [ci_lo, ci_hi],
        "median": med_v,
        "iqr": [q25, q75],
        "min": round(scores[0], 2) if n else None,
        "max": round(scores[-1], 2) if n else None,
        "dim_means": dim_means,
    }


def score_blind_results(key_path, input_paths, out_md=None, out_json=None):
    with open(key_path, encoding="utf-8") as f:
        key_obj = json.load(f)
    arms = tuple(key_obj.get("arms") or ARM_ORDER)
    key_map = {r["case_id"]: r for r in key_obj["mapping"]}

    parsed_by_id = {}
    dup_ids = []
    for p in input_paths:
        with open(p, encoding="utf-8") as f:
            txt = f.read()
        for obj in _extract_json_records_from_text(txt):
            cid = str(obj.get("case_id") or obj.get("blind_id") or "").strip().upper()
            if cid not in key_map:
                continue
            dims = {d: float(obj[d]) for d in DIM_COLS if d in obj and obj[d] is not None}
            tot = obj.get("total_score")
            if tot is None and len(dims) == len(DIM_COLS):
                tot = sum(dims.values())
            if tot is None:
                continue
            rec = {
                "case_id": cid,
                "total_score": float(tot),
                "dims": dims,
                "dim_sum": round(sum(dims.values()), 2) if len(dims) == len(DIM_COLS) else None,
                "issues_found": obj.get("issues_found") or [],
                "summary": obj.get("summary") or "",
                "source_file": os.path.basename(p),
            }
            if cid in parsed_by_id:
                dup_ids.append(cid)
            parsed_by_id[cid] = rec

    missing_ids = [cid for cid in sorted(key_map) if cid not in parsed_by_id]
    by_arm = collections.defaultdict(list)
    all_rows = []
    for cid, rec in parsed_by_id.items():
        meta = key_map[cid]
        by_arm[meta["arm"]].append((meta, rec))
        all_rows.append((meta, rec))

    arm_stats = {arm: _summarize_arm_rows(by_arm.get(arm, [])) for arm in arms}
    pooled_stats = _summarize_arm_rows(all_rows)

    if arms == ARM_ORDER:
        pairs = [
            ("v0.3.7_s5r2", "v0.3.4_s5r1"),
            ("v0.3.7_s5r2", "DIRECT-32B"),
            ("v0.3.4_s5r1", "DIRECT-32B"),
        ]
    elif arms == PAIRED3_ARM_ORDER:
        pairs = [
            ("v04_full", "direct_matched"),
            ("v04_full", "v04_script_only"),
            ("v04_script_only", "direct_matched"),
        ]
    else:
        pairs = [(arms[i], arms[j]) for i in range(len(arms)) for j in range(i + 1, len(arms))]
    raw_ps = []
    pair_rows = []
    for a, b in pairs:
        sa = [r["total_score"] for _, r in by_arm.get(a, [])]
        sb = [r["total_score"] for _, r in by_arm.get(b, [])]
        p = _mann_whitney_u_p(sa, sb)
        raw_ps.append(p)
        diff = (
            round(arm_stats[a]["mean"] - arm_stats[b]["mean"], 2)
            if arm_stats[a]["mean"] is not None and arm_stats[b]["mean"] is not None
            else None
        )
        pair_rows.append({"arm_a": a, "arm_b": b, "mean_diff": diff, "raw_p": round(p, 6)})
    adj_ps = _holm_bonferroni(raw_ps) if raw_ps else []
    for row, ap in zip(pair_rows, adj_ps):
        row["holm_p"] = round(ap, 6)

    has_pairs = any("pair_id" in r for r in key_obj.get("mapping") or [])
    paired_rows = []
    if has_pairs:
        by_pid_arm = collections.defaultdict(dict)
        for cid, rec in parsed_by_id.items():
            meta = key_map[cid]
            if "pair_id" in meta:
                by_pid_arm[meta["pair_id"]][meta["arm"]] = rec
        perm_ps = []
        for a, b in pairs:
            complete = [
                (pid, by_pid_arm[pid][a], by_pid_arm[pid][b])
                for pid in sorted(by_pid_arm)
                if a in by_pid_arm[pid] and b in by_pid_arm[pid]
            ]
            diffs = [ra["total_score"] - rb["total_score"] for _, ra, rb in complete]
            k_n = len(diffs)
            if k_n:
                m_diff, ci_lo, ci_hi = _boot_mean_ci(diffs, seed=20261126)
                sd_diff = round(math.sqrt(sum((x - (sum(diffs) / k_n)) ** 2 for x in diffs) / (k_n - 1)), 2) if k_n > 1 else None
                wins = sum(1 for x in diffs if x > 1e-12)
                ties = sum(1 for x in diffs if abs(x) <= 1e-12)
                losses = sum(1 for x in diffs if x < -1e-12)
                perm_p = _exact_paired_perm_p(diffs)
                wilc_p = _wilcoxon_signed_rank_p(diffs)
                dim_diffs = {}
                for d in DIM_COLS:
                    dd = [
                        ra["dims"][d] - rb["dims"][d]
                        for _, ra, rb in complete
                        if d in ra["dims"] and d in rb["dims"]
                    ]
                    dim_diffs[d] = round(sum(dd) / len(dd), 2) if dd else None
            else:
                m_diff = ci_lo = ci_hi = sd_diff = None
                wins = ties = losses = 0
                perm_p = wilc_p = 1.0
                dim_diffs = {d: None for d in DIM_COLS}
            perm_ps.append(perm_p)
            paired_rows.append({
                "arm_a": a,
                "arm_b": b,
                "n_pairs": k_n,
                "mean_paired_diff": m_diff,
                "sd_diff": sd_diff,
                "ci95": [ci_lo, ci_hi],
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "perm_p": round(perm_p, 6),
                "wilcoxon_p": round(wilc_p, 6),
                "dim_paired_diffs": dim_diffs,
            })
        padj = _holm_bonferroni(perm_ps) if perm_ps else []
        for row, hp in zip(paired_rows, padj):
            row["holm_perm_p"] = round(hp, 6)

    sum_mismatch = [
        cid for cid, r in parsed_by_id.items()
        if r["dim_sum"] is not None and abs(r["dim_sum"] - r["total_score"]) > 1e-6
    ]
    report_obj = {
        "scored_total": len(parsed_by_id),
        "expected_total": len(key_map),
        "missing_case_ids": missing_ids,
        "duplicate_overwrites": dup_ids,
        "dim_sum_mismatches": sum_mismatch,
        "arms": list(arms),
        "pooled_stats": pooled_stats,
        "arm_stats": arm_stats,
        "pairwise_comparisons": pair_rows,
        "paired_comparisons": paired_rows,
    }

    md_lines = [
        "# 独立 AI 盲评拆封统计结果",
        "",
        f"- **有效核分病例数**：`{len(parsed_by_id)} / {len(key_map)}`（缺漏 `{len(missing_ids)}` 例，五维加和不一致 `{len(sum_mismatch)}` 例）",
        "",
        "## 一、总分与分布对比（满分 100 分）",
        "",
        "| 分组 | 样本量 N | 均分 ± 标准差 | 均分 95% CI | 中位数 (IQR) | 最低–最高分 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    display_rows = [(arm, arm_stats[arm]) for arm in arms]
    if len(arms) == 2:
        display_rows.append(("ALL_POOLED (合计)", pooled_stats))
    for label, st in display_rows:
        iqr_str = f"{st['median']} ({st['iqr'][0]}–{st['iqr'][1]})" if st["median"] is not None else "—"
        ci_str = f"[{st['ci95'][0]}, {st['ci95'][1]}]" if st["ci95"][0] is not None else "—"
        mm_str = f"{st['min']}–{st['max']}" if st["min"] is not None else "—"
        ms_str = f"{st['mean']} ± {st['sd']}" if st["mean"] is not None else "—"
        md_lines.append(f"| **{label}** | {st['n']} | {ms_str} | {ci_str} | {iqr_str} | {mm_str} |")

    md_lines.extend([
        "",
        "## 二、五项分维度均分对比（每项 0–20 分）",
        "",
        "| 分组 | 文书结构 (`dim1`) | 时序自洽 (`dim2`) | 诊断证据链 (`dim3`) | 诊疗契合度 (`dim4`) | 叙事丰满度 (`dim5`) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for label, st in display_rows:
        dm = st["dim_means"]
        vals = [str(dm[d]) if dm[d] is not None else "—" for d in DIM_COLS]
        md_lines.append(f"| **{label}** | " + " | ".join(vals) + " |")

    md_lines.extend([
        "",
        "## 三、组间成对检验（双侧 Mann-Whitney U，Holm-Bonferroni 校正）",
        "",
        "| 对比组对 | 均分差 (A - B) | 原始 p 值 | Holm 校正 p 值 |",
        "|---|---:|---:|---:|",
    ])
    for pr in pair_rows:
        md_lines.append(f"| `{pr['arm_a']}` vs `{pr['arm_b']}` | {pr['mean_diff']} | {pr['raw_p']} | {pr['holm_p']} |")

    if paired_rows:
        md_lines.extend([
            "",
            "## 四、同画像配对差值与精确置换检验",
            "",
            "| 配对组对 (A - B) | 完整配对 K | 配对均差 ± SD | 95% 配对 CI | 胜/平/负 | 精确置换 p 值 | Holm 校正置换 p | Wilcoxon p 值 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for pr in paired_rows:
            ci_s = f"[{pr['ci95'][0]}, {pr['ci95'][1]}]" if pr["ci95"][0] is not None else "—"
            ms_d = f"{pr['mean_paired_diff']} ± {pr['sd_diff']}" if pr["mean_paired_diff"] is not None else "—"
            wtl = f"{pr['wins']}/{pr['ties']}/{pr['losses']}"
            md_lines.append(
                f"| `{pr['arm_a']}` - `{pr['arm_b']}` | {pr['n_pairs']} | {ms_d} | {ci_s} | {wtl} | {pr['perm_p']} | {pr['holm_perm_p']} | {pr['wilcoxon_p']} |"
            )
        md_lines.extend([
            "",
            "### 五维配对均分差 (A - B)",
            "",
            "| 配对组对 | dim1 | dim2 | dim3 | dim4 | dim5 |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for pr in paired_rows:
            dd = pr["dim_paired_diffs"]
            dvals = [str(dd[d]) if dd[d] is not None else "—" for d in DIM_COLS]
            md_lines.append(f"| `{pr['arm_a']}` - `{pr['arm_b']}` | " + " | ".join(dvals) + " |")

    md_text = "\n".join(md_lines) + "\n"
    if out_md:
        with open(out_md, "w", encoding="utf-8") as f:
            f.write(md_text)
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report_obj, f, ensure_ascii=False, indent=2)
    return report_obj, md_text


def main():
    ap = argparse.ArgumentParser(description="Build & score multi-arm blind clinical evaluation packs.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build", help="Filter, sample, normalize, randomize, and seal 3-arm blind pack")
    pb.add_argument("--direct-jsonl", default="/home/weify/pyt/product/s5_r2/generated/s5_ext/direct_32b/admissions.jsonl")
    pb.add_argument("--v034-jsonl", default="/home/weify/pyt/product/s5_r1/generated/synth_exported_final2k_v15/admissions.jsonl")
    pb.add_argument("--v037-jsonl", default="/home/weify/pyt/product/s5_r2/generated/synth_exported_final2k_v17/admissions.jsonl")
    pb.add_argument("--real-folds", nargs="*", default=DEFAULT_FOLD27_REFS)
    pb.add_argument("--per-arm", type=int, default=25)
    pb.add_argument("--seed", type=int, default=20261124)
    pb.add_argument("--out-dir", required=True)

    pb2 = sub.add_parser("build-s52", help="Filter, sample, normalize, randomize, and seal S5-2 20-case pack")
    pb2.add_argument("--route-ab-jsonl", default="/home/weify/pyt/product/s5_r2/generated/s5_2/route_ab/admissions.jsonl")
    pb2.add_argument("--route-b-jsonl", default="/home/weify/pyt/product/s5_r2/generated/s5_2/route_b/admissions.jsonl")
    pb2.add_argument("--real-folds", nargs="*", default=DEFAULT_FOLD27_REFS)
    pb2.add_argument("--per-arm", type=int, default=10)
    pb2.add_argument("--start-index", type=int, default=101)
    pb2.add_argument("--seed", type=int, default=20261125)
    pb2.add_argument("--out-dir", required=True)

    pb3 = sub.add_parser("build-v04-vs-direct", help="Build 30-case simultaneous blind pack: 20 v0.4 + 10 unseen DIRECT-32B")
    pb3.add_argument("--v04-jsonl", default="/home/weify/pyt/product/s5_r2/generated/v04_proto36/admissions.jsonl")
    pb3.add_argument("--direct-jsonl", default="/home/weify/pyt/product/s5_r2/generated/s5_ext/direct_32b/admissions.jsonl")
    pb3.add_argument("--exclude-direct-key", default="/home/weify/pyt/product/s5_r2/blind_pools/ai_blind75_3arm_20261124/sealed_do_not_send_to_ai/SEALED_BLIND75_KEY.json")
    pb3.add_argument("--real-folds", nargs="*", default=DEFAULT_FOLD27_REFS)
    pb3.add_argument("--n-v04", type=int, default=20)
    pb3.add_argument("--n-direct", type=int, default=10)
    pb3.add_argument("--start-index", type=int, default=201)
    pb3.add_argument("--seed", type=int, default=20261126)
    pb3.add_argument("--out-dir", required=True)

    pb4 = sub.add_parser("build-v04-paired", help="Build 36-case zero-collision paired 3-arm blind pack")
    pb4.add_argument("--paired-dir", default="/home/weify/pyt/product/s5_r2/generated/v04_paired28")
    pb4.add_argument("--real-folds", nargs="*", default=DEFAULT_FOLD27_REFS)
    pb4.add_argument("--n-pairs", type=int, default=12)
    pb4.add_argument("--start-index", type=int, default=201)
    pb4.add_argument("--seed", type=int, default=20261126)
    pb4.add_argument("--out-dir", required=True)

    ps = sub.add_parser("score", help="Unseal key and compute per-arm statistical scores from AI outputs")
    ps.add_argument("--key", required=True)
    ps.add_argument("--inputs", nargs="+", required=True)
    ps.add_argument("--out-md", default=None)
    ps.add_argument("--out-json", default=None)

    args = ap.parse_args()
    if args.cmd == "build":
        _assert_no_fold9([args.direct_jsonl, args.v034_jsonl, args.v037_jsonl, args.out_dir] + list(args.real_folds))
        d32_raw = _read_jsonl(args.direct_jsonl)
        v34_raw = _read_jsonl(args.v034_jsonl)
        v37_raw = _read_jsonl(args.v037_jsonl)

        d32_clean, d32_fstats = _privacy_filter_adms(d32_raw, args.real_folds)
        v34_clean, v34_fstats = _privacy_filter_adms(v34_raw, [])
        v37_clean, v37_fstats = _privacy_filter_adms(v37_raw, [])

        pools = {
            "DIRECT-32B": d32_clean,
            "v0.3.4_s5r1": v34_clean,
            "v0.3.7_s5r2": v37_clean,
        }
        man, _ = build_blind_pack(
            pools,
            args.out_dir,
            per_arm=args.per_arm,
            seed=args.seed,
            filter_stats={"DIRECT-32B": d32_fstats, "v0.3.4_s5r1": v34_fstats, "v0.3.7_s5r2": v37_fstats},
        )
        print("BLIND75_BUILD_OK", json.dumps({"total_cases": man["total_cases"], "direct_clean": len(d32_clean)}, ensure_ascii=False))
    elif args.cmd == "build-s52":
        _assert_no_fold9([args.route_ab_jsonl, args.route_b_jsonl, args.out_dir] + list(args.real_folds))
        rab_raw = _read_jsonl(args.route_ab_jsonl)
        rb_raw = _read_jsonl(args.route_b_jsonl)
        rab_clean, rab_fstats = _privacy_filter_adms(rab_raw, args.real_folds)
        rb_clean, rb_fstats = _privacy_filter_adms(rb_raw, args.real_folds)
        man, key_obj = build_s52_blind_pack(
            rab_clean,
            rb_clean,
            args.out_dir,
            per_arm=args.per_arm,
            start_index=args.start_index,
            seed=args.seed,
            filter_stats={"S5-2_route_ab": rab_fstats, "S5-2_route_b": rb_fstats},
        )
        print(
            "BLIND20_S52_BUILD_OK",
            json.dumps(
                {
                    "total_cases": man["total_cases"],
                    "pathways_covered": key_obj["distinct_pathways_covered"],
                    "route_ab_clean": len(rab_clean),
                    "route_b_clean": len(rb_clean),
                },
                ensure_ascii=False,
            ),
        )
    elif args.cmd == "build-v04-vs-direct":
        _assert_no_fold9([args.v04_jsonl, args.direct_jsonl, args.exclude_direct_key, args.out_dir] + list(args.real_folds))
        excl_ids = set()
        if args.exclude_direct_key and os.path.exists(args.exclude_direct_key):
            with open(args.exclude_direct_key, encoding="utf-8") as ef:
                ek = json.load(ef)
            excl_ids = {str(r["orig_admission_id"]) for r in ek.get("mapping") or [] if r.get("arm") == "DIRECT-32B"}
        v04_raw = _read_jsonl(args.v04_jsonl)
        d32_raw = _read_jsonl(args.direct_jsonl)
        v04_clean, v04_fstats = _privacy_filter_adms(v04_raw, args.real_folds)
        d32_clean, d32_fstats = _privacy_filter_adms(d32_raw, args.real_folds)
        man, _ = build_v04_vs_direct_pack(
            v04_clean,
            d32_clean,
            args.out_dir,
            exclude_direct_ids=excl_ids,
            n_v04=args.n_v04,
            n_direct=args.n_direct,
            start_index=args.start_index,
            seed=args.seed,
            filter_stats={"v0.4_hybrid": v04_fstats, "DIRECT-32B": d32_fstats, "excluded_prior_direct": len(excl_ids)},
        )
        print(
            "BLIND30_V04_BUILD_OK",
            json.dumps(
                {"total_cases": man["total_cases"], "v04_clean": len(v04_clean), "direct_clean": len(d32_clean)},
                ensure_ascii=False,
            ),
        )
    elif args.cmd == "build-v04-paired":
        _assert_no_fold9([args.paired_dir, args.out_dir] + list(args.real_folds))
        man, key_obj = build_v04_paired_pack(
            args.paired_dir,
            args.real_folds,
            args.out_dir,
            n_pairs=args.n_pairs,
            start_index=args.start_index,
            seed=args.seed,
        )
        print(
            "BLIND36_V04_PAIRED_BUILD_OK",
            json.dumps(
                {
                    "total_cases": man["total_cases"],
                    "n_pairs": man["n_pairs"],
                    "strata_counts": key_obj["strata_counts"],
                    "arm_length_balance": key_obj["arm_length_balance"],
                    "privacy_filter_stats": key_obj["privacy_filter_stats"],
                },
                ensure_ascii=False,
            ),
        )
    elif args.cmd == "score":
        rep, md_txt = score_blind_results(args.key, args.inputs, out_md=args.out_md, out_json=args.out_json)
        print(md_txt)
        print("BLIND_SCORE_OK", json.dumps({k: rep[k] for k in ("scored_total", "expected_total", "dim_sum_mismatches")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
