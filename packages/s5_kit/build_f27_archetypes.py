# -*- coding: utf-8 -*-
"""Build k>=11 joint clinical archetypes & data-mined hospital pathways from fold 2-7 (ys only)."""
import argparse
import collections
import csv
import datetime as dt
import json
import os
import random
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from s5_common import setup_paths  # noqa: E402

setup_paths()

from medcourse import icd, planner  # noqa: E402
from medcourse.rules import setup as rules_setup  # noqa: E402
from medcourse.stats import SEX_CN, _DEPT, _PROC, clean_dept, proc_key  # noqa: E402
import v04_hybrid_engine as _v04  # noqa: E402
import v05_hybrid_engine as _v05  # noqa: E402


_EXAM_KEY_CN = {
    "CT|头": "头颅CT",
    "CT|胸": "胸部CT",
    "CT|腹": "腹部CT",
    "CT|盆": "盆腔CT",
    "CT|": "CT检查",
    "磁共振|头": "头颅MRI",
    "磁共振|腹": "腹部MRI/MRCP",
    "磁共振|盆": "盆腔MRI",
    "磁共振|腰": "腰椎MRI",
    "磁共振|": "磁共振检查",
    "超声|腹": "腹部超声",
    "超声|血管": "血管彩超",
    "超声|泌尿": "泌尿系超声",
    "超声|妇产": "妇产科超声",
    "超声|浅表": "浅表器官超声",
    "超声|": "超声检查",
    "心脏超声|": "超声心动图",
    "X线|胸": "胸部X线片",
    "X线|腹": "腹部平片",
    "X线|": "胸部X线片",
    "血气|": "动脉血气分析",
    "凝血|": "凝血功能",
    "D二聚体|": "D-二聚体",
    "利钠肽|": "NT-proBNP/BNP",
    "肌钙蛋白|": "肌钙蛋白",
    "糖化血红蛋白|": "糖化血红蛋白(HbA1c)",
    "动态心电图|": "24小时动态心电图",
    "动态血压|": "24小时动态血压",
}

_SKIP_MED_IDS = {"ceph_unspecified", "lidocaine"}
_LAT_PREFIX_RE = re.compile(r"^(?:左侧|右侧|双侧|左|右|双)(?=.{2,})")


def _split_csv_paths(val):
    return [p.strip() for p in (val or "").split(",") if p.strip()]


def _assert_safe_folds(paths):
    forbidden = tuple(f"fold{n}" for n in (0, 1, 8, 9))
    for p in paths:
        low = str(p).lower()
        for bad in forbidden:
            if bad in low:
                raise ValueError(f"FORBIDDEN_SPLIT_PATH:{bad}:{p}")


def _life_stage(age):
    if age is None:
        return None
    a = float(age)
    if a < 0.1 or a > 88.0:
        return None
    return "child_0_13" if a < 14.0 else "adult_14_88"


def _canon_comorbidities(items, pname):
    out = set()
    for it in items:
        raw = str(getattr(it, "norm", "") or "").strip()
        if not raw or raw == pname or raw in pname or pname in raw:
            continue
        for kw, base in _v04._CHRONIC_CANONICAL_MAP:
            if kw in raw:
                if base not in pname and pname not in base:
                    out.add(base)
                break
    return sorted(out)


def _format_exam_name(ex_key):
    if ex_key in _EXAM_KEY_CN:
        return _EXAM_KEY_CN[ex_key]
    if "|" in ex_key:
        base_k, reg = ex_key.split("|", 1)
        return f"{reg}{base_k}" if reg else base_k
    return ex_key


def _extract_k11_table_items(tbl, *keys):
    if not isinstance(tbl, dict):
        return {}
    for key in keys:
        if key and key in tbl and isinstance(tbl[key], dict) and tbl[key].get("items"):
            return tbl[key]["items"]
    return {}


def _quantiles_subset(vals, probs):
    s = sorted(vals)
    n = len(s)
    return [s[min(n - 1, max(0, int(round(q * (n - 1)))))] for q in probs]


def build_archetypes(deid_paths, dx_map_paths, base_stats_path, k=11):
    if int(k) < 11:
        raise ValueError(f"K_MUST_BE_AT_LEAST_11:{k}")
    rules_setup(("BENCH_G3", "BENCH_G2", "BENCH_G45"))
    from ruler_g2 import build_real, diagnoses as dxm  # noqa: E402
    from ruler_g3.adapters import from_admission  # noqa: E402

    base_stats = json.load(open(base_stats_path, encoding="utf-8"))
    med_aliases = base_stats.get("med_alias") or {}
    codes = {}
    for mp in dx_map_paths:
        with open(mp, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("code3"):
                    codes[str(r["admission_id"])] = r["code3"]

    clusters = collections.defaultdict(list)
    dx_c3_sex = collections.defaultdict(collections.Counter)
    n_source = 0
    for dp in deid_paths:
        with open(dp, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                rid = str(obj["admission_id"])
                adm = build_real({"admission_id": rid, "docs": obj["docs"]})
                rec = from_admission({"admission_id": rid, "docs": obj["docs"]}, rid)
                hr, ds, post = adm.hr, adm.ds, adm.post
                if hr is None or ds is None or rec.age is None:
                    continue
                ab = _life_stage(rec.age)
                sex = SEX_CN.get(rec.sex)
                if not ab or not sex:
                    continue
                items = [it for it in dxm.list_items(ds) if it.section == "出院诊断"]
                if not items or not items[0].norm:
                    continue
                pname = items[0].norm
                lat_stem = _LAT_PREFIX_RE.sub("", pname)
                stem_no_zheng = re.sub(r"症$", "", lat_stem)
                c3 = (
                    codes.get(rid)
                    or icd.code3_exact(pname)
                    or icd.code3_exact(lat_stem)
                    or icd.code3_exact(stem_no_zheng)
                    or icd.code3_stem(pname)
                    or icd.code3_stem(lat_stem)
                    or icd.code3_stem(stem_no_zheng)
                    or ""
                )
                if not c3 or c3.startswith("R") or c3.startswith("F8") or c3.startswith("I69"):
                    continue
                if any(w in pname for w in ("恢复期", "后遗症", "陈旧性")):
                    continue
                is_surg = post is not None
                pkey = None
                if is_surg:
                    for d in [post] + [x for x in adm.docs if x is not post]:
                        m = _PROC.search(d.text)
                        pkey = proc_key(m.group(1)) if m else None
                        if pkey:
                            break
                m_dp = _DEPT.search(hr.text[:400])
                dname_raw = clean_dept(m_dp.group(1)) if m_dp else ""
                dname = re.sub(r"\(\s*\)|（\s*）", "", dname_raw or "").strip()
                raw_los = max(1, int(ds.day or 5))
                comorbs = _canon_comorbidities(items[1:], pname)
                n_source += 1
                dx_c3_sex[(lat_stem, c3)][sex] += 1
                clusters[(lat_stem, c3, ab, is_surg)].append({
                    "pname": pname,
                    "age": float(rec.age),
                    "sex": sex,
                    "dept": dname,
                    "los": raw_los,
                    "proc_key": pkey,
                    "comorbs": comorbs,
                })

    archetypes = []
    for (lat_stem, c3, ab, is_surg), stays in sorted(clusters.items(), key=lambda x: (-len(x[1]), x[0])):
        n_stays = len(stays)
        if n_stays < k:
            continue
        raw_los_list = sorted(s["los"] for s in stays)
        med_raw_los = raw_los_list[len(raw_los_list) // 2]
        if med_raw_los < 3:
            continue
        # Chapter II non-surgical neoplasms without pathology/procedure
        if not is_surg and (c3[:1] == "C" or (c3[:1] == "D" and c3[1:3].isdigit() and int(c3[1:3]) <= 48)):
            continue

        rep_dx = collections.Counter(s["pname"] for s in stays).most_common(1)[0][0]
        ages = [s["age"] for s in stays]
        age_q = _quantiles_subset(ages, (0.10, 0.25, 0.50, 0.75, 0.90))
        med_age = age_q[2]
        if is_surg and med_age > 82.0:
            continue

        sex_cnt = {sx: c for sx, c in collections.Counter(s["sex"] for s in stays).items() if c >= k}
        if not sex_cnt:
            sex_cnt = {sx: c for sx, c in dx_c3_sex[(lat_stem, c3)].items() if c >= k}
        if not sex_cnt:
            continue
        maj_sex = max(sex_cnt.items(), key=lambda kv: kv[1])[0]
        if not _v05._profile_eligible({"primary_dx": {"name": rep_dx, "code3": c3}, "age": med_age, "sex": maj_sex}):
            continue

        realized_proc = None
        realized_dx = rep_dx
        if is_surg:
            p_cnt = collections.Counter(s["proc_key"] for s in stays if s["proc_key"])
            cand_pkeys = [(pk, "procedures") for pk, cnt in p_cnt.most_common() if cnt >= k]
            if not cand_pkeys:
                strata = planner.strata_of(rep_dx, c3)
                ptab, psrc = planner.proc_for(base_stats, strata, rep_dx, age=med_age)
                if ptab:
                    cand_pkeys = [(pk, psrc) for pk, cnt in sorted(ptab.items(), key=lambda kv: -kv[1]) if cnt >= k]
            dummy_p = {"sex": maj_sex, "age": med_age, "primary_dx": {"name": rep_dx, "code3": c3}}
            for pk, src_kind in cand_pkeys:
                rp, _, rdx = planner.realize_surgery(pk, src_kind, dummy_p, random.Random(0), lateral_dx=True)
                if rp and _v05._is_therapeutic_surgery(rp):
                    realized_proc = rp
                    if rdx:
                        realized_dx = rdx
                    break
            if not realized_proc:
                continue
            if "胆总管结石" in realized_dx and "胆总管" not in realized_proc:
                realized_proc = "腹腔镜胆囊切除联合胆总管切开取石术"

        dept_cnt = collections.Counter(
            s["dept"] for s in stays if s["dept"] and "日间" not in s["dept"] and "康复" not in s["dept"]
        )
        top_dept = next((dp for dp, cnt in dept_cnt.most_common() if cnt >= k), None)
        if not top_dept:
            dept_items = _extract_k11_table_items(base_stats.get("dept"), f"n:{rep_dx}", f"n:{lat_stem}", c3)
            for dp_raw, cnt in sorted(dept_items.items(), key=lambda kv: -kv[1]):
                dp_clean = re.sub(r"\(\s*\)|（\s*）", "", dp_raw or "").strip()
                if cnt >= k and dp_clean and "日间" not in dp_clean and "康复" not in dp_clean:
                    top_dept = dp_clean
                    break
        is_preg = (
            ("女" in sex_cnt)
            and (c3.startswith("O") or any(w in realized_dx for w in ("妊娠", "剖宫产", "胎", "早产", "产程")))
        )
        if not top_dept:
            top_dept = _v05._coherent_dept(realized_dx, med_age, maj_sex, is_preg, is_surg, "")

        com_cnt = collections.Counter(c for s in stays for c in set(s["comorbs"]))
        k11_comorbs = [c for c, cnt in com_cnt.most_common() if cnt >= k]

        los_q = [max(4, min(9, int(round(x)))) for x in _quantiles_subset(raw_los_list, (0.25, 0.50, 0.75))]

        ex_items = _extract_k11_table_items(base_stats.get("exams"), f"n:{rep_dx}", f"n:{lat_stem}", c3)
        common_exams = []
        for ex_k, cnt in sorted(ex_items.items(), key=lambda kv: -kv[1]):
            if cnt < k:
                continue
            ex_cn = _v05._strip_noise(_format_exam_name(ex_k))
            if not is_surg and "造影" in ex_cn and "CT" not in ex_cn and "CTA" not in ex_cn and "MR" not in ex_cn:
                continue
            if not is_surg and _v05._NONSURG_INVASIVE_EXAM_RE.search(ex_cn) and not _v05._NONINVASIVE_IMAGING_EXEMPT_RE.search(ex_cn):
                continue
            if "24小时动态心电图" in ex_cn and not any(w in rep_dx for w in ("心律失常", "房颤", "早搏", "心动过速", "心动过缓", "晕厥", "心悸")):
                continue
            if "24小时动态血压" in ex_cn and "高血压" not in rep_dx:
                continue
            if ex_cn and ex_cn not in common_exams:
                common_exams.append(ex_cn)
            if len(common_exams) >= 8:
                break

        md_items = _extract_k11_table_items(base_stats.get("meds"), f"n:{rep_dx}", f"n:{lat_stem}", c3)
        common_meds = []
        for did, cnt in sorted(md_items.items(), key=lambda kv: -kv[1]):
            if cnt < k or did in _SKIP_MED_IDS:
                continue
            al_items = (med_aliases.get(did) or {}).get("items") or {}
            if not al_items:
                continue
            cn_med = _v05._strip_noise(max(al_items.items(), key=lambda kv: kv[1])[0])
            if cn_med and cn_med not in common_meds:
                common_meds.append(cn_med)
            if len(common_meds) >= 6:
                break

        cc_items = _extract_k11_table_items(base_stats.get("chief_symptoms"), f"n:{rep_dx}", f"n:{lat_stem}", c3)
        common_cc = [
            _v05._strip_noise(cc)
            for cc, cnt in sorted(cc_items.items(), key=lambda kv: -kv[1])
            if cnt >= k and _v05._strip_noise(cc)
        ][:4]

        sample_prof = {
            "primary_dx_raw": realized_dx,
            "dept": top_dept,
            "age": med_age,
            "pregnant": is_preg,
            "surgical": is_surg,
        }
        stratum = _v05.classify_profile_stratum(sample_prof)
        arch_idx = len(archetypes) + 1
        archetypes.append({
            "archetype_id": f"ARCH_{arch_idx:03d}",
            "primary_dx_raw": realized_dx,
            "source_dx_norm": rep_dx,
            "code3": c3,
            "age_band": ab,
            "age_quantiles": [round(x, 1) for x in age_q],
            "sex_counts": sex_cnt,
            "dept": top_dept,
            "pregnant": is_preg,
            "surgical": is_surg,
            "suggested_procedure": realized_proc,
            "los_quantiles": los_q,
            "n_stays": n_stays,
            "stratum": stratum,
            "k11_chronic_comorbidities": k11_comorbs,
            "hospital_pathway": {
                "n_stays": n_stays,
                "common_chief_symptoms": common_cc,
                "common_exams": common_exams,
                "common_meds": common_meds,
            },
        })

    return {
        "version": "f27-archetypes-v0.6.0",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "k": int(k),
        "n_source_admissions": n_source,
        "n_archetypes": len(archetypes),
        "strata_counts": dict(collections.Counter(a["stratum"] for a in archetypes)),
        "archetypes": archetypes,
    }


def main():
    ap = argparse.ArgumentParser(description="Build k>=11 joint clinical archetypes & data-mined pathways from fold 2-7.")
    ap.add_argument("--deid-paths", required=True)
    ap.add_argument("--dx-map-paths", required=True)
    ap.add_argument("--base-stats", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=11)
    args = ap.parse_args()
    os.umask(0o077)

    deid_paths = _split_csv_paths(args.deid_paths)
    dx_map_paths = _split_csv_paths(args.dx_map_paths)
    _assert_safe_folds(deid_paths + dx_map_paths)
    res = build_archetypes(deid_paths, dx_map_paths, args.base_stats, k=args.k)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(
        "F27_ARCHETYPES_OK",
        json.dumps(
            {
                "n_source_admissions": res["n_source_admissions"],
                "n_archetypes": res["n_archetypes"],
                "strata_counts": res["strata_counts"],
                "out": os.path.abspath(args.out),
            },
            ensure_ascii=False,
        ),
    )


if __name__ == "__main__":
    main()
