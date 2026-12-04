# -*- coding: utf-8 -*-
"""Deterministic Evidence-Based CDSS Tools & Script Invariants for MedCourse v1.0.0.

Provides 5 standardized, zero-network deterministic clinical tools backed by
kb_v30_nhc100.json and public evidence-based clinical guidelines, plus
validate_script_cdss_invariants for deterministic Layer-2 gating:
  1. search_clinical_pathways
  2. calc_organ_and_disease_staging (4-state + KDIGO AKI window/oliguria)
  3. calc_individualized_drug_formulary (actual-weight CG CrCl + DOAC + strict pediatric <14y)
  4. check_perioperative_and_surgical_safety (minute-level regimen-specific ASRA rules)
  5. check_microbiology_and_exam_turnaround (clean course bounds, no bogus LOS>=discharge rule)
"""
import itertools
import json
import math
import os
import re

_HERE = os.path.dirname(os.path.abspath(__file__))
_KB_V30_PATH = os.path.join(_HERE, "kb_v30_nhc100.json")
_KB_CACHE = {}


def _load_kb(kb_db=None):
    if isinstance(kb_db, dict):
        return kb_db.get("entries") or kb_db
    if _KB_V30_PATH not in _KB_CACHE:
        if os.path.exists(_KB_V30_PATH):
            with open(_KB_V30_PATH, encoding="utf-8") as f:
                _KB_CACHE[_KB_V30_PATH] = json.load(f)
        else:
            _KB_CACHE[_KB_V30_PATH] = {"entries": {}}
    raw = _KB_CACHE[_KB_V30_PATH]
    return raw.get("entries") or raw


def _norm_dx_token(s):
    return re.sub(r"[（()）\s，,、;；:：\-]+", "", str(s or "").strip())


def _hm_to_total_mins(day, hm):
    m = re.match(r"^\s*(\d{1,2}):(\d{2})\s*$", str(hm or ""))
    if not m:
        return None
    hh, mm = int(m.group(1)), int(m.group(2))
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        return None
    return int(day or 0) * 1440 + hh * 60 + mm


def _compute_cg_crcl(scr_umol, age, sex, weight_kg):
    """Actual-weight Cockcroft-Gault Creatinine Clearance (mL/min) for DOAC dosing."""
    if scr_umol is None or age is None or weight_kg is None or not str(sex or "").strip():
        return None
    scr_v = float(scr_umol)
    w_v = float(weight_kg)
    age_v = float(age)
    if scr_v <= 0 or w_v <= 0 or age_v < 0:
        return None
    sex_mult = 0.85 if str(sex).strip() == "女" else 1.0
    return round(((140.0 - age_v) * w_v * sex_mult) / (0.818 * scr_v), 1)


def _score_kb_entry(ent, dx_raw, age=40.0, sex="", is_primary=True):
    dx = str(dx_raw or "").strip()
    if not dx:
        return -1.0
    dx_n = _norm_dx_token(dx)
    pw = str(ent.get("pathway") or "")
    pw_n = _norm_dx_token(pw)
    if not pw_n:
        return -1.0

    # Benign vs malignant AND non-neoplastic vs neoplastic polarity guards (e.g. '膀胱结石' vs '膀胱肿瘤')
    if ("良性" in pw_n and ("恶性" in dx_n or "癌" in dx_n)) or ("良性" in dx_n and ("恶性" in pw_n or "癌" in pw_n)):
        return -1.0
    _neo_toks = ("肿瘤", "癌", "肉瘤", "白血病", "淋巴瘤", "胶质瘤", "恶性", "占位")
    _non_neo_toks = ("结石", "骨折", "脱位", "扭伤", "炎症", "脓肿", "穿孔", "梗阻", "溃疡", "疝")
    dx_is_neo = any(w in dx_n for w in _neo_toks) or ("瘤" in dx_n)
    pw_is_neo = any(w in pw_n for w in _neo_toks) or ("瘤" in pw_n)
    dx_is_non_neo = any(w in dx_n for w in _non_neo_toks)
    pw_is_non_neo = any(w in pw_n for w in _non_neo_toks)
    if (pw_is_neo and dx_is_non_neo and not dx_is_neo) or (dx_is_neo and pw_is_non_neo and not pw_is_neo):
        return -1.0

    if not is_primary:
        if "肾血管" in pw and "肾血管" not in dx and "肾动脉" not in dx:
            return -1.0
        if "妊娠" in pw and "妊娠" not in dx and "孕" not in dx:
            return -1.0
        if ("儿童" in pw or "小儿" in pw) and float(age if age is not None else 40.0) >= 14.0:
            return -1.0

    score = 0.0
    if dx_n == pw_n:
        score += 120.0
    elif min(len(dx_n), len(pw_n)) >= 3 and (pw_n in dx_n or dx_n in pw_n):
        score += 75.0
    else:
        _prefix_re = re.compile(
            r"^(?:泌尿系统|泌尿系|呼吸系统|呼吸系|消化系统|消化系|神经系统|内分泌系统|血液系统|心血管|"
            r"急性|慢性|原发性|继发性|双侧|单侧|左侧|右侧|轻度|中度|重度|良性|恶性)+"
        )
        _suffix_re = re.compile(
            r"(?:继发(?:性)?|原发(?:性)?|良性|恶性|重度|中度|轻度)?(?:肿瘤|综合征|综合症|性疾病|疾病|病变|障碍|异常|伴发症|并发症|状态|期|型)+$"
        )
        dx_core = _prefix_re.sub("", dx_n) or dx_n
        pw_core = _prefix_re.sub("", pw_n) or pw_n
        dx_stem = _suffix_re.sub("", dx_core)
        pw_stem = _suffix_re.sub("", pw_core)
        if len(dx_stem) >= 2 and len(pw_stem) >= 2:
            if dx_stem == pw_stem:
                score += 65.0
            elif (dx_stem in pw_stem or pw_stem in dx_stem) and (min(len(dx_stem), len(pw_stem)) / max(len(dx_stem), len(pw_stem)) >= 0.45):
                score += 42.0
            else:
                dx_2g = {dx_stem[i : i + 2] for i in range(max(0, len(dx_stem) - 1))}
                pw_2g = {pw_stem[i : i + 2] for i in range(max(0, len(pw_stem) - 1))}
                ov = len(dx_2g & pw_2g)
                dice = (2.0 * ov) / max(1, len(dx_2g) + len(pw_2g))
                if ov >= 2 and dice >= 0.45:
                    score += 45.0 * dice

    if score <= 0.0:
        return -1.0

    age_r = ent.get("age_range") or [0, 120]
    age_v = float(age if age is not None else 40.0)
    if float(age_r[0]) <= age_v <= float(age_r[1]):
        score += 6.0
    sex_r = str(ent.get("sex_rule") or "any").strip().lower()
    sex_v = str(sex or "").strip().lower()
    if sex_v and sex_r != "any":
        _male_vals = {"男", "male", "m"}
        _female_vals = {"女", "female", "f"}
        sex_ok = (
            (sex_r in (_male_vals | {"male_only"}) and sex_v in _male_vals)
            or (sex_r in (_female_vals | {"female_only"}) and sex_v in _female_vals)
            or (sex_r == sex_v)
        )
        if not sex_ok:
            score -= 40.0
    return score


def search_clinical_pathways(diagnoses, age=None, sex=None, pregnant=False, kb_db=None):
    """Multi-hop concurrent pathway retrieval over kb_v30_nhc100.json for primary + all comorbidities."""
    entries = _load_kb(kb_db)
    if isinstance(diagnoses, str):
        dx_list = [x.strip() for x in re.split(r"[，,；;、\n]+", diagnoses) if x.strip()]
    else:
        dx_list = [str(x).strip() for x in (diagnoses or []) if str(x).strip()]

    age_v = float(age) if age is not None else 45.0
    matched_pathways = []
    seen_keys = set()
    merged_req = []
    merged_fu = []
    merged_meds = []
    merged_redlines = []
    citations = []

    for idx_d, dx in enumerate(dx_list):
        is_prim = idx_d == 0
        best_ent = None
        best_sc = 24.0
        for _, ent in entries.items():
            if pregnant is False and ent.get("pregnant_flag") and ("妊娠" not in dx and "孕" not in dx and "产" not in dx):
                continue
            sc = _score_kb_entry(ent, dx, age=age_v, sex=sex or "", is_primary=is_prim)
            if sc > best_sc:
                best_sc = sc
                best_ent = ent
        if best_ent is None:
            continue
        kkey = str(best_ent.get("kb_key") or "")
        if kkey in seen_keys:
            continue
        seen_keys.add(kkey)
        src_file = str(best_ent.get("source_file") or "")
        req = list(best_ent.get("exams_required") or [])
        fu = list(best_ent.get("exams_followup") or [])
        meds = list(best_ent.get("core_med_classes") or [])
        reds = list(best_ent.get("clinical_redlines") or [])
        item = {
            "query_diagnosis": dx,
            "role": "primary" if is_prim else "comorbidity",
            "kb_key": kkey,
            "pathway": best_ent.get("pathway"),
            "source_file": src_file,
            "exams_required": req,
            "exams_followup": fu,
            "core_med_classes": meds,
            "preop_prerequisites": list(best_ent.get("preop_prerequisites") or []),
            "antibiotic_rule": best_ent.get("antibiotic_rule") or "",
            "clinical_redlines": reds,
            "discharge_criteria": list(best_ent.get("discharge_criteria") or []),
        }
        matched_pathways.append(item)
        if src_file and src_file not in citations:
            citations.append(src_file)
        for arr, dst in ((req, merged_req), (fu, merged_fu), (meds, merged_meds), (reds, merged_redlines)):
            for x in arr:
                xs = str(x).strip()
                if xs and xs not in dst:
                    dst.append(xs)

    cross_alerts = []
    joined_dx = " ".join(dx_list)
    if any(w in joined_dx for w in ("慢性肾脏病", "肾功能不全", "CKD", "肾病")) and any(w in joined_dx for w in ("高血压", "糖尿病")):
        cross_alerts.append("合并高血压/糖尿病与肾功能异常时，须按CKD-EPI 2021核对G分期并注意NSAIDs肾毒性与双胍类eGFR限制。")
    if any(w in joined_dx for w in ("房颤", "肺栓塞", "血栓", "人工瓣膜")) and any(w in joined_dx for w in ("手术", "碎石", "切除", "骨折", "置换")):
        cross_alerts.append("抗凝合并手术患者须严格核查ASRA/ACC围术期停药洗脱及低分子肝素桥接不重叠窗。")

    return {
        "tool": "search_clinical_pathways",
        "queries": dx_list,
        "matched_count": len(matched_pathways),
        "matched_pathways": matched_pathways,
        "merged_exams_required": merged_req,
        "merged_recommended_exams": merged_req,
        "merged_exams_followup": merged_fu,
        "merged_core_med_classes": merged_meds,
        "merged_clinical_redlines": merged_redlines,
        "comorbidity_interaction_alerts": cross_alerts,
        "citations": citations,
        "source_type_note": "推荐参考检查（按本例适应证与禁忌个体化选用，仅在source_file非空时具对应路径文献归属）",
    }


def _compute_ckd_epi_2021(scr_umol, age, sex):
    scr_mg = max(0.2, float(scr_umol) / 88.4)
    ag = max(18.0, min(100.0, float(age if age is not None else 45.0)))
    is_f = str(sex or "").strip() == "女"
    kappa = 0.7 if is_f else 0.9
    alpha = -0.241 if is_f else -0.302
    sex_mult = 1.012 if is_f else 1.0
    ratio = scr_mg / kappa
    return round(142.0 * (min(ratio, 1.0) ** alpha) * (max(ratio, 1.0) ** -1.200) * (0.9938 ** ag) * sex_mult, 1)


def calc_organ_and_disease_staging(
    sbp=None,
    dbp=None,
    creatinine_umol=None,
    age=None,
    sex=None,
    uacr_mg_g=None,
    has_3m_chronicity=False,
    baseline_creatinine_umol=None,
    baseline_window_hours=None,
    oliguria_documented=False,
    urine_ml_kg_h=None,
    oliguria_hours=None,
    lactate_mmol=None,
    sofa_delta=None,
    lvef_pct=None,
    fev1_pct=None,
    grace_score_inputs=None,
):
    """Deterministic clinical staging for HTN, CKD-EPI 2021/KDIGO, AKI (windowed), Sepsis-3, HF, GOLD, and GRACE."""
    inputs_used = {
        k: v for k, v in {
            "sbp": sbp, "dbp": dbp, "creatinine_umol": creatinine_umol, "age": age, "sex": sex,
            "uacr_mg_g": uacr_mg_g, "has_3m_chronicity": has_3m_chronicity,
            "baseline_creatinine_umol": baseline_creatinine_umol, "baseline_window_hours": baseline_window_hours,
            "oliguria_documented": oliguria_documented, "urine_ml_kg_h": urine_ml_kg_h, "oliguria_hours": oliguria_hours,
            "lactate_mmol": lactate_mmol, "sofa_delta": sofa_delta, "lvef_pct": lvef_pct, "fev1_pct": fev1_pct,
        }.items() if v is not None and v is not False
    }
    res = {
        "tool": "calc_organ_and_disease_staging",
        "validation_status": "not_applicable",
        "rule_scope": "organ_and_disease_staging",
        "inputs_used": inputs_used,
        "warnings": [],
        "guidelines": [],
    }
    status_flags = set()

    # 1. Hypertension grade
    if sbp is not None or dbp is not None:
        status_flags.add("pass")
        sbp_v = int(round(float(sbp or 0)))
        dbp_v = int(round(float(dbp or 0)))
        if sbp_v >= 180 or dbp_v >= 110:
            htn_g = 3
        elif sbp_v >= 160 or dbp_v >= 100:
            htn_g = 2
        elif sbp_v >= 140 or dbp_v >= 90:
            htn_g = 1
        else:
            htn_g = 0
        res["hypertension"] = {
            "sbp": sbp_v,
            "dbp": dbp_v,
            "grade": htn_g,
            "label": f"高血压病{htn_g}级" if htn_g in (1, 2, 3) else "未达高血压分级诊断阈值(<140/90mmHg)",
        }
        res["guidelines"].append("中国高血压防治指南(2024修订版)")

    # 2. CKD-EPI 2021 + KDIGO G/A + 3-month chronicity guard
    if creatinine_umol is not None:
        cr_v = float(creatinine_umol)
        age_v = float(age if age is not None else 45.0)
        if age_v >= 18.0:
            egfr = _compute_ckd_epi_2021(cr_v, age_v, sex or "男")
            if egfr >= 90.0:
                g_stage = "G1"
            elif egfr >= 60.0:
                g_stage = "G2"
            elif egfr >= 45.0:
                g_stage = "G3a"
            elif egfr >= 30.0:
                g_stage = "G3b"
            elif egfr >= 15.0:
                g_stage = "G4"
            else:
                g_stage = "G5"
        else:
            egfr = None
            g_stage = "pediatric_schwartz_required"

        a_stage = None
        if uacr_mg_g is not None:
            ua = float(uacr_mg_g)
            a_stage = "A1" if ua < 30.0 else ("A2" if ua <= 300.0 else "A3")

        ckd_allowed = bool(has_3m_chronicity)
        ckd_msg = (
            f"已具备>=3个月慢性化依据，可按KDIGO标为慢性肾脏病 {g_stage}" + (f"{a_stage}" if a_stage else "")
            if ckd_allowed
            else "当前无>=3个月慢性化证据，不得直接确诊CKD，应列为肾功能异常/蛋白尿待复查"
        )
        if not ckd_allowed:
            res["warnings"].append(ckd_msg)
            status_flags.add("insufficient_info")
        else:
            status_flags.add("pass")
        res["renal_ckd"] = {
            "creatinine_umol": cr_v,
            "egfr_ckd_epi_2021": egfr,
            "kdigo_g_stage": g_stage,
            "kdigo_a_stage": a_stage,
            "has_3m_chronicity": ckd_allowed,
            "ckd_diagnosis_allowed": ckd_allowed,
            "guidance": ckd_msg,
        }
        res["guidelines"].append("KDIGO 2024 CKD Guideline / CKD-EPI 2021")

        # 3. KDIGO AKI check with mandatory delta/ratio/time-window & independent urine criteria
        scr_aki_stage = 0
        scr_aki_grounded = False
        urine_aki_stage = 0
        urine_aki_grounded = False
        aki_notes = []
        if baseline_creatinine_umol is not None and float(baseline_creatinine_umol) > 0:
            base_cr = float(baseline_creatinine_umol)
            ratio = cr_v / base_cr
            delta = cr_v - base_cr
            if baseline_window_hours is None:
                status_flags.add("insufficient_info")
                aki_notes.append(
                    f"已提供基线肌酐 {base_cr} umol/L，但缺少基线时间窗 baseline_window_hours"
                    "（KDIGO要求48h内上升>=26.5umol/L或7天内>=1.5倍），信息不足无法确诊AKI"
                )
                res["warnings"].append(aki_notes[-1])
            else:
                win_h = float(baseline_window_hours)
                if win_h > 168.0:
                    status_flags.add("insufficient_info")
                    aki_notes.append(f"基线肌酐时间窗 {win_h}h > 168h(7天)，超出KDIGO急性肾损伤判定窗")
                    res["warnings"].append(aki_notes[-1])
                else:
                    meets_aki_delta = (ratio >= 1.5) or (delta >= 26.5 and win_h <= 48.0)
                    if meets_aki_delta:
                        scr_aki_grounded = True
                        if ratio >= 3.0 or cr_v >= 353.6:
                            scr_aki_stage = 3
                        elif ratio >= 2.0:
                            scr_aki_stage = 2
                        else:
                            scr_aki_stage = 1
                        aki_notes.append(
                            f"基线肌酐 {base_cr} -> 当前 {cr_v} umol/L (window={win_h}h, ratio={ratio:.2f}, delta={delta:+.1f})，SCr达AKI {scr_aki_stage}期"
                        )
                        status_flags.add("pass")
                    else:
                        scr_aki_grounded = True
                        scr_aki_stage = 0
                        aki_notes.append(
                            f"基线肌酐 {base_cr} -> 当前 {cr_v} umol/L (window={win_h}h, ratio={ratio:.2f}, delta={delta:+.1f})，未达KDIGO急性肌酐上升标准(非AKI)"
                        )
                        status_flags.add("pass")

        if urine_ml_kg_h is not None or oliguria_hours is not None:
            if urine_ml_kg_h is not None and oliguria_hours is not None:
                uo = float(urine_ml_kg_h)
                uh = float(oliguria_hours)
                if (uo == 0.0 and uh >= 12.0) or (uo < 0.3 and uh >= 24.0):
                    urine_aki_grounded, urine_aki_stage = True, 3
                    status_flags.add("pass")
                elif uo < 0.5 and uh >= 12.0:
                    urine_aki_grounded, urine_aki_stage = True, 2
                    status_flags.add("pass")
                elif uo < 0.5 and uh >= 6.0:
                    urine_aki_grounded, urine_aki_stage = True, 1
                    status_flags.add("pass")
                else:
                    urine_aki_grounded, urine_aki_stage = False, 0
                    status_flags.add("insufficient_info")
                aki_notes.append(f"尿量 {uo} mL/kg/h 持续 {uh}h -> 尿量标准AKI {urine_aki_stage}期" if urine_aki_grounded else "尿量尚未达到KDIGO少尿时间窗阈值")
            else:
                status_flags.add("insufficient_info")
                aki_notes.append("少尿判定需同时提供 urine_ml_kg_h 与 oliguria_hours，单缺一项无法完成KDIGO尿量分期")
                res["warnings"].append(aki_notes[-1])
        elif oliguria_documented:
            status_flags.add("insufficient_info")
            aki_notes.append("仅有定性少尿描述但缺少量化尿量(<0.5mL/kg/h)及持续小时数(>=6h)，不可直接按AKI分期")
            res["warnings"].append(aki_notes[-1])

        aki_grounded = scr_aki_grounded or urine_aki_grounded
        aki_stage = max(scr_aki_stage, urine_aki_stage)
        if not aki_notes:
            aki_notes.append("缺少基线肌酐/48h变化或量化少尿(<0.5mL/kg/h持续>=6h)依据，不可凭单次血肌酐直接确诊AKI")
            res["warnings"].append(aki_notes[-1])
            status_flags.add("insufficient_info")
        res["aki"] = {
            "aki_grounded": aki_grounded,
            "aki_stage": aki_stage,
            "scr_aki_stage": scr_aki_stage,
            "urine_aki_stage": urine_aki_stage,
            "baseline_window_hours": baseline_window_hours,
            "guidance": "；".join(aki_notes),
        }

    # 4. Sepsis-3 check (organ dysfunction computation only; infection focus still required clinically)
    if sofa_delta is not None or lactate_mmol is not None:
        sd_val = int(sofa_delta) if sofa_delta is not None else None
        lac_val = float(lactate_mmol) if lactate_mmol is not None else None
        sepsis_ok = sd_val is not None and sd_val >= 2
        if not sepsis_ok:
            res["warnings"].append("Sepsis-3要求急性SOFA评分增加>=2分，缺少器官功能损害量化支撑不可直接确诊脓毒症")
            status_flags.add("insufficient_info" if sd_val is None else "violation")
        else:
            status_flags.add("pass")
        if lac_val is not None and lac_val >= 2.0:
            res["warnings"].append(f"血乳酸 {lac_val} mmol/L >= 2.0，提示组织低灌注/脓毒性休克风险，严禁使用二甲双胍并需复测乳酸动态趋势")
        res["sepsis3"] = {
            "sofa_delta": sd_val,
            "lactate_mmol": lac_val,
            "sepsis3_criteria_met": sepsis_ok,
            "syndrome_confirmation_note": "本工具仅计算SOFA增量与乳酸灌注阈值，临床确诊脓毒症仍须同时具备明确或疑似感染证据",
        }
        res["guidelines"].append("Surviving Sepsis Campaign / Sepsis-3")

    # 5. LVEF Heart Failure phenotype (phenotype classification only; syndrome diagnosis requires HF signs/BNP)
    if lvef_pct is not None:
        status_flags.add("pass")
        ef = float(lvef_pct)
        hf_type = "HFrEF(射血分数降低型心衰)" if ef <= 40.0 else ("HFmrEF(射血分数轻度降低型心衰)" if ef < 50.0 else "HFpEF(射血分数保留型心衰)")
        res["heart_failure"] = {
            "lvef_pct": ef,
            "phenotype": hf_type,
            "staging_note": "仅依据LVEF划分心衰表型，确立心衰诊断仍须结合典型症状体征或利钠肽/结构异常",
        }

    # 6. COPD GOLD staging (spirometric airflow severity only; COPD confirmation requires post-BD FEV1/FVC<0.7)
    if fev1_pct is not None:
        status_flags.add("pass")
        fv = float(fev1_pct)
        gold_g = 1 if fv >= 80.0 else (2 if fv >= 50.0 else (3 if fv >= 30.0 else 4))
        res["copd_gold"] = {
            "fev1_pct": fv,
            "gold_grade": gold_g,
            "label": f"GOLD {gold_g}级",
            "staging_note": "仅依据FEV1%预计值划分GOLD分级，确诊慢阻肺须支气管舒张后FEV1/FVC<0.70",
        }

    # 7. GRACE risk stratification (strict required-fields check; never impute empty dict defaults)
    if grace_score_inputs is not None:
        g_score = None
        if isinstance(grace_score_inputs, (int, float)):
            g_score = int(round(float(grace_score_inputs)))
            status_flags.add("pass")
        elif isinstance(grace_score_inputs, dict):
            if grace_score_inputs.get("score") is not None:
                g_score = int(round(float(grace_score_inputs["score"])))
                status_flags.add("pass")
            else:
                g_age_raw = grace_score_inputs.get("age") if grace_score_inputs.get("age") is not None else age
                g_hr_raw = grace_score_inputs.get("hr")
                g_sbp_raw = grace_score_inputs.get("sbp") if grace_score_inputs.get("sbp") is not None else sbp
                g_scr_raw = grace_score_inputs.get("creatinine_umol") if grace_score_inputs.get("creatinine_umol") is not None else creatinine_umol
                g_killip_raw = grace_score_inputs.get("killip")
                missing_grace = [
                    k_g for k_g, v_g in (
                        ("age", g_age_raw), ("hr", g_hr_raw), ("sbp", g_sbp_raw),
                        ("creatinine_umol", g_scr_raw), ("killip", g_killip_raw),
                    )
                    if v_g is None
                ]
                if missing_grace:
                    status_flags.add("insufficient_info")
                    msg_g = f"GRACE危险分层缺少必填参数 {missing_grace}，不可按默认值估算总分"
                    res["warnings"].append(msg_g)
                    res["grace"] = {"status": "insufficient_info", "missing_fields": missing_grace, "rule": msg_g}
                else:
                    status_flags.add("pass")
                    g_age = float(g_age_raw)
                    g_hr = float(g_hr_raw)
                    g_sbp = float(g_sbp_raw)
                    g_cr_mg = float(g_scr_raw) / 88.4
                    g_killip = int(g_killip_raw)
                    est = 0
                    est += 0 if g_age < 30 else (8 if g_age < 40 else (25 if g_age < 50 else (41 if g_age < 60 else (58 if g_age < 70 else (75 if g_age < 80 else 91)))))
                    est += 0 if g_hr < 50 else (3 if g_hr < 70 else (9 if g_hr < 90 else (15 if g_hr < 110 else (24 if g_hr < 150 else 38))))
                    est += 58 if g_sbp < 80 else (53 if g_sbp < 100 else (43 if g_sbp < 120 else (34 if g_sbp < 140 else (24 if g_sbp < 160 else 10))))
                    est += 1 if g_cr_mg < 0.4 else (4 if g_cr_mg < 0.8 else (7 if g_cr_mg < 1.2 else (10 if g_cr_mg < 1.6 else (13 if g_cr_mg < 2.0 else 21))))
                    est += {1: 0, 2: 20, 3: 39, 4: 59}.get(g_killip, 0)
                    if grace_score_inputs.get("cardiac_arrest"):
                        est += 39
                    if grace_score_inputs.get("st_dev"):
                        est += 28
                    if grace_score_inputs.get("troponin_elevated"):
                        est += 14
                    g_score = est
        if g_score is not None:
            risk = "低危(<=108)" if g_score <= 108 else ("中危(109-140)" if g_score <= 140 else "高危(>140)")
            res["grace"] = {
                "score": g_score,
                "risk_stratum": risk,
                "rule": "GRACE总分与低/中/高危标签及各子项数值必须严格自洽",
            }

    if "violation" in status_flags:
        res["validation_status"] = "violation"
    elif "insufficient_info" in status_flags:
        res["validation_status"] = "insufficient_info"
    elif "pass" in status_flags:
        res["validation_status"] = "pass"
    return res


_PED_FORMULARY_MG_KG = {
    "头孢克肟": {"per_kg_day": 8.0, "div": 2, "max_single_mg": 100.0, "max_day_mg": 200.0, "note": "按8mg/kg/d分2次口服(bid)"},
    "阿奇霉素": {"per_kg_day": 10.0, "div": 1, "max_single_mg": 500.0, "max_day_mg": 500.0, "note": "按10mg/kg/d每日1次(qd)，连用3-5天"},
    "头孢曲松": {"per_kg_day": 65.0, "div": 1, "max_single_mg": 2000.0, "max_day_mg": 2000.0, "note": "按50-80mg/kg/d(重症最高100mg/kg/d，成人极量2g/d)静滴"},
    "氨溴索": {"per_kg_day": 2.0, "div": 2, "max_single_mg": 15.0, "max_day_mg": 30.0, "note": "儿童每次7.5-15mg且日总量<=2.5mg/kg，严禁套用成人30mg tid"},
    "布洛芬": {"per_kg_single": 10.0, "max_single_mg": 400.0, "max_day_mg": 1200.0, "note": "按每次5-10mg/kg(q6-8h按需)，严禁超10mg/kg单次极量"},
    "对乙酰氨基酚": {"per_kg_single": 15.0, "max_single_mg": 500.0, "max_day_mg": 2000.0, "note": "按每次10-15mg/kg(q4-6h按需)，日总量<=60mg/kg"},
    "免疫球蛋白": {"per_kg_single": 2000.0, "max_single_mg": 60000.0, "max_day_mg": 60000.0, "note": "川崎病等单剂2g/kg或分2天静滴，按体重准确计算总克数"},
}


DEFAULT_HOLD_START_HM = "08:00"
DEFAULT_HOLD_RESUME_HM = "08:00"


def _parse_dose_mg(dose_str):
    """Parse dose string into milligrams (g->1000*mg, mg->mg, ug/mcg->mg/1000) and detect parseability."""
    ds = str(dose_str or "").lower().strip()
    if not ds or any(w in ds for w in ("不详", "未知", "待定", "适量", "酌情", "遵医嘱")):
        return None, None, False
    m_mg_kg = re.search(r"(\d+(?:\.\d+)?)\s*mg\s*/\s*kg", ds)
    if m_mg_kg:
        return None, "mg/kg", True
    m_iu_kg = re.search(r"(\d+(?:\.\d+)?)\s*(?:iu|u|抗xa|axa)\s*/\s*kg", ds)
    if m_iu_kg:
        return None, "iu/kg", True
    m_iu = re.search(r"(\d+(?:\.\d+)?)\s*(?:iu|u|抗xa|axa)\b", ds)
    if m_iu:
        return None, "iu", True
    m_mg = re.search(r"(\d+(?:\.\d+)?)\s*mg\b", ds)
    if m_mg:
        return round(float(m_mg.group(1)), 6), "mg", True
    m_ug = re.search(r"(\d+(?:\.\d+)?)\s*(?:ug|μg|mcg)\b", ds)
    if m_ug:
        return round(float(m_ug.group(1)) / 1000.0, 6), "ug", True
    m_g = re.search(r"(\d+(?:\.\d+)?)\s*g\b", ds)
    if m_g:
        return round(float(m_g.group(1)) * 1000.0, 6), "g", True
    m_oth = re.search(r"(\d+(?:\.\d+)?)\s*(?:ml|片|粒|袋|喷|揿|吸)\b", ds)
    if m_oth:
        return None, "unit", True
    return None, None, False


def _parse_freq_per_day(freq_str):
    """Parse structured dosing frequency and detect unparseable placeholders."""
    fq = str(freq_str or "").lower().strip()
    if not fq or any(w in fq for w in ("不详", "未知", "待定", "遵医嘱")):
        return None, False, False, False
    is_bid = bool(re.search(r"\b(?:bid|q12h)\b|2次/日|每日[2两]次|每?12小时", fq))
    is_qd = bool(re.search(r"\b(?:qd|q24h|qn)\b|1次/日|每日[1一]次|每晚|睡前", fq))
    is_tid = bool(re.search(r"\b(?:tid|q8h)\b|3次/日|每日[3三]次|每?8小时", fq))
    is_qid = bool(re.search(r"\b(?:qid|q6h)\b|4次/日|每日[4四]次|每?6小时", fq))
    is_prn_st = bool(re.search(r"\b(?:prn|st|stat)\b|必要时|即刻|立即|单次", fq))
    if is_bid:
        return 2.0, True, False, True
    if is_qd:
        return 1.0, False, True, True
    if is_tid:
        return 3.0, False, False, True
    if is_qid:
        return 4.0, False, False, True
    m_qh = re.search(r"\bq(\d+)h\b", fq)
    if m_qh and int(m_qh.group(1)) > 0:
        return round(24.0 / int(m_qh.group(1)), 2), False, False, True
    if is_prn_st:
        return None, False, False, True
    return None, False, False, False


def _parse_med_dose_and_freq(dose_str, freq_str):
    """Parse unit-normalized mg dose and daily frequency tag from order strings."""
    ds = str(dose_str or "").lower()
    m_mg_kg = re.search(r"(\d+(?:\.\d+)?)\s*mg\s*/\s*kg", ds)
    mg_val, unit_tag, dose_ok = _parse_dose_mg(dose_str)
    per_day, is_bid, is_qd, freq_ok = _parse_freq_per_day(freq_str)
    return {
        "mg": mg_val,
        "unit": unit_tag,
        "mg_per_kg": float(m_mg_kg.group(1)) if m_mg_kg else None,
        "per_day": per_day,
        "is_bid": is_bid,
        "is_qd": is_qd,
        "dose_parseable": dose_ok,
        "freq_parseable": freq_ok,
        "dose_verifiable": bool(mg_val is not None and freq_ok),
        "freq_known": bool(is_bid or is_qd or freq_ok),
    }


def _subtract_intervals(base_iv, subtracts):
    """Subtract a list of inclusive [s, e] minute intervals from [a, b]."""
    segs = [base_iv]
    for hs, he in sorted(subtracts):
        nxt = []
        for a, b in segs:
            if he < a or hs > b:
                nxt.append((a, b))
            else:
                if a < hs:
                    nxt.append((a, hs - 1))
                if he < b:
                    nxt.append((he + 1, b))
        segs = nxt
    return segs


def _order_active_intervals_mins(order, los=None, discharge_hm="23:59"):
    """Compute exact active [start_min, end_min] intervals minus hold_windows using canonical default 08:00 boundaries."""
    if not isinstance(order, dict) or order.get("start_day") is None:
        return None
    sd = int(order["start_day"])
    st_min = _hm_to_total_mins(sd, order.get("start_hm") or "00:00")
    if st_min is None:
        return None
    if order.get("stop_day") is not None:
        ed = int(order["stop_day"])
        ed_min = _hm_to_total_mins(ed, order.get("stop_hm") or "23:59")
    elif los is not None:
        ed = int(los)
        ed_min = _hm_to_total_mins(ed, discharge_hm or "23:59")
    else:
        return None
    if ed_min is None or ed_min < st_min:
        return []
    subtracts = []
    for hw in (order.get("hold_windows") or []):
        if isinstance(hw, dict) and hw.get("start_day") is not None and hw.get("end_day") is not None:
            hs_d, he_d = int(hw["start_day"]), int(hw["end_day"])
            hs_hm = str(hw.get("hold_hm") or hw.get("start_hm") or DEFAULT_HOLD_START_HM)
            res_hm = str(hw.get("resume_hm") or hw.get("end_hm") or DEFAULT_HOLD_RESUME_HM)
            h_start = _hm_to_total_mins(hs_d, hs_hm)
            res_m = _hm_to_total_mins(he_d + 1, res_hm)
            h_end = (res_m - 1) if res_m is not None else _hm_to_total_mins(he_d, "23:59")
            if h_start is not None and h_end is not None and h_end >= h_start:
                subtracts.append((h_start, h_end))
        elif isinstance(hw, (list, tuple)) and len(hw) >= 2:
            h_start = _hm_to_total_mins(int(hw[0]), DEFAULT_HOLD_START_HM)
            res_m = _hm_to_total_mins(int(hw[1]) + 1, DEFAULT_HOLD_RESUME_HM)
            h_end = (res_m - 1) if res_m is not None else _hm_to_total_mins(int(hw[1]), "23:59")
            if h_start is not None and h_end is not None and h_end >= h_start:
                subtracts.append((h_start, h_end))
    return _subtract_intervals((st_min, ed_min), subtracts)


def _enumerate_effective_doses_mins(med_item, los=None, discharge_hm="23:59"):
    """Enumerate actual scheduled dose timestamps in minutes across active (post-hold) intervals."""
    if not isinstance(med_item, dict) or med_item.get("start_day") is None or not med_item.get("start_hm"):
        return None
    parsed = _parse_med_dose_and_freq(med_item.get("dose"), med_item.get("freq"))
    per_day = parsed.get("per_day")
    if per_day is None or float(per_day) <= 0:
        return None
    eff_los = los if los is not None else med_item.get("_los")
    act_ivs = _order_active_intervals_mins(med_item, los=eff_los, discharge_hm=discharge_hm)
    if act_ivs is None:
        return None
    if not act_ivs:
        return []
    step_mins = max(60, int(round(1440.0 / float(per_day))))
    st_min = _hm_to_total_mins(int(med_item["start_day"]), str(med_item["start_hm"]))
    if st_min is None:
        return None
    doses = []
    # Only a segment actually starting at the un-held st_min runs on the original clock grid;
    # any segment pushed forward by a hold (including seg_idx == 0 when held immediately at start) resumes at a_k.
    for a_k, b_k in act_ivs:
        if a_k == st_min:
            t_cur = st_min
        else:
            t_cur = a_k
        while t_cur <= b_k:
            doses.append(t_cur)
            t_cur += step_mins
    return doses


def _evaluate_doac_order_v10(
    drug_name, parsed, raw_dose, raw_freq, ord_is_af, ord_is_vte, crcl_v, age_v, w_v, scr_v, ord_ind_raw="",
    parenteral_leadin_hours=None,
):
    """Evaluate DOAC dosing against full (dose_mg, freq_per_day) rules for both NVAF and VTE phases (R6-04)."""
    dose_mg = parsed.get("mg")
    per_day = parsed.get("per_day")
    has_rx = bool(str(raw_dose or "").strip() or str(raw_freq or "").strip())
    rx_str = f"{raw_dose or ''} {raw_freq or ''}".strip()
    ind_s = str(ord_ind_raw or "").strip()
    ind_pos = re.sub(r"(?:非|不是|未达|不足|尚未进入|除外|未行|未予|未经|无|未用|跳过|省略)[^\n。；;，,]*", "", ind_s)
    _ind_proph_txt = re.sub(
        r"(?:预防|防止)[^\n。；;，,]{0,10}(?:进展|蔓延|加重|延伸|复发加重|肺栓塞形成进展)",
        "",
        ind_pos,
    )
    is_vte_proph = bool(re.search(
        r"预防[^\n。；;，,]{0,8}(?:VTE|DVT|PE|深静脉血栓|静脉血栓|肺栓塞)"
        r"|预防[^\n。；;，,]{0,6}血栓(?:形成|栓塞|事件|发生)"
        r"|(?:VTE|DVT|PE|深静脉血栓|静脉血栓)预防|术后[^\n。；;，,]{0,12}预防|关节置换术后|血栓高危",
        _ind_proph_txt,
        re.I,
    ))

    if "利伐沙班" in drug_name:
        if crcl_v is None:
            return "insufficient_info", "missing_cg_crcl_inputs", "利伐沙班肾功能剂量核验须使用体重 Cockcroft-Gault CrCl（缺少 weight_kg/creatinine_umol/sex），不可直接套用标准化 eGFR。"
        if crcl_v < 15.0:
            return "violation", "CrCl<15_contraindicated", f"Cockcroft-Gault CrCl={crcl_v} mL/min < 15：避免使用利伐沙班。"
        if not (ord_is_af or ord_is_vte):
            return "insufficient_info", "indication_required_dual_or_missing", f"Cockcroft-Gault CrCl={crcl_v} mL/min：缺少该条医嘱的独立明确适应证（NVAF vs VTE 方案与肾功减量阈值不同）。"
        if ord_is_af and not ord_is_vte:
            if has_rx and (dose_mg is None or per_day is None):
                return "insufficient_info", "unparseable_doac_rx", f"利伐沙班({rx_str})缺少可定量折算mg剂量或定量频次，无法完成NVAF肾功剂量核验。"
            if crcl_v < 50.0:
                if dose_mg is not None and per_day is not None and (abs(dose_mg - 15.0) > 1e-6 or abs(per_day - 1.0) > 1e-6):
                    return "violation", "NVAF_crcl_15_49_reduce_15mg_qd", f"Cockcroft-Gault CrCl={crcl_v} mL/min (15-49)：非瓣膜性房颤(NVAF)应为 15mg qd，不可用 {rx_str}。"
                return "pass", "NVAF_crcl_15_49_reduce_15mg_qd", f"Cockcroft-Gault CrCl={crcl_v} mL/min (15-49)：非瓣膜性房颤(NVAF)须减量至 15mg qd。"
            if dose_mg is not None and per_day is not None and (abs(per_day - 1.0) > 1e-6 or dose_mg > 20.0 + 1e-6 or dose_mg < 10.0 - 1e-6):
                return "violation", "NVAF_crcl>=50_20mg_qd", f"Cockcroft-Gault CrCl={crcl_v} mL/min >= 50：NVAF应为 20mg qd（不可用非qd或超量方案 {rx_str}）。"
            return "pass", "NVAF_crcl>=50_20mg_qd", f"Cockcroft-Gault CrCl={crcl_v} mL/min >= 50：NVAF常规剂量 20mg qd 可用。"

        # VTE branch (verified regimen + phase)
        if not has_rx:
            return "pass", "VTE_phase_dependent_dosing", f"Cockcroft-Gault CrCl={crcl_v} mL/min：VTE急性期(15mg bid×21d)与维持期(20mg qd，若CrCl 15-49且出血高风险可评估15mg qd)须按分期核对。"
        if dose_mg is None or per_day is None:
            return "insufficient_info", "unparseable_doac_rx", f"利伐沙班VTE({rx_str})缺少可定量折算mg剂量或定量频次，无法完成核验。"
        is_known_vte_reg = (
            (abs(dose_mg - 15.0) <= 1e-6 and abs(per_day - 2.0) <= 1e-6)
            or (abs(per_day - 1.0) <= 1e-6 and any(abs(dose_mg - v) <= 1e-6 for v in (20.0, 15.0, 10.0)))
        )
        if not is_known_vte_reg:
            return "violation", "VTE_rivaroxaban_regimen_out_of_range", f"利伐沙班VTE方案 {rx_str} 超出指南标准剂量/频次范围（急性前21天 15mg bid，维持期 20mg qd，>=6个月延长预防 10mg qd）。"
        if crcl_v < 30.0 and abs(dose_mg - 20.0) <= 1e-6 and abs(per_day - 1.0) <= 1e-6:
            return "violation", "VTE_crcl_15_29_avoid_20mg_qd", f"Cockcroft-Gault CrCl={crcl_v} mL/min (15-29)：VTE维持期慎用常规 20mg qd，需结合出血风险减量评估。"
        is_vte_acute = bool(re.search(r"急性|初始|前21[天日]|(?<![\d.])21[天日]|(?<![\d.])1-21(?![\d.])|d1-21|首3周", ind_pos, re.I))
        is_vte_maint = bool(re.search(r"维持|(?<![\d.])22[天日]|第22|三周后|3周后|常规治疗", ind_pos, re.I))
        is_vte_ext = bool(re.search(r"延长|二级预防|6个月后|>=6个月", ind_pos, re.I))
        riv_tier_cnt = int(is_vte_acute) + int(is_vte_maint) + int(is_vte_ext or is_vte_proph)
        if riv_tier_cnt >= 2:
            return "insufficient_info", "VTE_phase_conflict", f"利伐沙班VTE适应证同时包含相互冲突的分期描述({ind_s})，无法确认急性期(15mg bid)、维持期(20mg qd)或预防/延长期(10mg qd)归属。"
        if is_vte_acute:
            if abs(dose_mg - 15.0) > 1e-6 or abs(per_day - 2.0) > 1e-6:
                return "violation", "VTE_acute_requires_15mg_bid", f"利伐沙班VTE急性期（第1-21天）须为 15mg bid，不可用 {rx_str}。"
            return "pass", "VTE_acute_15mg_bid_verified", f"Cockcroft-Gault CrCl={crcl_v} mL/min：VTE急性期 15mg bid 符合指南。"
        if is_vte_maint:
            if abs(per_day - 1.0) > 1e-6 or (dose_mg not in (15.0, 20.0)) or (crcl_v >= 50.0 and abs(dose_mg - 20.0) > 1e-6):
                return "violation", "VTE_maintenance_requires_20mg_qd", f"利伐沙班VTE维持期（第22天起）常规须为 20mg qd，不可用 {rx_str}。"
            return "pass", "VTE_maintenance_verified", f"Cockcroft-Gault CrCl={crcl_v} mL/min：VTE维持期 {rx_str} 符合指南。"
        if is_vte_ext or is_vte_proph:
            if abs(dose_mg - 10.0) > 1e-6 or abs(per_day - 1.0) > 1e-6:
                return "violation", "VTE_prophylaxis_or_extended_requires_10mg_qd", f"利伐沙班VTE术后预防/延长二级预防须为 10mg qd，不可用 {rx_str}。"
            return "pass", "VTE_extended_or_proph_10mg_qd_verified", f"Cockcroft-Gault CrCl={crcl_v} mL/min：VTE预防/延长方案 10mg qd 符合指南。"
        return "insufficient_info", "VTE_phase_unspecified", f"利伐沙班VTE方案({rx_str})需明确标明分期（初始1-21天 15mg bid vs 第22天起维持期 20mg qd vs >=6个月延长预防 10mg qd），当前未写明分期。"

    if "达比加群" in drug_name:
        if crcl_v is None:
            return "insufficient_info", "missing_cg_crcl_inputs", "达比加群肾功能核验须使用体重 Cockcroft-Gault CrCl（缺少 weight_kg/creatinine_umol/sex），不可直接套用标准化 eGFR。"
        if crcl_v < 30.0:
            return "violation", "CrCl<30_contraindicated", f"Cockcroft-Gault CrCl={crcl_v} mL/min < 30：禁用达比加群！"
        if not (ord_is_af or ord_is_vte):
            return "insufficient_info", "indication_required_dual_or_missing", f"Cockcroft-Gault CrCl={crcl_v} mL/min：缺少达比加群独立明确适应证（NVAF vs VTE）。"
        if has_rx:
            if dose_mg is None or per_day is None:
                return "insufficient_info", "unparseable_doac_rx", f"达比加群({rx_str})缺少可定量折算mg剂量或定量频次，无法完成核验。"
            if abs(per_day - 2.0) > 1e-6 or (abs(dose_mg - 110.0) > 1e-3 and abs(dose_mg - 150.0) > 1e-3):
                return "violation", "dabigatran_bid_mismatch", f"达比加群须采用 110mg 或 150mg bid，不可用 {rx_str}。"
        if ord_is_vte and not ord_is_af:
            if crcl_v < 50.0 and dose_mg is not None and dose_mg >= 150.0 and age_v is not None and age_v >= 80.0:
                return "violation", "VTE_CrCl_30_49_elderly_reduce_110_bid", f"Cockcroft-Gault CrCl={crcl_v} mL/min 且高龄>=80岁：达比加群VTE须减量至 110mg bid。"
            if has_rx and parenteral_leadin_hours is not None:
                pl_h = float(parenteral_leadin_hours)
                if pl_h < 120.0 - 1e-6:
                    return "violation", "VTE_dabigatran_insufficient_parenteral_leadin", f"达比加群VTE治疗结构化肠外抗凝时长({pl_h:.1f}h < 120h/5天)不足，不可提前序贯。"
                return "pass", "VTE_dabigatran_verified", f"Cockcroft-Gault CrCl={crcl_v} mL/min：达比加群VTE结构化肠外序贯({pl_h:.1f}h >= 120h)方案 {rx_str or '150mg bid'} 符合要求。"
            return "pass", "VTE_dabigatran_verified", f"Cockcroft-Gault CrCl={crcl_v} mL/min：达比加群VTE方案 {rx_str or '150mg bid'} 符合要求。"
        if crcl_v < 50.0:
            if dose_mg is not None and dose_mg >= 150.0:
                if age_v is not None and age_v >= 80.0:
                    return "violation", "CrCl_30_49_conditional_reduction", f"Cockcroft-Gault CrCl={crcl_v} mL/min (30-49) 且高龄(>=80岁)：达比加群应减量至 110mg bid（不可用 150mg）。"
                return "insufficient_info", "CrCl_30_49_conditional_reduction", f"Cockcroft-Gault CrCl={crcl_v} mL/min (30-49)：达比加群减量(110mg vs 150mg bid)需结合出血风险及P-gp抑制剂联用综合判定。"
            return "pass", "CrCl_30_49_conditional_reduction", f"Cockcroft-Gault CrCl={crcl_v} mL/min (30-49)：达比加群剂量需结合年龄、出血风险、P-gp抑制剂及地区说明书评估。"
        return "pass", "CrCl>=50_standard_dose", f"Cockcroft-Gault CrCl={crcl_v} mL/min >= 50：达比加群常规剂量可用（>=80岁或联用维拉帕米仍需考量减量）。"

    if "阿哌沙班" in drug_name:
        if crcl_v is not None and crcl_v < 15.0:
            return "violation", "CrCl<15_contraindicated", f"Cockcroft-Gault CrCl={crcl_v} mL/min < 15：避免使用阿哌沙班。"
        if ord_is_vte and not ord_is_af:
            if not has_rx:
                return "pass", "VTE_phase_specific_dosing", "阿哌沙班用于VTE时按急性期(10mg bid×7d)与治疗维持期(5mg bid至少6个月)执行；仅完成>=6个月治疗后的延长二级预防才用2.5mg bid，不可入院即提前减量。"
            if dose_mg is None or per_day is None:
                return "insufficient_info", "unparseable_doac_rx", f"阿哌沙班VTE({rx_str})缺少可定量折算mg剂量或定量频次，无法完成核验。"
            if abs(per_day - 2.0) > 1e-6 or not any(abs(dose_mg - v) <= 1e-3 for v in (10.0, 5.0, 2.5)):
                return "violation", "VTE_apixaban_regimen_out_of_range", f"阿哌沙班VTE方案 {rx_str} 超出指南范围（急性前7天 10mg bid，维持 5mg bid，>=6个月延长 2.5mg bid）。"
            is_apx_acute = bool(re.search(r"急性|初始|前7[天日]|(?<![\d.])7[天日]|(?<![\d.])1-7(?![\d.])", ind_pos, re.I))
            is_apx_maint = bool(re.search(r"维持|治疗期|常规", ind_pos, re.I))
            is_apx_ext = bool(re.search(r"延长|二级预防|6个月后|>=6个月", ind_pos, re.I))
            apx_tier_cnt = int(is_apx_acute) + int(is_apx_maint) + int(is_apx_ext or is_vte_proph)
            if apx_tier_cnt >= 2:
                return "insufficient_info", "VTE_phase_conflict", f"阿哌沙班VTE适应证同时包含相互冲突的分期描述({ind_s})，无法确认急性期(10mg bid)、维持期(5mg bid)或预防/延长期(2.5mg bid)归属。"
            if is_vte_proph:
                if abs(dose_mg - 2.5) > 1e-3:
                    return "violation", "VTE_prophylaxis_apixaban_requires_2_5mg_bid", f"阿哌沙班术后VTE预防须为 2.5mg bid，不可用 {rx_str}。"
                return "pass", "VTE_prophylaxis_apixaban_verified", f"阿哌沙班VTE预防方案 {rx_str or '2.5mg bid'} 符合指南。"
            if is_apx_acute:
                if abs(dose_mg - 10.0) > 1e-3:
                    return "violation", "VTE_apixaban_acute_requires_10mg_bid", f"阿哌沙班VTE急性期（前7天）须为 10mg bid，不可用 {rx_str}。"
                return "pass", "VTE_apixaban_acute_verified", "阿哌沙班VTE急性期 10mg bid 符合指南。"
            if is_apx_maint:
                if abs(dose_mg - 5.0) > 1e-3:
                    return "violation", "VTE_apixaban_maint_requires_5mg_bid", f"阿哌沙班VTE维持期须为 5mg bid，不可用 {rx_str}。"
                return "pass", "VTE_apixaban_maint_verified", "阿哌沙班VTE维持期 5mg bid 符合指南。"
            if is_apx_ext:
                if abs(dose_mg - 2.5) > 1e-3:
                    return "violation", "VTE_apixaban_ext_requires_2_5mg_bid", f"阿哌沙班VTE>=6个月延长二级预防须为 2.5mg bid，不可用 {rx_str}。"
                return "pass", "VTE_apixaban_ext_verified", "阿哌沙班VTE延长预防 2.5mg bid 符合指南。"
            return "insufficient_info", "VTE_phase_unspecified", f"阿哌沙班VTE方案({rx_str})需明确标明分期（前7天 10mg bid / 维持 5mg bid / >=6个月延长 2.5mg bid）。"
        if age_v is not None and w_v is not None and scr_v is not None and ord_is_af:
            if has_rx and (dose_mg is None or per_day is None):
                return "insufficient_info", "unparseable_doac_rx", f"阿哌沙班({rx_str})缺少可定量折算mg剂量或定量频次，无法完成ABC减量核验。"
            crit = int(age_v >= 80.0) + int(w_v <= 60.0) + int(scr_v >= 133.0)
            if dose_mg is not None and per_day is not None and abs(per_day - 2.0) > 1e-6:
                return "violation", "NVAF_apixaban_bid_mismatch", f"阿哌沙班NVAF须 bid 给药，不可用 {rx_str}。"
            if crit >= 2:
                if dose_mg is not None and abs(dose_mg - 2.5) > 1e-3:
                    return "violation", "NVAF_ABC_2_of_3_criteria", f"阿哌沙班满足2/3减量标准(age={age_v}, weight={w_v}kg, SCr={scr_v}umol/L)：NVAF须减量为 2.5mg bid，不可用 {rx_str}。"
                return "pass", "NVAF_ABC_2_of_3_criteria", f"阿哌沙班满足2/3减量标准(age={age_v}, weight={w_v}kg, SCr={scr_v}umol/L)：非瓣膜性房颤须减量为 2.5mg bid。"
            if dose_mg is not None and abs(dose_mg - 5.0) > 1e-3:
                return "violation", "NVAF_ABC_2_of_3_criteria", f"阿哌沙班未达2/3减量标准(满足{crit}项)：NVAF常规剂量应为 5mg bid，不可用 {rx_str}。"
            return "pass", "NVAF_ABC_2_of_3_criteria", f"阿哌沙班未达2/3减量标准(满足{crit}项)：非瓣膜性房颤常规剂量 5mg bid（若CrCl<15不推荐使用）。"
        return "insufficient_info", "missing_abc_inputs_or_indication", "阿哌沙班减量判定需明确适应证(NVAF vs VTE)并完整提供 age、weight_kg 与 creatinine_umol。"

    return "insufficient_info", "unknown_doac", f"{drug_name} 未覆盖。"


def _intervals_overlap_mins(ivs1, ivs2):
    """Return overlapping minute ranges between two sorted interval lists (None if either unknown)."""
    if ivs1 is None or ivs2 is None:
        return None
    ov = []
    for a1, b1 in ivs1:
        for a2, b2 in ivs2:
            s = max(a1, a2)
            e = min(b1, b2)
            if s <= e:
                ov.append((s, e))
    return ov


def _intervals_to_days(ivs):
    """Expand active minute intervals to set of covered inpatient day ints."""
    if ivs is None:
        return None
    days = set()
    for a, b in ivs:
        if b < a:
            continue
        days.update(range(int(a // 1440), int(b // 1440) + 1))
    return days


def _order_active_days(order, default_los=None, discharge_hm="23:59"):
    """Expand an order's minute-level active intervals minus hold_windows into active day integers."""
    ivs = _order_active_intervals_mins(order, los=default_los, discharge_hm=discharge_hm)
    return _intervals_to_days(ivs)


def calc_individualized_drug_formulary(
    drugs,
    age=None,
    weight_kg=None,
    egfr=None,
    pregnant=False,
    comorbidities=None,
    acute_sepsis_or_shock=False,
    creatinine_umol=None,
    sex=None,
    indication=None,
    drug_orders=None,
    gest_weeks=None,
    delivery_day=None,
    delivery_hm=None,
    acute_window_days=None,
    weight_source=None,
    los=None,
    discharge_hm="23:59",
):
    """Individualized pediatric dosing, CG CrCl DOAC checks, minute-exact temporal guards, and coverage reporting."""
    if isinstance(drugs, str):
        drug_list = [x.strip() for x in re.split(r"[，,；;、\n]+", drugs) if x.strip()]
    else:
        drug_list = [str(x).strip() for x in (drugs or []) if str(x).strip()]

    orders = [dict(o) for o in (drug_orders or []) if isinstance(o, dict)]
    if not orders:
        orders = [{"name": d, "indication": indication} for d in drug_list]
    elif not drug_list:
        drug_list = [str(o.get("name") or "").strip() for o in orders if str(o.get("name") or "").strip()]

    age_v = float(age) if age is not None else None
    is_ped = age_v is not None and age_v < 14.0
    is_adolescent = age_v is not None and 14.0 <= age_v < 18.0
    w_v = float(weight_kg) if weight_kg is not None else None
    if weight_source:
        eff_weight_source = str(weight_source).strip()
    elif w_v is not None:
        eff_weight_source = "provided_unverified"
    else:
        eff_weight_source = "missing"
    egfr_v = float(egfr) if egfr is not None else None
    scr_v = float(creatinine_umol) if creatinine_umol is not None else None
    crcl_v = _compute_cg_crcl(scr_v, age_v, sex, w_v) if (not is_ped and not is_adolescent) else None
    comorb_txt = " ".join(str(x) for x in (comorbidities or []))
    ind_str = str(indication or "").strip()
    global_ctx = f"{ind_str} {comorb_txt}".strip()
    global_has_af = any(w in global_ctx for w in ("房颤", "心房颤动", "NVAF"))
    global_has_vte = any(w in global_ctx for w in ("DVT", "深静脉血栓", "肺栓塞", "PTE", "VTE", "静脉血栓"))
    has_coronary_pci_acs = bool(
        re.search(r"PCI|冠(?:状动)?脉支架|冠脉(?:介入|造影支架)|药物洗脱支架|DES|BMS|ACS|急性冠脉|心肌梗死|不稳定型心绞痛", global_ctx, re.I)
    )
    gw_v = int(gest_weeks) if gest_weeks is not None else None
    deliv_ts = _hm_to_total_mins(int(delivery_day), delivery_hm or "00:00") if delivery_day is not None else None
    acute_days_set = {int(x) for x in acute_window_days} if acute_window_days is not None else None
    los_v = int(los) if los is not None else None

    recommendations = []
    alerts = []
    status_flags = set()
    modeled_drugs = []
    verified_modeled_drugs = []
    guided_unverified_drugs = []
    unmodeled_drugs = []

    if is_ped and w_v is None:
        msg = "儿童(<14岁)缺少实测体重 weight_kg，无法完成按体重 mg/kg 安全剂量核验（严禁按年龄估算替代理想实测值）。"
        alerts.append(msg)
        status_flags.add("insufficient_info")

    for ord_item in orders:
        d = str(ord_item.get("name") or "").strip()
        if not d:
            continue
        ord_ind = str(ord_item.get("indication") or ord_item.get("target_condition") or ind_str or "").strip()
        parsed = _parse_med_dose_and_freq(ord_item.get("dose"), ord_item.get("freq"))
        raw_dose_s = str(ord_item.get("dose") or "").strip()
        raw_freq_s = str(ord_item.get("freq") or "").strip()
        has_any_rx_text = bool(raw_dose_s or raw_freq_s)
        needs_mg_dose = any(k in d for k in ("利伐沙班", "达比加群", "阿哌沙班")) or (
            is_ped and any(k in d for k in _PED_FORMULARY_MG_KG)
        )
        dose_ok_for_drug = (parsed["mg"] is not None) if needs_mg_dose else parsed["dose_parseable"]
        has_rx_spec = bool(raw_dose_s and raw_freq_s and dose_ok_for_drug and parsed["freq_parseable"])
        unparseable_rx = bool(has_any_rx_text and not (dose_ok_for_drug and parsed["freq_parseable"]))
        d_rec = {
            "drug": d,
            "indication": ord_ind or None,
            "normalized_mg": parsed["mg"],
            "verification_status": (
                "verified_prescription" if has_rx_spec
                else ("insufficient_info_unparseable_rx" if unparseable_rx else "guidance_only_unverified_prescription")
            ),
            "alerts": [],
        }
        matched_rule = False
        if unparseable_rx and (is_ped or any(k in d for k in ("利伐沙班", "达比加群", "阿哌沙班", "依诺肝素", "那屈肝素", "达肝素", "低分子肝素"))):
            status_flags.add("insufficient_info")
            msg_up = f"{d}：剂量({raw_dose_s or '缺失'})或频次({raw_freq_s or '缺失'})不可折算为定量mg剂量/频次，无法完成处方安全核验。"
            d_rec["alerts"].append(msg_up)
            alerts.append(msg_up)

        if is_ped and w_v is not None:
            for k_ped, spec_p in _PED_FORMULARY_MG_KG.items():
                if k_ped in d or (k_ped == "免疫球蛋白" and "丙种球蛋白" in d):
                    matched_rule = True
                    status_flags.add("pass")
                    if "per_kg_single" in spec_p:
                        s_max = round(min(spec_p["max_single_mg"], w_v * spec_p["per_kg_single"]), 1)
                        d_rec["pediatric_dosing"] = {
                            "weight_kg": w_v, "weight_source": eff_weight_source,
                            "max_single_mg": s_max, "max_daily_mg": spec_p["max_day_mg"], "rule": spec_p["note"],
                        }
                    else:
                        day_mg = round(min(spec_p["max_day_mg"], w_v * spec_p["per_kg_day"]), 1)
                        s_mg = round(min(spec_p["max_single_mg"], day_mg / max(1, spec_p["div"])), 1)
                        d_rec["pediatric_dosing"] = {
                            "weight_kg": w_v, "weight_source": eff_weight_source,
                            "recommended_single_mg": s_mg, "recommended_daily_mg": day_mg, "rule": spec_p["note"],
                        }

        if "二甲双胍" in d:
            matched_rule = True
            if acute_sepsis_or_shock or acute_days_set:
                act_ivs = _order_active_intervals_mins(ord_item, los=los_v, discharge_hm=discharge_hm)
                act_days = _intervals_to_days(act_ivs)
                if acute_days_set is not None and act_ivs is not None:
                    acute_ivs = [(_hm_to_total_mins(ad_i, "00:00"), _hm_to_total_mins(ad_i, "23:59")) for ad_i in sorted(acute_days_set)]
                    ov_acute = _intervals_overlap_mins(act_ivs, acute_ivs)
                    if ov_acute:
                        ov_days = sorted(_intervals_to_days(ov_acute))
                        msg = f"急性脓毒症/休克/高乳酸窗口({sorted(acute_days_set)})内二甲双胍仍有有效给药({ov_days})，须停用或设hold_windows覆盖。"
                        d_rec["alerts"].append(msg)
                        alerts.append(msg)
                        status_flags.add("violation")
                    else:
                        msg = f"二甲双胍通过start_day/hold_windows已避开急性期窗口({sorted(acute_days_set)})。"
                        d_rec["alerts"].append(msg)
                        status_flags.add("pass")
                elif ord_item.get("start_day") is not None and acute_days_set is None:
                    msg = "急性脓毒症/休克期禁用二甲双胍，缺少明确acute_window_days以核验用药窗口。"
                    d_rec["alerts"].append(msg)
                    alerts.append(msg)
                    status_flags.add("insufficient_info")
                elif acute_days_set is not None and act_ivs is None and ord_item.get("start_day") is not None:
                    msg = "二甲双胍缺少明确stop_day或los边界，无法判定是否越过急性期恢复或持续给药。"
                    d_rec["alerts"].append(msg)
                    alerts.append(msg)
                    status_flags.add("insufficient_info")
                else:
                    msg = "急性脓毒症/休克/高乳酸或低氧血症期禁用二甲双胍，须停用或设hold_windows覆盖急性期并改用胰岛素。"
                    d_rec["alerts"].append(msg)
                    alerts.append(msg)
                    status_flags.add("violation")
            if egfr_v is not None and not is_ped and not is_adolescent:
                if egfr_v < 30.0:
                    msg = f"eGFR={egfr_v} < 30：禁用二甲双胍！"
                    status_flags.add("violation")
                elif egfr_v < 45.0:
                    msg = f"eGFR={egfr_v} (30-44)：二甲双胍须减量(最大<=1000mg/d)且禁止新启用！"
                    status_flags.add("pass")
                else:
                    msg = f"eGFR={egfr_v} >= 45：肾功能允许规范使用二甲双胍。"
                    status_flags.add("pass")
                d_rec["alerts"].append(msg)
                alerts.append(msg)

        # Per-medication indication isolation (do not cross-contaminate dual AF+VTE patients)
        ord_is_af = any(w in ord_ind for w in ("房颤", "心房颤动", "NVAF")) if ord_ind else (global_has_af and not global_has_vte)
        ord_is_vte = any(w in ord_ind for w in ("DVT", "深静脉血栓", "肺栓塞", "PTE", "VTE", "静脉血栓")) if ord_ind else (global_has_vte and not global_has_af)

        if any(k in d for k in ("利伐沙班", "达比加群", "阿哌沙班")):
            matched_rule = True
            if is_adolescent or is_ped:
                d_rec["applicability"] = "pediatric_adolescent_adult_formula_not_applicable"
                d_rec["missing_fields"] = ["pediatric_specialist_dosing"]
                msg = f"年龄 {age_v}岁 (<18岁) 不直接套用成人 Cockcroft-Gault CrCl 及成人固定 DOAC 减量阈值，须按儿童/青少年抗凝专科方案评估。"
                status_flags.add("insufficient_info")
                d_rec["alerts"].append(msg)
                alerts.append(msg)
            else:
                if "阿哌沙班" in d:
                    miss = [fn for fn, ok_v in (("age", age_v is not None), ("weight_kg", w_v is not None), ("creatinine_umol", scr_v is not None), ("indication", bool(ord_is_af or ord_is_vte))) if not ok_v]
                else:
                    miss = [fn for fn, ok_v in (("weight_kg", w_v is not None), ("creatinine_umol", scr_v is not None), ("sex", bool(str(sex or "").strip())), ("indication", bool(ord_is_af or ord_is_vte))) if not ok_v]
                d_rec["missing_fields"] = miss
                pl_hours = ord_item.get("parenteral_leadin_hours")
                pl_hours_v = float(pl_hours) if pl_hours is not None else None
                st_doac, app_doac, msg = _evaluate_doac_order_v10(
                    d, parsed, raw_dose_s, raw_freq_s, ord_is_af, ord_is_vte, crcl_v, age_v, w_v, scr_v,
                    ord_ind_raw=ord_ind, parenteral_leadin_hours=pl_hours_v,
                )
                d_rec["applicability"] = app_doac
                if st_doac == "insufficient_info" and egfr_v is not None and app_doac == "missing_cg_crcl_inputs":
                    msg += f"（参考标准化 eGFR={egfr_v}）"
                status_flags.add(st_doac)
                d_rec["alerts"].append(msg)
                alerts.append(msg)

        if "华法林" in d:
            matched_rule = True
            msg = "华法林与肝素桥接/起始过渡须依据血栓栓塞指征、INR连续达标时长及出血风险综合决定停肝素时机；与DOAC转换严禁并联重叠。"
            d_rec["alerts"].append(msg)
            alerts.append(msg)
        if "头孢曲松" in d:
            matched_rule = True
            msg = "头孢曲松单药不作为可靠厌氧菌覆盖，若需覆盖腹腔厌氧菌须按指征联用硝基咪唑类或选用酶抑制剂复合制剂。"
            d_rec["alerts"].append(msg)
            alerts.append(msg)
        if "甲硝唑" in d or "奥硝唑" in d:
            matched_rule = True
            msg = "腹腔/盆腔手术若感染源控制良好且无持续感染征象，避免术后无指征超程使用硝基咪唑类。"
            d_rec["alerts"].append(msg)
            alerts.append(msg)
        if any(ns in d for ns in ("布洛芬", "双氯芬酸", "洛索洛芬", "塞来昔布", "吲哚美辛", "帕瑞昔布", "酮咯酸")):
            if pregnant:
                matched_rule = True
                if ord_item.get("route") == "外用":
                    msg = "外用NSAIDs不触发全身孕期禁忌。"
                    status_flags.add("pass")
                elif deliv_ts is not None and ord_item.get("start_day") is not None:
                    act_ivs = _order_active_intervals_mins(ord_item, los=los_v, discharge_hm=discharge_hm)
                    if act_ivs is None:
                        msg = "妊娠产后使用全身NSAIDs缺少明确stop_day或los，无法核验全部有效给药窗口均在分娩后。"
                        status_flags.add("insufficient_info")
                    else:
                        has_antenatal = any(a < deliv_ts for a, _ in act_ivs)
                        if not has_antenatal and act_ivs:
                            msg = "分娩结束后按产科镇痛指征规范使用 NSAIDs 允许通过。"
                            status_flags.add("pass")
                        else:
                            msg = "妊娠产前（按本数据集20周后生成政策严禁全身NSAIDs）存在产前有效给药窗口！"
                            status_flags.add("violation")
                elif gw_v is not None and gw_v < 20 and not ord_item.get("start_day"):
                    msg = "妊娠<20周非长期使用全身NSAIDs需结合妊娠安全评估，20周后本数据集政策禁止产前全身NSAIDs。"
                    status_flags.add("insufficient_info")
                elif gw_v is None and deliv_ts is None:
                    msg = "妊娠患者缺少 gest_weeks 与分娩/用药时间窗，无法区分产前禁忌与产后镇痛。"
                    status_flags.add("insufficient_info")
                else:
                    msg = "妊娠产前（本数据集20周后生成政策严禁全身NSAIDs；分娩后按产后镇痛评估）。"
                    status_flags.add("violation")
                d_rec["alerts"].append(msg)
                alerts.append(msg)

        if matched_rule:
            modeled_drugs.append(d)
            if has_rx_spec:
                verified_modeled_drugs.append(d)
            else:
                guided_unverified_drugs.append(d)
        else:
            d_rec["verification_status"] = "unmodeled"
            unmodeled_drugs.append(d)
        recommendations.append(d_rec)

    antiplt = [o for o in orders if any(k in str(o.get("name") or "") for k in ("阿司匹林", "氯吡格雷", "替格瑞洛", "普拉格雷"))]
    doac_list = [o for o in orders if any(k in str(o.get("name") or "") for k in ("利伐沙班", "阿哌沙班", "达比加群", "艾多沙班"))]
    warfarin_list = [o for o in orders if "华法林" in str(o.get("name") or "")]
    anticoag = doac_list + warfarin_list
    if len(antiplt) >= 2 and anticoag:
        # Check minute-level overlap across ALL unique (antiplt_i, antiplt_j, anticoag_k) combinations
        any_overlap = False
        all_timed = True
        for ap1, ap2 in itertools.combinations(antiplt, 2):
            if str(ap1.get("name") or "").strip() == str(ap2.get("name") or "").strip():
                continue
            for ac in anticoag:
                ivs_list = [_order_active_intervals_mins(o, los=los_v, discharge_hm=discharge_hm) for o in (ap1, ap2, ac)]
                if any(iv is None for iv in ivs_list):
                    all_timed = False
                    continue
                ov12 = _intervals_overlap_mins(ivs_list[0], ivs_list[1])
                ov123 = _intervals_overlap_mins(ov12, ivs_list[2])
                if ov123:
                    any_overlap = True
                    break
            if any_overlap:
                break
        if all_timed and not any_overlap:
            alerts.append("双抗与口服抗凝时间区间无重叠，属序贯方案。")
        elif has_coronary_pci_acs:
            msg = "近期冠脉PCI/ACS合并抗凝须严格限定最短三联抗栓疗程并评估出血风险。"
            alerts.append(msg)
        else:
            msg = "无近期冠脉PCI/支架置入/ACS等强指征严禁三联抗栓(双抗+口服抗凝)并联使用或带药出院，须依据缺血/出血风险降级方案！"
            alerts.append(msg)
            status_flags.add("violation")
    lmwh_or_ufh = [o for o in orders if any(k in str(o.get("name") or "") for k in ("低分子肝素", "依诺肝素", "那屈肝素", "达肝素", "肝素"))]
    if lmwh_or_ufh:
        if doac_list:
            msg = "低分子肝素与口服DOAC切换时须明确 stop_day <= resume_day，严禁并联重叠。"
            alerts.append(msg)
        elif warfarin_list:
            msg = "肝素与华法林桥接须依据血栓栓塞风险、INR连续达标时长及临床出血风险决定停肝素时机。"
            alerts.append(msg)

    has_only_guidance = bool(modeled_drugs and guided_unverified_drugs and not verified_modeled_drugs)
    if "violation" in status_flags:
        val_status = "violation"
    elif "insufficient_info" in status_flags:
        val_status = "insufficient_info"
    elif has_only_guidance:
        val_status = "guidance_only"
    elif "pass" in status_flags:
        val_status = "pass"
    elif unmodeled_drugs:
        val_status = "not_applicable"
    else:
        val_status = "not_applicable"

    if verified_modeled_drugs and not unmodeled_drugs and not guided_unverified_drugs:
        coverage_status = "evaluated"
    elif has_only_guidance:
        coverage_status = "guidance_only"
    elif modeled_drugs:
        coverage_status = "partial"
    elif drug_list:
        coverage_status = "unmodeled"
    else:
        coverage_status = "empty"
    return {
        "tool": "calc_individualized_drug_formulary",
        "validation_status": val_status,
        "coverage_status": coverage_status,
        "modeled_drugs": modeled_drugs,
        "verified_modeled_drugs": verified_modeled_drugs,
        "guided_unverified_drugs": guided_unverified_drugs,
        "unmodeled_drugs": unmodeled_drugs,
        "rule_scope": "individualized_drug_formulary",
        "inputs_used": {
            "drugs": drug_list, "indication": ind_str or None, "drug_orders_count": len(drug_orders or []),
            "age": age_v, "sex": sex, "weight_kg": w_v, "weight_source": eff_weight_source,
            "egfr": egfr_v, "creatinine_umol": scr_v, "pregnant": bool(pregnant),
            "gest_weeks": gw_v, "delivery_day": delivery_day, "delivery_hm": delivery_hm,
            "acute_sepsis_or_shock": bool(acute_sepsis_or_shock),
            "acute_window_days": sorted(acute_days_set) if acute_days_set is not None else None,
            "los": los_v, "discharge_hm": discharge_hm,
        },
        "age": age_v,
        "weight_kg": w_v,
        "weight_source": eff_weight_source,
        "egfr": egfr_v,
        "creatinine_umol": scr_v,
        "crcl_ml_min": crcl_v,
        "recommendations": recommendations,
        "global_stewardship_alerts": list(dict.fromkeys(alerts)),
        "guidelines": ["《中国国家处方集（儿童版）》", "《抗菌药物临床应用指导原则》", "EHRA/ACC DOAC Renal Dosing"],
        "comorbidities_checked": comorb_txt,
    }


def _classify_lmwh_asra_regimen(med_item, explicit_regimen=None):
    """Classify LMWH ASRA regimen strictly separating drug class (LMWH vs UFH), dose_tier, and freq."""
    exp = str(explicit_regimen or "").strip().lower()
    inferred_reg = None
    inferred_tier = None
    if isinstance(med_item, dict):
        mname = str(med_item.get("name") or "")
        if "肝素" in mname and not any(k in mname for k in ("低分子", "依诺", "那屈", "达肝")):
            return ("ufh_non_lmwh", "ufh", None, None, False)
        dose_s = str(med_item.get("dose") or "").lower()
        fq_s = str(med_item.get("freq") or "").lower().strip()
        ind_s = f"{med_item.get('indication') or ''} {med_item.get('target_condition') or ''}"

        is_bid = bool(re.search(r"\b(?:bid|q12h)\b|2次/日|每日[2两]次|每?12小时", fq_s))
        is_qd = bool(re.search(r"\b(?:qd|q24h|qn)\b|1次/日|每日[1一]次", fq_s))

        dose_tier = "ambiguous"
        m_mg_kg = re.search(r"(\d+(?:\.\d+)?)\s*mg\s*/\s*kg", dose_s)
        m_iu_kg = re.search(r"(\d+(?:\.\d+)?)\s*(?:iu|u|抗xa|axa)\s*/\s*kg", dose_s)
        m_iu = re.search(r"(\d+(?:\.\d+)?)\s*(?:iu|u|抗xa|axa)\b", dose_s) if not m_iu_kg else None
        m_mg = re.search(r"(\d+(?:\.\d+)?)\s*mg\b", dose_s) if not m_mg_kg else None

        if m_mg_kg:
            dose_tier = "high_therapeutic" if float(m_mg_kg.group(1)) >= 0.9 else "low_prophylactic"
        elif m_iu_kg:
            dose_tier = "high_therapeutic" if float(m_iu_kg.group(1)) >= 90.0 else "low_prophylactic"
        elif m_iu:
            iu_v = float(m_iu.group(1))
            if "那屈" in mname:
                dose_tier = "high_therapeutic" if iu_v >= 5700.0 else "low_prophylactic"
            elif "达肝" in mname:
                dose_tier = "high_therapeutic" if iu_v >= 7500.0 else "low_prophylactic"
            else:
                dose_tier = "high_therapeutic" if iu_v >= 6000.0 else "low_prophylactic"
        elif m_mg:
            mg_v = float(m_mg.group(1))
            dose_tier = "high_therapeutic" if mg_v >= 60.0 else "low_prophylactic"

        if dose_tier == "ambiguous":
            if any(k in ind_s for k in ("治疗性抗凝", "抗凝治疗", "桥接治疗", "急性冠脉", "ACS")) or (
                any(k in ind_s for k in ("DVT", "深静脉血栓", "肺栓塞", "PTE")) and "预防" not in ind_s
            ):
                dose_tier = "high_therapeutic"
            elif "预防" in ind_s and "治疗" not in ind_s:
                dose_tier = "low_prophylactic"
        elif any(k in ind_s for k in ("治疗性抗凝", "抗凝治疗", "桥接治疗")) and "预防" not in ind_s:
            dose_tier = "high_therapeutic"

        inferred_tier = dose_tier
        if dose_tier == "high_therapeutic":
            if is_qd or is_bid:
                inferred_reg = "high_therapeutic"
            else:
                inferred_reg = "high_therapeutic_freq_unknown"
        elif dose_tier == "low_prophylactic":
            if is_bid:
                inferred_reg = "low_prophylactic_bid"
            elif is_qd:
                inferred_reg = "low_prophylactic_qd"
            else:
                inferred_reg = "ambiguous"
        else:
            inferred_reg = "ambiguous"

    if exp:
        exp_map = {
            "prophylactic_qd": ("low_prophylactic_qd", "low_prophylactic", 720, 240, False),
            "low_prophylactic_qd": ("low_prophylactic_qd", "low_prophylactic", 720, 240, False),
            "prophylactic_bid": ("low_prophylactic_bid", "low_prophylactic", 720, 240, True),
            "low_prophylactic_bid": ("low_prophylactic_bid", "low_prophylactic", 720, 240, True),
            "therapeutic": ("high_therapeutic", "high_therapeutic", 1440, 240, True),
            "high_therapeutic": ("high_therapeutic", "high_therapeutic", 1440, 240, True),
            "high_therapeutic_qd": ("high_therapeutic", "high_therapeutic", 1440, 240, True),
            "high_therapeutic_bid": ("high_therapeutic", "high_therapeutic", 1440, 240, True),
        }
        if exp in exp_map:
            res_exp = exp_map[exp]
            if inferred_reg in ("low_prophylactic_qd", "low_prophylactic_bid", "high_therapeutic") and inferred_reg != res_exp[0]:
                return ("regimen_dose_mismatch", res_exp[1], res_exp[2], res_exp[3], res_exp[4])
            if inferred_tier in ("low_prophylactic", "high_therapeutic") and inferred_tier != res_exp[1]:
                return ("regimen_dose_mismatch", res_exp[1], res_exp[2], res_exp[3], res_exp[4])
            return res_exp

    if not isinstance(med_item, dict):
        return ("ambiguous", "ambiguous", None, 240, True)
    if inferred_reg == "high_therapeutic_freq_unknown":
        return ("high_therapeutic_freq_unknown", "high_therapeutic", None, 240, True)
    if inferred_reg == "high_therapeutic":
        return ("high_therapeutic", "high_therapeutic", 1440, 240, True)
    if inferred_reg == "low_prophylactic_bid":
        return ("low_prophylactic_bid", "low_prophylactic", 720, 240, True)
    if inferred_reg == "low_prophylactic_qd":
        return ("low_prophylactic_qd", "low_prophylactic", 720, 240, False)
    return ("ambiguous", "ambiguous", None, 240, True)


def check_perioperative_and_surgical_safety(
    procedure="",
    anesthesia="",
    medications=None,
    has_infected_obstruction=False,
    fever_c=None,
    puncture_hm=None,
    catheter_remove_hm=None,
    first_postop_dose_hm=None,
    lmwh_regimen=None,
    op_day=None,
    puncture_day=None,
    catheter_remove_day=None,
    first_postop_dose_day=None,
    has_indwelling_catheter=None,
    decompression_performed=None,
    op_end_day=None,
    op_end_hm=None,
    surgical_bleed_risk=None,
    last_preop_dose_day=None,
    last_preop_dose_hm=None,
    strict_minute=False,
):
    """ASRA shift/hour-level (optional strict_minute) regimen-specific neuraxial washout rules, op_end/bleed risk, EAU/WSES decompression, and endoluminal flag."""
    proc = str(procedure or "").strip()
    anes = str(anesthesia or "").strip()
    meds = list(medications or [])
    is_neuraxial = any(w in anes for w in ("腰硬联合", "椎管内", "硬膜外", "蛛网膜下腔", "腰麻"))
    if has_indwelling_catheter is None:
        if any(w in anes for w in ("硬膜外", "腰硬联合")):
            eff_catheter = True
        elif any(w in anes for w in ("单次腰麻", "单次蛛网膜", "腰麻", "蛛网膜下腔")) and "硬膜外" not in anes:
            eff_catheter = False
        else:
            eff_catheter = bool(catheter_remove_hm is not None)
    else:
        eff_catheter = bool(has_indwelling_catheter)
    is_endoluminal = any(w in proc for w in ("经尿道", "输尿管镜", "膀胱镜", "宫腔镜", "ERCP", "胃镜", "肠镜", "电切", "TURP", "碎石"))
    bleed_risk = str(surgical_bleed_risk or "").strip().lower()

    asra_rules = []
    asra_minute_checks = []
    status_flags = set()

    def _eff_asra_min(raw_min):
        if strict_minute:
            return int(raw_min)
        return {720: 600, 1440: 1260, 2880: 2520, 240: 210}.get(int(raw_min), int(raw_min))

    if is_neuraxial:
        asra_rules.append("ASRA椎管内麻醉红线：术前DOAC(利伐沙班/阿哌沙班/达比加群)须停满48-72h，氯吡格雷/替格瑞洛停药5-7d，预防量LMWH术前停满12h/治疗量LMWH停满24h。")
        asra_rules.append(
            "ASRA术后重启/拔管方案差异规则（按剂量层级与频次分型）："
            "(1) 预防低剂量QD LMWH：首剂距椎管内穿刺>=12h(720min)；可保留硬膜外导管，仅在拔管后再给药时须距拔管>=4h(240min)，且拔管须距末剂>=12h(720min)；"
            "(2) 预防低剂量BID LMWH：须先拔除硬膜外导管且拔管后>=4h(240min)方可给首剂，且首剂距穿刺>=12h(720min)；"
            "(3) 治疗高剂量LMWH（QD或BID）：术后至少延迟>=24h(1440min，高出血风险>=48-72h)且先拔管>=4h(240min)后恢复。"
        )
        med_names = " ".join(str(m.get("name") if isinstance(m, dict) else m) for m in meds)
        if any(k in med_names for k in ("利伐沙班", "阿哌沙班", "达比加群", "氯吡格雷", "替格瑞洛", "华法林")):
            asra_rules.append("检测到高出血风险抗栓药：须核查术前完整洗脱窗口，不可在未洗脱情况下实施椎管内麻醉。")

        has_lmwh = any(any(k in str(m.get("name") if isinstance(m, dict) else m) for k in ("低分子肝素", "依诺肝素", "那屈肝素", "达肝素")) for m in meds)
        has_ufh = any(
            ("肝素" in str(m.get("name") if isinstance(m, dict) else m))
            and not any(k in str(m.get("name") if isinstance(m, dict) else m) for k in ("低分子", "依诺", "那屈", "达肝"))
            for m in meds
        )
        if has_ufh and not has_lmwh:
            status_flags.add("insufficient_info")
            asra_minute_checks.append({
                "regimen": "ufh_non_lmwh", "dose_tier": "ufh", "status": "insufficient_info",
                "detail": "普通肝素(UFH)与LMWH ASRA规则不同（4-6h及aPTT/血小板监测），不可套用LMWH分钟规则",
            })
        elif has_lmwh or first_postop_dose_hm is not None or last_preop_dose_hm is not None:
            lmwh_med = None
            for m in meds:
                if isinstance(m, dict) and any(k in str(m.get("name") or "") for k in ("低分子肝素", "依诺肝素", "那屈肝素", "达肝素")):
                    lmwh_med = m
                    if first_postop_dose_hm is None and m.get("start_hm") and (op_day is None or int(m.get("start_day") or 0) >= int(op_day)):
                        first_postop_dose_hm = m.get("start_hm")
                        first_postop_dose_day = m.get("start_day")
                    break
            reg, dose_tier, req_p_min, req_c_min, req_rm_before = _classify_lmwh_asra_regimen(
                lmwh_med, explicit_regimen=lmwh_regimen
            )
            d_base = op_day
            p_day = puncture_day if puncture_day is not None else d_base
            c_day = catheter_remove_day if catheter_remove_day is not None else d_base
            f_day = first_postop_dose_day if first_postop_dose_day is not None else d_base
            oe_day = op_end_day if op_end_day is not None else d_base
            pre_day = last_preop_dose_day if last_preop_dose_day is not None else d_base
            p_mins = _hm_to_total_mins(p_day, puncture_hm) if (p_day is not None and puncture_hm) else None
            c_mins = _hm_to_total_mins(c_day, catheter_remove_hm) if (c_day is not None and catheter_remove_hm) else None
            f_mins = _hm_to_total_mins(f_day, first_postop_dose_hm) if (f_day is not None and first_postop_dose_hm) else None
            oe_mins = _hm_to_total_mins(oe_day, op_end_hm) if (oe_day is not None and op_end_hm) else None
            pre_mins = _hm_to_total_mins(pre_day, last_preop_dose_hm) if (pre_day is not None and last_preop_dose_hm) else None
            if p_mins is not None and isinstance(lmwh_med, dict) and lmwh_med.get("start_day") is not None:
                _enum_pre_post = _enumerate_effective_doses_mins(
                    lmwh_med,
                    los=lmwh_med.get("_los") or (max(c_day or 0, d_base or 0, int(lmwh_med.get("stop_day") or 5)) + 1),
                    discharge_hm="23:59",
                )
                if _enum_pre_post is not None:
                    if pre_mins is None:
                        _pre_hits = [t for t in _enum_pre_post if t <= p_mins]
                        if _pre_hits:
                            pre_mins = _pre_hits[-1]
                    if f_mins is None:
                        _post_hits = [t for t in _enum_pre_post if t > p_mins]
                        if _post_hits:
                            f_mins = _post_hits[0]

            if reg == "regimen_dose_mismatch":
                status_flags.add("violation")
                asra_minute_checks.append({
                    "regimen": reg, "dose_tier": dose_tier, "status": "violation",
                    "detail": "声明的 lmwh_regimen 与低分子肝素医嘱实际剂量/频次相互冲突",
                })
                asra_rules.append("ASRA分型冲突：lmwh_regimen 与医嘱实际剂量层级/频次不一致！")
            elif reg in ("ambiguous", "ufh_non_lmwh", "high_therapeutic_freq_unknown") or req_p_min is None:
                status_flags.add("insufficient_info")
                asra_minute_checks.append({
                    "regimen": reg, "dose_tier": dose_tier, "status": "insufficient_info",
                    "detail": "低分子肝素剂量层级或给药频次不明确，无法完成 ASRA 分钟级安全间距核验",
                })
            elif p_mins is None or (f_mins is None and pre_mins is None) or (f_mins is not None and eff_catheter and req_rm_before and c_mins is None):
                status_flags.add("insufficient_info")
                asra_minute_checks.append({
                    "regimen": reg, "dose_tier": dose_tier, "status": "insufficient_info",
                    "detail": "缺少穿刺/拔管(如留置导管且方案要求先拔管)/术后首剂精确日期与HH:MM时间戳，无法完成 ASRA 分钟级安全间距核验",
                })
            else:
                violated = False
                if pre_mins is not None:
                    req_pre_min = 1440 if dose_tier == "high_therapeutic" else 720
                    eff_pre_min = _eff_asra_min(req_pre_min)
                    gap_pre = p_mins - pre_mins
                    ok_pre = gap_pre >= eff_pre_min
                    asra_minute_checks.append({
                        "check": "last_preop_dose_to_puncture", "regimen": reg, "dose_tier": dose_tier,
                        "gap_minutes": gap_pre, "required_minutes": req_pre_min, "effective_min_minutes": eff_pre_min,
                        "status": "pass" if ok_pre else "violation",
                    })
                    if not ok_pre:
                        violated = True
                        asra_rules.append(f"ASRA术前洗脱冲突：末次术前LMWH至穿刺间隔 {gap_pre} min < 要求 {eff_pre_min} min！")

                if f_mins is not None:
                    eff_p_min = _eff_asra_min(req_p_min)
                    gap_p = f_mins - p_mins
                    ok_p = gap_p >= eff_p_min
                    asra_minute_checks.append({
                        "check": "puncture_to_first_dose", "regimen": reg, "dose_tier": dose_tier,
                        "gap_minutes": gap_p, "required_minutes": req_p_min, "effective_min_minutes": eff_p_min,
                        "status": "pass" if ok_p else "violation",
                    })
                    if not ok_p:
                        violated = True
                        asra_rules.append(f"ASRA安全间隔冲突：穿刺至首剂间隔 {gap_p} min < 要求 {eff_p_min} min（{reg}）！")

                    if oe_mins is not None and dose_tier == "high_therapeutic":
                        req_oe_min = 2880 if bleed_risk == "high" else 1440
                        eff_oe_min = _eff_asra_min(req_oe_min)
                        gap_oe = f_mins - oe_mins
                        ok_oe = gap_oe >= eff_oe_min
                        asra_minute_checks.append({
                            "check": "op_end_to_first_dose", "regimen": reg, "dose_tier": dose_tier,
                            "surgical_bleed_risk": bleed_risk or "standard",
                            "gap_minutes": gap_oe, "required_minutes": req_oe_min, "effective_min_minutes": eff_oe_min,
                            "status": "pass" if ok_oe else "violation",
                        })
                        if not ok_oe:
                            violated = True
                            asra_rules.append(f"ASRA术后出血冲突：术毕至治疗量LMWH首剂间隔 {gap_oe} min < 要求 {eff_oe_min} min！")

                    if not eff_catheter:
                        asra_minute_checks.append({
                            "check": "catheter_removal_to_first_dose", "regimen": reg, "dose_tier": dose_tier,
                            "status": "not_applicable_no_catheter",
                            "detail": "单次蛛网膜下腔麻醉无硬膜外导管留置，不适用拔管间隔检查",
                        })
                    elif c_mins is not None:
                        enum_doses = None
                        if isinstance(lmwh_med, dict) and lmwh_med.get("start_day") is not None:
                            enum_doses = _enumerate_effective_doses_mins(
                                lmwh_med, los=lmwh_med.get("_los") or (max(c_day or 0, d_base or 0) + 5), discharge_hm="23:59",
                            )
                        if (not req_rm_before) and (c_mins > f_mins):
                            if enum_doses is not None:
                                before_rm = [t for t in enum_doses if t <= c_mins]
                                after_rm = [t for t in enum_doses if t > c_mins]
                                last_qd_before_rm = before_rm[-1] if before_rm else f_mins
                                next_qd_after_rm = after_rm[0] if after_rm else None
                            else:
                                last_qd_before_rm = f_mins + ((c_mins - f_mins) // 1440) * 1440
                                stop_m_cap = (
                                    _hm_to_total_mins(int(lmwh_med["stop_day"]), str(lmwh_med.get("stop_hm") or "23:59"))
                                    if isinstance(lmwh_med, dict) and lmwh_med.get("stop_day") is not None else None
                                )
                                cand_next = last_qd_before_rm + 1440
                                next_qd_after_rm = None if (stop_m_cap is not None and cand_next > stop_m_cap) else cand_next
                            eff_rm_min = _eff_asra_min(720)
                            gap_dose_to_rm = c_mins - last_qd_before_rm
                            ok_rm = gap_dose_to_rm >= eff_rm_min
                            asra_minute_checks.append({
                                "check": "dose_to_catheter_removal", "regimen": reg, "dose_tier": dose_tier,
                                "gap_minutes": gap_dose_to_rm, "required_minutes": 720, "effective_min_minutes": eff_rm_min,
                                "status": "pass" if ok_rm else "violation",
                                "detail": "预防低剂量QD留置导管后拔管前须距最近一次给药>=12h" if not ok_rm else "预防低剂量QD留置导管拔管距末剂符合安全间隔",
                            })
                            if not ok_rm:
                                violated = True
                                asra_rules.append(f"ASRA拔管冲突：末剂预防量QD LMWH至硬膜外拔管间隔 {gap_dose_to_rm} min < {eff_rm_min} min！")
                            if next_qd_after_rm is not None:
                                eff_rm_next = _eff_asra_min(240)
                                gap_rm_next = next_qd_after_rm - c_mins
                                ok_rm_next = gap_rm_next >= eff_rm_next
                                asra_minute_checks.append({
                                    "check": "catheter_removal_to_next_dose", "regimen": reg, "dose_tier": dose_tier,
                                    "gap_minutes": gap_rm_next, "required_minutes": 240, "effective_min_minutes": eff_rm_next,
                                    "status": "pass" if ok_rm_next else "violation",
                                    "detail": "ASRA第5版要求硬膜外拔管后下一剂LMWH须间隔>=4h" if not ok_rm_next else "拔管至下一剂间隔符合安全间隔",
                                })
                                if not ok_rm_next:
                                    violated = True
                                    asra_rules.append(f"ASRA拔管后给药冲突：硬膜外导管拔除至下一剂LMWH间隔 {gap_rm_next} min < {eff_rm_next} min！")
                        else:
                            eff_c_min = _eff_asra_min(req_c_min)
                            gap_c = f_mins - c_mins
                            ok_c = (gap_c >= eff_c_min) and (not req_rm_before or f_mins > c_mins)
                            asra_minute_checks.append({
                                "check": "catheter_removal_to_first_dose", "regimen": reg, "dose_tier": dose_tier,
                                "gap_minutes": gap_c, "required_minutes": req_c_min, "effective_min_minutes": eff_c_min,
                                "status": "pass" if ok_c else "violation",
                            })
                            if not ok_c:
                                violated = True
                                asra_rules.append(f"ASRA安全间隔冲突：硬膜外导管拔除至首剂间隔 {gap_c} min < 要求 {eff_c_min} min（{reg}）！")
                status_flags.add("violation" if violated else "pass")
        else:
            status_flags.add("pass")

    decompression_alerts = []
    has_fever = fever_c is not None and float(fever_c) >= 38.0
    if has_infected_obstruction or (has_fever and any(w in proc for w in ("碎石", "取石", "胆囊", "胆管"))):
        decompression_alerts.append(
            "EAU/WSES感染性梗阻红线：尿路或胆道梗阻伴脓毒症/发热感染时，严禁急性期直接行确定性碎石！"
            "必须及时实施急诊/早期置管引流减压（如双J管/经皮肾造瘘/ENBD/PTCD）并联合有效抗感染控制感染源，待感染完全控制后再择期二期确定性手术（不可仅用抗感染代替急需的梗阻减压）。"
        )
        if decompression_performed is True:
            status_flags.add("pass")
        elif decompression_performed is False:
            status_flags.add("violation")
        else:
            status_flags.add("insufficient_info")

    endoluminal_note = (
        "经尿道/腔镜微创无体表皮肤切口：严禁套用“切口敷料干洁/切口愈合良好/拆线”模板；"
        "三腔尿管、持续膀胱冲洗、鼻胆管或双J管属于腔内导尿/支架而非体表手术切口引流管。"
        if is_endoluminal else ""
    )
    if "violation" in status_flags:
        val_status = "violation"
    elif "insufficient_info" in status_flags:
        val_status = "insufficient_info"
    elif "pass" in status_flags or is_endoluminal or proc or anes:
        val_status = "pass"
    else:
        val_status = "not_applicable"

    return {
        "tool": "check_perioperative_and_surgical_safety",
        "validation_status": val_status,
        "rule_scope": "perioperative_and_surgical_safety",
        "inputs_used": {
            "procedure": proc, "anesthesia": anes, "op_day": op_day,
            "op_end_day": op_end_day, "op_end_hm": op_end_hm, "surgical_bleed_risk": surgical_bleed_risk,
            "puncture_day": puncture_day, "puncture_hm": puncture_hm,
            "catheter_remove_day": catheter_remove_day, "catheter_remove_hm": catheter_remove_hm,
            "first_postop_dose_day": first_postop_dose_day, "first_postop_dose_hm": first_postop_dose_hm,
            "last_preop_dose_day": last_preop_dose_day, "last_preop_dose_hm": last_preop_dose_hm,
            "has_indwelling_catheter": eff_catheter, "lmwh_regimen": lmwh_regimen,
            "has_infected_obstruction": bool(has_infected_obstruction), "fever_c": fever_c,
            "decompression_performed": decompression_performed,
        },
        "procedure": proc,
        "anesthesia": anes,
        "is_neuraxial_anesthesia": is_neuraxial,
        "has_indwelling_catheter": eff_catheter,
        "is_endoluminal_no_skin_incision": is_endoluminal,
        "endoluminal_note": endoluminal_note,
        "asra_neuraxial_rules": asra_rules,
        "asra_minute_checks": asra_minute_checks,
        "infected_obstruction_alerts": decompression_alerts,
        "guidelines": ["ASRA Regional Anesthesia Anticoagulation Guidelines (5th Ed)", "EAU Urolithiasis / WSES Intra-abdominal Infection Guidelines"],
    }


def check_microbiology_and_exam_turnaround(exams, los=6, medications=None):
    """Verify day-level culture incubation bounds, 24h cross-day collection turnaround, and planned active-day bounds."""
    los_i = int(los or 6)
    exam_reports = []
    alerts = []

    for ex in (exams or []):
        if not isinstance(ex, dict):
            continue
        eid = str(ex.get("id") or "")
        nm = str(ex.get("name") or "")
        kind = str(ex.get("kind") or "")
        od = int(ex.get("order_day") or 0)
        rd = int(ex.get("result_day") or od)
        ohm = str(ex.get("order_hm") or "00:00")
        rhm = str(ex.get("result_hm") or "00:00")
        pend = bool(ex.get("pending_at_discharge"))
        elapsed_d = rd - od
        om = _hm_to_total_mins(od, ohm)
        rm = _hm_to_total_mins(rd, rhm)
        elapsed_mins = (rm - om) if (om is not None and rm is not None) else (elapsed_d * 1440)
        item = {
            "id": eid, "name": nm, "order_day": od, "order_hm": ohm, "result_day": rd, "result_hm": rhm,
            "pending_at_discharge": pend, "elapsed_days": elapsed_d, "elapsed_minutes": elapsed_mins,
        }

        is_culture = (kind == "培养") or ("培养" in nm)
        if is_culture:
            max_hrs = max(0, int(elapsed_mins // 60))
            max_days = max(0, elapsed_d)
            item["max_allowed_claim_days"] = max_days
            item["max_allowed_claim_hours"] = max_hrs
            item["claim_guard"] = (
                f"当前采样至回报跨度为 {max_days} 天（约 {max_hrs} 小时），"
                f"最多可写“培养{max_days}天/{max_hrs}小时未见细菌生长”，严禁超过该跨度！"
            )
            if not pend and rd < od + 1:
                alerts.append(f"{eid}({nm})：微生物培养不可当日即时回报阴性/阳性结果，须 result_day >= order_day + 1 或设 pending_at_discharge=true。")
        if ("24小时" in nm or "24h" in nm.lower()) and not pend and rd < od + 1:
            alerts.append(f"{eid}({nm})：24小时留尿/动态监测须满足跨日条件 result_day >= order_day + 1（当前 od={od}, rd={rd}）。")
        if not pend and (rd > los_i or od > los_i):
            alerts.append(f"{eid}({nm})：非待回报检查日期({od}->{rd})不可超过住院总天数 los={los_i}。")
        exam_reports.append(item)

    med_alerts = []
    for m in (medications or []):
        if not isinstance(m, dict):
            continue
        mname = str(m.get("name") or "")
        ind = f"{m.get('indication') or ''} {m.get('target_condition') or ''}"
        m_tot = re.search(r"总疗程[^\d\n]{0,4}(\d+)\s*[天日]", ind)
        if m.get("discharge_med") and m_tot:
            tot_d = int(m_tot.group(1))
            act_d = _order_active_days(m, default_los=los_i)
            inpatient_d = len(act_d) if act_d is not None else max(1, los_i - int(m.get("start_day") or 0) + 1)
            if tot_d <= inpatient_d:
                med_alerts.append(f"{mname}({ind})：出院带药所写总疗程({tot_d}天)不得小于或等于住院实际用药天数({inpatient_d}天)。")

    val_status = "violation" if (alerts or med_alerts) else ("pass" if (exam_reports or medications) else "not_applicable")
    return {
        "tool": "check_microbiology_and_exam_turnaround",
        "validation_status": val_status,
        "rule_scope": "microbiology_and_exam_turnaround",
        "inputs_used": {"los": los_i, "exam_count": len(exam_reports), "medication_count": len(medications or [])},
        "los": los_i,
        "exam_turnarounds": exam_reports,
        "turnaround_alerts": alerts,
        "medication_course_alerts": med_alerts,
    }


_HISTORICAL_CR_CLAUSE_RE = re.compile(
    r"(?:既往|外院|此前|曾查|基线|\d+\s*(?:余?年|个?月)前|半年前)[^。\n；;，,]{0,28}"
)


def _strip_stale_cr_clauses(txt):
    """Strip historical/outpatient Cr clauses while preserving recent (<=7d / <=72h / 昨日 / 今日门诊) baseline SCr."""
    parts = re.split(r"([。；;\n，,]+)", str(txt or ""))
    out = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            out.append(part)
            continue
        if re.search(
            r"(?:入院前|近)\s*(?:[1-7一二两三四五六七]\s*[天日](?:内)?|(?:24|48|72)\s*小时(?:内)?)|昨日|今日(?:急诊|门诊|入院前)",
            part,
        ) and not re.search(r"\d+\s*(?:余?年|个?月)前|半年前", part):
            out.append(part)
        else:
            out.append(_HISTORICAL_CR_CLAUSE_RE.sub("", part))
    return "".join(out)


def parse_neuraxial_timings(anes_detail, surg=None):
    """Single shared parser for neuraxial puncture & epidural catheter removal timings (ignores endotracheal/urinary/drain tubes)."""
    anes_det = str(anes_detail or "")
    sd = int((surg or {}).get("do_day") or 0) if isinstance(surg, dict) and (surg or {}).get("do_day") is not None else None
    anes_type_txt = f"{anes_det} {(surg or {}).get('anesthesia') or ''}" if isinstance(surg, dict) else anes_det
    is_neuraxial_ctx = any(k in anes_type_txt for k in ("椎管内", "腰硬", "硬膜外", "腰麻", "蛛网膜下腔"))
    m_punc = re.search(r"(?:穿刺|椎管内麻醉(?:开始)?)[^\d\n。；;]{0,16}?(?:第(\d+)天\s*)?(\d{2}:\d{2})", anes_det)
    if not m_punc:
        m_punc = re.search(r"(?:第(\d+)天\s*)?(\d{2}:\d{2})[^\n。；;]{0,12}(?:穿刺|椎管内麻醉)", anes_det)
    if not m_punc and is_neuraxial_ctx:
        m_punc = re.search(r"麻醉开始(?:时间)?[^\d\n。；;]{0,18}?(?:第(\d+)天\s*)?(\d{2}:\d{2})", anes_det)
    punc_day = int(m_punc.group(1)) if (m_punc and m_punc.group(1)) else (sd if (m_punc or (is_neuraxial_ctx and isinstance(surg, dict) and surg.get("anes_start_hm"))) else None)
    punc_hm = m_punc.group(2) if m_punc else (surg.get("anes_start_hm") if (is_neuraxial_ctx and isinstance(surg, dict) and surg.get("anes_start_hm")) else None)

    non_epi_guard = r"(?!(?:气管|导尿|三腔|胃|胆|腹腔|胸腔))"
    opt_dt = r"(?:[（(][^）)\n]{0,16}[）)]\s*)?"
    rm_pats = (
        rf"(?:硬膜外导管|硬膜外留置管|硬膜外管)[^。\n；;\d]{{0,36}}?(?:(术后)\s*第\s*(\d+)\s*天\s*|第\s*(\d+)\s*天\s*)?{opt_dt}(\d{{2}}:\d{{2}})[^，,。\n；;]{{0,12}}?(?:拔除|拔管)",
        rf"(?:硬膜外导管|硬膜外留置管|硬膜外管)[^。\n；;]{{0,24}}?(?:拔除|拔管)[^\d。\n；;]{{0,18}}?(?:(术后)\s*第\s*(\d+)\s*天\s*|第\s*(\d+)\s*天\s*)?{opt_dt}(\d{{2}}:\d{{2}})",
        r"(?:(术后)\s*第\s*(\d+)\s*天\s*|第\s*(\d+)\s*天\s*)?(\d{2}:\d{2})[^，,\n。；;]{0,12}(?:硬膜外导管|硬膜外留置管|硬膜外管)(?:拔除|拔管)",
        r"(?:(术后)\s*第\s*(\d+)\s*天\s*|第\s*(\d+)\s*天\s*)?(\d{2}:\d{2})[^，,\n。；;]{0,8}?(?:拔除|拔管)[^，,。\n；;]{0,8}?(?:硬膜外导管|硬膜外留置管|硬膜外管)",
        rf"{non_epi_guard}(?:椎管内|腰硬联合)[^。\n；;]{{0,18}}(?:导管|留置管)[^。\n；;]{{0,24}}?(?:(术后)\s*第\s*(\d+)\s*天\s*|第\s*(\d+)\s*天\s*)?{opt_dt}(\d{{2}}:\d{{2}})[^，,。\n；;]{{0,12}}?(?:拔除|拔管)",
        rf"{non_epi_guard}(?:椎管内|腰硬联合)[^。\n；;]{{0,18}}(?:导管|留置管)[^。\n；;]{{0,20}}?(?:拔除|拔管)[^\d。\n；;]{{0,18}}?(?:(术后)\s*第\s*(\d+)\s*天\s*|第\s*(\d+)\s*天\s*)?{opt_dt}(\d{{2}}:\d{{2}})",
    )
    m_rm = None
    for cl_ane in re.split(r"[。；;\n]+", anes_det):
        for pat_rm in rm_pats:
            m_rm = re.search(pat_rm, cl_ane)
            if m_rm:
                break
        if m_rm:
            break
    if m_rm:
        is_postop_rel = bool(m_rm.group(1))
        rel_or_abs_d = m_rm.group(2) or m_rm.group(3)
        if rel_or_abs_d is not None:
            cat_rm_day = (sd + int(rel_or_abs_d)) if (is_postop_rel and sd is not None) else int(rel_or_abs_d)
        else:
            cat_rm_day = sd
        cat_rm_hm = m_rm.group(4)
    else:
        cat_rm_day = None
        cat_rm_hm = None
    return {
        "puncture_day": punc_day,
        "puncture_hm": punc_hm,
        "catheter_remove_day": cat_rm_day,
        "catheter_remove_hm": cat_rm_hm,
        "op_end_day": sd,
        "op_end_hm": (surg or {}).get("op_end_hm") if isinstance(surg, dict) else None,
    }


def _extract_latest_scr_umol(script, as_of_ts=None):
    """Extract chronologically latest current serum creatinine (umol/L) at or before as_of_ts without premature leakage."""
    dp = (script or {}).get("diagnosis_plan") or {}
    exams = [e for e in ((script or {}).get("exams") or []) if isinstance(e, dict)]
    exam_ts = {}
    events = []
    for e in exams:
        eid = str(e.get("id") or "")
        if e.get("pending_at_discharge"):
            continue
        ts_e = (int(e.get("result_day") or 0), str(e.get("result_hm") or "23:59"))
        if eid:
            exam_ts[eid] = ts_e
        if as_of_ts is not None and ts_e > as_of_ts:
            continue
        events.append((ts_e, 2, str(e.get("finding") or "")))

    for s in (dp.get("secondary_diagnoses") or []):
        if not isinstance(s, dict):
            continue
        bas_s = str(s.get("basis") or "")
        seid = str(s.get("exam_id") or "").strip()
        if seid:
            ts_s = exam_ts.get(seid)
            if ts_s is not None and (as_of_ts is None or ts_s <= as_of_ts):
                events.append((ts_s, 1, bas_s))
        elif str(s.get("source") or "") in ("pre_existing", "admit_finding"):
            events.append(((0, "09:30"), 0, _strip_stale_cr_clauses(bas_s)))

    prior_ev = str(dp.get("prior_evidence_source") or "")
    if prior_ev:
        events.append(((0, "09:30"), 0, _strip_stale_cr_clauses(prior_ev)))
    if dp.get("admit_state") == "确诊" and prior_ev:
        events.append(((0, "09:30"), 1, _strip_stale_cr_clauses(str(dp.get("confirm_basis") or ""))))
    else:
        ceid = str(dp.get("confirm_exam_id") or "").strip()
        if ceid and ceid in exam_ts:
            ts_c = exam_ts[ceid]
            if as_of_ts is None or ts_c <= as_of_ts:
                events.append((ts_c, 1, str(dp.get("confirm_basis") or "")))

    events.append(((0, "09:30"), 0, _strip_stale_cr_clauses(str((script or {}).get("past_history") or ""))))
    events.append(((0, "09:30"), 0, _strip_stale_cr_clauses(str((script or {}).get("hpi") or ""))))
    events.sort(key=lambda x: (x[0], x[1]))
    latest_val = None
    for _, _, txt in events:
        for m in re.finditer(r"(?:血?肌酐|Cr|Scr)\s*[:：约=]?\s*(\d{2,4}(?:\.\d+)?)\s*(?:μmol|umol)", txt, re.I):
            latest_val = float(m.group(1))
    return latest_val


def _egfr_matches_declared_ckd(ev, decl_stg, decl_sub):
    exp_stg = 1 if ev >= 90.0 else (2 if ev >= 60.0 else (3 if ev >= 30.0 else (4 if ev >= 15.0 else 5)))
    if decl_stg != exp_stg:
        boundaries = {1: (90.0,), 2: (60.0, 90.0), 3: (30.0, 60.0), 4: (15.0, 30.0), 5: (15.0,)}
        near_bound = any(abs(ev - b) <= 1.5 for b in boundaries.get(exp_stg, ()) if b in boundaries.get(decl_stg, ()))
        if not near_bound:
            return False
    if decl_stg == 3 and decl_sub in ("a", "b"):
        return (ev >= 43.0) if decl_sub == "a" else (ev <= 47.0)
    return True


def validate_ckd_chronicity_and_staging_v10(script, profile):
    """Single source of truth for KDIGO CKD chronicity (>=3m / atrophy / pathology) and eGFR G1-G5 stage match."""
    dp = (script or {}).get("diagnosis_plan") or {}
    exams = [e for e in ((script or {}).get("exams") or []) if isinstance(e, dict)]
    pdx_full = str(dp.get("primary_dx_full") or "")
    raw_pdx_macro = str((profile or {}).get("primary_dx_raw") or "")
    age_v = float((profile or {}).get("age") or 0.0)
    sex_s = str((profile or {}).get("sex") or "")
    neg_strip_re = re.compile(r"(?:否认|无|未见|未提示)[^。\n；;，,]*")
    chron_raw = f"{script.get('hpi') or ''}。{script.get('past_history') or ''}。{dp.get('prior_evidence_source') or ''}"
    chron_pos = neg_strip_re.sub("", chron_raw)
    exam_chron_pos = neg_strip_re.sub(
        "", " ".join(str(e.get("finding") or "") for e in exams if not e.get("pending_at_discharge"))
    )
    all_sec_ren_txt = " ".join(str(s.get("basis") or "") for s in (dp.get("secondary_diagnoses") or []))
    renal_exams_sorted = sorted(
        [
            e for e in exams
            if not e.get("pending_at_discharge") and any(w in f"{e.get('name') or ''} {e.get('finding') or ''}" for w in ("肌酐", "eGFR", "肾功"))
        ],
        key=lambda e: (int(e.get("result_day") or 0), str(e.get("result_hm") or "")),
    )
    renal_exam_fd = " ".join(str(e.get("finding") or "") for e in renal_exams_sorted)
    ckd_chron_re = re.compile(
        r"(?:慢性肾脏病|肾病|肾炎|肾功(?:能)?(?:异常|不全|减退|衰竭)|蛋白尿|微量白蛋白尿|UACR|血?肌酐|Scr|Cr|eGFR|肾小球滤过率|CKD)"
        r"(?:[^\n，,。；;]{0,36}|[^\n。；;]{0,60}(?:病程|确诊|发现)[^\n，,。；;]{0,12})(?:>=|≥|>|超过|达|余|约|已|病史|史)?\s*(?:[3-9]\d?\s*个?月|[一二两三四五六七八九十\d]+\s*年|半年|(?:9\d|[1-9]\d{2,})\s*[天日])"
        r"|(?:(?:^|[。；;，,\s])|(?:既往|外院|明确|曾查)[^\n，,。；;]{0,14})(?:[3-9]\d?\s*个?月|[一二两三四五六七八九十\d]+\s*年余?前?|半年|(?:9\d|[1-9]\d{2,})\s*[天日])(?:余?前)?[^\n，,。；;]{0,30}(?:慢性肾脏病|肾病|肾炎|肾功|蛋白尿|肌酐|eGFR|CKD)"
        r"|(?:双肾萎缩|肾脏缩小|皮髓质分界不清|皮质变薄|慢性肾小球硬化|肾穿刺活检[^\n。；;]{0,18}慢性)"
    )
    ckd_dx_re = re.compile(r"慢性肾脏病|CKD|糖尿病肾病|高血压肾病|慢性肾功能不全|慢性肾衰竭", re.I)
    dx_neg_ckd_re = re.compile(r"(?:暂不诊断|不诊断|暂不考虑|不考虑|排除|除外|非|否认|无|未见|待排|待查)[^，,。；;（）()]*")

    ckd_candidates = [("primary", pdx_full, f"{neg_strip_re.sub('', str(dp.get('confirm_basis') or ''))} {chron_pos} {exam_chron_pos}")] + [
        (str(s.get("source") or "pre_existing"), str(s.get("name") or ""), f"{neg_strip_re.sub('', str(s.get('basis') or ''))} {chron_pos} {exam_chron_pos}")
        for s in (dp.get("secondary_diagnoses") or []) if isinstance(s, dict)
    ]
    errors = []
    for _, dx_ckd, bas_ckd in ckd_candidates:
        dx_ckd_pos = dx_neg_ckd_re.sub("", dx_ckd)
        if not ckd_dx_re.search(dx_ckd_pos):
            continue
        if not ckd_chron_re.search(bas_ckd):
            errors.append(f"CONTRACT_CKD_STAGE_MISMATCH_OR_ACUTE_UNPROVEN:missing_3m_chronicity:{dx_ckd}")
            continue
        m_ckd = re.search(r"(?:慢性肾脏病|CKD)\s*(?:G)?([1-5])\s*([ab])?(?:\s*期)?", dx_ckd_pos, re.I)
        if not m_ckd:
            m_num = re.search(r"([1-5])\s*([ab])?\s*期", dx_ckd_pos)
            if m_num:
                m_ckd = m_num
        if not m_ckd:
            continue
        decl_stg = int(m_ckd.group(1))
        decl_sub = (m_ckd.group(2) or "").lower()
        all_ckd_txt = f"{bas_ckd} {all_sec_ren_txt} {renal_exam_fd}"
        egfr_vals = []
        for m_eg in re.finditer(r"eGFR(?:\s*[（(][^）)\n]{0,20}[）)])?\s*(?:约为|约|为|:|：|=|≈)?\s*(\d{1,3}(?:\.\d+)?)", all_ckd_txt, re.I):
            ev = float(m_eg.group(1))
            if abs(ev - 1.73) < 0.02 or ev <= 0.0 or ev > 180.0:
                continue
            egfr_vals.append(ev)
        if not egfr_vals and age_v >= 18.0:
            for m_scr in re.finditer(r"(?:血?肌酐|Cr|Scr)[^\d\n]{0,8}(\d{2,4}(?:\.\d+)?)\s*(?:μmol|umol)", all_ckd_txt, re.I):
                egfr_vals.append(_compute_ckd_epi_2021(float(m_scr.group(1)), age_v, sex_s))
        if egfr_vals and not any(_egfr_matches_declared_ckd(ev, decl_stg, decl_sub) for ev in egfr_vals):
            ev0 = egfr_vals[0]
            exp_stg = 1 if ev0 >= 90.0 else (2 if ev0 >= 60.0 else (3 if ev0 >= 30.0 else (4 if ev0 >= 15.0 else 5)))
            exp_sub = ("a" if ev0 >= 45.0 else "b") if exp_stg == 3 else ""
            errors.append(
                f"CONTRACT_CKD_STAGE_MISMATCH_OR_ACUTE_UNPROVEN:{dx_ckd}:eGFR={ev0}->expected=G{exp_stg}{exp_sub}"
            )
    return errors


def validate_non_diabetic_metabolic_indications(meds, all_dx_txt, extra_ctx=""):
    """Allow insulin for hyperkalemia/ketoacidosis & SGLT2i for CKD/HF without requiring diabetes."""
    ctx = f"{all_dx_txt or ''} {extra_ctx or ''}"
    has_dm = any(w in ctx for w in ("糖尿病", "血糖升高", "高血糖", "胰岛素抵抗", "酮症"))
    has_hyperk = any(w in ctx for w in ("高钾", "高钾血症", "血钾升高"))
    has_hf = any(w in ctx for w in ("心衰", "心力衰竭", "HFrEF", "HFmrEF", "HFpEF", "心功能不全"))
    has_ckd = bool(re.search(r"慢性肾脏病|CKD|糖尿病肾病|蛋白尿|微量白蛋白尿", ctx, re.I))
    errors = []
    for m in (meds or []):
        if not isinstance(m, dict):
            continue
        mname = str(m.get("name") or "")
        ind_s = f"{m.get('indication') or ''} {m.get('target_condition') or ''}"
        m_ctx = f"{ctx} {ind_s}"
        if "胰岛素" in mname:
            if not (has_dm or has_hyperk or any(w in m_ctx for w in ("高钾", "高血糖", "降钾", "糖尿病"))):
                errors.append(f"CONTRACT_MED_WITHOUT_INDICATION:{mname}")
        elif any(sg in mname for sg in ("达格列净", "恩格列净", "卡格列净", "艾托格列净", "恒格列净")):
            if not (has_dm or has_hf or has_ckd):
                errors.append(f"CONTRACT_MED_WITHOUT_INDICATION:{mname}")
        elif any(dm in mname for dm in ("二甲双胍", "格列", "阿卡波糖", "西格列汀", "利格列汀", "沙格列汀", "吡格列酮", "司美格鲁肽", "利拉鲁肽")):
            if not has_dm:
                errors.append(f"CONTRACT_MED_WITHOUT_INDICATION:{mname}")
    return errors


def validate_script_cdss_invariants(script, profile, strict_minute=True):
    """Deterministic CDSS invariant check executed on EVERY Layer-2 script attempt."""
    violations = []
    insufficient = []
    rules_applied = []

    if not isinstance(script, dict) or not isinstance(profile, dict):
        return {"status": "insufficient_info", "violations": [], "insufficient_info": ["missing_script_or_profile"], "rules_applied": []}

    age_v = float(profile["age"]) if profile.get("age") is not None else 40.0
    sex_s = str(profile.get("sex") or "").strip()
    dp = script.get("diagnosis_plan") or {}
    tr = script.get("treatments") or {}
    meds = list(tr.get("medications") or [])
    surg = tr.get("surgery")
    pdx_full = str(dp.get("primary_dx_full") or "")
    sec_dxs = list(dp.get("secondary_diagnoses") or [])
    all_dx = f"{pdx_full} " + " ".join(str(s.get("name") or "") for s in sec_dxs)
    los_v = int(profile.get("los") or 5)

    # 0. Dataset non-surgical constraint incompatibility check
    if not profile.get("surgical"):
        incompat_kw = ("弥漫性腹膜炎", "急性化脓性腹膜炎", "消化道穿孔", "绞窄性肠梗阻", "脓毒性休克伴胆道梗阻")
        neg_strip_emerg_re = re.compile(r"(?:未见|无|排除|否认|不支持|未发现|未提示)[^，,。；;\n]*")
        pos_all_dx = neg_strip_emerg_re.sub("", all_dx)
        pos_exam_dx_ctx = pos_all_dx + " " + " ".join(
            neg_strip_emerg_re.sub("", str(e.get("finding") or ""))
            for e in (script.get("exams") or [])
        )
        if any(w in pos_all_dx for w in incompat_kw) or (
            any(w in pos_all_dx for w in ("脓毒", "休克")) and any(w in pos_exam_dx_ctx for w in ("梗阻", "嵌顿", "肾积水", "输尿管结石", "胆总管结石"))
        ):
            return {
                "status": "constraint_incompatible",
                "violations": [f"CONSTRAINT_INCOMPATIBLE_NONSURGICAL_EMERGENCY:{pdx_full}"],
                "insufficient_info": [],
                "rules_applied": ["dataset_surgical_boundary_check"],
            }

    # 1. Pediatric weight requirement (script must carry explicit weight_kg; synthetic_weight_kg used for adult/adolescent CrCl if omitted)
    w_kg_script = script.get("weight_kg")
    w_kg = w_kg_script if (w_kg_script is not None and float(w_kg_script) > 0) else profile.get("synthetic_weight_kg")
    if age_v < 14.0:
        rules_applied.append("pediatric_weight_guard")
        if w_kg_script is None or float(w_kg_script) <= 0:
            violations.append("SCRIPT_PED_MISSING_WEIGHT:年龄<14岁必须提供体重 weight_kg")

    # 2. Cockcroft-Gault CrCl DOAC dosing check (per-medication indication + timestamped SCr)
    doac_meds = [m for m in meds if any(k in str(m.get("name") or "") for k in ("利伐沙班", "达比加群", "阿哌沙班"))]
    if doac_meds:
        rules_applied.append("cockcroft_gault_doac_renal_check")
        has_global_af = any(w in all_dx for w in ("房颤", "心房颤动", "NVAF"))
        has_global_vte = any(w in all_dx for w in ("DVT", "深静脉血栓", "肺栓塞", "PTE", "VTE", "静脉血栓"))
        for m in doac_meds:
            mname = str(m.get("name") or "")
            if age_v < 18.0:
                insufficient.append(f"SCRIPT_DOAC_ADOLESCENT_SPECIALIST_REQUIRED:{mname}:age={age_v}<18")
                continue
            dec_ts = (int(m.get("decide_day") if m.get("decide_day") is not None else (m.get("start_day") or 0)), str(m.get("decide_hm") or m.get("start_hm") or "23:59"))
            scr_umol = _extract_latest_scr_umol(script, as_of_ts=dec_ts)
            if w_kg is None or float(w_kg) <= 0 or scr_umol is None or not sex_s:
                insufficient.append(f"SCRIPT_DOAC_CRCL_INSUFFICIENT_INFO:{mname}:缺少weight_kg或决策前肌酐")
                continue
            crcl = _compute_cg_crcl(scr_umol, age_v, sex_s, float(w_kg))
            ind_self = f"{m.get('indication') or ''} {m.get('target_condition') or ''}".strip()
            is_afib = any(w in ind_self for w in ("房颤", "心房颤动", "NVAF")) if ind_self else (has_global_af and not has_global_vte)
            is_vte = any(w in ind_self for w in ("DVT", "深静脉血栓", "肺栓塞", "PTE", "VTE", "静脉血栓")) if ind_self else (has_global_vte and not has_global_af)
            if not ind_self and has_global_af and has_global_vte:
                insufficient.append(f"SCRIPT_DOAC_DUAL_INDICATION_AMBIGUOUS:{mname}:同时存在房颤与VTE且未在医嘱写明各自适应证")
                continue
            parsed = _parse_med_dose_and_freq(m.get("dose"), m.get("freq"))
            if parsed["mg"] is None or parsed["per_day"] is None:
                insufficient.append(f"SCRIPT_DOAC_UNPARSEABLE_RX:{mname}:{m.get('dose')}_{m.get('freq')}")
                continue
            pl_hours_s = m.get("parenteral_leadin_hours")
            pl_hours_sv = float(pl_hours_s) if pl_hours_s is not None else None
            if pl_hours_sv is None and "达比加群" in mname and is_vte and not is_afib and m.get("start_day") is not None:
                dab_st_min = _hm_to_total_mins(int(m["start_day"]), m.get("start_hm") or "00:00")
                if dab_st_min is not None:
                    clipped_ivs = []
                    for pm in meds:
                        if pm is m or not re.search(r"普通肝素|低分子?肝素|依诺肝素|那屈肝素|达肝素|磺达肝癸钠", str(pm.get("name") or "")):
                            continue
                        p_ivs = _order_active_intervals_mins(pm, los=los_v, discharge_hm="23:59")
                        for pa, pb in (p_ivs or []):
                            if pa < dab_st_min:
                                ce = min(pb, dab_st_min)
                                if ce > pa:
                                    clipped_ivs.append((pa, ce))
                    if clipped_ivs:
                        merged = []
                        for cs, ce in sorted(clipped_ivs):
                            if merged and cs <= merged[-1][1]:
                                merged[-1] = (merged[-1][0], max(merged[-1][1], ce))
                            else:
                                merged.append((cs, ce))
                        tot_mins = sum(ce - cs for cs, ce in merged)
                        if tot_mins > 0:
                            pl_hours_sv = round(tot_mins / 60.0, 2)
            st_doac, _, msg_doac = _evaluate_doac_order_v10(
                mname, parsed, m.get("dose"), m.get("freq"), is_afib, is_vte, crcl, age_v, float(w_kg), float(scr_umol),
                ord_ind_raw=ind_self, parenteral_leadin_hours=pl_hours_sv,
            )
            if st_doac == "violation":
                violations.append(f"SCRIPT_DOAC_CRCL_DOSE_MISMATCH:{mname}:{msg_doac}")
            elif st_doac == "insufficient_info":
                insufficient.append(f"SCRIPT_DOAC_INSUFFICIENT_INFO:{mname}:{msg_doac}")

    # 3. ASRA minute-level neuraxial puncture/catheter -> LMWH check + general surgical preop LMWH washout
    _is_lmwh_name = lambda s_nm: any(k in str(s_nm or "") for k in ("低分子肝素", "依诺肝素", "那屈肝素", "达肝素"))
    if isinstance(surg, dict) and any(w in str(surg.get("anesthesia") or "") for w in ("腰硬联合", "椎管内", "硬膜外", "蛛网膜下腔", "腰麻")):
        rules_applied.append("asra_neuraxial_minute_gap_check")
        sd = int(surg.get("do_day") or 0)
        anes_str = str(surg.get("anesthesia") or "")
        anes_det = str(surg.get("anesthesia_and_pacu_detail") or "")
        parsed_nt = parse_neuraxial_timings(anes_det, surg=surg)
        punc_day = parsed_nt["puncture_day"]
        punc_hm = parsed_nt["puncture_hm"]
        eff_punc_day = punc_day if punc_day is not None else sd
        eff_punc_hm = punc_hm or surg.get("op_start_hm")
        cat_rm_day = parsed_nt["catheter_remove_day"]
        cat_rm_hm = parsed_nt["catheter_remove_hm"]
        has_cath = True if any(w in anes_str for w in ("硬膜外", "腰硬联合")) else False
        if has_cath and cat_rm_day is None:
            for sa in ((script.get("treatments") or {}).get("supportive_actions") or []):
                act_s = str(sa.get("action") or "") if isinstance(sa, dict) else ""
                if re.search(r"硬膜外[^\n]{0,12}(?:拔除|拔管)|(?:拔除|拔管)[^\n]{0,12}硬膜外", act_s) and sa.get("start_day") is not None:
                    cat_rm_day = int(sa["start_day"])
                    cat_rm_hm = sa.get("start_hm") or cat_rm_hm
                    break
        if has_cath and (cat_rm_day is None or not cat_rm_hm) and los_v > sd:
            insufficient.append("SCRIPT_ASRA_INSUFFICIENT_INFO:硬膜外导管:硬膜外导管缺少明确拔除日期与时刻")
        op_punc_mins = _hm_to_total_mins(eff_punc_day, eff_punc_hm or "08:00")

        for m in meds:
            mname = str(m.get("name") or "")
            if not _is_lmwh_name(mname):
                continue
            if m.get("start_day") is None or not m.get("start_hm"):
                continue
            doses = _enumerate_effective_doses_mins(m, los=los_v, discharge_hm="23:59")
            last_pre_d, last_pre_hm = None, None
            postop_d, postop_hm = None, None
            if doses is not None and op_punc_mins is not None:
                pre_doses = [t for t in doses if t <= op_punc_mins]
                if pre_doses:
                    lt = pre_doses[-1]
                    last_pre_d = int(lt // 1440)
                    last_pre_hm = f"{(lt % 1440) // 60:02d}:{lt % 60:02d}"
                post_doses = [t for t in doses if t > op_punc_mins]
                if post_doses:
                    ft = post_doses[0]
                    postop_d = int(ft // 1440)
                    postop_hm = f"{(ft % 1440) // 60:02d}:{ft % 60:02d}"
            elif int(m["start_day"]) >= sd:
                postop_d, postop_hm = int(m["start_day"]), str(m["start_hm"])
            if postop_d is None and last_pre_d is None:
                continue
            reg, _, _, _, _ = _classify_lmwh_asra_regimen(m)
            m_with_los = dict(m)
            m_with_los["_los"] = los_v
            res_asra = check_perioperative_and_surgical_safety(
                procedure=surg.get("name") or "",
                anesthesia=anes_str,
                medications=[m_with_los],
                op_day=sd,
                op_end_day=sd,
                op_end_hm=surg.get("op_end_hm"),
                surgical_bleed_risk=surg.get("surgical_bleed_risk"),
                puncture_day=eff_punc_day,
                puncture_hm=eff_punc_hm,
                catheter_remove_day=cat_rm_day,
                catheter_remove_hm=cat_rm_hm,
                first_postop_dose_day=postop_d,
                first_postop_dose_hm=postop_hm,
                last_preop_dose_day=last_pre_d,
                last_preop_dose_hm=last_pre_hm,
                has_indwelling_catheter=has_cath,
                lmwh_regimen=None if reg in ("ambiguous", "high_therapeutic_freq_unknown", "ufh_non_lmwh", "regimen_dose_mismatch") else reg,
                strict_minute=strict_minute,
            )
            if res_asra["validation_status"] == "violation":
                for chk in res_asra.get("asra_minute_checks") or []:
                    if chk.get("status") == "violation":
                        violations.append(
                            f"SCRIPT_ASRA_MINUTE_GAP_VIOLATION:{mname}:{chk.get('check')}:{chk.get('gap_minutes')}min<{chk.get('required_minutes')}min"
                        )
            elif res_asra["validation_status"] == "insufficient_info":
                insufficient.append(f"SCRIPT_ASRA_INSUFFICIENT_INFO:{mname}:缺少椎管内穿刺/硬膜外导管拔管时刻或LMWH剂量分型")
    elif isinstance(surg, dict) and surg.get("do_day") is not None:
        sd_gs = int(surg["do_day"])
        op_start_mins_gs = _hm_to_total_mins(sd_gs, str(surg.get("op_start_hm") or "09:00"))
        for m in meds:
            mname = str(m.get("name") or "")
            if not _is_lmwh_name(mname) or m.get("start_day") is None or not m.get("start_hm"):
                continue
            doses_gs = _enumerate_effective_doses_mins(m, los=los_v, discharge_hm="23:59")
            pre_doses_gs = [t for t in (doses_gs or ()) if op_start_mins_gs is not None and t <= op_start_mins_gs]
            if not pre_doses_gs:
                continue
            rules_applied.append("periop_non_neuraxial_lmwh_preop_washout_check")
            last_pre_min = pre_doses_gs[-1]
            gap_min = op_start_mins_gs - last_pre_min
            reg_gs, _, _, _, _ = _classify_lmwh_asra_regimen(m)
            raw_req = 1440 if reg_gs in ("high_therapeutic_qd_or_bid", "prophylactic_low_bid", "high_therapeutic_freq_unknown") else 720
            eff_req = raw_req if strict_minute else ({720: 600, 1440: 1260}.get(raw_req, raw_req))
            if gap_min < eff_req:
                violations.append(f"SCRIPT_PERIOP_LMWH_PREOP_GAP_VIOLATION:{mname}:preop_last_to_op_start:{gap_min}min<{raw_req}min")

    # 3b. Pregnancy >=20w systemic NSAID antenatal-only minute-level interval check
    if profile.get("pregnant") and (profile.get("gest_weeks") or 38) >= 20:
        cs_deliv_d = int(surg["do_day"]) if isinstance(surg, dict) and "剖宫产" in str(surg.get("name") or "") and surg.get("op_end_hm") else None
        cs_deliv_ts = _hm_to_total_mins(cs_deliv_d, surg.get("op_end_hm")) if cs_deliv_d is not None else None
        for m in meds:
            mname = str(m.get("name") or "")
            if any(ns in mname for ns in ("布洛芬", "双氯芬酸", "塞来昔布", "洛索洛芬", "吲哚美辛", "酮咯酸", "依托考昔", "美洛昔康", "萘普生", "帕瑞昔布")) and (m.get("route") or "") != "外用":
                rules_applied.append("pregnancy_antenatal_nsaid_guard")
                act_ivs = _order_active_intervals_mins(m, los=los_v, discharge_hm="23:59")
                if cs_deliv_ts is not None and act_ivs is not None:
                    has_antenatal = any(a < cs_deliv_ts for a, _ in act_ivs)
                    if not has_antenatal and act_ivs:
                        continue
                violations.append(f"SCRIPT_PREGNANCY_ANTENATAL_NSAID:{mname}")

    # 4. KDIGO CKD chronicity & stage check (single source of truth)
    ckd_errs = validate_ckd_chronicity_and_staging_v10(script, profile)
    if ckd_errs:
        rules_applied.append("kdigo_ckd_renal_chronicity_guard")
        for ce in ckd_errs:
            if "missing_3m_chronicity" in ce:
                violations.append(f"SCRIPT_CKD_MISSING_RENAL_CHRONICITY:{ce.split(':')[-1]}")
            else:
                violations.append(ce)
    elif any(
        re.search(
            r"慢性肾脏病|CKD|糖尿病肾病|高血压肾病",
            re.sub(r"(?:暂不诊断|不诊断|暂不考虑|不考虑|排除|除外|非|否认|无|未见|待排|待查)[^，,。；;（）()]*", "", dx_s),
            re.I,
        )
        for dx_s in [pdx_full] + [str(s.get("name") or "") for s in sec_dxs]
    ):
        rules_applied.append("kdigo_ckd_renal_chronicity_guard")

    status = "violation" if violations else ("insufficient_info" if insufficient else "pass")
    return {
        "status": status,
        "violations": violations,
        "insufficient_info": insufficient,
        "rules_applied": list(dict.fromkeys(rules_applied)),
    }


CDSS_TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "search_clinical_pathways",
            "description": "在临床路径知识库中对主诊断及合并症进行联合检索，获取推荐检查项目(按指征选用)、监测、药物类别与来源引证。",
            "parameters": {
                "type": "object",
                "properties": {
                    "diagnoses": {"type": "array", "items": {"type": "string"}, "description": "主诊断(首项)及全部合并症/核心症状列表"},
                    "age": {"type": "number", "description": "患者年龄(岁)"},
                    "sex": {"type": "string", "description": "性别：男 或 女"},
                    "pregnant": {"type": "boolean", "description": "是否妊娠"},
                },
                "required": ["diagnoses"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calc_organ_and_disease_staging",
            "description": "确定性计算高血压1/2/3级分级、CKD-EPI 2021 eGFR 与 KDIGO G/A 分期(含>=3个月慢性化守卫)、AKI时间窗分期校验、Sepsis-3 SOFA>=2校验、心衰LVEF表型、COPD GOLD分级与GRACE分层。",
            "parameters": {
                "type": "object",
                "properties": {
                    "sbp": {"type": "number"},
                    "dbp": {"type": "number"},
                    "creatinine_umol": {"type": "number"},
                    "age": {"type": "number"},
                    "sex": {"type": "string"},
                    "uacr_mg_g": {"type": "number"},
                    "has_3m_chronicity": {"type": "boolean", "description": "是否确有>=3个月肾病或肾功异常既往病史证据"},
                    "baseline_creatinine_umol": {"type": "number"},
                    "baseline_window_hours": {"type": "number", "description": "基线肌酐距今小时数(<=48h或<=168h)"},
                    "oliguria_documented": {"type": "boolean"},
                    "urine_ml_kg_h": {"type": "number"},
                    "oliguria_hours": {"type": "number"},
                    "lactate_mmol": {"type": "number"},
                    "sofa_delta": {"type": "integer"},
                    "lvef_pct": {"type": "number"},
                    "fev1_pct": {"type": "number"},
                    "grace_score_inputs": {"type": "object"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calc_individualized_drug_formulary",
            "description": "仅在存在肾功能不全(eGFR<60或需CrCl核查)、DOAC/抗凝/双联或三联抗栓、二甲双胍急性期/肾功限制、老年高危NSAIDs/阿片类或明确高危药物相互作用时调用，核查个体化剂量与禁忌；常规成人普通抗菌药、质子泵抑制剂、降压降脂药无需调用本工具。",
            "parameters": {
                "type": "object",
                "properties": {
                    "drugs": {"type": "array", "items": {"type": "string"}, "description": "拟用或计划评估的药物通用名列表"},
                    "indication": {"type": "string", "description": "药物适应证（如NVAF或VTE）"},
                    "drug_orders": {"type": "array", "items": {"type": "object"}, "description": "可选完整结构化医嘱对象列表(含name/dose/freq/route/indication/start_day/stop_day/hold_windows)"},
                    "age": {"type": "number"},
                    "sex": {"type": "string"},
                    "weight_kg": {"type": "number"},
                    "weight_source": {"type": "string", "description": "measured / synthetic_profile / provided_unverified"},
                    "creatinine_umol": {"type": "number"},
                    "egfr": {"type": "number"},
                    "pregnant": {"type": "boolean"},
                    "gest_weeks": {"type": "integer"},
                    "delivery_day": {"type": "integer"},
                    "delivery_hm": {"type": "string"},
                    "comorbidities": {"type": "array", "items": {"type": "string"}},
                    "acute_sepsis_or_shock": {"type": "boolean"},
                    "acute_window_days": {"type": "array", "items": {"type": "integer"}},
                    "los": {"type": "integer"},
                    "discharge_hm": {"type": "string"},
                },
                "required": ["drugs"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_perioperative_and_surgical_safety",
            "description": "校验ASRA椎管内麻醉抗栓洗脱窗口及跨日穿刺/导管拔除/LMWH首剂班次/小时级安全间隔、感染性梗阻减压核验及腔内无切口标识。",
            "parameters": {
                "type": "object",
                "properties": {
                    "procedure": {"type": "string"},
                    "anesthesia": {"type": "string"},
                    "medications": {"type": "array", "items": {"type": "object"}},
                    "has_infected_obstruction": {"type": "boolean"},
                    "fever_c": {"type": "number"},
                    "op_day": {"type": "integer"},
                    "op_end_day": {"type": "integer"},
                    "op_end_hm": {"type": "string"},
                    "surgical_bleed_risk": {"type": "string", "description": "low / standard / high"},
                    "puncture_day": {"type": "integer"},
                    "puncture_hm": {"type": "string"},
                    "catheter_remove_day": {"type": "integer"},
                    "catheter_remove_hm": {"type": "string"},
                    "first_postop_dose_day": {"type": "integer"},
                    "first_postop_dose_hm": {"type": "string"},
                    "last_preop_dose_day": {"type": "integer"},
                    "last_preop_dose_hm": {"type": "string"},
                    "has_indwelling_catheter": {"type": "boolean"},
                    "lmwh_regimen": {"type": "string"},
                    "decompression_performed": {"type": "boolean"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_microbiology_and_exam_turnaround",
            "description": "核对微生物培养跨日/天数跨度、24h留尿跨日(result_day>=order_day+1)及住院有效给药与总疗程对齐。",
            "parameters": {
                "type": "object",
                "properties": {
                    "exams": {"type": "array", "items": {"type": "object"}},
                    "los": {"type": "integer"},
                    "medications": {"type": "array", "items": {"type": "object"}},
                },
                "required": ["exams"],
            },
        },
    },
]

_TOOL_DISPATCH = {
    "search_clinical_pathways": search_clinical_pathways,
    "calc_organ_and_disease_staging": calc_organ_and_disease_staging,
    "calc_individualized_drug_formulary": calc_individualized_drug_formulary,
    "check_perioperative_and_surgical_safety": check_perioperative_and_surgical_safety,
    "check_microbiology_and_exam_turnaround": check_microbiology_and_exam_turnaround,
}


def execute_cdss_tool_call(name, arguments, kb_db=None):
    """Deterministic dispatcher for CDSS tool calls."""
    fn_name = str(name or "").strip()
    if fn_name not in _TOOL_DISPATCH:
        return {"error": f"UNKNOWN_CDSS_TOOL:{fn_name}", "allowed_tools": list(_TOOL_DISPATCH.keys())}
    if isinstance(arguments, str):
        try:
            args = json.loads(arguments) if arguments.strip() else {}
        except Exception as exc:  # noqa: BLE001
            return {"error": f"INVALID_TOOL_JSON_ARGUMENTS:{exc}"}
    elif isinstance(arguments, dict):
        args = dict(arguments)
    else:
        args = {}
    try:
        if fn_name == "search_clinical_pathways":
            return search_clinical_pathways(
                diagnoses=args.get("diagnoses") or [],
                age=args.get("age"),
                sex=args.get("sex"),
                pregnant=bool(args.get("pregnant", False)),
                kb_db=kb_db,
            )
        if fn_name == "calc_organ_and_disease_staging":
            return calc_organ_and_disease_staging(
                sbp=args.get("sbp"),
                dbp=args.get("dbp"),
                creatinine_umol=args.get("creatinine_umol"),
                age=args.get("age"),
                sex=args.get("sex"),
                uacr_mg_g=args.get("uacr_mg_g"),
                has_3m_chronicity=bool(args.get("has_3m_chronicity", False)),
                baseline_creatinine_umol=args.get("baseline_creatinine_umol"),
                baseline_window_hours=args.get("baseline_window_hours"),
                oliguria_documented=bool(args.get("oliguria_documented", False)),
                urine_ml_kg_h=args.get("urine_ml_kg_h"),
                oliguria_hours=args.get("oliguria_hours"),
                lactate_mmol=args.get("lactate_mmol"),
                sofa_delta=args.get("sofa_delta"),
                lvef_pct=args.get("lvef_pct"),
                fev1_pct=args.get("fev1_pct"),
                grace_score_inputs=args.get("grace_score_inputs"),
            )
        if fn_name == "calc_individualized_drug_formulary":
            return calc_individualized_drug_formulary(
                drugs=args.get("drugs") or [],
                age=args.get("age"),
                weight_kg=args.get("weight_kg"),
                egfr=args.get("egfr"),
                pregnant=bool(args.get("pregnant", False)),
                comorbidities=args.get("comorbidities"),
                acute_sepsis_or_shock=bool(args.get("acute_sepsis_or_shock", False)),
                creatinine_umol=args.get("creatinine_umol"),
                sex=args.get("sex"),
                indication=args.get("indication"),
                drug_orders=args.get("drug_orders"),
                gest_weeks=args.get("gest_weeks"),
                delivery_day=args.get("delivery_day"),
                delivery_hm=args.get("delivery_hm"),
                acute_window_days=args.get("acute_window_days"),
                weight_source=args.get("weight_source"),
                los=args.get("los"),
                discharge_hm=args.get("discharge_hm") or "23:59",
            )
        if fn_name == "check_perioperative_and_surgical_safety":
            return check_perioperative_and_surgical_safety(
                procedure=args.get("procedure", ""),
                anesthesia=args.get("anesthesia", ""),
                medications=args.get("medications"),
                has_infected_obstruction=bool(args.get("has_infected_obstruction", False)),
                fever_c=args.get("fever_c"),
                puncture_hm=args.get("puncture_hm"),
                catheter_remove_hm=args.get("catheter_remove_hm"),
                first_postop_dose_hm=args.get("first_postop_dose_hm"),
                lmwh_regimen=args.get("lmwh_regimen"),
                op_day=args.get("op_day"),
                op_end_day=args.get("op_end_day"),
                op_end_hm=args.get("op_end_hm"),
                surgical_bleed_risk=args.get("surgical_bleed_risk"),
                puncture_day=args.get("puncture_day"),
                catheter_remove_day=args.get("catheter_remove_day"),
                first_postop_dose_day=args.get("first_postop_dose_day"),
                last_preop_dose_day=args.get("last_preop_dose_day"),
                last_preop_dose_hm=args.get("last_preop_dose_hm"),
                has_indwelling_catheter=args.get("has_indwelling_catheter"),
                decompression_performed=args.get("decompression_performed"),
            )
        return check_microbiology_and_exam_turnaround(
            exams=args.get("exams") or [],
            los=args.get("los", 6),
            medications=args.get("medications"),
        )
    except Exception as exc:  # noqa: BLE001
        return {"error": f"CDSS_TOOL_EXEC_ERROR:{fn_name}:{exc}"}
