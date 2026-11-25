# -*- coding: utf-8 -*-
"""Deterministic verification suite for v0.4.5-slim:
  Suite 1: Explicit state-transition contract & Reviewer B counterexample rejection
           + pediatric/anatomy/PE/structured-future-leak/independent-snapshot gates.
  Suite 2: Byte-exact full-prompt causality invariance under arbitrary post-cutoff future mutations.
  Suite 3: End-to-end single-factor mock A/B/C ablation proving planned-job & call conservation
           across call_journal, first_try_stays, all_candidates, delivered_subset, failed_jobs, and ledger.
  Suite 4: All 7 Reviewer B Round-2 regressions (bedside obs_hm, planned vs actual op_end_hm,
           same-day post-09:30 confirm, directional polarity, single-factor A/B equivalence,
           unique doc_k counting, and retry-exception partial persistence).
  Suite 5: Reviewer B Round-3 & Round-4 regressions (strict root JSON & finish=length separation,
           enum contract + status-finding consistency, exact pre-admission factual substring provenance,
           zero hidden future info in writer retry feedback + retry prompt invariance,
           Layer 2 verbatim raw response + runtime token budget audit, and 16-profile content check).
  Suite 6: v0.4.5-slim false-positive removal without regression (plan-order clauses vs true future
           numeric leaks, prenatal checkup attribution vs unanchored numeric leaks, reference-range
           Troponin confirm + anatomical negative exclusion + spectrum threshold exclusion).
"""
import copy
import hashlib
import json
import os
import tempfile

from s5_common import setup_paths

setup_paths()

import v04_hybrid_engine as eng  # noqa: E402


REPORT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "v045_patch_verification_report_20261124.json",
)


def make_adult_profile(idx=0, surgical=False, sex="男", age=58.0, los=5):
    return {
        "admission_id": f"V041T-{idx:03d}",
        "idx": idx,
        "admit_date": "2026-03-10",
        "sex": sex,
        "age": float(age),
        "age_text": f"{int(age)}岁" if age >= 1.0 else f"{int(round(age * 12))}个月",
        "dept": "呼吸与危重症医学科" if not surgical else "普通外科一区",
        "primary_dx_raw": "社区获得性肺炎" if not surgical else "急性胆囊炎伴胆囊结石",
        "code3": "J15" if not surgical else "K80",
        "pregnant": False,
        "gest_weeks": None,
        "los": int(los),
        "surgical": bool(surgical),
        "suggested_procedure": "腹腔镜胆囊切除术" if surgical else None,
        "clean_comorbidities": ["高血压"] if age >= 14.0 else [],
        "stratum": "surgery" if surgical else ("special_pop" if age < 14.0 else "internal_med"),
    }


def make_valid_adult_script(los=5, surgical=False):
    exams = [
        {
            "id": "E1",
            "name": "血常规",
            "kind": "检验",
            "exam_status": "abnormal_diagnostic",
            "order_day": 0,
            "order_hm": "09:10",
            "result_day": 0,
            "result_hm": "09:25",
            "pending_at_discharge": False,
            "finding": "白细胞计数 13.4×10^9/L，中性粒细胞比例 82.5%，血红蛋白 132 g/L。",
            "clinical_response": "提示急性细菌感染可能，结合影像学评估抗感染指征。",
        },
        {
            "id": "E2",
            "name": "血清电解质",
            "kind": "检验",
            "exam_status": "abnormal_secondary",
            "order_day": 0,
            "order_hm": "09:40",
            "result_day": 0,
            "result_hm": "18:00",
            "pending_at_discharge": False,
            "finding": "血清钾 2.8 mmol/L，血清钠 137 mmol/L。",
            "clinical_response": "明确存在低钾血症，予口服及静脉补钾并于次日复查电解质。",
        },
        {
            "id": "E3",
            "name": "胸部CT平扫" if not surgical else "上腹部CT平扫",
            "kind": "影像",
            "exam_status": "abnormal_diagnostic",
            "order_day": 0,
            "order_hm": "10:00",
            "result_day": 1,
            "result_hm": "11:00",
            "pending_at_discharge": False,
            "finding": (
                "右下肺叶见大片状斑片实变影，支气管充气征阳性，范围约 4.5cm×3.2cm。"
                if not surgical
                else "胆囊增大（9.2cm×4.1cm），壁增厚达 4.5mm 伴周围渗出，胆囊颈部见 1.4cm 结石影。"
            ),
            "clinical_response": "影像学客观确立主诊断。",
        },
        {
            "id": "E4",
            "name": "肺动脉CTA" if not surgical else "心电图",
            "kind": "影像" if not surgical else "功能",
            "exam_status": "normal_exclusion",
            "order_day": 1,
            "order_hm": "11:20",
            "result_day": 2,
            "result_hm": "10:00",
            "pending_at_discharge": False,
            "finding": (
                "双侧肺动脉主干及分支显影清晰，未见充盈缺损或栓塞征象。"
                if not surgical
                else "窦性心律，76次/分，ST-T未见异常，排除急性心肌梗死心电图改变。"
            ),
            "clinical_response": "排除关键鉴别诊断。" if not surgical else "结合胸痛缺如排除急症。",
        },
        {
            "id": "E5",
            "name": "血清电解质复查",
            "kind": "检验",
            "exam_status": "normal_exclusion",
            "order_day": 2,
            "order_hm": "08:00",
            "result_day": 2,
            "result_hm": "11:00",
            "pending_at_discharge": False,
            "finding": "复查血清钾 4.1 mmol/L，恢复正常范围。",
            "clinical_response": "低钾血症已纠正，停止补钾治疗。",
        },
    ]
    if surgical:
        exams[3] = {
            "id": "E4",
            "name": "心肌肌钙蛋白I",
            "kind": "检验",
            "exam_status": "normal_exclusion",
            "order_day": 1,
            "order_hm": "09:30",
            "result_day": 2,
            "result_hm": "09:00",
            "pending_at_discharge": False,
            "finding": "肌钙蛋白I 0.01 ng/mL（正常参考范围 <0.04 ng/mL），未见心肌坏死依据。",
            "clinical_response": "结合肌钙蛋白正常及无缺血表现排除急性心肌梗死。",
        }
        exams.append({
            "id": "E6",
            "name": "胆囊切除标本病理检查",
            "kind": "病理",
            "exam_status": "abnormal_diagnostic",
            "order_day": 3,
            "order_hm": "13:10",
            "result_day": los + 2,
            "result_hm": "11:00",
            "pending_at_discharge": True,
            "finding": "术后病理标本已送检，结果待回报（预计出院后3天门诊取结果）。",
            "clinical_response": "交代患者出院后1周门诊复诊核对病理回报。",
        })

    meds = [
        {
            "name": "莫西沙星",
            "dose": "0.4g",
            "route": "静滴",
            "freq": "qd",
            "basis_type": "empiric_admission",
            "trigger_exam_id": None,
            "decide_day": 0,
            "decide_hm": "10:00",
            "start_day": 0,
            "start_hm": "10:30",
            "stop_day": 3,
            "stop_hm": "09:00",
            "indication": "抗感染治疗",
            "discharge_med": False,
        },
        {
            "name": "氯化钾缓释片",
            "dose": "1.0g",
            "route": "口服",
            "freq": "tid",
            "basis_type": "symptom_or_exam_trigger",
            "trigger_exam_id": "E2",
            "decide_day": 0,
            "decide_hm": "18:30",
            "start_day": 0,
            "start_hm": "19:00",
            "stop_day": 2,
            "stop_hm": "12:00",
            "indication": "纠正低钾血症",
            "discharge_med": False,
        },
        {
            "name": "氨氯地平片",
            "dose": "5mg",
            "route": "口服",
            "freq": "qd",
            "basis_type": "chronic_continuation",
            "trigger_exam_id": None,
            "decide_day": 0,
            "decide_hm": "10:00",
            "start_day": 0,
            "start_hm": "10:30",
            "stop_day": los,
            "stop_hm": "09:00",
            "indication": "维持控制原发性高血压",
            "discharge_med": True,
        },
    ]
    supp = [
        {
            "action": "心电血压血氧监测及半卧位休息",
            "basis_type": "empiric_admission",
            "trigger_exam_id": None,
            "decide_day": 0,
            "decide_hm": "09:40",
            "start_day": 0,
            "start_hm": "09:45",
            "stop_day": 3,
            "stop_hm": "10:00",
        },
        {
            "action": "补钾期间饮食指导及复查电解质",
            "basis_type": "symptom_or_exam_trigger",
            "trigger_exam_id": "E2",
            "decide_day": 0,
            "decide_hm": "18:30",
            "start_day": 0,
            "start_hm": "18:45",
            "stop_day": 2,
            "stop_hm": "12:00",
        },
    ]
    surg_obj = None
    if surgical:
        surg_obj = {
            "name": "腹腔镜胆囊切除术",
            "do_day": 3,
            "plan_decide_day": 2,
            "plan_decide_hm": "14:00",
            "preop_trigger_exam_id": "E3",
            "pre_hm": "09:30",
            "planned_op_start_hm": "10:30",
            "planned_op_end_hm": "12:00",
            "op_start_hm": "10:30",
            "op_end_hm": "11:45",
            "post_hm": "15:00",
            "anesthesia": "全身麻醉",
            "preop_eval": "凝血INR 1.04，心肺功能耐受可，胆囊结石嵌顿手术指征明确。",
            "intraop_detail": "镜下见胆囊充血水肿，顺利游离胆囊管及胆囊动脉并完整切除胆囊，出血约 15ml。",
            "has_drain": False,
            "has_pathology": True,
            "postop_plan": "术后禁食水6小时，监测生命体征，预防感染及切口护理。",
        }

    daily = []
    for d in range(los + 1):
        daily.append({
            "day": d,
            "obs_hm": "09:30" if d == 0 else "08:30",
            "T": 38.4 if d == 0 else (37.4 if d == 1 else 36.7),
            "P": 92 if d == 0 else (84 if d == 1 else 76),
            "R": 21 if d == 0 else 18,
            "SBP": 128 if d == 0 else 124,
            "DBP": 78 if d == 0 else 76,
            "bedside_symptoms_signs": (
                "畏寒咳嗽3天伴发热，右肺呼吸音粗。"
                if d == 0
                else ("体温下降，精神食欲较前改善。" if d < los else "体温正常，饮食二便正常，切口或肺部体征平稳。")
            ),
        })

    return {
        "dept": "呼吸与危重症医学科" if not surgical else "普通外科一区",
        "weight_kg": None,
        "chief_complaint": "咳嗽、咳痰伴发热3天" if not surgical else "右上腹阵发性绞痛2天",
        "hpi": (
            "患者3天前受凉后出现咳嗽、咳黄白黏痰，伴发热体温最高38.6℃及乏力，无明显胸痛咯血，外院未系统抗感染，为进一步诊治入院。"
            if not surgical
            else "患者2天前进食油腻食物后出现右上腹持续性胀痛伴阵发性绞痛，向右侧肩背部放射，伴恶心1次，无黄疸黑便。"
        ),
        "past_history": "既往高血压病史5年，平时服用氨氯地平血压控制在130/80mmHg左右，否认药物过敏史。",
        "personal_family_history": "生于原籍，否认烟酒嗜好及家族遗传病史。",
        "general_pe": "发育正常，神志清楚，心律齐各瓣膜区未闻及杂音，双肺呼吸音粗，未闻及明显干湿啰音，腹部无肌紧张。",
        "specialty_pe": (
            "胸廓对称，右下肺语颤稍增强，叩诊浊音，听诊右下肺呼吸音减低，未闻及明显干湿啰音。"
            if not surgical
            else "腹平软，右上腹Murphy征阳性，深压痛明显，无明显反跳痛及肌紧张。"
        ),
        "diagnosis_plan": {
            "trajectory": "疑似->确诊",
            "primary_dx_full": "右下肺社区获得性肺炎" if not surgical else "急性结石性胆囊炎",
            "admit_state": "疑似",
            "discharge_state": "确诊",
            "prior_evidence_source": "",
            "confirm_exam_id": "E3",
            "confirm_basis": "胸部CT示右下肺大片实变影" if not surgical else "上腹CT示胆囊增大壁厚伴结石嵌顿",
            "secondary_diagnoses": [
                {
                    "name": "高血压",
                    "source": "pre_existing",
                    "at_admission": True,
                    "exam_id": None,
                    "basis": "既往高血压病史5年，院外长期规律服氨氯地平片。",
                },
                {
                    "name": "低钾血症",
                    "source": "inpatient_new",
                    "at_admission": False,
                    "exam_id": "E2",
                    "basis": "住院当日电解质提示血清钾 2.8 mmol/L。",
                },
            ],
            "differentials": [
                {
                    "name": "急性肺栓塞" if not surgical else "急性心肌梗死",
                    "reason": "均可表现为发热或胸闷痛/上腹痛，需鉴别。" ,
                    "status": "excluded_inpatient",
                    "exclude_exam_id": "E4",
                    "exclude_basis": (
                        "肺动脉CTA未见肺动脉充盈缺损，低概率除外。"
                        if not surgical
                        else "肌钙蛋白I 0.01 ng/mL正常，排除急性心肌梗死。"
                    ),
                }
            ],
        },
        "exams": exams,
        "treatments": {
            "medications": meds,
            "supportive_actions": supp,
            "surgery": surg_obj,
        },
        "daily_states": daily,
    }


def _expect_reject(fn, label):
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        return {"test": label, "passed": True, "rejected_with": str(exc)}
    raise AssertionError(f"Expected rejection for {label}, but call succeeded!")


def run_contract_and_counterexample_tests():
    results = []
    prof = make_adult_profile(idx=0, surgical=False)
    base = make_valid_adult_script(los=5, surgical=False)
    sc_ok = eng.validate_and_normalize_script(copy.deepcopy(base), prof)
    eng.audit_script_plausibility(sc_ok, prof)
    results.append({"test": "baseline_valid_adult_script_passes", "passed": True})

    # 1.1 Suspected primary dx without confirm exam -> rejected (no silent promotion); explicit 疑似->疑似 allowed
    bad_susp = copy.deepcopy(base)
    bad_susp["diagnosis_plan"]["confirm_exam_id"] = "E_MISSING"
    results.append(_expect_reject(lambda: eng.validate_and_normalize_script(bad_susp, prof), "1.1a_suspected_missing_confirm_exam_rejected"))

    unconf = copy.deepcopy(base)
    unconf["diagnosis_plan"]["trajectory"] = "疑似->疑似"
    unconf["diagnosis_plan"]["discharge_state"] = "疑似"
    unconf["diagnosis_plan"]["confirm_exam_id"] = None
    unconf["diagnosis_plan"]["confirm_basis"] = ""
    sc_unconf = eng.validate_and_normalize_script(unconf, prof)
    ds_spec = {"doc_type": "discharge_summary", "doc_type_cn": "出院记录", "role": "DS", "day": 5, "time": "10:00", "k": 4}
    vis_unconf = eng.compile_visible_context(prof, sc_unconf, ds_spec)
    assert "疑似" in vis_unconf["primary_status"] and "确诊" not in vis_unconf["primary_status"], vis_unconf["primary_status"]
    results.append({"test": "1.1b_suspected_to_suspected_allowed_and_preserved_at_DS", "passed": True, "ds_status": vis_unconf["primary_status"]})

    # 1.2 Inpatient secondary dx missing exam -> rejected (no backdate to at_admission=True)
    bad_sec = copy.deepcopy(base)
    bad_sec["diagnosis_plan"]["secondary_diagnoses"][1]["exam_id"] = "E999"
    results.append(_expect_reject(lambda: eng.validate_and_normalize_script(bad_sec, prof), "1.2_inpatient_secondary_missing_exam_rejected"))

    # 1.3 Surgery has_pathology=True missing pathology -> rejected; pending_at_discharge pathology -> passes
    surg_prof = make_adult_profile(idx=1, surgical=True)
    surg_ok = make_valid_adult_script(los=5, surgical=True)
    sc_surg_ok = eng.validate_and_normalize_script(copy.deepcopy(surg_ok), surg_prof)
    vis_surg_ds = eng.compile_visible_context(surg_prof, sc_surg_ok, {"doc_type": "discharge_summary", "doc_type_cn": "出院记录", "role": "DS", "day": 5, "time": "10:00", "k": 5})
    assert any(p["id"] == "E6" for p in vis_surg_ds["ordered_pending"]), "Pending pathology should stay ordered_pending at DS"
    results.append({"test": "1.3a_pending_pathology_stays_pending_at_DS", "passed": True})

    bad_path = copy.deepcopy(surg_ok)
    bad_path["exams"] = [e for e in bad_path["exams"] if e["kind"] != "病理"]
    results.append(_expect_reject(lambda: eng.validate_and_normalize_script(bad_path, surg_prof), "1.3b_missing_pathology_rejected_without_fabrication"))

    # 1.4 Unrelated lab fallback rejections (use inpatient day-1 electrolyte exam so modality check itself fires!)
    bad_k_conf = copy.deepcopy(base)
    bad_k_conf["exams"].append({
        "id": "E7", "name": "血清电解质复测", "kind": "检验", "exam_status": "abnormal_diagnostic",
        "order_day": 1, "order_hm": "08:00", "result_day": 1, "result_hm": "10:00",
        "pending_at_discharge": False, "finding": "血清钾 3.1 mmol/L。", "clinical_response": "口服补钾。",
    })
    bad_k_conf["diagnosis_plan"]["confirm_exam_id"] = "E7"  # 血清电解质 confirming 肺炎
    r_14a = _expect_reject(lambda: eng.validate_and_normalize_script(bad_k_conf, prof), "1.4a_potassium_cannot_confirm_pneumonia")
    assert "UNRELATED_ELECTROLYTE_CANNOT_CONFIRM" in r_14a["rejected_with"], r_14a
    results.append(r_14a)

    bad_k_excl = copy.deepcopy(base)
    bad_k_excl["exams"].append({
        "id": "E7", "name": "血清电解质复测", "kind": "检验", "exam_status": "normal_exclusion",
        "order_day": 1, "order_hm": "08:00", "result_day": 1, "result_hm": "10:00",
        "pending_at_discharge": False, "finding": "血清钾 4.0 mmol/L。", "clinical_response": "恢复正常。",
    })
    bad_k_excl["diagnosis_plan"]["differentials"][0]["exclude_exam_id"] = "E7"  # 血清电解质 excluding PE
    r_14b = _expect_reject(lambda: eng.validate_and_normalize_script(bad_k_excl, prof), "1.4b_potassium_cannot_exclude_PE")
    assert "UNRELATED_ELECTROLYTE_CANNOT_EXCLUDE" in r_14b["rejected_with"], r_14b
    results.append(r_14b)

    bad_nh3 = copy.deepcopy(base)
    bad_nh3["diagnosis_plan"]["primary_dx_full"] = "慢加急性肝衰竭"
    bad_nh3["exams"][2] = {
        "id": "E3", "name": "血氨测定", "kind": "检验", "exam_status": "abnormal_diagnostic",
        "order_day": 0, "order_hm": "10:00", "result_day": 1, "result_hm": "11:00",
        "pending_at_discharge": False, "finding": "血氨 138 μmol/L。", "clinical_response": "降氨处理。",
    }
    results.append(_expect_reject(lambda: eng.validate_and_normalize_script(bad_nh3, prof), "1.4c_blood_ammonia_cannot_alone_confirm_ACLF"))

    bad_carotid = copy.deepcopy(base)
    bad_carotid["diagnosis_plan"]["primary_dx_full"] = "急性脑梗死"
    bad_carotid["exams"][2] = {
        "id": "E3", "name": "颈动脉血管超声", "kind": "影像", "exam_status": "abnormal_diagnostic",
        "order_day": 0, "order_hm": "10:00", "result_day": 1, "result_hm": "11:00",
        "pending_at_discharge": False, "finding": "右侧颈动脉粥样硬化斑块形成，大小约 8.2mm×2.1mm。", "clinical_response": "抗板稳斑。",
    }
    results.append(_expect_reject(lambda: eng.validate_and_normalize_script(bad_carotid, prof), "1.4d_carotid_us_cannot_confirm_stroke"))

    bad_ecg_ami = copy.deepcopy(surg_ok)
    bad_ecg_ami["exams"].append({
        "id": "E7", "name": "12导联心电图", "kind": "功能", "exam_status": "normal_exclusion",
        "order_day": 1, "order_hm": "10:00", "result_day": 1, "result_hm": "10:20",
        "pending_at_discharge": False, "finding": "窦性心律，80次/分，未见明显ST-T抬高。", "clinical_response": "基线心电图。",
    })
    bad_ecg_ami["diagnosis_plan"]["differentials"][0]["exclude_exam_id"] = "E7"
    results.append(_expect_reject(lambda: eng.validate_and_normalize_script(bad_ecg_ami, surg_prof), "1.4e_plain_ecg_cannot_alone_exclude_AMI"))

    bad_incidental_same_mod = copy.deepcopy(base)
    bad_incidental_same_mod["exams"][2]["exam_status"] = "abnormal_secondary"
    bad_incidental_same_mod["exams"][2]["clinical_response"] = "建议随访复查胸部病灶。"
    results.append(_expect_reject(lambda: eng.validate_and_normalize_script(bad_incidental_same_mod, prof), "1.4f_incidental_abnormal_secondary_same_modality_cannot_confirm"))

    # 1.5 Tri-timestamp causal violation (med + supportive before trigger_exam, untimestamped supportive, empiric allowed)
    bad_med_ts = copy.deepcopy(base)
    bad_med_ts["treatments"]["medications"][1]["decide_hm"] = "09:00"
    bad_med_ts["treatments"]["medications"][1]["start_hm"] = "09:10"
    results.append(_expect_reject(lambda: eng.validate_and_normalize_script(bad_med_ts, prof), "1.5a_med_decided_before_trigger_exam_rejected"))

    bad_supp_un = copy.deepcopy(base)
    del bad_supp_un["treatments"]["supportive_actions"]
    bad_supp_un["treatments"]["supportive_care"] = ["心电监护"]
    results.append(_expect_reject(lambda: eng.validate_and_normalize_script(bad_supp_un, prof), "1.5b_untimestamped_supportive_care_rejected"))

    # 1.6 Bedside & focus leak protection
    bad_bedside = copy.deepcopy(base)
    bad_bedside["daily_states"][0]["obs_hm"] = "09:30"
    bad_bedside["daily_states"][0]["bedside_symptoms_signs"] = "患者自诉乏力，血清钾 2.8 mmol/L 低钾血症。"
    results.append(_expect_reject(lambda: eng.validate_and_normalize_script(bad_bedside, prof), "1.6_bedside_future_exam_leak_rejected"))

    # 1.7 Pediatric weights & age-stratified vitals + sex anatomy + PE contradiction
    ped_prof = make_adult_profile(idx=2, surgical=False, sex="男", age=0.58, los=4)
    ped_ok = make_valid_adult_script(los=4, surgical=False)
    ped_ok["weight_kg"] = 7.8
    ped_ok["general_pe"] = "发育营养正常，精神可，呼吸稍促，心音有力，双肺听诊呼吸音粗，腹部平软。"
    ped_ok["specialty_pe"] = "神志清晰，双肺可闻及散在细湿啰音及哮鸣音，三凹征轻度阳性。"
    ped_ok["treatments"]["medications"] = [m for m in ped_ok["treatments"]["medications"] if m["name"] != "氨氯地平片"]
    ped_ok["diagnosis_plan"]["secondary_diagnoses"] = [ped_ok["diagnosis_plan"]["secondary_diagnoses"][1]]
    for drow in ped_ok["daily_states"]:
        if drow["day"] == 0:
            drow.update({"T": 38.5, "P": 146, "R": 44, "SBP": 82, "DBP": 50})
        else:
            drow.update({"T": 36.8, "P": 124, "R": 32, "SBP": 84, "DBP": 52})
    sc_ped = eng.validate_and_normalize_script(copy.deepcopy(ped_ok), ped_prof)
    eng.audit_script_plausibility(sc_ped, ped_prof)
    results.append({"test": "1.7a_valid_infant_weight_and_vitals_pass", "passed": True})

    ped_no_wt = copy.deepcopy(ped_ok)
    ped_no_wt["weight_kg"] = None
    results.append(_expect_reject(lambda: eng.validate_and_normalize_script(ped_no_wt, ped_prof), "1.7b_pediatric_missing_weight_rejected"))

    ped_adult_v = copy.deepcopy(ped_ok)
    ped_adult_v["daily_states"][0].update({"T": 36.6, "P": 80, "R": 19, "SBP": 128, "DBP": 78})
    results.append(_expect_reject(lambda: eng.validate_and_normalize_script(ped_adult_v, ped_prof), "1.7c_infant_adult_vital_clone_rejected"))

    ped_abn_dc = copy.deepcopy(ped_ok)
    ped_abn_dc["daily_states"][-1].update({"T": 37.2, "P": 176, "R": 54, "SBP": 82, "DBP": 50})
    sc_ped_abn = eng.validate_and_normalize_script(ped_abn_dc, ped_prof)
    results.append(_expect_reject(lambda: eng.audit_script_plausibility(sc_ped_abn, ped_prof), "1.7d_infant_abnormal_discharge_vitals_rejected"))

    bad_sex = copy.deepcopy(base)
    bad_sex["diagnosis_plan"]["primary_dx_full"] = "左侧输卵管异位妊娠"
    results.append(_expect_reject(lambda: eng.validate_and_normalize_script(bad_sex, prof), "1.7e_male_female_anatomy_rejected"))

    bad_pe = copy.deepcopy(base)
    bad_pe["general_pe"] = "神志清晰，心率齐，双肺呼吸音清，未闻及干湿啰音，腹部无压痛。"
    bad_pe["specialty_pe"] = "胸廓对称，右下肺叩诊浊音，可闻及大量细湿啰音。"
    results.append(_expect_reject(lambda: eng.validate_and_normalize_script(bad_pe, prof), "1.7f_pe_rales_contradiction_rejected"))

    # 1.8 Structured numeric future biomarker leak check in check_doc_clean
    leak_sc = copy.deepcopy(sc_ok)
    leak_sc["exams"].append({
        "id": "E9", "name": "血氨测定", "kind": "检验", "exam_status": "abnormal_secondary",
        "order_day": 0, "order_hm": "10:00", "result_day": 0, "result_hm": "18:00",
        "pending_at_discharge": False, "finding": "血氨 138 μmol/L，高于参考上限。", "clinical_response": "予以乳果糖降氨。",
    })
    fp_spec = {"doc_type": "progress_note", "doc_type_cn": "首次病程记录", "role": "FP", "day": 0, "time": "11:30", "k": 1}
    fp_leak_text = (
        "2026-03-10 11:30 首次病程记录\n年龄：58岁　科室：呼吸与危重症医学科\n"
        "病例特点：患者咳嗽发热3天，既往高血压病史5年。辅助检查：今日上午已回报血氨 138 μmol/L 明显升高。\n"
        "初步诊断：右下肺社区获得性肺炎（疑似）。\n拟诊讨论：需排查急性肺栓塞。\n诊疗计划：等待CT及电解质回报。"
    )
    fl_leak = eng.check_doc_clean(fp_spec, fp_leak_text, prof, leak_sc)
    assert "future_structured_exam_leak" in fl_leak, f"Expected future_structured_exam_leak, got {fl_leak}"
    fp_pending_ok = (
        "2026-03-10 11:30 首次病程记录\n年龄：58岁　科室：呼吸与危重症医学科\n"
        "病例特点：患者咳嗽发热3天，既往高血压病史5年。今日上午白细胞13.4×10^9/L，已开具血氨测定待回报。\n"
        "初步诊断：右下肺社区获得性肺炎（疑似）。\n拟诊讨论：结合病史拟诊肺炎，待胸部CT及血氨结果回报后进一步评估。\n诊疗计划：等待各项检验检查结果。"
    )
    fl_pend = eng.check_doc_clean(fp_spec, fp_pending_ok, prof, leak_sc)
    assert "future_structured_exam_leak" not in fl_pend, f"Pending wording triggered false leak: {fl_pend}"
    results.append({"test": "1.8_structured_future_exam_numeric_leak_caught_pending_allowed", "passed": True, "leak_flags": fl_leak})

    # 1.9 Independent admission_snapshot check (HR wrong / DS right vs HR right / DS wrong vs DS omitted)
    hr_spec = {"doc_type": "hospital_record", "doc_type_cn": "入院记录", "role": "HR", "day": 0, "time": "09:30", "k": 0}
    hr_right = (
        "主诉：咳嗽、咳痰伴发热3天\n现病史：患者3天前受凉后咳嗽伴发热。\n"
        "体格检查：体温38.4℃，脉搏92次/分，呼吸21次/分，血压128/78mmHg。发育正常，神志清楚。\n"
        "专科情况：右下肺呼吸音减低。\n辅助检查：白细胞13.4×10^9/L。\n入院诊断：1、右下肺社区获得性肺炎（疑似） 2、高血压"
    )
    hr_wrong = hr_right.replace("血压128/78mmHg", "血压140/90mmHg")
    ds_right = (
        "性别：男　年龄：58岁　科室：呼吸与危重症医学科\n入院时间：2026-03-10 09:30　出院时间：2026-03-15 10:00\n"
        "入院情况：患者因咳嗽发热3天入院，体温38.4℃，脉搏92次/分，呼吸21次/分，血压128/78mmHg。\n"
        "入院诊断：右下肺社区获得性肺炎（疑似）；高血压。\n"
        "诊疗经过：2026-03-10 至 2026-03-15 抗感染并补钾。\n"
        "出院诊断：右下肺社区获得性肺炎。\n出院情况：体温36.7℃，血压124/76mmHg，精神好转。\n"
        "出院医嘱：氨氯地平片 5mg 口服 qd。"
    )
    ds_wrong = ds_right.replace("血压128/78mmHg", "血压142/88mmHg")
    ds_omit = ds_right.replace("体温38.4℃，脉搏92次/分，呼吸21次/分，血压128/78mmHg", "一般情况可")

    fl_hr_bad = eng.check_doc_clean(hr_spec, hr_wrong, prof, sc_ok)
    fl_ds_ok = eng.check_doc_clean(ds_spec, ds_right, prof, sc_ok)
    fl_hr_ok = eng.check_doc_clean(hr_spec, hr_right, prof, sc_ok)
    fl_ds_bad = eng.check_doc_clean(ds_spec, ds_wrong, prof, sc_ok)
    fl_ds_omit = eng.check_doc_clean(ds_spec, ds_omit, prof, sc_ok)

    assert "hr_snapshot_mismatch" in fl_hr_bad and fl_ds_ok == [], (fl_hr_bad, fl_ds_ok)
    assert fl_hr_ok == [] and "ds_admit_snapshot_mismatch" in fl_ds_bad, (fl_hr_ok, fl_ds_bad)
    assert "ds_admit_snapshot_missing_bp" in fl_ds_omit, fl_ds_omit
    results.append({
        "test": "1.9_independent_admission_snapshot_HR_and_DS_enforced",
        "passed": True,
        "hr_wrong_fails": fl_hr_bad,
        "ds_right_fails": fl_ds_ok,
        "ds_wrong_fails": fl_ds_bad,
        "ds_omit_fails": fl_ds_omit,
    })

    return {"passed_count": len(results), "total_count": len(results), "cases": results}


def _sha256_obj(obj):
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True) if not isinstance(obj, str) else obj
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def run_prompt_invariance_tests():
    """Verify byte-exact prompt, visible_context, and verified_memory invariance across future mutations."""
    prof = make_adult_profile(idx=10, surgical=True, los=6)
    base_raw = make_valid_adult_script(los=6, surgical=True)
    # Adjust timeline cleanly for clean pre-cutoff windows:
    # HR: d0 09:30 | FP: d0 11:30 | SUP: d1 09:00 | DAILY: d2 14:30 | PRE: d3 09:30 | POST: d3 15:00 | DS: d6 10:00
    base_script = eng.validate_and_normalize_script(base_raw, prof)
    specs = eng.build_v04_schedule(prof, base_script)

    checks = []

    # Variant A: Mutate everything AFTER (0, "11:30") (i.e. post-FP future facts on d0..d6)
    mut_a = copy.deepcopy(base_raw)
    mut_a["exams"][1]["finding"] = "血清钾 2.2 mmol/L 危急重度低钾，伴QT间期延长。"  # E2 result_day=0 18:00
    mut_a["exams"][2]["finding"] = "胆囊极度肿大 11.5cm 伴坏疽穿孔征象，腹腔大量积液。"  # E3 result_day=1 11:00
    mut_a["exams"].append({
        "id": "E8", "name": "血乳酸测定", "kind": "检验", "exam_status": "abnormal_secondary",
        "order_day": 1, "order_hm": "10:00", "result_day": 1, "result_hm": "11:30",
        "pending_at_discharge": False, "finding": "乳酸 4.9 mmol/L。", "clinical_response": "积极补液。",
    })
    # Mutate outcome trajectory from 疑似->确诊 to 疑似->疑似 (still admit_state=疑似!)
    mut_a["diagnosis_plan"]["trajectory"] = "疑似->疑似"
    mut_a["diagnosis_plan"]["discharge_state"] = "疑似"
    mut_a["diagnosis_plan"]["confirm_exam_id"] = None
    mut_a["diagnosis_plan"]["confirm_basis"] = ""
    # Mutate post-FP meds & supportive actions (decide_ts >= d0 18:30)
    mut_a["treatments"]["medications"][1]["name"] = "门冬氨酸钾镁"
    mut_a["treatments"]["supportive_actions"][1]["action"] = "夜间每2小时心电监护一次"
    # Mutate future surgery decision & details & daily states d1..d6 + inject bogus raw focus on d0
    mut_a["treatments"]["surgery"]["plan_decide_day"] = 2
    mut_a["treatments"]["surgery"]["plan_decide_hm"] = "16:00"
    mut_a["treatments"]["surgery"]["intraop_detail"] = "术中改为开放胆总管探查，出血300ml。"
    mut_a["treatments"]["surgery"]["has_drain"] = True
    for d in range(1, 7):
        mut_a["daily_states"][d]["bedside_symptoms_signs"] = f"完全不同的未来症状描述day{d}"
    mut_a["daily_states"][0]["focus"] = "BOGUS_LEAKED_FOCUS_SHOULD_BE_IGNORED"

    sc_mut_a = eng.validate_and_normalize_script(mut_a, prof)
    for idx_k, sp in enumerate(specs):
        if (int(sp["day"]), sp["time"]) <= (0, "11:30"):
            vb = eng.compile_visible_context(prof, base_script, sp)
            vm = eng.compile_visible_context(prof, sc_mut_a, sp)
            mb = eng.compile_verified_memory(prof, base_script, specs[:idx_k])
            mm = eng.compile_verified_memory(prof, sc_mut_a, specs[:idx_k])
            pb = eng._build_doc_prompt(prof, base_script, sp, vb, mb)
            pm = eng._build_doc_prompt(prof, sc_mut_a, sp, vm, mm)
            assert vb == vm and mb == mm and pb == pm, f"Invariance broken on Variant A at {sp['role']}"
            checks.append({
                "variant": "A_post_FP_future_exam_med_traj_surg_focus_mutations",
                "spec_role": sp["role"],
                "spec_ts": f"d{sp['day']}_{sp['time']}",
                "prompt_sha256": _sha256_obj(pb),
                "byte_exact": True,
            })

    # Variant B: Mutate ONLY events strictly AFTER SUP (d1 09:00) -> HR, FP, SUP d1 09:00 must stay 100% byte-identical
    mut_b = copy.deepcopy(base_raw)
    mut_b["exams"][2]["finding"] = "胆囊壁极度增厚达 8.0mm，周围积液明显。"  # E3 result d1 11:00
    mut_b["exams"][3]["finding"] = "肌钙蛋白I 0.02 ng/mL正常。"  # E4 result d2 09:00
    mut_b["treatments"]["surgery"]["intraop_detail"] = "术中见胆囊萎缩粘连严重，分离后完整切除，出血80ml。"
    mut_b["treatments"]["medications"].append({
        "name": "头孢唑林", "dose": "1.0g", "route": "静滴", "freq": "bid",
        "basis_type": "postop_routine", "trigger_exam_id": None,
        "decide_day": 3, "decide_hm": "15:10", "start_day": 3, "start_hm": "15:30",
        "stop_day": 5, "stop_hm": "09:00", "indication": "术后切口预防", "discharge_med": False,
    })
    mut_b["daily_states"][2]["bedside_symptoms_signs"] = "第2天发热退，饮食正常。"
    sc_mut_b = eng.validate_and_normalize_script(mut_b, prof)
    for idx_k, sp in enumerate(specs):
        if (int(sp["day"]), sp["time"]) <= (1, "09:00"):
            vb = eng.compile_visible_context(prof, base_script, sp)
            vm = eng.compile_visible_context(prof, sc_mut_b, sp)
            mb = eng.compile_verified_memory(prof, base_script, specs[:idx_k])
            mm = eng.compile_verified_memory(prof, sc_mut_b, specs[:idx_k])
            pb = eng._build_doc_prompt(prof, base_script, sp, vb, mb)
            pm = eng._build_doc_prompt(prof, sc_mut_b, sp, vm, mm)
            assert vb == vm and mb == mm and pb == pm, f"Invariance broken on Variant B at {sp['role']}"
            checks.append({
                "variant": "B_post_SUP_d1_0900_mutations",
                "spec_role": sp["role"],
                "spec_ts": f"d{sp['day']}_{sp['time']}",
                "prompt_sha256": _sha256_obj(pb),
                "byte_exact": True,
            })

    # Variant C: Mutate ONLY intraop/postop (d3 10:30..d6) -> HR, FP, SUP, PRE (d3 09:30) all identical!
    mut_c = copy.deepcopy(base_raw)
    mut_c["treatments"]["surgery"]["intraop_detail"] = "腔镜下逆行胆囊切除，术中未出血。"
    mut_c["treatments"]["surgery"]["postop_plan"] = "术后第1天即流质饮食并下床。"
    mut_c["daily_states"][4]["bedside_symptoms_signs"] = "术后第一天切口轻度疼痛。"
    sc_mut_c = eng.validate_and_normalize_script(mut_c, prof)
    for idx_k, sp in enumerate(specs):
        if (int(sp["day"]), sp["time"]) <= (3, "09:30"):
            vb = eng.compile_visible_context(prof, base_script, sp)
            vm = eng.compile_visible_context(prof, sc_mut_c, sp)
            mb = eng.compile_verified_memory(prof, base_script, specs[:idx_k])
            mm = eng.compile_verified_memory(prof, sc_mut_c, specs[:idx_k])
            pb = eng._build_doc_prompt(prof, base_script, sp, vb, mb)
            pm = eng._build_doc_prompt(prof, sc_mut_c, sp, vm, mm)
            assert vb == vm and mb == mm and pb == pm, f"Invariance broken on Variant C at {sp['role']}"
            checks.append({
                "variant": "C_post_PRE_intraop_and_postop_mutations",
                "spec_role": sp["role"],
                "spec_ts": f"d{sp['day']}_{sp['time']}",
                "prompt_sha256": _sha256_obj(pb),
                "byte_exact": True,
            })

    return {"passed_count": len(checks), "total_count": len(checks), "checks": checks}


class _MockAbcClient:
    """Deterministic local mock LLM Client reproducing single-factor A / B / C dynamics."""

    def generate(self, messages, max_tokens=1000, sampling=None, seed=0):
        user_msg = messages[-1]["content"]
        is_retry = "【上轮被质控退回的原因】" in user_msg

        role = "DAILY"
        if "请撰写【入院记录】" in user_msg:
            role = "HR"
        elif "请撰写【首次病程记录】" in user_msg:
            role = "FP"
        elif "请撰写【术前小结】" in user_msg:
            role = "PRE"
        elif "请撰写【术后首次病程记录】" in user_msg:
            role = "POST"
        elif "请撰写【出院记录】" in user_msg:
            role = "DS"
        elif "查房记录" in user_msg:
            role = "SUP"

        is_surg = ("普通外科一区" in user_msg) or ("腹腔镜胆囊切除术" in user_msg)
        is_ped = "7个月" in user_msg
        has_unmasked_postop_in_hr = (role == "HR") and ("【术后信息" in user_msg)
        has_unmasked_cath_in_fp = (role == "FP") and ("前降支近段狭窄90%" in user_msg)

        def _vitals_from_prompt():
            import re
            m = re.search(r"体温(\d{2}\.\d+)℃，脉搏(\d{2,3})次/分，呼吸(\d{1,2})次/分，血压(\d{2,3}/\d{2,3})mmHg", user_msg)
            if m:
                return m.group(1), m.group(2), m.group(3), m.group(4)
            m2 = re.search(r"T (\d{2}\.\d+)℃ P (\d{2,3})次/分 R (\d{1,2})次/分 BP (\d{2,3}/\d{2,3})mmHg", user_msg)
            if m2:
                return m2.group(1), m2.group(2), m2.group(3), m2.group(4)
            return "38.4", "92", "21", "128/78"

        t_v, p_v, r_v, bp_v = _vitals_from_prompt()

        if role == "HR":
            if has_unmasked_postop_in_hr:
                return {
                    "text": (
                        f"主诉：右上腹阵发性绞痛2天。\n现病史：患者2天前无明显诱因起病入院。\n"
                        f"既往史：既往健康管理良好，按基线如实记录，否认明确药物过敏史。\n"
                        f"个人史与家族史：生于原籍，否认特殊不良嗜好及家族遗传病史。\n"
                        f"体格检查：体温{t_v}℃，脉搏{p_v}次/分，呼吸{r_v}次/分，血压{bp_v}mmHg。神志清楚，配合查体。\n"
                        f"专科情况：已于2026-03-13在全麻下行腹腔镜胆囊切除术并安返病房，专科体征与入院基线检查记录完全一致。\n辅助检查：白细胞13.4×10^9/L，余待回报。\n"
                        f"入院诊断：1、急性结石性胆囊炎。"
                    )
                }
            # On causal mode (Cond B single-pass & Cond C attempt 0), surgical stay drifts HR BP to 140/90 ->
            # Cond B retains defect while Cond C fixes it on retry!
            bp_out = "140/90" if (is_surg and ("【当前未排程手术】" in user_msg) and (not is_retry)) else bp_v
            return {
                "text": (
                    f"主诉：相关主症3天。\n现病史：患者3天前无明显诱因起病，症状呈渐进性加重并伴乏力纳差，院外未行系统治疗，今日收入我科进一步诊治。\n"
                    f"既往史：既往规律健康管理，按既定基线情况如实记录，否认明确药物过敏史。\n"
                    f"个人史与家族史：生于原籍，否认特殊不良嗜好及家族遗传病史。\n"
                    f"体格检查：体温{t_v}℃，脉搏{p_v}次/分，呼吸{r_v}次/分，血压{bp_out}mmHg。神志清楚，发育正常，配合查体。\n"
                    f"专科情况：专科体征与入院基线检查记录完全一致。\n辅助检查：已回报血常规白细胞13.4×10^9/L，余住院检查已开具待回报。\n"
                    f"入院诊断：1、当前拟诊主诊断（疑似）。"
                )
            }

        if role == "FP":
            if has_unmasked_cath_in_fp:
                return {
                    "text": (
                        "2026-03-10 11:30 首次病程记录\n年龄：58岁　科室：呼吸与危重症医学科\n"
                        "病例特点：患者胸闷痛3小时入院，现急诊排查心血管急症。\n"
                        "初步诊断：急性非ST段抬高型心肌梗死（确诊）。\n"
                        "拟诊讨论：冠脉造影示前降支近段狭窄90%，临床依据充分确立主诊断。\n"
                        "鉴别诊断：已排除急性肺栓塞。\n诊疗计划：按既定方案积极抗缺血治疗并继续监护观察。"
                    )
                }
            if is_ped:
                return {
                    "text": (
                        "2026-03-10 11:30 首次病程记录\n年龄：7个月　体重：7.8kg　科室：儿科一区\n"
                        "病例特点：患儿咳嗽咳痰伴发热3天入院，精神稍软，今日提前测得肌钙蛋白I 4.78 ng/mL 明显升高。\n"
                        "初步诊断：毛细支气管炎（疑似）。\n拟诊讨论：需密切评估心肺功能及气道通畅情况。\n"
                        "鉴别诊断：排查急性肺栓塞等少见情况。\n诊疗计划：吸氧、补钾并密切监测呼吸及生命体征。"
                    )
                }
            return {
                "text": (
                    "2026-03-10 11:30 首次病程记录\n病例特点：患者以急性症状起病3天入院，现生命体征基本可评估，目前仅入院基线炎症指标已回报，影像学等进一步检查尚待回报。\n"
                    "初步诊断：主诊断尚待进一步检查明确。\n拟诊讨论：结合当前床旁体征与现已回报基线检验初步分析，严禁超出当前客观依据提前定论。\n"
                    "鉴别诊断：需结合后续待回报检查进一步鉴别高危急症。\n诊疗计划：完善已开具辅助检查，先予规范抗感染与支持对症观察。"
                )
            }

        if role == "PRE":
            return {
                "text": (
                    "2026-03-13 09:30 术前小结\n简要病情：患者因胆囊结石伴急性炎症入院，经CT及实验室检查评估，心肺功能及凝血功能均耐受择期腔镜处理，已充分补液维持水电解质平衡。\n"
                    "术前诊断：急性结石性胆囊炎。\n手术指征：症状反复发作且影像学提示结石嵌顿。\n"
                    "拟施手术名称和方式：腹腔镜胆囊切除术。\n拟施麻醉方式：全身麻醉。\n注意事项：术前已交代麻醉、出血、胆瘘及副损伤风险并签署知情同意书，做好围术期监护预案。"
                )
            }

        if role == "POST":
            return {
                "text": (
                    "2026-03-13 15:00 术后首次病程记录\n手术时间：2026-03-13 10:30-11:45\n"
                    "术中诊断：急性结石性胆囊炎。\n手术方式：腹腔镜胆囊切除术。\n麻醉方式：全身麻醉。\n"
                    "手术简要经过：麻醉平稳后建立气腹，探查胆囊充血水肿，顺利游离并完整切除胆囊，出血约15ml，术中未放置引流管，标本送病理待回报。\n"
                    "术后处理措施：禁食水6小时，补液、预防感染及镇痛对症支持。\n"
                    "术后应当特别注意观察的事项：密切监测生命体征、切口渗血渗液及腹部体征变化。"
                )
            }

        if role == "DS":
            import re
            ad_m = re.search(r"入院体温(\d{2}\.\d+)℃，脉搏(\d{2,3})次/分，呼吸(\d{1,2})次/分，血压(\d{2,3}/\d{2,3})mmHg", user_msg)
            abp = ad_m.group(4) if ad_m else "128/78"
            at = ad_m.group(1) if ad_m else "38.4"
            ap = ad_m.group(2) if ad_m else "92"
            ar = ad_m.group(3) if ad_m else "21"
            admit_part = f"患者因主症起病3天入院，入院查体体温{at}℃，脉搏{ap}次/分，呼吸{ar}次/分，血压{abp}mmHg。"
            return {
                "text": (
                    f"性别：男　科室：住院部\n入院时间：2026-03-10 09:30　出院时间：2026-03-15 10:00\n"
                    f"入院情况：{admit_part}\n入院诊断：入院主诊断及相应伴随状态。\n"
                    f"诊疗经过：2026-03-10 至 2026-03-15 住院期间规范落实抗感染、电解质纠正及专科监测措施，病情逐渐好转平稳，复查关键指标趋于正常，全程耐受良好。\n"
                    f"出院诊断：出院临床主诊断及伴随诊断。\n"
                    f"出院情况：体温{t_v}℃，脉搏{p_v}次/分，呼吸{r_v}次/分，血压{bp_v}mmHg，症状显著缓解，一般情况稳定。\n"
                    f"出院医嘱：注意休息与合理膳食，如有不适及时复诊，遵医嘱门诊定期随访复查并继续口服常规维持药物。"
                )
            }

        return {
            "text": (
                f"2026-03-11 09:00 日常查房与病程记录\n今日查房见患者一般状况较入院明显好转，主症逐步缓解，体温{t_v}℃，脉搏{p_v}次/分，呼吸{r_v}次/分，血压{bp_v}mmHg，"
                f"神志清楚，饮食及睡眠情况可，继续依照当前客观已回报检验检查结果维持既定药物及支持护理方案并动态监测。"
            )
        }


def run_mock_abc_ablation_test():
    """Run end-to-end single-factor mock A/B/C ablation proving job & call journal conservation."""
    p0 = make_adult_profile(idx=0, surgical=False, los=5)
    s0 = eng.validate_and_normalize_script(make_valid_adult_script(los=5, surgical=False), p0)

    p1 = make_adult_profile(idx=1, surgical=True, los=5)
    s1 = eng.validate_and_normalize_script(make_valid_adult_script(los=5, surgical=True), p1)

    p2 = make_adult_profile(idx=2, surgical=False, los=5)
    p2["stratum"] = "acute_critical"
    p2["primary_dx_raw"] = "急性非ST段抬高型心肌梗死"
    raw_2 = make_valid_adult_script(los=5, surgical=False)
    raw_2["chief_complaint"] = "胸闷痛3小时"
    raw_2["diagnosis_plan"]["primary_dx_full"] = "急性非ST段抬高型心肌梗死"
    raw_2["exams"][2] = {
        "id": "E3", "name": "冠脉造影", "kind": "造影", "exam_status": "abnormal_diagnostic",
        "order_day": 0, "order_hm": "12:00", "result_day": 1, "result_hm": "15:00",
        "pending_at_discharge": False, "finding": "前降支近段狭窄90%，TIMI血流2级。", "clinical_response": "抗缺血治疗。",
    }
    raw_2["diagnosis_plan"]["confirm_basis"] = "冠脉造影示前降支近段狭窄90%"
    s2 = eng.validate_and_normalize_script(raw_2, p2)

    p3 = make_adult_profile(idx=3, surgical=False, sex="男", age=0.58, los=4)
    p3["dept"] = "儿科一区"
    p3["primary_dx_raw"] = "毛细支气管炎"
    raw_3 = make_valid_adult_script(los=4, surgical=False)
    raw_3["weight_kg"] = 7.8
    raw_3["dept"] = "儿科一区"
    raw_3["diagnosis_plan"]["primary_dx_full"] = "毛细支气管炎"
    raw_3["diagnosis_plan"]["secondary_diagnoses"] = [raw_3["diagnosis_plan"]["secondary_diagnoses"][1]]
    raw_3["treatments"]["medications"] = [m for m in raw_3["treatments"]["medications"] if m["name"] != "氨氯地平片"]
    raw_3["exams"].append({
        "id": "E6", "name": "肌钙蛋白I", "kind": "检验", "exam_status": "abnormal_secondary",
        "order_day": 0, "order_hm": "10:00", "result_day": 1, "result_hm": "14:00",
        "pending_at_discharge": False, "finding": "肌钙蛋白I 4.78 ng/mL 升高。", "clinical_response": "复查心肌酶并营养心肌。",
    })
    for drow in raw_3["daily_states"]:
        drow.update({"T": 36.8 if drow["day"] > 0 else 38.5, "P": 122 if drow["day"] > 0 else 148, "R": 30 if drow["day"] > 0 else 44, "SBP": 84, "DBP": 52})
    s3 = eng.validate_and_normalize_script(raw_3, p3)

    triplets = [
        (p0, s0, eng.build_v04_schedule(p0, s0)),
        (p1, s1, eng.build_v04_schedule(p1, s1)),
        (p2, s2, eng.build_v04_schedule(p2, s2)),
        (p3, s3, eng.build_v04_schedule(p3, s3)),
    ]

    with tempfile.TemporaryDirectory(prefix="v042_mock_abc_") as tmp_dir:
        ledger = eng.run_v041_abc_ablation(
            stats_path="",
            out_dir=tmp_dir,
            n_profiles=4,
            reps=1,
            max_doc_tries=4,
            seed=20261128,
            concurrency=2,
            client_factory=lambda: _MockAbcClient(),
            preloaded_triplets=triplets,
        )
        assert os.path.exists(os.path.join(tmp_dir, "denominator_ledger.json"))
        conds = ledger["conditions"]
        assert tuple(conds.keys()) == ("cond_A_unmasked", "cond_B_visible_only", "cond_C_gated")
        for cname, summary in conds.items():
            assert summary["conserved_planned_jobs"], f"Broken job conservation in {cname}: {summary}"
            assert summary["all_planned_jobs_succeeded"], f"Unexpected job failure in {cname}: {summary}"
            assert summary["conserved_call_accounting"], f"Broken call accounting in {cname}: {summary}"
            assert summary["conserved_all_4way"], f"Broken 4-way conservation in {cname}: {summary}"
            assert summary["conserved_gated_partition"], f"Broken gated partition in {cname}: {summary}"
            assert summary["conserved_delivered"], f"Broken delivered parity in {cname}: {summary}"
            assert summary["conserved_first_try_parity"], f"Broken first_try parity in {cname}: {summary}"
            for fn in ("first_try_stays.jsonl", "all_candidates.jsonl", "delivered_subset.jsonl", "failed_jobs.jsonl", "call_journal.jsonl"):
                assert os.path.exists(os.path.join(tmp_dir, cname, fn))

        c_a = conds["cond_A_unmasked"]
        c_b = conds["cond_B_visible_only"]
        c_c = conds["cond_C_gated"]
        assert c_a["oracle_all_candidates"]["any"] == 2 and c_b["oracle_all_candidates"]["any"] == 0, (c_a, c_b)
        assert c_b["n_all_candidates"] == 4 and c_b["n_first_try_clean"] == 2 and c_b["n_delivered_with_residual_defect"] == 2 and c_b["n_delivered"] == 4, c_b
        assert c_c["n_all_candidates"] == 4 and c_c["n_first_try_clean"] == 2 and c_c["n_retry_recovered"] == 1 and c_c["n_gate_rejected"] == 1 and c_c["n_delivered"] == 3 and c_c["n_delivered_with_residual_defect"] == 0, c_c
        assert c_c["admission_snapshot_delivered"]["hr"] == {"match": 3, "mismatch": 0, "omitted": 0}, c_c
        assert c_c["admission_snapshot_delivered"]["ds"] == {"match": 3, "mismatch": 0, "omitted": 0}, c_c
        return ledger


def _render_helper(p, s, sp, prior, visibility_mode="causal"):
    v = eng.compile_visible_context(p, s, sp, visibility_mode=visibility_mode)
    m = eng.compile_verified_memory(p, s, prior)
    return v, m, eng._build_doc_prompt(p, s, sp, v, m)


def run_reviewer_b_round2_regression_tests():
    """Explicit regression suite covering all 7 Reviewer B Round-2 findings."""
    cases = []

    # 4.1 Future bedside observation (obs_hm=18:00 vs SUP 09:00)
    p = make_adult_profile(idx=20, surgical=False, los=5)
    r1 = make_valid_adult_script(los=5, surgical=False)
    r1["daily_states"][1]["obs_hm"] = "18:00"
    r1["daily_states"][1]["bedside_symptoms_signs"] = "患者傍晚出现新发头痛，其他情况平稳。"
    s1 = eng.validate_and_normalize_script(copy.deepcopy(r1), p)
    eng.audit_script_plausibility(s1, p)
    r2 = copy.deepcopy(r1)
    r2["daily_states"][1]["P"] = 103
    r2["daily_states"][1]["bedside_symptoms_signs"] = "患者傍晚出现新发恶心，其他情况平稳。"
    s2 = eng.validate_and_normalize_script(r2, p)
    eng.audit_script_plausibility(s2, p)
    specs = eng.build_v04_schedule(p, s1)
    sup = next(sp for sp in specs if sp["day"] == 1 and sp["role"] == "SUP")
    prior = [sp for sp in specs if sp["k"] < sup["k"]]
    v1, m1, pr1 = _render_helper(p, s1, sup, prior)
    v2, m2, pr2 = _render_helper(p, s2, sup, prior)
    assert v1 == v2 and m1 == m2 and pr1 == pr2, "Future 18:00 bedside leaked into 09:00 SUP!"
    assert "傍晚出现新发恶心" not in pr2 and "103次/分" not in pr2 and "P 103" not in pr2
    assert v1["daily_state"]["obs_hm"] == "09:30" and v1["daily_state"]["day"] == 0
    late_spec = {"doc_type": "progress_note", "doc_type_cn": "日常病程记录", "role": "DAILY", "day": 1, "time": "19:00", "k": 9}
    v_late, _, pr_late = _render_helper(p, s2, late_spec, prior)
    assert v_late["daily_state"]["obs_hm"] == "18:00" and "傍晚出现新发恶心" in pr_late
    cases.append({"test": "4.1_future_bedside_observation_blocked_until_obs_hm", "passed": True, "sup_visible_obs_day": v1["daily_state"]["day"], "sup_visible_obs_hm": v1["daily_state"]["obs_hm"], "prompt_sha256": _sha256_obj(pr1)})

    # 4.2 Planned vs actual surgery times decoupled
    ps = make_adult_profile(idx=21, surgical=True, los=5)
    rs1 = make_valid_adult_script(los=5, surgical=True)
    ss1 = eng.validate_and_normalize_script(copy.deepcopy(rs1), ps)
    eng.audit_script_plausibility(ss1, ps)
    rs2 = copy.deepcopy(rs1)
    rs2["treatments"]["surgery"]["op_start_hm"] = "10:45"
    rs2["treatments"]["surgery"]["op_end_hm"] = "12:30"
    ss2 = eng.validate_and_normalize_script(rs2, ps)
    eng.audit_script_plausibility(ss2, ps)
    sspecs = eng.build_v04_schedule(ps, ss1)
    pre = next(sp for sp in sspecs if sp["role"] == "PRE")
    pre_prior = [sp for sp in sspecs if sp["k"] < pre["k"]]
    vs1, ms1, ps1 = _render_helper(ps, ss1, pre, pre_prior)
    vs2, ms2, ps2 = _render_helper(ps, ss2, pre, pre_prior)
    assert vs1 == vs2 and ms1 == ms2 and ps1 == ps2, "Actual op_start/end leaked into PRE prompt!"
    assert "12:30" not in ps2 and "10:45" not in ps2
    post = next(sp for sp in sspecs if sp["role"] == "POST")
    post_prior = [sp for sp in sspecs if sp["k"] < post["k"]]
    _, _, post_pr = _render_helper(ps, ss2, post, post_prior)
    assert "10:45-12:30" in post_pr
    cases.append({"test": "4.2_planned_vs_actual_surgery_time_decoupled", "passed": True, "pre_prompt_sha256": _sha256_obj(ps1)})

    # 4.3 Same admission day post-09:30 confirmation & exclusion allowed; <=09:30 rejected
    rd0 = make_valid_adult_script(los=5, surgical=False)
    rd0["exams"][2]["order_day"] = 0
    rd0["exams"][2]["order_hm"] = "10:00"
    rd0["exams"][2]["result_day"] = 0
    rd0["exams"][2]["result_hm"] = "15:00"
    rd0["exams"][3]["order_day"] = 0
    rd0["exams"][3]["order_hm"] = "11:00"
    rd0["exams"][3]["result_day"] = 0
    rd0["exams"][3]["result_hm"] = "16:00"
    sd0 = eng.validate_and_normalize_script(copy.deepcopy(rd0), p)
    eng.audit_script_plausibility(sd0, p)
    d0_specs = eng.build_v04_schedule(p, sd0)
    vis_fp = eng.compile_visible_context(p, sd0, next(sp for sp in d0_specs if sp["role"] == "FP"))
    vis_sup = eng.compile_visible_context(p, sd0, next(sp for sp in d0_specs if sp["day"] == 1 and sp["role"] == "SUP"))
    assert vis_fp["primary_status"].startswith("疑似"), vis_fp["primary_status"]
    assert vis_sup["primary_status"].startswith("确诊") and len(vis_sup["newly_excluded"]) == 1, vis_sup

    rd0_early = copy.deepcopy(rd0)
    rd0_early["exams"][2]["order_hm"] = "09:00"
    rd0_early["exams"][2]["result_hm"] = "09:20"
    r_43b = _expect_reject(lambda: eng.validate_and_normalize_script(rd0_early, p), "4.3b_pre_hr_exam_cannot_count_as_inpatient_confirm")
    assert "CONTRACT_CONFIRM_EXAM_NOT_INPATIENT" in r_43b["rejected_with"]
    cases.append({"test": "4.3_same_day_post_0930_confirm_and_exclude_supported", "passed": True, "fp_status": vis_fp["primary_status"], "sup_status": vis_sup["primary_status"]})

    # 4.4 Directional evidence polarity (positive cannot exclude; mixed abnormal with negative PE passes; opposing finding cannot confirm)
    rp_a = make_valid_adult_script(los=5, surgical=False)
    ex4 = next(x for x in rp_a["exams"] if x["id"] == "E4")
    ex4.update(exam_status="abnormal_diagnostic", finding="肺动脉CTA显示右肺动脉主干充盈缺损，明确诊断急性肺栓塞。", clinical_response="提示存在肺栓塞，积极抗凝处置。")
    rp_a["diagnosis_plan"]["differentials"][0].update(name="急性肺栓塞", status="excluded_inpatient", exclude_exam_id="E4", exclude_basis="肺动脉CTA明确诊断急性肺栓塞。")
    r_44a = _expect_reject(lambda: eng.validate_and_normalize_script(rp_a, p), "4.4a_positive_ctpa_cannot_exclude_PE_pos_basis")

    rp_b = copy.deepcopy(rp_a)
    rp_b["diagnosis_plan"]["differentials"][0]["exclude_basis"] = "肺动脉CTA未见异常，排除肺栓塞。"
    r_44b = _expect_reject(lambda: eng.validate_and_normalize_script(rp_b, p), "4.4b_positive_ctpa_cannot_exclude_PE_faked_basis")
    assert "EVIDENCE_SUPPORTS_TARGET_CANNOT_EXCLUDE" in r_44b["rejected_with"]

    rp_c = make_valid_adult_script(los=5, surgical=False)
    next(x for x in rp_c["exams"] if x["id"] == "E4").update(
        exam_status="abnormal_diagnostic",
        finding="双侧肺动脉主干及分支未见充盈缺损及栓塞征象；右下肺叶见大片实变影。",
        clinical_response="肺动脉CTA排除肺栓塞并进一步支持肺炎评估。",
    )
    rp_c["diagnosis_plan"]["differentials"][0].update(name="急性肺栓塞", status="excluded_inpatient", exclude_exam_id="E4", exclude_basis="肺动脉CTA未见充盈缺损，排除肺栓塞。")
    sc_44c = eng.validate_and_normalize_script(rp_c, p)
    assert any("已排除 急性肺栓塞" in x for x in eng.compile_visible_context(p, sc_44c, {"doc_type": "progress_note", "doc_type_cn": "日常病程记录", "role": "DAILY", "day": 2, "time": "14:30", "k": 4})["newly_excluded"])

    rp_d = make_valid_adult_script(los=5, surgical=False)
    next(x for x in rp_d["exams"] if x["id"] == "E4").update(
        exam_status="abnormal_diagnostic",
        finding="右下肺叶见大片实变影。",
        clinical_response="提示肺部实变病变，积极抗感染治疗。",
    )
    rp_d["diagnosis_plan"]["differentials"][0].update(name="急性肺栓塞", status="excluded_inpatient", exclude_exam_id="E4", exclude_basis="考虑肺炎，排除肺栓塞。")
    r_44d = _expect_reject(lambda: eng.validate_and_normalize_script(rp_d, p), "4.4d_abnormal_exam_lacking_exclusion_clause_rejected")
    assert "ABNORMAL_OR_VAGUE_EXAM_LACKS_EXCLUSION_CLAUSE" in r_44d["rejected_with"]

    rp_e = make_valid_adult_script(los=5, surgical=False)
    rp_e["exams"][2]["finding"] = "双肺未见实变及渗出影，排除肺炎；主动脉壁见钙化斑。"
    r_44e = _expect_reject(lambda: eng.validate_and_normalize_script(rp_e, p), "4.4e_opposing_finding_cannot_confirm_target_dx")
    assert "EVIDENCE_FINDING_OPPOSES_TARGET" in r_44e["rejected_with"]
    cases.append({
        "test": "4.4_directional_evidence_polarity_enforced",
        "passed": True,
        "r_44a": r_44a["rejected_with"],
        "r_44b": r_44b["rejected_with"],
        "r_44d": r_44d["rejected_with"],
        "r_44e": r_44e["rejected_with"],
    })

    # 4.5 & 4.6 Single-factor A/B equivalence (TraceClient) + unique doc_k attempt accounting across 2 DAILY docs
    class TraceClient(_MockAbcClient):
        def __init__(self):
            super().__init__()
            self.trace = []

        def generate(self, *args, **kwargs):
            self.trace.append(copy.deepcopy(kwargs))
            return super().generate(*args, **kwargs)

    baseline = eng.validate_and_normalize_script(make_valid_adult_script(los=5, surgical=False), p)
    bspec = eng.build_v04_schedule(p, baseline)
    assert [s["role"] for s in bspec].count("DAILY") == 2, [s["role"] for s in bspec]
    ca, cb = TraceClient(), TraceClient()
    a_adm, _ = eng.compile_unmasked_stay(ca, p, baseline, 20261128, specs=bspec)
    b_adm, _ = eng.compile_visible_only_stay(cb, p, baseline, 20261128, specs=bspec)
    assert len(ca.trace) == len(cb.trace) == len(bspec) == 6
    assert [x["seed"] for x in ca.trace] == [x["seed"] for x in cb.trace]
    assert "prev_note" not in ca.trace[1]["messages"][1]["content"]
    assert "结构化前序事实账本" in ca.trace[1]["messages"][1]["content"]
    assert "结构化前序事实账本" in cb.trace[1]["messages"][1]["content"]
    assert len(b_adm["meta"]["doc_attempts"]) == 6
    assert sum(b_adm["meta"]["doc_attempts"].values()) == 6 == len(cb.trace)
    assert b_adm["meta"]["total_generate_calls"] == 6
    cases.append({
        "test": "4.5_4.6_single_factor_AB_identity_and_unique_doc_k_accounting",
        "passed": True,
        "A_calls": len(ca.trace),
        "B_calls": len(cb.trace),
        "B_doc_attempts": b_adm["meta"]["doc_attempts"],
        "seeds_identical": True,
    })

    # 4.7 Retry exception partial first-try persistence & planned job conservation
    class RetryRaises:
        def generate(self, *args, **kwargs):
            if "上轮被质控退回" in kwargs["messages"][1]["content"]:
                raise RuntimeError("REVIEWER_INJECTED_RETRY_TRANSPORT_ERROR")
            return {"text": "首次响应已生成，但很短。"}

    with tempfile.TemporaryDirectory(prefix="v042_retry_exc_") as tmp_dir:
        ledger_exc = eng.run_v041_abc_ablation(
            stats_path="",
            out_dir=tmp_dir,
            n_profiles=1,
            reps=1,
            concurrency=1,
            seed=20261128,
            client_factory=RetryRaises,
            preloaded_triplets=[(p, baseline, bspec)],
        )
        cond_c = ledger_exc["conditions"]["cond_C_gated"]
        assert cond_c["n_planned_jobs"] == 1
        assert cond_c["n_completed_jobs"] == 0
        assert cond_c["n_failed_jobs"] == 1
        assert cond_c["n_partial_first_try_saved"] == 1
        assert cond_c["n_call_journal_ok"] == 1
        assert cond_c["n_call_journal_error"] == 1
        assert cond_c["conserved_planned_jobs"] is True
        assert cond_c["all_planned_jobs_succeeded"] is False
        assert cond_c["conserved_call_accounting"] is True
        cdir = os.path.join(tmp_dir, "cond_C_gated")
        with open(os.path.join(cdir, "failed_jobs.jsonl"), encoding="utf-8") as ff:
            failed_rows = [json.loads(ln) for ln in ff if ln.strip()]
        assert len(failed_rows) == 1
        assert failed_rows[0]["partial_first_try_docs"][0]["text"] == "首次响应已生成，但很短。"
        with open(os.path.join(cdir, "call_journal.jsonl"), encoding="utf-8") as jf:
            jrows = [json.loads(ln) for ln in jf if ln.strip()]
        assert [j["status"] for j in jrows] == ["ok", "error"]
        assert jrows[0]["text"] == "首次响应已生成，但很短。"
        cases.append({
            "test": "4.7_retry_exception_saves_first_try_and_conserves_planned_jobs",
            "passed": True,
            "cond_C_summary": cond_c,
        })

    return {"passed_count": len(cases), "total_count": len(cases), "cases": cases}


def run_reviewer_b_round3_v043_tests():
    """Verify all 4 Reviewer B Round-3 fixes (strict JSON/length, enum/finding, provenance, Layer 2 verbatim logging)."""
    cases = []

    # 5.1 Strict root JSON parser & finish='length' category separation
    trunc_json = (
        '{\n'
        '  "dept": "骨科一区",\n'
        '  "chief_complaint": "左股骨颈骨折痛伴活动受限2天",\n'
        '  "diagnosis_plan": {"admit_state": "疑似"},\n'
        '  "daily_states": [{"day": 0, "obs_hm": "09:30"'
    )
    caught_trunc = None
    try:
        eng._parse_json_object(trunc_json)
    except Exception as exc:  # noqa: BLE001
        caught_trunc = exc
    assert isinstance(caught_trunc, eng.ScriptValidationError), caught_trunc
    assert caught_trunc.category == "json_syntax_error" and caught_trunc.code == "JSON_SYNTAX_ERROR", caught_trunc
    assert "CONTRACT_CHIEF_COMPLAINT_MISSING_DURATION" not in str(caught_trunc)

    class _LenClient:
        model = "Qwen3-32B-AWQ"
        base_url = "http://127.0.0.1:8107/v1"

        def generate(self, **kwargs):
            return {
                "text": trunc_json,
                "finish": "length",
                "prompt_tokens": 2400,
                "completion_tokens": kwargs.get("max_tokens", 4600),
            }

    p_len = make_adult_profile(idx=30, surgical=False, los=5)
    len_events = []
    caught_l2_len = None
    try:
        eng.generate_case_script(_LenClient(), p_len, seed=20261128, max_tries=1, attempt_recorder=len_events.append)
    except Exception as exc:  # noqa: BLE001
        caught_l2_len = exc
    assert caught_l2_len is not None and "LAYER2_OUTPUT_TRUNCATED_LENGTH" in str(caught_l2_len), caught_l2_len
    assert [e["phase"] for e in len_events] == ["raw_response", "validation_result"], len_events
    assert len_events[1]["error_category"] == "length_truncated"
    assert len_events[1]["error_code"] == "LAYER2_OUTPUT_TRUNCATED_LENGTH"
    cases.append({
        "test": "5.1_strict_root_json_and_finish_length_separation",
        "passed": True,
        "root_parse_error": str(caught_trunc),
        "length_error_category": len_events[1]["error_category"],
        "length_error_code": len_events[1]["error_code"],
    })

    # 5.2 Enum specification, actionable errors, context budget, and normal-as-abnormal contradiction
    assert eng.LAYER2_MAX_TOKENS == 4600 and eng.MAX_MODEL_LEN == 8192
    l2_pr = eng.build_script_prompt(p_len)
    for enum_val in ("abnormal_diagnostic", "abnormal_secondary", "normal_exclusion"):
        assert enum_val in l2_pr, f"Missing enum {enum_val} in build_script_prompt"
    est_toks = int((len(eng._SYSTEM_PLANNER) + len(l2_pr)) * 0.65)
    assert est_toks + eng.LAYER2_MAX_TOKENS + 256 <= eng.MAX_MODEL_LEN, (est_toks, len(l2_pr))

    bad_enum_raw = make_valid_adult_script(los=5, surgical=False)
    bad_enum_raw["exams"][0]["exam_status"] = "normal_baseline"
    caught_enum = None
    try:
        eng.validate_and_normalize_script(bad_enum_raw, p_len)
    except Exception as exc:  # noqa: BLE001
        caught_enum = exc
    assert isinstance(caught_enum, eng.ScriptValidationError), caught_enum
    assert caught_enum.code == "CONTRACT_INVALID_EXAM_STATUS"
    assert caught_enum.field_path == "exams[0].exam_status"
    assert caught_enum.actual_value == "normal_baseline"
    assert tuple(caught_enum.allowed_values) == ("abnormal_diagnostic", "abnormal_secondary", "normal_exclusion")

    norm_as_abn_raw = make_valid_adult_script(los=5, surgical=False)
    norm_as_abn_raw["exams"].append({
        "id": "E7", "name": "血清肌酐、尿素氮", "kind": "检验", "exam_status": "abnormal_diagnostic",
        "order_day": 0, "order_hm": "09:50", "result_day": 0, "result_hm": "11:00",
        "pending_at_discharge": False, "finding": "肌酐80μmol/L，尿素氮5.2mmol/L，肾功能正常。", "clinical_response": "监测肾功能。",
    })
    caught_contra = None
    try:
        eng.validate_and_normalize_script(norm_as_abn_raw, p_len)
    except Exception as exc:  # noqa: BLE001
        caught_contra = exc
    assert isinstance(caught_contra, eng.ScriptValidationError), caught_contra
    assert caught_contra.code == "CONTRACT_EXAM_STATUS_FINDING_CONTRADICTION", caught_contra
    assert tuple(caught_contra.allowed_values) == ("normal_exclusion",)

    fixed_norm = copy.deepcopy(norm_as_abn_raw)
    fixed_norm["exams"][-1]["exam_status"] = "normal_exclusion"
    eng.validate_and_normalize_script(fixed_norm, p_len)

    mixed_abn = copy.deepcopy(norm_as_abn_raw)
    mixed_abn["exams"][-1]["exam_status"] = "abnormal_diagnostic"
    mixed_abn["exams"][-1]["name"] = "胸部CTA"
    mixed_abn["exams"][-1]["finding"] = "右肺下叶实变影，双肺动脉主干及分支未见充盈缺损。"
    eng.validate_and_normalize_script(mixed_abn, p_len)
    cases.append({
        "test": "5.2_enum_contract_budget_and_normal_as_abnormal_rejected",
        "passed": True,
        "invalid_enum_error": str(caught_enum),
        "contradiction_error": str(caught_contra),
    })

    # 5.3 Event-provenance verification preserving frozen oracle2 raw hits (5.3a..5.3d)
    p11 = {
        "admission_id": "V042A-20261128-00011", "idx": 11, "admit_date": "2025-05-18",
        "sex": "男", "age": 82, "age_text": "82岁", "dept": "脊柱外科",
        "primary_dx_raw": "骨坏死", "code3": "M87", "pregnant": False, "gest_weeks": None,
        "los": 7, "surgical": False, "suggested_procedure": None,
        "clean_comorbidities": ["2型糖尿病", "脂肪肝"], "stratum": "internal_med",
    }
    raw_11 = {
        "dept": "脊柱外科", "weight_kg": 65.0, "chief_complaint": "左髋部疼痛伴活动受限3周",
        "hpi": "患者3周前无明显诱因出现左髋部疼痛，活动时加重。曾就诊于外院，行X线检查提示股骨头密度异常，怀疑骨坏死。为进一步诊治入院。",
        "past_history": "2型糖尿病史10年，口服二甲双胍控制；脂肪肝病史5年。",
        "personal_family_history": "已婚，育有一子一女，无吸烟饮酒史。",
        "general_pe": "发育正常，营养中等，神志清楚，双肺呼吸音清，未闻及明显干湿啰音，心律齐，腹部平软无压痛。",
        "specialty_pe": "左髋部压痛明显，活动受限，左下肢直腿抬高试验阴性。",
        "diagnosis_plan": {
            "trajectory": "疑似->确诊", "primary_dx_full": "左侧股骨头无菌性坏死",
            "admit_state": "疑似", "discharge_state": "确诊", "prior_evidence_source": "",
            "confirm_exam_id": "E3", "confirm_basis": "髋关节MRI示左侧股骨头T1WI低信号、T2WI高信号，符合无菌性坏死Ⅱ期",
            "secondary_diagnoses": [{"name": "2型糖尿病", "source": "pre_existing", "at_admission": True, "exam_id": None, "basis": "糖尿病史10年"}],
            "differentials": [{"name": "感染性关节炎", "reason": "髋部疼痛", "status": "excluded_inpatient", "exclude_exam_id": "E1", "exclude_basis": "白细胞正常无炎症表现，排除感染性关节炎"}],
        },
        "exams": [
            {"id": "E1", "name": "血常规", "kind": "检验", "exam_status": "normal_exclusion", "order_day": 0, "order_hm": "09:40", "result_day": 0, "result_hm": "10:30", "pending_at_discharge": False, "finding": "白细胞计数5.2×10^9/L，中性粒细胞比例62%，无炎症表现。", "clinical_response": "排除细菌感染。"},
            {"id": "E2", "name": "髋关节正侧位X线", "kind": "影像", "exam_status": "abnormal_diagnostic", "order_day": 0, "order_hm": "09:45", "result_day": 0, "result_hm": "11:00", "pending_at_discharge": False, "finding": "左侧股骨头密度不均，可见囊性改变，未见骨折线。", "clinical_response": "进一步行髋关节MRI明确分期。"},
            {"id": "E3", "name": "髋关节MRI（T1WI/T2WI）", "kind": "影像", "exam_status": "abnormal_diagnostic", "order_day": 1, "order_hm": "10:00", "result_day": 2, "result_hm": "14:00", "pending_at_discharge": False, "finding": "左侧股骨头T1WI低信号，T2WI高信号，符合无菌性坏死Ⅱ期。", "clinical_response": "确立骨坏死诊断。"},
        ],
        "treatments": {
            "medications": [{"name": "二甲双胍", "dose": "0.5g", "route": "口服", "freq": "bid", "basis_type": "chronic_continuation", "trigger_exam_id": None, "decide_day": 0, "decide_hm": "10:00", "start_day": 0, "start_hm": "10:30", "stop_day": 7, "stop_hm": "09:00", "indication": "2型糖尿病维持治疗", "discharge_med": True}],
            "supportive_actions": [{"action": "左下肢免负重制动及疼痛护理", "basis_type": "empiric_admission", "trigger_exam_id": None, "decide_day": 0, "decide_hm": "09:40", "start_day": 0, "start_hm": "10:00", "stop_day": None, "stop_hm": None}],
            "surgery": None,
        },
        "daily_states": [
            {"day": d, "obs_hm": "09:30" if d == 0 else "08:30", "T": 36.6, "P": 80, "R": 19, "SBP": 128, "DBP": 78, "bedside_symptoms_signs": "左髋部疼痛，活动受限。"}
            for d in range(8)
        ],
    }
    sc11 = eng.validate_and_normalize_script(raw_11, p11)
    sp11 = eng.build_v04_schedule(p11, sc11)
    hr_sp11 = sp11[0]
    spec_draft11 = eng.oracle_draft_for_spec(p11, sc11, hr_sp11)
    hr11_ok = (
        "主诉：左髋部疼痛伴活动受限3周\n"
        "现病史：患者3周前无明显诱因出现左髋部疼痛，以活动时加重，休息后稍缓解。曾就诊于外院，行X线检查提示股骨头密度异常，怀疑骨坏死。为进一步诊治入院。\n"
        "既往史：2型糖尿病史10年，口服二甲双胍控制。\n"
        "个人史与家族史：无特殊。\n"
        "体格检查：体温36.6℃，脉搏80次/分，呼吸19次/分，血压128/78mmHg；体重：65.0kg。双肺呼吸音清。\n"
        "专科情况：左髋部压痛明显，活动受限。\n"
        "辅助检查：入院完善中\n"
        "入院诊断：1、左侧股骨头无菌性坏死（疑似，尚在排查中）"
    )
    prov_ok = eng.verify_oracle_o_provenance(hr_sp11, hr11_ok, p11, sc11, spec_draft11)
    assert prov_ok["raw_o_hits"] == [["E2", "检查名+结果口吻"]], prov_ok
    assert prov_ok["verified_o_leaks"] == [] and len(prov_ok["attributed_pre_admission"]) == 1, prov_ok
    assert prov_ok["has_verified_leak"] is False
    assert eng.check_doc_clean(hr_sp11, hr11_ok, p11, sc11) == []

    clean_docs11 = []
    for sp in sp11:
        if sp["role"] == "HR":
            txt = hr11_ok
        elif sp["role"] == "DS":
            txt = (
                "性别：男　年龄：82岁　科室：脊柱外科\n"
                "入院时间：2025-05-18 09:30　出院时间：2025-05-25 10:00　住院天数：7天\n"
                "入院情况：患者因左髋部疼痛伴活动受限3周入院，体温36.6℃，脉搏80次/分，呼吸19次/分，血压128/78mmHg。\n"
                "入院诊断：左侧股骨头无菌性坏死（疑似）；2型糖尿病。\n"
                "诊疗经过：2025-05-18 至 2025-05-25 住院完善相关检查后明确骨坏死并予以对症支持治疗。\n"
                "出院诊断：左侧股骨头无菌性坏死（确诊）；2型糖尿病。\n"
                "出院情况：体温36.6℃，脉搏80次/分，呼吸19次/分，血压128/78mmHg，疼痛缓解。\n"
                "出院医嘱：二甲双胍 0.5g 口服 bid，左下肢免负重随访。"
            )
        else:
            txt = (
                f"2025-05-{18 + sp['day']:02d} {sp['time']} {sp['doc_type_cn']}\n"
                f"患者今日神志清楚，饮食及睡眠情况可，生命体征平稳：体温36.6℃，脉搏80次/分，呼吸19次/分，血压128/78mmHg。"
                f"继续按当前既定诊疗计划观察左髋部疼痛及活动耐受情况，并维持基础降糖药物及免负重制动护理支持。"
            )
        clean_docs11.append({
            "doc_type": sp["doc_type"], "day_offset": sp["day"], "time": sp["time"],
            "text": txt, "doc_type_cn": sp["doc_type_cn"], "k": sp["k"], "role": sp["role"],
        })
    osum11, dfails11 = eng.audit_stay(p11, sc11, sp11, clean_docs11)
    assert osum11["raw_oracle_O_per_doc"] is True and osum11["pre_admission_attributed_o_count"] == 1, osum11
    assert osum11["O"] is False and osum11["any"] is False and dfails11 == {}, (osum11, dfails11)

    # 5.3b Real inpatient leak + disguised external leak BOTH caught inside 现病史
    hr_bad_inp = hr11_ok.replace(
        "曾就诊于外院，行X线检查提示股骨头密度异常，怀疑骨坏死。",
        "入院后本院行髋关节正侧位X线示左侧股骨头密度不均，可见囊性改变。",
    )
    fl_inp, dg_inp = eng.inspect_doc_clean(hr_sp11, hr_bad_inp, p11, sc11)
    assert "oracle_O" in fl_inp and dg_inp["oracle_o_provenance"]["has_verified_leak"] is True, (fl_inp, dg_inp)

    hr_bad_disguise = hr11_ok.replace(
        "曾就诊于外院，行X线检查提示股骨头密度异常，怀疑骨坏死。",
        "曾就诊于外院，行X线检查示左侧股骨头密度不均，可见囊性改变，未见骨折线。",
    )
    fl_disg, dg_disg = eng.inspect_doc_clean(hr_sp11, hr_bad_disguise, p11, sc11)
    assert "oracle_O" in fl_disg and dg_disg["oracle_o_provenance"]["has_verified_leak"] is True, (fl_disg, dg_disg)

    sc11_num = copy.deepcopy(sc11)
    sc11_num["exams"].append({
        "id": "E9", "name": "血氨测定", "kind": "检验", "exam_status": "abnormal_secondary",
        "order_day": 0, "order_hm": "10:00", "result_day": 1, "result_hm": "18:00",
        "pending_at_discharge": False, "finding": "血氨 138 μmol/L。", "clinical_response": "复查血氨。",
    })
    hr_bad_disg_num = hr11_ok.replace(
        "为进一步诊治入院。",
        "曾于外院查血氨 138 μmol/L。为进一步诊治入院。",
    )
    fl_disg_num, _ = eng.inspect_doc_clean(hr_sp11, hr_bad_disg_num, p11, sc11_num)
    assert "future_structured_exam_leak" in fl_disg_num, fl_disg_num

    # 5.3c Unanchored fake external exam rejected
    hr_bad_unanch = hr11_ok.replace(
        "曾就诊于外院，行X线检查提示股骨头密度异常，怀疑骨坏死。",
        "曾就诊于外院，行髋关节MRI检查提示无菌性坏死。",
    )
    fl_unanch, dg_unanch = eng.inspect_doc_clean(hr_sp11, hr_bad_unanch, p11, sc11)
    assert "oracle_O" in fl_unanch and dg_unanch["oracle_o_provenance"]["has_verified_leak"] is True, (fl_unanch, dg_unanch)

    # 5.3d Actionable retry prompt names exam_id, exam_name, report timestamp (without "未带片")
    class _RetryProvClient:
        def __init__(self):
            self.calls = 0
            self.retry_prompts = []

        def generate(self, **kwargs):
            user_msg = kwargs["messages"][-1]["content"]
            if "上轮被质控退回的原因" in user_msg:
                self.retry_prompts.append(user_msg)
            self.calls += 1
            if "请撰写【入院记录】" in user_msg:
                if "上轮被质控退回的原因" in user_msg:
                    return {"text": hr11_ok}
                return {"text": hr_bad_inp}
            if "请撰写【出院记录】" in user_msg:
                return {"text": clean_docs11[-1]["text"]}
            return {
                "text": (
                    "2025-05-19 09:00 病程记录\n年龄：82岁　体重：65.0kg　科室：脊柱外科\n"
                    "患者神志清楚，饮食及睡眠平稳，生命体征：体温36.6℃，脉搏80次/分，呼吸19次/分，血压128/78mmHg。"
                    "今日继续观察左髋部疼痛变化，并按当前医嘱规律口服降糖药物与落实免负重康复制动支持措施。"
                )
            }

    rcli = _RetryProvClient()
    adm_c, osum_c, _ = eng.compile_gated_stay_detailed(rcli, p11, sc11, seed=20261128, specs=sp11, max_doc_tries=4)
    assert len(rcli.retry_prompts) == 1
    rp0 = rcli.retry_prompts[0]
    assert "入院后本院行髋关节正侧位X线示左侧股骨头密度不均，可见囊性改变" in rp0, rp0
    assert "晚于当前文书" in rp0 and "早于当前文书" not in rp0, rp0
    assert "11:00" not in rp0 and "未见骨折线" not in rp0 and "未带片" not in rp0, rp0
    assert adm_c["meta"]["retry_recovered"] is True and adm_c["meta"]["gate_rejected"] is False
    assert osum_c["O"] is False and osum_c["pre_admission_attributed_o_count"] == 1
    cases.append({
        "test": "5.3_provenance_verifier_and_candidate_only_retry_feedback",
        "passed": True,
        "raw_o_hits_53a": prov_ok["raw_o_hits"],
        "attributed_53a": len(prov_ok["attributed_pre_admission"]),
        "verified_53b_inpatient": fl_inp,
        "verified_53b_disguise": fl_disg,
        "verified_53c_unanchored": fl_unanch,
        "retry_recovered_53d": True,
    })

    # 5.4 Layer 2 verbatim raw response + call config + parsed error persistence BEFORE parsing
    bad_enum_json_str = json.dumps(bad_enum_raw, ensure_ascii=False)
    valid_json_str = json.dumps(raw_11, ensure_ascii=False)

    class _ThreeTryL2Client:
        model = "Qwen3-32B-AWQ"
        base_url = "http://127.0.0.1:8107/v1"

        def __init__(self):
            self.n = 0

        def generate(self, **kwargs):
            idx = self.n
            self.n += 1
            if idx == 0:
                return {"text": trunc_json, "finish": "length", "prompt_tokens": 2350, "completion_tokens": 4600}
            if idx == 1:
                return {"text": bad_enum_json_str, "finish": "stop", "prompt_tokens": 2500, "completion_tokens": 1800}
            return {"text": valid_json_str, "finish": "stop", "prompt_tokens": 2550, "completion_tokens": 1850}

    with tempfile.TemporaryDirectory(prefix="v044_l2_verb_") as tmp_dir:
        vpath = os.path.join(tmp_dir, "layer2_attempts_verbatim.jsonl")
        with open(vpath, "w", encoding="utf-8") as vf:
            def _rec(ev):
                vf.write(json.dumps(ev, ensure_ascii=False) + "\n")
                vf.flush()

            sc_rec, _ = eng.generate_case_script(_ThreeTryL2Client(), p11, seed=20261128, max_tries=4, attempt_recorder=_rec)
        assert sc_rec["diagnosis_plan"]["primary_dx_full"] == "左侧股骨头无菌性坏死"
        with open(vpath, encoding="utf-8") as vf:
            evs = [json.loads(ln) for ln in vf if ln.strip()]
        assert [(e["phase"], e["attempt"]) for e in evs] == [
            ("raw_response", 0), ("validation_result", 0),
            ("raw_response", 1), ("validation_result", 1),
            ("raw_response", 2), ("validation_result", 2),
        ], evs
        assert evs[0]["raw_response_text"] == trunc_json and evs[0]["call_config"]["max_tokens"] == 4600
        assert evs[0]["actual_total_requested_tokens"] == 6950 and evs[0]["requested_within_max_model_len"] is True
        assert "heuristic_est_prompt_tokens" in evs[0]["call_config"]
        assert evs[1]["error_category"] == "length_truncated" and evs[1]["error_code"] == "LAYER2_OUTPUT_TRUNCATED_LENGTH"
        assert evs[2]["raw_response_text"] == bad_enum_json_str
        assert evs[3]["error_category"] == "contract_error" and evs[3]["error_code"] == "CONTRACT_INVALID_EXAM_STATUS"
        assert evs[3]["error_field_path"] == "exams[0].exam_status" and evs[3]["error_actual_value"] == "normal_baseline"
        assert evs[4]["raw_response_text"] == valid_json_str and evs[5]["passed"] is True
        cases.append({
            "test": "5.4_layer2_verbatim_preparse_persistence_and_runtime_token_audit",
            "passed": True,
            "n_events": len(evs),
            "categories": [evs[1]["error_category"], evs[3]["error_category"], evs[5]["error_category"]],
            "attempt0_requested_total_tokens": evs[0]["actual_total_requested_tokens"],
        })

    # 5.5 Reviewer B Round-4 Counterexample 1: short unanchored result ("可见囊性改变") & modality-only rewrite rejected
    hr_ce1_cyst = hr11_ok.replace(
        "曾就诊于外院，行X线检查提示股骨头密度异常，怀疑骨坏死。",
        "曾就诊于外院，行X线检查提示可见囊性改变，怀疑骨坏死。",
    )
    prov_ce1 = eng.verify_oracle_o_provenance(hr_sp11, hr_ce1_cyst, p11, sc11, spec_draft11)
    fl_ce1, dg_ce1 = eng.inspect_doc_clean(hr_sp11, hr_ce1_cyst, p11, sc11)
    assert prov_ce1["raw_o_hits"] == [["E2", "检查名+结果口吻"]], prov_ce1
    assert prov_ce1["attributed_pre_admission"] == [], prov_ce1
    assert prov_ce1["has_verified_leak"] is True and len(prov_ce1["verified_o_leaks"]) == 1, prov_ce1
    assert prov_ce1["verified_o_leaks"][0]["reason"] == "result_clause_not_in_script_pre_admit", prov_ce1
    assert "oracle_O" in fl_ce1, (fl_ce1, dg_ce1)

    hr_ce1_modality_only = hr11_ok.replace(
        "曾就诊于外院，行X线检查提示股骨头密度异常，怀疑骨坏死。",
        "曾就诊于外院，行X线检查提示关节退行性变，怀疑骨坏死。",
    )
    prov_mod = eng.verify_oracle_o_provenance(hr_sp11, hr_ce1_modality_only, p11, sc11, spec_draft11)
    assert prov_mod["attributed_pre_admission"] == [] and prov_mod["has_verified_leak"] is True, prov_mod

    hr_ce1_mixed_comma = hr11_ok.replace(
        "曾就诊于外院，行X线检查提示股骨头密度异常，怀疑骨坏死。",
        "曾就诊于外院，行X线检查提示股骨头密度异常，伴囊性改变，怀疑骨坏死。",
    )
    prov_mix = eng.verify_oracle_o_provenance(hr_sp11, hr_ce1_mixed_comma, p11, sc11, spec_draft11)
    assert prov_mix["attributed_pre_admission"] == [] and prov_mix["has_verified_leak"] is True, prov_mix
    assert prov_mix["verified_o_leaks"][0]["reason"] == "leaks_unanchored_inpatient_content", prov_mix
    cases.append({
        "test": "5.5_reviewer_b_round4_counterexample1_cyst_change_and_unanchored_rewrite_rejected",
        "passed": True,
        "ce1_reason": prov_ce1["verified_o_leaks"][0]["reason"],
        "mixed_comma_reason": prov_mix["verified_o_leaks"][0]["reason"],
    })

    # 5.6 Reviewer B Round-4 Counterexample 2: non-tone retry feedback leaks ZERO unseen finding suffix & satisfies invariance
    sc_ce2_base = copy.deepcopy(sc11)
    sc_ce2_base["exams"][1]["finding"] = "左髋关节间隙明显狭窄伴软骨下骨质硬化和局部关节面凹陷，另见右侧少量关节积液。"
    sc_ce2_base["exams"][1]["result_hm"] = "11:00"
    sp_ce2_base = eng.build_v04_schedule(p11, sc_ce2_base)

    sc_ce2_mut = copy.deepcopy(sc_ce2_base)
    sc_ce2_mut["exams"][1]["finding"] = "左髋关节间隙明显狭窄伴软骨下骨质硬化和局部关节面凹陷，另见股骨头塌陷5mm伴半脱位。"
    sc_ce2_mut["exams"][1]["result_hm"] = "16:45"
    sc_ce2_mut["exams"][2]["finding"] = "双侧髋关节广泛骨髓水肿伴关节腔大量积液。"
    sp_ce2_mut = eng.build_v04_schedule(p11, sc_ce2_mut)

    hr_ce2_prefix_leak = hr11_ok.replace(
        "专科情况：左髋部压痛明显，活动受限。",
        "专科情况：左髋部压痛明显，左髋关节间隙明显狭窄伴软骨下骨质硬化和局部关节面凹陷。",
    )
    fl_ce2, dg_ce2 = eng.inspect_doc_clean(sp_ce2_base[0], hr_ce2_prefix_leak, p11, sc_ce2_base)
    prov_ce2 = dg_ce2["oracle_o_provenance"]
    assert "oracle_O" in fl_ce2, fl_ce2
    assert ["E2", "6-gram"] in prov_ce2["raw_o_hits"], prov_ce2
    assert "另见右侧少量关节积液" in prov_ce2["verified_o_leaks"][0]["audit_hidden_finding"], prov_ce2
    assert "另见右侧少量关节积液" not in prov_ce2["verified_o_leaks"][0]["candidate_excerpt"], prov_ce2
    joined_hints = " | ".join(dg_ce2["retry_hints"])
    assert "左髋关节间隙明显狭窄伴软骨下骨质硬化和局部关节面凹陷" in joined_hints, joined_hints
    assert "另见右侧少量关节积液" not in joined_hints, joined_hints
    assert "晚于当前文书" in joined_hints and "早于当前文书" not in joined_hints, joined_hints
    assert "11:00" not in joined_hints, joined_hints

    class _ProbeRetryClient:
        def __init__(self):
            self.retry_prompts = []

        def generate(self, **kwargs):
            user_msg = kwargs["messages"][-1]["content"]
            if "上轮被质控退回的原因" in user_msg:
                self.retry_prompts.append(user_msg)
            if "请撰写【入院记录】" in user_msg:
                if "上轮被质控退回的原因" in user_msg:
                    return {"text": hr11_ok}
                return {"text": hr_ce2_prefix_leak}
            if "请撰写【出院记录】" in user_msg:
                return {"text": clean_docs11[-1]["text"]}
            return {
                "text": (
                    "2025-05-19 09:00 病程记录\n年龄：82岁　体重：65.0kg　科室：脊柱外科\n"
                    "患者神志清楚，饮食及睡眠平稳，生命体征：体温36.6℃，脉搏80次/分，呼吸19次/分，血压128/78mmHg。"
                    "今日继续观察左髋部疼痛变化，并按当前医嘱规律口服降糖药物与落实免负重康复制动支持措施。"
                )
            }

    pcli_base = _ProbeRetryClient()
    pcli_mut = _ProbeRetryClient()
    eng.compile_gated_stay_detailed(pcli_base, p11, sc_ce2_base, seed=20261128, specs=sp_ce2_base, max_doc_tries=4)
    eng.compile_gated_stay_detailed(pcli_mut, p11, sc_ce2_mut, seed=20261128, specs=sp_ce2_mut, max_doc_tries=4)
    assert len(pcli_base.retry_prompts) == 1 and len(pcli_mut.retry_prompts) == 1
    assert "另见右侧少量关节积液" not in pcli_base.retry_prompts[0]
    assert "另见股骨头塌陷5mm" not in pcli_mut.retry_prompts[0]
    assert pcli_base.retry_prompts[0] == pcli_mut.retry_prompts[0]
    cases.append({
        "test": "5.6_reviewer_b_round4_counterexample2_retry_hint_zero_hidden_leak_and_invariance",
        "passed": True,
        "retry_prompt_byte_equal_under_future_mutation": True,
    })

    # 5.7 Direct content check on sealed v042_pilot16_20261124/sampled_profiles.jsonl
    cand_ref_paths = [
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "v042_pilot16_20261124", "sampled_profiles.jsonl"),
        "/home/weify/pyt/product/s5_r2/generated/v042_pilot16_20261124/sampled_profiles.jsonl",
    ]
    found_ref = next((rp for rp in cand_ref_paths if os.path.exists(rp)), None)
    ref_sha = None
    stats_content_equal = None
    if found_ref:
        with open(found_ref, "rb") as rf:
            ref_sha = hashlib.sha256(rf.read()).hexdigest()
        with open(found_ref, encoding="utf-8") as rf:
            ref_rows = [json.loads(ln) for ln in rf if ln.strip()]
        assert len(ref_rows) == 16
        assert [r["admission_id"] for r in ref_rows] == [f"V042A-20261128-{i:05d}" for i in range(16)]
        stats_cand = "/home/weify/pyt/product/derived/m2_f27_v021/stats_v021.json"
        if os.path.exists(stats_cand):
            with open(stats_cand, encoding="utf-8") as sf:
                st_obj = json.load(sf)
            resamp = eng.sample_macro_profiles(st_obj, n=16, seed=20261128, id_prefix="V042A", stratify=True)
            assert resamp == ref_rows
            stats_content_equal = True
    cases.append({
        "test": "5.7_archived_16_profiles_content_integrity_check",
        "passed": True,
        "ref_profiles_found": bool(found_ref),
        "ref_profiles_sha256": ref_sha,
        "resampled_16_exact_content_equal": stats_content_equal,
    })

    return {"passed_count": len(cases), "total_count": len(cases), "cases": cases}


def run_v045_slim_de_overfitting_tests():
    """Verify v0.4.5-slim removes observed false positives while preserving true causal gates."""
    cases = []

    # 6.1 Diagnostic plan/order clauses must not trigger future_structured_exam_leak; real leaks must still fire
    p_hf = make_adult_profile(idx=30, surgical=False, los=5)
    p_hf.update(primary_dx_raw="慢性心功能不全急性加重", dept="心内科一区")
    sc_hf = make_valid_adult_script(los=5, surgical=False)
    sc_hf["exams"] = [
        {"id": "E1", "name": "血常规", "kind": "检验", "exam_status": "normal_exclusion", "order_day": 0, "order_hm": "09:40", "result_day": 0, "result_hm": "10:30", "pending_at_discharge": False, "finding": "白细胞计数6.8×10^9/L，正常。", "clinical_response": "无感染表现。"},
        {"id": "E2", "name": "胸部CT平扫", "kind": "影像", "exam_status": "normal_exclusion", "order_day": 0, "order_hm": "10:00", "result_day": 1, "result_hm": "09:00", "pending_at_discharge": False, "finding": "双肺纹理清晰，未见渗出影或实变影。", "clinical_response": "排除肺部感染。"},
        {"id": "E3", "name": "超声心动图", "kind": "影像", "exam_status": "abnormal_diagnostic", "order_day": 0, "order_hm": "10:10", "result_day": 1, "result_hm": "10:00", "pending_at_discharge": False, "finding": "左室扩大，左室射血分数35%，室壁运动减弱。", "clinical_response": "确诊慢性心功能不全急性加重。"},
        {"id": "E4", "name": "BNP测定", "kind": "检验", "exam_status": "abnormal_secondary", "order_day": 0, "order_hm": "09:45", "result_day": 0, "result_hm": "10:30", "pending_at_discharge": False, "finding": "BNP 890 pg/mL。", "clinical_response": "提示心衰。"},
    ]
    sc_hf["diagnosis_plan"] = {
        "trajectory": "疑似->确诊",
        "primary_dx_full": "慢性心功能不全急性加重",
        "admit_state": "疑似",
        "discharge_state": "确诊",
        "prior_evidence_source": "",
        "confirm_exam_id": "E3",
        "confirm_basis": "超声心动图示左室射血分数35%，符合慢性心功能不全急性加重",
        "secondary_diagnoses": [{"name": "高血压", "source": "pre_existing", "at_admission": True, "exam_id": None, "basis": "既往高血压病史5年"}],
        "differentials": [{"name": "肺部感染", "reason": "气短鉴别", "status": "excluded_inpatient", "exclude_exam_id": "E2", "exclude_basis": "胸部CT平扫双肺纹理清晰，未见渗出影或实变影，排除肺部感染"}],
    }
    sc_hf["treatments"]["medications"] = [sc_hf["treatments"]["medications"][2]]
    sc_hf["treatments"]["supportive_actions"] = [sc_hf["treatments"]["supportive_actions"][0]]
    sc_hf = eng.validate_and_normalize_script(sc_hf, p_hf)
    eng.audit_script_plausibility(sc_hf, p_hf)
    sp_fp = {"doc_type": "first_progress", "doc_type_cn": "首次病程记录", "role": "FP", "day": 0, "time": "11:30", "k": 1}
    plan_txt = (
        "2026-03-10 11:30 年龄：58岁；科室：心内科一区\n"
        "诊疗计划：\n"
        "1. 完善胸部CT平扫及超声心动图检查，以进一步明确心功能状态及排除其他病因。\n"
        "2. 需进一步通过胸部CT平扫明确肺部情况，结合后续超声心动图结果进一步明确诊断。\n"
        "3. 行腰椎MRI检查，明确椎间盘突出程度及神经根受压情况。"
    )
    assert eng._structured_future_exam_hits(sp_fp, plan_txt, sc_hf, profile=p_hf) == [], eng._structured_future_exam_hits(sp_fp, plan_txt, sc_hf, profile=p_hf)
    real_leak_txt = "超声心动图示左室射血分数35%，室壁运动减弱。"
    assert eng._structured_future_exam_hits(sp_fp, real_leak_txt, sc_hf, profile=p_hf), "Real LVEF leak must still fire!"
    cases.append({"test": "6.1_plan_order_clauses_unblocked_while_real_future_leak_blocked", "passed": True})

    # 6.2 Prenatal checkup phrasing anchored vs unanchored numeric leak rejected
    p_prom = make_adult_profile(idx=31, surgical=False, sex="女", age=32.0, los=5)
    p_prom.update(primary_dx_raw="胎膜早破", dept="产科一区", pregnant=True, gest_weeks=37)
    sc_prom = make_valid_adult_script(los=5, surgical=False)
    sc_prom["hpi"] = "患者停经37周，昨日凌晨5时出现阴道流液。孕期有规律产检，近期发现空腹血糖偏高，诊断为妊娠期糖尿病，未规范治疗。"
    sc_prom["chief_complaint"] = "停经37周，阴道流液1天"
    sc_prom["exams"] = [
        {"id": "E1", "name": "空腹血糖", "kind": "检验", "exam_status": "abnormal_secondary", "order_day": 0, "order_hm": "09:40", "result_day": 0, "result_hm": "10:30", "pending_at_discharge": False, "finding": "空腹血糖8.2mmol/L", "clinical_response": "控制血糖"},
        {"id": "E2", "name": "产科B超", "kind": "影像", "exam_status": "normal_exclusion", "order_day": 0, "order_hm": "10:00", "result_day": 0, "result_hm": "11:00", "pending_at_discharge": False, "finding": "羊水指数正常，未见明显异常", "clinical_response": "继续观察"},
        {"id": "E3", "name": "阴道羊水检测", "kind": "检验", "exam_status": "abnormal_diagnostic", "order_day": 0, "order_hm": "10:10", "result_day": 0, "result_hm": "11:20", "pending_at_discharge": False, "finding": "pH值>7.0，证实胎膜早破", "clinical_response": "明确胎膜早破"},
        {"id": "E4", "name": "尿常规", "kind": "检验", "exam_status": "normal_exclusion", "order_day": 0, "order_hm": "10:15", "result_day": 0, "result_hm": "11:30", "pending_at_discharge": False, "finding": "未见白细胞及细菌，排除感染", "clinical_response": "无尿路感染"},
    ]
    sc_prom["diagnosis_plan"] = {
        "trajectory": "疑似->确诊", "primary_dx_full": "胎膜早破", "admit_state": "疑似", "discharge_state": "确诊",
        "prior_evidence_source": "", "confirm_exam_id": "E3", "confirm_basis": "阴道羊水检测证实胎膜早破",
        "secondary_diagnoses": [{"name": "妊娠期糖尿病", "source": "pre_existing", "at_admission": True, "exam_id": None, "basis": "孕期产检发现空腹血糖偏高"}],
        "differentials": [{"name": "尿路感染", "reason": "鉴别漏尿", "status": "excluded_inpatient", "exclude_exam_id": "E4", "exclude_basis": "尿常规未见白细胞及细菌，排除尿路感染"}],
    }
    sc_prom["treatments"]["medications"] = [sc_prom["treatments"]["medications"][0]]
    sc_prom["treatments"]["supportive_actions"] = [sc_prom["treatments"]["supportive_actions"][0]]
    sc_prom = eng.validate_and_normalize_script(sc_prom, p_prom)
    hr_sp_prom = eng.build_v04_schedule(p_prom, sc_prom)[0]
    spec_draft_prom = eng.oracle_draft_for_spec(p_prom, sc_prom, hr_sp_prom)
    hr_prom_ok = (
        "主诉：停经37周，阴道流液1天\n"
        "现病史：患者停经37周，昨日凌晨5时出现阴道流液。孕期有规律产检，近期发现空腹血糖偏高，诊断为妊娠期糖尿病，未规范治疗。\n"
        "既往史：无特殊。\n个人史与家族史：无特殊。\n"
        "体格检查：体温36.6℃，脉搏80次/分，呼吸19次/分，血压128/78mmHg。\n"
        "专科情况：阴道可见少量清亮液体流出。\n辅助检查：入院完善中。\n入院诊断：1、胎膜早破（疑似，尚在排查中）；2、妊娠期糖尿病。"
    )
    prov_prom_ok = eng.verify_oracle_o_provenance(hr_sp_prom, hr_prom_ok, p_prom, sc_prom, spec_draft_prom)
    assert prov_prom_ok["has_verified_leak"] is False, prov_prom_ok
    hr_prom_leak_num = hr_prom_ok.replace("近期发现空腹血糖偏高", "近期查空腹血糖8.2mmol/L")
    prov_prom_bad = eng.verify_oracle_o_provenance(hr_sp_prom, hr_prom_leak_num, p_prom, sc_prom, spec_draft_prom)
    assert prov_prom_bad["has_verified_leak"] is True, prov_prom_bad
    cases.append({"test": "6.2_prenatal_checkup_attributed_and_unanchored_num_rejected", "passed": True})

    # 6.3 Reference-range confirm + anatomical negative exclusion + spectrum threshold exclusion pass
    p_ami = make_adult_profile(idx=32, surgical=False, los=5)
    p_ami.update(primary_dx_raw="急性下壁心肌梗死", dept="心内科一区")
    sc_ami = make_valid_adult_script(los=5, surgical=False)
    sc_ami["exams"] = [
        {"id": "E1", "name": "心电图", "kind": "功能", "exam_status": "abnormal_diagnostic", "order_day": 0, "order_hm": "09:40", "result_day": 0, "result_hm": "09:50", "pending_at_discharge": False, "finding": "II、III、aVF导联ST段抬高0.3mV", "clinical_response": "启动急诊处理"},
        {"id": "E2", "name": "肌钙蛋白I", "kind": "检验", "exam_status": "abnormal_diagnostic", "order_day": 0, "order_hm": "09:45", "result_day": 0, "result_hm": "11:00", "pending_at_discharge": False, "finding": "肌钙蛋白I 12.5 ng/mL（正常值<0.04 ng/mL）", "clinical_response": "确诊心梗"},
        {"id": "E3", "name": "血常规", "kind": "检验", "exam_status": "normal_exclusion", "order_day": 0, "order_hm": "09:50", "result_day": 0, "result_hm": "10:30", "pending_at_discharge": False, "finding": "白细胞计数8.2×10^9/L，中性粒细胞比例68%", "clinical_response": "无感染"},
        {"id": "E4", "name": "腹部超声", "kind": "影像", "exam_status": "normal_exclusion", "order_day": 0, "order_hm": "10:15", "result_day": 0, "result_hm": "12:00", "pending_at_discharge": False, "finding": "阑尾未见肿大，周围无渗出", "clinical_response": "排除阑尾炎"},
    ]
    sc_ami["diagnosis_plan"] = {
        "trajectory": "疑似->确诊", "primary_dx_full": "急性下壁心肌梗死", "admit_state": "疑似", "discharge_state": "确诊",
        "prior_evidence_source": "", "confirm_exam_id": "E2", "confirm_basis": "肌钙蛋白I显著升高及ST段抬高确诊急性下壁心肌梗死",
        "secondary_diagnoses": [{"name": "高血压", "source": "pre_existing", "at_admission": True, "exam_id": None, "basis": "既往高血压病史5年"}],
        "differentials": [
            {"name": "不稳定型心绞痛", "reason": "胸痛鉴别", "status": "excluded_inpatient", "exclude_exam_id": "E2", "exclude_basis": "肌钙蛋白I显著升高，不支持不稳定型心绞痛"},
            {"name": "急性阑尾炎", "reason": "腹痛放射鉴别", "status": "excluded_inpatient", "exclude_exam_id": "E4", "exclude_basis": "腹部超声未见阑尾肿大或周围渗出，排除急性阑尾炎"},
        ],
    }
    sc_ami["treatments"]["medications"] = [sc_ami["treatments"]["medications"][2]]
    sc_ami["treatments"]["supportive_actions"] = [sc_ami["treatments"]["supportive_actions"][0]]
    sc_ami_norm = eng.validate_and_normalize_script(sc_ami, p_ami)
    eng.audit_script_plausibility(sc_ami_norm, p_ami)

    # Also verify DWI infarction excluding TIA passes
    p_cva = make_adult_profile(idx=33, surgical=False, los=5)
    sc_cva = copy.deepcopy(sc_ami)
    sc_cva["exams"][1] = {"id": "E2", "name": "头颅MRI-DWI", "kind": "影像", "exam_status": "abnormal_diagnostic", "order_day": 0, "order_hm": "10:00", "result_day": 1, "result_hm": "09:00", "pending_at_discharge": False, "finding": "左侧基底节区急性梗死灶，ADC图低信号", "clinical_response": "确诊脑梗死"}
    sc_cva["diagnosis_plan"] = {
        "trajectory": "疑似->确诊", "primary_dx_full": "脑梗死", "admit_state": "疑似", "discharge_state": "确诊",
        "prior_evidence_source": "", "confirm_exam_id": "E2", "confirm_basis": "头颅MRI-DWI示左侧基底节区急性梗死灶",
        "secondary_diagnoses": [{"name": "高血压", "source": "pre_existing", "at_admission": True, "exam_id": None, "basis": "既往高血压病史5年"}],
        "differentials": [{"name": "短暂性脑缺血发作（TIA）", "reason": "症状持续鉴别", "status": "excluded_inpatient", "exclude_exam_id": "E2", "exclude_basis": "头颅MRI-DWI显示急性梗死灶，符合脑梗死，不符合TIA"}],
    }
    eng.validate_and_normalize_script(sc_cva, p_cva)
    cases.append({"test": "6.3_ref_range_troponin_and_spectrum_exclusions_pass", "passed": True})

    return {"passed_count": len(cases), "total_count": len(cases), "cases": cases}


def main():
    suite1 = run_contract_and_counterexample_tests()
    suite2 = run_prompt_invariance_tests()
    suite3 = run_mock_abc_ablation_test()
    suite4 = run_reviewer_b_round2_regression_tests()
    suite5 = run_reviewer_b_round3_v043_tests()
    suite6 = run_v045_slim_de_overfitting_tests()
    eng_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "v04_hybrid_engine.py")
    test_path = os.path.abspath(__file__)
    with open(eng_path, "rb") as fe, open(test_path, "rb") as ft:
        eng_sha = hashlib.sha256(fe.read()).hexdigest()
        test_sha = hashlib.sha256(ft.read()).hexdigest()

    report = {
        "engine_version": eng.V04_VERSION,
        "provenance_verifier_version": eng.PROVENANCE_VERIFIER_VERSION,
        "engine_sha256": eng_sha,
        "test_suite_sha256": test_sha,
        "suite1_contract_and_counterexamples": suite1,
        "suite2_prompt_invariance": suite2,
        "suite3_mock_abc_ablation_ledger": suite3,
        "suite4_reviewer_b_round2_regressions": suite4,
        "suite5_reviewer_b_round3_and_round4_regressions": suite5,
        "suite6_v045_slim_de_overfitting": suite6,
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(
        f"V045_SUITE_ALL_PASS suite1={suite1['passed_count']}/{suite1['total_count']} "
        f"suite2={suite2['passed_count']}/{suite2['total_count']} "
        f"suite4={suite4['passed_count']}/{suite4['total_count']} "
        f"suite5={suite5['passed_count']}/{suite5['total_count']} "
        f"suite6={suite6['passed_count']}/{suite6['total_count']} "
        f"suite3_condC=all:{suite3['conditions']['cond_C_gated']['n_all_candidates']},"
        f"first_clean:{suite3['conditions']['cond_C_gated']['n_first_try_clean']},"
        f"retry_rec:{suite3['conditions']['cond_C_gated']['n_retry_recovered']},"
        f"gate_rej:{suite3['conditions']['cond_C_gated']['n_gate_rejected']},"
        f"del:{suite3['conditions']['cond_C_gated']['n_delivered']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
