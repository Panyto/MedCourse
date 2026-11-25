# -*- coding: utf-8 -*-
"""Unit, counterexample, and causal prompt-invariance tests for v0.5.0-core."""
import copy
import hashlib
import json
import os
import random
import re
import unittest

from s5_common import setup_paths

setup_paths()

from medcourse import kb  # noqa: E402
import v04_hybrid_engine as v04  # noqa: E402
import v05_hybrid_engine as eng  # noqa: E402


def _make_adult_profile(idx=1, sex="男", age=52.0, los=6, surgical=False, dx="急性轻症胰腺炎", dept="消化内科一区", proc=None):
    return {
        "admission_id": f"V05T-20261205-{idx:05d}",
        "idx": idx,
        "admit_date": eng.planner.fictional_date(f"V05T-20261205-{idx:05d}"),
        "sex": sex,
        "age": age,
        "age_text": eng.planner.age_text(age),
        "dept": dept,
        "primary_dx_raw": dx,
        "code3": "K85",
        "pregnant": False,
        "gest_weeks": None,
        "los": los,
        "surgical": surgical,
        "suggested_procedure": proc,
        "clean_comorbidities": ["高血压"],
        "stratum": "acute_critical" if not surgical else "surgery",
    }


def _make_base_script(profile, surgical=False, proc_name="腹腔镜阑尾切除术", do_day=1):
    los = int(profile["los"])
    vh = eng._sample_personalized_vitals_hint(profile)
    ad, dc = vh["admit"], vh["discharge"]
    daily = []
    for d in range(los + 1):
        v = dc if d == los else ad
        daily.append({
            "day": d,
            "obs_hm": "09:30" if d == 0 else "08:30",
            "T": v["T"],
            "P": v["P"],
            "R": v["R"],
            "SBP": v["SBP"],
            "DBP": v["DBP"],
            "bedside_symptoms_signs": (
                f"第{d}天术后切口干洁" if (surgical and d >= do_day and d > 0)
                else ("体温平稳，腹痛明显缓解" if d == los else "神志清楚，症状可耐受，查体客观一致")
            ),
        })
    if surgical:
        # Ensure surgery day 08:30 pre-op observation is strictly pre-op!
        daily[do_day]["bedside_symptoms_signs"] = "术前生命体征平稳，准备按计划手术"
    return {
        "dept": profile["dept"],
        "weight_kg": None if float(profile["age"]) >= 14.0 else 18.0,
        "chief_complaint": "腹痛伴恶心1天",
        "hpi": "患者1天前无明显诱因出现持续性上腹痛，伴恶心、呕吐1次，无外伤史，遂来我院就诊收入院。",
        "past_history": "既往高血压病史5年，最高血压158/94mmHg，规律口服氨氯地平控制，无药物过敏史。" if float(profile["age"]) >= 14.0 else "既往体健，按期接种疫苗，否认药物及食物过敏史。",
        "personal_family_history": (
            "久居本地，无吸烟饮酒史，家族无特殊遗传病史。"
            if float(profile["age"]) >= 14.0
            else "足月顺产，喂养正常，生长发育良好，家族无特殊遗传病史。"
        ),
        "general_pe": f"神志清楚，呼吸平稳，双肺未闻及明显干湿啰音，心律齐，心率{ad['P']}次/分，腹部查体客观描述完整。",
        "specialty_pe": "上腹部轻度压痛，无反跳痛及肌紧张，Murphy征阴性，肠鸣音正常。",
        "diagnosis_plan": {
            "trajectory": "疑似->确诊",
            "primary_dx_full": profile["primary_dx_raw"],
            "admit_state": "疑似",
            "discharge_state": "确诊",
            "prior_evidence_source": "",
            "confirm_exam_id": "E2",
            "confirm_basis": "血淀粉酶显著升高超过正常上限3倍及腹部影像支持确诊",
            "secondary_diagnoses": [
                {"name": "高血压", "source": "pre_existing", "at_admission": True, "exam_id": None, "basis": "既往高血压病史5年，最高158/94mmHg"},
            ],
            "differentials": [
                {"name": "急性胆囊炎", "reason": "上腹痛鉴别", "status": "clinical_distinction", "exclude_exam_id": None, "exclude_basis": "临床无右上腹Murphy征及胆囊壁增厚表现"},
            ],
        },
        "exams": [
            {"id": "E1", "name": "血常规", "kind": "检验", "exam_status": "abnormal_secondary", "order_day": 0, "order_hm": "09:40", "result_day": 0, "result_hm": "10:20", "pending_at_discharge": False, "finding": "白细胞计数9.8×10^9/L", "clinical_response": "轻度应激升高"},
            {"id": "E2", "name": "血清淀粉酶", "kind": "检验", "exam_status": "abnormal_diagnostic", "order_day": 0, "order_hm": "09:40", "result_day": 1, "result_hm": "08:30", "pending_at_discharge": False, "finding": "血清淀粉酶 520 U/L（参考值<115 U/L）", "clinical_response": "超过上限3倍，确诊胰腺炎"},
            {"id": "E3", "name": "肝胆胰脾超声", "kind": "影像", "exam_status": "normal_exclusion", "order_day": 0, "order_hm": "10:00", "result_day": 1, "result_hm": "09:30", "pending_at_discharge": False, "finding": "胰腺轻度肿大，胆囊未见结石影或壁增厚", "clinical_response": "无胆源性结石梗阻"},
            {"id": "E4", "name": "复查血常规及血清淀粉酶", "kind": "检验", "exam_status": "abnormal_secondary", "order_day": min(2, max(1, los - 1)), "order_hm": "08:00", "result_day": min(2, max(1, los - 1)), "result_hm": "10:30", "pending_at_discharge": False, "finding": "白细胞计数7.4×10^9/L，血清淀粉酶138 U/L，较入院明显回落", "clinical_response": "炎症及胰酶回落，逐步恢复低脂流质饮食"},
        ],
        "treatments": {
            "medications": [
                {"name": "奥美拉唑", "dose": "40mg", "route": "静滴", "freq": "qd", "basis_type": "empiric_admission", "trigger_exam_id": None, "decide_day": 0, "decide_hm": "09:45", "start_day": 0, "start_hm": "10:00", "stop_day": 3, "stop_hm": "09:00", "indication": "抑酸减少胰液分泌", "discharge_med": False},
                {"name": "氨氯地平", "dose": "5mg", "route": "口服", "freq": "qd", "basis_type": "chronic_continuation", "trigger_exam_id": None, "decide_day": 0, "decide_hm": "09:45", "start_day": 0, "start_hm": "10:00", "stop_day": None, "stop_hm": None, "indication": "控制既往高血压", "discharge_med": True},
                {"name": "多潘立酮", "dose": "10mg", "route": "口服", "freq": "tid", "basis_type": "symptom_or_exam_trigger", "trigger_exam_id": "E2", "decide_day": 1, "decide_hm": "09:00", "start_day": 1, "start_hm": "10:00", "stop_day": los, "stop_hm": "09:00", "indication": "改善腹胀恶心", "discharge_med": True},
            ],
            "supportive_actions": [
                {"action": "暂禁食补液，好转后逐步过渡至低脂流质饮食", "basis_type": "empiric_admission", "trigger_exam_id": None, "decide_day": 0, "decide_hm": "09:45", "start_day": 0, "start_hm": "10:00", "stop_day": None, "stop_hm": None},
            ],
            "surgery": None if not surgical else {
                "name": proc_name,
                "do_day": do_day,
                "plan_decide_day": 0,
                "plan_decide_hm": "15:00",
                "preop_trigger_exam_id": None,
                "pre_hm": "09:00",
                "planned_op_start_hm": "10:00",
                "planned_op_end_hm": "11:30",
                "op_start_hm": "10:15",
                "op_end_hm": "11:15",
                "post_hm": "15:00",
                "anesthesia": "全身麻醉",
                "preop_eval": "心肺及凝血评估达标，具备手术指征。",
                "intraop_detail": "顺利实施手术，出血约15ml，无并发症。",
                "has_drain": False,
                "has_pathology": False,
                "postop_plan": "补液抗炎镇痛及早期下床。",
            },
        },
        "daily_states": daily,
    }


def _assert_raises_substr(fn, substr, msg):
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        if substr in str(exc):
            return
        raise AssertionError(f"{msg}: expected {substr!r}, got {exc!r}") from exc
    raise AssertionError(f"{msg}: expected error containing {substr!r}, but succeeded")


def run_all_tests():
    passed = []

    # T1: DS medication history never shows '暂未用药' when meds administered; gate catches false denial
    p1 = _make_adult_profile(idx=1, los=7)
    s1 = eng.validate_and_normalize_script(_make_base_script(p1), p1)
    eng.audit_script_plausibility(s1, p1)
    specs1 = eng.build_v04_schedule(p1, s1)
    vis_ds = eng.compile_visible_context(p1, s1, specs1[-1], visibility_mode="causal", prior_specs=specs1[:-1])
    prompt_ds = eng._build_doc_prompt(p1, s1, specs1[-1], vis_ds, eng.compile_verified_memory(p1, s1, specs1[:-1]))
    assert "暂未用药" not in prompt_ds, prompt_ds
    assert "奥美拉唑" in prompt_ds and "多潘立酮" in prompt_ds and "氨氯地平" in prompt_ds
    assert "高血压" in prompt_ds
    bad_ds_txt = "入院情况：...\n入院诊断：急性轻症胰腺炎\n诊疗经过：住院期间未使用任何治疗性药物，予拟明日出院。\n出院诊断：急性轻症胰腺炎\n出院情况：平稳，拟明日出院。\n出院医嘱：低脂饮食。" + "补足字符长度" * 10
    fails_ds, _ = eng.inspect_doc_clean(specs1[-1], bad_ds_txt, p1, s1)
    assert "ds_false_no_med_claim" in fails_ds and "ds_says_tomorrow_discharge" in fails_ds, fails_ds
    passed.append("T1_ds_med_history_and_tomorrow_discharge_fixed")

    # T2: Newly started vs continuing med lifecycle + Z51 '术后辅助化疗' allowed for nonsurgical stay
    vis_sup = eng.compile_visible_context(p1, s1, specs1[2], visibility_mode="causal", prior_specs=specs1[:2])
    assert any("多潘立酮" in m for m in vis_sup["decided_pending_meds"]), vis_sup
    assert any("氨氯地平" in m and "延续" in m for m in vis_sup["active_meds"]), vis_sup["active_meds"]
    vis_d3 = eng.compile_visible_context(p1, s1, specs1[3], visibility_mode="causal", prior_specs=specs1[:3])
    assert any("多潘立酮" in m and "新启用" in m for m in vis_d3["active_meds"]), vis_d3["active_meds"]
    assert any("氨氯地平" in m and "延续" in m for m in vis_d3["active_meds"]), vis_d3["active_meds"]
    p_z51 = _make_adult_profile(idx=2, sex="女", los=4, surgical=False, dx="结肠恶性肿瘤术后辅助化学治疗", dept="肿瘤内科一区")
    s_z51 = copy.deepcopy(_make_base_script(p_z51))
    s_z51["diagnosis_plan"] = {
        "trajectory": "确诊->确诊", "primary_dx_full": "结肠恶性肿瘤术后辅助化学治疗",
        "admit_state": "确诊", "discharge_state": "确诊", "prior_evidence_source": "外院结肠癌根治术后病理分期III期",
        "confirm_exam_id": None, "confirm_basis": "外院术后病理明确",
        "secondary_diagnoses": [], "differentials": [{"name": "骨髓抑制", "reason": "化疗前评估", "status": "clinical_distinction", "exclude_exam_id": None, "exclude_basis": "血常规三系正常"}],
    }
    s_z51["exams"] = [s_z51["exams"][0], s_z51["exams"][1], s_z51["exams"][2]]
    s_z51["exams"][1]["exam_status"] = "normal_exclusion"
    s_z51["exams"][1]["finding"] = "CEA 2.1 ng/mL，在正常参考范围。"
    s_z51["treatments"]["medications"] = [
        {"name": "奥沙利铂", "dose": "130mg/m2", "route": "静滴", "freq": "d1", "basis_type": "empiric_admission", "trigger_exam_id": None, "decide_day": 0, "decide_hm": "10:00", "start_day": 1, "start_hm": "09:00", "stop_day": 1, "stop_hm": "15:00", "indication": "术后辅助化疗", "discharge_med": False},
    ]
    eng.validate_and_normalize_script(s_z51, p_z51)
    sp_z51 = eng.build_v04_schedule(p_z51, s_z51)
    z51_txt = "2026-03-10 09:30 主诉：结肠癌术后要求第3周期术后辅助化疗1天。\n现病史：外院结肠恶性肿瘤术后恢复良好，无切口渗液及发热，今日入院行术后辅助化疗。" + "补充记录内容" * 12
    z51_fails, _ = eng.inspect_doc_clean(sp_z51[0], z51_txt, p_z51, s_z51)
    assert "nonsurg_postop_word" not in z51_fails, z51_fails
    passed.append("T2_med_lifecycle_and_z51_postop_chemo_safe")

    # T3: Pre-op daily_states & PRE incision leak blocked; Day-0 POST '术后第1天' blocked; Day-k mismatch blocked
    p_surg = _make_adult_profile(idx=3, los=6, surgical=True, dx="急性化脓性阑尾炎伴腹膜炎", dept="胃肠外科一区", proc="腹腔镜阑尾切除术")
    s_surg = _make_base_script(p_surg, surgical=True, proc_name="腹腔镜阑尾切除术", do_day=1)
    s_surg["treatments"]["medications"].append(
        {"name": "甲硝唑", "dose": "0.5g", "route": "静滴", "freq": "q8h", "basis_type": "empiric_admission", "trigger_exam_id": None, "decide_day": 0, "decide_hm": "10:00", "start_day": 0, "start_hm": "10:30", "stop_day": 3, "stop_hm": "09:00", "indication": "覆盖腹腔厌氧菌感染", "discharge_med": False}
    )
    eng.validate_and_normalize_script(s_surg, p_surg)
    sp_surg = eng.build_v04_schedule(p_surg, s_surg)
    pre_sp = next(s for s in sp_surg if s["role"] == "PRE")
    post_sp = next(s for s in sp_surg if s["role"] == "POST")
    vis_post = eng.compile_visible_context(p_surg, s_surg, post_sp, visibility_mode="causal")
    assert "手术当日" in vis_post["surg_visible"]["postop_label"]
    f_pre, _ = eng.inspect_doc_clean(pre_sp, "术前小结：患者一般情况好，切口敷料干洁，无渗血渗液，计划行手术治疗。" + "详细评估记录" * 10, p_surg, s_surg)
    assert "preop_postop_leak" in f_pre, f_pre
    f_post_err, _ = eng.inspect_doc_clean(post_sp, "术后首次病程记录\n手术时间：2026-03-11 10:15-11:15\n患者现为术后第1天，生命体征平稳，术后处理措施：术后第2天复查血常规。" + "详细记录" * 10, p_surg, s_surg)
    assert "postop_day_number_mismatch" in f_post_err, f_post_err
    f_post_ok, _ = eng.inspect_doc_clean(post_sp, "术后首次病程记录\n手术时间：2026-03-11 10:15-11:15\n手术当日患者生命体征平稳，术后处理措施：术后第2天复查血常规。" + "详细记录" * 10, p_surg, s_surg)
    assert "postop_day_number_mismatch" not in f_post_ok, f_post_ok
    s_bad_bed = copy.deepcopy(s_surg)
    s_bad_bed["daily_states"][0]["bedside_symptoms_signs"] = "腹部切口敷料干洁"
    _assert_raises_substr(lambda: eng.validate_script_contract(s_bad_bed, p_surg), "CONTRACT_PREOP_BEDSIDE_CONTAMINATION", "preop bedside leak")
    passed.append("T3_preop_incision_and_postop_day0_gates")

    # T4: Appendicitis with peritonitis delayed surgery / missing anaerobic coverage rejected
    s_delay = copy.deepcopy(s_surg)
    s_delay["treatments"]["surgery"]["do_day"] = 2
    _assert_raises_substr(lambda: eng.audit_script_plausibility(s_delay, p_surg), "PLAUSIBILITY_APPENDICITIS_PERITONITIS_DELAYED_SURGERY", "delayed peritonitis")
    s_no_ana = copy.deepcopy(s_surg)
    s_no_ana["treatments"]["medications"] = [m for m in s_no_ana["treatments"]["medications"] if m["name"] != "甲硝唑"]
    _assert_raises_substr(lambda: eng.audit_script_plausibility(s_no_ana, p_surg), "PLAUSIBILITY_PERITONITIS_MISSING_ANAEROBIC_COVERAGE", "missing anaerobic")
    passed.append("T4_appendicitis_peritonitis_urgency_and_anaerobic")

    # T5: Schedule guarantees NHC <= 3-day max gap for all LOS in 4..9 (surgical and nonsurgical)
    for los in range(4, 10):
        for surg_flag in (False, True):
            p_l = _make_adult_profile(idx=10 + los, los=los, surgical=surg_flag, proc="腹腔镜胆囊切除术" if surg_flag else None)
            s_l = _make_base_script(p_l, surgical=surg_flag, do_day=min(2, los - 1))
            sps = eng.build_v04_schedule(p_l, s_l)
            days = sorted({int(x["day"]) for x in sps})
            max_gap = max(b - a for a, b in zip(days[:-1], days[1:]))
            assert max_gap <= 3, f"los={los}, surg={surg_flag}, days={days}, max_gap={max_gap}"
    passed.append("T5_nhc_3day_schedule_max_gap_all_los")

    # T6: Personalized vitals differ from hardcoded 36.6/80/19/128/78 + HR/pulse + febrile checks
    vitals_set = set()
    for i in range(12):
        pp = _make_adult_profile(idx=50 + i, dx=("社区获得性肺炎" if i % 3 == 0 else ("心力衰竭" if i % 3 == 1 else "腰椎间盘突出症")))
        vv = eng._sample_personalized_vitals_hint(pp)["admit"]
        assert (vv["T"], vv["P"], vv["R"], vv["SBP"], vv["DBP"]) != (36.6, 80, 19, 128, 78)
        vitals_set.add((vv["T"], vv["P"], vv["R"], vv["SBP"], vv["DBP"]))
    assert len(vitals_set) >= 10
    s_hr_mis = copy.deepcopy(s1)
    s_hr_mis["general_pe"] = s_hr_mis["general_pe"].replace(f"心率{s_hr_mis['daily_states'][0]['P']}次/分", "心率118次/分")
    _assert_raises_substr(lambda: eng.validate_script_contract(s_hr_mis, p1), "CONTRACT_PE_HR_PULSE_MISMATCH", "HR vs P mismatch")
    s_feb_bad = copy.deepcopy(s1)
    s_feb_bad["daily_states"][1]["T"] = 38.9
    s_feb_bad["daily_states"][1]["bedside_symptoms_signs"] = "患者感咳嗽，体温监测正常，精神可"
    _assert_raises_substr(lambda: eng.validate_script_contract(s_feb_bad, p1), "CONTRACT_FEBRILE_BEDSIDE_CONTRADICTION", "febrile contradiction")
    passed.append("T6_personalized_vitals_and_pe_hr_febrile_checks")

    # T7: Layer 1 coherence fixes (Obstetrics indication, bladder stone lithotripsy, acute neurology, geriatric/outpatient/peritonitis gates)
    assert not eng._profile_eligible({"primary_dx": {"name": "急性阑尾炎", "code3": "K35"}, "age": 96.0, "sex": "女"})
    assert not eng._profile_eligible({"primary_dx": {"name": "言语和语言发育障碍", "code3": "F80"}, "age": 9.0, "sex": "男"})
    assert not eng._profile_eligible({"primary_dx": {"name": "腺样体肥大", "code3": "J35"}, "age": 48.0, "sex": "男"})
    rb_stats = kb.build_b_only_stats()
    rb_profs = eng.sample_macro_profiles(rb_stats, n=16, seed=20261205, id_prefix="V05RB")
    for rp in rb_profs:
        if rp["pregnant"] and rp["surgical"] and "剖宫产" in (rp.get("suggested_procedure") or ""):
            assert any(w in rp["primary_dx_raw"] for w in eng._CS_INDICATION_WORDS), rp
            if float(rp["age"]) < 24.0:
                assert "瘢痕子宫" not in rp["primary_dx_raw"], rp
        if "阑尾炎" in rp["primary_dx_raw"] and "腹膜炎" in rp["primary_dx_raw"]:
            assert rp["surgical"] is True, rp
        assert rp["primary_dx_raw"] not in ("孕39周待产", "脑梗死恢复期"), rp
    # Check postpartum transition & DS gate
    p_ob = next((rp for rp in rb_profs if rp["pregnant"] and rp["surgical"]), None)
    assert p_ob is not None
    s_ob = _make_base_script(p_ob, surgical=True, proc_name=p_ob["suggested_procedure"], do_day=1)
    s_ob["chief_complaint"] = f"停经{p_ob['gest_weeks']}周，下腹阵痛半天"
    s_ob["hpi"] = f"患者停经{p_ob['gest_weeks']}周，既往3年前曾行子宫下段剖宫产术，今因下腹阵痛半天入院待产，无外伤。"
    s_ob["diagnosis_plan"]["primary_dx_full"] = f"孕{p_ob['gest_weeks']}周瘢痕子宫"
    s_ob["exams"][1]["exam_status"] = "abnormal_diagnostic"
    s_ob["exams"][1]["name"] = "产科B超"
    s_ob["exams"][1]["finding"] = "子宫下段肌层连续性欠佳，厚约1.8mm，胎儿足月"
    s_ob["diagnosis_plan"]["confirm_basis"] = "产科B超示子宫下段瘢痕变薄"
    s_ob["treatments"]["medications"] = [m for m in s_ob["treatments"]["medications"] if m["name"] != "多潘立酮"]
    eng.validate_and_normalize_script(s_ob, p_ob)
    sp_ob = eng.build_v04_schedule(p_ob, s_ob)
    vis_ob_ds = eng.compile_visible_context(p_ob, s_ob, sp_ob[-1], visibility_mode="causal", prior_specs=sp_ob[:-1])
    assert "剖宫产术后" in vis_ob_ds["primary_dx_name"]
    bad_ob_ds = "入院情况：...\n入院诊断：孕39周待产\n诊疗经过：已剖宫产分娩。\n出院诊断：孕39周待产\n出院情况：胎心监护正常，一般可。\n出院医嘱：休息。" + "完整内容" * 10
    f_ob, _ = eng.inspect_doc_clean(sp_ob[-1], bad_ob_ds, p_ob, s_ob)
    assert "postpartum_stale_antenatal_dx" in f_ob, f_ob
    passed.append("T7_layer1_coherence_and_postpartum_transition")

    # T8: Clinical checks (male gynecology, tranexamic for DVT, pregnancy NSAID/diazepam, pancreatitis steroid/prophylactic, stroke contralateral/stage, histology/AS/CEA/AFB)
    s_malegyn = copy.deepcopy(s1)
    s_malegyn["exams"][2] = {"id": "E3", "name": "妇科超声", "kind": "影像", "exam_status": "normal_exclusion", "order_day": 0, "order_hm": "10:00", "result_day": 1, "result_hm": "09:30", "pending_at_discharge": False, "finding": "双侧卵巢未见异常", "clinical_response": "无异常"}
    _assert_raises_substr(lambda: eng.validate_script_contract(s_malegyn, p1), "CONTRACT_SEX_ANATOMY_MISMATCH", "male gyn exam")

    s_txa = copy.deepcopy(s1)
    s_txa["treatments"]["medications"].append({"name": "氨甲环酸", "dose": "0.5g", "route": "静滴", "freq": "qd", "basis_type": "postop_routine", "trigger_exam_id": None, "decide_day": 1, "decide_hm": "16:00", "start_day": 1, "start_hm": "16:30", "stop_day": 2, "stop_hm": "09:00", "indication": "预防术后下肢深静脉血栓形成", "discharge_med": False})
    _assert_raises_substr(lambda: eng.audit_script_plausibility(s_txa, p1), "PLAUSIBILITY_HEMOSTATIC_FOR_THROMBOSIS", "TXA for DVT")

    s_nsaid = copy.deepcopy(s_ob)
    s_nsaid["treatments"]["medications"].append({"name": "布洛芬", "dose": "0.3g", "route": "口服", "freq": "bid", "basis_type": "empiric_admission", "trigger_exam_id": None, "decide_day": 0, "decide_hm": "10:00", "start_day": 0, "start_hm": "10:30", "stop_day": 1, "stop_hm": "08:00", "indication": "镇痛", "discharge_med": False})
    _assert_raises_substr(lambda: eng.audit_script_plausibility(s_nsaid, p_ob), "PLAUSIBILITY_PREGNANCY_CONTRAINDICATED_NSAID", "pregnancy NSAID")

    s_dex = copy.deepcopy(s1)
    s_dex["treatments"]["medications"].append({"name": "地塞米松", "dose": "5mg", "route": "静滴", "freq": "qd", "basis_type": "empiric_admission", "trigger_exam_id": None, "decide_day": 0, "decide_hm": "10:00", "start_day": 0, "start_hm": "10:30", "stop_day": 2, "stop_hm": "09:00", "indication": "减轻胰腺水肿", "discharge_med": False})
    _assert_raises_substr(lambda: eng.audit_script_plausibility(s_dex, p1), "PLAUSIBILITY_MILD_PANCREATITIS_NO_STEROID", "mild pancreatitis steroid")

    # Histology without pathology rejected
    p_br = _make_adult_profile(idx=70, sex="女", age=34.0, los=4, surgical=False, dx="右侧乳腺肿物", dept="普通外科一区")
    s_br = _make_base_script(p_br, surgical=False)
    s_br["diagnosis_plan"]["primary_dx_full"] = "右侧乳腺纤维腺瘤"
    s_br["exams"][1] = {"id": "E2", "name": "乳腺超声", "kind": "影像", "exam_status": "abnormal_diagnostic", "order_day": 0, "order_hm": "10:00", "result_day": 1, "result_hm": "09:00", "pending_at_discharge": False, "finding": "右侧乳腺低回声结节，边界清，BI-RADS 3类，符合纤维腺瘤声像图表现", "clinical_response": "建议定期复查"}
    s_br["diagnosis_plan"]["confirm_basis"] = "超声证实右侧乳腺纤维腺瘤"
    _assert_raises_substr(lambda: eng.validate_script_contract(s_br, p_br), "HISTOLOGY_DX_REQUIRES_PATHOLOGY_CONFIRM", "fibroadenoma without pathology")

    # Ipsilateral stroke rejected
    p_st = _make_adult_profile(idx=71, los=7, surgical=False, dx="急性脑梗死", dept="神经内科一区")
    s_st = _make_base_script(p_st, surgical=False)
    s_st["chief_complaint"] = "左侧肢体无力2天"
    s_st["hpi"] = "患者2天前晨起突发左侧肢体无力、持物不稳，急诊入院。"
    s_st["specialty_pe"] = "神志清，NIHSS评分4分，左侧上下肢肌力III级，右侧肢体肌力V级。"
    s_st["exams"][1] = {"id": "E2", "name": "头颅MRI-DWI", "kind": "影像", "exam_status": "abnormal_diagnostic", "order_day": 0, "order_hm": "10:00", "result_day": 1, "result_hm": "09:00", "pending_at_discharge": False, "finding": "左侧基底节区急性脑梗死灶，DWI呈高信号", "clinical_response": "确诊急性脑梗死"}
    s_st["diagnosis_plan"]["primary_dx_full"] = "左侧基底节区脑梗死"
    s_st["diagnosis_plan"]["confirm_basis"] = "头颅MRI-DWI示左侧基底节急性梗死灶"
    _assert_raises_substr(lambda: eng.audit_script_plausibility(s_st, p_st), "PLAUSIBILITY_STROKE_IPSILATERAL_LOCALIZATION", "ipsilateral stroke")
    passed.append("T8_clinical_safety_modality_histology_neuro_gates")

    # T9: Causal prompt invariance under future exam/medication mutation AND format-fair direct_matched prompt
    s1_mut = copy.deepcopy(s1)
    s1_mut["exams"].append({"id": "E9", "name": "腹部增强CT", "kind": "影像", "exam_status": "abnormal_secondary", "order_day": 2, "order_hm": "09:00", "result_day": 3, "result_hm": "16:00", "pending_at_discharge": False, "finding": "见少量盆腔积液 30mm", "clinical_response": "加强监测"})
    s1_mut["treatments"]["medications"].append({"name": "奥曲肽", "dose": "0.1mg", "route": "皮下", "freq": "q8h", "basis_type": "symptom_or_exam_trigger", "trigger_exam_id": "E9", "decide_day": 3, "decide_hm": "16:30", "start_day": 3, "start_hm": "17:00", "stop_day": 5, "stop_hm": "09:00", "indication": "抑制胰液", "discharge_med": False})
    prior_hr = [{"doc_type_cn": "入院记录", "role": "HR", "day_offset": 0, "time": "09:30", "text": "主诉：上腹痛1天。"}]
    p_hr_base = eng._build_doc_prompt(p1, s1, specs1[0], eng.compile_visible_context(p1, s1, specs1[0], "causal", []), [], prior_docs=[])
    p_hr_mut = eng._build_doc_prompt(p1, s1_mut, specs1[0], eng.compile_visible_context(p1, s1_mut, specs1[0], "causal", []), [], prior_docs=[])
    p_fp_base = eng._build_doc_prompt(p1, s1, specs1[1], eng.compile_visible_context(p1, s1, specs1[1], "causal", specs1[:1]), eng.compile_verified_memory(p1, s1, specs1[:1]), prior_docs=prior_hr)
    p_fp_mut = eng._build_doc_prompt(p1, s1_mut, specs1[1], eng.compile_visible_context(p1, s1_mut, specs1[1], "causal", specs1[:1]), eng.compile_verified_memory(p1, s1_mut, specs1[:1]), prior_docs=prior_hr)
    assert p_hr_base == p_hr_mut and p_fp_base == p_fp_mut
    assert "高危胸痛" not in p_fp_base and "现病史：" in p_fp_base and "【已归档前序病历原文" in p_fp_base
    dm_prompt_surg = eng.build_matched_direct_prompt(p_surg, sp_surg)
    assert "术前小结（PRE）须含" in dm_prompt_surg and "手术记录（OP）须含" in dm_prompt_surg and "术后首次病程记录（POST）须含" in dm_prompt_surg
    passed.append("T9_causal_prompt_invariance_and_fair_direct_prompt")

    # T10: Verify MANIFEST.sha256 & v04_hybrid_engine untouched (when MANIFEST present)
    s5_kit_dir = os.path.dirname(os.path.abspath(__file__))
    manifest_path = os.path.join(s5_kit_dir, "MANIFEST.sha256")
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as mf:
            for ln in mf:
                s = ln.strip()
                if not s:
                    continue
                exp_hash, fname = s.split(None, 1)
                fpath = os.path.join(s5_kit_dir, fname.strip())
                with open(fpath, "rb") as ff:
                    got_hash = hashlib.sha256(ff.read()).hexdigest()
                assert got_hash == exp_hash, f"MANIFEST mismatch on {fname}: {got_hash} != {exp_hash}"
        passed.append("T10_manifest_sha256_intact")
    else:
        assert os.path.exists(os.path.join(s5_kit_dir, "v04_hybrid_engine.py"))
        passed.append("T10_manifest_skipped_remote_code_dir_checked")

    # T11: Route A+B kb_v22 pathway matching, middle-dot sanitization, and prompt toggle
    p_ab = _make_adult_profile(idx=88, dx="心力衰竭", dept="心血管内科一区")
    p_ab["use_kb_pathway"] = False
    prompt_a = eng.build_script_prompt(p_ab)
    assert "国家卫健委临床路径规范锚点" not in prompt_a
    p_ab["use_kb_pathway"] = True
    anc_hf = eng.match_kb_pathway_anchor(p_ab)
    assert anc_hf and anc_hf["kb_key"] == "I50"
    prompt_ab = eng.build_script_prompt(p_ab)
    assert "国家卫健委临床路径规范锚点" in prompt_ab and "NT-proBNP/BNP" in prompt_ab and "血钾" in prompt_ab
    assert "\u00b7" not in prompt_ab
    p_n18_early = _make_adult_profile(idx=89, dx="慢性肾脏病3期", dept="肾内科一区")
    anc_ckd = eng.match_kb_pathway_anchor(p_n18_early)
    assert anc_ckd and anc_ckd["kb_key"] == "N18" and "\u00b7" not in json.dumps(anc_ckd, ensure_ascii=False)
    assert not any("内瘘" in x for x in anc_ckd["discharge_criteria"])
    passed.append("T11_kb_v22_pathway_anchor_and_3route_toggle")

    # T12: v0.6.0 prior_chart continuity, standalone OP + Day-0 preop SUP, discharge_med normalization & clinical gates
    assert any(s["day"] == 0 and s["role"] == "SUP" for s in sp_surg), sp_surg
    assert any(s["role"] == "OP" and s["doc_type"] == "operation_note" for s in sp_surg), sp_surg
    raw_dm_op = (
        "===DOC|doc_type=hospital_record|role=HR|day=0|time=09:30|title=入院记录===\n"
        + "主诉：转移性右下腹痛1天。既往否认药物及食物过敏史。查体生命体征平稳，右下腹麦氏点压痛伴反跳痛，无其余特殊异常。\n" * 3
        + "===DOC|doc_type=operation_note|role=OP|day=1|time=11:15|title=手术记录===\n"
        + "手术日期及起止时间：2026-03-11 10:15-11:15。术前诊断：急性化脓性阑尾炎伴腹膜炎。行腹腔镜阑尾切除术，出血约15ml，清点纱布器械无误。\n" * 2
        + "===DOC|doc_type=discharge_summary|role=DS|day=6|time=10:00|title=出院记录===\n"
        + "入院情况：平稳。入院诊断：急性化脓性阑尾炎伴腹膜炎。诊疗经过：行腹腔镜阑尾切除术，术后抗感染好转。出院诊断：同上。出院情况：平稳。出院医嘱：门诊复查。\n" * 2
    )
    parsed_dm, parse_err = eng._parse_matched_direct_stay(raw_dm_op, [])
    assert parse_err is None and any(d["role"] == "OP" and d["doc_type"] == "operation_note" for d in parsed_dm), (parse_err, parsed_dm)

    domp = next(m for m in s1["treatments"]["medications"] if m["name"] == "多潘立酮")
    assert domp["stop_day"] is None and domp["stop_hm"] is None, domp
    bad_ds2 = (
        "入院情况：...\n入院诊断：急性轻症胰腺炎\n诊疗经过：患者住院期间无腹痛，规律抑酸治疗，多潘立酮已停用。\n"
        "出院诊断：急性轻症胰腺炎\n出院情况：一般可，饮食耐受。\n出院医嘱：多潘立酮 10mg 口服 tid 疗程7天。" + "记录详情" * 8
    )
    fails_ds2, _ = eng.inspect_doc_clean(specs1[-1], bad_ds2, p1, s1)
    assert "ds_contradicts_discharge_med" in fails_ds2 and "ds_denies_presenting_symptom" in fails_ds2, fails_ds2

    bad_hr2 = (
        "2026-03-10 09:30 主诉：上腹痛1天。\n现病史：1天前进食后上腹痛。\n既往史：否认高血压糖尿病。\n"
        "体格检查：双下肢无水肿，心肺腹检查详细记录，心率82次/分。\n专科情况：双下肢凹陷性水肿，腹软无反跳痛。" + "详细查体描述" * 10
    )
    fails_hr2, _ = eng.inspect_doc_clean(specs1[0], bad_hr2, p1, s1)
    assert "hr_missing_allergy" in fails_hr2 and "intra_doc_pe_contradiction" in fails_hr2, fails_hr2

    s_cd = copy.deepcopy(s1)
    s_cd["diagnosis_plan"]["differentials"].append(
        {"name": "消化道穿孔", "reason": "上腹剧痛待排", "status": "clinical_distinction", "exclude_exam_id": None, "exclude_basis": "CT未见膈下游离气体"}
    )
    _assert_raises_substr(lambda: eng.validate_script_contract(s_cd, p1), "CONTRACT_CLINICAL_DISTINCTION_CITES_UNREPORTED_EXAM", "clinical_distinction future CT")

    s_inv = copy.deepcopy(s1)
    s_inv["exams"].append({"id": "E8", "name": "肾穿刺活检", "kind": "检查", "exam_status": "abnormal_diagnostic", "order_day": 1, "order_hm": "09:00", "result_day": 3, "result_hm": "15:00", "pending_at_discharge": False, "finding": "系膜增生性改变", "clinical_response": "明确病理"})
    _assert_raises_substr(lambda: eng.validate_script_contract(s_inv, p1), "CONTRACT_NONSURG_INVASIVE_EXAM_WITHOUT_OP_NOTE", "nonsurg biopsy")

    s_dup = copy.deepcopy(s1)
    s_dup["treatments"]["medications"].append(copy.deepcopy(s_dup["treatments"]["medications"][0]))
    _assert_raises_substr(lambda: eng.validate_script_contract(s_dup, p1), "CONTRACT_DUPLICATE_MED_ENTRY", "duplicate med")

    p_ckd_m = _make_adult_profile(idx=91, sex="男", age=65.0, los=5, surgical=False, dx="慢性肾脏病3期", dept="肾内科一区")
    s_ckd_m = copy.deepcopy(_make_base_script(p_ckd_m))
    s_ckd_m["exams"][1] = {"id": "E2", "name": "肾功能", "kind": "检验", "exam_status": "abnormal_diagnostic", "order_day": 0, "order_hm": "09:40", "result_day": 0, "result_hm": "11:00", "pending_at_discharge": False, "finding": "血肌酐 75 μmol/L，eGFR 42 ml/min/1.73m2", "clinical_response": "肾功能评估"}
    s_ckd_m["diagnosis_plan"]["primary_dx_full"] = "慢性肾脏病3期"
    s_ckd_m["diagnosis_plan"]["confirm_basis"] = "血肌酐75μmol/L及eGFR评估"
    _assert_raises_substr(lambda: eng.audit_script_plausibility(s_ckd_m, p_ckd_m), "PLAUSIBILITY_EGFR_FORMULA_OR_STAGE_MISMATCH", "CKD-EPI mismatch")

    p_st2 = _make_adult_profile(idx=92, los=7, surgical=False, dx="急性脑梗死", dept="神经内科一区")
    s_st2 = copy.deepcopy(_make_base_script(p_st2))
    s_st2["chief_complaint"] = "右侧肢体无力2小时"
    s_st2["hpi"] = "患者2小时前突发右侧肢体无力，由家属送急诊收入院，无外伤。"
    s_st2["specialty_pe"] = "神志清，NIHSS评分6分，右侧上下肢肌力III级，左侧V级。"
    s_st2["exams"][1] = {"id": "E2", "name": "头颅MRI-DWI", "kind": "影像", "exam_status": "abnormal_diagnostic", "order_day": 0, "order_hm": "10:00", "result_day": 1, "result_hm": "09:00", "pending_at_discharge": False, "finding": "左侧基底节区急性脑梗死灶", "clinical_response": "明确梗死部位"}
    s_st2["diagnosis_plan"]["primary_dx_full"] = "左侧基底节区脑梗死"
    s_st2["diagnosis_plan"]["confirm_basis"] = "头颅MRI-DWI示左侧基底节急性梗死灶"
    _assert_raises_substr(lambda: eng.audit_script_plausibility(s_st2, p_st2), "PLAUSIBILITY_STROKE_WITHIN_WINDOW_NO_THROMBOLYSIS_DECISION", "stroke 2h window")

    s_vitk = copy.deepcopy(s_ob)
    s_vitk["treatments"]["medications"].append({"name": "维生素K1", "dose": "10mg", "route": "肌注", "freq": "qd", "basis_type": "empiric_admission", "trigger_exam_id": None, "decide_day": 0, "decide_hm": "11:00", "start_day": 0, "start_hm": "11:30", "stop_day": 1, "stop_hm": "09:00", "indication": "预防新生儿出血", "discharge_med": False})
    _assert_raises_substr(lambda: eng.audit_script_plausibility(s_vitk, p_ob), "PLAUSIBILITY_MATERNAL_VITK_FOR_NEWBORN", "maternal VitK1")

    s_nofu = copy.deepcopy(s1)
    s_nofu["exams"] = s_nofu["exams"][:3]
    _assert_raises_substr(lambda: eng.audit_script_plausibility(s_nofu, p1), "PLAUSIBILITY_MISSING_FOLLOWUP_RECHECK_EXAM", "missing Day>=2 followup exam")

    # Full surgical causal prompt sweep across all doc roles (PRE/OP/POST/SUP/DAILY/DS) + Two-tier timestamp decoupling
    for i_sp, sp_i in enumerate(sp_surg):
        vis_i = eng.compile_visible_context(p_surg, s_surg, sp_i, "causal", sp_surg[:i_sp])
        mem_i = eng.compile_verified_memory(p_surg, s_surg, sp_surg[:i_sp])
        pr_i = eng._build_doc_prompt(p_surg, s_surg, sp_i, vis_i, mem_i, prior_docs=[])
        if sp_i["role"] == "OP":
            assert "手术记录" in pr_i and "手术经过及术中所见" in pr_i

    ex_ln = eng._format_exam_line(s1["exams"][0], p1["admit_date"])
    assert f"[{p1['admit_date']}]" in ex_ln and "10:20" not in ex_ln, ex_ln
    assert f"入院时间：{p1['admit_date']} 09:30" in prompt_ds and "时间粒度规范" in prompt_ds

    mock_archs = {"archetypes": [
        {"archetype_id": "ARCH_001", "primary_dx_raw": "胆囊结石伴慢性胆囊炎", "source_dx_norm": "胆囊结石伴慢性胆囊炎", "code3": "K80", "age_band": "mid_40_64", "age_quantiles": [40.0, 45.0, 52.0, 58.0, 63.0], "sex_counts": {"女": 12}, "dept": "肝胆外科", "pregnant": False, "surgical": True, "suggested_procedure": "腹腔镜胆囊切除术", "los_quantiles": [4, 5, 7], "n_stays": 18, "stratum": "surgery", "k11_chronic_comorbidities": ["脂肪肝"], "hospital_pathway": {"n_stays": 18, "common_chief_symptoms": ["腹痛"], "common_exams": ["腹部超声", "血常规"], "common_meds": ["头孢哌酮舒巴坦"]}},
        {"archetype_id": "ARCH_002", "primary_dx_raw": "剖宫产史的妊娠", "source_dx_norm": "剖宫产史的妊娠", "code3": "O34", "age_band": "young_14_39", "age_quantiles": [27.0, 31.0, 34.0, 37.0, 39.0], "sex_counts": {"女": 33}, "dept": "产科一区", "pregnant": True, "surgical": True, "suggested_procedure": "子宫下段剖宫产术", "los_quantiles": [4, 5, 6], "n_stays": 33, "stratum": "special_pop", "k11_chronic_comorbidities": [], "hospital_pathway": {"n_stays": 33, "common_chief_symptoms": ["停经"], "common_exams": ["产科超声", "血常规"], "common_meds": ["缩宫素"]}},
        {"archetype_id": "ARCH_003", "primary_dx_raw": "急性非ST段抬高型心肌梗死", "source_dx_norm": "急性非ST段抬高型心肌梗死", "code3": "I21", "age_band": "mid_40_64", "age_quantiles": [46.0, 51.0, 56.0, 61.0, 64.0], "sex_counts": {"男": 15}, "dept": "心血管内科三区", "pregnant": False, "surgical": True, "suggested_procedure": "经桡动脉冠脉造影及支架植入术", "los_quantiles": [5, 6, 8], "n_stays": 15, "stratum": "acute_critical", "k11_chronic_comorbidities": ["高血压"], "hospital_pathway": {"n_stays": 15, "common_chief_symptoms": ["胸痛"], "common_exams": ["心电图", "肌钙蛋白", "心脏超声"], "common_meds": ["阿司匹林", "氯吡格雷", "阿托伐他汀"]}},
        {"archetype_id": "ARCH_004", "primary_dx_raw": "2型糖尿病伴血糖控制不佳", "source_dx_norm": "2型糖尿病伴血糖控制不佳", "code3": "E11", "age_band": "mid_40_64", "age_quantiles": [45.0, 50.0, 56.0, 61.0, 64.0], "sex_counts": {"男": 60, "女": 53}, "dept": "内分泌糖尿病科一", "pregnant": False, "surgical": False, "suggested_procedure": None, "los_quantiles": [5, 7, 8], "n_stays": 113, "stratum": "internal_med", "k11_chronic_comorbidities": ["脂肪肝"], "hospital_pathway": {"n_stays": 113, "common_chief_symptoms": ["多饮", "多尿"], "common_exams": ["血糖", "糖化血红蛋白(HbA1c)"], "common_meds": ["二甲双胍", "胰岛素"]}},
    ]}
    arch_profs = eng.sample_archetype_profiles(mock_archs, n=4, seed=20261205, id_prefix="V060A")
    assert len(arch_profs) == 4 and {p["stratum"] for p in arch_profs} == set(eng.STRATA_ORDER), arch_profs
    p_ami_a = next(p for p in arch_profs if p["code3"] == "I21")
    p_ami_a["use_kb_pathway"] = False
    pr_only_a = eng.build_script_prompt(p_ami_a)
    assert "本院真实世界临床路径统计锚点" in pr_only_a and "国家卫健委临床路径规范锚点" not in pr_only_a
    p_ami_a["use_kb_pathway"] = True
    pr_both_ab = eng.build_script_prompt(p_ami_a)
    assert "本院真实世界临床路径统计锚点" in pr_both_ab and "国家卫健委临床路径规范锚点" in pr_both_ab
    assert "雾化液" in pr_both_ab and "ABNORMAL_OR_VAGUE_EXAM_LACKS_EXCLUSION_CLAUSE" in eng._LAYER2_REPAIR_TIPS

    p_nst = _make_adult_profile(idx=93, los=5, surgical=True, dx="急性非ST段抬高型心肌梗死", dept="心血管内科一区", proc="冠状动脉造影及支架植入术")
    p_nst["use_kb_pathway"] = True
    anc_nst = eng.match_kb_pathway_anchor(p_nst)
    assert anc_nst and "非ST段" in anc_nst["pathway"] and "负荷超声心动图" not in anc_nst["exams_required"], anc_nst
    p_dn = _make_adult_profile(idx=94, los=7, surgical=False, dx="2型糖尿病性肾病", dept="内分泌科一区")
    p_dn["use_kb_pathway"] = True
    anc_dn = eng.match_kb_pathway_anchor(p_dn)
    assert anc_dn and "UACR" in " ".join(anc_dn["exams_required"]), anc_dn
    p_bp_ad = _make_adult_profile(idx=95, age=57.0, los=6, surgical=False, dx="支气管肺炎", dept="呼吸内科一区")
    p_bp_ad["use_kb_pathway"] = True
    anc_bp = eng.match_kb_pathway_anchor(p_bp_ad)
    assert anc_bp and anc_bp["kb_key"] == "J15", anc_bp
    passed.append("T12_v060_prior_chart_op_note_and_clinical_gates")

    # T13: v0.6.0 semi-quantitative/organ-enlargement cues, non-pregnant fibroid idiom/diff exemption, sequela filter & multi-error + draft retry
    assert not eng._profile_eligible({"primary_dx": {"name": "脑梗死恢复期", "code3": "I69"}, "age": 69.0, "sex": "男"})
    p_ckd_u = _make_adult_profile(idx=96, los=5, surgical=False, dx="慢性肾脏病5期", dept="肾内科一区")
    s_ckd_u = copy.deepcopy(_make_base_script(p_ckd_u))
    s_ckd_u["diagnosis_plan"]["primary_dx_full"] = "慢性肾脏病5期"
    s_ckd_u["diagnosis_plan"]["confirm_exam_id"] = "E2"
    s_ckd_u["diagnosis_plan"]["confirm_basis"] = "尿蛋白3+及血肌酐显著升高支持慢性肾脏病5期"
    s_ckd_u["exams"][0] = {"id": "E1", "name": "尿常规", "kind": "检验", "exam_status": "abnormal_diagnostic", "order_day": 0, "order_hm": "09:40", "result_day": 0, "result_hm": "10:30", "pending_at_discharge": False, "finding": "尿蛋白3+，尿潜血阴性，尿沉渣未见红细胞管型", "clinical_response": "提示肾小球滤过屏障受损"}
    s_ckd_u["exams"][1] = {"id": "E2", "name": "肾功能", "kind": "检验", "exam_status": "abnormal_diagnostic", "order_day": 0, "order_hm": "09:40", "result_day": 1, "result_hm": "08:30", "pending_at_discharge": False, "finding": "血肌酐 780 μmol/L，eGFR 6.4 ml/min/1.73m2", "clinical_response": "提示慢性肾脏病5期"}
    eng.validate_script_contract(s_ckd_u, p_ckd_u)

    p_bph = _make_adult_profile(idx=97, sex="男", age=68.0, los=5, surgical=False, dx="前列腺增生症", dept="泌尿外科一区")
    s_bph = copy.deepcopy(_make_base_script(p_bph))
    s_bph["diagnosis_plan"]["primary_dx_full"] = "良性前列腺增生症"
    s_bph["diagnosis_plan"]["confirm_basis"] = "泌尿系超声示前列腺体积增大"
    s_bph["exams"][1] = {"id": "E2", "name": "泌尿系超声", "kind": "影像", "exam_status": "abnormal_diagnostic", "order_day": 0, "order_hm": "09:40", "result_day": 1, "result_hm": "08:30", "pending_at_discharge": False, "finding": "前列腺体积增大52×45mm，双肾未见明显异常", "clinical_response": "支持前列腺增生诊断"}
    eng.validate_script_contract(s_bph, p_bph)

    p_myo = _make_adult_profile(idx=98, sex="女", age=47.0, los=5, surgical=True, dx="子宫平滑肌瘤", dept="妇科一区", proc="腹腔镜子宫病损切除术")
    s_myo = copy.deepcopy(_make_base_script(p_myo, surgical=True, proc_name="腹腔镜子宫病损切除术", do_day=1))
    s_myo["chief_complaint"] = "下腹胀痛伴经量增多2周"
    s_myo["hpi"] = "患者2周前出现下腹胀痛，伴有月经量明显增多及血块，无畏寒发热，无外伤史，门诊超声提示子宫肌瘤，今来我院妇科收入院。"
    s_myo["specialty_pe"] = "妇科检查：子宫增大如妊娠50天大小，表面不规则，无压痛，双侧附件区未触及异常。"
    s_myo["diagnosis_plan"]["primary_dx_full"] = "子宫平滑肌瘤"
    s_myo["diagnosis_plan"]["confirm_basis"] = "盆腔超声示子宫肌壁间多发低回声结节"
    s_myo["diagnosis_plan"]["differentials"].append({"name": "异位妊娠", "reason": "育龄女性下腹痛待排", "status": "clinical_distinction", "exclude_exam_id": None, "exclude_basis": "月经规律无停经史，临床可鉴"})
    s_myo["exams"][1] = {"id": "E2", "name": "盆腔超声", "kind": "影像", "exam_status": "abnormal_diagnostic", "order_day": 0, "order_hm": "09:40", "result_day": 0, "result_hm": "11:00", "pending_at_discharge": False, "finding": "子宫增大，肌壁间可见多个低回声结节，最大直径约5cm", "clinical_response": "确诊子宫平滑肌瘤"}
    eng.validate_script_contract(s_myo, p_myo)
    s_myo_bad = copy.deepcopy(s_myo)
    s_myo_bad["hpi"] = "患者停经8周，既往月经规律，今日突发下腹隐痛考虑宫内妊娠先兆流产待排，无明显外伤史，急诊收入我院妇科观察。"
    _assert_raises_substr(lambda: eng.validate_script_contract(s_myo_bad, p_myo), "CONTRACT_PREGNANCY_MISMATCH", "true non-pregnant gestation claim")

    p_copd = _make_adult_profile(idx=99, sex="男", age=65.0, los=5, surgical=False, dx="Ⅱ型呼吸衰竭", dept="呼吸与危重症医学科")
    s_copd = copy.deepcopy(_make_base_script(p_copd))
    s_copd["diagnosis_plan"]["primary_dx_full"] = "Ⅱ型呼吸衰竭"
    s_copd["diagnosis_plan"]["confirm_exam_id"] = "E5"
    s_copd["diagnosis_plan"]["confirm_basis"] = "动脉血气分析示PaO2 52mmHg，PaCO2 68mmHg，确诊Ⅱ型呼吸衰竭"
    s_copd["exams"][1] = {"id": "E2", "name": "胸部CT", "kind": "影像", "exam_status": "abnormal_secondary", "order_day": 0, "order_hm": "10:40", "result_day": 0, "result_hm": "15:30", "pending_at_discharge": False, "finding": "双肺野透亮度增强，肺纹理减少，符合肺气肿表现，未见明显占位", "clinical_response": "提示肺气肿基础病变"}
    s_copd["exams"].append({"id": "E5", "name": "动脉血气分析", "kind": "检验", "exam_status": "abnormal_diagnostic", "order_day": 0, "order_hm": "09:40", "result_day": 0, "result_hm": "10:15", "pending_at_discharge": False, "finding": "PaO2 52 mmHg，PaCO2 68 mmHg，pH 7.33", "clinical_response": "明确Ⅱ型呼吸衰竭，予无创通气及控制性氧疗"})
    eng.validate_script_contract(s_copd, p_copd)

    p_st_inf = _make_adult_profile(idx=100, sex="男", age=58.0, los=4, surgical=True, dx="右侧输尿管结石伴有积水和感染", dept="泌尿外科二区", proc="右侧软镜经尿道输尿管激光碎石术")
    s_st_inf = copy.deepcopy(_make_base_script(p_st_inf, surgical=True, proc_name="右侧软镜经尿道输尿管激光碎石术", do_day=1))
    s_st_inf["diagnosis_plan"]["primary_dx_full"] = "右侧输尿管结石伴有积水和感染"
    s_st_inf["diagnosis_plan"]["confirm_basis"] = "泌尿系超声示右侧输尿管结石伴右肾积水"
    s_st_inf["exams"][1] = {"id": "E2", "name": "泌尿系超声", "kind": "影像", "exam_status": "abnormal_diagnostic", "order_day": 0, "order_hm": "09:40", "result_day": 0, "result_hm": "11:00", "pending_at_discharge": False, "finding": "右侧输尿管上段结石8mm伴右肾积水", "clinical_response": "明确右侧输尿管结石伴积水"}
    s_st_inf["treatments"]["surgery"]["intraop_detail"] = "经输尿管软镜激光碎石清除结石，留置双J管1枚，出血约10ml。"
    s_st_inf["treatments"]["medications"] = [
        {"name": "磷霉素", "dose": "4g", "route": "静滴", "freq": "bid", "basis_type": "empiric_admission", "trigger_exam_id": None, "decide_day": 0, "decide_hm": "09:50", "start_day": 0, "start_hm": "10:00", "stop_day": 3, "stop_hm": "09:00", "indication": "抗尿路感染", "discharge_med": False},
    ]
    eng.audit_script_plausibility(s_st_inf, p_st_inf)

    s_dup_vital = copy.deepcopy(s_copd)
    s_dup_vital["exams"].append({"id": "E6", "name": "血压监测", "kind": "功能", "exam_status": "normal_exclusion", "order_day": 0, "order_hm": "09:40", "result_day": 0, "result_hm": "10:30", "pending_at_discharge": False, "finding": "血压147/97mmHg", "clinical_response": "复测血压"})
    _assert_raises_substr(lambda: eng.validate_script_contract(s_dup_vital, p_copd), "CONTRACT_INPATIENT_EXAM_DUPLICATES_HPI_OR_ADMIT_BP", "standalone vital in exams")

    s_dup_hpi = copy.deepcopy(s_ckd_u)
    s_dup_hpi["hpi"] = "患者既往2型糖尿病10年，2周前门诊复查尿蛋白/肌酐比值3.2g/g，近3天双下肢浮肿加重来院，无外伤史。"
    s_dup_hpi["exams"].append({"id": "E5", "name": "尿蛋白肌酐比值", "kind": "检验", "exam_status": "abnormal_secondary", "order_day": 0, "order_hm": "09:40", "result_day": 0, "result_hm": "11:00", "pending_at_discharge": False, "finding": "尿蛋白/肌酐比值3.2g/g", "clinical_response": "提示大量蛋白尿"})
    _assert_raises_substr(lambda: eng.validate_script_contract(s_dup_hpi, p_ckd_u), "CONTRACT_INPATIENT_EXAM_DUPLICATES_HPI_OR_ADMIT_BP", "verbatim HPI decimal value duplicated")

    # Mock client checking multi-error collection without draft copy-lock
    bad_draft = copy.deepcopy(_make_base_script(p1))
    bad_draft["exams"] = bad_draft["exams"][:3] + [
        {"id": "E5", "name": "24小时动态心电图", "kind": "功能", "exam_status": "normal_exclusion", "order_day": 0, "order_hm": "10:00", "result_day": 0, "result_hm": "16:00", "pending_at_discharge": False, "finding": "窦性心律，未见明显心律失常", "clinical_response": "排除严重心律失常"}
    ]
    good_draft = copy.deepcopy(_make_base_script(p1))

    class _MockL2Client:
        model = "mock-32b"
        base_url = "http://mock"
        def __init__(self):
            self.prompts = []
        def generate(self, messages, max_tokens=2000, sampling=None, seed=0):
            self.prompts.append(messages[-1]["content"])
            idx_call = len(self.prompts) - 1
            txt = json.dumps(bad_draft if idx_call == 0 else good_draft, ensure_ascii=False)
            return {"text": txt, "finish": "stop", "prompt_tokens": 2200, "completion_tokens": 1200}

    mc_cli = _MockL2Client()
    norm_res, _ = eng.generate_case_script(mc_cli, p1, seed=20261205, max_tries=3)
    assert len(mc_cli.prompts) == 2, len(mc_cli.prompts)
    p_retry = mc_cli.prompts[1]
    assert "CONTRACT_24H_MONITOR_TOO_SHORT" in p_retry and "PLAUSIBILITY_MISSING_FOLLOWUP_RECHECK_EXAM" in p_retry, p_retry
    assert "前序校验累计发现以下问题" in p_retry and "上一轮已生成的 JSON 草稿" not in p_retry and len(norm_res["exams"]) == 4
    passed.append("T13_v060_live_outline_gate_and_draft_retry")

    # T14: v0.6.1 head+tail prior docs, Day-0 post-FP med & cross-day exam tags, DS dose guard, pediatric kb_v22 protection, clinical critic & demographic hygiene
    long_docs = [
        {"role": "HR", "doc_type_cn": "入院记录", "day_offset": 0, "time": "09:30", "text": "HEAD_HR_" + ("甲" * 1600) + "_TAIL_HR"},
        {"role": "FP", "doc_type_cn": "首次病程记录", "day_offset": 0, "time": "11:30", "text": "HEAD_FP_" + ("乙" * 1600) + "_TAIL_PLAN_FP"},
        {"role": "SUP", "doc_type_cn": "主治医师查房记录", "day_offset": 1, "time": "09:00", "text": "HEAD_SUP_" + ("丙" * 1600) + "_TAIL_MED_SUP"},
        {"role": "DAILY", "doc_type_cn": "日常病程记录", "day_offset": 3, "time": "14:30", "text": "HEAD_DAILY_" + ("丁" * 1600) + "_TAIL_DAILY"},
    ]
    p_blk = eng._format_prior_docs_block(long_docs, max_chars=4500)
    assert "HEAD_FP_" in p_blk and "_TAIL_PLAN_FP" in p_blk and "[中段略]" in p_blk, p_blk[:300]

    ex_cross = {"name": "血常规", "order_day": 1, "result_day": 2, "finding": "WBC 8.1", "clinical_response": "好转"}
    ln_cross = eng._format_exam_line(ex_cross, p1["admit_date"])
    assert "回报（" in ln_cross and "采样/开具" in ln_cross, ln_cross

    s_day0_post = copy.deepcopy(s1)
    s_day0_post["treatments"]["medications"].append({
        "name": "阿托伐他汀", "dose": "20mg", "route": "口服", "freq": "qn",
        "basis_type": "empiric_admission", "trigger_exam_id": None,
        "decide_day": 0, "decide_hm": "15:00", "start_day": 0, "start_hm": "15:30",
        "stop_day": None, "stop_hm": None, "indication": "调脂稳斑", "discharge_med": True,
    })
    vis_d1_p = eng.compile_visible_context(p1, s_day0_post, specs1[2], "causal", specs1[:2])
    assert any("午后检查回报后/首次病程后" in x for x in vis_d1_p["inpatient_med_course"]), vis_d1_p["inpatient_med_course"]

    bad_ds_dose = (
        "入院情况：...\n入院诊断：急性轻症胰腺炎\n诊疗经过：经治疗腹痛缓解，出院时无腹痛，氨氯地平出院时转为出院带药继续服用。\n"
        "出院诊断：急性轻症胰腺炎\n出院情况：一般可。\n出院医嘱：氨氯地平 50mg 口服 qd 疗程30天；多潘立酮 10mg 口服 tid 疗程7天。" + "记录详情" * 8
    )
    f_dose, diag_dose = eng.inspect_doc_clean(specs1[-1], bad_ds_dose, p1, s1)
    assert "ds_discharge_med_dose_mismatch" in f_dose and any("5mg" in h for h in diag_dose["retry_hints"]), (f_dose, diag_dose)

    p_inf = _make_adult_profile(idx=101, sex="女", age=1.0, los=5, surgical=False, dx="急性非ST段抬高型心肌梗死", dept="儿科")
    p_inf["use_kb_pathway"] = True
    assert eng.match_kb_pathway_anchor(p_inf) is None
    p_inf_pneu = _make_adult_profile(idx=102, sex="女", age=1.0, los=5, surgical=False, dx="喘息性支气管肺炎", dept="儿科一区")
    p_inf_pneu["use_kb_pathway"] = True
    anc_ped = eng.match_kb_pathway_anchor(p_inf_pneu)
    assert anc_ped and anc_ped["kb_key"] == "J18.0" and "30-40mg" in anc_ped["med_guidance"], anc_ped

    s_inf_bad_dose = copy.deepcopy(_make_base_script(p_inf_pneu))
    s_inf_bad_dose["weight_kg"] = 7.0
    s_inf_bad_dose["treatments"]["medications"] = [
        {"name": "头孢克肟", "dose": "100mg", "route": "口服", "freq": "bid", "basis_type": "empiric_admission", "trigger_exam_id": None, "decide_day": 0, "decide_hm": "10:00", "start_day": 0, "start_hm": "10:15", "stop_day": None, "stop_hm": None, "indication": "抗感染", "discharge_med": True},
    ]
    _assert_raises_substr(lambda: eng.audit_script_plausibility(s_inf_bad_dose, p_inf_pneu), "PLAUSIBILITY_PEDIATRIC_OVERDOSE", "7kg cefixime 100mg")

    s_mg_bad = copy.deepcopy(s_ob)
    s_mg_bad["treatments"]["medications"].append({"name": "硫酸镁", "dose": "6g/h", "route": "静滴", "freq": "持续", "basis_type": "empiric_admission", "trigger_exam_id": None, "decide_day": 0, "decide_hm": "10:00", "start_day": 0, "start_hm": "10:15", "stop_day": 2, "stop_hm": "09:00", "indication": "抑制宫缩", "discharge_med": False})
    _assert_raises_substr(lambda: eng.audit_script_plausibility(s_mg_bad, p_ob), "PLAUSIBILITY_TOXIC_MGSO4_DOSE", "6g/h MgSO4")

    s_nsaid_abx = copy.deepcopy(s1)
    s_nsaid_abx["treatments"]["medications"].append({"name": "帕瑞昔布钠", "dose": "40mg", "route": "静注", "freq": "q12h", "basis_type": "empiric_admission", "trigger_exam_id": None, "decide_day": 0, "decide_hm": "10:00", "start_day": 0, "start_hm": "10:15", "stop_day": 2, "stop_hm": "09:00", "indication": "抗感染治疗", "discharge_med": False})
    _assert_raises_substr(lambda: eng.audit_script_plausibility(s_nsaid_abx, p1), "PLAUSIBILITY_ANALGESIC_MISLABELED_ANTIBIOTIC", "parecoxib as antibiotic")

    s_rales_bad = copy.deepcopy(s1)
    s_rales_bad["daily_states"][-1]["bedside_symptoms_signs"] = "肺部啰音较前减少，体温平稳"
    _assert_raises_substr(lambda: eng.validate_script_contract(s_rales_bad, p1), "CONTRACT_RALES_TRAJECTORY_WITHOUT_BASELINE", "rales reduction without baseline")

    s_demo_bad = copy.deepcopy(_make_base_script(p_inf_pneu))
    s_demo_bad["personal_family_history"] = "否认吸烟饮酒，婚育史无特殊。"
    _assert_raises_substr(lambda: eng.validate_script_contract(s_demo_bad, p_inf_pneu), "CONTRACT_DEMOGRAPHIC_TEMPLATE_BLEED", "infant smoking/marriage bleed")

    ok_ecg_ex, r_ecg_ex = eng.check_exam_dx_compatibility({"id": "E1", "name": "心电图", "finding": "窦性心律，未见明显异常"}, "心力衰竭", role="exclude", claim_basis="心电图正常未见心衰提示")
    assert not ok_ecg_ex and "PLAIN_ECG_CANNOT_EXCLUDE" in r_ecg_ex, r_ecg_ex

    # Mock live client verifying clinical critic loop
    class _MockCriticLiveClient:
        model = "Qwen3-32B-AWQ"
        base_url = "http://127.0.0.1:8117/v1"
        def __init__(self):
            self.calls = []
        def generate(self, messages, max_tokens=2000, sampling=None, seed=0):
            sys_m = messages[0]["content"]
            usr_m = messages[-1]["content"]
            self.calls.append((sys_m[:18], usr_m))
            if "临床药师与高年资主治医师" in sys_m:
                if len([c for c in self.calls if "临床药师与高年资主治医师" in c[0]]) == 1:
                    return {"text": '{"pass": false, "issues": ["出院二甲双胍剂量偏小10倍，请改为500mg bid"]}', "finish": "stop", "prompt_tokens": 600, "completion_tokens": 45}
                return {"text": '{"pass": true, "issues": []}', "finish": "stop", "prompt_tokens": 600, "completion_tokens": 12}
            return {"text": json.dumps(good_draft, ensure_ascii=False), "finish": "stop", "prompt_tokens": 2200, "completion_tokens": 1200}

    mc_critic = _MockCriticLiveClient()
    norm_c, _ = eng.generate_case_script(mc_critic, p1, seed=20261205, max_tries=4)
    assert len(mc_critic.calls) == 4 and "出院二甲双胍剂量偏小10倍" in mc_critic.calls[2][1], len(mc_critic.calls)
    passed.append("T14_v061_cross_doc_dose_peds_kb_critic_and_demographics")

    print(f"V050_UNIT_TESTS_ALL_PASS passed={len(passed)}/{len(passed)} tests={passed}", flush=True)


class TestV05CoreFixes(unittest.TestCase):
    def test_v05_all(self):
        run_all_tests()


if __name__ == "__main__":
    run_all_tests()
