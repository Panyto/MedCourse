# -*- coding: utf-8 -*-
"""B1 Formal Non-Interference & Arm-Contract Symmetry Property Verification Suite (Zero-API)."""
import copy
import json
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import test_v14_core_suite as _core_suite  # noqa: E402
import v10_event_projector as proj  # noqa: E402
import v10_prompts as prompts  # noqa: E402
import v14_core_engine as eng  # noqa: E402


def _compile_payload(profile, script, spec, sanitize_fn=eng._sanitize_causal_basis_text):
    specs = eng.build_v14_schedule(profile, script)
    idx_cur = next((i for i, sp in enumerate(specs) if sp["role"] == spec["role"] and sp["day"] == spec["day"]), 0)
    prior = specs[:idx_cur]
    prev_spec = prior[-1] if prior else None
    vis = proj.project_v14_context(
        profile, script, spec, visibility_mode="causal", prior_specs=prior, sanitize_fn=sanitize_fn,
    )
    prompt = prompts.build_v10_turn_prompt(
        profile, script, spec, vis, "", prev_spec=prev_spec, is_first_turn=(idx_cur == 0),
    )
    return json.dumps(vis, ensure_ascii=False, sort_keys=True), prompt


class _CapFullClient:
    model = "cap-flash"
    base_url = "http://localhost"
    enable_thinking = False
    def __init__(self, sink):
        self._sink = sink
    def generate(self, messages=None, max_tokens=1000, sampling=None, seed=0):
        self._sink.append(copy.deepcopy(messages))
        return {
            "text": "2025-03-10 09:30 病程记录\n主诉：咳嗽发热3天。\n现病史：3天前受凉发热。\n既往史：高血压。\n体格检查：T 38.4℃ P 96次/分 R 21次/分 BP 148/88mmHg。\n初步诊断：\n1、肺部感染待查？\n诊疗计划：完善检查，暂予对症治疗，密切观察病情变化并按期复查评估。",
            "finish": "stop", "prompt_tokens": 10, "completion_tokens": 20,
        }


class TestMedCourseNonInterference(unittest.TestCase):
    def test_01_future_perturbation_byte_invariance(self):
        """Property 1: Perturbing/adding/deleting future exam results, discharge plans, surgery outcomes & recoveries leaves C(S,t,r) byte-identical."""
        med_p, med_s = _core_suite._make_med_profile(), _core_suite._make_med_script()
        med_s["treatments"]["medications"][1]["planned_course_days"] = None
        for spec in (
            {"role": "HR", "day": 0, "time": "09:30", "doc_type_cn": "入院记录", "k": 0},
            {"role": "FP", "day": 0, "time": "11:30", "doc_type_cn": "首次病程记录", "k": 1},
            {"role": "SUP", "day": 1, "time": "09:00", "doc_type_cn": "主治医师查房记录", "k": 2},
        ):
            base_vis, base_p = _compile_payload(med_p, med_s, spec)
            alt = copy.deepcopy(med_s)
            alt["exams"][1]["finding"] = "完全不同的未来CT描述：左肺实变伴大量胸腔积液" if spec["day"] == 0 else alt["exams"][1]["finding"]
            alt["exams"][2]["finding"] = "检出耐甲氧西林金黄色葡萄球菌(MRSA)"
            alt["exams"].append({
                "id": "E_FUT_ADD", "name": "复查胸部增强CT", "kind": "影像", "exam_status": "abnormal_secondary",
                "order_day": 3, "order_hm": "08:00", "result_day": 4, "result_hm": "14:00",
                "pending_at_discharge": False, "finding": "病灶吸收", "clinical_response": "好转",
            })
            alt["treatments"]["medications"][0]["stop_day"] = 3
            alt["treatments"]["medications"][0]["discharge_med"] = False
            alt["treatments"]["medications"][2]["discharge_course"] = "停药观察14天"
            alt["treatments"]["medications"].append({
                "name": "美罗培南", "generic_name": "美罗培南", "dose": "1g", "route": "静滴", "freq": "q8h",
                "basis_type": "bedside_status", "trigger_exam_id": None,
                "decide_day": 3, "decide_hm": "10:00", "start_day": 3, "start_hm": "10:30",
                "stop_day": 4, "stop_hm": "10:00", "hold_windows": [],
                "target_condition": "感染", "indication": "升级", "discharge_med": False,
            })
            alt["daily_states"][3]["T"] = 39.2
            alt["daily_states"][3]["bedside_symptoms_signs"] = "高热寒战"
            alt_vis, alt_p = _compile_payload(med_p, alt, spec)
            self.assertEqual(base_vis, alt_vis, f"vis mismatch at {spec}")
            self.assertEqual(base_p, alt_p, f"prompt mismatch at {spec}")

        surg_p, surg_s = _core_suite._make_surg_profile(), _core_suite._make_surg_script()
        pre_spec = {"role": "PRE", "day": 2, "time": "08:30", "doc_type_cn": "术前小结", "k": 3}
        base_svis, base_sp = _compile_payload(surg_p, surg_s, pre_spec)
        salt = copy.deepcopy(surg_s)
        salt["treatments"]["surgery"]["has_drain"] = True
        salt["treatments"]["surgery"]["drain_remove_day"] = 4
        salt["treatments"]["surgery"]["intraop_detail"] = "改行开腹胆囊切除，术中出血300ml，留置腹腔引流管"
        salt["treatments"]["surgery"]["anesthesia_and_pacu_detail"] = "11:15出PACU，Steward 5分"
        salt["treatments"]["surgery"]["postop_plan"] = "禁食3天"
        alt_svis, alt_sp = _compile_payload(surg_p, salt, pre_spec)
        self.assertEqual(base_svis, alt_svis)
        self.assertEqual(base_sp, alt_sp)

    def test_02_hidden_fields_zero_trace(self):
        """Property 2: pending_at_discharge, future hold end_day, discharge_dx_full, home_medications actions/note, and future surgical bools leave zero trace."""
        med_p, med_s = _core_suite._make_med_profile(), _core_suite._make_med_script()
        med_s["treatments"]["home_medications"] = [{
            "name": "二甲双胍缓释片", "generic_name": "二甲双胍", "dose": "0.5g", "route": "口服", "freq": "qd",
            "indication": "2型糖尿病", "inpatient_action": "hold", "discharge_action": "resume", "note": "未来A方案恢复",
        }]
        hr_spec = {"role": "HR", "day": 0, "time": "09:30", "doc_type_cn": "入院记录", "k": 0}
        d1_spec = {"role": "SUP", "day": 1, "time": "09:00", "doc_type_cn": "主治医师查房记录", "k": 2}
        for spec in (hr_spec, d1_spec):
            v0, p0 = _compile_payload(med_p, med_s, spec)
            alt = copy.deepcopy(med_s)
            alt["exams"][2]["pending_at_discharge"] = not alt["exams"][2]["pending_at_discharge"]
            alt["exams"][2]["result_day"] = 10
            alt["treatments"]["medications"][2]["hold_windows"] = [{"start_day": 2, "end_day": 5, "reason": "一过性血压偏低"}]
            alt["treatments"]["medications"][2]["discharge_med"] = False
            alt["treatments"]["medications"][2]["discharge_course"] = "出院后继续口服99天"
            alt["diagnosis_plan"]["discharge_dx_full"] = "终诊细化分型ABC（病理确认）"
            alt["diagnosis_plan"]["refinement_exam_ids"] = ["E3"]
            alt["treatments"]["home_medications"][0]["inpatient_action"] = "stop"
            alt["treatments"]["home_medications"][0]["discharge_action"] = "adjust"
            alt["treatments"]["home_medications"][0]["note"] = "完全改用未来B方案"
            v1, p1 = _compile_payload(med_p, alt, spec)
            self.assertEqual(v0, v1)
            self.assertEqual(p0, p1)
            self.assertNotIn("待终诊细化", p0)
            self.assertNotIn("终诊细化分型", p0)
            self.assertNotIn("出院后仍需续服", p0)

    def test_03_exact_minute_boundaries_and_missing_timestamps(self):
        """Property 3: Exact t-1 min / t / t+1 min cutoffs for exam report, hold start/resume, surgery end; missing HH:MM never visible."""
        med_p, med_s = _core_suite._make_med_profile(), _core_suite._make_med_script()
        med_s["exams"][1]["result_day"] = 1
        med_s["exams"][1]["result_hm"] = "09:00"
        med_s["treatments"]["medications"][2]["hold_windows"] = [
            {"start_day": 2, "end_day": 2, "hold_hm": "09:00", "resume_hm": "09:00", "reason": "围查房血压偏低暂停"}
        ]
        # Exam report boundary: 08:59 (unreported) vs 09:00 (reported) vs 09:01 (reported)
        v_pre = proj.project_v14_context(med_p, med_s, {"role": "SUP", "day": 1, "time": "08:59", "k": 2}, visibility_mode="causal")
        v_at = proj.project_v14_context(med_p, med_s, {"role": "SUP", "day": 1, "time": "09:00", "k": 2}, visibility_mode="causal")
        self.assertEqual(v_pre["primary_status"], "疑似")
        self.assertEqual(v_at["primary_status"], "确诊")
        # Hold start boundary: 08:59 active vs 09:00 held
        vh_pre = proj.project_v14_context(med_p, med_s, {"role": "DAILY", "day": 2, "time": "08:59", "k": 3}, visibility_mode="causal")
        vh_at = proj.project_v14_context(med_p, med_s, {"role": "DAILY", "day": 2, "time": "09:00", "k": 3}, visibility_mode="causal")
        self.assertEqual(vh_pre["held_med_ids"], [])
        self.assertIn("氨氯地平片", " ".join(vh_at["held_meds"]))
        # Hold resume boundary: Day 3 08:59 still held vs 09:00 resumed
        vr_pre = proj.project_v14_context(med_p, med_s, {"role": "DAILY", "day": 3, "time": "08:59", "k": 3}, visibility_mode="causal")
        vr_at = proj.project_v14_context(med_p, med_s, {"role": "DAILY", "day": 3, "time": "09:00", "k": 3}, visibility_mode="causal")
        self.assertIn("氨氯地平片", " ".join(vr_pre["held_meds"]))
        self.assertEqual(vr_at["held_med_ids"], [])
        # Missing result_hm must NEVER leak as visible
        sc_no_hm = copy.deepcopy(med_s)
        sc_no_hm["exams"][1]["result_hm"] = ""
        v_miss = proj.project_v14_context(med_p, sc_no_hm, {"role": "SUP", "day": 1, "time": "09:00", "k": 2}, visibility_mode="causal")
        self.assertEqual(v_miss["primary_status"], "疑似")

        # Surgery op_end boundary: t-1 min vs t
        surg_p, surg_s = _core_suite._make_surg_profile(), _core_suite._make_surg_script()
        vs_pre = proj.project_v14_context(surg_p, surg_s, {"role": "DAILY", "day": 2, "time": "10:49", "k": 3}, visibility_mode="causal")
        vs_at = proj.project_v14_context(surg_p, surg_s, {"role": "OP", "day": 2, "time": "10:50", "k": 3}, visibility_mode="causal")
        self.assertEqual((vs_pre.get("surg_visible") or {}).get("phase"), "planned")
        self.assertEqual((vs_at.get("surg_visible") or {}).get("phase"), "postop")

    def test_04_future_insertion_and_reordering_invariance(self):
        """Property 4: Prepending/inserting/shuffling future exams, meds, and supportive actions keeps M1/M2 IDs, counts & rendering byte-identical."""
        med_p, med_s = _core_suite._make_med_profile(), _core_suite._make_med_script()
        for m in med_s["treatments"]["medications"]:
            m.pop("med_order_id", None)
        d1_spec = {"role": "SUP", "day": 1, "time": "09:00", "doc_type_cn": "主治医师查房记录", "k": 2}
        v_base, p_base = _compile_payload(med_p, med_s, d1_spec)

        alt = copy.deepcopy(med_s)
        alt["exams"].insert(0, {
            "id": "E_ZERO_PREPEND", "name": "未来出院复查血常规", "kind": "检验", "exam_status": "normal_exclusion",
            "order_day": 4, "order_hm": "08:00", "result_day": 4, "result_hm": "11:00",
            "pending_at_discharge": False, "finding": "白细胞正常", "clinical_response": "正常",
        })
        alt["treatments"]["medications"].insert(0, {
            "name": "未来的药甲", "generic_name": "未来药", "dose": "10mg", "route": "口服", "freq": "qd",
            "basis_type": "bedside_status", "trigger_exam_id": None,
            "decide_day": 3, "decide_hm": "09:00", "start_day": 3, "start_hm": "10:00",
            "stop_day": 4, "stop_hm": "10:00", "hold_windows": [],
            "target_condition": "症状", "indication": "未来使用", "discharge_med": False,
        })
        alt["treatments"]["supportive_actions"].insert(0, {
            "action": "未来支持处置Z", "basis_type": "bedside_status", "trigger_exam_id": None,
            "decide_day": 3, "decide_hm": "09:00", "start_day": 3, "start_hm": "09:30", "stop_day": 4, "stop_hm": "09:00",
        })
        alt["exams"].reverse()
        alt["treatments"]["medications"].reverse()
        alt["treatments"]["supportive_actions"].reverse()
        v_alt, p_alt = _compile_payload(med_p, alt, d1_spec)
        self.assertEqual(v_base, v_alt)
        self.assertEqual(p_base, p_alt)

    def test_05_cross_arm_contract_symmetry_and_direct_parser(self):
        """Property 5: P/T share missing-daily_state fail-closed symmetry & home_meds rule; C/M share identical compile payload & attempt-0 config."""
        med_p, med_s = _core_suite._make_med_profile(), _core_suite._make_med_script()
        med_s["treatments"]["home_medications"] = [{
            "name": "阿司匹林肠溶片", "generic_name": "阿司匹林", "dose": "100mg", "route": "口服", "freq": "qd",
            "indication": "冠心病", "inpatient_action": "continue", "discharge_action": "continue", "note": "继续维持",
        }]
        hr_spec = {"role": "HR", "day": 0, "time": "09:30", "doc_type_cn": "入院记录", "k": 0}
        vp = proj.project_v14_prefix_only_context(med_p, med_s, hr_spec)
        vt = proj.project_v14_timestamp_prefix_context(med_p, med_s, hr_spec)
        pp = prompts.build_prefix_only_turn_prompt(med_p, med_s, hr_spec, vp, "", is_first_turn=True)
        pt = prompts.build_timestamp_prefix_turn_prompt(med_p, med_s, hr_spec, vt, "", is_first_turn=True)
        self.assertIn("阿司匹林肠溶片", pp)
        self.assertIn("阿司匹林肠溶片", pt)
        # Day-0 blood test (12:30) visible in Day-Prefix (P), hidden in Timestamp-Prefix (T) at 09:30
        self.assertIn("白细胞 13.8", pp)
        self.assertNotIn("白细胞 13.8", pt)

        # Missing daily_state fails closed identically across P, T, C, M
        sc_no_daily = copy.deepcopy(med_s)
        sc_no_daily["daily_states"] = []
        self.assertIsNone(proj.project_v14_prefix_only_context(med_p, sc_no_daily, hr_spec)["daily_state"])
        self.assertIsNone(proj.project_v14_timestamp_prefix_context(med_p, sc_no_daily, hr_spec)["daily_state"])
        self.assertIsNone(proj.project_v14_context(med_p, sc_no_daily, hr_spec, visibility_mode="causal")["daily_state"])

        # C and M invoke exact identical compile payload & attempt-0 generation parameters
        recorded_c, recorded_m = [], []
        class _CapClient:
            model = "cap-flash"
            base_url = "http://localhost"
            enable_thinking = False
            def __init__(self, sink):
                self._sink = sink
            def generate(self, messages=None, max_tokens=1000, sampling=None, seed=0):
                self._sink.append({"messages": messages, "max_tokens": max_tokens, "sampling": sampling, "seed": seed})
                return {"text": "2025-03-10 09:30 病历\n主诉：咳嗽发热3天。\n现病史：3天前受凉发热。\n既往史：高血压。\n体格检查：T 38.4℃ P 96次/分 R 21次/分 BP 148/88mmHg。\n入院诊断：\n1、肺部感染待查？\n入院情况：BP 148/88mmHg。\n诊疗经过：好转。\n出院诊断：\n1、社区获得性肺炎\n出院情况：平稳。\n出院医嘱：\n1、氨氯地平片 5mg 口服 qd。\n2、左氧氟沙星片 0.5g 口服 qd。", "finish": "stop", "prompt_tokens": 10, "completion_tokens": 20}

        specs_m = eng.build_v14_schedule(med_p, med_s)[:2]
        eng.compile_compile_only_stay_v14(_CapClient(recorded_c), med_p, med_s, seed=2026, specs=specs_m)
        eng.compile_medcourse_stay_v14(_CapClient(recorded_m), med_p, med_s, seed=2026, specs=specs_m)
        self.assertEqual(recorded_c[0], recorded_m[0])

    def test_06_full_message_bundle_los_specs_and_history_noninterference(self):
        """Property 6: Full LLM message bundles (M_{t,r}) are byte-identical under los, future specs, and future outcome/med perturbations across M and T."""
        med_p, med_s = _core_suite._make_med_profile(), _core_suite._make_med_script()
        med_p_alt, med_s_alt = copy.deepcopy(med_p), copy.deepcopy(med_s)
        med_p_alt["los"] = 12
        # Perturb ONLY future events (> Day 1 09:00 SUP cutoff): E3 (Day 7 14:00), future exam/med, future refinement
        med_s_alt["exams"][2]["finding"] = "检出耐甲氧西林金黄色葡萄球菌(MRSA)"
        med_s_alt["exams"][2]["pending_at_discharge"] = False
        med_s_alt["exams"].append({
            "id": "E_FUT_SPEC", "name": "复查胸部CT", "kind": "影像", "exam_status": "abnormal_secondary",
            "order_day": 4, "order_hm": "08:00", "result_day": 6, "result_hm": "15:00",
            "pending_at_discharge": False, "finding": "好转", "clinical_response": "好转",
        })
        med_s_alt["diagnosis_plan"]["discharge_dx_full"] = "终诊细化分型XYZ"
        med_s_alt["diagnosis_plan"]["refinement_exam_ids"] = ["E3"]
        med_s_alt["treatments"]["medications"].append({
            "name": "莫西沙星", "generic_name": "莫西沙星", "dose": "0.4g", "route": "口服", "freq": "qd",
            "basis_type": "bedside_status", "trigger_exam_id": None,
            "decide_day": 3, "decide_hm": "10:00", "start_day": 3, "start_hm": "10:30",
            "stop_day": 8, "stop_hm": "10:00", "hold_windows": [],
            "target_condition": "感染", "indication": "升级", "discharge_med": True, "discharge_course": "7天",
        })
        specs_med_base = eng.build_v14_schedule(med_p, med_s)[:3]
        specs_med_alt = eng.build_v14_schedule(med_p_alt, med_s_alt)[:3] + [
            {"role": "DAILY", "day": 7, "time": "09:00", "doc_type": "progress_note", "doc_type_cn": "日常病程记录", "k": 5},
            {"role": "DS", "day": 12, "time": "10:00", "doc_type": "discharge_summary", "doc_type_cn": "出院记录", "k": 6},
        ]
        m_base, m_alt = [], []
        eng.compile_medcourse_stay_v14(_CapFullClient(m_base), med_p, med_s, seed=77, specs=specs_med_base)
        eng.compile_medcourse_stay_v14(_CapFullClient(m_alt), med_p_alt, med_s_alt, seed=77, specs=specs_med_alt[:3])
        self.assertEqual(len(m_base), 3)
        self.assertEqual(m_base, m_alt)

        t_base, t_alt = [], []
        eng.compile_timestamp_prefix_stay_v14(_CapFullClient(t_base), med_p, med_s, seed=77, specs=specs_med_base)
        eng.compile_timestamp_prefix_stay_v14(_CapFullClient(t_alt), med_p_alt, med_s_alt, seed=77, specs=specs_med_alt[:3])
        self.assertEqual(len(t_base), 3)
        self.assertEqual(t_base, t_alt)
        # Verify published facts available at SUP (Day 1 09:00) appear in cond_T input as well
        t_sup_text = "\n".join(str(msg.get("content") or "") for msg in t_base[2])
        self.assertIn("白细胞 13.8", t_sup_text)

        surg_p, surg_s = _core_suite._make_surg_profile(), _core_suite._make_surg_script()
        surg_p_alt, surg_s_alt = copy.deepcopy(surg_p), copy.deepcopy(surg_s)
        surg_p_alt["los"] = 11
        surg_s_alt["treatments"]["surgery"]["intraop_detail"] = "改行开腹胆囊切除，术中出血450ml"
        surg_s_alt["treatments"]["surgery"]["has_drain"] = True
        surg_s_alt["treatments"]["surgery"]["drain_remove_day"] = 6
        specs_surg_base = eng.build_v14_schedule(surg_p, surg_s)[:4]
        specs_surg_alt = eng.build_v14_schedule(surg_p_alt, surg_s_alt)[:4]
        sm_base, sm_alt = [], []
        eng.compile_medcourse_stay_v14(_CapFullClient(sm_base), surg_p, surg_s, seed=88, specs=specs_surg_base)
        eng.compile_medcourse_stay_v14(_CapFullClient(sm_alt), surg_p_alt, surg_s_alt, seed=88, specs=specs_surg_alt)
        self.assertEqual(len(sm_base), 4)
        self.assertEqual(sm_base, sm_alt)

    def test_07_postop_review_candidate_telemetry_non_destructive(self):
        """Property 7: Read-only post-op exam candidate telemetry flags result_ts < op_end_hm without blocking or breaking all_clean."""
        surg_p, surg_s = _core_suite._make_surg_profile(), _core_suite._make_surg_script()
        # Legal pre-ordered post-op lab drawn/reported AFTER op_end_hm ("10:50"): 0 candidates
        s_legal = copy.deepcopy(surg_s)
        s_legal["exams"].append({
            "id": "E_POST_LEGAL", "name": "血常规（术后复查）", "kind": "检验", "exam_status": "abnormal_secondary",
            "order_day": 2, "order_hm": "06:00", "result_day": 2, "result_hm": "12:30",
            "pending_at_discharge": False, "finding": "白细胞 10.1", "clinical_response": "术后复查",
        })
        self.assertEqual(eng._collect_postop_exam_review_candidates_v14(s_legal), [])

        # Bad timestamp: result_hm "08:00" < op_start_hm "09:10" -> 1 read-only candidate
        s_bad = copy.deepcopy(surg_s)
        s_bad["exams"].append({
            "id": "E_POST_EARLY", "name": "血常规（术后复查）", "kind": "检验", "exam_status": "abnormal_secondary",
            "order_day": 2, "order_hm": "06:00", "result_day": 2, "result_hm": "08:00",
            "pending_at_discharge": False, "finding": "白细胞 10.1", "clinical_response": "术后复查",
        })
        cands_bad = eng._collect_postop_exam_review_candidates_v14(s_bad)
        self.assertEqual(len(cands_bad), 1)
        self.assertEqual(cands_bad[0]["pattern"], "result_before_op_start")
        self.assertEqual(cands_bad[0]["status"], "candidate_for_manual_review")
        self.assertFalse(cands_bad[0]["has_earlier_invasive_procedure"])

        # Two-stage ERCP on Day 1 + LC on Day 3: Day 1 ERCP post-op amylase marks has_earlier_invasive_procedure=True
        s_2stage = copy.deepcopy(surg_s)
        s_2stage["treatments"]["surgery"]["do_day"] = 3
        s_2stage["treatments"]["surgery"]["op_start_hm"] = "09:10"
        s_2stage["treatments"]["surgery"]["op_end_hm"] = "11:30"
        s_2stage["treatments"]["supportive_actions"] = [{
            "action": "ERCP取石", "basis_type": "symptom_or_exam_trigger", "trigger_exam_id": None,
            "decide_day": 1, "decide_hm": "09:00", "start_day": 1, "start_hm": "09:30", "stop_day": 1, "stop_hm": "11:30",
            "is_invasive_procedure": True,
        }]
        s_2stage["exams"].append({
            "id": "E_ERCP_POST", "name": "血淀粉酶复查（术后2小时）", "kind": "检验", "exam_status": "abnormal_secondary",
            "order_day": 1, "order_hm": "11:35", "result_day": 1, "result_hm": "14:00",
            "pending_at_discharge": False, "finding": "血淀粉酶轻度升高", "clinical_response": "监测",
        })
        cands_2s = eng._collect_postop_exam_review_candidates_v14(s_2stage)
        self.assertEqual(len(cands_2s), 1)
        self.assertTrue(cands_2s[0]["has_earlier_invasive_procedure"])
        self.assertEqual(cands_2s[0]["status"], "candidate_for_manual_review")

        # Audit_stay_v14 returns telemetry without altering all_clean by itself
        mock_docs = [
            {"k": 0, "role": "HR", "day_offset": 0, "time": "09:30", "doc_type_cn": "入院记录", "text": "2025-03-10 09:30 入院记录\n主诉：腹痛。\n现病史：腹痛。\n既往史：无。\n体格检查：T 37.2℃ P 82次/分 R 19次/分 BP 122/78mmHg。\n入院诊断：\n1、急性胆囊炎"},
            {"k": 1, "role": "DS", "day_offset": 5, "time": "10:00", "doc_type_cn": "出院记录", "text": "2025-03-15 10:00 出院记录\n入院情况：T 37.2℃ P 82次/分 R 19次/分 BP 122/78mmHg。\n入院诊断：\n1、急性胆囊炎\n诊疗经过：手术顺利好转。\n出院诊断：\n1、急性胆囊炎\n出院情况：平稳。\n出院医嘱：\n1、注意饮食。"},
        ]
        specs_mock = eng.build_v14_schedule(surg_p, s_bad)
        au = eng.audit_stay_v14(surg_p, s_bad, [specs_mock[0], specs_mock[-1]], mock_docs)
        self.assertEqual(len(au["postop_exam_review_candidates"]), 1)
        self.assertTrue(au["all_clean"])

    def test_08_sup_schedule_aligns_morning_med_switch_and_preserves_noninterference(self):
        """Property 8: Morning SUP aligns to same-day <=11:00 med transition, emits handoff reminder, and preserves B1."""
        med_p, med_s = _core_suite._make_med_profile(), _core_suite._make_med_script()
        med_s["diagnosis_plan"]["confirm_exam_id"] = "E2"
        med_s["exams"][1]["result_day"] = 2
        med_s["exams"][1]["result_hm"] = "09:00"
        med_s["treatments"]["medications"] = [
            {
                "name": "左氧氟沙星注射液", "generic_name": "左氧氟沙星", "dose": "0.5g", "route": "静滴", "freq": "qd",
                "basis_type": "empiric_admission", "trigger_exam_id": None,
                "decide_day": 0, "decide_hm": "10:00", "start_day": 0, "start_hm": "10:30",
                "stop_day": 2, "stop_hm": "09:30", "hold_windows": [],
                "target_condition": "肺部感染", "indication": "经验性抗感染",
                "discharge_med": False, "discharge_course": None,
            },
            {
                "name": "头孢曲松钠", "generic_name": "头孢曲松", "dose": "2.0g", "route": "静滴", "freq": "qd",
                "basis_type": "symptom_or_exam_trigger", "trigger_exam_id": "E2",
                "decide_day": 2, "decide_hm": "09:30", "start_day": 2, "start_hm": "10:00",
                "stop_day": 4, "stop_hm": "16:00", "hold_windows": [],
                "target_condition": "社区获得性肺炎", "indication": "Day2影像回报后换用抗感染方案",
                "discharge_med": False, "discharge_course": None,
            },
        ]
        specs = eng.build_v14_schedule(med_p, med_s)
        sup_d2 = [sp for sp in specs if sp["role"] == "SUP" and sp["day"] == 2]
        self.assertEqual(len(sup_d2), 1)
        self.assertEqual(sup_d2[0]["time"], "10:00")

        idx_d2 = specs.index(sup_d2[0])
        vis_d2 = proj.project_v14_context(
            med_p, med_s, sup_d2[0], visibility_mode="causal", prior_specs=specs[:idx_d2],
            sanitize_fn=eng._sanitize_causal_basis_text,
        )
        p_d2 = prompts.build_v10_turn_prompt(
            med_p, med_s, sup_d2[0], vis_d2, "", prev_spec=specs[idx_d2 - 1], is_first_turn=False,
        )
        self.assertIn("跨文书衔接要求", p_d2)
        self.assertIn("头孢曲松钠", p_d2)
        self.assertIn("左氧氟沙星注射液", p_d2)

        # Prompt without inter-note med transition omits handoff reminder
        vis_fp = proj.project_v14_context(
            med_p, med_s, specs[1], visibility_mode="causal", prior_specs=specs[:1],
            sanitize_fn=eng._sanitize_causal_basis_text,
        )
        p_fp = prompts.build_v10_turn_prompt(
            med_p, med_s, specs[1], vis_fp, "", prev_spec=specs[0], is_first_turn=False,
        )
        self.assertNotIn("跨文书衔接要求", p_fp)

        # Future perturbation invariance (B1) holds up through Day-2 SUP after schedule alignment
        med_p_alt, med_s_alt = copy.deepcopy(med_p), copy.deepcopy(med_s)
        med_p_alt["los"] = 8
        med_s_alt["exams"].append({
            "id": "E_FUT", "name": "降钙素原复查", "kind": "检验", "exam_status": "normal_exclusion",
            "order_day": 4, "order_hm": "08:30", "result_day": 4, "result_hm": "11:00",
            "pending_at_discharge": False, "finding": "PCT正常", "clinical_response": "感染控制停药",
        })
        med_s_alt["treatments"]["medications"].append({
            "name": "阿奇霉素片", "generic_name": "阿奇霉素", "dose": "0.5g", "route": "口服", "freq": "qd",
            "basis_type": "bedside_status", "trigger_exam_id": None,
            "decide_day": 4, "decide_hm": "09:30", "start_day": 4, "start_hm": "10:00",
            "stop_day": None, "stop_hm": None, "hold_windows": [],
            "target_condition": "社区获得性肺炎", "indication": "序贯巩固治疗",
            "discharge_med": True, "discharge_course": "出院后继续口服3天",
        })
        specs_alt = eng.build_v14_schedule(med_p_alt, med_s_alt)
        self.assertEqual(specs_alt[: idx_d2 + 1], specs[: idx_d2 + 1])
        m_base, m_alt = [], []
        eng.compile_medcourse_stay_v14(_CapFullClient(m_base), med_p, med_s, seed=42, specs=specs[: idx_d2 + 1])
        eng.compile_medcourse_stay_v14(_CapFullClient(m_alt), med_p_alt, med_s_alt, seed=42, specs=specs_alt[: idx_d2 + 1])
        self.assertEqual(m_base, m_alt)

    def test_09_preop_hold_after_surgery_contract_check(self):
        """Property 9: Rejects pre-op hold windows starting at or after op_start_hm without blocking valid post-op holds."""
        surg_p, surg_s = _core_suite._make_surg_profile(), _core_suite._make_surg_script()
        base_med = {
            "name": "低分子肝素钙注射液", "generic_name": "低分子肝素", "dose": "4100IU", "route": "皮下注射", "freq": "qd",
            "basis_type": "perioperative_prophylaxis", "trigger_exam_id": None,
            "decide_day": 0, "decide_hm": "10:00", "start_day": 0, "start_hm": "21:00",
            "stop_day": 4, "stop_hm": "21:00", "hold_windows": [],
            "target_condition": "围术期深静脉血栓预防", "indication": "围术期预防血栓形成",
            "discharge_med": False, "discharge_course": None,
        }
        # 1. Inverted pre-op hold: surgery do_day=2 op_start_hm=09:40, hold starts Day 2 21:00
        s_bad = copy.deepcopy(surg_s)
        bad_med = copy.deepcopy(base_med)
        bad_med["hold_windows"] = [{"start_day": 2, "end_day": 2, "hold_hm": "21:00", "resume_hm": "18:00", "reason": "术前12小时停用，术后12小时恢复"}]
        s_bad["treatments"]["medications"].append(bad_med)
        with self.assertRaises(ValueError) as ctx:
            eng.validate_script_contract(s_bad, surg_p)
        self.assertIn("CONTRACT_MED_PREOP_HOLD_AFTER_SURGERY", str(ctx.exception))

        # 2. Valid pre-op hold: starts Day 1 21:00 < Day 2 09:40
        s_ok_pre = copy.deepcopy(surg_s)
        ok_pre_med = copy.deepcopy(base_med)
        ok_pre_med["hold_windows"] = [{"start_day": 1, "end_day": 2, "hold_hm": "21:00", "resume_hm": "18:00", "reason": "术前12小时停用，术后恢复"}]
        s_ok_pre["treatments"]["medications"].append(ok_pre_med)
        eng.validate_script_contract(s_ok_pre, surg_p)

        # 3. Valid post-op hold: does not claim 术前, no false positive
        s_ok_post = copy.deepcopy(surg_s)
        ok_post_med = copy.deepcopy(base_med)
        ok_post_med["hold_windows"] = [{"start_day": 2, "end_day": 2, "hold_hm": "21:00", "resume_hm": "18:00", "reason": "术后创面渗血暂停一次"}]
        s_ok_post["treatments"]["medications"].append(ok_post_med)
        eng.validate_script_contract(s_ok_post, surg_p)

        # 4. Retry hint renders cleanly
        tips = prompts.build_v10_l2_retry_hints(ValueError("CONTRACT_MED_PREOP_HOLD_AFTER_SURGERY:低分子肝素钙注射液"))
        self.assertIn("术前暂停窗口时间倒挂", tips)

        # 5. Hold window schema clarification renders cleanly
        shape_s = json.dumps(prompts._planner_shape(surg_p, 56.0), ensure_ascii=False)
        self.assertIn("不代表末次给药", shape_s)
        self.assertIn("围术期术前暂停", shape_s)

    def test_10_completed_invasive_procedure_projection_wording(self):
        """Property 10: Completed invasive supportive_actions render as Completed Procedure (not Start+Stop) and preserve B1."""
        med_p, med_s = _core_suite._make_med_profile(), _core_suite._make_med_script()
        med_s["treatments"]["supportive_actions"] = [
            {
                "action": "肛门镜检查", "basis_type": "empiric_admission", "trigger_exam_id": None,
                "decide_day": 0, "decide_hm": "10:00", "start_day": 1, "start_hm": "09:30",
                "stop_day": 1, "stop_hm": "09:50", "is_invasive_procedure": True,
            },
            {
                "action": "温水坐浴", "basis_type": "empiric_admission", "trigger_exam_id": None,
                "decide_day": 0, "decide_hm": "09:50", "start_day": 0, "start_hm": "12:30",
                "stop_day": 1, "stop_hm": "09:40", "is_invasive_procedure": False,
            },
        ]
        prior = [
            {"doc_type": "hospital_record", "doc_type_cn": "入院记录", "role": "HR", "day": 0, "time": "09:30", "k": 0},
            {"doc_type": "progress_note", "doc_type_cn": "首次病程记录", "role": "FP", "day": 0, "time": "11:30", "k": 1},
        ]
        sup_spec = {"doc_type": "progress_note", "doc_type_cn": "主治医师查房记录", "role": "SUP", "day": 1, "time": "10:10", "k": 2}
        vis = proj.project_v14_context(
            med_p, med_s, sup_spec, visibility_mode="causal", prior_specs=prior,
            sanitize_fn=eng._sanitize_causal_basis_text,
        )
        changes = vis["supportive_changes_since_prev"]
        self.assertIn("已完成有创操作：肛门镜检查（09:30-09:50）", changes)
        self.assertNotIn("停用支持/非药物处置：肛门镜检查", changes)
        self.assertNotIn("新启动支持/非药物处置：肛门镜检查", changes)
        self.assertIn("停用支持/非药物处置：温水坐浴", changes)

        # Future Day-4+ perturbation keeps Day 1 10:10 projection byte-identical (B1)
        med_p_alt, med_s_alt = copy.deepcopy(med_p), copy.deepcopy(med_s)
        med_p_alt["los"] = 9
        med_s_alt["exams"].append({
            "id": "E_FUT_INV", "name": "复查血常规", "kind": "检验", "exam_status": "normal_exclusion",
            "order_day": 4, "order_hm": "08:00", "result_day": 4, "result_hm": "11:00",
            "pending_at_discharge": False, "finding": "好转", "clinical_response": "复查",
        })
        vis_alt = proj.project_v14_context(
            med_p_alt, med_s_alt, sup_spec, visibility_mode="causal", prior_specs=prior,
            sanitize_fn=eng._sanitize_causal_basis_text,
        )
        self.assertEqual(json.dumps(vis, sort_keys=True), json.dumps(vis_alt, sort_keys=True))

    def test_11_gi_endoscopy_biopsy_schedules_procedure_note(self):
        """Property 11: GI endoscopy/biopsy in exams schedules standalone invasive procedure note without triggering on prior external exams."""
        med_p, med_s = _core_suite._make_med_profile(), _core_suite._make_med_script()
        med_s["treatments"]["supportive_actions"] = []
        med_s["exams"].append({
            "id": "E_COLON", "name": "结肠镜检查并活检", "kind": "内镜", "exam_status": "abnormal_diagnostic",
            "order_day": 2, "order_hm": "08:30", "result_day": 2, "result_hm": "11:00",
            "pending_at_discharge": False, "finding": "直肠乙状结肠黏膜弥漫充血糜烂并多点活检", "clinical_response": "明确溃疡性结肠炎活动期",
        })
        evs = eng.detect_nonsurgical_invasive_events(med_p, med_s)
        self.assertEqual(len(evs), 1)
        self.assertEqual(evs[0]["day"], 2)
        self.assertEqual(evs[0]["doc_type_cn"], "有创操作及操作后观察记录")
        specs = eng.build_v14_schedule(med_p, med_s)
        proc_specs = [sp for sp in specs if sp["day"] == 2 and sp["doc_type_cn"] == "有创操作及操作后观察记录"]
        self.assertEqual(len(proc_specs), 1)
        self.assertEqual(proc_specs[0]["time"], "11:15")

        # External/prior endoscopy exam must NOT trigger inpatient procedure note
        med_s_ext = _core_suite._make_med_script()
        med_s_ext["treatments"]["supportive_actions"] = []
        med_s_ext["exams"].append({
            "id": "E_COLON_EXT", "name": "外院结肠镜检查", "kind": "内镜", "exam_status": "abnormal_secondary",
            "order_day": 0, "order_hm": "09:40", "result_day": 0, "result_hm": "10:00",
            "pending_at_discharge": False, "finding": "外院提示结肠炎症", "clinical_response": "参考",
        })
        self.assertEqual(eng.detect_nonsurgical_invasive_events(med_p, med_s_ext), [])

    def test_12_antithrombotic_gap_skips_continuous_unheld_and_aligns_pre(self):
        """Property 12: Continuous uninterrupted antithrombotics emit zero fake restart intervals; held/stopped meds align PRE and ANES cleanly under B1."""
        surg_p, surg_s = _core_suite._make_surg_profile(), _core_suite._make_surg_script()
        surg_p["los"] = 6
        surg_s["treatments"]["surgery"]["do_day"] = 3
        surg_s["treatments"]["surgery"]["plan_decide_day"] = 1
        surg_s["treatments"]["surgery"]["plan_decide_hm"] = "10:00"
        surg_s["treatments"]["surgery"]["pre_hm"] = "08:00"
        surg_s["treatments"]["surgery"]["planned_op_start_hm"] = "09:30"
        surg_s["treatments"]["surgery"]["planned_op_end_hm"] = "11:30"
        surg_s["treatments"]["surgery"]["op_start_hm"] = "09:35"
        surg_s["treatments"]["surgery"]["op_end_hm"] = "11:20"
        surg_s["treatments"]["surgery"]["ward_return_hm"] = "12:30"
        surg_s["treatments"]["surgery"]["anesthesia_and_pacu_detail"] = "全麻，术毕11:25入PACU"
        # Continuous uninterrupted PCI antiplatelet + held perioperative LMWH
        surg_s["treatments"]["medications"] = [
            {
                "name": "阿司匹林肠溶片", "generic_name": "阿司匹林", "dose": "100mg", "route": "口服", "freq": "每日一次",
                "basis_type": "empiric_admission", "decide_day": 0, "decide_hm": "09:40", "start_day": 0, "start_hm": "10:00",
                "stop_day": None, "stop_hm": None, "hold_windows": [], "discharge_med": True,
            },
            {
                "name": "低分子量肝素钙注射液", "generic_name": "低分子量肝素钙", "dose": "4100IU", "route": "皮下注射", "freq": "每日一次",
                "basis_type": "empiric_admission", "decide_day": 0, "decide_hm": "09:40", "start_day": 0, "start_hm": "18:00",
                "stop_day": 3, "stop_hm": "08:00",
                "hold_windows": [{"start_day": 3, "end_day": 4, "hold_hm": "08:00", "resume_hm": "12:00", "reason": "术前暂停"}],
                "discharge_med": False,
            },
        ]
        pre_spec = {"doc_type": "progress_note", "doc_type_cn": "术前小结", "role": "PRE", "day": 3, "time": "08:00", "k": 3}
        anes_spec = {"doc_type": "anesthesia_record", "doc_type_cn": "麻醉与术后复苏记录", "role": "ANES", "day": 3, "time": "12:30", "k": 5}
        ds_spec = {"doc_type": "discharge_summary", "doc_type_cn": "出院记录", "role": "DS", "day": 6, "time": "10:00", "k": 8}

        vis_pre = proj.project_v14_context(surg_p, surg_s, pre_spec, visibility_mode="causal", prior_specs=[], sanitize_fn=eng._sanitize_causal_basis_text)
        p_pre = prompts.build_v10_turn_prompt(surg_p, surg_s, pre_spec, vis_pre, "", is_first_turn=False)
        self.assertIn("低分子量肝素钙注射液", p_pre)
        self.assertIn("15小时30分钟", p_pre)
        self.assertNotIn("阿司匹林", "".join(str(x) for x in vis_pre["surg_visible"].get("verified_antithrombotic_gaps") or []))

        # B1 invariance for PRE when intraop op_start_hm & PACU detail change
        salt = copy.deepcopy(surg_s)
        salt["treatments"]["surgery"]["op_start_hm"] = "11:45"
        salt["treatments"]["surgery"]["anesthesia_and_pacu_detail"] = "硬膜外穿刺09:10"
        vis_pre_alt = proj.project_v14_context(surg_p, salt, pre_spec, visibility_mode="causal", prior_specs=[], sanitize_fn=eng._sanitize_causal_basis_text)
        self.assertEqual(json.dumps(vis_pre, sort_keys=True), json.dumps(vis_pre_alt, sort_keys=True))

        vis_anes = proj.project_v14_context(surg_p, surg_s, anes_spec, visibility_mode="causal", prior_specs=[pre_spec], sanitize_fn=eng._sanitize_causal_basis_text)
        p_anes = prompts.build_v10_turn_prompt(surg_p, surg_s, anes_spec, vis_anes, "", prev_spec=pre_spec, is_first_turn=False)
        self.assertIn("15小时35分钟", p_anes)
        self.assertNotIn("阿司匹林", "".join(str(x) for x in vis_anes["surg_visible"].get("verified_antithrombotic_gaps") or []))

        vis_ds = proj.project_v14_context(surg_p, surg_s, ds_spec, visibility_mode="causal", prior_specs=[pre_spec, anes_spec], sanitize_fn=eng._sanitize_causal_basis_text)
        ds_gaps_s = "".join(str(x) for x in vis_ds["surg_visible"].get("verified_antithrombotic_gaps") or [])
        self.assertNotIn("阿司匹林", ds_gaps_s)
        self.assertIn("15小时35分钟", ds_gaps_s)

    def test_13_sanitize_basis_strips_unordered_future_followup_lab_b1(self):
        """Property 13: _sanitize_causal_basis_text strips un-ordered future follow-up lab numbers while keeping visible values and obeying B1."""
        med_p, med_s = _core_suite._make_med_profile(), _core_suite._make_med_script()
        med_p["los"] = 4
        med_s["daily_states"] = med_s["daily_states"] + [copy.deepcopy(med_s["daily_states"][-1])]
        med_s["daily_states"][-1]["day"] = 3
        med_s["exams"] = [
            {
                "id": "EX_K0", "name": "血生化（电解质）", "kind": "检验", "exam_status": "abnormal_secondary",
                "order_day": 0, "order_hm": "09:40", "result_day": 0, "result_hm": "13:30",
                "pending_at_discharge": False, "finding": "血钾3.2mmol/L", "clinical_response": "补钾",
            },
            {
                "id": "EX_K_FUT", "name": "血钾复查", "kind": "检验", "exam_status": "normal_exclusion",
                "order_day": 2, "order_hm": "07:00", "result_day": 2, "result_hm": "13:00",
                "pending_at_discharge": False, "finding": "血钾4.0mmol/L，恢复正常", "clinical_response": "达标",
            },
        ]
        med_s["diagnosis_plan"]["secondary_diagnoses"] = [{
            "name": "低钾血症", "source": "admit_finding", "at_admission": True,
            "basis": "入院后电解质回报血钾3.2mmol/L，经氯化钾缓释片补钾后复查血钾4.0mmol/L",
        }]
        sup_d1 = {"doc_type": "progress_note", "doc_type_cn": "主治医师查房记录", "role": "SUP", "day": 1, "time": "09:00", "k": 2}
        vis_d1 = proj.project_v14_context(med_p, med_s, sup_d1, visibility_mode="causal", prior_specs=[], sanitize_fn=eng._sanitize_causal_basis_text)
        joined_notes = " ".join(vis_d1.get("secondary_dx_basis_notes") or [])
        self.assertIn("3.2mmol/L", joined_notes)
        self.assertNotIn("4.0mmol/L", joined_notes)

        # B1 invariance when the Day 2 future exam is removed/perturbed
        alt = copy.deepcopy(med_s)
        alt["exams"][1]["finding"] = "血钾4.5mmol/L"
        alt["exams"][1]["order_day"] = 3
        alt["exams"][1]["result_day"] = 3
        vis_alt = proj.project_v14_context(med_p, alt, sup_d1, visibility_mode="causal", prior_specs=[], sanitize_fn=eng._sanitize_causal_basis_text)
        self.assertEqual(json.dumps(vis_d1, sort_keys=True), json.dumps(vis_alt, sort_keys=True))

        # After Day 2 13:00 release, 4.0mmol/L is legally visible!
        sup_d3 = {"doc_type": "progress_note", "doc_type_cn": "主任医师查房记录", "role": "DAILY", "day": 3, "time": "09:00", "k": 3}
        vis_d3 = proj.project_v14_context(med_p, med_s, sup_d3, visibility_mode="causal", prior_specs=[sup_d1], sanitize_fn=eng._sanitize_causal_basis_text)
        self.assertIn("4.0mmol/L", " ".join(vis_d3.get("secondary_dx_basis_notes") or []))

    def test_14_proc_note_binds_exam_target_action(self):
        """Property 14: Exam-fallback invasive PROC notes bind explicit proc_target_action into focus and role guide."""
        med_p, med_s = _core_suite._make_med_profile(), _core_suite._make_med_script()
        med_s["treatments"]["supportive_actions"] = []
        med_s["exams"].append({
            "id": "E_EGD", "name": "胃镜检查", "kind": "内镜", "exam_status": "abnormal_secondary",
            "order_day": 1, "order_hm": "09:00", "result_day": 1, "result_hm": "11:00",
            "pending_at_discharge": False, "finding": "食管胃底静脉曲张", "clinical_response": "明确曲张程度",
        })
        specs = eng.build_v14_schedule(med_p, med_s)
        proc_sp = next(sp for sp in specs if sp["day"] == 1 and sp["doc_type_cn"] == "有创操作及操作后观察记录")
        self.assertEqual(proc_sp.get("proc_target_action"), "胃镜检查")
        idx_p = specs.index(proc_sp)
        vis_p = proj.project_v14_context(med_p, med_s, proc_sp, visibility_mode="causal", prior_specs=specs[:idx_p], sanitize_fn=eng._sanitize_causal_basis_text)
        prompt_p = prompts.build_v10_turn_prompt(med_p, med_s, proc_sp, vis_p, "", prev_spec=specs[idx_p - 1], is_first_turn=False)
        self.assertIn("关联事件：胃镜检查", vis_p["compiled_focus"])
        self.assertIn("本次有创操作目标项目：胃镜检查", prompt_p)

    def test_15_arithmetic_ledger_aligns_pacu_entry_and_disambiguates_postop_obs_time(self):
        """Property 15: Arithmetic ledger prefers explicit anesthesia_and_pacu_detail PACU entry time and distinguishes doc cutoff from bedside obs_hm."""
        surg_p, surg_s = _core_suite._make_surg_profile(), _core_suite._make_surg_script()
        surg_s["treatments"]["surgery"]["do_day"] = 1
        surg_s["treatments"]["surgery"]["op_start_hm"] = "10:30"
        surg_s["treatments"]["surgery"]["op_end_hm"] = "12:20"
        surg_s["treatments"]["surgery"]["pacu_in_hm"] = "12:35"
        surg_s["treatments"]["surgery"]["ward_return_hm"] = "13:15"
        surg_s["treatments"]["surgery"]["anesthesia_and_pacu_detail"] = "腰麻平稳，术毕12:20转入PACU，12:50评分6分后返房。"
        surg_s["daily_states"][1] = {
            "day": 1, "obs_hm": "16:00", "T": 36.7, "P": 76, "R": 17, "SBP": 130, "DBP": 81,
            "bedside_symptoms_signs": "伤口无渗血，疼痛可耐受", "bedside_monitoring": "生命体征平稳",
        }
        post_sp = {"doc_type": "progress_note", "doc_type_cn": "术后首次病程记录", "role": "POST", "day": 1, "time": "17:00", "k": 5}
        vis_post = proj.project_v14_context(surg_p, surg_s, post_sp, visibility_mode="causal", prior_specs=[], sanitize_fn=eng._sanitize_causal_basis_text)
        arith_txt = "\n".join(vis_post.get("verified_arithmetic_ledger") or [])
        self.assertIn("12:20-13:15", arith_txt)
        self.assertNotIn("12:35-13:15", arith_txt)
        self.assertIn("截至本文书时刻(17:00)距术毕(12:20)经过：4 小时 40 分钟", arith_txt)
        self.assertIn("截至床旁观测时刻(16:00)距术毕(12:20)仅 3 小时 40 分钟", arith_txt)

        # When bedside obs_hm == doc cur_hm ("17:00"), preserve original concise wording cleanly
        surg_s_same = copy.deepcopy(surg_s)
        surg_s_same["daily_states"][1]["obs_hm"] = "17:00"
        vis_post_same = proj.project_v14_context(surg_p, surg_s_same, post_sp, visibility_mode="causal", prior_specs=[], sanitize_fn=eng._sanitize_causal_basis_text)
        arith_same = "\n".join(vis_post_same.get("verified_arithmetic_ledger") or [])
        self.assertIn("距术毕经过：4 小时 40 分钟（尚未满 24 小时，勿写为术后已满24小时）", arith_same)
        self.assertNotIn("截至本文书时刻(", arith_same)


if __name__ == "__main__":
    unittest.main(verbosity=2)
