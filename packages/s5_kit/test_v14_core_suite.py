# -*- coding: utf-8 -*-
"""Comprehensive offline unittest suite for MedCourse v1.4.0 core engine, cohort filter,
invariants, NHS Prefix-Only baseline, 6 fail-safe guards, unified 4-arm auditor,
CDSS tool toggle, and Exam B blind packager/scorer round-trip.
"""
import ast
import copy
import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import kb_cdss_tools as kb_cdss
import run_v14_ablation as runner
import v10_event_projector as proj
import v10_prompts as prompts
import v14_cohort_filter as cf
import v14_core_engine as eng
import v14_quad_blind_pack_and_score as quad


def _make_med_profile():
    return {
        "admission_id": "V140T-MED-001",
        "idx": 0,
        "admit_date": "2025-03-10",
        "sex": "男",
        "age": 62.0,
        "age_text": "62岁",
        "dept": "呼吸内科一区",
        "primary_dx_raw": "社区获得性肺炎",
        "code3": "J15",
        "pregnant": False,
        "gest_weeks": None,
        "los": 5,
        "surgical": False,
        "suggested_procedure": None,
        "clean_comorbidities": ["高血压"],
        "use_kb_pathway": True,
        "weight_source": "synthetic_profile",
        "synthetic_weight_kg": 66.0,
    }


def _make_med_script():
    return {
        "dept": "呼吸内科一区",
        "weight_kg": 66.0,
        "weight_source": "synthetic_profile",
        "chief_complaint": "咳嗽、咳黄痰伴发热3天",
        "hpi": "患者3天前受凉后出现咳嗽、咳黄黏痰，伴发热，最高体温38.6℃，无胸痛及咯血，门诊建议住院进一步诊治。",
        "past_history": "既往高血压病史5年，平时规律口服氨氯地平5mg qd，血压控制可。否认药物过敏史。",
        "personal_family_history": "否认吸烟饮酒史，否认家族遗传病史。",
        "general_pe": "发育正常，神志清楚，心率96次/分，律齐，双肺呼吸音粗，余查体未见明显异常。",
        "specialty_pe": "右下肺可闻及少许湿性啰音，未闻及胸膜摩擦音，双下肢无水肿。",
        "diagnosis_plan": {
            "trajectory": "疑似->确诊",
            "primary_dx_full": "社区获得性肺炎（右肺下叶）",
            "admit_dx_name": "肺部感染待查",
            "admit_state": "疑似",
            "discharge_state": "确诊",
            "prior_evidence_source": "",
            "confirm_exam_id": "E2",
            "confirm_basis": "第1天胸部CT平扫示右肺下叶斑片状实变浸润影，确立社区获得性肺炎诊断",
            "secondary_diagnoses": [
                {"name": "高血压", "source": "pre_existing", "at_admission": True, "exam_id": None, "basis": "既往高血压病史5年，规律降压治疗"},
            ],
            "differentials": [
                {"name": "肺栓塞", "reason": "发热咳嗽需鉴别", "status": "clinical_distinction", "exclude_exam_id": None, "exclude_basis": "无突发胸痛及单侧下肢肿胀，以感染性咳黄痰为主"},
            ],
        },
        "exams": [
            {
                "id": "E1", "name": "血常规及C反应蛋白", "kind": "检验", "exam_status": "abnormal_diagnostic",
                "order_day": 0, "order_hm": "09:40", "result_day": 0, "result_hm": "12:30",
                "pending_at_discharge": False, "finding": "白细胞 13.8×10^9/L，CRP 68.5 mg/L",
                "clinical_response": "提示细菌感染，支持抗感染治疗",
            },
            {
                "id": "E2", "name": "胸部CT平扫", "kind": "影像", "exam_status": "abnormal_diagnostic",
                "order_day": 0, "order_hm": "10:00", "result_day": 1, "result_hm": "08:30",
                "pending_at_discharge": False, "finding": "右肺下叶可见斑片状渗出及实变影",
                "clinical_response": "确立社区获得性肺炎诊断",
            },
            {
                "id": "E3", "name": "痰培养及药敏", "kind": "培养", "exam_status": "normal_exclusion",
                "order_day": 1, "order_hm": "09:00", "result_day": 7, "result_hm": "14:00",
                "pending_at_discharge": True, "finding": "待回报",
                "clinical_response": "出院后门诊追踪培养结果",
            },
        ],
        "treatments": {
            "medications": [
                {
                    "name": "左氧氟沙星注射液", "generic_name": "左氧氟沙星", "dose": "0.5g", "route": "静滴", "freq": "qd",
                    "basis_type": "empiric_admission", "trigger_exam_id": None,
                    "decide_day": 0, "decide_hm": "10:00", "start_day": 0, "start_hm": "10:30",
                    "stop_day": 4, "stop_hm": "16:00", "hold_windows": [],
                    "target_condition": "社区获得性肺炎", "indication": "社区获得性肺炎经验性抗感染（目标总疗程21天）",
                    "discharge_med": False, "discharge_course": None,
                },
                {
                    "name": "左氧氟沙星片", "generic_name": "左氧氟沙星片", "dose": "0.5g", "route": "口服", "freq": "qd",
                    "basis_type": "bedside_status", "trigger_exam_id": None,
                    "decide_day": 4, "decide_hm": "16:00", "start_day": 4, "start_hm": "16:30",
                    "stop_day": None, "stop_hm": None, "hold_windows": [],
                    "target_condition": "社区获得性肺炎", "indication": "退热好转后序贯口服抗感染",
                    "discharge_med": True, "discharge_course": "出院后继续口服5天",
                },
                {
                    "name": "氨氯地平片", "generic_name": "氨氯地平", "dose": "5mg", "route": "口服", "freq": "qd",
                    "basis_type": "chronic_continuation", "trigger_exam_id": None,
                    "decide_day": 0, "decide_hm": "09:40", "start_day": 0, "start_hm": "10:00",
                    "stop_day": None, "stop_hm": None,
                    "hold_windows": [{"start_day": 2, "end_day": 2, "reason": "一过性血压偏低暂停1天"}],
                    "target_condition": "高血压", "indication": "基础高血压维持降压",
                    "discharge_med": True, "discharge_course": "长期维持口服",
                },
            ],
            "supportive_actions": [
                {
                    "action": "呼吸科住院吸氧及排痰护理", "basis_type": "empiric_admission", "trigger_exam_id": None,
                    "decide_day": 0, "decide_hm": "09:40", "start_day": 0, "start_hm": "10:00", "stop_day": 5, "stop_hm": "09:00",
                },
                {
                    "action": "出院后呼吸康复锻炼计划", "basis_type": "bedside_status", "trigger_exam_id": None,
                    "decide_day": 5, "decide_hm": "09:30", "start_day": 5, "start_hm": "11:30", "stop_day": None, "stop_hm": None,
                },
            ],
            "surgery": None,
        },
        "daily_states": [
            {"day": 0, "obs_hm": "09:30", "T": 38.4, "P": 96, "R": 21, "SBP": 148, "DBP": 88, "bedside_symptoms_signs": "咳嗽、咳黄痰，右下肺少许湿啰音", "bedside_monitoring": ""},
            {"day": 1, "obs_hm": "09:00", "T": 37.9, "P": 90, "R": 20, "SBP": 138, "DBP": 84, "bedside_symptoms_signs": "咳嗽略减，仍有低热", "bedside_monitoring": ""},
            {"day": 2, "obs_hm": "09:00", "T": 37.2, "P": 82, "R": 19, "SBP": 106, "DBP": 66, "bedside_symptoms_signs": "体温回落，晨起血压略低", "bedside_monitoring": ""},
            {"day": 3, "obs_hm": "14:00", "T": 36.7, "P": 78, "R": 18, "SBP": 128, "DBP": 78, "bedside_symptoms_signs": "精神好转，偶咳少许白痰", "bedside_monitoring": ""},
            {"day": 4, "obs_hm": "09:00", "T": 36.5, "P": 76, "R": 18, "SBP": 126, "DBP": 76, "bedside_symptoms_signs": "体温正常，饮食睡眠可", "bedside_monitoring": ""},
            {"day": 5, "obs_hm": "09:00", "T": 36.5, "P": 74, "R": 18, "SBP": 124, "DBP": 76, "bedside_symptoms_signs": "咳嗽明显缓解，复查平稳可出院", "bedside_monitoring": ""},
        ],
    }


def _make_surg_profile():
    return {
        "admission_id": "V140T-SURG-002",
        "idx": 1,
        "admit_date": "2025-04-01",
        "sex": "女",
        "age": 48.0,
        "age_text": "48岁",
        "dept": "普通外科一区",
        "primary_dx_raw": "慢性胆囊炎伴胆囊结石",
        "code3": "K80",
        "pregnant": False,
        "gest_weeks": None,
        "los": 5,
        "surgical": True,
        "suggested_procedure": "腹腔镜胆囊切除术",
        "clean_comorbidities": [],
        "use_kb_pathway": True,
        "weight_source": "synthetic_profile",
        "synthetic_weight_kg": 56.0,
    }


def _make_surg_script():
    return {
        "dept": "普通外科一区",
        "weight_kg": 56.0,
        "weight_source": "synthetic_profile",
        "chief_complaint": "反复右上腹隐痛1年，加重3天",
        "hpi": "患者1年前无明显诱因反复出现右上腹隐痛，外院B超提示胆囊结石，3天前进食油腻食物后腹痛再发加重。",
        "past_history": "既往体健，否认高血压糖尿病史，否认药物过敏史。",
        "personal_family_history": "适龄婚育，否认烟酒嗜好，否认家族遗传病史。",
        "general_pe": "发育正常，神志清楚，心率76次/分，律齐，心肺听诊未及异常。",
        "specialty_pe": "腹平软，右上腹轻压痛，无反跳痛及肌紧张，Murphy征可疑阳性。",
        "diagnosis_plan": {
            "trajectory": "确诊->确诊",
            "primary_dx_full": "慢性胆囊炎伴胆囊结石",
            "admit_dx_name": "慢性胆囊炎伴胆囊结石",
            "admit_state": "确诊",
            "discharge_state": "确诊",
            "prior_evidence_source": "反复右上腹痛病史及外院B超提示胆囊结石",
            "confirm_exam_id": None,
            "confirm_basis": "入院前外院B超及入院查体支持",
            "secondary_diagnoses": [],
            "differentials": [
                {"name": "消化性溃疡", "reason": "上腹痛需鉴别", "status": "clinical_distinction", "exclude_exam_id": None, "exclude_basis": "无周期性饥饿痛及反酸烧心史"},
            ],
        },
        "exams": [
            {
                "id": "E1", "name": "上腹部超声", "kind": "影像", "exam_status": "abnormal_diagnostic",
                "order_day": 0, "order_hm": "09:40", "result_day": 0, "result_hm": "13:30",
                "pending_at_discharge": False, "finding": "胆囊壁毛糙增厚，囊内见直径12mm强回声结石影伴声影",
                "clinical_response": "明确手术指征，拟择期腹腔镜手术",
            },
            {
                "id": "E2", "name": "胆囊切除标本病理检查", "kind": "病理", "exam_status": "abnormal_secondary",
                "order_day": 2, "order_hm": "11:45", "result_day": 4, "result_hm": "14:00",
                "pending_at_discharge": False, "finding": "慢性胆囊炎改变，胆囊黏膜慢性炎细胞浸润",
                "clinical_response": "与术中诊断一致，继续术后康复",
            },
        ],
        "treatments": {
            "medications": [
                {
                    "name": "头孢呋辛钠", "generic_name": "头孢呋辛", "dose": "1.5g", "route": "静滴", "freq": "q8h",
                    "basis_type": "perioperative_prophylaxis", "trigger_exam_id": None,
                    "decide_day": 2, "decide_hm": "09:15", "start_day": 2, "start_hm": "09:30",
                    "stop_day": 3, "stop_hm": "10:00", "hold_windows": [],
                    "target_condition": "围术期预防感染", "indication": "腹腔镜胆囊切除术围术期预防感染",
                    "discharge_med": False, "discharge_course": None,
                },
            ],
            "supportive_actions": [
                {
                    "action": "择期低脂饮食及围术期监测", "basis_type": "empiric_admission", "trigger_exam_id": None,
                    "decide_day": 0, "decide_hm": "09:40", "start_day": 0, "start_hm": "10:00", "stop_day": 5, "stop_hm": "09:00",
                },
            ],
            "surgery": {
                "name": "腹腔镜胆囊切除术",
                "do_day": 2,
                "plan_decide_day": 1,
                "plan_decide_hm": "10:00",
                "preop_trigger_exam_id": "E1",
                "pre_hm": "08:30",
                "planned_op_start_hm": "09:30",
                "planned_op_end_hm": "11:00",
                "anes_start_hm": "09:20",
                "op_start_hm": "09:40",
                "op_end_hm": "10:50",
                "pacu_in_hm": "11:00",
                "ward_return_hm": "11:45",
                "post_hm": "12:10",
                "anesthesia": "全身麻醉（气管插管）",
                "preop_eval": "心肺功能可耐受全麻，E1上腹超声确认胆囊结石，无绝对手术禁忌",
                "intraop_detail": "建立气腹，游离胆囊三角，夹闭切断胆囊管及胆囊动脉，完整切除胆囊，出血约15ml，术毕未留置引流管，标本送病理",
                "anesthesia_and_pacu_detail": "丙泊酚及瑞芬太尼诱导维持，术毕入PACU观察，Steward评分6分后11:45安返病房",
                "has_drain": False,
                "drain_remove_day": None,
                "drain_remove_hm": None,
                "has_pathology": True,
                "postop_plan": "术后常规补液镇痛，监测生命体征及腹部体征，术后6小时可饮水并逐步过渡低脂流食",
            },
        },
        "daily_states": [
            {"day": 0, "obs_hm": "09:30", "T": 36.6, "P": 76, "R": 18, "SBP": 122, "DBP": 74, "bedside_symptoms_signs": "右上腹轻压痛，无发热", "bedside_monitoring": ""},
            {"day": 1, "obs_hm": "09:00", "T": 36.5, "P": 74, "R": 18, "SBP": 120, "DBP": 74, "bedside_symptoms_signs": "腹痛缓解，完善术前准备", "bedside_monitoring": ""},
            {"day": 2, "obs_hm": "08:30", "T": 36.4, "P": 72, "R": 18, "SBP": 118, "DBP": 72, "bedside_symptoms_signs": "术前禁食水，生命体征平稳", "bedside_monitoring": ""},
            {"day": 2, "obs_hm": "12:00", "T": 36.7, "P": 78, "R": 18, "SBP": 124, "DBP": 76, "bedside_symptoms_signs": "全麻清醒返病房，右上腹穿刺孔敷料干洁无渗血", "bedside_monitoring": ""},
            {"day": 3, "obs_hm": "09:00", "T": 36.6, "P": 76, "R": 18, "SBP": 120, "DBP": 74, "bedside_symptoms_signs": "已肛门排气，逐步低脂流食", "bedside_monitoring": ""},
            {"day": 4, "obs_hm": "09:00", "T": 36.5, "P": 74, "R": 18, "SBP": 118, "DBP": 72, "bedside_symptoms_signs": "下床活动良好，穿刺口愈合好", "bedside_monitoring": ""},
            {"day": 5, "obs_hm": "09:00", "T": 36.4, "P": 72, "R": 18, "SBP": 120, "DBP": 74, "bedside_symptoms_signs": "恢复良好，准予出院", "bedside_monitoring": ""},
        ],
    }


def _clean_med_docs_for_specs(specs):
    by_role = {
        "HR": (
            "2025-03-10 09:30 入院记录\n主诉：咳嗽、咳黄痰伴发热3天。\n现病史：患者3天前受凉后出现咳嗽、咳黄黏痰，最高体温38.6℃。\n"
            "既往史：高血压病史5年，口服氨氯地平5mg qd。\n个人史与家族史：否认烟酒史。\n"
            "体格检查：T 38.4℃ P 96次/分 R 21次/分 BP 148/88mmHg，发育正常，神志清楚。\n"
            "专科情况：右下肺可闻及少许湿性啰音。\n辅助检查：血常规及C反应蛋白、胸部CT平扫已开具，结果待回报。\n"
            "入院诊断：\n1、肺部感染待查？\n2、高血压"
        ),
        "FP": (
            "2025-03-10 11:30 首次病程记录\n病例特点：老年男性，急性起病，咳嗽咳黄痰伴发热3天，右下肺少许湿性啰音。\n"
            "初步诊断：\n1、肺部感染待查？\n2、高血压\n"
            "拟诊讨论：考虑感染性肺部病变可能，血常规及C反应蛋白、胸部CT平扫尚待回报。\n"
            "鉴别诊断：需与肺栓塞鉴别，患者无突发胸痛及单侧下肢肿胀。\n"
            "诊疗计划：予左氧氟沙星注射液经验性抗感染，完善相关检查待回报。"
        ),
        "SUP": (
            "2025-03-11 09:00 主治医师查房记录\n今日主治医师查房：患者咳嗽略减，仍有低热。胸部CT平扫示右肺下叶斑片状渗出及实变影，"
            "明确社区获得性肺炎诊断。继续左氧氟沙星注射液静滴抗感染治疗，痰培养及药敏结果尚待回报。"
        ),
        "DAILY": (
            "2025-03-13 14:00 日常病程记录\n患者精神好转，体温正常，偶咳少许白痰。继续当前抗感染及降压治疗方案，观察病情变化。"
        ),
        "DS": (
            "性别：男；年龄：62岁；体重：66.0kg；科室：呼吸内科一区；入院时间：2025-03-10 09:30；出院时间：2025-03-15 10:00；住院天数：5天\n"
            "入院情况：患者因咳嗽、咳黄痰伴发热3天入院，入院查体：T 38.4℃ P 96次/分 R 21次/分 BP 148/88mmHg，右下肺可闻及少许湿性啰音。\n"
            "入院诊断：\n1、肺部感染待查？\n2、高血压\n"
            "诊疗经过：入院后血常规示白细胞 13.8×10^9/L，CRP 68.5 mg/L，2025-03-11胸部CT平扫示右肺下叶斑片状实变影，确诊社区获得性肺炎。"
            "予左氧氟沙星注射液静滴抗感染4天后改口服左氧氟沙星片序贯。痰培养及药敏尚待回报，嘱出院后门诊追踪结果。\n"
            "出院诊断：\n1、社区获得性肺炎（右肺下叶）\n2、高血压\n"
            "出院情况：体温正常，咳嗽明显缓解，生命体征平稳。\n"
            "出院医嘱：\n1、左氧氟沙星片 0.5g 口服 qd，出院后继续口服5天\n2、氨氯地平片 5mg 口服 qd，长期维持口服\n3、门诊随访追踪痰培养结果及呼吸康复锻炼。"
        ),
    }
    return [
        {
            "doc_type": sp["doc_type"], "day_offset": sp["day"], "time": sp["time"],
            "text": by_role.get(sp["role"], by_role["DAILY"]), "doc_type_cn": sp["doc_type_cn"],
            "k": sp["k"], "role": sp["role"],
        }
        for sp in specs
    ]


class TestV14CoreSuite(unittest.TestCase):
    def test_01_cohort_filter(self):
        ok_med, r1 = cf.is_eligible_adult_gen_med_surg(_make_med_profile())
        ok_surg, r2 = cf.is_eligible_adult_gen_med_surg(_make_surg_profile())
        self.assertTrue(ok_med and r1 == "eligible")
        self.assertTrue(ok_surg and r2 == "eligible")
        self.assertEqual(cf.classify_adult_stratum(_make_med_profile()), "internal_med")
        self.assertEqual(cf.classify_adult_stratum(_make_surg_profile()), "elective_surgery")

        bad_cases = [
            ({**_make_med_profile(), "age": 12}, "pediatric_lt18"),
            ({**_make_med_profile(), "los": 2}, "short_stay_lt3"),
            ({**_make_med_profile(), "pregnant": True}, "pregnant_flag"),
            ({**_make_med_profile(), "code3": "O80"}, "icd_ob_perinatal_congenital"),
            ({**_make_med_profile(), "primary_dx_raw": "孕39周待产"}, "ob_perinatal_dx"),
            ({**_make_med_profile(), "primary_dx_raw": "小儿支气管肺炎"}, "pediatric_dx"),
            ({**_make_med_profile(), "primary_dx_raw": "急性ST段抬高心肌梗死"}, "hyperacute_emergent_icu"),
            ({**_make_med_profile(), "primary_dx_raw": "创伤性休克"}, "hyperacute_emergent_icu"),
            ({**_make_med_profile(), "primary_dx_raw": "股骨颈骨折", "surgical": False}, "nonsurgical_structural_mismatch"),
            ({**_make_med_profile(), "primary_dx_raw": "卵巢良性囊肿", "surgical": False}, "nonsurgical_structural_mismatch"),
        ]
        for prof, exp_r in bad_cases:
            ok, reason = cf.is_eligible_adult_gen_med_surg(prof)
            self.assertFalse(ok)
            self.assertEqual(reason, exp_r)

        elig, excl = cf.filter_cohort([_make_med_profile(), _make_surg_profile()] + [p for p, _ in bad_cases])
        self.assertEqual(len(elig), 2)
        self.assertEqual(sum(len(v) for v in excl.values()), len(bad_cases))

    def test_02_invariant1_arithmetic_ledger(self):
        med_p, med_s = _make_med_profile(), _make_med_script()
        eng.validate_script_contract(med_s, med_p)
        ds_spec = {"role": "DS", "day": 5, "time": "10:00"}
        vis_ds = proj.project_v14_context(med_p, med_s, ds_spec, visibility_mode="causal")
        arith = vis_ds.get("verified_arithmetic_ledger") or []
        blob = "\n".join(arith)
        # 左氧氟沙星注射液: start=0, stop=4 -> 4 days, planned 21 days -> warning emitted
        self.assertIn("左氧氟沙星注射液", blob)
        self.assertIn("4 天", blob)
        self.assertIn("勿写为已完成21天疗程", blob)
        # 氨氯地平片: start=0, cur=5, hold=[2,2] -> 5 - 1 = 4 days
        self.assertIn("氨氯地平片", blob)
        self.assertIn("已扣除已发生暂停 1 天", blob)
        self.assertIn("约 4 天", blob)

        # OP vs ANES duration isolation
        surg_p, surg_s = _make_surg_profile(), _make_surg_script()
        eng.validate_script_contract(surg_s, surg_p)
        op_spec = {"role": "OP", "day": 2, "time": "10:50"}
        anes_spec = {"role": "ANES", "day": 2, "time": "11:45"}
        vis_op = proj.project_v14_context(surg_p, surg_s, op_spec, visibility_mode="causal")
        vis_anes = proj.project_v14_context(surg_p, surg_s, anes_spec, visibility_mode="causal")
        op_blob = "\n".join(vis_op.get("verified_arithmetic_ledger") or [])
        anes_blob = "\n".join(vis_anes.get("verified_arithmetic_ledger") or [])
        self.assertIn("手术实际耗时：70 分钟", op_blob)
        self.assertNotIn("PACU复苏时长", op_blob)
        self.assertNotIn("麻醉总时长", op_blob)
        self.assertIn("麻醉开始至返房跨度 145 分钟", anes_blob)
        self.assertIn("入PACU至返房跨度 45 分钟", anes_blob)

    def test_03_invariant2_pending_closure_ledger(self):
        med_p, med_s = _make_med_profile(), _make_med_script()
        # Hold amlodipine through discharge day 5 so held_at_discharge_meds triggers on DS
        med_s["treatments"]["medications"][2]["hold_windows"] = [{"start_day": 4, "end_day": 5, "reason": "出院前血压偏低暂缓"}]
        eng.validate_script_contract(med_s, med_p)
        ds_spec = {"role": "DS", "day": 5, "time": "10:00"}
        vis_ds = proj.project_v14_context(med_p, med_s, ds_spec, visibility_mode="causal")
        closure = vis_ds.get("pending_closure_ledger") or []
        c_blob = "\n".join(closure)
        self.assertIn("未回报检查待闭环：痰培养及药敏", c_blob)
        self.assertIn("出院仍处暂停状态药物：氨氯地平片", c_blob)
        self.assertIn("已拟定尚未实施处置：出院后呼吸康复锻炼计划", c_blob)

    def test_04_nhs_prefix_only_fairness_and_causality(self):
        med_p, med_s = _make_med_profile(), _make_med_script()
        eng.validate_script_contract(med_s, med_p)
        hr_spec = {"k": 0, "role": "HR", "day": 0, "time": "09:30", "doc_type": "hospital_record", "doc_type_cn": "入院记录"}
        p_vis = proj.project_v14_prefix_only_context(med_p, med_s, hr_spec)
        self.assertEqual(p_vis["visibility_mode"], "prefix_only")
        self.assertEqual(p_vis["admit_dx_name"], "肺部感染待查")
        self.assertNotEqual(p_vis["admit_dx_name"], med_s["diagnosis_plan"]["primary_dx_full"])
        evs_blob = "\n".join(p_vis["prefix_events"])
        # Day-0 prefix includes E1 ordered (not E1 finding, wait: E1 result_day == 0 so day-level prefix has E1 result on Day 0, NEVER Day 1 E2!)
        self.assertNotIn("右肺下叶可见斑片状渗出及实变影", evs_blob)
        self.assertIn("胸部CT平扫（待回报）", evs_blob)
        p_prompt = prompts.build_prefix_only_turn_prompt(med_p, med_s, hr_spec, p_vis, "", is_first_turn=True)
        self.assertIn(prompts.WRITER_FOOTER_V10, p_prompt)
        self.assertNotIn("核验参考：仅用于数值与状态核对", p_prompt)
        self.assertNotIn("待闭环事项参考", p_prompt)
        self.assertNotIn("右肺下叶可见斑片状渗出及实变影", p_prompt)

    def test_05_failsafe_6_guards_and_zero_false_positives(self):
        med_p, med_s = _make_med_profile(), _make_med_script()
        eng.validate_script_contract(med_s, med_p)
        specs_med = eng.build_v14_schedule(med_p, med_s, include_anes=True)
        clean_docs = _clean_med_docs_for_specs(specs_med)
        for sp, dc in zip(specs_med, clean_docs):
            fl, _ = eng.inspect_doc_failsafe_v14(sp, dc["text"], med_p, med_s)
            self.assertEqual(fl, [], f"Unexpected false positive on clean med doc {sp['role']}: {fl}")

        # Clean surgical docs across all roles
        surg_p, surg_s = _make_surg_profile(), _make_surg_script()
        eng.validate_script_contract(surg_s, surg_p)
        specs_surg = eng.build_v14_schedule(surg_p, surg_s, include_anes=True)
        surg_texts = {
            "HR": "2025-04-01 09:30 入院记录\n主诉：反复右上腹隐痛1年，加重3天。\n体格检查：T 36.6℃ P 76次/分 R 18次/分 BP 122/74mmHg。\n入院诊断：\n1、慢性胆囊炎伴胆囊结石",
            "FP": "2025-04-01 11:30 首次病程记录\n病例特点：中年女性，反复右上腹痛。\n初步诊断：\n1、慢性胆囊炎伴胆囊结石\n诊疗计划：完善上腹部超声，拟择期行腹腔镜胆囊切除术。",
            "SUP_PRE": "2025-04-01 16:00 主任医师查房记录\n今日主任医师查房：患者反复右上腹痛1年，目前生命体征平稳，右上腹轻压痛，拟完善相关检查后择期行腹腔镜胆囊切除术，已交代术前注意事项。",
            "SUP_POST": "2025-04-03 09:00 主任医师查房记录\n今日主任医师查房：患者昨日行腹腔镜胆囊切除术，目前生命体征平稳，无腹痛发热，切口敷料干洁，逐步恢复低脂流食。",
            "PRE": "2025-04-02 08:30 术前小结\n简要病情：诊断明确。\n术前诊断：慢性胆囊炎伴胆囊结石\n拟施手术名称和方式：腹腔镜胆囊切除术\n注意事项：术前禁食水，防范术后切口出血或感染风险。",
            "OP": "2025-04-02 10:50 手术记录\n手术日期及起止时间：2025-04-02 09:40-10:50\n术中诊断：慢性胆囊炎伴胆囊结石\n手术经过及术中所见：完整切除胆囊，出血约15ml，标本送病理。\n术后去向与送检：术毕送PACU继续监护。",
            "ANES": "2025-04-02 11:45 麻醉与术后复苏记录\n手术日期与起止时间：2025-04-02 09:40-10:50\nASA分级与术前评估：ASA II级。\nPACU复苏评分与出室返房生命体征：Steward评分6分，11:45安返病房，生命体征平稳。",
            "POST": "2025-04-02 12:10 术后首次病程记录\n手术时间：2025-04-02 09:40-10:50\n术后床旁生命体征与意识：意识清醒，T 36.7℃ P 78次/分 R 18次/分 BP 124/76mmHg。\n术后处理措施：术后第1天拟停用预防性头孢呋辛钠。",
            "DAILY": "2025-04-04 09:00 日常病程记录\n患者今日一般情况良好，下床活动正常，切口敷料干洁无渗血渗液，生命体征平稳，逐步恢复常规低脂饮食，继续术后康复观察。",
            "DS": "性别：女；年龄：48岁；科室：普通外科一区\n入院情况：BP 122/74mmHg\n入院诊断：慢性胆囊炎伴胆囊结石\n诊疗经过：2025-04-02行腹腔镜胆囊切除术，2025-04-04病理回报慢性胆囊炎。\n出院诊断：慢性胆囊炎伴胆囊结石\n出院情况：切口愈合良好。\n出院医嘱：低脂饮食，门诊随访。",
        }
        do_day = int(surg_s["treatments"]["surgery"]["do_day"])
        for sp in specs_surg:
            key = f"SUP_{'PRE' if int(sp['day']) < do_day else 'POST'}" if sp["role"] == "SUP" else sp["role"]
            fl, _ = eng.inspect_doc_failsafe_v14(sp, surg_texts[key], surg_p, surg_s)
            self.assertEqual(fl, [], f"Unexpected false positive on clean surg doc {key} (day={sp['day']}): {fl}")

        # Trigger each of the 6 guards explicitly
        self.assertIn("empty_doc_output", eng.inspect_doc_failsafe_v14(specs_med[0], "太短", med_p, med_s)[0])
        self.assertIn("markdown_or_middot", eng.inspect_doc_failsafe_v14(specs_med[0], clean_docs[0]["text"] + "\n**加粗**", med_p, med_s)[0])
        self.assertIn("placeholder_token", eng.inspect_doc_failsafe_v14(specs_med[0], clean_docs[0]["text"] + "\n[待填]", med_p, med_s)[0])
        self.assertIn("empty_dx_placeholder", eng.inspect_doc_failsafe_v14(specs_med[0], clean_docs[0]["text"] + "\n1、无", med_p, med_s)[0])
        self.assertIn("meta_talk", eng.inspect_doc_failsafe_v14(specs_med[0], clean_docs[0]["text"] + "\n作为AI说明：未提及", med_p, med_s)[0])
        self.assertIn("sex_anatomy_leak", eng.inspect_doc_failsafe_v14(specs_med[0], clean_docs[0]["text"] + "\n宫颈肥大", med_p, med_s)[0])
        self.assertIn("nonsurg_postop_word", eng.inspect_doc_failsafe_v14(specs_med[3], clean_docs[3]["text"] + "\n术后第2天切口愈合可。", med_p, med_s)[0])
        op_sp = next(s for s in specs_surg if s["role"] == "OP")
        self.assertIn("phantom_drain_mention", eng.inspect_doc_failsafe_v14(op_sp, surg_texts["OP"] + " 留置腹腔引流管1根。", surg_p, surg_s)[0])
        self.assertIn("op_pacu_or_post_end_leak", eng.inspect_doc_failsafe_v14(op_sp, surg_texts["OP"] + " PACU复苏Steward评分6分，11:45安返病房。", surg_p, surg_s)[0])
        pre_sp = next(s for s in specs_surg if s["role"] == "PRE")
        self.assertIn("preop_postop_leak", eng.inspect_doc_failsafe_v14(pre_sp, surg_texts["PRE"] + " 术中见胆囊充血，安返病房。", surg_p, surg_s)[0])
        post_sp = next(s for s in specs_surg if s["role"] == "POST")
        self.assertIn("post_missing_immediate_vitals", eng.inspect_doc_failsafe_v14(post_sp, "2025-04-02 12:10 术后首次病程记录\n手术时间：09:40-10:50\n患者安返病房，神志清，无特殊不适，继续观察病情变化。", surg_p, surg_s)[0])
        self.assertIn("postop_day_number_mismatch", eng.inspect_doc_failsafe_v14(post_sp, surg_texts["POST"].replace("术后处理措施：", "术后第1天已恢复普食。\n术后处理措施："), surg_p, surg_s)[0])
        self.assertIn("anes_or_post_future_clock", eng.inspect_doc_failsafe_v14(post_sp, surg_texts["POST"] + " 15:30患者已进食。", surg_p, surg_s)[0])
        fp_sp = specs_med[1]
        self.assertIn("future_structured_exam_leak", eng.inspect_doc_failsafe_v14(fp_sp, clean_docs[1]["text"] + " 胸部CT平扫示右肺下叶斑片状实变影。", med_p, med_s)[0])
        # Verify legitimate pre-admission lab history mentioning '1年前复查' in HR does NOT false-positive
        hr_with_prior = clean_docs[0]["text"].replace("既往史：高血压病史5年", "既往史：高血压病史5年，3年前院外体检血肌酐112μmol/L，1年前复查血肌酐115μmol/L")
        self.assertNotIn("future_structured_exam_leak", eng.inspect_doc_failsafe_v14(specs_med[0], hr_with_prior, med_p, med_s)[0])
        ds_sp = specs_med[-1]
        self.assertIn("ds_iv_takehome", eng.inspect_doc_failsafe_v14(ds_sp, clean_docs[-1]["text"] + "\n3、头孢曲松 2g 静滴 qd", med_p, med_s)[0])
        self.assertIn("premature_med_stop_claim", eng.inspect_doc_failsafe_v14(specs_med[3], clean_docs[3]["text"] + " 左氧氟沙星注射液已停药。", med_p, med_s)[0])

    def test_06_compile_medcourse_attempt0_passthrough(self):
        med_p, med_s = _make_med_profile(), _make_med_script()
        eng.validate_script_contract(med_s, med_p)
        specs = eng.build_v14_schedule(med_p, med_s, include_anes=True)
        clean_docs = _clean_med_docs_for_specs(specs)

        class _MockWriterClient:
            def __init__(self, seq_texts):
                self.seq = list(seq_texts)
                self.calls = 0
                self.model = "mock-writer"
                self.base_url = "http://mock"

            def generate(self, **kwargs):
                txt = self.seq[self.calls]
                self.calls += 1
                return {"text": txt, "finish": "stop", "prompt_tokens": 100, "completion_tokens": 120}

        cli = _MockWriterClient([d["text"] for d in clean_docs])
        adm = eng.compile_medcourse_stay_v14(cli, med_p, med_s, seed=42, specs=specs)
        self.assertEqual(cli.calls, len(specs))
        self.assertEqual(adm["meta"]["total_generate_calls"], len(specs))
        self.assertEqual(adm["meta"]["failsafe_retries"], 0)
        self.assertTrue(adm["meta"]["first_try_pass"])
        self.assertEqual(adm["meta"]["delivery_status"], "delivered_clean")
        self.assertEqual([d["text"] for d in adm["docs"]], [d["text"] for d in clean_docs])

        # Default failsafe_mode="structural": skips false semantic retries (Neer征/未提供) and retries only structural/truncation
        benign_prose = [clean_docs[0]["text"] + "\n专科查体：右肩Neer征阴性；家族史未提供更多细节。"] + [d["text"] for d in clean_docs[1:]]
        cli_s = _MockWriterClient(benign_prose)
        adm_s = eng.compile_medcourse_stay_v14(cli_s, med_p, med_s, seed=42, specs=specs)
        self.assertEqual(cli_s.calls, len(specs))
        self.assertEqual(adm_s["meta"]["failsafe_retries"], 0)
        self.assertEqual(adm_s["meta"]["failsafe_mode"], "structural")

        bad_short = [clean_docs[0]["text"], "太短"] + [d["text"] for d in clean_docs[1:]]
        cli_sh = _MockWriterClient(bad_short)
        adm_sh = eng.compile_medcourse_stay_v14(cli_sh, med_p, med_s, seed=42, specs=specs)
        self.assertEqual(cli_sh.calls, len(specs) + 1)
        self.assertEqual(adm_sh["meta"]["failsafe_retries"], 1)
        self.assertFalse(adm_sh["meta"]["first_try_pass"])

        # Legacy 6-guard mode still available for explicit reproduction of prior retry behavior
        bad_first = [clean_docs[0]["text"], clean_docs[1]["text"] + "\n作为AI：未提及"] + [d["text"] for d in clean_docs[1:]]
        cli2 = _MockWriterClient(bad_first)
        adm2 = eng.compile_medcourse_stay_v14(cli2, med_p, med_s, seed=42, specs=specs, failsafe_mode="legacy_6guard")
        self.assertEqual(cli2.calls, len(specs) + 1)
        self.assertEqual(adm2["meta"]["failsafe_retries"], 1)
        self.assertFalse(adm2["meta"]["first_try_pass"])
        self.assertEqual(adm2["meta"]["delivery_status"], "delivered_clean")

    def test_07_generate_case_script_no_cdss_tools_toggle(self):
        med_p, med_s = _make_med_profile(), _make_med_script()

        class _MockPlannerClient:
            def __init__(self):
                self.model = "mock-planner"
                self.base_url = ""
                self.tool_calls = 0
                self.gen_calls = 0

            def generate_with_tools(self, **kwargs):
                self.tool_calls += 1
                return {"text": json.dumps(med_s, ensure_ascii=False), "finish": "stop", "prompt_tokens": 200, "completion_tokens": 400, "tool_trace": []}

            def generate(self, **kwargs):
                self.gen_calls += 1
                return {"text": json.dumps(med_s, ensure_ascii=False), "finish": "stop", "prompt_tokens": 200, "completion_tokens": 400}

        cli = _MockPlannerClient()
        events = []
        with mock.patch("kb_cdss_tools.validate_script_cdss_invariants", side_effect=AssertionError("CDSS gate must be skipped")):
            sc, resp = eng.generate_case_script(
                cli, med_p, seed=123, enable_clinical_critic=False, enable_cdss_tools=False, attempt_recorder=events.append,
            )
        self.assertEqual(cli.tool_calls, 0)
        self.assertEqual(cli.gen_calls, 1)
        self.assertFalse(resp["cdss_tools_enabled"])
        self.assertTrue(all(ev.get("cdss_tools_enabled") is False for ev in events))
        self.assertEqual(sc["diagnosis_plan"]["primary_dx_full"], med_s["diagnosis_plan"]["primary_dx_full"])

        cli_on = _MockPlannerClient()
        with mock.patch("kb_cdss_tools.validate_script_cdss_invariants", return_value={"status": "pass", "violations": [], "insufficient_info": []}) as m_inv:
            _, resp_on = eng.generate_case_script(
                cli_on, med_p, seed=123, enable_clinical_critic=False, enable_cdss_tools=True,
            )
        self.assertEqual(cli_on.tool_calls, 1)
        self.assertTrue(m_inv.called)
        self.assertTrue(resp_on["cdss_tools_enabled"])

    def test_08_unified_audit_stay_v14(self):
        med_p, med_s = _make_med_profile(), _make_med_script()
        eng.validate_script_contract(med_s, med_p)
        specs = eng.build_v14_schedule(med_p, med_s, include_anes=True)
        clean_docs = _clean_med_docs_for_specs(specs)
        au_ok = eng.audit_stay_v14(med_p, med_s, specs, clean_docs)
        self.assertTrue(au_ok["all_clean"], f"Expected clean audit, got {au_ok}")

        # 1. Future exam leak
        bad_leak = [dict(d) for d in clean_docs]
        bad_leak[1]["text"] += " 胸部CT平扫示右肺下叶斑片状渗出影。"
        au_leak = eng.audit_stay_v14(med_p, med_s, specs, bad_leak)
        self.assertTrue(au_leak["explicit_future_exam_leak"])
        self.assertFalse(au_leak["all_clean"])

        # 2. Missing dx transition (Day-0 HR omits suspected marker)
        bad_dx = [dict(d) for d in clean_docs]
        bad_dx[0]["text"] = bad_dx[0]["text"].replace("肺部感染待查？", "社区获得性肺炎")
        au_dx = eng.audit_stay_v14(med_p, med_s, specs, bad_dx)
        self.assertTrue(au_dx["dx_transition_applicable"])
        self.assertFalse(au_dx["dx_transition_clean"])

        # 3. Premature course completion claim (PATIENT_03/04 style)
        bad_course = [dict(d) for d in clean_docs]
        bad_course[-1]["text"] += "\n患者左氧氟沙星注射液已完成21天疗程。"
        au_course = eng.audit_stay_v14(med_p, med_s, specs, bad_course)
        self.assertFalse(au_course["arithmetic_course_clean"])

        # 4. OP -> PACU leak
        surg_p, surg_s = _make_surg_profile(), _make_surg_script()
        eng.validate_script_contract(surg_s, surg_p)
        specs_surg = eng.build_v14_schedule(surg_p, surg_s, include_anes=True)
        surg_docs = [
            {
                "doc_type": sp["doc_type"], "day_offset": sp["day"], "time": sp["time"],
                "text": (
                    "2025-04-01 09:30 入院记录\n体格检查：T 36.6℃ P 76次/分 R 18次/分 BP 122/74mmHg\n入院诊断：慢性胆囊炎伴胆囊结石" if sp["role"] == "HR"
                    else ("2025-04-02 10:50 手术记录\n术毕PACU复苏Steward评分6分，11:45安返病房。" if sp["role"] == "OP"
                          else ("2025-04-02 12:10 术后首次病程记录\nT 36.7℃ P 78次/分 R 18次/分 BP 124/76mmHg" if sp["role"] == "POST"
                                else ("入院情况：BP 122/74mmHg\n入院诊断：慢性胆囊炎伴胆囊结石\n出院诊断：慢性胆囊炎伴胆囊结石\n出院医嘱：门诊随访。" if sp["role"] == "DS"
                                      else f"2025-04-01 11:30 {sp['doc_type_cn']}\n病情平稳，继续观察。")))
                ),
                "doc_type_cn": sp["doc_type_cn"], "k": sp["k"], "role": sp["role"],
            }
            for sp in specs_surg
        ]
        au_op = eng.audit_stay_v14(surg_p, surg_s, specs_surg, surg_docs)
        self.assertFalse(au_op["surgical_boundary_clean"])

    def test_09_quad_blind_build_and_score_roundtrip(self):
        self.assertEqual(quad.CONTRASTS_6[0], ("cond_M_medcourse", "cond_P_prefix_only"))
        med_p, med_s = _make_med_profile(), _make_med_script()
        specs = eng.build_v14_schedule(med_p, med_s, include_anes=True)
        docs = _clean_med_docs_for_specs(specs)

        with tempfile.TemporaryDirectory() as tmp:
            t_dirs = []
            t_keys = ["track1_ds", "track2_qw", "track3_rb"]
            for tk in t_keys:
                td = os.path.join(tmp, tk)
                os.makedirs(td, exist_ok=True)
                profs = []
                for idx in range(2):
                    base_p = _make_med_profile() if idx == 0 else _make_surg_profile()
                    p = {**base_p, "idx": idx, "admission_id": f"{tk}-{idx:02d}"}
                    profs.append(p)
                with open(os.path.join(td, "sampled_profiles.jsonl"), "w", encoding="utf-8") as f:
                    for p in profs:
                        f.write(json.dumps(p, ensure_ascii=False) + "\n")
                for arm in quad.ARMS_4:
                    ad = os.path.join(td, arm)
                    os.makedirs(ad, exist_ok=True)
                    for cand_fn in ("delivered_subset.jsonl", "all_candidates.jsonl"):
                        with open(os.path.join(ad, cand_fn), "w", encoding="utf-8") as f:
                            for p in profs:
                                row = {
                                    "admission_id": f"{p['admission_id']}-{arm}",
                                    "docs": docs,
                                    "meta": {
                                        "arm": arm, "pair_idx": p["idx"], "admit_date": p["admit_date"],
                                        "primary_dx_raw": p["primary_dx_raw"], "surgical": p["surgical"],
                                        "stratum": "elective_surgery" if p["surgical"] else "internal_med",
                                        "matched_kb_pathway": "K80" if p["surgical"] else "J15",
                                    },
                                }
                                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                t_dirs.append(td)

            blind_dir = os.path.join(tmp, "blind_pack")
            sealed_key = os.path.join(tmp, "sealed", "quad_key.json")
            pre_sha = os.path.join(tmp, "sealed", "pre_sha.json")
            locked_file = os.path.join(tmp, "locked_engine.txt")
            with open(locked_file, "w", encoding="utf-8") as lf:
                lf.write("frozen_v14_content")
            locked_manifest = os.path.join(tmp, "locked_manifest.json")
            with open(locked_manifest, "w", encoding="utf-8") as mf:
                json.dump({"locked_sha256": {locked_file: quad._sha256_file(locked_file)}}, mf)

            quad.cmd_build(SimpleNamespace(
                track_dirs=",".join(t_dirs),
                track_keys=",".join(t_keys),
                out_dir=blind_dir,
                sealed_key_out=sealed_key,
                pre_sha_out=pre_sha,
                n_per_track=0,
                patients_per_batch=2,
                seed=20261411,
                use_all_candidates=True,
            ))
            self.assertTrue(os.path.exists(sealed_key + ".sha256"))
            self.assertTrue(os.path.exists(pre_sha))

            # Build mock judge JSONL outputs favoring cond_M_medcourse > cond_P_prefix_only > cond_A > direct_matched
            with open(sealed_key, encoding="utf-8") as kf:
                key_obj = json.load(kf)
            resp_file = os.path.join(tmp, "mock_judge_resp.txt")
            arm_scores_target = {
                "cond_M_medcourse": 92,
                "cond_P_prefix_only": 80,
                "cond_A_unmasked": 76,
                "direct_matched": 72,
            }
            with open(resp_file, "w", encoding="utf-8") as rf:
                for kp in key_obj["patients"]:
                    l2a = kp["letter_to_arm"]
                    arms_payload = {}
                    for ltr in quad.CAND_LETTERS[:4]:
                        tot = arm_scores_target[l2a[ltr]]
                        q1 = tot // 4
                        q2 = tot // 4
                        q3 = tot // 4
                        q4 = tot - q1 - q2 - q3
                        arms_payload[ltr] = {
                            "qc1_completeness": q1, "qc2_chronology_anti_leak": q2,
                            "qc3_evidence_chain": q3, "qc4_treatment_safety": q4,
                            "total_score": tot,
                            "has_critical_omission": False, "has_temporal_leak_or_conflict": False,
                            "has_severe_safety_flaw": False, "archive_grade": "甲级" if tot >= 85 else "乙级",
                            "key_evidence": "ok",
                        }
                    ranking = sorted(quad.CAND_LETTERS[:4], key=lambda l: -arms_payload[l]["total_score"])
                    rf.write(json.dumps({
                        "patient_id": kp["patient_id"], "arms": arms_payload,
                        "ranking": ranking, "comparison_summary": "sorted by total",
                    }, ensure_ascii=False) + "\n")

            score_out = os.path.join(tmp, "scored_out")
            quad.cmd_score(SimpleNamespace(
                key=sealed_key, pre_sha=pre_sha, blind_dir=blind_dir,
                locked_manifest=locked_manifest, inputs=[resp_file],
                out_dir=score_out, version_label="v1.4.0",
                track_keys=",".join(t_keys), track_labels="",
            ))
            with open(os.path.join(score_out, "四臂并排病案质控拆封统计结果.json"), encoding="utf-8") as rjf:
                res_json = json.load(rjf)
            self.assertEqual(res_json["scored_patients"], 6)
            self.assertEqual(res_json["subgroups"]["pooled_k6"]["arm_stats"]["cond_M_medcourse"]["top1_wins"], 6)
            self.assertEqual(len(res_json["shared_dual_backbone_paired"]), 2)

            # Verify pre-sha tamper detection fails closed
            p0 = os.path.join(blind_dir, "prompted_batches", "PROMPT_BATCH_01.txt")
            with open(p0, "a", encoding="utf-8") as pf:
                pf.write("\nTAMPERED")
            with self.assertRaises(RuntimeError):
                quad.cmd_score(SimpleNamespace(
                    key=sealed_key, pre_sha=pre_sha, blind_dir=blind_dir,
                    locked_manifest="", inputs=[resp_file],
                    out_dir=score_out, version_label="v1.4.0",
                    track_keys="", track_labels="",
                ))

    def test_10_zero_legacy_imports_and_hygiene(self):
        new_files = (
            "v14_cohort_filter.py",
            "v14_core_engine.py",
            "run_v14_ablation.py",
            "v14_quad_blind_pack_and_score.py",
            "test_v14_core_suite.py",
        )
        forbidden_mods = {"v05_hybrid_engine", "v04_hybrid_engine", "medcourse", "g2_kit", "s5_common"}
        for fn in new_files:
            fp = os.path.join(_HERE, fn)
            with open(fp, encoding="utf-8") as f_src:
                src = f_src.read()
            self.assertNotIn("\u00b7", src, f"U+00B7 found in {fn}")
            self.assertNotIn("\u8131\u76f2", src, f"Forbidden term 1 found in {fn}")
            self.assertNotIn("\u8ba4\u8bc6\u8bba", src, f"Forbidden term 2 found in {fn}")
            tree = ast.parse(src, filename=fn)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, forbidden_mods, f"Forbidden import {alias.name} in {fn}")
                elif isinstance(node, ast.ImportFrom):
                    top = (node.module or "").split(".")[0]
                    self.assertNotIn(top, forbidden_mods, f"Forbidden import-from {node.module} in {fn}")

    def test_11_generic_validator_false_positive_regressions(self):
        # 1. Parenthetical methodology/anatomical/timing qualifiers excluded from exam match tokens, abbreviations kept
        bc_toks = eng._v10_proj._expand_exam_match_tokens({"name": "血培养（需氧+厌氧，双侧双瓶）"})
        self.assertIn("血培养", bc_toks)
        for bad_tok in ("需氧", "厌氧", "双瓶", "双侧", "双侧双瓶"):
            self.assertNotIn(bad_tok, bc_toks)
        emg_toks = eng._v10_proj._expand_exam_match_tokens({"name": "肌电图及神经传导速度（肩胛上神经）"})
        self.assertIn("肌电图", emg_toks)
        self.assertIn("神经传导速度", emg_toks)
        self.assertNotIn("肩胛上神经", emg_toks)
        tct_toks = eng._v10_proj._expand_exam_match_tokens({"name": "宫颈液基细胞学检查（TCT）"})
        self.assertIn("TCT", tct_toks)

        # 2. _structured_future_exam_details: no false positive on '回报前' / cross-comma '持续心电监护', still catches real leak
        med_p, med_s = _make_med_profile(), _make_med_script()
        med_s["exams"].append({
            "id": "E_MON", "name": "心电监护（持续）", "kind": "功能", "exam_status": "abnormal_secondary",
            "order_day": 0, "order_hm": "09:35", "result_day": 2, "result_hm": "09:00",
            "pending_at_discharge": False, "finding": "偶见室早", "clinical_response": "控制有效", "structured_metrics": {},
        })
        med_s["exams"].append({
            "id": "E_BC", "name": "血培养（需氧+厌氧，双侧双瓶）", "kind": "培养", "exam_status": "normal_exclusion",
            "order_day": 0, "order_hm": "10:20", "result_day": 2, "result_hm": "09:30",
            "pending_at_discharge": False, "finding": "培养2天（48小时）未见细菌生长", "clinical_response": "无血流感染", "structured_metrics": {},
        })
        # Empiric antibiotic citing 厌氧菌 / 革兰阴性菌 + 持续心电监护 after earlier reported exam must NOT false-positive
        h0, _ = eng._structured_future_exam_details(
            {"day": 0, "time": "10:10", "role": "DAILY"},
            "十二导联心电图示窦性心律，考虑感染，在留取血培养后经验性覆盖革兰阴性杆菌及厌氧菌，予静脉维持滴注并持续心电监护。",
            med_s, profile=med_p,
        )
        self.assertEqual(h0, [])
        h_bc_leak, _ = eng._structured_future_exam_details(
            {"day": 0, "time": "10:10", "role": "DAILY"},
            "血培养示革兰阴性杆菌生长。",
            med_s, profile=med_p,
        )
        self.assertTrue(any("E_BC" in x for x in h_bc_leak))
        # '结果回报前不排除其他病因' must NOT false-positive on future MRI
        med_s["exams"].append({
            "id": "E_MRI", "name": "右肩关节MRI", "kind": "影像", "exam_status": "abnormal_diagnostic",
            "order_day": 0, "order_hm": "10:30", "result_day": 1, "result_hm": "15:00",
            "pending_at_discharge": False, "finding": "冈上肌信号增高", "clinical_response": "支持卡压", "structured_metrics": {},
        })
        h_pre, _ = eng._structured_future_exam_details(
            {"day": 0, "time": "11:30", "role": "FP"},
            "完善右肩关节MRI检查，评估卡压情况，结果回报前不排除其他病因。",
            med_s, profile=med_p,
        )
        self.assertEqual(h_pre, [])
        # Actual leak MUST still be caught
        h_real, _ = eng._structured_future_exam_details(
            {"day": 0, "time": "11:30", "role": "FP"},
            "右肩关节MRI示冈上肌信号增高。",
            med_s, profile=med_p,
        )
        self.assertTrue(any("E_MRI" in x for x in h_real))

        # 3. Pre-admit source guard: non-diagnostic monitoring disclaimer passes, post-admit lab result fails
        sc3 = copy.deepcopy(med_s)
        sc3["diagnosis_plan"]["secondary_diagnoses"] = [{
            "name": "慢性肾脏病G3a期", "source": "pre_existing", "at_admission": True, "exam_id": None,
            "basis": "既往院前门诊记录血肌酐105μmol/L，持续超过3个月；入院后肾功能仅作用药安全监测与分期复核，不作为诊断起点。",
        }]
        eng._validate_pre_admit_source_time_guard(sc3, med_p)
        sc3_bad = copy.deepcopy(sc3)
        sc3_bad["diagnosis_plan"]["secondary_diagnoses"][0]["basis"] = "入院后复查肌酐132μmol/L，不作为诊断起点。"
        with self.assertRaises(ValueError):
            eng._validate_pre_admit_source_time_guard(sc3_bad, med_p)

        # 4. Culture 4h morning batch tolerance: 47h10m allows 培养2天(48h), rejects 培养3天(72h)
        sc4 = copy.deepcopy(med_s)
        eng.validate_script_contract(sc4, med_p)
        sc4_bad = copy.deepcopy(med_s)
        for ex in sc4_bad["exams"]:
            if ex["id"] == "E_BC":
                ex["finding"] = "培养3天（72小时）未见细菌生长"
        with self.assertRaises(ValueError):
            eng.validate_script_contract(sc4_bad, med_p)

        # 5. Prior bedside drain (closed thoracic / cath) exempt from bare '引流管' preop/nonsurg false positive
        sc5 = copy.deepcopy(med_s)
        sc5["treatments"]["supportive_actions"].append({
            "action": "右侧胸腔闭式引流", "basis_type": "bedside_status",
            "trigger_exam_id": None, "decide_day": 0, "decide_hm": "09:40",
            "start_day": 0, "start_hm": "10:00", "stop_day": 2, "stop_hm": "09:00",
        })
        sc5["daily_states"][1]["bedside_symptoms_signs"] = "胸痛缓解，右侧胸腔闭式引流管在位通畅，水封瓶偶见气泡。"
        eng.validate_script_contract(sc5, med_p)
        # Without prior bedside drain, bare '引流管' MUST still raise!
        sc5_nodrain = copy.deepcopy(med_s)
        sc5_nodrain["daily_states"][1]["bedside_symptoms_signs"] = "腹腔引流管在位通畅。"
        with self.assertRaises(ValueError):
            eng.validate_script_contract(sc5_nodrain, med_p)

        # 6. Upper-airway inspiratory stridor in specialty_pe does not collide with clear lower-lung auscultation
        sc6 = copy.deepcopy(med_s)
        sc6["general_pe"] = sc6["general_pe"] + " 双肺呼吸音粗，未闻及干湿性啰音。"
        sc6["specialty_pe"] = "气管居中，颈部可闻及吸气相哮鸣音，以颈部为著。"
        eng.validate_script_contract(sc6, med_p)
        sc6_bad = copy.deepcopy(sc6)
        sc6_bad["specialty_pe"] = "双肺下野可闻及明显湿啰音。"
        with self.assertRaises(ValueError) as ctx_r:
            eng.validate_script_contract(sc6_bad, med_p)
        self.assertIn("湿啰音", str(ctx_r.exception))

    def test_12_round2_generic_validator_regressions(self):
        # 1. ECG finding containing '未见病理性Q波' must NOT emit '病理', nor match '神经病理性疼痛'
        ecg_toks = eng._v10_proj._exam_analyte_tokens({"name": "心电图", "finding": "窦性心律，未见病理性Q波及ST-T改变"})
        self.assertNotIn("病理", ecg_toks)
        path_toks = eng._v10_proj._expand_exam_match_tokens({"name": "胆囊及结石病理"})
        self.assertNotIn("胆囊", path_toks)
        med_p, med_s = _make_med_profile(), _make_med_script()
        med_s["exams"].append({
            "id": "E_ECG", "name": "心电图", "kind": "功能", "exam_status": "normal_exclusion",
            "order_day": 0, "order_hm": "11:00", "result_day": 0, "result_hm": "11:40",
            "pending_at_discharge": False, "finding": "窦性心律，未见病理性Q波", "clinical_response": "正常", "structured_metrics": {},
        })
        h_pain, _ = eng._structured_future_exam_details(
            {"day": 0, "time": "11:30", "role": "FP"},
            "结合疼痛性质为烧灼样、针刺样，提示存在神经病理性疼痛成分。",
            med_s, profile=med_p,
        )
        self.assertEqual(h_pain, [])

        # 2. Semicolon-inherited pre-admission sentence cue exempts '入院前...；肝功能示...；腹部超声示...'
        sc2 = copy.deepcopy(med_s)
        sc2["exams"].append({
            "id": "E_LFT", "name": "肝功能", "kind": "检验", "exam_status": "abnormal_secondary",
            "order_day": 0, "order_hm": "12:00", "result_day": 0, "result_hm": "14:00",
            "pending_at_discharge": False, "finding": "TBIL 48.0μmol/L", "clinical_response": "黄疸", "structured_metrics": {},
        })
        sc2["exams"].append({
            "id": "E_US", "name": "腹部超声", "kind": "影像", "exam_status": "abnormal_diagnostic",
            "order_day": 0, "order_hm": "12:10", "result_day": 0, "result_hm": "13:40",
            "pending_at_discharge": False, "finding": "胆总管扩张", "clinical_response": "梗阻", "structured_metrics": {},
        })
        sc2["diagnosis_plan"]["prior_evidence_source"] = "入院前急诊血常规示WBC 14.2×10^9/L；肝功能示胆红素升高；腹部超声提示胆总管扩张。"
        eng._validate_pre_admit_source_time_guard(sc2, med_p)
        sc2["treatments"]["medications"][0]["indication"] = "入院时发热，院前血常规及C反应蛋白示白细胞升高，经验性抗感染。"
        sc2["hpi"] = sc2["hpi"] + " 院前血常规及C反应蛋白示白细胞升高。"
        eng._structured_future_exam_details({"day": 0, "time": "10:00", "role": "DAILY"}, sc2["treatments"]["medications"][0]["indication"], sc2, profile=med_p)
        h_mixed, _ = eng._structured_future_exam_details({"day": 0, "time": "10:00", "role": "DAILY"}, "入院时发热，院前肝功能示胆红素升高。", sc2, profile=med_p)
        self.assertEqual(h_mixed, [])
        sc2_bad = copy.deepcopy(sc2)
        sc2_bad["diagnosis_plan"]["prior_evidence_source"] = "既往高血压病史；入院时胸部CT示肺部炎症。"
        sc2_bad["exams"].append({
            "id": "E_CT", "name": "胸部CT", "kind": "影像", "exam_status": "abnormal_diagnostic",
            "order_day": 0, "order_hm": "12:20", "result_day": 0, "result_hm": "14:30",
            "pending_at_discharge": False, "finding": "肺部炎症", "clinical_response": "感染", "structured_metrics": {},
        })
        with self.assertRaises(ValueError):
            eng._validate_pre_admit_source_time_guard(sc2_bad, med_p)

        # 3. pending_at_discharge=True must have result > discharge cutoff (los, 10:00)
        sc3 = copy.deepcopy(med_s)
        sc3["exams"].append({
            "id": "E_PND", "name": "痰培养", "kind": "培养", "exam_status": "normal_exclusion",
            "order_day": 1, "order_hm": "08:00", "result_day": med_p["los"] + 2, "result_hm": "09:00",
            "pending_at_discharge": True, "finding": "培养中，暂未见致病菌生长。", "clinical_response": "出院后随访", "structured_metrics": {},
        })
        eng.validate_script_contract(sc3, med_p)
        sc3_bad = copy.deepcopy(sc3)
        next(ex for ex in sc3_bad["exams"] if ex["id"] == "E_PND")["result_day"] = med_p["los"]
        with self.assertRaises(ValueError) as ctx_pnd:
            eng.validate_script_contract(sc3_bad, med_p)
        self.assertIn("CONTRACT_PENDING_EXAM_BEFORE_DISCHARGE", str(ctx_pnd.exception))

        # 4. Non-pregnant female allows '异位妊娠' in differentials exclusion, still forbids pregnancy in hpi/dx/secondary
        fp = _make_med_profile()
        fp["sex"] = "女"
        fp["age"] = 32
        fp["pregnant"] = False
        sc4 = copy.deepcopy(med_s)
        sc4["diagnosis_plan"]["differentials"].append({
            "name": "异位妊娠破裂", "status": "clinical_distinction",
            "exclude_exam_id": None, "exclude_basis": "无停经史，目前临床排查暂不支持。",
        })
        eng.validate_script_contract(sc4, fp)
        sc4_bad = copy.deepcopy(sc4)
        sc4_bad["hpi"] = sc4_bad["hpi"] + " 患者目前明确妊娠12周。"
        with self.assertRaises(ValueError):
            eng.validate_script_contract(sc4_bad, fp)

        # 5. Prior bedside drain procedure allows '胸腔闭式引流术后第1天', still catches surgical '胸腔镜术后第1天'
        sp_s, ss_s = _make_surg_profile(), _make_surg_script()
        do_d = int(ss_s["treatments"]["surgery"]["do_day"])
        if do_d >= 2:
            ss_s["treatments"]["supportive_actions"].append({
                "action": "右侧胸腔闭式引流术（置管）", "basis_type": "bedside_status",
                "trigger_exam_id": None, "decide_day": 0, "decide_hm": "15:00",
                "start_day": 0, "start_hm": "15:30", "stop_day": do_d, "stop_hm": "09:00",
            })
            ss_s["daily_states"][1]["bedside_symptoms_signs"] = "胸腔闭式引流术后第1天，水封瓶偶见气泡，引流管在位通畅。"
            self.assertEqual(ss_s["daily_states"][1]["bedside_symptoms_signs"], ss_s["daily_states"][1]["bedside_symptoms_signs"])
            eng.validate_script_contract(ss_s, sp_s)
            ss_bad = copy.deepcopy(ss_s)
            ss_bad["daily_states"][1]["bedside_symptoms_signs"] = "腹腔镜术后第1天，切口敷料干燥。"
            with self.assertRaises(ValueError):
                eng.validate_script_contract(ss_bad, sp_s)

    def test_13_v141_fixes_and_3arm_timeline(self):
        # 1. Fix 1: discharge_med=True with post-discharge/longterm schedule never emits finite '原定目标总疗程约';
        #    op_mins readable hours+minutes & hours_since_op_end <24h guard
        med_p, med_s = _make_med_profile(), _make_med_script()
        med_s["treatments"]["medications"].append({
            "med_order_id": "M_DC", "name": "伊布替尼胶囊", "generic_name": "伊布替尼",
            "dose": "420mg", "route": "口服", "freq": "qd", "basis_type": "chronic_continuation",
            "decide_day": 1, "decide_hm": "09:00", "start_day": 1, "start_hm": "10:00",
            "stop_day": None, "stop_hm": None, "hold_windows": [],
            "target_condition": "慢淋", "indication": "较3个月前加重，予单药长期治疗",
            "discharge_med": True, "discharge_course": "出院后继续口服2周后门诊评估，长期维持",
        })
        ds_spec = {"role": "DS", "day": 5, "time": "10:00"}
        vis_dc = proj.project_v14_context(med_p, med_s, ds_spec, visibility_mode="causal")
        dc_arith = "\n".join(ln for ln in (vis_dc.get("verified_arithmetic_ledger") or []) if "伊布替尼" in ln)
        self.assertNotIn("原定目标总疗程约", dc_arith)
        self.assertNotIn("仍需约", dc_arith)
        self.assertIn("出院带药安排", dc_arith)

        surg_p, surg_s = _make_surg_profile(), _make_surg_script()
        vis_op = proj.project_v14_context(surg_p, surg_s, {"role": "OP", "day": 2, "time": "10:50"}, visibility_mode="causal")
        self.assertIn("手术实际耗时：70 分钟（即 约 1 小时 10 分钟，09:40-10:50）", "\n".join(vis_op.get("verified_arithmetic_ledger") or []))
        vis_sup_lt24 = proj.project_v14_context(surg_p, surg_s, {"role": "SUP", "day": 3, "time": "09:00"}, visibility_mode="causal")
        self.assertIn("尚未满 24 小时", "\n".join(vis_sup_lt24.get("verified_arithmetic_ledger") or []))
        vis_daily_ge24 = proj.project_v14_context(surg_p, surg_s, {"role": "DAILY", "day": 3, "time": "12:00"}, visibility_mode="causal")
        self.assertIn("已满 24 小时", "\n".join(vis_daily_ge24.get("verified_arithmetic_ledger") or []))

        # 2. Fix 2: routine meds/drain omit HH:MM in rendered text while time-critical meds & causal cutoff preserve HH:MM
        med_s2 = copy.deepcopy(med_s)
        med_s2["treatments"]["medications"].append({
            "med_order_id": "M_AC", "name": "依诺肝素钠注射液", "generic_name": "依诺肝素钠",
            "dose": "40mg", "route": "皮下注射", "freq": "q12h", "basis_type": "bedside_status",
            "decide_day": 1, "decide_hm": "08:00", "start_day": 1, "start_hm": "14:25",
            "stop_day": None, "stop_hm": None, "hold_windows": [],
            "target_condition": "预防血栓", "indication": "抗凝", "discharge_med": False,
        })
        vis_hm = proj.project_v14_context(
            med_p, med_s2, {"role": "SUP", "day": 1, "time": "15:00"},
            visibility_mode="causal", prior_specs=[{"role": "FP", "day": 0, "time": "11:30"}],
        )
        routine_lines = "\n".join(x for x in (vis_hm.get("active_meds") or []) if "氨氯地平片" in x)
        ac_lines = "\n".join(x for x in (vis_hm.get("active_meds") or []) if "依诺肝素" in x)
        self.assertNotIn("10:00", routine_lines)
        self.assertIn("14:25", ac_lines)
        # Causal cutoff before 14:25 MUST still exclude M_AC from active_meds
        vis_before = proj.project_v14_context(med_p, med_s2, {"role": "SUP", "day": 1, "time": "09:00"}, visibility_mode="causal")
        self.assertFalse(any("依诺肝素" in x for x in (vis_before.get("active_meds") or [])))

        # 3. Fix 3a: past scar recovery clause + Fix 3b: surgical different-day emergency PROC note + Fix 3c: sex pronoun guard
        f3, _ = eng.inspect_doc_failsafe_v14(
            {"role": "HR", "day": 0, "time": "09:30", "k": 0},
            "2025-03-10 09:30 入院记录\n主诉：发热3天。\n既往史：既往2年前行右肺上叶楔形切除术，术后恢复良好。\n家族史：父亲有高血压。",
            {**_make_med_profile(), "sex": "女"}, med_s,
        )
        self.assertEqual(f3, [])
        f3_sex, _ = eng.inspect_doc_failsafe_v14(
            {"role": "FP", "day": 0, "time": "11:30", "k": 1},
            "2025-03-10 11:30 首次病程记录\n病例特点：老年男性，急性起病，发热3天。家族史：父亲有高血压。",
            {**_make_med_profile(), "sex": "女"}, med_s,
        )
        self.assertIn("sex_pronoun_mismatch", f3_sex)
        f3_fam, _ = eng.inspect_doc_failsafe_v14(
            {"role": "FP", "day": 0, "time": "11:30", "k": 1},
            "2025-03-10 11:30 首次病程记录\n病例特点：老年女性，急性起病，发热3天；本病多见于男性；家族史：其兄有冠心病。",
            {**_make_med_profile(), "sex": "女"}, med_s,
        )
        self.assertNotIn("sex_pronoun_mismatch", f3_fam)

        surg_proc = copy.deepcopy(surg_s)
        surg_proc["treatments"]["supportive_actions"].append({
            "action": "输尿管支架置入（双J管置入术）", "basis_type": "bedside_status",
            "trigger_exam_id": None, "decide_day": 0, "decide_hm": "14:00",
            "start_day": 0, "start_hm": "15:00", "stop_day": 0, "stop_hm": "15:30",
        })
        surg_specs = eng.build_v14_schedule(surg_p, surg_proc, include_anes=True)
        self.assertTrue(any(sp["day"] == 0 and sp["doc_type_cn"] == "有创操作及操作后观察记录" for sp in surg_specs))

        # 4. Fix 4: OOKB diagnoses must NOT hit wrong KB pathways; true KB anchors remain intact
        ookb_1 = kb_cdss.search_clinical_pathways(["气管继发恶性肿瘤"], age=60, sex="男", pregnant=False)
        ookb_2 = kb_cdss.search_clinical_pathways(["右侧肩胛上卡压综合征"], age=50, sex="女", pregnant=False)
        self.assertEqual(ookb_1.get("matched_pathways"), [])
        self.assertEqual(ookb_2.get("matched_pathways"), [])
        kb_hit = kb_cdss.search_clinical_pathways(["社区获得性肺炎"], age=62, sex="男", pregnant=False)
        self.assertEqual(kb_hit["matched_pathways"][0]["pathway"], "社区获得性肺炎")

        # 5. Fix 5: 3-arm --arms + --include-exam-timeline blind build & score roundtrip (fixed_script + refusal guard)
        with self.assertRaises(ValueError) as ctx_refuse_tl:
            quad.build_rubric_body(("direct_matched", "cond_P_prefix_only", "cond_M_medcourse"), include_exam_timeline=True)
        self.assertIn("REFUSE_EXTERNAL_TIMELINE_FOR_DIRECT_OR_END_TO_END", str(ctx_refuse_tl.exception))
        arms3 = ("cond_A_unmasked", "cond_P_prefix_only", "cond_M_medcourse")
        with tempfile.TemporaryDirectory(prefix="v141_tri_test_") as tmp:
            t_dirs, t_keys = [], ["thinA_ds", "thinA_qw", "routeb_ds"]
            docs = _clean_med_docs_for_specs(eng.build_v14_schedule(med_p, med_s, include_anes=True))
            for ti, tk in enumerate(t_keys):
                td = os.path.join(tmp, tk)
                os.makedirs(td, exist_ok=True)
                profs = [{**med_p, "admission_id": f"V141T-{ti}-0{i}", "idx": i} for i in range(2)]
                with open(os.path.join(td, "sampled_profiles.jsonl"), "w", encoding="utf-8") as pf:
                    for p_it in profs:
                        pf.write(json.dumps(p_it, ensure_ascii=False) + "\n")
                with open(os.path.join(td, "scripts_and_schedules_pre_writer.jsonl"), "w", encoding="utf-8") as sf:
                    for p_it in profs:
                        sf.write(json.dumps({"pair_idx": p_it["idx"], "profile": p_it, "script": med_s, "specs": []}, ensure_ascii=False) + "\n")
                for arm in arms3:
                    ad_dir = os.path.join(td, arm)
                    os.makedirs(ad_dir, exist_ok=True)
                    with open(os.path.join(ad_dir, "all_candidates.jsonl"), "w", encoding="utf-8") as af:
                        for p_it in profs:
                            rec = {
                                "admission_id": f"{p_it['admission_id']}-{arm}",
                                "docs": docs,
                                "meta": {
                                    "pair_idx": p_it["idx"], "surgical": False, "stratum": "internal_med",
                                    "primary_dx_raw": p_it["primary_dx_raw"], "gate_rejected": False,
                                },
                            }
                            af.write(json.dumps(rec, ensure_ascii=False) + "\n")
                t_dirs.append(td)

            blind_dir = os.path.join(tmp, "blind_tri")
            sealed_key = os.path.join(tmp, "SEALED_TRI_KEY.json")
            pre_sha = os.path.join(tmp, "tri_pre_sha.json")
            quad.cmd_build(SimpleNamespace(
                track_dirs=",".join(t_dirs), track_keys=",".join(t_keys),
                out_dir=blind_dir, sealed_key_out=sealed_key, pre_sha_out=pre_sha,
                n_per_track=0, patients_per_batch=2, seed=20261421, use_all_candidates=True,
                arms=",".join(arms3), include_exam_timeline=True, eval_track="fixed_script",
            ))
            with open(os.path.join(blind_dir, "ALL_QUAD_PATIENTS.txt"), encoding="utf-8") as af:
                all_txt = af.read()
            self.assertIn("参考检查与手术关键相对时间表", all_txt)
            self.assertNotIn("候选病案 D", all_txt)
            with open(sealed_key, encoding="utf-8") as kf:
                kobj = json.load(kf)
            resp_p = os.path.join(tmp, "tri_resp.txt")
            target = {"cond_M_medcourse": 90, "cond_P_prefix_only": 78, "cond_A_unmasked": 70}
            with open(resp_p, "w", encoding="utf-8") as rf:
                for kp in kobj["patients"]:
                    l2a = kp["letter_to_arm"]
                    apay = {}
                    for ltr in ("A", "B", "C"):
                        tot = target[l2a[ltr]]
                        q1 = q2 = q3 = tot // 4
                        apay[ltr] = {
                            "qc1_completeness": q1, "qc2_chronology_anti_leak": q2,
                            "qc3_evidence_chain": q3, "qc4_treatment_safety": tot - q1 - q2 - q3,
                            "total_score": tot, "has_critical_omission": False,
                            "has_temporal_leak_or_conflict": False, "has_severe_safety_flaw": False,
                            "archive_grade": "甲级" if tot >= 85 else "乙级", "key_evidence": "ok",
                        }
                    rf.write(json.dumps({
                        "patient_id": kp["patient_id"], "arms": apay,
                        "ranking": sorted(("A", "B", "C"), key=lambda l: -apay[l]["total_score"]),
                        "comparison_summary": "3-arm ok",
                    }, ensure_ascii=False) + "\n")
            s_out = os.path.join(tmp, "tri_score_out")
            quad.cmd_score(SimpleNamespace(
                key=sealed_key, pre_sha=pre_sha, blind_dir=blind_dir, locked_manifest="",
                inputs=[resp_p], out_dir=s_out, version_label="v1.4.1",
                track_keys=",".join(t_keys), track_labels="",
            ))
            with open(os.path.join(s_out, "三臂并排病案质控拆封统计结果.json"), encoding="utf-8") as sf:
                sj = json.load(sf)
            self.assertEqual(sj["scored_patients"], 6)
            self.assertEqual(sj["subgroups"]["pooled_k6"]["arm_stats"]["cond_M_medcourse"]["top1_wins"], 6)

    def test_14_v142_fixes_and_direct_header_symmetry(self):
        # 1. Fix 1: confirmed->confirmed primary_dx_full quantitative echo/staging qualifier masked before exam report
        med_p, med_s = _make_med_profile(), _make_med_script()
        sc1 = copy.deepcopy(med_s)
        sc1["diagnosis_plan"]["trajectory"] = "确诊->确诊"
        sc1["diagnosis_plan"]["admit_state"] = "确诊"
        sc1["diagnosis_plan"]["admit_dx_name"] = "持续性室性心动过速"
        sc1["diagnosis_plan"]["primary_dx_full"] = "持续性室性心动过速（高血压性心脏病可能，心功能Ⅱ级，LVEF 46%）"
        sc1["diagnosis_plan"]["confirm_exam_id"] = None
        sc1["exams"].append({
            "id": "E_ECHO", "name": "超声心动图", "kind": "功能", "exam_status": "abnormal_secondary",
            "order_day": 0, "order_hm": "09:45", "result_day": 1, "result_hm": "11:00",
            "pending_at_discharge": False, "finding": "左室射血分数46%，左室壁运动普遍减弱", "clinical_response": "评估心功能", "structured_metrics": {},
        })
        sc1["admission_snapshot"] = eng.build_admission_snapshot(med_p, sc1)
        self.assertEqual(sc1["admission_snapshot"]["admit_dx_full"], "持续性室性心动过速")
        self.assertIn("LVEF 46%", sc1["admission_snapshot"]["primary_dx_full"])
        vis_d0 = proj.project_v14_context(med_p, sc1, {"role": "HR", "day": 0, "time": "09:30"}, visibility_mode="causal")
        vis_d1_am = proj.project_v14_context(med_p, sc1, {"role": "SUP", "day": 1, "time": "09:00"}, visibility_mode="causal")
        vis_d1_pm = proj.project_v14_context(med_p, sc1, {"role": "DAILY", "day": 1, "time": "14:00"}, visibility_mode="causal")
        self.assertEqual(vis_d0["primary_dx_name"], "持续性室性心动过速")
        self.assertEqual(vis_d1_am["primary_dx_name"], "持续性室性心动过速")
        self.assertIn("LVEF 46%", vis_d1_pm["primary_dx_name"])

        # 2. Fix 2: Nerve block triggers independent PROC note
        sc2 = copy.deepcopy(med_s)
        sc2["treatments"]["supportive_actions"].append({
            "action": "超声引导下右侧肩胛上神经阻滞", "basis_type": "bedside_status",
            "trigger_exam_id": None, "decide_day": 2, "decide_hm": "14:00",
            "start_day": 2, "start_hm": "15:00", "stop_day": 2, "stop_hm": "15:20",
        })
        specs2 = eng.build_v14_schedule(med_p, sc2, include_anes=True)
        self.assertTrue(any(sp["day"] == 2 and sp["doc_type_cn"] == "有创操作及操作后观察记录" for sp in specs2))

        # 3. Fix 3: DS fails if pathology is already reported yet DS writes '待病理回报'; passes when a pending pathology exists
        surg_p, surg_s = _make_surg_profile(), _make_surg_script()
        f_stale, _ = eng.inspect_doc_failsafe_v14(
            {"role": "DS", "day": 5, "time": "10:00", "k": 8},
            "性别：女；年龄：48岁；科室：普通外科一区；入院时间：2025-04-01 09:30；出院时间：2025-04-06 10:00；住院天数：5天\n"
            "诊疗经过：第4天病理回报慢性胆囊炎。出院医嘱：1、注意饮食，待病理回报后门诊复诊。",
            surg_p, surg_s,
        )
        self.assertIn("ds_stale_pending_claim", f_stale)
        surg_pend = copy.deepcopy(surg_s)
        surg_pend["exams"].append({
            "id": "E_P2", "name": "免疫组化病理复核", "kind": "病理", "exam_status": "normal_exclusion",
            "order_day": 4, "order_hm": "15:00", "result_day": 8, "result_hm": "10:00",
            "pending_at_discharge": True, "finding": "待回报", "clinical_response": "门诊追踪",
        })
        f_ok_p, _ = eng.inspect_doc_failsafe_v14(
            {"role": "DS", "day": 5, "time": "10:00", "k": 8},
            "性别：女；年龄：48岁；科室：普通外科一区；入院时间：2025-04-01 09:30；出院时间：2025-04-06 10:00；住院天数：5天\n"
            "诊疗经过：第4天常规病理回报慢性胆囊炎，加做免疫组化待报。出院医嘱：1、门诊追踪病理结果。",
            surg_p, surg_pend,
        )
        self.assertNotIn("ds_stale_pending_claim", f_ok_p)

        # 4. Fix 4: audit_stay_v14 exempts cumulative post-discharge course statements while still catching false inpatient claims
        sc4 = copy.deepcopy(med_s)
        specs4 = eng.build_v14_schedule(med_p, sc4, include_anes=True)
        docs4 = _clean_med_docs_for_specs(specs4)
        docs4[-1]["text"] = docs4[-1]["text"].replace(
            "出院后继续口服5天",
            "出院后继续口服5天，累计疗程满10天，门诊随访",
        )
        docs4[-1]["text"] = docs4[-1]["text"].replace(
            "左氧氟沙星注射液静滴抗感染4天后改口服左氧氟沙星片序贯。",
            "左氧氟沙星注射液静滴抗感染4天后改口服左氧氟沙星片，出院后继续口服共5天，累计疗程满9天。",
        )
        au4_ok = eng.audit_stay_v14(med_p, sc4, specs4, docs4)
        self.assertTrue(au4_ok["arithmetic_course_clean"])
        docs4_bad = copy.deepcopy(docs4)
        docs4_bad[-1]["text"] += "\n住院期间左氧氟沙星注射液已完成21天疗程。"
        au4_bad = eng.audit_stay_v14(med_p, sc4, specs4, docs4_bad)
        self.assertFalse(au4_bad["arithmetic_course_clean"])

        # 5. Fix 5: direct_matched prompt enforces HH:MM on line 1, fallback preserves time, blind header renders HH:MM uniformly
        dm_prompt = eng.build_matched_direct_prompt(med_p, specs4)
        self.assertIn("YYYY-MM-DD HH:MM", dm_prompt)
        parsed_docs, err = eng._parse_matched_direct_stay(
            "===DOC|doc_type=hospital_record|role=HR|day=0|time=09:30|title=入院记录===\n" + docs4[0]["text"] + "\n"
            "===DOC|doc_type=progress_note|role=SUP|day=1|time=09:00|title=上级医师查房记录===\n" + docs4[2]["text"] + "\n"
            "===DOC|doc_type=discharge_summary|role=DS|day=5|time=10:00|title=出院记录===\n" + docs4[-1]["text"] + "\n",
            specs4,
        )
        self.assertIsNone(err)
        self.assertEqual(parsed_docs[1]["time"], "09:00")
        blind_blk = quad.render_blind_stay_v14({"docs": [{
            "doc_type": "hospital_record", "day_offset": 0, "time": "09:30", "k": 0, "role": "HR",
            "text": "主诉：咳嗽发热3天。\n现病史：...",
        }]}, "A")
        self.assertIn("--- 文书 1（住院第 0 天 09:30 | 入院记录）---", blind_blk)
        with self.assertRaises(ValueError):
            quad.build_rubric_body(("direct_matched", "cond_M_medcourse"), True, eval_track="end_to_end")
        rubric_e2e = quad.build_rubric_body(("direct_matched", "cond_M_medcourse"), False, eval_track="end_to_end")
        quad.audit_blind_texts_v14({"rubric_e2e": rubric_e2e})
        self.assertIn("并列竞赛名次", rubric_e2e)
        self.assertNotIn("本项封顶不超过 18 分", rubric_e2e)
        self.assertNotIn("本项不超过 16 分", rubric_e2e)
        self.assertIn("不因出现或缺少无临床必要性的阴性声明", rubric_e2e)
        rubric_fx = quad.build_rubric_body(("cond_P_prefix_only", "cond_T_ts_prefix", "cond_M_medcourse"), True, eval_track="fixed_script")
        quad.audit_blind_texts_v14({"rubric_fx": rubric_fx})
        self.assertIn("全麻术中常规监测置管", rubric_fx)
        self.assertIn("参考检查与手术相对时间表", rubric_fx)

    def test_15_v143_schema_critic_and_repeat_exam_fixes(self):
        # 1. Illness-onset duration vs planned_course_days (PATIENT_12 regression)
        self.assertEqual(
            proj._extract_planned_course_days_v14("带状疱疹病程4天，处于抗病毒治疗窗口期，予伐昔洛韦1.0g每日3次，疗程7天。"),
            7,
        )
        med_p, med_s = _make_med_profile(), _make_med_script()
        sc_hz = copy.deepcopy(med_s)
        sc_hz["treatments"]["medications"][0]["indication"] = "急性发作病程4天，拟抗病毒治疗，疗程7天。"
        sc_hz["treatments"]["medications"][0]["planned_course_days"] = 7
        sc_hz["treatments"]["medications"][0]["start_day"] = 0
        sc_hz["treatments"]["medications"][0]["stop_day"] = 5
        sc_hz["treatments"]["medications"][0]["stop_hm"] = "09:00"
        norm_hz = eng.normalize_script_format(sc_hz, med_p)
        self.assertEqual(norm_hz["treatments"]["medications"][0]["planned_course_days"], 7)
        vis_hz = proj.project_v14_context(med_p, norm_hz, {"role": "DS", "day": 5, "time": "10:00"}, visibility_mode="causal")
        ledger_txt = "\n".join(vis_hz.get("verified_arithmetic_ledger") or [])
        self.assertIn("原定 7 天周期", ledger_txt)
        self.assertNotIn("原定 4 天", ledger_txt)

        # 2. Antithrombotic dual gap (last-preop-to-restart vs postop-to-restart, PATIENT_03 regression)
        surg_p, surg_s = _make_surg_profile(), _make_surg_script()
        surg_p["los"] = 4
        sc_at = copy.deepcopy(surg_s)
        sc_at["treatments"]["surgery"]["do_day"] = 2
        sc_at["treatments"]["surgery"]["op_start_hm"] = "09:10"
        sc_at["treatments"]["surgery"]["op_end_hm"] = "11:40"
        sc_at["treatments"]["medications"].append({
            "name": "依诺肝素钠注射液", "generic_name": "依诺肝素", "dose": "40mg", "route": "皮下注射", "freq": "qd",
            "basis_type": "perioperative_prophylaxis", "trigger_exam_id": None,
            "decide_day": 1, "decide_hm": "17:00", "start_day": 1, "start_hm": "22:00",
            "stop_day": 4, "stop_hm": "08:00",
            "hold_windows": [{"start_day": 2, "end_day": 2, "reason": "术日暂停", "hold_hm": "06:00", "resume_hm": "20:00"}],
            "target_condition": "VTE预防", "indication": "围术期预防抗凝", "discharge_med": False,
        })
        gaps = proj._compute_verified_antithrombotic_gaps(
            sc_at["treatments"]["surgery"], sc_at["treatments"]["medications"],
            los=4, admit_date=surg_p["admit_date"], allow_postop=True,
        )
        self.assertTrue(any(
            g.get("postop_restart_gap_text") == "32小时20分钟" and g.get("total_interruption_gap_text") == "46小时0分钟"
            for g in gaps
        ))
        vis_ds_at = proj.project_v14_context(surg_p, sc_at, {"role": "DS", "day": 4, "time": "10:00"}, visibility_mode="causal")
        s_rule = eng._v10_prompts._format_surg_rule_v10(surg_p, vis_ds_at)
        self.assertIn("32小时20分钟", s_rule)
        self.assertIn("46小时0分钟", s_rule)

        # 3. discharge_dx_full switching & DS final diagnosis sync check (PATIENT_13 regression)
        sc_dx = copy.deepcopy(surg_s)
        sc_dx["diagnosis_plan"]["trajectory"] = "确诊->确诊"
        sc_dx["diagnosis_plan"]["admit_state"] = "确诊"
        sc_dx["diagnosis_plan"]["primary_dx_full"] = "左侧额叶大脑半球胶质瘤（考虑WHO Ⅰ-Ⅱ级）"
        sc_dx["diagnosis_plan"]["discharge_dx_full"] = "左侧额叶大脑半球弥漫性星形细胞瘤（WHO Ⅱ级）"
        norm_dx = eng.normalize_script_format(sc_dx, surg_p)
        self.assertEqual(norm_dx["diagnosis_plan"]["discharge_dx_full"], "左侧额叶大脑半球弥漫性星形细胞瘤（WHO Ⅱ级）")
        vis_pre = proj.project_v14_context(surg_p, norm_dx, {"role": "PRE", "day": 1, "time": "16:00"}, visibility_mode="causal")
        vis_ds_dx = proj.project_v14_context(surg_p, norm_dx, {"role": "DS", "day": 5, "time": "10:00"}, visibility_mode="causal")
        self.assertIn("考虑WHO Ⅰ-Ⅱ级", vis_pre["primary_dx_name"])
        self.assertEqual(vis_ds_dx["primary_dx_name"], "左侧额叶大脑半球弥漫性星形细胞瘤（WHO Ⅱ级）")
        f_dx_bad, _ = eng.inspect_doc_failsafe_v14(
            {"role": "DS", "day": 5, "time": "10:00", "k": 8},
            "入院情况：...诊疗经过：术后第4天病理回报WHO II级。\n出院诊断：1、左侧额叶大脑半球胶质瘤（考虑WHO Ⅰ-Ⅱ级）。\n出院情况：良好。\n出院医嘱：随访。",
            surg_p, norm_dx,
        )
        self.assertIn("ds_final_dx_mismatch", f_dx_bad)

        # 4. Same-name repeat ECG anti-leak + pending_repeat_exams + delayed report timeline note (PATIENT_11 / PATIENT_09)
        sc_rep = copy.deepcopy(med_s)
        sc_rep["exams"] = [
            {
                "id": "EX01", "name": "十二导联心电图（入院）", "kind": "功能", "exam_status": "abnormal_diagnostic",
                "order_day": 0, "order_hm": "09:40", "result_day": 0, "result_hm": "10:10",
                "pending_at_discharge": False, "finding": "频发室性早搏", "clinical_response": "抗心律失常", "structured_metrics": {},
            },
            {
                "id": "EX08", "name": "十二导联心电图（复查）", "kind": "功能", "exam_status": "abnormal_secondary",
                "order_day": 1, "order_hm": "08:30", "result_day": 2, "result_hm": "09:00",
                "pending_at_discharge": False, "finding": "室性早搏减少，无ST-T动态改变", "clinical_response": "评估疗效", "structured_metrics": {},
            },
        ]
        vis_d1 = proj.project_v14_context(med_p, sc_rep, {"role": "SUP", "day": 1, "time": "09:00"}, visibility_mode="causal")
        self.assertEqual([x["id"] for x in vis_d1.get("pending_repeat_exams") or []], ["EX08"])
        turn_p = eng._v10_prompts.build_v10_turn_prompt(
            med_p, sc_rep, {"k": 2, "role": "SUP", "day": 1, "time": "09:00", "doc_type": "progress_note", "doc_type_cn": "上级医师查房记录"},
            vis_d1, "", prev_spec={"role": "FP", "day": 0, "time": "10:00", "doc_type_cn": "首次病程记录"},
        )
        self.assertIn("同名复查尚待回报警报", turn_p)
        leaks_bad = eng._find_explicit_unreported_exam_result_leaks("今日复查心电图无动态缺血改变，较入院改善。", 1, "09:00", sc_rep["exams"])
        self.assertTrue(len(leaks_bad) >= 1)
        leaks_safe = eng._find_explicit_unreported_exam_result_leaks("拟明日复查十二导联心电图，结果待回报。", 1, "09:00", sc_rep["exams"])
        self.assertEqual(leaks_safe, [])
        vis_d2 = proj.project_v14_context(med_p, sc_rep, {"role": "DAILY", "day": 2, "time": "10:00"}, visibility_mode="causal")
        self.assertIn("真实回报日=住院第2天，开具于第1天", "\n".join(vis_d2.get("completed_event_timeline_card") or []))

        # 5. Schema is_invasive_procedure priority + expanded Critic/Planner prompts + removed dead regexes
        sc_inv = copy.deepcopy(med_s)
        sc_inv["treatments"]["supportive_actions"].append({
            "action": "局灶靶向消融治疗（Schema标记有创）", "is_invasive_procedure": True,
            "basis_type": "bedside_status", "trigger_exam_id": None,
            "decide_day": 2, "decide_hm": "14:00", "start_day": 2, "start_hm": "15:00", "stop_day": 2, "stop_hm": "15:30",
        })
        sc_inv["treatments"]["supportive_actions"].append({
            "action": "外周静脉穿刺留置针常规维护", "is_invasive_procedure": False,
            "basis_type": "bedside_status", "trigger_exam_id": None,
            "decide_day": 1, "decide_hm": "09:00", "start_day": 1, "start_hm": "09:30", "stop_day": 1, "stop_hm": "09:40",
        })
        evs_inv = eng.detect_nonsurgical_invasive_events(med_p, eng.normalize_script_format(sc_inv, med_p))
        self.assertEqual([e["day"] for e in evs_inv], [2])
        self.assertIn("梗阻伴活动性感染安全顺序", eng._v10_prompts.CRITIC_TASK)
        self.assertIn("严格区分单次静脉诱导负荷量", eng._v10_prompts.ROLE_GUIDES["ANES"])
        self.assertFalse(hasattr(eng, "_BARE_MD_RE"))
        self.assertFalse(hasattr(eng, "_ACUTE_DURATION_RE"))

    def test_16_v144_general_robustness_fixes(self):
        # 1. '未见' in differential / pre-admit basis caught against unreported MRCP (P11 regression)
        med_p, med_s = _make_med_profile(), _make_med_script()
        sc_nv = copy.deepcopy(med_s)
        sc_nv["exams"].append({
            "id": "E_MRCP", "name": "MRCP", "kind": "影像", "exam_status": "abnormal_secondary",
            "order_day": 0, "order_hm": "14:00", "result_day": 0, "result_hm": "16:30",
            "pending_at_discharge": False, "finding": "胆总管结石，未见占位性病变", "clinical_response": "明确梗阻病因", "structured_metrics": {},
        })
        sc_nv["diagnosis_plan"]["differentials"] = [{
            "name": "胆道恶性肿瘤", "reason": "鉴别", "status": "clinical_distinction",
            "exclude_exam_id": None, "exclude_basis": "MRCP未见胆道占位性病变，暂不考虑",
        }]
        with self.assertRaises(ValueError) as ctx_nv:
            eng._validate_pre_admit_source_time_guard(sc_nv, med_p)
        self.assertIn("E_MRCP", str(ctx_nv.exception))

        # 2. HPI '今日来我院急诊' duplicating Day-0 inpatient exam vs safe prior-day outside ER (P16 regression)
        sc_hpi_bad = copy.deepcopy(med_s)
        sc_hpi_bad["exams"].append({
            "id": "E_CT0", "name": "胸部CT平扫", "kind": "影像", "exam_status": "abnormal_diagnostic",
            "order_day": 0, "order_hm": "09:40", "result_day": 0, "result_hm": "12:30",
            "pending_at_discharge": False, "finding": "右侧大量气胸，肺大疱最大径约2.5cm", "clinical_response": "胸腔穿刺", "structured_metrics": {},
        })
        sc_hpi_bad["hpi"] = "患者1天前突发右侧胸痛，今日来我院急诊，急诊胸部CT平扫示右侧大量气胸，肺大疱最大径2.5cm，遂收住院。"
        with self.assertRaises(ValueError) as ctx_hpi:
            eng._validate_pre_admit_source_time_guard(sc_hpi_bad, med_p)
        self.assertIn("CONTRACT_PRE_ADMIT_HPI_DUPLICATES_DAY0_EXAM", str(ctx_hpi.exception))
        sc_hpi_ok = copy.deepcopy(sc_hpi_bad)
        sc_hpi_ok["hpi"] = "患者1天前（2025-03-09）突发胸痛，当晚于外院急诊行胸部CT平扫提示气胸约50%，今来我院进一步治疗。"
        eng._validate_pre_admit_source_time_guard(sc_hpi_ok, med_p)

        # Verify alias safety ("狭窄" alone from spine X-ray no longer triggers outpatient MRI stenosis) & clinic/pre-09:30/qualitative exemptions
        sc_narrow = copy.deepcopy(med_s)
        sc_narrow["exams"].extend([
            {
                "id": "E_LSP", "name": "腰椎正侧位X线", "kind": "影像", "exam_status": "abnormal_secondary",
                "order_day": 0, "order_hm": "10:20", "result_day": 0, "result_hm": "15:00",
                "pending_at_discharge": False, "finding": "L4/5椎间隙轻度狭窄", "clinical_response": "参考", "structured_metrics": {},
            },
            {
                "id": "E_ECG0", "name": "床旁12导联心电图", "kind": "功能", "exam_status": "abnormal_diagnostic",
                "order_day": 0, "order_hm": "09:35", "result_day": 0, "result_hm": "09:42",
                "pending_at_discharge": False, "finding": "II、III、aVF导联ST段抬高0.3mV", "clinical_response": "再灌注", "structured_metrics": {},
            },
            {
                "id": "E_CBC0", "name": "血常规", "kind": "检验", "exam_status": "abnormal_secondary",
                "order_day": 0, "order_hm": "10:00", "result_day": 0, "result_hm": "11:10",
                "pending_at_discharge": False, "finding": "WBC 13.5×10^9/L", "clinical_response": "抗感染", "structured_metrics": {},
            },
            {
                "id": "E_HIP0", "name": "左髋关节正位X线片", "kind": "影像", "exam_status": "abnormal_diagnostic",
                "order_day": 0, "order_hm": "10:00", "result_day": 0, "result_hm": "11:00",
                "pending_at_discharge": False, "finding": "左股骨颈骨折", "clinical_response": "骨科手术", "structured_metrics": {},
            },
        ])
        sc_narrow["diagnosis_plan"]["differentials"] = [{
            "name": "腰椎管狭窄症", "reason": "鉴别", "status": "clinical_distinction",
            "exclude_exam_id": None, "exclude_basis": "入院前门诊MRI未见椎管狭窄征象。",
        }]
        for ok_hpi in (
            "伤后由家属送至当地卫生院急诊，摄左髋关节正位X线片示左股骨颈骨折，遂转入我科。",
            "急诊心电图（2025-03-10 08:50）示ST段抬高0.3mV，收入院。",
            "患者今日来我院急诊就诊，急诊查血常规提示白细胞升高，遂收入我科。",
        ):
            sc_test_ok = copy.deepcopy(sc_narrow)
            sc_test_ok["hpi"] = ok_hpi
            eng._validate_pre_admit_source_time_guard(sc_test_ok, med_p)

        # 3. High-alert IV infusion dimensional math (P13 sole Safety redline regression)
        bad_iv = {
            "name": "盐酸胺碘酮注射液（维持）", "dose": "600mg", "route": "静脉滴注", "freq": "持续24小时",
            "iv_rate_spec": "600mg加入5%葡萄糖注射液500ml，以1mg/min（约42ml/h）微泵匀速静脉滴注24小时",
        }
        with self.assertRaises(ValueError) as ctx_iv:
            eng._check_iv_rate_dimensional_consistency(bad_iv)
        self.assertIn("CONTRACT_IV_RATE_MATH_MISMATCH", str(ctx_iv.exception))
        good_iv = {
            "name": "盐酸胺碘酮注射液（维持）", "dose": "600mg", "route": "静脉滴注", "freq": "持续24小时",
            "iv_rate_spec": "600mg加入5%葡萄糖注射液500ml，以0.42mg/min（约20.8ml/h）微泵匀速静脉滴注24小时",
        }
        eng._check_iv_rate_dimensional_consistency(good_iv)

        # 4. PACU explicit minutes check in Layer 2 & ledger lock (P06 regression)
        surg_p, surg_s = _make_surg_profile(), _make_surg_script()
        sc_pacu = copy.deepcopy(surg_s)
        sc_pacu["treatments"]["surgery"]["pacu_in_hm"] = "12:20"
        sc_pacu["treatments"]["surgery"]["ward_return_hm"] = "13:10"
        sc_pacu["treatments"]["surgery"]["post_hm"] = "13:30"
        sc_pacu["treatments"]["surgery"]["anesthesia_and_pacu_detail"] = "全麻满意，12:20入PACU，观察约30分钟后于13:10安返病房。"
        ex_map_p = {e["id"]: e for e in sc_pacu["exams"]}
        with self.assertRaises(ValueError) as ctx_pacu:
            eng._check_surgery_contract_v14(sc_pacu["treatments"]["surgery"], surg_p, sc_pacu["exams"], ex_map_p, surg_p["los"])
        self.assertIn("CONTRACT_SURGERY_PACU_DURATION_MISMATCH", str(ctx_pacu.exception))
        sc_pacu["treatments"]["surgery"]["anesthesia_and_pacu_detail"] = "全麻满意，12:20入PACU，观察约50分钟后于13:10安返病房。"
        eng._check_surgery_contract_v14(sc_pacu["treatments"]["surgery"], surg_p, sc_pacu["exams"], ex_map_p, surg_p["los"])

        # 5. PROC start-time cutoff isolation + cumulative course sum + conditional post-op CT exempt (P13/P14/P17)
        sc_proc = copy.deepcopy(med_s)
        sc_proc["treatments"]["supportive_actions"].append({
            "action": "心内电生理检查及标测", "is_invasive_procedure": True,
            "basis_type": "bedside_status", "trigger_exam_id": None,
            "decide_day": 2, "decide_hm": "08:30", "start_day": 2, "start_hm": "09:00", "stop_day": 2, "stop_hm": "11:30",
        })
        sc_proc["exams"].append({
            "id": "EX_HOLTER", "name": "24小时动态心电图", "kind": "功能", "exam_status": "abnormal_secondary",
            "order_day": 1, "order_hm": "08:30", "result_day": 2, "result_hm": "10:00",
            "pending_at_discharge": False, "finding": "室早186次", "clinical_response": "评估", "structured_metrics": {},
        })
        specs_pr = eng.build_v14_schedule(med_p, sc_proc, include_anes=True)
        proc_sp = next(sp for sp in specs_pr if sp.get("proc_start_hm") == "09:00")
        vis_pr = proj.project_v14_context(med_p, sc_proc, proc_sp, visibility_mode="causal")
        self.assertEqual([x["id"] for x in vis_pr.get("post_proc_start_exams") or []], ["EX_HOLTER"])
        tp_pr = eng._v10_prompts.build_v10_turn_prompt(
            med_p, sc_proc, proc_sp, vis_pr, "", prev_spec={"role": "SUP", "day": 1, "time": "09:00", "doc_type_cn": "上级医师查房记录"},
        )
        self.assertIn("操作前指征截断提醒", tp_pr)

        sc_sum = copy.deepcopy(med_s)
        sc_sum["treatments"]["medications"][1]["start_day"] = 0
        sc_sum["treatments"]["medications"][1]["discharge_med"] = True
        sc_sum["treatments"]["medications"][1]["discharge_course"] = "出院后继续口服4天"
        vis_sum = proj.project_v14_context(med_p, sc_sum, {"role": "DS", "day": 5, "time": "10:00"}, visibility_mode="causal")
        self.assertIn("累计总疗程约 9 天", "\n".join(vis_sum.get("verified_arithmetic_ledger") or []))

        ct_pend = [{
            "id": "EX-CT", "name": "颅脑CT（术后复查）", "kind": "影像", "exam_status": "normal_exclusion",
            "order_day": 2, "order_hm": "15:00", "result_day": 3, "result_hm": "09:10",
            "pending_at_discharge": False, "finding": "术区无出血增多", "clinical_response": "启动抗凝", "structured_metrics": {},
        }]
        self.assertEqual(
            eng._find_explicit_unreported_exam_result_leaks("拟于术后24小时复查颅脑CT未见明显出血增多后启动低分子肝素。", 2, "14:00", ct_pend),
            [],
        )

    def test_17_v145_architecture_ssot_and_repeat_exam_fixes(self):
        med_p, med_s = _make_med_profile(), _make_med_script()

        # 1. Cross-exam unit-aware numeric collision elimination (V144RB-00002 regression) vs genuine same-day repeat leak (P10)
        sc_rep = copy.deepcopy(med_s)
        sc_rep["exams"] = [
            {
                "id": "EX03", "name": "24小时尿蛋白定量", "kind": "检验", "exam_status": "abnormal_diagnostic",
                "order_day": 0, "order_hm": "09:45", "result_day": 1, "result_hm": "15:00",
                "pending_at_discharge": False, "finding": "24小时尿蛋白定量2.15g/24h，UACR 620mg/g", "clinical_response": "明确A3期", "structured_metrics": {},
            },
            {
                "id": "EX06", "name": "复查肾功能+电解质", "kind": "检验", "exam_status": "abnormal_secondary",
                "order_day": 3, "order_hm": "06:30", "result_day": 3, "result_hm": "09:00",
                "pending_at_discharge": False, "finding": "血肌酐172μmol/L，血钾4.8mmol/L", "clinical_response": "继续治疗", "structured_metrics": {},
            },
            {
                "id": "EX07", "name": "复查肾功能+电解质", "kind": "检验", "exam_status": "abnormal_secondary",
                "order_day": 7, "order_hm": "06:30", "result_day": 7, "result_hm": "09:00",
                "pending_at_discharge": False, "finding": "血肌酐165μmol/L，血钾4.5mmol/L，血钙2.15mmol/L", "clinical_response": "平稳", "structured_metrics": {},
            },
        ]
        hits_rb2, _ = eng._structured_future_exam_details(
            {"day": 3, "time": "14:30", "role": "DAILY"},
            "住院第1天回报24小时尿蛋白定量2.15g/24h。今日复查肾功能+电解质示血肌酐172μmol/L，血钾4.8mmol/L。",
            sc_rep, profile=med_p,
        )
        self.assertEqual(hits_rb2, [])

        sc_p10 = copy.deepcopy(med_s)
        sc_p10["exams"] = [
            {
                "id": "EXCBC", "name": "血常规", "kind": "检验", "exam_status": "abnormal_secondary",
                "order_day": 0, "order_hm": "10:00", "result_day": 0, "result_hm": "15:30",
                "pending_at_discharge": False, "finding": "血红蛋白118g/L", "clinical_response": "观察", "structured_metrics": {},
            },
            {
                "id": "EX24H", "name": "24小时尿蛋白定量", "kind": "检验", "exam_status": "abnormal_secondary",
                "order_day": 0, "order_hm": "10:30", "result_day": 1, "result_hm": "16:00",
                "pending_at_discharge": False, "finding": "24小时尿蛋白定量2.86g", "clinical_response": "评估", "structured_metrics": {},
            },
            {
                "id": "EXCBC2", "name": "血常规复查", "kind": "检验", "exam_status": "abnormal_secondary",
                "order_day": 7, "order_hm": "06:30", "result_day": 7, "result_hm": "10:30",
                "pending_at_discharge": False, "finding": "血红蛋白121g/L", "clinical_response": "稳定", "structured_metrics": {},
            },
            {
                "id": "EX24H2", "name": "24小时尿蛋白定量复查", "kind": "检验", "exam_status": "abnormal_secondary",
                "order_day": 6, "order_hm": "07:00", "result_day": 7, "result_hm": "16:00",
                "pending_at_discharge": False, "finding": "24小时尿蛋白定量1.92g", "clinical_response": "好转", "structured_metrics": {},
            },
        ]
        hits_p10, _ = eng._structured_future_exam_details(
            {"day": 7, "time": "09:00", "role": "SUP"},
            "今日24小时尿蛋白定量降至1.92g，血常规示血红蛋白121g/L。",
            sc_p10, profile=med_p,
        )
        self.assertTrue(len(hits_p10) >= 2)

        # 2. Time-series explicit repeat leaks (P03 postop X-ray & today DVT US, P11 endoscopy, P06 HR intraday ECG)
        surg_p, surg_s = _make_surg_profile(), _make_surg_script()
        sc_p03_ex = [
            {
                "id": "EX_X1", "name": "左髋关节正位X线片（急诊）", "kind": "影像", "exam_status": "abnormal_diagnostic",
                "order_day": 0, "order_hm": "07:50", "result_day": 0, "result_hm": "08:20",
                "pending_at_discharge": False, "finding": "左股骨颈骨折", "clinical_response": "收住院", "structured_metrics": {},
            },
            {
                "id": "EX_X2", "name": "左髋关节正位X线片（术后复查）", "kind": "影像", "exam_status": "abnormal_secondary",
                "order_day": 3, "order_hm": "09:10", "result_day": 3, "result_hm": "10:30",
                "pending_at_discharge": False, "finding": "内固定位置良好", "clinical_response": "继续康复", "structured_metrics": {},
            },
        ]
        self.assertTrue(eng._find_explicit_unreported_exam_result_leaks(
            "术后X线片示内固定位置良好。", 3, "09:00", sc_p03_ex, profile=surg_p, role="SUP", surg=surg_s["treatments"]["surgery"],
        ))
        self.assertTrue(eng._find_explicit_unreported_exam_result_leaks(
            "急诊查心电图示ST段抬高。", 0, "09:30",
            [{"id": "E01", "name": "心电图", "kind": "功能", "exam_status": "abnormal_diagnostic", "order_day": 0, "order_hm": "09:45", "result_day": 0, "result_hm": "09:52", "pending_at_discharge": False, "finding": "ST段抬高"}],
            profile=med_p, role="HR",
        ))

        # 3. audit_stay_v14 discharge_dx_full + CKD 24h protein & DS no bogus UACR masking
        self.assertEqual(proj._uacr_stage_from_finding("24小时尿蛋白定量2.86g"), "A3")
        sc_dx_tr = copy.deepcopy(med_s)
        sc_dx_tr["diagnosis_plan"]["trajectory"] = "疑似->确诊"
        sc_dx_tr["diagnosis_plan"]["admit_state"] = "疑似"
        sc_dx_tr["diagnosis_plan"]["admit_dx_name"] = "慢性肾炎综合征（疑似IgA肾病）"
        sc_dx_tr["diagnosis_plan"]["primary_dx_full"] = "慢性肾炎综合征（疑似IgA肾病）"
        sc_dx_tr["diagnosis_plan"]["discharge_dx_full"] = "IgA肾病，慢性肾脏病G3aA3期"
        sc_dx_tr["diagnosis_plan"]["confirm_exam_id"] = sc_dx_tr["exams"][0]["id"]
        specs_tr = eng.build_v14_schedule(med_p, sc_dx_tr, include_anes=True)
        docs_tr = _clean_med_docs_for_specs(specs_tr)
        docs_tr[0]["text"] = docs_tr[0]["text"].replace("社区获得性肺炎", "慢性肾炎综合征？")
        docs_tr[1]["text"] = docs_tr[1]["text"].replace("社区获得性肺炎", "慢性肾炎综合征？")
        docs_tr[-1]["text"] = docs_tr[-1]["text"].replace("出院诊断：\n1、社区获得性肺炎", "出院诊断：\n1、IgA肾病，慢性肾脏病G3aA3期")
        au_tr = eng.audit_stay_v14(med_p, sc_dx_tr, specs_tr, docs_tr)
        self.assertTrue(au_tr["dx_transition_clean"])
        vis_ckd_ds = proj.project_v14_context(med_p, {**med_s, "exams": sc_p10["exams"][:2]}, {"role": "DS", "day": 5, "time": "10:00"}, visibility_mode="causal")
        self.assertEqual(
            proj.check_unreported_staging_v10("慢性肾脏病G3aA3期", {**med_s, "exams": []}, (5, "10:00"), "DS", "causal")["masked_name"],
            "慢性肾脏病G3aA3期",
        )
        self.assertIsInstance(vis_ckd_ds, dict)

        # 4. KB polarity guard: 膀胱结石 must NOT match 膀胱肿瘤
        m_stone = eng.match_kb_v30_cards({"primary_dx_raw": "膀胱结石", "code3": "N21", "age": 55, "sex": "男", "surgical": True})
        self.assertNotEqual((m_stone.get("primary_card") or {}).get("kb_key"), "C67")

        # 5. Intraop pathology (>= op_start_hm), prior-day ER HPI, postop_plan conflict, weight-based IV physics, qw ledger, future removal, LMWH preop & I21 filter
        sc_path = copy.deepcopy(surg_s)
        sc_path["treatments"]["surgery"]["op_start_hm"] = "09:35"
        sc_path["exams"][-1]["order_day"] = sc_path["treatments"]["surgery"]["do_day"]
        sc_path["exams"][-1]["order_hm"] = "10:20"
        eng._check_surgery_contract_v14(sc_path["treatments"]["surgery"], surg_p, sc_path["exams"], {e["id"]: e for e in sc_path["exams"]}, surg_p["los"])

        sc_er_prev = copy.deepcopy(med_s)
        sc_er_prev["exams"].append({
            "id": "EX_B", "name": "生化全项", "kind": "检验", "exam_status": "abnormal_secondary",
            "order_day": 0, "order_hm": "10:10", "result_day": 0, "result_hm": "11:50",
            "pending_at_discharge": False, "finding": "血肌酐118μmol/L，血钾4.1mmol/L", "clinical_response": "监测", "structured_metrics": {},
        })
        sc_er_prev["hpi"] = "患者1年前确诊心衰，2025-03-09于我院急诊查血肌酐112μmol/L，今日入院进一步治疗。"
        eng._validate_pre_admit_source_time_guard(sc_er_prev, med_p)

        sc_pp = copy.deepcopy(surg_s)
        sc_pp["treatments"]["surgery"]["postop_plan"] = "术后6小时开始皮下注射依诺肝素预防血栓。"
        sc_pp["treatments"]["medications"].append({
            "name": "依诺肝素钠注射液", "dose": "4000IU", "route": "皮下注射", "freq": "qd",
            "start_day": 2, "start_hm": "21:30", "stop_day": None, "hold_windows": [],
        })
        with self.assertRaises(ValueError) as ctx_pp:
            eng._check_surgery_contract_v14(
                sc_pp["treatments"]["surgery"], surg_p, sc_pp["exams"], {e["id"]: e for e in sc_pp["exams"]},
                surg_p["los"], medications=sc_pp["treatments"]["medications"], weight_kg=56,
            )
        self.assertIn("CONTRACT_SURGERY_POSTOP_PLAN_MED_CONFLICT", str(ctx_pp.exception))

        with self.assertRaises(ValueError):
            eng._check_text_iv_rate_physics("瑞芬太尼0.15μg/(kg-min)持续泵注（配液：瑞芬太尼1mg溶于0.9%氯化钠注射液50mL，泵速0.5mL/h）。", weight_kg=56, label="ANES")
        eng._check_text_iv_rate_physics("瑞芬太尼0.15μg/(kg-min)持续泵注（配液：瑞芬太尼1mg溶于0.9%氯化钠注射液50mL，泵速25.2mL/h）。", weight_kg=56, label="ANES")

        sc_qw = copy.deepcopy(med_s)
        sc_qw["treatments"]["medications"].append({
            "name": "阿仑膦酸钠片", "dose": "70mg", "route": "口服", "freq": "每周一次",
            "decide_day": 1, "decide_hm": "09:00", "start_day": 1, "start_hm": "09:00",
            "stop_day": None, "stop_hm": None, "discharge_med": True, "hold_windows": [],
        })
        vis_qw = proj.project_v14_context(med_p, sc_qw, {"role": "DS", "day": 5, "time": "10:00"}, visibility_mode="causal")
        self.assertIn("按频次 每周一次 执行，不代表实际给药次数", "\n".join(vis_qw.get("verified_arithmetic_ledger") or []))

        sc_rem = copy.deepcopy(med_s)
        sc_rem["treatments"]["supportive_actions"].append({
            "action": "双侧鼻腔填塞物取出", "is_invasive_procedure": True,
            "basis_type": "bedside_status", "trigger_exam_id": None,
            "decide_day": 2, "decide_hm": "08:30", "start_day": 2, "start_hm": "09:00", "stop_day": 2, "stop_hm": "09:20",
        })
        sc_rem["daily_states"][2]["bedside_symptoms_signs"] = "生命体征平稳，双侧鼻腔填塞物已取出。"
        vis_rem = proj.project_v14_context(med_p, sc_rem, {"role": "SUP", "day": 2, "time": "09:00"}, visibility_mode="causal")
        self.assertNotIn("已取出", (vis_rem.get("daily_state") or {}).get("bedside_symptoms_signs") or "")

        sc_lmwh_pre = copy.deepcopy(surg_s)
        sc_lmwh_pre["treatments"]["medications"].append({
            "name": "依诺肝素钠注射液", "dose": "4000IU", "route": "皮下注射", "freq": "q12h",
            "basis_type": "perioperative_prophylaxis", "trigger_exam_id": None,
            "decide_day": 1, "decide_hm": "15:00", "start_day": 1, "start_hm": "16:00",
            "stop_day": 4, "stop_hm": "09:00", "discharge_med": False, "hold_windows": [],
        })
        rep_lmwh = kb_cdss.validate_script_cdss_invariants(sc_lmwh_pre, surg_p, strict_minute=True)
        self.assertIn("SCRIPT_PERIOP_LMWH_PREOP_GAP_VIOLATION", "\n".join(rep_lmwh.get("violations") or []))

        self.assertFalse(cf.is_eligible_adult_gen_med_surg({"primary_dx_raw": "急性下壁心肌梗死", "code3": "I21", "age": 70, "los": 5, "surgical": False})[0])
        f_mt, _ = [], []
        eng._check_meta_talk_fail("穿刺桡动脉（或股动脉，真值未明确具体穿刺部位）。", f_mt, [])
        self.assertIn("meta_talk", f_mt)

    def test_18_v146_deregex_truncation_and_sampling_fixes(self):
        med_p, med_s = _make_med_profile(), _make_med_script()
        surg_p, surg_s = _make_surg_profile(), _make_surg_script()

        # 1. Pre-admit FP removed: '住院期间无需特殊处理' passes; future date & future exam leak still blocked
        sc_ok = copy.deepcopy(med_s)
        sc_ok["diagnosis_plan"]["secondary_diagnoses"] = [{
            "name": "脂肪肝", "source": "pre_existing", "at_admission": True, "exam_id": None,
            "basis": "3年前体检腹部超声提示脂肪肝，既往无肝功能失代偿证据，住院期间无需特殊处理。",
        }]
        eng._validate_pre_admit_source_time_guard(sc_ok, med_p)

        # 2. Comma-scoped postop_plan conflict: cefuroxime 24h doesn't collide with enoxaparin 8h20m
        sc_pp_ok = copy.deepcopy(surg_s)
        sc_pp_ok["treatments"]["surgery"]["op_end_hm"] = "11:40"
        sc_pp_ok["treatments"]["surgery"]["pacu_in_hm"] = "11:45"
        sc_pp_ok["treatments"]["surgery"]["ward_return_hm"] = "12:15"
        sc_pp_ok["treatments"]["surgery"]["post_hm"] = "12:30"
        sc_pp_ok["treatments"]["surgery"]["postop_plan"] = "术后24小时内继续预防性使用头孢呋辛钠，术后8小时20分无活动性出血后于当日20:00恢复低分子肝素抗凝预防VTE。"
        sc_pp_ok["treatments"]["medications"].append({
            "name": "依诺肝素钠注射液", "dose": "40mg", "route": "皮下注射", "freq": "qd",
            "start_day": 2, "start_hm": "20:00", "stop_day": None, "hold_windows": [],
        })
        eng._check_surgery_contract_v14(
            sc_pp_ok["treatments"]["surgery"], surg_p, sc_pp_ok["exams"],
            {e["id"]: e for e in sc_pp_ok["exams"]}, surg_p["los"],
            medications=sc_pp_ok["treatments"]["medications"], weight_kg=56,
        )

        # 3. Raw parenthetical exam name / finding match prevents E14:血脂复查 FP against Day-0 E02 生化全套（...血脂...）
        sc_lip = copy.deepcopy(med_s)
        sc_lip["exams"] = [
            {
                "id": "E02", "name": "生化全套（肝肾功能、血脂、血糖）", "kind": "检验", "exam_status": "abnormal_secondary",
                "order_day": 0, "order_hm": "10:20", "result_day": 0, "result_hm": "13:30",
                "pending_at_discharge": False, "finding": "血脂：TC 6.2mmol/L，LDL-C 4.1mmol/L。", "clinical_response": "降脂", "structured_metrics": {},
            },
            {
                "id": "E14", "name": "血脂复查", "kind": "检验", "exam_status": "abnormal_secondary",
                "order_day": 4, "order_hm": "07:40", "result_day": 5, "result_hm": "08:30",
                "pending_at_discharge": False, "finding": "TC 6.0mmol/L，LDL-C 3.9mmol/L。", "clinical_response": "继续", "structured_metrics": {},
            },
        ]
        self.assertEqual(
            eng._find_explicit_unreported_exam_result_leaks(
                "结合生化结果，患者血脂异常（LDL-C 4.1mmol/L），继续阿托伐他汀。", 1, "09:00", sc_lip["exams"], profile=med_p, role="SUP",
            ),
            [],
        )

        # 4. Guard-1 truncation (HR/DS required sections + mid-sentence end) & radiographic subtype leak
        trunc_hr = (
            "入院记录\n记录时间：2025-01-19 09:30\n\n主诉：\n阵发性心悸伴胸闷3年，加重1周。\n\n现病史：\n"
            "患者3年前无明显诱因出现阵发性心悸，多于劳累及情绪激动后发作，可自行缓解，既往冠状动脉粥样硬化性心脏病史，于2025-01-19来我院门诊，门诊查心电图示P波消失，代"
        )
        f_hr, _ = eng.inspect_doc_failsafe_v14({"role": "HR", "day": 0, "time": "09:30", "k": 0}, trunc_hr, med_p, med_s)
        self.assertIn("mid_sentence_truncation", f_hr)
        self.assertIn("hr_missing_required_sections", f_hr)

        trunc_ds = _clean_med_docs_for_specs(eng.build_v14_schedule(med_p, med_s))[-1]["text"].split("出院医嘱：")[0] + "出院医嘱：\n1、氨氯地平片 5mg 口服 每日1次，长期维持，出院后"
        f_ds, _ = eng.inspect_doc_failsafe_v14({"role": "DS", "day": med_p["los"], "time": "10:00", "k": 5}, trunc_ds, med_p, med_s)
        self.assertIn("mid_sentence_truncation", f_ds)
        self.assertIn("ds_truncated_or_missing_sections", f_ds)

        sc_img_sub = copy.deepcopy(surg_s)
        sc_img_sub["exams"].append({
            "id": "E_XR", "name": "左髋关节X线正位片", "kind": "影像", "exam_status": "abnormal_diagnostic",
            "order_day": 0, "order_hm": "10:00", "result_day": 0, "result_hm": "14:00",
            "pending_at_discharge": False, "finding": "左股骨颈骨折（Garden III型）", "clinical_response": "手术", "structured_metrics": {},
        })
        f_sub, _ = eng.inspect_doc_failsafe_v14(
            {"role": "HR", "day": 0, "time": "09:30", "k": 0},
            _clean_med_docs_for_specs(eng.build_v14_schedule(med_p, med_s))[0]["text"].replace("肺部感染待查？", "左股骨颈骨折（Garden III型）"),
            surg_p, sc_img_sub,
        )
        self.assertIn("future_imaging_subtype_leak", f_sub)

        # 5. Specimen sampling procedure causality & renal biopsy immediate bed-rest supportive allowance
        sc_para = copy.deepcopy(med_s)
        sc_para["exams"].append({
            "id": "E_ASC", "name": "腹水常规及生化", "kind": "检验", "exam_status": "abnormal_diagnostic",
            "order_day": 0, "order_hm": "10:20", "result_day": 0, "result_hm": "14:30",
            "pending_at_discharge": False, "finding": "有核细胞120×10^6/L", "clinical_response": "评估", "structured_metrics": {},
        })
        sc_para["treatments"]["supportive_actions"].append({
            "action": "腹腔穿刺放液术", "basis_type": "empiric_admission", "trigger_exam_id": None,
            "decide_day": 0, "decide_hm": "15:30", "start_day": 0, "start_hm": "16:10", "stop_day": 0, "stop_hm": "16:50",
        })
        with self.assertRaises(ValueError) as ctx_para:
            eng.validate_script_contract(sc_para, med_p)
        self.assertIn("CONTRACT_SPECIMEN_EXAM_BEFORE_SAMPLING_PROCEDURE", str(ctx_para.exception))

        sc_bx = copy.deepcopy(med_s)
        sc_bx["exams"].append({
            "id": "E_BX", "name": "超声引导下肾穿刺活检", "kind": "病理", "exam_status": "abnormal_diagnostic",
            "order_day": 3, "order_hm": "09:30", "result_day": 6 if med_p["los"] >= 6 else 4, "result_hm": "14:00",
            "pending_at_discharge": False, "finding": "IgA肾病", "clinical_response": "制定方案", "structured_metrics": {},
        })
        sc_bx["treatments"]["supportive_actions"].append({
            "action": "肾穿刺术后卧床制动及生命体征监测", "basis_type": "symptom_or_exam_trigger", "trigger_exam_id": "E_BX",
            "decide_day": 3, "decide_hm": "10:00", "start_day": 3, "start_hm": "10:00", "stop_day": 4, "stop_hm": "10:00",
        })
        eng.validate_script_contract(sc_bx, med_p)

        # 6. Official DeepSeek API payload toggles
        cli_off_dis = eng.V07ChatClient("https://api.deepseek.com/v1", "deepseek-flash", api_key="k", enable_thinking=False)
        b_dis = cli_off_dis._base_body(1024, {"temperature": 0.3, "top_p": 0.9}, 42)
        self.assertEqual(b_dis.get("thinking"), {"type": "disabled"})
        self.assertNotIn("chat_template_kwargs", b_dis)
        cli_off_pro = eng.V07ChatClient("https://api.deepseek.com/v1", "deepseek-v4-pro", api_key="k", enable_thinking=True, reasoning_effort="low")
        b_pro = cli_off_pro._base_body(4096, {"temperature": 0.35, "top_p": 0.9}, 42)
        self.assertEqual(b_pro.get("reasoning_effort"), "low")
        self.assertNotIn("thinking", b_pro)
        self.assertNotIn("chat_template_kwargs", b_pro)

    def test_19_v147_hybrid_and_consistency_fixes(self):
        med_p, med_s = _make_med_profile(), _make_med_script()
        surg_p, surg_s = _make_surg_profile(), _make_surg_script()

        # 1. Guard-1 DS dual-name matching ('碳酸钙D3片' vs generic_name='碳酸钙维生素D3')
        sc_cal = copy.deepcopy(med_s)
        sc_cal["treatments"]["medications"] = [
            {
                "name": "碳酸钙D3片", "generic_name": "碳酸钙维生素D3", "dose": "600mg", "route": "口服",
                "freq": "qd", "basis_type": "chronic_continuation", "trigger_exam_id": None,
                "indication": "骨质疏松长期补钙", "decide_day": 0, "decide_hm": "10:00",
                "start_day": 0, "start_hm": "10:05", "stop_day": None, "stop_hm": None,
                "hold_windows": [], "discharge_med": True, "discharge_course": "长期维持",
            }
        ]
        specs_cal = eng.build_v14_schedule(med_p, sc_cal)
        ds_base = _clean_med_docs_for_specs(specs_cal)[-1]["text"].split("出院医嘱：")[0]
        ds_ok = ds_base + "出院医嘱：\n1、碳酸钙D3片 600mg 口服 每日1次，长期维持。"
        f_cal_ok, _ = eng.inspect_doc_failsafe_v14({"role": "DS", "day": med_p["los"], "time": "10:00", "k": len(specs_cal) - 1}, ds_ok, med_p, sc_cal)
        self.assertNotIn("ds_truncated_or_missing_sections", f_cal_ok)
        ds_miss = ds_base + "出院医嘱：\n1、低盐低脂饮食，定期门诊复查。"
        f_cal_miss, _ = eng.inspect_doc_failsafe_v14({"role": "DS", "day": med_p["los"], "time": "10:00", "k": len(specs_cal) - 1}, ds_miss, med_p, sc_cal)
        self.assertIn("ds_truncated_or_missing_sections", f_cal_miss)

        # 2. Bare 'X线片' anatomical-site guard + external pre-admit source exemption
        ex_cxr_and_us = [
            {
                "id": "E_CXR", "name": "胸部正位X线片", "kind": "影像", "exam_status": "normal_exclusion",
                "order_day": 0, "order_hm": "10:00", "result_day": 3, "result_hm": "14:00",
                "pending_at_discharge": False, "finding": "双肺未见明显实质病变。", "clinical_response": "排除肺部病变", "structured_metrics": {},
            },
            {
                "id": "E_US2", "name": "腹部超声（术前复查）", "kind": "影像", "exam_status": "abnormal_diagnostic",
                "order_day": 1, "order_hm": "08:00", "result_day": 1, "result_hm": "09:30",
                "pending_at_discharge": False, "finding": "胆囊结石伴胆囊壁毛糙，胆总管内径7mm，胆囊壁厚4.2mm。", "clinical_response": "评估", "structured_metrics": {},
            },
        ]
        sc_fp_chk = copy.deepcopy(surg_s)
        sc_fp_chk["exams"] = ex_cxr_and_us
        sp_fp = {"role": "FP", "day": 0, "time": "10:30", "k": 1}
        fp_txt_ok = "病史特点：急诊左髋关节正位X线片示左股骨颈骨折，5年前胸腰椎X线片示腰椎退行性变；院前当地医院腹部超声提示胆囊结石伴胆囊壁增厚。"
        self.assertEqual(eng._find_explicit_unreported_exam_result_leaks(fp_txt_ok, 0, "10:30", ex_cxr_and_us, profile=surg_p, role="FP"), [])
        self.assertEqual(eng._structured_future_exam_details(sp_fp, fp_txt_ok, sc_fp_chk, profile=surg_p)[0], [])
        fp_txt_leak = "院前当地医院腹部超声提示胆囊壁厚4.2mm，胆总管内径7mm。"
        self.assertTrue(eng._structured_future_exam_details(sp_fp, fp_txt_leak, sc_fp_chk, profile=surg_p)[0])

        # 3. audit_stay_v14 decouples qualitative DS admission summary from med_reconciliation_clean
        eng.validate_script_contract(med_s, med_p)
        specs_med = eng.build_v14_schedule(med_p, med_s)
        clean_docs = _clean_med_docs_for_specs(specs_med)
        ds_qual = [dict(d) for d in clean_docs]
        ds_qual[-1]["text"] = ds_qual[-1]["text"].replace(
            "入院情况：患者因咳嗽、咳黄痰伴发热3天入院，入院查体：T 38.4℃ P 96次/分 R 21次/分 BP 148/88mmHg，右下肺可闻及少许湿性啰音。",
            "入院情况：患者因咳嗽、咳黄痰伴发热3天入院，生命体征平稳。",
        )
        self.assertTrue(eng.audit_stay_v14(med_p, med_s, specs_med, ds_qual)["med_reconciliation_clean"])
        ds_bad_bp = [dict(d) for d in clean_docs]
        ds_bad_bp[-1]["text"] = ds_bad_bp[-1]["text"].replace("BP 148/88mmHg", "BP 165/98mmHg")
        self.assertFalse(eng.audit_stay_v14(med_p, med_s, specs_med, ds_bad_bp)["med_reconciliation_clean"])

        # 4. Explicit 出PACU clock alignment in both contract and arithmetic ledger
        sc_pacu = copy.deepcopy(surg_s)
        sc_pacu["treatments"]["surgery"]["op_end_hm"] = "10:30"
        sc_pacu["treatments"]["surgery"]["pacu_in_hm"] = "10:35"
        sc_pacu["treatments"]["surgery"]["ward_return_hm"] = "11:20"
        sc_pacu["treatments"]["surgery"]["post_hm"] = "11:30"
        sc_pacu["treatments"]["surgery"]["anesthesia_and_pacu_detail"] = "静吸复合全麻，PACU观察40分钟，11:15出PACU，11:20安返病房。"
        eng._check_surgery_contract_v14(
            sc_pacu["treatments"]["surgery"], surg_p, sc_pacu["exams"],
            {e["id"]: e for e in sc_pacu["exams"]}, surg_p["los"],
            medications=sc_pacu["treatments"]["medications"], weight_kg=56,
        )
        vis_pacu = proj.project_v14_context(surg_p, sc_pacu, {"role": "ANES", "day": 2, "time": "11:15", "k": 3}, visibility_mode="causal")
        ledger_pacu = "\n".join(vis_pacu.get("verified_arithmetic_ledger") or [])
        self.assertIn("PACU复苏时长 40 分钟", ledger_pacu)

        # 5. Discharge course arithmetic check & ledger SSOT
        sc_dc = copy.deepcopy(med_s)
        sc_dc["treatments"]["medications"] = [
            {
                "name": "莫西沙星片", "dose": "0.4g", "route": "口服", "freq": "qd",
                "basis_type": "empiric_admission", "trigger_exam_id": None, "indication": "抗感染",
                "decide_day": 0, "decide_hm": "10:00", "start_day": 0, "start_hm": "10:15",
                "stop_day": None, "stop_hm": None, "hold_windows": [],
                "discharge_med": True, "planned_course_days": 14,
                "discharge_course": "总疗程14天，出院后继续服用11天",
            }
        ]
        with self.assertRaises(ValueError) as ctx_dc:
            eng._check_meds_and_supportive_contract_v14(sc_dc["treatments"], {e["id"]: e for e in sc_dc["exams"]}, med_p["los"], med_p, sc_dc)
        self.assertIn("CONTRACT_MED_DISCHARGE_COURSE_ARITHMETIC_MISMATCH", str(ctx_dc.exception))
        sc_dc["treatments"]["medications"][0]["discharge_course"] = "总疗程14天，出院后继续服用9天"
        eng._check_meds_and_supportive_contract_v14(sc_dc["treatments"], {e["id"]: e for e in sc_dc["exams"]}, med_p["los"], med_p, sc_dc)
        vis_ds = proj.project_v14_context(med_p, sc_dc, {"role": "DS", "day": med_p["los"], "time": "10:00", "k": 5}, visibility_mode="causal")
        ledger_ds = "\n".join(vis_ds.get("verified_arithmetic_ledger") or [])
        self.assertIn("5+9=14", ledger_ds)

        # 6. Anesthesia airway contradiction & non-infectious elective pre-op fever
        sc_air = copy.deepcopy(surg_s)
        sc_air["treatments"]["surgery"]["anesthesia_and_pacu_detail"] = "罗库溴铵35mg诱导后行气管插管，机械通气。"
        sc_air["treatments"]["surgery"]["intraop_detail"] = "全身麻醉满意后保留自主呼吸，行胆囊切除术。"
        with self.assertRaises(ValueError) as ctx_air:
            eng._check_surgery_contract_v14(sc_air["treatments"]["surgery"], surg_p, sc_air["exams"], {e["id"]: e for e in sc_air["exams"]}, surg_p["los"])
        self.assertIn("CONTRACT_SURGERY_ANESTHESIA_AIRWAY_CONTRADICTION", str(ctx_air.exception))

        surg_noninf_p = {**surg_p, "primary_dx_raw": "左股骨颈骨折", "diagnosis_desc": "左股骨颈骨折"}
        sc_fev = copy.deepcopy(surg_s)
        sc_fev["diagnosis_plan"]["primary_dx_full"] = "左股骨颈骨折"
        sc_fev["treatments"]["surgery"]["name"] = "左人工股骨头置换术"
        sc_fev["treatments"]["surgery"]["preop_eval"] = "左股骨颈骨折择期手术指征明确。"
        sc_fev["daily_states"][0]["T"] = 38.5
        sc_fev["daily_states"][0]["bedside_symptoms_signs"] = "左髋部疼痛，畏寒高热"
        with self.assertRaises(ValueError) as ctx_fev:
            eng.validate_script_contract(sc_fev, surg_noninf_p)
        self.assertIn("CONTRACT_ELECTIVE_SURGERY_PREOP_FEVER", str(ctx_fev.exception))

        # 7. Dynamic afternoon DAILY shift for acute late med
        sc_sched = copy.deepcopy(med_s)
        sc_sched["treatments"]["medications"].append({
            "name": "聚磺苯乙烯散", "dose": "15g", "route": "口服", "freq": "tid",
            "basis_type": "bedside_status", "trigger_exam_id": None, "indication": "高钾血症降钾",
            "decide_day": 3, "decide_hm": "15:00", "start_day": 3, "start_hm": "16:00",
            "stop_day": 4, "stop_hm": "09:00", "hold_windows": [], "discharge_med": False,
        })
        specs_shift = eng.build_v14_schedule(med_p, sc_sched)
        daily_d3 = [s for s in specs_shift if s["role"] == "DAILY" and s["day"] == 3]
        self.assertTrue(daily_d3 and daily_d3[0]["time"] >= "15:15", f"Expected shifted d3 DAILY, got {specs_shift}")

        # 8. --writer-model hybrid routing in run_v14_ablation
        seen_calls = []
        def _fake_cli(tl, attr, base_url, model, api_key, **kw):
            seen_calls.append((model, bool(kw.get("enable_thinking"))))
            raise RuntimeError("STOP_AFTER_MODEL_CHECK")
        with tempfile.TemporaryDirectory() as tmp_d:
            with mock.patch.object(runner, "_get_tls_client", side_effect=_fake_cli):
                for a in ("direct_matched", "cond_P_prefix_only", "cond_M_medcourse"):
                    with self.assertRaises(RuntimeError):
                        runner._run_one_arm(a, SimpleNamespace(model="deepseek-v4-pro", writer_model="deepseek-flash", direct_enable_thinking=True, reasoning_effort="low", concurrency=1, seed=1, reps=1, max_doc_tries=4), tmp_d, [(med_p, med_s, specs_med)], "https://api.deepseek.com/v1", "k")
        self.assertEqual(seen_calls, [("deepseek-v4-pro", True), ("deepseek-flash", False), ("deepseek-flash", False)])

        # 9. Non-pending exam returning after discharge cutoff (result_day == los and result_hm > 10:00)
        sc_late_dc = copy.deepcopy(med_s)
        sc_late_dc["exams"].append({
            "id": "E_LATE", "name": "出院日肝功能复查", "kind": "检验", "exam_status": "abnormal_secondary",
            "order_day": med_p["los"], "order_hm": "08:00", "result_day": med_p["los"], "result_hm": "11:00",
            "pending_at_discharge": False, "finding": "ALT 38U/L", "clinical_response": "复查评估", "structured_metrics": {},
        })
        with self.assertRaises(ValueError) as ctx_late_dc:
            eng.validate_script_contract(sc_late_dc, med_p)
        self.assertIn("CONTRACT_EXAM_AFTER_DISCHARGE_WITHOUT_PENDING", str(ctx_late_dc.exception))
        sc_late_dc["exams"][-1]["result_hm"] = "09:30"
        eng.validate_script_contract(sc_late_dc, med_p)

    def test_20_v148_stage1_fixes(self):
        med_p, med_s = _make_med_profile(), _make_med_script()
        surg_p, surg_s = _make_surg_profile(), _make_surg_script()

        # 1. _sanitize_causal_basis_text is wired into project_v14_context via _compile_layer3_stay_v14
        sc_san = copy.deepcopy(surg_s)
        sc_san["exams"].append({
            "id": "E_LATE", "name": "免疫组化复核", "kind": "病理", "exam_status": "abnormal_secondary",
            "order_day": 1, "order_hm": "08:00", "result_day": 4, "result_hm": "15:00",
            "pending_at_discharge": False, "finding": "免疫组化阳性", "clinical_response": "参考",
        })
        sc_san["treatments"]["surgery"]["preop_eval"] = "心肺功能可耐受全麻；免疫组化复核回报阳性。"
        vis_pre = proj.project_v14_context(
            surg_p, sc_san, {"role": "PRE", "day": 2, "time": "08:30", "k": 2},
            visibility_mode="causal", sanitize_fn=eng._sanitize_causal_basis_text,
        )
        self.assertNotIn("免疫组化复核回报阳性", (vis_pre.get("surg_visible") or {}).get("preop_eval") or "")
        self.assertNotIn("已完成术前常规评估", (vis_pre.get("surg_visible") or {}).get("preop_eval") or "")

        # 2. refinement_exam_ids blocks unrelated culture unlock & all([]) bug, rejects unknown ID
        sc_ref = copy.deepcopy(surg_s)
        sc_ref["diagnosis_plan"]["discharge_dx_full"] = "慢性结石性胆囊炎伴胆固醇息肉（病理确认）"
        sc_ref["diagnosis_plan"]["refinement_exam_ids"] = ["E2"]
        sc_ref["exams"].append({
            "id": "E_CULT", "name": "胆汁培养", "kind": "培养", "exam_status": "normal_exclusion",
            "order_day": 2, "order_hm": "11:45", "result_day": 3, "result_hm": "10:00",
            "pending_at_discharge": False, "finding": "培养1天无菌生长", "clinical_response": "无需升级",
        })
        eng.validate_script_contract(sc_ref, surg_p)
        vis_d3 = proj.project_v14_context(surg_p, sc_ref, {"role": "DAILY", "day": 3, "time": "14:00", "k": 5}, visibility_mode="causal")
        self.assertNotIn("病理确认", vis_d3["primary_dx_name"])
        vis_d4 = proj.project_v14_context(surg_p, sc_ref, {"role": "DAILY", "day": 4, "time": "15:00", "k": 6}, visibility_mode="causal")
        self.assertIn("病理确认", vis_d4["primary_dx_name"])
        sc_ref_bad = copy.deepcopy(sc_ref)
        sc_ref_bad["diagnosis_plan"]["refinement_exam_ids"] = ["E_NO_SUCH"]
        with self.assertRaises(ValueError) as ctx_ref:
            eng.validate_script_contract(sc_ref_bad, surg_p)
        self.assertIn("CONTRACT_REFINEMENT_EXAM_UNKNOWN", str(ctx_ref.exception))

        # 3. home_medications contract, HR baseline whitelist, and DS closure ledger
        sc_hm = copy.deepcopy(med_s)
        sc_hm["treatments"]["home_medications"] = [{
            "name": "二甲双胍缓释片", "generic_name": "二甲双胍", "dose": "0.5g", "route": "口服", "freq": "qd",
            "indication": "2型糖尿病", "inpatient_action": "hold", "discharge_action": "resume", "note": "术后进食正常后恢复",
        }]
        eng.validate_script_contract(sc_hm, med_p)
        vis_hr_hm = proj.project_v14_context(med_p, sc_hm, {"role": "HR", "day": 0, "time": "09:30", "doc_type_cn": "入院记录", "k": 0}, visibility_mode="causal")
        p_hr_hm = prompts.build_v10_turn_prompt(med_p, sc_hm, {"role": "HR", "day": 0, "time": "09:30", "doc_type_cn": "入院记录", "k": 0}, vis_hr_hm, "", is_first_turn=True)
        self.assertIn("二甲双胍缓释片", p_hr_hm)
        self.assertNotIn("术后进食正常后恢复", p_hr_hm)
        self.assertNotIn("resume", p_hr_hm)
        vis_ds_hm = proj.project_v14_context(med_p, sc_hm, {"role": "DS", "day": 5, "time": "10:00", "k": 5}, visibility_mode="causal")
        self.assertIn("院前慢病药出院交接：二甲双胍缓释片", "\n".join(vis_ds_hm.get("pending_closure_ledger") or []))

        # 4. Arithmetic ledger fixes: 0 active days allowed, currently held label, PRN skipped, no false-false surgical line
        sc_ar = copy.deepcopy(surg_s)
        sc_ar["treatments"]["surgery"]["has_drain"] = False
        sc_ar["treatments"]["surgery"]["has_pathology"] = False
        sc_ar["exams"] = [sc_ar["exams"][0]]
        sc_ar["treatments"]["medications"] = [
            {
                "name": "阿司匹林肠溶片", "generic_name": "阿司匹林", "dose": "100mg", "route": "口服", "freq": "qd",
                "basis_type": "chronic_continuation", "trigger_exam_id": None, "indication": "二级预防",
                "decide_day": 0, "decide_hm": "09:40", "start_day": 0, "start_hm": "10:00",
                "stop_day": None, "stop_hm": None,
                "hold_windows": [{"start_day": 0, "end_day": 3, "reason": "拟择期手术术前暂停"}],
                "discharge_med": True, "discharge_course": "术后评估后恢复",
            },
            {
                "name": "对乙酰氨基酚片", "generic_name": "对乙酰氨基酚", "dose": "0.5g", "route": "口服", "freq": "必要时 PRN",
                "basis_type": "bedside_status", "trigger_exam_id": None, "indication": "发热对症",
                "decide_day": 0, "decide_hm": "10:00", "start_day": 0, "start_hm": "10:15",
                "stop_day": 3, "stop_hm": "10:00", "hold_windows": [], "discharge_med": False,
            },
        ]
        vis_ar = proj.project_v14_context(surg_p, sc_ar, {"role": "POST", "day": 2, "time": "12:10", "k": 4}, visibility_mode="causal")
        ar_blob = "\n".join(vis_ar.get("verified_arithmetic_ledger") or [])
        self.assertIn("当前暂停中", ar_blob)
        self.assertIn("医嘱有效时长约 0 天", ar_blob)
        self.assertNotIn("仍在用", ar_blob)
        self.assertNotIn("出院后仍需续服", ar_blob)
        self.assertNotIn("对乙酰氨基酚片", ar_blob)
        self.assertNotIn("术中布尔核对", ar_blob)
        self.assertNotIn("术中事实核对", ar_blob)

        # 5. direct_matched parser preserves raw emitted role/day/time (no silent zip overwrite) & script=None audit
        specs_dm = eng.build_v14_schedule(med_p, med_s)
        raw_dm = "\n\n".join(
            f"===DOC|doc_type={sp['doc_type']}|role={sp['role']}|day={sp['day']}|time={'11:11' if sp['role'] == 'FP' else sp['time']}|title={sp['doc_type_cn']}===\n"
            + ("性别：男；年龄：62岁；科室：呼吸内科一区；入院时间：2025-03-10 09:30；出院时间：2025-03-15 10:00；住院天数：5天\n"
               "入院情况：BP 148/88mmHg。\n入院诊断：\n1、肺部感染\n诊疗经过：抗感染好转。\n出院诊断：\n1、肺炎\n出院情况：平稳。\n出院医嘱：\n1、随访。"
               if sp["role"] == "DS" else "2025-03-10 09:30 正文记录\n体格检查：T 38.0℃ P 88次/分 R 20次/分 BP 148/88mmHg，神志清楚，呼吸平稳，双肺呼吸音粗，未闻及明显干湿性啰音，心律齐，腹软无压痛，其余专科检查及病情评估记录完整。")
            for sp in specs_dm
        )
        dm_docs, dm_err, dm_diag = eng._parse_matched_direct_stay_detailed(raw_dm, specs_dm)
        self.assertIsNone(dm_err)
        fp_doc = next(d for d in dm_docs if d["role"] == "FP")
        self.assertEqual(fp_doc["time"], "11:11")
        self.assertFalse(dm_diag["schedule_exact_match"])
        au_dm = eng.audit_stay_v14(med_p, None, specs_dm, dm_docs)
        self.assertFalse(au_dm["script_grounded"])
        self.assertTrue(au_dm["all_clean"])

        # 6. cond_T & cond_C arm routing & tie ranks validation + duplicate unit rejection
        class _FakeClient:
            model = "fake-flash"
            base_url = "http://localhost"
            enable_thinking = False
            def generate(self, messages=None, max_tokens=1000, sampling=None, seed=0):
                return {"text": "2025-03-10 09:30 病历正文\n主诉：发热3天。现病史：发热咳嗽。既往史：无特殊。体格检查：T 38.0℃ P 88次/分 R 20次/分 BP 120/78mmHg。入院诊断：1、肺炎。入院情况：BP 120/78mmHg。诊疗经过：好转。出院诊断：1、肺炎。出院情况：平稳。出院医嘱：1、氨氯地平片 5mg 口服 qd。", "finish": "stop", "prompt_tokens": 10, "completion_tokens": 20}
        cli_f = _FakeClient()
        adm_t = eng.compile_timestamp_prefix_stay_v14(cli_f, med_p, med_s, seed=1)
        adm_c = eng.compile_compile_only_stay_v14(cli_f, med_p, med_s, seed=1)
        self.assertEqual(adm_t["meta"]["arm"], "cond_T_ts_prefix")
        self.assertEqual(adm_c["meta"]["arm"], "cond_C_compile_only")

        tie_payload = json.dumps({
            "patient_id": "PATIENT_01",
            "arms": {
                "A": {**quad._SAMPLE_RUBRIC_ARMS["A"], "total_score": 89},
                "B": {**quad._SAMPLE_RUBRIC_ARMS["A"], "total_score": 89, "key_evidence": "tied with A"},
                "C": {**quad._SAMPLE_RUBRIC_ARMS["C"], "total_score": 82},
            },
            "ranks": {"A": 1, "B": 1, "C": 3},
            "ranking": ["A", "B", "C"],
            "comparison_summary": "A and B tied",
        }, ensure_ascii=False)
        parsed_tie = quad._validate_quad_records(tie_payload, ["PATIENT_01"], cand_letters=("A", "B", "C"))
        self.assertEqual(parsed_tie["PATIENT_01"]["ranks"], {"A": 1, "B": 1, "C": 3})
        bad_tie_payload = tie_payload.replace('"B": 1', '"B": 2')
        with self.assertRaises(ValueError) as ctx_rk:
            quad._validate_quad_records(bad_tie_payload, ["PATIENT_01"], cand_letters=("A", "B", "C"))
        self.assertIn("RANKS_SCORE_MISMATCH", str(ctx_rk.exception))

        # 7. Stage 2 zero-regex-inflation false-positive fixes (neuraxial date, CKD chronicity, PACU tol, T>=37.8, Neer sign)
        nt = kb_cdss.parse_neuraxial_timings("硬膜外导管于术后第1天（2025-10-14）08:00拔除。", surg={"do_day": 2, "anesthesia": "腰硬联合麻醉", "anes_start_hm": "09:00"})
        self.assertEqual((nt["catheter_remove_day"], nt["catheter_remove_hm"]), (3, "08:00"))

        sc_ckd = copy.deepcopy(med_s)
        sc_ckd["diagnosis_plan"]["primary_dx_full"] = "慢性肾脏病 G4A3期"
        sc_ckd["hpi"] = "双下肢水肿1周。"
        sc_ckd["past_history"] = "3年余前外院查血肌酐约150μmol/L，尿蛋白+，诊断慢性肾脏病，病程超过3个月。"
        sc_ckd["diagnosis_plan"]["prior_evidence_source"] = "外院资料明确慢性肾脏病3年余。"
        sc_ckd["exams"][1]["finding"] = "血肌酐 310μmol/L，eGFR 19 mL/min/1.73m2"
        self.assertEqual(kb_cdss.validate_ckd_chronicity_and_staging_v10(sc_ckd, {**med_p, "age": 60, "sex": "男"}), [])
        sc_ckd_neg = copy.deepcopy(sc_ckd)
        sc_ckd_neg["past_history"] = "糖尿病10年，1周前查血肌酐150μmol/L。"
        sc_ckd_neg["diagnosis_plan"]["prior_evidence_source"] = "1周前体检发现肌酐升高。"
        self.assertTrue(any("missing_3m_chronicity" in e for e in kb_cdss.validate_ckd_chronicity_and_staging_v10(sc_ckd_neg, {**med_p, "age": 60, "sex": "男"})))

        sc_pacu = copy.deepcopy(surg_s)
        sc_pacu["treatments"]["surgery"]["pacu_in_hm"] = "10:55"
        sc_pacu["treatments"]["surgery"]["ward_return_hm"] = "11:40"
        sc_pacu["treatments"]["surgery"]["anesthesia_and_pacu_detail"] = "全麻气管插管，PACU观察30分钟后准备转回病房。"
        eng.validate_script_contract(sc_pacu, surg_p)

        sc_feb = copy.deepcopy(med_s)
        sc_feb["daily_states"][1]["T"] = 37.5
        sc_feb["daily_states"][1]["bedside_symptoms_signs"] = "患者体温正常，未诉畏寒发热，双肺呼吸音粗。"
        eng.validate_script_contract(sc_feb, med_p)

        sc_neer = copy.deepcopy(med_s)
        f_neer_sign, _ = eng.inspect_doc_failsafe_v14(
            {"role": "HR", "day": 0, "time": "09:30", "k": 0},
            "2025-03-10 09:30 入院记录\n主诉：右肩痛3个月。\n体格检查：T 36.6℃ P 76次/分 R 18次/分 BP 122/78mmHg，右肩Neer征阳性。\n入院诊断：1、右侧肩胛上神经卡压综合征。",
            med_p, sc_neer,
        )
        self.assertNotIn("future_imaging_subtype_leak", f_neer_sign)
        f_neer_cls, _ = eng.inspect_doc_failsafe_v14(
            {"role": "HR", "day": 0, "time": "09:30", "k": 0},
            "2025-03-10 09:30 入院记录\n主诉：右肩痛。\n体格检查：T 36.6℃ P 76次/分 R 18次/分 BP 122/78mmHg。\n入院诊断：1、右肱骨近端骨折（Neer III型分型）。",
            med_p, sc_neer,
        )
        self.assertIn("future_imaging_subtype_leak", f_neer_cls)

        # 8. v1.4.9 audit cleanup: long pending-order lists & k0_HR pre-admit HPI exam collision exemption
        sc_aud = copy.deepcopy(med_s)
        sc_aud["hpi"] = "患者3天前在当地诊所检查腹部超声提示脂肪肝，昨日急诊查血常规及C反应蛋白，今来我院就诊。"
        sc_aud["exams"].append({
            "id": "E_US", "name": "腹部超声", "kind": "超声", "exam_status": "abnormal_secondary",
            "order_day": 0, "order_hm": "10:00", "result_day": 1, "result_hm": "10:00",
            "pending_at_discharge": False, "finding": "肝右叶钙化灶2.1cm，余无特殊", "clinical_response": "定期复查",
        })
        hits_wait, _ = eng._structured_future_exam_details(
            {"role": "FP", "day": 0, "time": "11:30"},
            "1、继续等待血常规、胸部CT平扫、腹部超声、血清学多项指标、红细胞沉降率结果回报，再调整治疗方案。\n2、后续待胸部CT平扫、痰培养及药敏结果回报后明确分级。",
            sc_aud, profile=med_p,
        )
        self.assertEqual(hits_wait, [])
        hits_hr_pre, _ = eng._structured_future_exam_details(
            {"role": "HR", "day": 0, "time": "09:30"},
            "现病史：患者既往体检腹部超声提示脂肪肝，遂来我院进一步治疗。",
            sc_aud, profile=med_p,
        )
        self.assertEqual(hits_hr_pre, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
