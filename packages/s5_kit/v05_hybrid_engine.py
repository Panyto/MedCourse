# -*- coding: utf-8 -*-
"""v0.5.0-core Longitudinal Causal EHR Engine & Paired 4-Arm Evaluation Engine.

Builds on frozen medcourse_core and imports shared low-level primitives from
v04_hybrid_engine (without modifying v04_hybrid_engine.py or MANIFEST-locked files),
resolving the 4 empirical failure classes uncovered in the 80-case blind audit:
  1. Layer 1: Obstetric surgical indication coherence, urinary procedure-anatomy
     alignment, and acute neurology diagnosis normalization.
  2. Layer 2: Personalized physiological admission/daily vitals (eliminating
     36.6/80/19/128/78 cloning), 3-way differential status with clinical_distinction
     (ending forced low-yield exclusion exams), modality/histology/AS/anorectal
     evidence guardrails, and strict pharmacological/contralateral/pre-op checks.
  3. Layer 3: NHC <=3-day progress-note scheduling, full inpatient medication
     course & lifecycle tracking (eliminating false DS '未使用任何药物' & sudden
     '继续某药'), full HR baseline passed into FP, sanitized pre-op/DS bedside states,
     day-0 surgery wording ('手术当日' instead of '术后第0/1天'), postpartum
     diagnosis/status transition, DS secondary-diagnosis retention, plus format-fair
     PRE/POST subsection structure in build_matched_direct_prompt.
"""
import argparse
import collections
import copy
import datetime as dt
import hashlib
import json
import math
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import v04_hybrid_engine as _v04
from medcourse import kb as _mc_kb  # noqa: E402

setup_paths = _v04.setup_paths
planner = _v04.planner
mc_writer = _v04.mc_writer
Client = _v04.Client
LLMError = _v04.LLMError
WRITE = _v04.WRITE
oracle2 = _v04.oracle2

V04_VERSION = "v0.6.1"
V05_VERSION = V04_VERSION
PROVENANCE_VERIFIER_VERSION = "v0.6.1-provenance-6"
LAYER2_MAX_TOKENS = _v04.LAYER2_MAX_TOKENS
MAX_MODEL_LEN = _v04.MAX_MODEL_LEN
STRATA_ORDER = _v04.STRATA_ORDER

ScriptValidationError = _v04.ScriptValidationError
StayGenerationError = _v04.StayGenerationError

_VAGUE_DX_WORDS = _v04._VAGUE_DX_WORDS
_INFANT_ONLY_DX_WORDS = _v04._INFANT_ONLY_DX_WORDS
_CHILD_ONLY_DX_WORDS = _v04._CHILD_ONLY_DX_WORDS
_FEMALE_ONLY_DX_WORDS = _v04._FEMALE_ONLY_DX_WORDS + ("妇科",)
_MALE_ONLY_DX_WORDS = _v04._MALE_ONLY_DX_WORDS
_PREG_ONLY_DX_WORDS = _v04._PREG_ONLY_DX_WORDS
_ADULT_VASCULAR_DEGEN_WORDS = _v04._ADULT_VASCULAR_DEGEN_WORDS
_THERAPEUTIC_SURGERY_WORDS = _v04._THERAPEUTIC_SURGERY_WORDS
_CHRONIC_CANONICAL_MAP = _v04._CHRONIC_CANONICAL_MAP
_TRAUMA_WORDS = _v04._TRAUMA_WORDS
_ANTIPLATELET_NAMES = _v04._ANTIPLATELET_NAMES
_ACUTE_CRIT_DX_WORDS = _v04._ACUTE_CRIT_DX_WORDS
_SPECIAL_POP_DX_WORDS = _v04._SPECIAL_POP_DX_WORDS

_BARE_MD_RE = _v04._BARE_MD_RE
_META_TALK_RE = _v04._META_TALK_RE
_NONSURG_LEAK_RE = _v04._NONSURG_LEAK_RE
_DRAIN_RE = _v04._DRAIN_RE
_NEG_DRAIN_RE = _v04._NEG_DRAIN_RE
_PREOP_POST_LEAK_RE = _v04._PREOP_POST_LEAK_RE
_EMPTY_FINDING_RE = _v04._EMPTY_FINDING_RE
_PAREN_IV_WORDS = _v04._PAREN_IV_WORDS
_STRICT_CHEMO_NAMES = _v04._STRICT_CHEMO_NAMES
_DOC_HDR_RE = _v04._DOC_HDR_RE
_FENCE_RE = _v04._FENCE_RE
_ROLE_ORDER = {"HR": 0, "FP": 1, "PRE": 2, "OP": 3, "POST": 4, "SUP": 5, "DAILY": 6, "DS": 7}
_IV_TAKEHOME_RE = _v04._IV_TAKEHOME_RE
_HM_RE = _v04._HM_RE
_DURATION_TOKEN_RE = _v04._DURATION_TOKEN_RE
_REF_RANGE_PAREN_RE = _v04._REF_RANGE_PAREN_RE
_NORMAL_CONCLUSION_RE = _v04._NORMAL_CONCLUSION_RE
_EXPLICIT_ABNORMAL_CUE_RE = _v04._EXPLICIT_ABNORMAL_CUE_RE
_PREOP_COAG_CONTRA_RE = _v04._PREOP_COAG_CONTRA_RE

_is_valid_hm = _v04._is_valid_hm
_ts = _v04._ts
_to_mins = _v04._to_mins
_norm_hm_strict = _v04._norm_hm_strict
_has_duration_token = _v04._has_duration_token
_strip_noise = _v04._strip_noise
_parse_json_object = _v04._parse_json_object
_clean_writer_output = _v04._clean_writer_output
_add_days_str = _v04._add_days_str
_sanitize_hm = _v04._sanitize_hm
_is_therapeutic_surgery = _v04._is_therapeutic_surgery
_clean_comorbidities = _v04._clean_comorbidities
_coherent_dept = _v04._coherent_dept
classify_profile_stratum = _v04.classify_profile_stratum
_profile_eligible = _v04._profile_eligible
_strip_negated_phrases = _v04._strip_negated_phrases
_finding_looks_abnormal = _v04._finding_looks_abnormal
_exam_features = _v04._exam_features
evaluate_evidence_polarity = _v04.evaluate_evidence_polarity
assess_pediatric_vitals = _v04.assess_pediatric_vitals
_has_positive_drain_mention = _v04._has_positive_drain_mention
_extract_section_bp_tpr = _v04._extract_section_bp_tpr
check_admission_snapshot_alignment = _v04.check_admission_snapshot_alignment
_structured_future_exam_details = _v04._structured_future_exam_details
_structured_future_exam_hits = _v04._structured_future_exam_hits
verify_oracle_o_provenance = _v04.verify_oracle_o_provenance
_classify_layer2_exception = _v04._classify_layer2_exception
_summarize_abc_condition = _v04._summarize_abc_condition
_summarize_paired_arm = _v04._summarize_paired_arm
_build_paired_counts = _v04._build_paired_counts
_write_jsonl = _v04._write_jsonl
_read_jsonl_list = _v04._read_jsonl_list

_SYSTEM_PLANNER = _v04._SYSTEM_PLANNER
_SYSTEM_WRITER = _v04._SYSTEM_WRITER

# v0.5.0 specific patterns and medical sets
_CS_INDICATION_WORDS = (
    "瘢痕子宫", "臀位", "横位", "足位", "前置胎盘", "胎盘早剥",
    "胎儿窘迫", "胎儿宫内窘迫", "头盆不称", "重度子痫前期", "子痫",
    "双胎", "巨大儿", "胎位异常", "骨盆狭窄", "脐带脱垂",
)
_HISTOLOGY_DX_WORDS = ("纤维腺瘤", "叶状肿瘤", "乳腺癌", "恶性肿瘤", "腺癌", "鳞癌", "肉瘤")
_TUMOR_MARKER_TOKENS = ("肿瘤标志物", "CEA", "CA125", "CA19-9", "CA199", "AFP", "PSA", "SCC", "NSE", "CYFRA")
_HEMOSTATIC_DRUGS = ("氨甲环酸", "酚磺乙胺", "止血敏", "血凝酶", "巴曲酶", "维生素K1", "卡络磺钠", "氨基己酸")
_PREG_NSAID_BAN = ("布洛芬", "双氯芬酸", "塞来昔布", "洛索洛芬", "吲哚美辛", "酮咯酸", "依托考昔", "美洛昔康", "萘普生")
_STEROID_DRUGS = ("地塞米松", "甲泼尼龙", "泼尼松", "氢化可的松")
_ANAEROBIC_OR_BROAD_ABX = (
    "甲硝唑", "奥硝唑", "替硝唑", "舒巴坦", "他唑巴坦", "克拉维酸",
    "美罗培南", "亚胺培南", "比阿培南", "厄他培南", "头孢美唑", "头孢西丁", "克林霉素",
)
_TOMORROW_DC_RE = re.compile(r"[，,；;]?(?:拟|计划|准备|可于|预计)?明日(?:可|拟)?(?:出院|办理出院)")
_DS_FALSE_NO_MED_RE = re.compile(
    r"(?:住院期间|全程)?(?:均|亦)?未(?:使用|予|行|用|应用)(?:任何|常规|系统|特殊|有效|治疗性)*(?:药物|用药|药物治疗|治疗性药物)(?:治疗)?"
)
_PREOP_INCISION_RE = re.compile(r"切口敷料|手术切口|术后切口|切口愈合|切口干洁|切口渗血|切口无红肿|切口无异常|拆线")
_PAST_SCAR_RE = re.compile(
    r"(?:既往|陈旧性|曾于?|曾行|外院|入院前|多年前|\d+[个]?月前|\d+年前)[^\n，,。；;]{0,24}(?:剖宫产术|手术|术后|切口|瘢痕|术(?!前))"
    r"|(?:结肠|直肠|胃|乳腺|肺|甲状腺|肿瘤|癌|恶性肿瘤|支架)[^\n，,。；;]{0,8}术后(?:辅助)?(?:化?疗|放疗|随访|复查)?"
    r"|术后辅助(?:化?疗|放疗|治疗)"
)
_NONSURG_CUR_POSTOP_RE = re.compile(r"术后\s*第\s*[-−\d一二三四五六七八九十]+|术后(?:即刻|首次|切口|引流|拆线|换药|镇痛|处理|常规|恢复)|切口|引流管|拆线|手术顺利|手术方式")
_PREOP_BEDSIDE_SANITIZE_RE = re.compile(r"[，,；;]?[^\n，,。；;]*(?:术后\s*第|切口|敷料|拆线|引流|安返病房)[^\n，,。；;]*")
_POSTOP_DAY_ASSERT_RE = re.compile(r"术后\s*第\s*(-?\d+)\s*[天日]")
_POSTOP_PLAN_PREFIX_RE = re.compile(r"(?:拟|计划|建议|预计|待|可于|观察至|留置至|满)\s*$")
_POSTOP_ORDER_SUFFIX_RE = re.compile(r"^\s*(?:复查|拔|拆|停|改|下床|进食|恢复|出院|换药|观察|随访|再)")
_FEBRILE_CLAIM_NORMAL_RE = re.compile(r"体温(?:监测)?(?:正常|平稳)|未再发热|无发热")
_HEMISPHERE_L_RE = re.compile(r"左(?:侧)?(?:基底节|内囊|额叶|顶叶|颞叶|枕叶|半卵圆|辐射冠|丘脑|大脑中动脉|大脑前动脉|大脑半球)")
_HEMISPHERE_R_RE = re.compile(r"右(?:侧)?(?:基底节|内囊|额叶|顶叶|颞叶|枕叶|半卵圆|辐射冠|丘脑|大脑中动脉|大脑前动脉|大脑半球)")
_LIMB_L_RE = re.compile(r"左(?:侧)?(?:上下肢|上肢|下肢|肢体|偏瘫|肌力)")
_LIMB_R_RE = re.compile(r"右(?:侧)?(?:上下肢|上肢|下肢|肢体|偏瘫|肌力)")
_ACUTE_DURATION_RE = re.compile(r"(?:小时|钟头|(?<![0-9])([1-9]|1[0-3])天|[一二两三四五六七八九十]天|1周|一周)")
_NONSURG_INVASIVE_EXAM_RE = re.compile(r"(?:穿刺|活检|ERCP|经内镜逆行胰胆管|支气管镜|冠状动脉造影|冠脉造影|全脑血管造影|DSA)")
_NONINVASIVE_IMAGING_EXEMPT_RE = re.compile(r"(?:CTA|CT血管造影|MRA|MRV|超声造影|CTV)")
_DIFF_MODALITY_CITE_TOKENS = (
    ("MRI", ("MRI", "磁共振")),
    ("CT", ("CT", "CTA", "CT血管造影")),
    ("超声", ("超声", "B超", "彩超")),
    ("X线", ("X线", "胸片", "平片")),
    ("内镜", ("胃镜", "肠镜", "内镜", "肛门镜")),
    ("病理", ("病理", "活检")),
    ("培养", ("血培养", "尿培养", "痰培养", "培养")),
    ("C肽", ("C肽", "C-肽")),
    ("胰岛抗体", ("胰岛抗体", "胰岛素自身抗体", "GAD")),
    ("D-二聚体", ("D-二聚体", "D二聚体")),
    ("肌钙蛋白", ("肌钙蛋白", "cTnI", "cTnT")),
    ("BNP", ("BNP", "NT-proBNP")),
    ("淀粉酶", ("淀粉酶",)),
)
_THROMBOLYTIC_DRUGS = ("阿替普酶", "替奈普酶", "尿激酶", "rt-PA", "rtPA")
_ANTICOAG_NAMES = ("低分子肝素", "依诺肝素", "那屈肝素", "达肝素", "磺达肝癸钠", "华法林", "利伐沙班", "阿哌沙班", "达比加群", "肝素")
_ABX_CORE_NAMES = (
    "头孢", "左氧", "莫西", "阿莫西林", "哌拉西林", "美罗培南", "亚胺培南", "厄他培南",
    "甲硝唑", "奥硝唑", "阿奇霉素", "氨曲南", "磷霉素", "呋喃妥因", "环丙", "诺氟",
    "庆大", "阿米卡星", "妥布霉素", "克林", "万古", "替考拉宁", "利奈唑胺", "青霉素", "磺胺",
)
_PRESENTING_SYMS_FOR_DS = ("胸痛", "腹痛", "气促", "呼吸困难", "发热", "头痛", "恶心", "呕吐", "便血", "血尿", "水肿", "乏力", "咳嗽", "咳痰", "意识障碍")
_V06_EXTRA_ABNORMAL_CUE_RE = re.compile(
    r"(?:[1-4]\s*[+＋]|[+＋]\s*[1-4]|[（(]\s*[+＋]{1,4}\s*[)）]|\+{2,4}|＋{2,4}|弱阳性|阳性|增大|肥大|增生|扩大|膨大|萎缩|变薄|毛糙"
    r"|潴留|残余尿|蛋白尿|血尿|贫血|低蛋白|迂曲|移位|受压|模糊|紊乱|低平|倒置|早搏|传导阻滞|ST段压低|T波改变"
    r"|心律失常|顺应性减低|舒张功能减[退低]|收缩功能减[退低]|LVEF\s*[1-4]\d%|EF\s*[1-4]\d%|狭窄|闭塞|反流|低回声|强回声|无回声|钙化|斑块|息肉|囊肿|肌瘤"
    r"|气肿|不张|大疱|透亮度|纹理|浸润|硬化|纤维化|水肿|充血|糜烂|脱垂|痔|裂|瘘|疝)"
)
_UTERUS_PREG_SIZE_IDIOM_RE = re.compile(
    r"(?:(?:如|约|似|相当于|达|近)\s*(?:妊娠|孕)\s*[\d一二两三四五六七八九十]+(?:个?月|周|天|日)(?:余)?(?:大小|大)?|(?:妊娠|孕)\s*[\d一二两三四五六七八九十]+(?:个?月|周|天|日)(?:余)?大小)"
)


def _compute_ckd_epi_2021(scr_umol, age, sex):
    """Race-free CKD-EPI 2021 creatinine eGFR (mL/min/1.73m^2)."""
    scr_mg = max(0.2, float(scr_umol) / 88.4)
    ag = max(18.0, min(100.0, float(age or 45.0)))
    is_f = str(sex or "").strip() == "女"
    kappa = 0.7 if is_f else 0.9
    alpha = -0.241 if is_f else -0.302
    sex_mult = 1.012 if is_f else 1.0
    ratio = scr_mg / kappa
    return round(142.0 * (min(ratio, 1.0) ** alpha) * (max(ratio, 1.0) ** -1.200) * (0.9938 ** ag) * sex_mult, 1)


def _format_egfr_reference_line(age, sex):
    ag = max(18.0, float(age or 45.0))
    pts = [(90, _compute_ckd_epi_2021(90, ag, sex)), (120, _compute_ckd_epi_2021(120, ag, sex)), (150, _compute_ckd_epi_2021(150, ag, sex)), (200, _compute_ckd_epi_2021(200, ag, sex))]
    return "；".join(f"Cr {c}μmol/L -> eGFR≈{g}" for c, g in pts)


_LAYER2_REPAIR_TIPS = {
    "CONTRACT_NONSURG_INVASIVE_EXAM_WITHOUT_OP_NOTE": "当前为非手术住院，禁止安排肾/肝/胸腰穿刺、活检或有创冠脉造影，请改用无创CTA/MRA/超声或尿蛋白定量！",
    "CONTRACT_CLINICAL_DISTINCTION_CITES_UNREPORTED_EXAM": "clinical_distinction在首次病程(第0天11:30)写入，严禁在exclude_basis中提及尚未回报或未列入exams的检验/影像词(CT/MRI/超声/培养/淀粉酶/D-二聚体等)！请二选一直接修复：(1)删除exclude_basis中的一切检查化验词，仅用入院病史症状体征鉴别；或(2)若确由某项已开检查排除，将status改为excluded_inpatient、填写exclude_exam_id并在该检查finding写入明确阴性排除分句！",
    "CONTRACT_DUPLICATE_MED_ENTRY": "同种药物与给药途径只能保留1条统一疗程，出院继续带药请设discharge_med=true且stop_day=null！",
    "CONTRACT_24H_MONITOR_TOO_SHORT": "24小时动态血压/Holter从order到result须间隔>=24小时（如第0天10:00开具 -> 第1天10:30回报）！",
    "CONTRACT_HPI_CC_ONSET_CONFLICT": "主诉发病时长与现病史描述的天数/小时必须严格一致！",
    "CONTRACT_PE_EDEMA_CONTRADICTION": "general_pe写了无水肿/未见水肿时，specialty_pe不可再写凹陷性水肿或浮肿！",
    "CONTRACT_PE_BABINSKI_CONTRADICTION": "general_pe不可与specialty_pe出现巴氏征阳性 vs 无病理征的矛盾！",
    "CONTRACT_PE_LUNG_RALES_CONTRADICTION": "general_pe写了肺呼吸音清/未闻及啰音时，specialty_pe不可再写湿啰音/干啰音/哮鸣音，须保持两处肺部听诊完全一致！",
    "CONTRACT_ECG_SINUS_AFIB_CONTRADICTION": "同一次心电图严禁同时写窦性心律不齐与心房颤动，请明确单一主导心律！",
    "CONTRACT_BEDSIDE_LEAKS_FUTURE_EXAM": "daily_states[i].bedside_symptoms_signs严禁出现晚于obs_hm才回报的exams检查名称(如产科请只写床旁胎心142次/分，切勿写‘胎心监护’四字；勿写超声/CT/心电图等检查名)！",
    "CONTRACT_SECONDARY_EXAM_INCOMPATIBLE": "次要诊断(如高血压/糖尿病等)若靠既往病史或入院床旁血压/体征确立，请设source=\"pre_existing\"或\"admit_finding\"且将exam_id设为null，严禁把高血压绑定到心电图等不匹配检查上！",
    "CONTRACT_INPATIENT_EXAM_DUPLICATES_HPI_OR_ADMIT_BP": "exams中禁止把单次床旁‘血压监测/体温测量’列为检验检查(除非是24小时动态血压)，且住院复测检查(result_hm>09:30)的finding数值须为院内新测值，不可原样照抄hpi中已写的院外门诊旧数值！",
    "CONTRACT_PREOP_BEDSIDE_CONTAMINATION": "未手术或术前时点(op_end_hm之前)的bedside_symptoms_signs严禁出现术后/切口/敷料/引流管/安返病房等术后字眼！",
    "CONTRACT_MISSING_PATHOLOGY_EXAM": "当surgery.has_pathology=true时，exams中必须增加1项kind=\"病理\"的病理检查且order_day >= surgery.do_day；或若本术式不切取病理标本请设has_pathology=false！",
    "CONTRACT_ADMIT_SECONDARY_USES_LATER_EXAM": "secondary_diagnoses若设source=\"admit_finding\"且引用exam_id，该检查必须于第0天09:30及之前已回报；若系入院后新查出请将source改为\"inpatient_new\"！",
    "CONTRACT_MISSING_DAILY_STATE": "daily_states必须覆盖第0天到第los天每一天（每年每天至少1条，含day=0不晚于09:30及day=los不晚于10:00）！",
    "CONTRACT_IV_OR_CHEMO_DISCHARGE_MED": "严禁将静滴、肌注、雾化液(雾化吸入)或静脉化疗药设为 discharge_med=true！呼吸慢病出院带药请写口服药或定量吸入气雾剂/粉雾剂，住院雾化药请设 stop_day <= los 且 discharge_med=false。",
    "CONTRACT_MED_CAUSALITY_VIOLATION": "药物若无早期阳性检查依据且系基于症状/诊断经验使用，请将 basis_type 设为 empiric_admission 或 bedside_status 并设 trigger_exam_id=null，确保 decide/start >= trigger_exam.result！",
    "CONTRACT_SURGERY_BEFORE_TRIGGER_EXAM": "术前检查 result_day/hm 必须早于手术拟定与开始时间，若未在术前完成请将 preop_trigger_exam_id 设为 null！",
    "CONTRACT_CONFIRM_EXAM_NOT_DIAGNOSTIC": "被 diagnosis_plan.confirm_exam_id 指向的主确诊检查必须将 exam_status 设为 abnormal_diagnostic 且 finding 含清晰阳性确诊数值或解剖所见！",
    "CONTRACT_CONFIRM_FINDING_NOT_ABNORMAL": "被 confirm_exam_id 指向的检查 finding 必须包含明确支持主诊断的阳性数值或异常解剖所见！",
    "TUMOR_MARKER_CANNOT_CONFIRM_OR_EXCLUDE_CANCER": "肿瘤标志物(CEA/CA125/PSA等)不能单独确诊或排除恶性肿瘤！排除肿瘤请改用病理或CT/MRI影像(并在finding写明确阴性所见)，或将肿瘤鉴别设clinical_distinction！",
    "EVIDENCE_FINDING_INSUFFICIENT_FOR_CONFIRM": "confirm_exam_id 指向检查的 finding 与主诊断匹配度不足，请在该检查 finding 中写清直接支撑主诊断的关键影像/解剖所见（例如胆囊结石嵌顿+胆囊壁增厚毛糙等）！",
    "ABNORMAL_OR_VAGUE_EXAM_LACKS_EXCLUSION_CLAUSE": "若将鉴别诊断设为 excluded_inpatient 并指向异常检查(如CT/MRI)，该检查 finding 原文必须写出明确阴性排除分句(如未见脑出血或占位)；否则改设 clinical_distinction 并仅用第0天11:30前症状体征鉴别！",
    "NONSPECIFIC_LAB_CANNOT_CONFIRM_ORGAN_DX": "血常规/CRP/肝肾功等非特异性化验不能单独作为结石/器官感染/阑尾炎的主确诊依据，请安排或引用匹配该器官的影像/病原检查(超声/CT/MRCP/培养)作为 confirm_exam_id！",
    "PLAUSIBILITY_EGFR_FORMULA_OR_STAGE_MISMATCH": "若同时写肌酐(μmol/L)与eGFR及CKD分期，必须符合CKD-EPI公式且G3需eGFR 30-59、G2需60-89！",
    "PLAUSIBILITY_STROKE_WITHIN_WINDOW_NO_THROMBOLYSIS_DECISION": "未行静脉溶栓时请将起病时间设为发病>=6小时（或写明明确禁忌证/超窗原因），不可3小时内到达却仅静等MRI未评估溶栓！",
    "PLAUSIBILITY_ANTIPLATELET_WITHIN_24H_OF_THROMBOLYSIS": "静脉溶栓(阿替普酶等)后24小时内严禁给予阿司匹林/氯吡格雷/抗凝药！",
    "PLAUSIBILITY_STROKE_MISSING_NIHSS": "脑梗死病例必须在specialty_pe写明具体NIHSS评分及入院肌力侧别！",
    "PLAUSIBILITY_METOPROLOL_SUCCINATE_BID": "美托洛尔缓释片通常为每日一次(qd)给药，请改回qd！",
    "PLAUSIBILITY_STATIN_INTENSITY_LABEL_MISMATCH": "阿托伐他汀20mg属中等强度而非高强度强化他汀，请写40mg高强度或写标准调脂治疗！",
    "PLAUSIBILITY_INFECTED_STONE_DELAYED_ABX": "尿路结石合并感染必须在第0天即启用经验性抗感染药物，并在碎石术中Detail写明留置双J管/输尿管支架及拔除计划！",
    "PLAUSIBILITY_MATERNAL_VITK_FOR_NEWBORN": "禁止给产前孕妇肌注维生素K1替代新生儿出生后预防出血，请移除孕妇维生素K1！",
    "PLAUSIBILITY_CTG_ABSENT_VARIABILITY_CALLED_NORMAL": "胎心监护有意义正常应写为变异良好/中等变异(6-25次/分)且有加速，不可写“无明显变异”却判为正常！",
    "PLAUSIBILITY_MISSING_FOLLOWUP_RECHECK_EXAM": "住院los>=4天必须在第2天及之后(order_day>=2)安排至少1项关键复查检查(如复查血常规/CRP/电解质肾功/血糖/心肌酶/术后超声)并设pending_at_discharge=false！",
    "PLAIN_ECG_CANNOT_EXCLUDE": "普通静息心电图不能排除心肌梗死、急性冠脉综合征、心力衰竭或阵发房颤，请将该鉴别诊断的status改为\"clinical_distinction\"并设exclude_exam_id=null，仅基于临床表现做谨慎鉴别！",
    "PLAIN_US_CANNOT_EXCLUDE": "普通超声/B超不能可靠排除消化道穿孔、肠系膜缺血/栓塞或输尿管结石，请改用CT/CTA，或将status改为\"clinical_distinction\"与exclude_exam_id=null！",
    "BASIC_LAB_CANNOT_EXCLUDE": "血尿常规/CRP/D-二聚体阴性不能单独排除器质性病变、栓塞或肿瘤，请改用针对性影像或将status改为\"clinical_distinction\"与exclude_exam_id=null！",
    "CONTRACT_RALES_TRAJECTORY_WITHOUT_BASELINE": "入院查体与早期病程未闻及肺部啰音时，后续daily_states不可写‘啰音较前减少/啰音消失’！请保持肺部听诊演变前后真实一致！",
    "CONTRACT_PE_LEAKS_FUTURE_EXAM": "general_pe/specialty_pe是入院第0天09:30体格检查，严禁写入09:30后才回报的辅助检查(CT/MRI/超声/血气等)结论！",
    "CONTRACT_DEMOGRAPHIC_TEMPLATE_BLEED": "严禁出现与年龄性别不符的套话(如14岁以下写吸烟饮酒婚育史、男性写孕产月经史、56岁及以上未孕女性写育龄女性)！",
    "PLAUSIBILITY_TOXIC_MGSO4_DOSE": "妊娠保胎硫酸镁静脉维持速度通常为1-2g/h，严禁写出>=3g/h的超高中毒剂量！",
    "PLAUSIBILITY_PEDIATRIC_OVERDOSE": "低龄儿童严禁套用成人固定剂量(头孢克肟按8mg/kg/d分2次口服，7-10kg婴儿每次仅30-40mg bid；布地奈德婴幼儿每次0.25-0.5mg bid)！",
    "PLAUSIBILITY_ANALGESIC_MISLABELED_ANTIBIOTIC": "帕瑞昔布等NSAIDs/镇痛药不可写成抗感染/抗菌治疗，请修改适应证为术后镇痛并单独核对抗菌方案！",
}


def _format_layer2_retry_hint(exc):
    base = _v04._format_layer2_retry_hint(exc)
    msg = str(exc)
    tips = [tip for code, tip in _LAYER2_REPAIR_TIPS.items() if code in msg]
    return base + (("；重要修正指引：" + "；".join(tips)) if tips else "")


def _detect_limb_deficit_sides(text):
    left_def = right_def = False
    for cl in re.split(r"[，,。；;\n]", str(text or "")):
        cl_s = cl.strip()
        if not cl_s or re.search(r"否认|未见|未引出|无明显[^\n]{0,4}(?:无力|瘫痪|障碍)", cl_s):
            continue
        is_def = bool(
            re.search(r"无力|偏瘫|瘫痪|麻木|活动受限|活动障碍|肌力下降|肌力减退|肌力减弱|巴氏征\s*[+＋阳性]", cl_s)
            or re.search(r"肌力\s*(?:[0-4]|[ⅠⅡⅢⅣ]|I{1,3}(?![Vv])|IV)\s*级", cl_s)
        )
        if not is_def:
            continue
        if _LIMB_L_RE.search(cl_s):
            left_def = True
        if _LIMB_R_RE.search(cl_s):
            right_def = True
    return left_def, right_def


def _post_delivery_dx_name(base_dx, gest_weeks=None):
    dx = str(base_dx or "").strip()
    if "剖宫产术后" in dx or "已分娩" in dx:
        return dx
    clean = re.sub(r"（[^）]*待产[^）]*）", "", dx).replace("待产", "").strip("、，,（）() ")
    gw = f"孕{int(gest_weeks)}周" if gest_weeks else ""
    prefix = f"{gw} " if (gw and gw not in clean) else ""
    if not clean:
        clean = "妊娠"
    return f"{prefix}{clean}（剖宫产术后，已分娩）".strip()


# ---------------------------------------------------------------------------
# Layer 1: Coherent Stratified Macro Profile Sampling
# ---------------------------------------------------------------------------

_OUTPATIENT_ONLY_DX_WORDS = (
    "发育障碍", "言语和语言", "多动", "抽动", "近视", "散光", "斜视", "龋", "牙龈炎", "健康查体",
    "恢复期", "后遗症", "陈旧性脑梗死",
)


def _profile_eligible(p):
    if not _v04._profile_eligible(p):
        return False
    dx = (p.get("primary_dx") or {}).get("name") or ""
    age = float(p.get("age") or 0)
    if age > 88.0:
        return False
    if any(w in dx for w in _OUTPATIENT_ONLY_DX_WORDS):
        return False
    if "腺样体肥大" in dx and age >= 18.0:
        return False
    return True


def _build_candidate_profile(stats, prng, raw_jid):
    p = planner.draw_patient(stats, prng, raw_jid, slot=None)
    if p is None or not _profile_eligible(p):
        return None
    dx_name = p["primary_dx"]["name"]
    code = p["primary_dx"].get("code3") or ""
    strata = planner.strata_of(dx_name, code)
    raw_los = int(planner._pick(prng, planner._table(stats, "los", strata)["items"]) or 6)
    los = max(4, min(9, raw_los))
    s_tab = planner._table(stats, "surgery", strata)["items"]
    surgical = prng.random() < s_tab.get("yes", 0) / max(1, s_tab.get("yes", 0) + s_tab.get("no", 0))
    pname = None
    if surgical:
        pkey, psource = planner.proc_for(stats, strata, dx_name, age=p["age"])
        pkey = planner._pick(prng, pkey) if pkey else None
        if pkey is None:
            surgical = False
        else:
            pname, _, new_name = planner.realize_surgery(pkey, psource, p, prng, lateral_dx=True)
            dx_name = new_name
            if not _is_therapeutic_surgery(pname):
                surgical = False
                pname = None

    # Fix 1.1A: Mandatory surgery for peritonitis appendicitis + urinary/biliary/ENT anatomy-procedure alignment
    if "阑尾炎" in dx_name and any(w in dx_name for w in ("腹膜炎", "穿孔", "坏疽")) and not surgical:
        surgical = True
        pname = "腹腔镜阑尾切除术"
    if surgical and float(p.get("age") or 0) > 82.0:
        return None
    if surgical and "胆总管结石" in dx_name:
        pname = "腹腔镜胆囊切除联合胆总管切开取石术"
    elif surgical and "腺样体肥大" in dx_name and "扁桃体" not in dx_name:
        pname = "低温等离子腺样体消融切除术"
    elif surgical and "膀胱结石" in dx_name and "输尿管" not in dx_name and "肾" not in dx_name:
        pname = "经尿道膀胱结石激光碎石取石术"
    elif surgical and "输尿管" in dx_name and "膀胱" not in dx_name and "肾" not in dx_name:
        if not pname or "输尿管" not in pname:
            side_tok = "右侧" if "右" in dx_name else ("左侧" if "左" in dx_name else "")
            pname = f"经尿道{side_tok}输尿管镜钬激光碎石取石术"

    # Fix 1.1B: Obstetric surgical indication & antenatal diagnosis coherence
    is_preg = bool(p.get("pregnant")) or any(w in dx_name for w in ("妊娠", "待产", "胎膜早破", "产程"))
    if is_preg and p["sex"] == "女":
        p["pregnant"] = True
    gest_w = None
    if p.get("pregnant"):
        gest_w = planner.gest_for(dx_name, prng)
        term_ob_words = ("待产", "胎膜早破", "临产", "分娩", "头盆不称", "臀位", "横位", "足位", "胎儿宫内窘迫", "胎儿窘迫", "瘢痕子宫", "前置胎盘")
        if (pname and planner.proc_family_of(pname, "key") == "剖宫产") or (not surgical and (any(w in dx_name for w in term_ob_words) or gest_w >= 37)):
            surgical = True
            pname = "子宫下段剖宫产术"
            if gest_w < 37:
                gest_w = prng.randint(37, 40)
            if not any(w in dx_name for w in _CS_INDICATION_WORDS):
                ind_pool = ("瘢痕子宫", "臀位", "胎儿宫内窘迫", "头盆不称") if float(p.get("age") or 0) >= 24.0 else ("臀位", "胎儿宫内窘迫", "头盆不称")
                ind = prng.choice(ind_pool)
                dx_name = f"孕{gest_w}周{ind}"

    clean_comorbs = _clean_comorbidities(p.get("comorbidities"), dx_name, p["age"], p["sex"])
    dept = _coherent_dept(dx_name, p["age"], p["sex"], bool(p.get("pregnant")), bool(surgical), p.get("dept"))

    # Fix 1.1C: Acute neurology hospitalization should not be seeded with recovery/sequela ICD tags
    if "神经内科" in dept and any(w in dx_name for w in ("脑梗死恢复期", "脑梗死后遗症", "陈旧性脑梗死")):
        dx_name = "急性脑梗死"

    prof = {
        "admission_id": raw_jid,
        "idx": 0,
        "admit_date": planner.fictional_date(raw_jid),
        "sex": p["sex"],
        "age": p["age"],
        "age_text": planner.age_text(p["age"]),
        "dept": dept,
        "primary_dx_raw": dx_name,
        "code3": code,
        "pregnant": bool(p.get("pregnant")),
        "gest_weeks": gest_w,
        "los": los,
        "surgical": bool(surgical),
        "suggested_procedure": pname,
        "clean_comorbidities": clean_comorbs,
    }
    prof["stratum"] = classify_profile_stratum(prof)
    return prof


def _profile_signature(p):
    return (
        str(p.get("dept") or ""),
        str(p.get("sex") or ""),
        str(p.get("age_text") or ""),
        str(p.get("primary_dx_raw") or ""),
        int(p.get("los") or 0),
        bool(p.get("surgical")),
    )


def sample_macro_profiles(stats, n=28, seed=20261205, id_prefix="V05P", stratify=True, dev_profiles=None, max_per_dx=2):
    """Layer 1: Sample stratified coherent profiles optionally disjoint from dev_profiles."""
    dev_sigs = {_profile_signature(p) for p in (dev_profiles or ())}
    if not stratify:
        per_stratum = {STRATA_ORDER[0]: n}
        active_strata = (STRATA_ORDER[0],)
    else:
        base_q, rem = divmod(n, len(STRATA_ORDER))
        per_stratum = {st: base_q + (1 if i < rem else 0) for i, st in enumerate(STRATA_ORDER)}
        active_strata = STRATA_ORDER

    buckets = {st: [] for st in active_strata}
    dx_counts = collections.Counter()
    seen_sigs = set()
    attempts = 0
    max_attempts = max(1600, n * 160)
    while sum(len(v) for v in buckets.values()) < n and attempts < max_attempts:
        raw_jid = f"{id_prefix}-{seed}-RAW{attempts:05d}"
        attempts += 1
        prng = random.Random(planner.seed_of(seed, raw_jid, "macro"))
        cand = _build_candidate_profile(stats, prng, raw_jid)
        if cand is None:
            continue
        st = cand["stratum"] if stratify else STRATA_ORDER[0]
        if len(buckets[st]) >= per_stratum[st]:
            continue
        sig = _profile_signature(cand)
        if sig in dev_sigs or sig in seen_sigs:
            continue
        dx_name = cand["primary_dx_raw"]
        if dx_counts[dx_name] >= max_per_dx and attempts < max_attempts * 0.8:
            continue
        seen_sigs.add(sig)
        dx_counts[dx_name] += 1
        buckets[st].append(cand)

    ordered = []
    max_b = max((len(v) for v in buckets.values()), default=0)
    for i in range(max_b):
        for st in active_strata:
            if i < len(buckets[st]):
                ordered.append(buckets[st][i])

    if len(ordered) < n:
        got = {st: len(buckets[st]) for st in active_strata}
        raise RuntimeError(f"Only sampled {len(ordered)} < {n} coherent profiles (by_stratum={got})")

    profiles = []
    for idx, prof in enumerate(ordered[:n]):
        jid = f"{id_prefix}-{seed}-{idx:05d}"
        prof_out = dict(prof)
        prof_out["idx"] = idx
        prof_out["admission_id"] = jid
        prof_out["admit_date"] = planner.fictional_date(jid)
        profiles.append(prof_out)
    return profiles


def sample_disjoint_heldout_profiles(stats, n=16, seed=20261205, id_prefix="V05H", dev_profiles=None, max_per_dx=2):
    return sample_macro_profiles(
        stats, n=n, seed=seed, id_prefix=id_prefix, stratify=True, dev_profiles=dev_profiles, max_per_dx=max_per_dx,
    )


def sample_archetype_profiles(arch_data, n=16, seed=20261205, id_prefix="V060A", dev_profiles=None, max_per_dx=1):
    """Layer 1 (Route A): Sample stratified profiles directly from k>=11 joint fold 2-7 clinical archetypes."""
    archs = list(arch_data.get("archetypes") if isinstance(arch_data, dict) else (arch_data or ()))
    dev_sigs = {_profile_signature(p) for p in (dev_profiles or ())}
    base_q, rem = divmod(int(n), len(STRATA_ORDER))
    per_stratum = {st: base_q + (1 if i < rem else 0) for i, st in enumerate(STRATA_ORDER)}

    pool_rng = random.Random(planner.seed_of(seed, id_prefix, "arch_pool"))
    buckets = {st: [] for st in STRATA_ORDER}
    seen_sigs = set()
    dx_counts = collections.Counter()
    c3_counts = collections.Counter()

    for st in STRATA_ORDER:
        need = per_stratum[st]
        if need <= 0:
            continue
        st_pool = [a for a in archs if a.get("stratum") == st]
        weighted = sorted(
            st_pool,
            key=lambda a: -math.log(max(1e-9, pool_rng.random())) / math.sqrt(max(1, int(a.get("n_stays") or 1))),
        )
        for relax_dx in (False, True):
            if len(buckets[st]) >= need:
                break
            for arch in weighted:
                if len(buckets[st]) >= need:
                    break
                dx_key = arch.get("source_dx_norm") or arch["primary_dx_raw"]
                c3_key = arch.get("code3") or ""
                if not relax_dx and (dx_counts[dx_key] >= max_per_dx or (c3_key and c3_counts[c3_key] >= max_per_dx)):
                    continue
                if relax_dx and any(x.get("archetype_id") == arch["archetype_id"] for x in buckets[st]):
                    continue
                prng = random.Random(planner.seed_of(seed, id_prefix, arch["archetype_id"], str(len(buckets[st]))))
                aq = arch.get("age_quantiles") or [40.0, 45.0, 50.0, 55.0, 60.0]
                q25, q75 = float(aq[1]), float(aq[3])
                if arch.get("age_band") == "child_0_13":
                    if q75 < 2.0:
                        age_val = round(prng.uniform(max(0.2, q25), max(0.3, q75)), 1)
                    else:
                        lo_i, hi_i = max(1, int(round(q25))), max(1, int(round(q75)))
                        age_val = float(prng.randint(min(lo_i, hi_i), max(lo_i, hi_i)))
                else:
                    lo_i, hi_i = max(14, int(round(q25))), max(14, int(round(q75)))
                    age_val = float(prng.randint(min(lo_i, hi_i), max(lo_i, hi_i)))

                sc_map = arch.get("sex_counts") or {}
                if sc_map:
                    sx_keys = list(sc_map.keys())
                    sx_wts = [max(1, int(sc_map[k])) for k in sx_keys]
                    sex = prng.choices(sx_keys, weights=sx_wts, k=1)[0]
                else:
                    sex = "女" if arch.get("pregnant") else "男"

                lq = [max(4, min(9, int(x))) for x in (arch.get("los_quantiles") or [5, 6, 7])]
                los_lo, los_mid, los_hi = min(lq), lq[min(1, len(lq) - 1)], max(lq)
                los = prng.choice([los_lo, los_mid, los_mid, los_hi])

                pool_c = list(arch.get("k11_chronic_comorbidities") or ())
                comorbs = prng.sample(pool_c, min(len(pool_c), prng.choice((0, 1, 1, 2)))) if pool_c else []
                is_preg = bool(arch.get("pregnant")) and sex == "女"
                gest_w = (
                    prng.randint(37, 40) if (is_preg and arch.get("surgical"))
                    else (prng.randint(31, 35) if is_preg else None)
                )
                cand = {
                    "admission_id": arch["archetype_id"],
                    "idx": 0,
                    "admit_date": planner.fictional_date(arch["archetype_id"]),
                    "sex": sex,
                    "age": age_val,
                    "age_text": planner.age_text(age_val),
                    "dept": arch["dept"],
                    "primary_dx_raw": arch["primary_dx_raw"],
                    "code3": arch.get("code3") or "",
                    "pregnant": is_preg,
                    "gest_weeks": gest_w,
                    "los": int(los),
                    "surgical": bool(arch.get("surgical")),
                    "suggested_procedure": arch.get("suggested_procedure"),
                    "clean_comorbidities": comorbs,
                    "hospital_pathway": dict(arch.get("hospital_pathway") or {}),
                    "archetype_id": arch["archetype_id"],
                    "archetype_n_stays": int(arch["n_stays"]),
                }
                cand["stratum"] = classify_profile_stratum(cand)
                sig = _profile_signature(cand)
                if sig in dev_sigs or sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                dx_counts[dx_key] += 1
                if c3_key:
                    c3_counts[c3_key] += 1
                buckets[st].append(cand)

    ordered = []
    max_b = max((len(v) for v in buckets.values()), default=0)
    for i in range(max_b):
        for st in STRATA_ORDER:
            if i < len(buckets[st]):
                ordered.append(buckets[st][i])
    if len(ordered) < int(n):
        got = {st: len(buckets[st]) for st in STRATA_ORDER}
        raise RuntimeError(f"Only sampled {len(ordered)} < {n} archetype profiles (by_stratum={got})")

    profiles = []
    for idx, prof in enumerate(ordered[:int(n)]):
        jid = f"{id_prefix}-{seed}-{idx:05d}"
        prof_out = dict(prof)
        prof_out["idx"] = idx
        prof_out["admission_id"] = jid
        prof_out["admit_date"] = planner.fictional_date(jid)
        profiles.append(prof_out)
    return profiles


# ---------------------------------------------------------------------------
# Layer 2: Personalized Vitals, Modality Rules, Script Prompt & Plausibility
# ---------------------------------------------------------------------------

def _sample_personalized_vitals_hint(profile):
    """Deterministically generate disease-coherent individualized vital baselines (no 36.6/80/19/128/78 cloning)."""
    prng = random.Random(planner.seed_of(20261205, profile["admission_id"], "vitals_hint"))
    age = float(profile.get("age") or 45.0)
    dx = str(profile.get("primary_dx_raw") or "")
    comorbs = " ".join(profile.get("clean_comorbidities") or ())
    has_htn = "高血压" in dx or "高血压" in comorbs or "子痫前期" in dx
    is_febrile_inf = any(w in dx for w in ("肺炎", "支气管", "阑尾炎", "胆囊炎", "脓毒", "肾盂肾炎", "感染"))
    is_hf = any(w in dx for w in ("心力衰竭", "心衰", "心肌梗死"))

    if age < 14.0:
        if age < 1.0:
            p0, r0, sbp0, dbp0 = prng.randint(120, 146), prng.randint(30, 40), prng.randint(76, 94), prng.randint(46, 58)
            p1, r1, sbp1, dbp1 = prng.randint(108, 132), prng.randint(26, 34), prng.randint(76, 92), prng.randint(46, 56)
        elif age < 4.0:
            p0, r0, sbp0, dbp0 = prng.randint(106, 132), prng.randint(25, 34), prng.randint(84, 102), prng.randint(52, 64)
            p1, r1, sbp1, dbp1 = prng.randint(94, 118), prng.randint(22, 28), prng.randint(84, 100), prng.randint(52, 62)
        elif age < 8.0:
            p0, r0, sbp0, dbp0 = prng.randint(94, 118), prng.randint(22, 29), prng.randint(90, 108), prng.randint(56, 68)
            p1, r1, sbp1, dbp1 = prng.randint(82, 104), prng.randint(18, 24), prng.randint(90, 106), prng.randint(56, 66)
        else:
            p0, r0, sbp0, dbp0 = prng.randint(82, 106), prng.randint(19, 25), prng.randint(96, 116), prng.randint(60, 72)
            p1, r1, sbp1, dbp1 = prng.randint(74, 96), prng.randint(17, 22), prng.randint(96, 114), prng.randint(60, 70)
        t0 = round(prng.uniform(38.0, 39.1), 1) if is_febrile_inf else round(prng.uniform(36.4, 37.1), 1)
        t1 = round(prng.uniform(36.3, 36.8), 1)
        return {
            "admit": {"T": t0, "P": p0, "R": r0, "SBP": sbp0, "DBP": dbp0},
            "discharge": {"T": t1, "P": p1, "R": r1, "SBP": sbp1, "DBP": dbp1},
        }

    for _ in range(12):
        if is_febrile_inf:
            t0 = round(prng.uniform(38.1, 39.2), 1)
            p0 = prng.randint(92, 108)
            r0 = prng.randint(20, 24)
        elif is_hf:
            t0 = round(prng.uniform(36.3, 37.0), 1)
            p0 = prng.randint(88, 106)
            r0 = prng.randint(21, 24)
        else:
            t0 = round(prng.uniform(36.2, 36.9), 1)
            p0 = prng.randint(68, 86)
            r0 = prng.randint(16, 20)

        if has_htn:
            sbp0 = prng.randint(146, 166)
            dbp0 = prng.randint(88, 98)
            sbp1 = prng.randint(122, 138)
            dbp1 = prng.randint(74, 86)
        else:
            sbp0 = prng.randint(110, 136)
            dbp0 = prng.randint(66, 84)
            sbp1 = prng.randint(112, 134)
            dbp1 = prng.randint(68, 82)

        if (t0, p0, r0, sbp0, dbp0) != (36.6, 80, 19, 128, 78):
            break

    t1 = round(prng.uniform(36.3, 36.8), 1)
    p1 = prng.randint(68, 84) if (t0, p0) != (36.6, 80) else 74
    r1 = prng.randint(16, 19)
    return {
        "admit": {"T": t0, "P": p0, "R": r0, "SBP": sbp0, "DBP": dbp0},
        "discharge": {"T": t1, "P": p1, "R": r1, "SBP": sbp1, "DBP": dbp1},
    }


def check_exam_dx_compatibility(exam, target_dx, role="confirm", claim_basis=""):
    """Upgraded v0.5.0 modality compatibility, polarity, tumor-marker, histology, AS, and TB checks."""
    ok_base, reason_base = _v04.check_exam_dx_compatibility(exam, target_dx, role=role, claim_basis=claim_basis)
    if not ok_base:
        return False, reason_base

    nm = str(exam.get("name") or "")
    fd = str(exam.get("finding") or "")
    dx = str(target_dx or "")
    ft = _exam_features(exam)

    if any(tok in nm for tok in _TUMOR_MARKER_TOKENS):
        if any(w in dx for w in ("癌", "恶性肿瘤", "肉瘤", "淋巴瘤", "肿瘤")):
            return False, f"TUMOR_MARKER_CANNOT_CONFIRM_OR_EXCLUDE_CANCER:{exam.get('id')}->{dx}"

    if role == "exclude" and any(w in nm for w in ("抗酸染色", "痰涂片", "抗酸杆菌")) and "结核" in dx:
        return False, f"SINGLE_AFB_SMEAR_CANNOT_EXCLUDE_TB:{exam.get('id')}"

    if role == "confirm" and any(w in dx for w in _HISTOLOGY_DX_WORDS) and not ft["pathology"]:
        return False, f"HISTOLOGY_DX_REQUIRES_PATHOLOGY_CONFIRM:{exam.get('id')}->{dx}"

    if role == "confirm" and any(w in dx for w in ("强直性脊柱炎", "脊椎关节强硬")):
        if ("HLA" in nm.upper() or ft["inflammatory_only"]) and "骶髂关节" not in fd:
            return False, f"AS_REQUIRES_SACROILIAC_IMAGING:{exam.get('id')}->{dx}"

    if role == "exclude":
        if "眼底" in nm and any(w in dx for w in ("肾炎", "肾小球", "尿路", "蛋白尿")) and "视网膜" not in dx:
            return False, f"FUNDUS_CANNOT_EXCLUDE_NEPHRITIS:{exam.get('id')}->{dx}"
        if ft.get("plain_ecg") and any(w in dx for w in ("心源性", "隐匿性房颤", "阵发性房颤", "肥厚型心肌病", "肺栓塞", "心肌梗死", "急性冠脉", "心力衰竭", "心功能", "冠心病")):
            return False, f"PLAIN_ECG_CANNOT_EXCLUDE:{exam.get('id')}->{dx}"
        if ("超声" in nm or "B超" in nm or "彩超" in nm) and not any(w in nm for w in ("CT", "血管", "心脏")) and any(w in dx for w in ("穿孔", "肠系膜血栓", "肠系膜缺血", "肠系膜栓塞", "动脉栓塞", "肺栓塞", "脑梗死", "糖尿病", "输尿管结石")):
            return False, f"PLAIN_US_CANNOT_EXCLUDE:{exam.get('id')}->{dx}"
        if any(w in nm for w in ("血常规", "尿常规", "CRP", "C反应蛋白", "D-二聚体")) and any(w in dx for w in ("糖尿病", "胎儿结构", "胎儿畸形", "肺栓塞", "血栓性疾病", "肿瘤", "器质性病变", "冠心病", "脑梗死", "尿路感染")):
            return False, f"BASIC_LAB_CANNOT_EXCLUDE:{exam.get('id')}->{dx}"

    return True, ""


_PATHWAY_MED_GUIDANCE = {
    "C18_chemo": "按术后分期规范行奥沙利铂/卡培他滨等辅助化疗方案，配合止吐支持；给药前确认血常规与肝肾功能达标，勿将静脉化疗药列为出院带药。",
    "E11": "结合空腹/餐后血糖谱及HbA1c制定个体化降糖方案（如二甲双胍/阿卡波糖/胰岛素等），合并高血压或肾病者兼顾血压达标、肝肾功能及低血糖防范；出院交代具体血糖监测频率与复查周期。",
    "I20.0": "予阿司匹林联合氯吡格雷或替格瑞洛抗血小板、他汀调脂稳定斑块、β受体阻滞剂或硝酸酯类抗心肌缺血，围介入期注意水化及穿刺点观察，出院明确双抗及他汀疗程。",
    "I21": "急性心肌梗死须及时再灌注或负荷双联抗血小板+抗凝+他汀强化调脂，动态复查肌钙蛋白与心电图；若行PCI植入支架必须双联抗血小板并明确出院二级预防疗程。",
    "I25": "冠心病规范二级预防（抗血小板+他汀+控制血压心率），结合冠脉造影或CTA评估狭窄程度，无需无依据加用抗菌药。",
    "I50": "明确心衰病因及具体NYHA分级；急性淤血予静脉利尿剂减负荷，血流动力学稳定后再稳妥启用或维持ACEI/ARB/ARNI、β受体阻滞剂与螺内酯，动态追踪BNP、体重出入量、血钾及肾功能（出院医嘱须列复查血钾肾功）。",
    "I63": "严格遵循交叉定位，急性脑梗死予阿司匹林或氯吡格雷抗血小板聚集、他汀调脂稳斑及血压血糖调控，记录NIHSS/肌力/吞咽功能与早期康复计划，无脑膜炎指征不做无谓腰穿。",
    "I84": "外痔/内痔结合疼痛或便血特点予以局部护理、静脉活性药或温水坐浴及短期合理镇痛，避免直肠指检与肛门镜能力混淆；老年贫血需规划随访结肠镜闭环。",
    "J15": "社区获得性肺炎尽早经验性启用指南推荐抗菌药物（β-内酰胺类/呼吸喹诺酮等，高热伴肺部浸润勿延迟等肿瘤标志物）及祛痰支持，48-72小时评估体温与CRP/胸片改善。",
    "J18.0": "儿科支气管肺炎严禁套用成人固定剂量：头孢克肟按8mg/kg/d分2次口服(如7-10kg婴儿仅30-40mg bid，严禁写100mg bid！)、布地奈德婴幼儿每次0.25-0.5mg bid(严禁1mg tid)，氨溴索低龄按7.5mg bid；首选胸片评估且吸氧必写SpO2与停氧标准。",
    "J21": "婴儿毛细支气管炎以氧疗（须写明SpO2目标、氧流量及停氧阈值）、雾化平喘（布地奈德0.25-0.5mg bid）及液体支持为主，明确体重核对，无细菌感染证据不滥用广谱抗菌药。",
    "K56": "肠梗阻予胃肠减压、禁食补液纠电解质及抗感染；严密观察腹痛腹胀及肛门排气排便，若行手术须记录术中所见、排气恢复时间及逐步过渡流质进食。",
    "K80.0_acute": "急性胆囊炎伴结石尽早择期或限期腹腔镜胆囊切除（若伴胆总管结石需联用胆总管取石），围术期予覆盖革兰阴性菌/胆道常见菌的短程合理抗菌及抑酸镇痛，无引流管勿虚构。",
    "K80.1_chronic": "慢性胆囊炎择期腹腔镜胆囊切除，清洁-污染胆道手术仅行短程围术期预防用药并在术后及时停药，避免术前写术后切口或无端长期用静滴抗菌药。",
    "K85": "轻症急性胰腺炎以禁食补液、抑酸及对症镇痛为核心；无胆管炎或感染证据禁止预防性使用抗菌药、严禁全身糖皮质激素（地塞米松等），须检测甘油三酯及腹部影像查明病因并记录恢复低脂流质饮食过程。",
    "N18": "慢性肾脏病管理兼顾血压与糖尿病控制、肾功能/电解质动态追踪（警惕高钾）与低盐优质低蛋白饮食指导；仅终末期透析导入病例涉及动静脉内瘘管理。",
    "N20": "泌尿系结石微创碎石取石术式与结石解剖部位严格一致（膀胱结石行膀胱内碎石，输尿管结石行输尿管镜碎石），有发热/培养阳性方诊断尿路感染；交代双J管或尿管拔除时限及术后复查超声。",
}


def match_kb_pathway_anchor(profile):
    """Match profile deterministically to an official NHC clinical pathway in kb_v22.json (sanitizing any middle dot)."""
    kb_data = _mc_kb.load_default_kb()
    if not kb_data:
        return None
    entries = kb_data.get("entries") or {}
    dx = str(profile.get("primary_dx_raw") or "")
    code3 = str(profile.get("code3") or "")[:3]
    age = float(profile.get("age") or 40.0)

    kb_key = None
    # Pass 1: primary diagnosis substring priority (more specific conditions first)
    if "化疗" in dx and ("结肠" in dx or code3 in ("C18", "Z51")):
        kb_key = "C18_chemo"
    elif "糖尿病" in dx:
        kb_key = "E11"
    elif "不稳定型心绞痛" in dx:
        kb_key = "I20.0"
    elif "心肌梗死" in dx:
        kb_key = "I21"
    elif "冠状动脉粥样硬化" in dx:
        kb_key = "I25"
    elif "心力衰竭" in dx or "心功能不全" in dx:
        kb_key = "I50"
    elif "脑梗死" in dx or "大脑动脉" in dx:
        kb_key = "I63"
    elif "痔" in dx:
        kb_key = "I84"
    elif "毛细支气管炎" in dx:
        kb_key = "J21"
    elif ("支气管肺炎" in dx or "肺炎" in dx) and age < 14.0:
        kb_key = "J18.0"
    elif "肺炎" in dx:
        kb_key = "J15"
    elif "肠梗阻" in dx:
        kb_key = "K56"
    elif "胆囊" in dx or "胆石" in dx or "胆总管" in dx:
        kb_key = "K80.0_acute" if ("急性" in dx or "胆管炎" in dx) else "K80.1_chronic"
    elif "胰腺炎" in dx:
        kb_key = "K85"
    elif "慢性肾脏病" in dx or "终末期肾病" in dx:
        kb_key = "N18"
    elif any(w in dx for w in ("肾结石", "输尿管结石", "膀胱结石")):
        kb_key = "N20"

    # Pass 2: code3 fallback when primary diagnosis phrasing didn't hit pass 1
    if kb_key is None:
        code3_map = {
            "E11": "E11",
            "I20": "I20.0",
            "I21": "I21",
            "I25": "I25",
            "I50": "I50",
            "I63": "I63",
            "I84": "I84",
            "J21": "J21",
            "J18": "J18.0" if age < 14.0 else "J15",
            "J15": "J15",
            "K56": "K56",
            "K85": "K85",
            "N18": "N18",
            "N20": "N20",
        }
        if code3 in code3_map:
            kb_key = code3_map[code3]
        elif code3 == "K80":
            kb_key = "K80.0_acute" if ("急性" in dx or "胆管炎" in dx) else "K80.1_chronic"

    ent = entries.get(kb_key) if kb_key else None
    if ent is None:
        tkind = "化疗" if "化疗" in dx else None
        ent = _mc_kb.match_kb(kb_data, code3, dx, tkind=tkind, age=age)
        if ent is not None:
            for k, v in entries.items():
                if v is ent:
                    kb_key = k
                    break
    if ent is None:
        return None
    if age < 14.0 and kb_key not in ("J18.0", "J21"):
        return None

    req_names = []
    for ex in ent.get("exams_required") or ():
        nm = _strip_noise(ex.get("name") or ex.get("key") or "")
        if not nm:
            continue
        if nm == "全天毛细血管血糖谱":
            nm = "空腹及餐后2小时血糖监测"
        if "高血压" not in dx and nm in ("动态血糖、血压监测", "24小时动态血压", "动态血压"):
            continue
        if ("急性" in dx or "心肌梗死" in dx or kb_key == "I21") and "负荷超声心动图" in nm:
            continue
        if not profile.get("surgical") and "冠状动脉造影" in nm and "CT" not in nm and "CTA" not in nm:
            continue
        if nm not in req_names:
            req_names.append(nm)
    if not profile.get("surgical") and kb_key in ("I20.0", "I21", "I25"):
        if not any(x in req_names for x in ("冠状动脉CTA", "冠状动脉CT造影")):
            req_names.append("冠状动脉CTA")

    pathway_name = _strip_noise(ent.get("pathway") or kb_key)
    med_g = _strip_noise(_PATHWAY_MED_GUIDANCE.get(kb_key, ""))
    if kb_key == "I21" and "非ST" in dx:
        pathway_name = "急性非ST段抬高型心肌梗死规范诊疗路径"
    elif kb_key == "I20.0" and not profile.get("surgical"):
        pathway_name = "不稳定型心绞痛（药物规范保守治疗）"
    elif kb_key == "N20":
        pathway_name = (
            f"{dx}（{profile.get('suggested_procedure') or '微创碎石'}）临床路径"
            if profile.get("surgical") else "泌尿系结石规范诊疗路径"
        )
    elif kb_key == "E11" and "肾" in dx:
        pathway_name = "2型糖尿病性肾病规范诊疗路径"
        for extra_ex in ("24小时尿蛋白定量", "尿微量白蛋白/肌酐比值（UACR）"):
            if extra_ex not in req_names:
                req_names.insert(0, extra_ex)
        med_g = (med_g + " 结合UACR/24h尿蛋白与CKD-EPI eGFR明确分期，兼顾SGLT2抑制剂或ACEI/ARB肾脏保护并复查血钾肌酐。").strip()

    dc_list = [_strip_noise(x) for x in (ent.get("discharge_criteria") or ()) if _strip_noise(x)]
    if kb_key == "N18" and not any(w in dx for w in ("5期", "终末期", "尿毒症", "透析")):
        dc_list = ["血压及原发肾病风险控制平稳", "肾功能与电解质趋于稳定，无高钾血症等需住院急症"]
    return {
        "kb_key": kb_key,
        "pathway": pathway_name,
        "exams_required": req_names[:24],
        "med_guidance": med_g,
        "discharge_criteria": dc_list[:4],
    }


def build_script_prompt(profile):
    """Build Layer 2 prompt asking Qwen3-32B to author a medically cohesive v0.5.1 script JSON."""
    surg_line = (
        f"是（拟实施参考术式：{profile['suggested_procedure']}；请安排在住院第 1 至 {profile['los'] - 1} 天内，"
        f"给出 plan_decide_day/hm、pre_hm < planned_op_start_hm < planned_op_end_hm 与实际 op_start_hm < op_end_hm <= post_hm、"
        f"术前评估、麻醉方式与术中所见）"
        if profile["surgical"]
        else "否（本次住院不实施任何手术或有创穿刺/活检/导管造影，treatments.surgery 必须严格设为 null；仅安排无创影像如CTA/MRA/超声及检验检查）"
    )
    preg_note = f"；妊娠孕周：停经 {profile['gest_weeks']} 周" if profile.get("gest_weeks") else ""
    comorb_note = "、".join(profile["clean_comorbidities"]) if profile["clean_comorbidities"] else "无预设慢病（如有确需伴随诊断须补充清晰数值支撑）"
    vh = _sample_personalized_vitals_hint(profile)
    ad_v, dc_v = vh["admit"], vh["discharge"]

    extra_hints = []
    dx_raw = profile.get("primary_dx_raw") or ""
    if float(profile.get("age") or 0) < 14.0:
        w_est = round(max(3.5, min(55.0, float(profile.get("age") or 1.0) * 3.0 + 4.0)), 1)
        extra_hints.append(
            f"- 【儿童专科硬性要求（当前年龄 {profile['age_text']} < 14岁，参考体重约 {w_est}kg）】：必须填写合理 `weight_kg`（kg）；"
            f"全部 `daily_states` 生命体征符合儿童生理范围；严禁套用成人固定剂量（如头孢克肟按 8mg/kg/d 分2次，{w_est}kg 仅约 {round(w_est * 4, 0):.0f}mg bid，禁写 100mg bid；"
            f"布地奈德婴幼儿每次 0.25-0.5mg bid 禁 1mg tid；氨溴索婴儿 7.5mg bid）；轻中度患儿首选胸部X线正位片而非直上胸部CT；勿以成人白细胞>10×10^9/L 界值误判幼儿正常白细胞；个人史只写出生喂养与预防接种，严禁写烟酒婚育史！"
        )
    if any(w in dx_raw for w in ("阑尾炎",)) and any(w in dx_raw for w in ("腹膜炎", "穿孔", "坏疽")) and profile["surgical"]:
        extra_hints.append(
            "- 【急诊手术时限与抗厌氧菌要求】：急性阑尾炎伴腹膜炎请将 `do_day` 设为 1（住院次日尽早手术），"
            "抗菌方案须覆盖厌氧菌（如联合甲硝唑/奥硝唑，或单用含β-内酰胺酶抑制剂复合制剂/头霉素类）。"
        )
    if any(w in dx_raw for w in ("胰腺炎",)) and "重症" not in dx_raw:
        extra_hints.append(
            "- 【轻症胰腺炎规范治疗】：禁止无指征使用糖皮质激素（地塞米松等），无感染证据禁止预防性使用抗菌药物，"
            "禁食后需在后半程 `supportive_actions` 或 `daily_states` 记录恢复流质进食与停抑酸安排。"
        )
    if any(w in dx_raw for w in ("乳腺肿物", "肿物")) and not profile["surgical"]:
        extra_hints.append(
            "- 【未经病理证实禁止病理学确诊】：本例无病理活检标本，`diagnosis_plan.primary_dx_full` 与轨迹应客观使用影像学分级/待查结论（如 `右侧乳腺肿物（BI-RADS 3类）` 且可设 `疑似->疑似`），绝不能仅凭超声或钼靶确诊纤维腺瘤或排除乳腺癌。"
        )
    if profile.get("pregnant"):
        extra_hints.append(
            "- 【孕产妇用药与产科安全】：孕期（尤其>=20周）严禁使用布洛芬、双氯芬酸等全身NSAIDs；无子痫禁止使用地西泮（产前痛症用非药物镇痛支持）；非发生产后大出血勿虚构“宫腔填塞纱布”；"
            "若实施剖宫产，分娩当天及之后 `daily_states.bedside_symptoms_signs` 只描述子宫复旧、恶露、切口及新生儿情况，绝不再写“胎心监护/待产”。"
        )
    if any(w in dx_raw for w in ("脑梗死", "卒中")):
        extra_hints.append(
            "- 【神经定位与病期】：必须严格遵循交叉支配原则（左侧大脑半球/基底节梗死对应右侧肢体无力，反之亦然）；急性发病禁止写“恢复期”。"
        )
    if any(w in dx_raw for w in ("痔",)):
        extra_hints.append(
            "- 【肛肠查体规范】：直肠指检不可写成“直视或可见齿状线以上内痔”（齿状线以上内痔仅肛门镜/肠镜可见）；诊断II度内痔必须在现病史中明确“排便时痔核脱出、便后可自行回纳”。"
        )
    if any(w in dx_raw for w in ("强直", "脊柱炎", "脊椎")):
        extra_hints.append(
            "- 【脊柱关节炎诊断证据】：诊断强直性脊柱炎/脊椎关节强硬不能仅靠 HLA-B27 阳性或腰椎边缘骨赘；若设 discharge_state=\"确诊\"，必须在 exams 中安排骶髂关节影像（MRI/CT/X线）并呈现骶髂关节炎改变，否则请设 疑似->疑似。"
        )
    if any(w in dx_raw for w in ("呼吸衰竭", "肠梗阻", "心力衰竭")):
        extra_hints.append(
            "- 【综合征病因闭合与参数量化】：呼吸衰竭必须明确基础病因（如AECOPD或重症肺炎）并在诊疗中写清无创通气/氧疗模式、压力、FiO2、复查血气与SpO2脱机耐受；"
            "肠梗阻必须评估可能病因（粘连/嵌顿疝/肿瘤排查）与禁食补液量（含氯化钾浓度及尿量出入量）；吸氧患者须写出具体SpO2%与停氧指征。"
        )
    if any(w in dx_raw for w in ("心力衰竭", "心功能不全")):
        extra_hints.append(
            "- 【心衰管理要素】：须明确具体心衰病因（如缺血性/高血压性等）、具体 NYHA 分级（勿写模糊范围 II-III 级），使用利尿剂/ACEI/螺内酯时须在 exams 与临床回应中体现血钾及肾功能监测。"
        )
    if any(w in dx_raw for w in ("结石",)) and any(w in dx_raw for w in ("肾", "输尿管", "膀胱")):
        extra_hints.append(
            "- 【泌尿系结石与感染】：仅在体温、尿白细胞或尿培养确有依据时方可合并诊断尿路感染，无依据不可强行诊断；已微创碎石取石成功者后续仅需复查超声与防复发，勿再写随访至结石完全排出。"
        )
    if any(w in dx_raw for w in ("心绞痛", "心肌梗死")):
        extra_hints.append(
            "- 【急性冠脉规范】：不稳定型心绞痛不得伴持续ST段抬高与肌钙蛋白显著升高；同日实施冠脉造影与PCI支架植入时，造影结果时间戳须早于或等于支架手术结束时间。"
        )
    if profile["surgical"]:
        extra_hints.append(
            "- 【病理与术前排程时间戳】：若 surgery.has_pathology = true，病理检查的 order_day/order_hm 必须 >= surgery.do_day/op_end_hm（如术后即刻送检，result_day >= do_day + 1）；术前触发检查 result <= plan_decide <= pre_hm < planned_op_start_hm。"
        )
    else:
        extra_hints.append(
            "- 【非手术有创操作边界】：当前为非手术住院（surgery=null），严禁在 exams 中列入有创活检（肾活检/肝活检/穿刺活检）、胸腹腰穿刺或有创冠脉造影/DSA；排查血管或肾病请优先使用无创 CTA/MRA/超声/尿蛋白定量。"
        )
    if profile.get("pregnant"):
        extra_hints.append(
            "- 【产科胎监与新生儿规范】：胎心监护正常应描述为“基线稳定、中等变异（6-25次/分）伴加速”（切忌写“无明显变异”却判正常）；绝不可给产前孕妇肌注维生素K1来预防新生儿出血；新生儿复查体重须高于出生体重或明确写生理性体重下降。"
        )
    if any(w in dx_raw for w in ("脑梗死", "卒中")):
        extra_hints.append(
            "- 【急性脑梗死溶栓与NIHSS】：`specialty_pe` 必须含具体 NIHSS 评分；若不用阿替普酶静脉溶栓，请将起病时间设为发病 >= 6小时并说明超窗，启用双抗/抗血小板+他汀；若用阿替普酶溶栓，24小时内严禁给予抗血小板或抗凝药！"
        )
    if any(w in dx_raw for w in ("心肌梗死", "心绞痛", "心力衰竭", "心功能不全")):
        extra_hints.append(
            "- 【心血管用药细节】：美托洛尔缓释片通常 qd 给药（不可写成 bid）；阿托伐他汀 20mg 属中等强度（若写强化降脂请用 40mg 或改称标准调脂）；ACS 应包含负荷/双抗、心脏彩超 LVEF 与动态心肌酶复查。"
        )
    if any(w in dx_raw for w in ("糖尿病", "肾", "心力衰竭")) or "肾" in (profile.get("dept") or "") or any("肾" in c or "糖尿病" in c for c in (profile.get("clean_comorbidities") or ())):
        egfr_ref = _format_egfr_reference_line(profile.get("age"), profile.get("sex"))
        extra_hints.append(
            f"- 【肾功能 CKD-EPI 2021 公式参考（按本例 {profile['sex']} {profile['age_text']} 核准）】：{egfr_ref}；严禁编造与肌酐冲突的 eGFR 或分期。"
        )
    hp = profile.get("hospital_pathway") or {}
    if hp and (hp.get("common_exams") or hp.get("common_meds") or hp.get("common_chief_symptoms")):
        hp_cc = "、".join(hp.get("common_chief_symptoms") or ()) or "按临床主诉体现"
        hp_ex = "、".join(hp.get("common_exams") or ()) or "血常规、生化、影像评估"
        hp_md = "、".join(hp.get("common_meds") or ()) or "结合指征个体化用药"
        extra_hints.append(
            f"- 【本院真实世界临床路径统计锚点（fold 2-7 k>=11 聚合挖掘，同亚型样本 n={hp.get('n_stays') or profile.get('archetype_n_stays') or 'k>=11'}）】：\n"
            f"  * 常见主诉参考：{hp_cc}；\n"
            f"  * 本院高频检查参考：{hp_ex}（请结合病情选取其中关键确诊影像/检验及疗程中复查列入 exams，注意避免拿血常规/CRP等非特异化验单作器官确诊依据）；\n"
            f"  * 本院高频治疗药物参考：{hp_md}（请结合患者指征与禁忌证选择规范具体药名、给药途径与疗程）。"
        )
    if profile.get("use_kb_pathway", False):
        anchor = match_kb_pathway_anchor(profile)
        if anchor is not None:
            req_str = "、".join(anchor["exams_required"]) or "血常规、生化、影像评估"
            dc_str = "；".join(anchor["discharge_criteria"]) or "症状缓解且指标稳定"
            extra_hints.append(
                f"- 【国家卫健委临床路径规范锚点（{anchor['pathway']}，kb_key={anchor['kb_key']}）】：\n"
                f"  * 路径核心必查参考：{req_str}（请从中结合个体病情选取 4-6 项关键检查列入 exams，确保确诊与电解质/肾功/疗效复查闭环，绝不可虚构未实施的肿瘤标志物排除结论）；\n"
                f"  * 路径规范用药与监测：{anchor['med_guidance']}\n"
                f"  * 路径出院参考标准：{dc_str}。"
            )
    extra_block = ("\n" + "\n".join(extra_hints)) if extra_hints else ""

    age_val = float(profile.get("age") or 40.0)
    sex_val = str(profile.get("sex") or "")
    if age_val < 14.0:
        pf_hint = "出生史、喂养史、生长发育及预防接种史、家族史（严禁写吸烟饮酒及婚育史）"
    elif sex_val == "男":
        pf_hint = "个人史（烟酒史等）、家族史（男性严禁写月经史或孕产史）"
    elif sex_val == "女" and age_val >= 56.0 and not profile.get("pregnant"):
        pf_hint = "个人史、婚育及绝经史、家族史（严禁写成育龄女性）"
    else:
        pf_hint = "个人史、婚育史（含孕产次如适用）、家族史"

    return (
        f"请为一位虚拟住院患者设计一份从入院第 0 天到出院第 {profile['los']} 天真实自洽的【v0.6.0 结构化临床剧本 JSON】。\n\n"
        f"【宏观病人画像约束】\n"
        f"- 性别：{profile['sex']}；年龄：{profile['age_text']}{preg_note}\n"
        f"- 规范科室：{profile['dept']}（dept 字段请保持为 {profile['dept']}）\n"
        f"- 统计抽样主诊断种子：{profile['primary_dx_raw']}\n"
        f"- 候选慢性基础病：{comorb_note}\n"
        f"- 住院总天数：los = {profile['los']}（day 从 0 到 {profile['los']}）\n"
        f"- 是否实施治疗性手术：{surg_line}\n"
        f"- 个体化参考生命体征基线（请按病情连续演变）：第0天约 T {ad_v['T']}℃ / P {ad_v['P']}次/分 / R {ad_v['R']}次/分 / BP {ad_v['SBP']}/{ad_v['DBP']}mmHg；"
        f"出院第{profile['los']}天趋于平稳（约 T {dc_v['T']}℃ / P {dc_v['P']}次/分 / R {dc_v['R']}次/分 / BP {dc_v['SBP']}/{dc_v['DBP']}mmHg），`general_pe` 中如写心率须与第0天脉搏 `P` 一致！{extra_block}\n\n"
        f"【v0.6.0 状态转移契约与医学合理性要求（缺一不可）】\n"
        f"1. **诊断轨迹（diagnosis_plan.trajectory）**：只能为 `\"确诊->确诊\"`、`\"疑似->确诊\"` 或 `\"疑似->疑似\"`：\n"
        f"   - `\"确诊->确诊\"`：入院已明确，必须写明 `prior_evidence_source` 或入院基线客观依据；\n"
        f"   - `\"疑似->确诊\"`：`confirm_exam_id` 必须指向第0天09:30之后回报、模态匹配且结果支持主诊断的 `abnormal_diagnostic` 检查（绝不能用血钾/血氨/颈动脉超声/肿瘤标志物/无病理的影像替代组织学确诊）；\n"
        f"   - `\"疑似->疑似\"`：住院期间尚未获金标准确诊依据时诚实设 `discharge_state = \"疑似\"` 与 `confirm_exam_id = null`；\n"
        f"   - `secondary_diagnoses` 每条标明 `source`（`pre_existing` / `admit_finding` / `inpatient_new`）；高血压3级须有 >=180/110mmHg 数值依据；\n"
        f"   - `differentials` 每条标明 `status`（`excluded_inpatient` / `clinical_distinction` / `unexcluded_at_discharge`）：\n"
        f"     - 只有确实通过有效检查排除时才填 `excluded_inpatient` + `exclude_exam_id`（若设 `excluded_inpatient` 且指向某项异常检查如头颅CT/MRI或腹部CT，该检查的 finding 原文必须同时写出明确阴性排除分句如“未见脑出血及占位性病变”“未见穿孔游离气体”，否则改设 `clinical_distinction`！严禁用眼底排除肾炎、用单次心电图排除心源性卒中/房颤/肺栓塞、用普通超声排除穿孔/肠系膜血栓/糖尿病、用血/尿常规或CRP排除糖尿病/肿瘤）；\n"
        f"     - 通过病史与体征在首次病程(第0天11:30)鉴别的疾病填 `clinical_distinction` + `exclude_exam_id: null`，注意：`exclude_basis` 在第0天11:30写入，严禁引用11:30后才回报或未列入 exams 的 CT/MRI/C肽/抗体/D-二聚体结果！\n"
        f"2. **检查闭环、24h监测与复查追踪**：exams 安排 5 至 7 项；`exam_status` 只能填 `\"abnormal_diagnostic\"`、`\"abnormal_secondary\"` 或 `\"normal_exclusion\"`。若含“24小时动态血压/Holter”，开具到回报必须 >= 24小时（result_day >= order_day + 1）；los >= 4 天必须包含至少 1 项第2天及之后(`order_day >= 2`)的复查/疗效监测化验或影像（如复查血常规+CRP、电解质血钾肾功、心肌酶或血糖谱，且 `pending_at_discharge: false`）。若 `surgery.has_pathology = true`，必须在 exams 中列出 `kind: \"病理\"` 且 `order_day >= surgery.do_day`。\n"
        f"3. **药物、支持护理与手术计划/实际时间分离**：\n"
        f"   - 同一种药名+途径仅写1条完整疗程（禁止拆成两条冲突起停记录！）；需出院继续带药的口服/胰岛素一律设 `stop_day: null, stop_hm: null, discharge_med: true`；短期住院停用者写明明确 `stop_day/hm` 且 `discharge_med: false`；\n"
        f"   - 每条 `medications` 和 `treatments.supportive_actions` 含 `decide_day`、`decide_hm`、`start_day`、`start_hm`、`stop_day`、`stop_hm`、`basis_type`（`empiric_admission` / `symptom_or_exam_trigger` / `postop_routine` / `chronic_continuation` / `bedside_status`）和 `trigger_exam_id`（纯因床旁症状请填 `bedside_status` 且 `trigger_exam_id: null`；依赖检查回报请填 `symptom_or_exam_trigger` 且 `trigger_exam.result <= decide <= start`）；\n"
        f"   - 严禁药理错误（氨甲环酸不可防血栓；轻症急性胰腺炎禁用激素/预防性抗菌药；不稳定型心绞痛不得伴持续ST段抬高）；严禁将静滴、静脉推注、肌注、雾化液（雾化吸入）或化疗药设为 `discharge_med = true`（呼吸慢病出院带药请写定量吸入气雾剂/粉雾剂或口服药，院内雾化液必须设 `stop_day <= los` 且 `discharge_med = false`）。\n"
        f"4. **逐日床旁观测与体检零矛盾**：\n"
        f"   - `daily_states` 覆盖第 0 至 {profile['los']} 天完整每天（手术日建议写一条术前 08:30 与一条术后 15:30 条目）；在无手术病例或术前时点（早于 `op_end_hm`）的 `bedside_symptoms_signs` 严禁出现“术后、切口、敷料、拆线”等术后词汇；若 `T >= 37.5℃，绝不写“体温正常/无发热”；\n"
        f"   - `past_history` 须写明药物与食物过敏史，育龄/产科女性写明孕产次；主诉时长与现病史一致；`general_pe` 与 `specialty_pe` 呼吸音/水肿/腹征/肌力/巴氏征完全一致（不可同时写无水肿与双下肢水肿、巴氏征阳性与无病理征，或同次心电图既窦性又房颤）。\n"
        f"5. **成人出院体征平稳**：age >= 14 出院当天 T < 37.8℃、90 <= SBP < 150 mmHg、DBP < 95 mmHg、P < 110 次/分。\n"
        f"6. **严禁输出任何中心圆点符号或 Markdown**。\n\n"
        f"【严格输出以下 JSON 结构】\n"
        f"{{\n"
        f'  "dept": "{profile["dept"]}",\n'
        f'  "weight_kg": {round(max(3.5, min(55.0, float(profile.get("age") or 1.0) * 3.0 + 4.0)), 1) if float(profile.get("age") or 0) < 14.0 else "null"},\n'
        f'  "chief_complaint": "主诉（症状加明确时长，如右侧腰痛伴血尿1天）",\n'
        f'  "hpi": "150-240字具体现病史（发病时长与主诉严格一致）",\n'
        f'  "past_history": "100-180字具体既往史（须含明确药物/食物过敏史及基础病程年限）",\n'
        f'  "personal_family_history": "{pf_hint}",\n'
        f'  "general_pe": "完整一般体格检查（不含T/P/R/BP或若写心率必须与第0天P完全一致，与专科查体无水肿/啰音/肌力/病理征矛盾）",\n'
        f'  "specialty_pe": "60-120字专科情况",\n'
        f'  "diagnosis_plan": {{\n'
        f'    "trajectory": "确诊->确诊 或 疑似->确诊 或 疑似->疑似",\n'
        f'    "primary_dx_full": "具体明确的主诊断名称（含病因/分期/分级/侧别）",\n'
        f'    "admit_state": "确诊 或 疑似",\n'
        f'    "discharge_state": "确诊 或 疑似",\n'
        f'    "prior_evidence_source": "若admit_state为确诊填写明确既往或门诊客观依据",\n'
        f'    "confirm_exam_id": "若trajectory为疑似->确诊填写第0天09:30之后回报的exam id如E3，否则填null",\n'
        f'    "confirm_basis": "若确诊写明客观依据",\n'
        f'    "secondary_diagnoses": [{{"name": "次要诊断", "source": "pre_existing", "at_admission": true, "exam_id": null, "basis": "明确支撑依据与数值"}}],\n'
        f'    "differentials": [{{"name": "鉴别诊断名", "reason": "为何需鉴别", "status": "clinical_distinction", "exclude_exam_id": null, "exclude_basis": "仅用入院症状体征及第0天11:30前已回报结果写的临床鉴别要点"}}]\n'
        f"  }},\n"
        f'  "exams": [\n'
        f'    {{"id": "E1", "name": "检查名", "kind": "检验/影像/功能/内镜/造影/穿刺/培养/病理", "exam_status": "abnormal_diagnostic / abnormal_secondary / normal_exclusion", "order_day": 0, "order_hm": "09:40", "result_day": 0, "result_hm": "10:30", "pending_at_discharge": false, "finding": "具体定量或解剖所见，禁空壳词", "clinical_response": "临床评估或复查处置"}}\n'
        f"  ],\n"
        f'  "treatments": {{\n'
        f'    "medications": [{{"name": "通用药名", "dose": "剂量", "route": "口服/静滴等", "freq": "qd/bid等", "basis_type": "empiric_admission", "trigger_exam_id": null, "decide_day": 0, "decide_hm": "09:40", "start_day": 0, "start_hm": "10:00", "stop_day": null, "stop_hm": null, "indication": "适应证", "discharge_med": true}}],\n'
        f'    "supportive_actions": [{{"action": "饮食/监测/护理措施", "basis_type": "empiric_admission", "trigger_exam_id": null, "decide_day": 0, "decide_hm": "09:40", "start_day": 0, "start_hm": "10:00", "stop_day": null, "stop_hm": null}}],\n'
        f'    "surgery": null_or_object\n'
        f"  }},\n"
        f'  "daily_states": [\n'
        f'    {{"day": 0, "obs_hm": "09:30", "T": {ad_v["T"]}, "P": {ad_v["P"]}, "R": {ad_v["R"]}, "SBP": {ad_v["SBP"]}, "DBP": {ad_v["DBP"]}, "bedside_symptoms_signs": "截至obs_hm床旁症状体征与监测量化值(吸氧写SpO2%、糖代谢写空腹/餐后血糖、突聋写听阈分贝；与入院查体啰音基线一致，禁剧透后续检查)"}}\n'
        f"  ]\n"
        f"}}\n"
        f"当 treatments.surgery 非 null 时结构必须为：\n"
        f'{{"name": "规范手术名", "do_day": 1, "plan_decide_day": 0, "plan_decide_hm": "14:30", "preop_trigger_exam_id": null, "pre_hm": "09:00", "planned_op_start_hm": "10:00", "planned_op_end_hm": "11:30", "op_start_hm": "10:10", "op_end_hm": "11:20", "post_hm": "14:30", "anesthesia": "全身麻醉/腰硬联合麻醉/局部麻醉", "preop_eval": "心肺凝血评估及手术指征", "intraop_detail": "具体术中所见与操作步骤（如泌尿碎石写明留置双J管与否）及出血量", "has_drain": false, "has_pathology": false, "postop_plan": "具体术后抗凝/镇痛/拔管或复查要求"}}。'
    )


def normalize_script_format(raw_obj, profile):
    """Format-only normalizer: preserves clinical truth/evidence/timestamps with ZERO silent rewriting."""
    script = _v04.normalize_script_format(raw_obj, profile)
    dp = script.get("diagnosis_plan") or {}
    for df in dp.get("differentials") or []:
        if df.get("status") == "clinical_distinction":
            df["exclude_exam_id"] = None
    for m in (script.get("treatments") or {}).get("medications") or []:
        if m.get("discharge_med") is True:
            m["stop_day"] = None
            m["stop_hm"] = None
    return script


def build_admission_snapshot(profile, script):
    return _v04.build_admission_snapshot(profile, script)


def validate_script_contract(script, profile):
    """Strict state-transition, evidence, causality, pediatric, anatomy, and v0.5.0 consistency gate."""
    los = int(profile["los"])
    age = float(profile.get("age") or 0)
    sex = str(profile.get("sex") or "")

    if not _has_duration_token(script.get("chief_complaint")):
        raise ValueError("CONTRACT_CHIEF_COMPLAINT_MISSING_DURATION")
    if len(script.get("hpi") or "") < 40 or len(script.get("general_pe") or "") < 30 or len(script.get("specialty_pe") or "") < 12:
        raise ValueError("CONTRACT_TEXT_TOO_SHORT")

    dp = script["diagnosis_plan"]
    tr = script["treatments"]
    surg = tr.get("surgery")
    exams = script.get("exams") or []
    pdx_full = dp.get("primary_dx_full") or ""

    # Complete sex & pregnancy anatomy check (including exams & differentials!)
    combined_pos_txt = _strip_negated_phrases(
        " ".join([
            pdx_full,
            script.get("chief_complaint") or "",
            script.get("hpi") or "",
            script.get("general_pe") or "",
            script.get("specialty_pe") or "",
            " ".join(s.get("name") or "" for s in dp.get("secondary_diagnoses") or []),
            " ".join(df.get("name") or "" for df in dp.get("differentials") or []),
            " ".join(f"{e.get('name') or ''} {e.get('finding') or ''}" for e in exams),
            (surg or {}).get("name") or "",
        ])
    )
    if sex == "男" and any(w in combined_pos_txt for w in _FEMALE_ONLY_DX_WORDS):
        raise ValueError("CONTRACT_SEX_ANATOMY_MISMATCH:male_with_female_anatomy")
    if sex == "女" and any(w in combined_pos_txt for w in _MALE_ONLY_DX_WORDS):
        raise ValueError("CONTRACT_SEX_ANATOMY_MISMATCH:female_with_male_anatomy")
    if not profile.get("pregnant"):
        preg_raw_txt = " ".join([
            pdx_full,
            script.get("chief_complaint") or "",
            script.get("hpi") or "",
            script.get("general_pe") or "",
            script.get("specialty_pe") or "",
            " ".join(s.get("name") or "" for s in dp.get("secondary_diagnoses") or []),
            (surg or {}).get("name") or "",
        ])
        preg_pos_txt = _strip_negated_phrases(_UTERUS_PREG_SIZE_IDIOM_RE.sub("", preg_raw_txt))
        if any(w in preg_pos_txt for w in _PREG_ONLY_DX_WORDS):
            raise ValueError("CONTRACT_PREGNANCY_MISMATCH")

    # PE vs PE, Motor consistency, Trauma HPI, HR/Pulse consistency
    g_pe = script.get("general_pe") or ""
    s_pe = script.get("specialty_pe") or ""
    s_pe_pos = _strip_negated_phrases(s_pe)
    if ("未闻及干湿" in g_pe or "未闻及明显干湿" in g_pe or "呼吸音清，未闻及啰音" in g_pe) and any(w in s_pe_pos for w in ("湿啰音", "干啰音", "哮鸣音", "湿性啰音")):
        raise ValueError("CONTRACT_PE_LUNG_RALES_CONTRADICTION")
    if ("无压痛" in g_pe and "无反跳痛" in g_pe) and any(w in s_pe_pos for w in ("明显压痛", "反跳痛", "肌紧张")):
        raise ValueError("CONTRACT_PE_ABDOMINAL_CONTRADICTION")
    pe_both = f"{g_pe} {s_pe}"
    if re.search(r"(?:无运动功能障碍|四肢肌力正常)", pe_both) and re.search(r"肌力\s*[0-4ⅠⅡⅢⅣIV]{1,3}\s*[-~—]?\s*[0-4ⅠⅡⅢⅣIV]{0,3}\s*级", pe_both):
        raise ValueError("CONTRACT_PE_MOTOR_CONTRADICTION")
    if re.search(r"无(?:明显)?水肿|未见(?:明显)?水肿|双下肢无水肿", g_pe) and any(w in s_pe_pos for w in ("凹陷性水肿", "双下肢水肿", "下肢水肿", "下肢浮肿")):
        raise ValueError("CONTRACT_PE_EDEMA_CONTRADICTION")
    if ("巴氏征阳性" in _strip_negated_phrases(pe_both) or "病理征阳性" in _strip_negated_phrases(pe_both)) and any(w in pe_both for w in ("无病理征", "病理征未引出", "病理征阴性")):
        raise ValueError("CONTRACT_PE_BABINSKI_CONTRADICTION")
    cc_txt = script.get("chief_complaint") or ""
    hpi_txt = script.get("hpi") or ""
    m_cc_h = re.search(r"(\d+(?:\.\d+)?)\s*(?:小时|h\b)", cc_txt)
    m_hpi_d = re.search(r"(\d+)\s*(?:余?天|日|周|个?月)\s*前", hpi_txt)
    if m_cc_h and m_hpi_d and float(m_cc_h.group(1)) < 24 and int(m_hpi_d.group(1)) >= 2:
        if not any(w in hpi_txt for w in ("加重", "再发", "突发")):
            raise ValueError("CONTRACT_HPI_CC_ONSET_CONFLICT")
    trauma_txt = cc_txt + " " + pdx_full
    if any(w in trauma_txt for w in _TRAUMA_WORDS) and "否认外伤" in hpi_txt:
        raise ValueError("CONTRACT_TRAUMA_HPI_CONTRADICTION")

    # Pediatric weight
    if age < 14.0:
        wkg = script.get("weight_kg")
        if wkg is None or float(wkg) <= 0:
            raise ValueError("CONTRACT_PEDIATRIC_MISSING_WEIGHT")
        wkg = float(wkg)
        if age < 1.0 and not (2.0 <= wkg <= 14.0):
            raise ValueError(f"CONTRACT_PEDIATRIC_IMPLAUSIBLE_WEIGHT:{wkg}")
        elif 1.0 <= age < 4.0 and not (6.5 <= wkg <= 24.0):
            raise ValueError(f"CONTRACT_PEDIATRIC_IMPLAUSIBLE_WEIGHT:{wkg}")
        elif 4.0 <= age < 8.0 and not (11.0 <= wkg <= 38.0):
            raise ValueError(f"CONTRACT_PEDIATRIC_IMPLAUSIBLE_WEIGHT:{wkg}")
        elif 8.0 <= age < 14.0 and not (18.0 <= wkg <= 80.0):
            raise ValueError(f"CONTRACT_PEDIATRIC_IMPLAUSIBLE_WEIGHT:{wkg}")

    # Exams validation
    if len(exams) < 3:
        raise ValueError("CONTRACT_TOO_FEW_EXAMS")
    exam_by_id = {}
    for i_ex, ex in enumerate(exams):
        eid = ex["id"]
        if not ex.get("name"):
            raise ValueError(f"CONTRACT_EMPTY_EXAM_NAME:{eid}")
        ex_st = ex.get("exam_status")
        allowed_ex_st = ("abnormal_diagnostic", "abnormal_secondary", "normal_exclusion")
        if ex_st not in allowed_ex_st:
            raise ScriptValidationError(
                category="contract_error", code="CONTRACT_INVALID_EXAM_STATUS",
                field_path=f"exams[{i_ex}].exam_status", actual_value=ex_st,
                allowed_values=allowed_ex_st, detail=eid,
            )
        if ex["order_day"] is None or ex["result_day"] is None:
            raise ValueError(f"CONTRACT_EXAM_MISSING_DAY:{eid}")
        od, rd = int(ex["order_day"]), int(ex["result_day"])
        ohm, rhm = ex.get("order_hm"), ex.get("result_hm")
        if not ohm or not rhm:
            raise ValueError(f"CONTRACT_EXAM_INVALID_HM:{eid}")
        if od < 0 or od > los:
            raise ValueError(f"CONTRACT_EXAM_ORDER_DAY_OUT_OF_RANGE:{eid}")
        if _ts(rd, rhm) < _ts(od, ohm):
            raise ValueError(f"CONTRACT_EXAM_RESULT_BEFORE_ORDER:{eid}")
        if not ex.get("pending_at_discharge") and rd > los:
            raise ValueError(f"CONTRACT_EXAM_AFTER_DISCHARGE_WITHOUT_PENDING:{eid}")
        if ex.get("pending_at_discharge") and rd <= los and "待" not in (ex.get("finding") or ""):
            raise ValueError(f"CONTRACT_PENDING_EXAM_HAS_EARLY_FINAL:{eid}")
        fd = ex.get("finding") or ""
        if not fd or (_EMPTY_FINDING_RE.match(fd) and not ex.get("pending_at_discharge")):
            raise ValueError(f"CONTRACT_EMPTY_EXAM_FINDING:{eid}")
        if ex["name"].strip() in ("血压监测", "血压测量", "床旁血压", "体温监测", "生命体征监测"):
            raise ValueError(f"CONTRACT_INPATIENT_EXAM_DUPLICATES_HPI_OR_ADMIT_BP:vital_in_exams:{eid}:{ex['name']}")
        if not ex.get("pending_at_discharge") and _ts(rd, rhm) > (0, "09:30"):
            fd_no_ref_v = _REF_RANGE_PAREN_RE.sub("", fd)
            hpi_compact = re.sub(r"\s+", "", hpi_txt)
            for m_du in re.finditer(r"\d+\.\d+\s*(?:mmol/L|μmol/L|umol/L|g/g|mg/g|ng/mL|pg/mL|mg/L|g/L|U/L|%)", fd_no_ref_v):
                if re.sub(r"\s+", "", m_du.group(0)) in hpi_compact:
                    raise ValueError(f"CONTRACT_INPATIENT_EXAM_DUPLICATES_HPI_OR_ADMIT_BP:verbatim_hpi_num:{eid}")
        if ex["exam_status"] in ("abnormal_diagnostic", "abnormal_secondary") and not ex.get("pending_at_discharge"):
            fd_no_ref = _REF_RANGE_PAREN_RE.sub("", fd)
            pos_fd = _strip_negated_phrases(fd_no_ref)
            if _NORMAL_CONCLUSION_RE.search(fd_no_ref) and not (
                _EXPLICIT_ABNORMAL_CUE_RE.search(pos_fd) or _V06_EXTRA_ABNORMAL_CUE_RE.search(pos_fd)
            ):
                raise ScriptValidationError(
                    category="contract_error", code="CONTRACT_EXAM_STATUS_FINDING_CONTRADICTION",
                    field_path=f"exams[{i_ex}].exam_status", actual_value=ex["exam_status"],
                    allowed_values=("normal_exclusion",), detail=f"{eid}:finding_indicates_normal",
                )
        if (ex["kind"] == "培养" or "培养" in ex["name"]) and not ex.get("pending_at_discharge") and rd - od < 1:
            raise ValueError(f"CONTRACT_CULTURE_RESULT_TOO_EARLY:{eid}")
        if not profile["surgical"] and _NONSURG_INVASIVE_EXAM_RE.search(ex["name"]) and not _NONINVASIVE_IMAGING_EXEMPT_RE.search(ex["name"]):
            raise ValueError(f"CONTRACT_NONSURG_INVASIVE_EXAM_WITHOUT_OP_NOTE:{eid}:{ex['name']}")
        if any(w in ex["name"] for w in ("24小时动态", "24h动态", "Holter")) and not ex.get("pending_at_discharge"):
            if (_to_mins(rd, rhm) - _to_mins(od, ohm)) < 1440:
                raise ValueError(f"CONTRACT_24H_MONITOR_TOO_SHORT:{eid}")
        if _exam_features(ex).get("plain_ecg") and not ex.get("pending_at_discharge"):
            fd_ecg = _strip_negated_phrases(fd)
            if "窦性" in fd_ecg and any(w in fd_ecg for w in ("心房颤动", "房颤")) and not any(w in fd_ecg for w in ("阵发", "转为", "交替")):
                raise ValueError(f"CONTRACT_ECG_SINUS_AFIB_CONTRADICTION:{eid}")
        exam_by_id[eid] = ex

    # Surgery contract
    if bool(profile["surgical"]) != bool(surg is not None):
        raise ValueError("CONTRACT_SURGERY_PROFILE_MISMATCH")
    if surg is not None:
        if surg.get("do_day") is None or surg.get("plan_decide_day") is None:
            raise ValueError("CONTRACT_SURGERY_TIMELINE_INVALID")
        sd, pdd = int(surg["do_day"]), int(surg["plan_decide_day"])
        for tk in ("plan_decide_hm", "pre_hm", "planned_op_start_hm", "planned_op_end_hm", "op_start_hm", "op_end_hm", "post_hm"):
            if not surg.get(tk):
                raise ValueError(f"CONTRACT_SURGERY_INVALID_HM:{tk}")
        if not (1 <= sd <= los - 1):
            raise ValueError(f"CONTRACT_SURGERY_DAY_OUT_OF_RANGE:{sd}")
        if not (_ts(pdd, surg["plan_decide_hm"]) <= _ts(sd, surg["pre_hm"]) < _ts(sd, surg["planned_op_start_hm"]) < _ts(sd, surg["planned_op_end_hm"])):
            raise ValueError("CONTRACT_SURGERY_PLANNED_TIMESTAMP_ORDER_INVALID")
        if not (_ts(sd, surg["pre_hm"]) < _ts(sd, surg["op_start_hm"]) < _ts(sd, surg["op_end_hm"]) <= _ts(sd, surg["post_hm"])):
            raise ValueError("CONTRACT_SURGERY_ACTUAL_TIMESTAMP_ORDER_INVALID")
        if any(w in (surg.get("name") or "") for w in ("输尿管镜", "输尿管软镜", "经尿道", "冠脉造影", "支架")) and surg.get("has_drain"):
            raise ValueError("CONTRACT_IMPLAUSIBLE_DRAIN_FOR_ENDOLUMINAL")
        if surg.get("preop_trigger_exam_id"):
            pte = exam_by_id.get(surg["preop_trigger_exam_id"])
            if not pte or pte.get("pending_at_discharge"):
                raise ValueError("CONTRACT_SURGERY_MISSING_TRIGGER_EXAM")
            if _ts(pte["result_day"], pte["result_hm"]) > _ts(pdd, surg["plan_decide_hm"]):
                raise ValueError("CONTRACT_SURGERY_BEFORE_TRIGGER_EXAM")
        if any(w in (surg.get("name") or "") for w in ("支架", "介入", "PCI")):
            for ex in exams:
                if "造影" in ex["name"] and not ex.get("pending_at_discharge") and int(ex["result_day"]) == sd:
                    if _ts(ex["result_day"], ex["result_hm"]) > _ts(sd, surg["op_end_hm"]):
                        raise ValueError(f"CONTRACT_ANGIO_AFTER_INTERVENTION:{ex['id']}")
        if surg.get("has_pathology"):
            path_exams = [e for e in exams if _exam_features(e)["pathology"]]
            if not path_exams:
                raise ValueError("CONTRACT_MISSING_PATHOLOGY_EXAM")
            if not any(_ts(pe["order_day"], pe["order_hm"]) >= _ts(sd, surg["op_end_hm"]) for pe in path_exams):
                raise ValueError("CONTRACT_PATHOLOGY_BEFORE_SURGERY")
        if not surg.get("name") or not surg.get("preop_eval") or not surg.get("intraop_detail"):
            raise ValueError("CONTRACT_SURGERY_MISSING_DETAIL")

    # Diagnosis state-transition contract
    traj = dp.get("trajectory") or ""
    allowed_trajs = ("确诊->确诊", "疑似->确诊", "疑似->疑似")
    if traj not in allowed_trajs:
        raise ScriptValidationError(
            category="contract_error", code="CONTRACT_INVALID_DX_TRAJECTORY",
            field_path="diagnosis_plan.trajectory", actual_value=traj, allowed_values=allowed_trajs,
        )
    if not pdx_full:
        raise ValueError("CONTRACT_EMPTY_PRIMARY_DX")
    if traj == "确诊->确诊":
        if dp.get("admit_state") != "确诊" or dp.get("discharge_state") != "确诊":
            raise ValueError("CONTRACT_TRAJECTORY_STATE_MISMATCH:确诊->确诊")
        has_prior = len(dp.get("prior_evidence_source") or "") >= 4 or len(dp.get("confirm_basis") or "") >= 4
        has_d0_exam = any((not e.get("pending_at_discharge")) and _ts(e["result_day"], e["result_hm"]) <= (0, "09:30") and e["exam_status"] == "abnormal_diagnostic" for e in exams)
        if not (has_prior or has_d0_exam):
            raise ValueError("CONTRACT_ADMIT_CONFIRMED_MISSING_EVIDENCE")
    elif traj == "疑似->确诊":
        if dp.get("admit_state") != "疑似" or dp.get("discharge_state") != "确诊":
            raise ValueError("CONTRACT_TRAJECTORY_STATE_MISMATCH:疑似->确诊")
        ceid = dp.get("confirm_exam_id")
        if not ceid or ceid not in exam_by_id:
            raise ValueError("CONTRACT_SUSPECTED_MISSING_CONFIRM_EXAM")
        cev = exam_by_id[ceid]
        if cev.get("pending_at_discharge") or _ts(cev["result_day"], cev["result_hm"]) <= (0, "09:30"):
            raise ValueError(f"CONTRACT_CONFIRM_EXAM_NOT_INPATIENT:{ceid}")
        if cev.get("exam_status") != "abnormal_diagnostic":
            raise ValueError(f"CONTRACT_CONFIRM_EXAM_NOT_DIAGNOSTIC:{ceid}:{cev.get('exam_status')}")
        if len((dp.get("confirm_basis") or "").strip()) < 4:
            raise ValueError(f"CONTRACT_CONFIRM_BASIS_TOO_SHORT:{ceid}")
        cev_pos_fd = _strip_negated_phrases(_REF_RANGE_PAREN_RE.sub("", cev.get("finding") or ""))
        if not (_finding_looks_abnormal(cev.get("finding")) or _V06_EXTRA_ABNORMAL_CUE_RE.search(cev_pos_fd)):
            raise ValueError(f"CONTRACT_CONFIRM_FINDING_NOT_ABNORMAL:{ceid}")
        ok_mod, mod_reason = check_exam_dx_compatibility(cev, pdx_full, role="confirm", claim_basis=dp.get("confirm_basis") or "")
        if not ok_mod:
            raise ValueError(f"CONTRACT_CONFIRM_EXAM_INCOMPATIBLE_MODALITY:{mod_reason}")
        if surg is not None:
            sd = int(surg["do_day"])
            surg_cut = _ts(sd, surg["op_start_hm"])
            if not _exam_features(cev)["pathology"] and _ts(cev["result_day"], cev["result_hm"]) >= surg_cut:
                has_earlier_preop_dx = any(
                    e["id"] != ceid
                    and not e.get("pending_at_discharge")
                    and e["exam_status"] == "abnormal_diagnostic"
                    and _ts(e["result_day"], e["result_hm"]) < surg_cut
                    and check_exam_dx_compatibility(e, pdx_full, role="confirm")[0]
                    for e in exams
                )
                if not has_earlier_preop_dx:
                    raise ValueError(f"CONTRACT_CONFIRM_EXAM_AFTER_SURGERY:{ceid}")
    else:  # 疑似->疑似
        if dp.get("admit_state") != "疑似" or dp.get("discharge_state") != "疑似":
            raise ValueError("CONTRACT_TRAJECTORY_STATE_MISMATCH:疑似->疑似")
        ceid = dp.get("confirm_exam_id")
        if ceid is not None and not exam_by_id.get(ceid, {}).get("pending_at_discharge"):
            raise ValueError("CONTRACT_UNCONFIRMED_DISCHARGE_HAS_CONFIRM_EXAM")

    # Secondary diagnoses 3-source contract
    for i_sdx, sdx in enumerate(dp.get("secondary_diagnoses") or []):
        sname = sdx.get("name") or ""
        if not sname or sname == pdx_full:
            raise ValueError("CONTRACT_INVALID_SECONDARY_NAME")
        src = sdx.get("source") or ""
        allowed_srcs = ("pre_existing", "admit_finding", "inpatient_new")
        if src not in allowed_srcs:
            if sdx.get("at_admission") is False:
                src = "inpatient_new"
            else:
                raise ScriptValidationError(
                    category="contract_error", code="CONTRACT_SECONDARY_MISSING_SOURCE",
                    field_path=f"diagnosis_plan.secondary_diagnoses[{i_sdx}].source",
                    actual_value=src, allowed_values=allowed_srcs, detail=sname,
                )
        seid = sdx.get("exam_id")
        basis = sdx.get("basis") or ""
        if src in ("pre_existing", "admit_finding"):
            if sdx.get("at_admission") is False:
                raise ValueError(f"CONTRACT_SECONDARY_AT_ADMISSION_MISMATCH:{sname}")
            if len(basis.strip()) < 4:
                raise ValueError(f"CONTRACT_SECONDARY_EMPTY_BASIS:{sname}")
            if seid:
                se = exam_by_id.get(seid)
                if not se or se.get("pending_at_discharge"):
                    raise ValueError(f"CONTRACT_SECONDARY_MISSING_EXAM:{seid}")
                if _ts(se["result_day"], se["result_hm"]) > (0, "09:30") and src == "admit_finding":
                    raise ValueError(f"CONTRACT_ADMIT_SECONDARY_USES_LATER_EXAM:{seid}")
                ok_sec, r_sec = check_exam_dx_compatibility(se, sname, role="inpatient_secondary", claim_basis=basis)
                if not ok_sec:
                    raise ValueError(f"CONTRACT_SECONDARY_EXAM_INCOMPATIBLE:{r_sec}")
        else:
            if not seid or seid not in exam_by_id:
                raise ValueError(f"CONTRACT_INPATIENT_SECONDARY_MISSING_EXAM:{sname}")
            se = exam_by_id[seid]
            if se.get("pending_at_discharge"):
                raise ValueError(f"CONTRACT_INPATIENT_SECONDARY_PENDING_EXAM:{seid}")
            if _ts(se["result_day"], se["result_hm"]) <= (0, "09:30"):
                raise ValueError(f"CONTRACT_INPATIENT_SECONDARY_NOT_POST_ADMIT:{seid}")
            if len(basis.strip()) < 4:
                raise ValueError(f"CONTRACT_SECONDARY_EMPTY_BASIS:{sname}")
            ok_sec, r_sec = check_exam_dx_compatibility(se, sname, role="inpatient_secondary", claim_basis=basis)
            if not ok_sec:
                raise ValueError(f"CONTRACT_SECONDARY_EXAM_INCOMPATIBLE:{r_sec}")

    # Differentials 3-status contract (with clinical_distinction)
    allowed_diff_st = ("excluded_inpatient", "clinical_distinction", "unexcluded_at_discharge")
    for i_df, df in enumerate(dp.get("differentials") or []):
        dname = df.get("name") or ""
        st = df.get("status") or ""
        if st not in allowed_diff_st:
            raise ScriptValidationError(
                category="contract_error", code="CONTRACT_DIFF_INVALID_STATUS",
                field_path=f"diagnosis_plan.differentials[{i_df}].status",
                actual_value=st, allowed_values=allowed_diff_st, detail=dname,
            )
        if st == "excluded_inpatient":
            exid = df.get("exclude_exam_id")
            if not exid or exid not in exam_by_id:
                raise ValueError(f"CONTRACT_DIFF_MISSING_EXCLUDE_EXAM:{dname}")
            exv = exam_by_id[exid]
            if exv.get("pending_at_discharge") or _ts(exv["result_day"], exv["result_hm"]) <= (0, "09:30"):
                raise ValueError(f"CONTRACT_DIFF_EXCLUDE_EXAM_NOT_INPATIENT:{exid}")
            if len((df.get("exclude_basis") or "").strip()) < 4:
                raise ValueError(f"CONTRACT_DIFF_EMPTY_EXCLUDE_BASIS:{dname}")
            ok_exc, r_exc = check_exam_dx_compatibility(exv, dname, role="exclude", claim_basis=df.get("exclude_basis") or "")
            if not ok_exc:
                raise ValueError(f"CONTRACT_DIFF_EXCLUDE_INCOMPATIBLE_MODALITY:{r_exc}")
        elif st == "clinical_distinction":
            if df.get("exclude_exam_id"):
                exid = df["exclude_exam_id"]
                if exid not in exam_by_id:
                    raise ValueError(f"CONTRACT_DIFF_MISSING_EXCLUDE_EXAM:{dname}")
            ex_basis = (df.get("exclude_basis") or "").strip()
            if len(ex_basis) < 4:
                raise ValueError(f"CONTRACT_DIFF_EMPTY_EXCLUDE_BASIS:{dname}")
            fp_spec = {"day": 0, "time": "11:30", "role": "FP"}
            cd_hits, cd_snips = _structured_future_exam_details(fp_spec, ex_basis, script, profile=profile)
            if cd_hits:
                snip0 = cd_snips[0][:36] if cd_snips else ""
                raise ValueError(f"CONTRACT_CLINICAL_DISTINCTION_CITES_UNREPORTED_EXAM:{dname}:{cd_hits[0]}:违规原句='{snip0}'")
            basis_pos = re.sub(r"(?:尚待|待查|待完善|拟行|计划行|未行|未做|未完善|暂无|尚缺)[^，,。；;]{0,18}", "", ex_basis)
            for mod_lbl, toks in _DIFF_MODALITY_CITE_TOKENS:
                if any(tk in basis_pos for tk in toks) and re.search(r"未见|阴性|正常|无异常|升高|未升高|示|提示|支持|可见", basis_pos):
                    has_pre1130 = any(
                        (not e.get("pending_at_discharge"))
                        and _ts(e["result_day"], e["result_hm"]) <= (0, "11:30")
                        and any(tk in f"{e['name']} {e.get('finding') or ''}" for tk in toks)
                        for e in exams
                    )
                    if not has_pre1130:
                        raise ValueError(f"CONTRACT_CLINICAL_DISTINCTION_CITES_UNREPORTED_EXAM:{dname}:{mod_lbl}")

    # Medications tri-timestamp causality & zero duplicate course collisions
    valid_basis_types = ("empiric_admission", "symptom_or_exam_trigger", "postop_routine", "chronic_continuation", "bedside_status")
    seen_med_keys = set()
    for i_m, m in enumerate(tr.get("medications") or []):
        mname = m.get("name") or ""
        if not mname or not m.get("route"):
            raise ValueError(f"CONTRACT_MED_MISSING_FIELD:{mname}")
        norm_med_key = (re.sub(r"（[^）]*）|\([^\)]*\)|\s+", "", mname).lower(), str(m.get("route") or "").strip())
        if norm_med_key in seen_med_keys:
            raise ValueError(f"CONTRACT_DUPLICATE_MED_ENTRY:{mname}")
        seen_med_keys.add(norm_med_key)
        if m.get("basis_type") not in valid_basis_types:
            raise ScriptValidationError(
                category="contract_error", code="CONTRACT_MED_INVALID_BASIS_TYPE",
                field_path=f"treatments.medications[{i_m}].basis_type",
                actual_value=m.get("basis_type"), allowed_values=valid_basis_types, detail=mname,
            )
        if m.get("decide_day") is None or m.get("start_day") is None or not m.get("decide_hm") or not m.get("start_hm"):
            raise ValueError(f"CONTRACT_MED_MISSING_TIMESTAMPS:{mname}")
        dd, sd = int(m["decide_day"]), int(m["start_day"])
        if not (0 <= dd <= los and 0 <= sd <= los):
            raise ValueError(f"CONTRACT_MED_DAY_OUT_OF_RANGE:{mname}")
        dts, sts = _ts(dd, m["decide_hm"]), _ts(sd, m["start_hm"])
        if dts > sts:
            raise ValueError(f"CONTRACT_MED_CAUSALITY_VIOLATION:start_before_decide:{mname}")
        if m.get("stop_day") is not None:
            spd = int(m["stop_day"])
            sphm = m.get("stop_hm") or "23:59"
            if not (0 <= spd <= los):
                raise ValueError(f"CONTRACT_MED_STOP_OUT_OF_RANGE:{mname}")
            if sts > _ts(spd, sphm):
                raise ValueError(f"CONTRACT_MED_CAUSALITY_VIOLATION:stop_before_start:{mname}")
        teid = m.get("trigger_exam_id")
        if m["basis_type"] == "symptom_or_exam_trigger":
            if not teid or teid not in exam_by_id:
                raise ValueError(f"CONTRACT_MED_TRIGGER_EXAM_MISSING:{mname}")
            tex = exam_by_id[teid]
            if tex.get("pending_at_discharge") or _ts(tex["result_day"], tex["result_hm"]) > dts:
                raise ValueError(f"CONTRACT_MED_CAUSALITY_VIOLATION:{mname}:trigger={teid}")
        elif teid:
            tex = exam_by_id.get(teid)
            if not tex or tex.get("pending_at_discharge") or _ts(tex["result_day"], tex["result_hm"]) > dts:
                raise ValueError(f"CONTRACT_MED_CAUSALITY_VIOLATION:{mname}:trigger={teid}")
        ind_txt = f"{m.get('indication') or ''} {mname}"
        if not teid and any(w in ind_txt for w in ("低钾", "高钾", "低钠", "低钙", "输注红细胞", "输血小板", "贫血输血")):
            matching_future = [
                e for e in exams
                if any(k in e["name"] for k in ("电解质", "钾", "钠", "钙", "血常规"))
                and (e.get("pending_at_discharge") or _ts(e["result_day"], e["result_hm"]) > dts)
            ]
            has_prior_lab = any(
                any(k in e["name"] for k in ("电解质", "钾", "钠", "钙", "血常规"))
                and not e.get("pending_at_discharge") and _ts(e["result_day"], e["result_hm"]) <= dts
                for e in exams
            )
            if matching_future and not has_prior_lab and m["basis_type"] != "chronic_continuation":
                raise ValueError(f"CONTRACT_MED_CAUSALITY_VIOLATION:premature_lab_therapy:{mname}")
        if m.get("discharge_med") and (
            (any(w in m["route"] for w in _PAREN_IV_WORDS) or any(c in mname for c in _STRICT_CHEMO_NAMES))
            and "胰岛素" not in mname
        ):
            raise ValueError(f"CONTRACT_IV_OR_CHEMO_DISCHARGE_MED:{mname}")

    # Supportive actions tri-timestamp causality
    sup_actions = tr.get("supportive_actions") or []
    if not sup_actions:
        raise ValueError("CONTRACT_SUPPORTIVE_NO_TIMESTAMPS")
    for i_sa, sa in enumerate(sup_actions):
        act = sa.get("action") or ""
        if not act:
            raise ValueError("CONTRACT_EMPTY_SUPPORTIVE_ACTION")
        if sa.get("basis_type") not in valid_basis_types:
            raise ScriptValidationError(
                category="contract_error", code="CONTRACT_SUPPORTIVE_INVALID_BASIS_TYPE",
                field_path=f"treatments.supportive_actions[{i_sa}].basis_type",
                actual_value=sa.get("basis_type"), allowed_values=valid_basis_types, detail=act,
            )
        if sa.get("decide_day") is None or sa.get("start_day") is None or not sa.get("decide_hm") or not sa.get("start_hm"):
            raise ValueError("CONTRACT_SUPPORTIVE_NO_TIMESTAMPS")
        dd, sd = int(sa["decide_day"]), int(sa["start_day"])
        dts, sts = _ts(dd, sa["decide_hm"]), _ts(sd, sa["start_hm"])
        if not (0 <= dd <= los and 0 <= sd <= los) or dts > sts:
            raise ValueError(f"CONTRACT_SUPPORTIVE_CAUSALITY_VIOLATION:{act}")
        if sa.get("stop_day") is not None:
            spd = int(sa["stop_day"])
            sphm = sa.get("stop_hm") or "23:59"
            if not (0 <= spd <= los) or sts > _ts(spd, sphm):
                raise ValueError(f"CONTRACT_SUPPORTIVE_CAUSALITY_VIOLATION:{act}")
        if sa.get("trigger_exam_id"):
            tex = exam_by_id.get(sa["trigger_exam_id"])
            if not tex or tex.get("pending_at_discharge") or _ts(tex["result_day"], tex["result_hm"]) > dts:
                raise ValueError(f"CONTRACT_SUPPORTIVE_CAUSALITY_VIOLATION:{act}")
        elif sa["basis_type"] == "symptom_or_exam_trigger":
            raise ValueError(f"CONTRACT_SUPPORTIVE_MISSING_TRIGGER_EXAM:{act}")

    # Daily states completeness, bedside preop/febrile guards & future-exam leak check
    daily = script.get("daily_states") or []
    days_present = set()
    seen_daily_ts = set()
    surg_end_ts = _ts(int(surg["do_day"]), surg["op_end_hm"]) if surg else None
    for row in daily:
        d = int(row["day"])
        if d < 0 or d > los:
            raise ValueError(f"CONTRACT_DAILY_DAY_OUT_OF_RANGE:{d}")
        if not row.get("obs_hm"):
            raise ValueError(f"CONTRACT_DAILY_MISSING_OBS_HM:{d}")
        ts_key = (d, row["obs_hm"])
        if ts_key in seen_daily_ts:
            raise ValueError(f"CONTRACT_DUPLICATE_DAILY_TS:d{d}_{row['obs_hm']}")
        seen_daily_ts.add(ts_key)
        days_present.add(d)
        for vk in ("T", "P", "R", "SBP", "DBP"):
            if row.get(vk) is None:
                raise ValueError(f"CONTRACT_DAILY_MISSING_VITAL:{d}:{vk}")
        if row["SBP"] - row["DBP"] < 15:
            raise ValueError(f"CONTRACT_DAILY_IMPLAUSIBLE_PULSE_PRESSURE:{d}")
        bed = row.get("bedside_symptoms_signs") or ""
        if not bed:
            raise ValueError(f"CONTRACT_DAILY_EMPTY_BEDSIDE:{d}")
        if age < 2.0 and row["SBP"] >= 115 and row["P"] <= 92 and row["R"] <= 22:
            raise ValueError("CONTRACT_PEDIATRIC_ADULT_VITAL_MISMATCH")
        if float(row["T"]) >= 37.5 and _FEBRILE_CLAIM_NORMAL_RE.search(_strip_negated_phrases(bed) + " " + bed):
            if _FEBRILE_CLAIM_NORMAL_RE.search(bed):
                raise ValueError(f"CONTRACT_FEBRILE_BEDSIDE_CONTRADICTION:d{d}:T={row['T']}")
        bed_no_past_scar = _strip_negated_phrases(
            re.sub(r"切口未形成|尚未形成切口|未见切口", "", _PAST_SCAR_RE.sub("", bed))
        )
        if (surg is None or ts_key < surg_end_ts) and (_NONSURG_CUR_POSTOP_RE.search(bed_no_past_scar) or _PREOP_POST_LEAK_RE.search(bed_no_past_scar)):
            raise ValueError(f"CONTRACT_PREOP_BEDSIDE_CONTAMINATION:d{d}_{row['obs_hm']}")
        fake_spec = {"day": d, "time": row["obs_hm"], "role": "DAILY"}
        leaks, leak_snips = _structured_future_exam_details(fake_spec, bed, script, profile=profile)
        if leaks:
            snip0 = leak_snips[0][:36] if leak_snips else ""
            raise ValueError(f"CONTRACT_BEDSIDE_LEAKS_FUTURE_EXAM:d{d}:{','.join(leaks)}:违规原句='{snip0}'")

    for d in range(los + 1):
        if d not in days_present:
            raise ValueError(f"CONTRACT_MISSING_DAILY_STATE:{d}")
    if not any(int(r["day"]) == 0 and _ts(0, r["obs_hm"]) <= (0, "09:30") for r in daily):
        raise ValueError("CONTRACT_ADMIT_BEDSIDE_AFTER_HR")
    if not any(int(r["day"]) == los and _ts(los, r["obs_hm"]) <= (los, "10:00") for r in daily):
        raise ValueError("CONTRACT_DISCHARGE_BEDSIDE_AFTER_DS")

    # Pre-admission PE future-exam leak guard & lung rales baseline consistency
    hr_spec = {"day": 0, "time": "09:30", "role": "HR"}
    pe_leaks, _ = _structured_future_exam_details(hr_spec, f"{g_pe}\n{s_pe}", script, profile=profile)
    if pe_leaks:
        raise ValueError(f"CONTRACT_PE_LEAKS_FUTURE_EXAM:{','.join(pe_leaks)}")

    admit_no_rales = bool(re.search(r"未闻及(?:明显)?(?:干湿性|干湿)?啰音|无(?:明显)?(?:干湿性|干湿)?啰音", f"{g_pe} {s_pe}"))
    saw_positive_rales = any(w in _strip_negated_phrases(s_pe) for w in ("湿啰音", "干啰音", "哮鸣音", "湿性啰音"))
    for row in sorted(daily, key=lambda x: (int(x["day"]), x["obs_hm"])):
        b_txt = row.get("bedside_symptoms_signs") or ""
        if re.search(r"啰音(?:较前)?(?:减少|减轻|消退|消失|好转)|未再闻及啰音", b_txt):
            if admit_no_rales and not saw_positive_rales:
                raise ValueError(f"CONTRACT_RALES_TRAJECTORY_WITHOUT_BASELINE:d{row['day']}")
        if any(w in _strip_negated_phrases(b_txt) for w in ("湿啰音", "干啰音", "哮鸣音", "湿性啰音")):
            saw_positive_rales = True

    # Demographic template bleed guard in structured script histories
    pf_hist = script.get("personal_family_history") or ""
    all_hist_txt = f"{pf_hist}\n{script.get('past_history') or ''}\n{hpi_txt}"
    if age < 14.0 and re.search(r"吸烟|饮酒|抽烟|喝酒|已婚|未婚|育有|配偶|婚育史", all_hist_txt):
        raise ValueError("CONTRACT_DEMOGRAPHIC_TEMPLATE_BLEED:pediatric_adult_history")
    if sex == "男" and re.search(r"孕产史|月经史|末次月经|经期规律|G\d+P\d+", all_hist_txt):
        raise ValueError("CONTRACT_DEMOGRAPHIC_TEMPLATE_BLEED:male_obgyn_history")
    if sex == "女" and age >= 56.0 and not profile.get("pregnant") and re.search(r"育龄女性|育龄期女性", all_hist_txt):
        raise ValueError("CONTRACT_DEMOGRAPHIC_TEMPLATE_BLEED:postmenopausal_fertile_label")

    # Day-0 general_pe heart rate vs snapshot P consistency
    snap_tmp = build_admission_snapshot(profile, script)
    m_hr = re.search(r"心率\s*(\d{2,3})\s*次/分", g_pe)
    sec_names_txt = " ".join(s.get("name") or "" for s in dp.get("secondary_diagnoses") or [])
    if m_hr and snap_tmp.get("P") is not None:
        if abs(int(m_hr.group(1)) - int(snap_tmp["P"])) > 2 and not any(w in (g_pe + s_pe + pdx_full + sec_names_txt) for w in ("房颤", "心房颤动", "脉短绌")):
            raise ValueError(f"CONTRACT_PE_HR_PULSE_MISMATCH:HR={m_hr.group(1)}_vs_P={snap_tmp['P']}")

    script["daily_states"] = sorted(daily, key=lambda x: (int(x["day"]), x["obs_hm"]))
    script["exams"] = sorted(exams, key=lambda x: (int(x["order_day"]), x["order_hm"], int(x["result_day"]), x["result_hm"], x["id"]))
    script["admission_snapshot"] = build_admission_snapshot(profile, script)
    return True


def validate_and_normalize_script(raw_obj, profile):
    script = normalize_script_format(raw_obj, profile)
    validate_script_contract(script, profile)
    return script


def audit_script_plausibility(script, profile):
    """Run v0.4.5 plausibility checks plus v0.5.0 pharmacology, histology, neuro & surgical urgency rules."""
    _v04.audit_script_plausibility(script, profile)

    dp = script["diagnosis_plan"]
    tr = script["treatments"]
    meds = tr.get("medications") or []
    surg = tr.get("surgery")
    exams = script.get("exams") or []
    pdx_full = dp.get("primary_dx_full") or ""
    sec_names = " ".join(s.get("name") or "" for s in dp.get("secondary_diagnoses") or [])
    all_dx = f"{pdx_full} {sec_names}"
    hpi = script.get("hpi") or ""
    cc = script.get("chief_complaint") or ""
    spe = script.get("specialty_pe") or ""

    # 1. Hemostatics never indicated for DVT/thrombosis prophylaxis
    for m in meds:
        mname = m.get("name") or ""
        ind = m.get("indication") or ""
        if any(h in mname for h in _HEMOSTATIC_DRUGS) and any(w in (ind + mname) for w in ("血栓", "DVT", "深静脉", "抗凝", "预防栓塞")):
            raise ValueError(f"PLAUSIBILITY_HEMOSTATIC_FOR_THROMBOSIS:{mname}")

    # 2. Pregnancy >=20w systemic NSAID ban & unindicated diazepam ban
    if profile.get("pregnant") and (profile.get("gest_weeks") or 38) >= 20:
        for m in meds:
            mname = m.get("name") or ""
            if any(ns in mname for ns in _PREG_NSAID_BAN) and (m.get("route") or "") != "外用":
                raise ValueError(f"PLAUSIBILITY_PREGNANCY_CONTRAINDICATED_NSAID:{mname}")
            if "地西泮" in mname and not any(w in all_dx for w in ("子痫", "癫痫")):
                raise ValueError("PLAUSIBILITY_PREGNANCY_UNINDICATED_DIAZEPAM")

    # 3. Mild acute pancreatitis: no systemic steroids, no prophylactic antibiotics without infection
    if "胰腺炎" in pdx_full and "重症" not in pdx_full:
        has_inf_dx = any(w in all_dx for w in ("胆管炎", "胆囊炎", "肺炎", "腹膜炎", "败血症", "脓毒", "尿路感染", "感染"))
        if not has_inf_dx:
            for m in meds:
                mname = m.get("name") or ""
                if any(st in mname for st in _STEROID_DRUGS):
                    raise ValueError(f"PLAUSIBILITY_MILD_PANCREATITIS_NO_STEROID:{mname}")
                if "预防" in (m.get("indication") or "") and any(k in mname for k in ("头孢", "左氧", "莫西", "美罗培南", "亚胺培南", "阿莫西林", "甲硝唑", "奥硝唑")):
                    raise ValueError(f"PLAUSIBILITY_MILD_PANCREATITIS_NO_PROPHYLACTIC_ABX:{mname}")

    # 4. Appendicitis with peritonitis: timely do_day==1 and anaerobic coverage
    if "阑尾炎" in pdx_full and any(w in pdx_full for w in ("腹膜炎", "穿孔", "坏疽")) and surg is not None:
        if int(surg["do_day"]) > 1:
            raise ValueError(f"PLAUSIBILITY_APPENDICITIS_PERITONITIS_DELAYED_SURGERY:do_day={surg['do_day']}")
        med_str = " ".join(m.get("name") or "" for m in meds)
        if not any(ab in med_str for ab in _ANAEROBIC_OR_BROAD_ABX):
            raise ValueError("PLAUSIBILITY_PERITONITIS_MISSING_ANAEROBIC_COVERAGE")

    # 5. Histological diagnoses require pathology exam (unless prior histology documented in admit_state=确诊)
    if dp.get("discharge_state") == "确诊" and any(w in pdx_full for w in _HISTOLOGY_DX_WORDS):
        has_path = any(_exam_features(e)["pathology"] and not e.get("pending_at_discharge") for e in exams)
        prior_hist = dp.get("admit_state") == "确诊" and any(w in (dp.get("prior_evidence_source") or "") for w in ("病理", "活检", "术后", "组织学"))
        if not (has_path or prior_hist):
            raise ValueError(f"PLAUSIBILITY_HISTOLOGY_DX_WITHOUT_PATHOLOGY:{pdx_full}")

    # 6. Ankylosing spondylitis requires sacroiliac joint imaging if confirmed inpatient
    if dp.get("discharge_state") == "确诊" and any(w in pdx_full for w in ("强直性脊柱炎", "脊椎关节强硬")):
        has_si = any("骶髂" in f"{e.get('name') or ''} {e.get('finding') or ''}" and not e.get("pending_at_discharge") for e in exams)
        prior_si = dp.get("admit_state") == "确诊" and any(w in (dp.get("prior_evidence_source") or "") for w in ("骶髂", "强直性脊柱炎", "影像"))
        if not (has_si or prior_si):
            raise ValueError("PLAUSIBILITY_AS_CONFIRM_WITHOUT_SACROILIAC_IMAGING")

    # 7. Stroke contralateral localization & acute-vs-recovery stage check
    if any(w in pdx_full for w in ("脑梗死", "脑卒中")):
        all_imaging_txt = " ".join(e.get("finding") or "" for e in exams if _exam_features(e)["head_imaging"])
        if any(w in pdx_full for w in ("恢复期", "后遗症")) and (_ACUTE_DURATION_RE.search(cc) or "急性" in all_imaging_txt or "DWI" in all_imaging_txt):
            raise ValueError("PLAUSIBILITY_ACUTE_STROKE_LABELED_RECOVERY")
        brain_txt = f"{pdx_full} {all_imaging_txt}"
        lb, rb = bool(_HEMISPHERE_L_RE.search(brain_txt)), bool(_HEMISPHERE_R_RE.search(brain_txt))
        def_txt = f"{cc}\n{hpi}\n{spe}"
        ll, rl = _detect_limb_deficit_sides(def_txt)
        if (lb ^ rb) and (ll ^ rl) and ((lb and ll) or (rb and rl)):
            raise ValueError("PLAUSIBILITY_STROKE_IPSILATERAL_LOCALIZATION")

    # 8. Unstable angina must not have persistent non-negated ST-segment elevation
    if "心绞痛" in pdx_full and "心肌梗死" not in pdx_full:
        ecg_txt = " ".join(e.get("finding") or "" for e in exams if _exam_features(e)["plain_ecg"])
        pos_ste = _strip_negated_phrases(f"{ecg_txt} {hpi}")
        if "ST段抬高" in pos_ste and not any(w in pos_ste for w in ("一过性", "恢复正常", "已回落")):
            raise ValueError("PLAUSIBILITY_UNSTABLE_ANGINA_WITH_PERSISTENT_STE")

    # 9. Anorectal DRE cannot visualize dentate-line internal hemorrhoids
    dre_text = f"{hpi} {spe}"
    if "指检" in dre_text and "齿状线" in dre_text and any(w in dre_text for w in ("可见", "直视", "见齿状线")):
        if not re.search(r"指检[^。\n；;]{0,20}(?:触及|未触及)", dre_text):
            raise ValueError("PLAUSIBILITY_DRE_CANNOT_VISUALIZE_INTERNAL_HEMORRHOID")

    # 10. v0.6.0 CKD-EPI 2021 eGFR math & stage coherence
    age_f = float(profile.get("age") or 45.0)
    sex_s = str(profile.get("sex") or "")
    cr_vals = []
    egfr_vals = []
    text_pool = [hpi, spe, dp.get("confirm_basis") or ""] + [f"{e.get('finding') or ''} {e.get('clinical_response') or ''}" for e in exams] + [s.get("basis") or "" for s in dp.get("secondary_diagnoses") or []]
    for seg in text_pool:
        m_cr = re.search(r"(?:血?肌酐|Cr|Scr)\s*[:：约]?\s*(\d+(?:\.\d+)?)\s*(?:μmol/L|umol/L)", str(seg))
        m_eg = re.search(r"eGFR\s*[:：约]?\s*(?:约为?|约)?\s*(\d+(?:\.\d+)?)", str(seg))
        if m_cr:
            cr_vals.append(float(m_cr.group(1)))
        if m_eg:
            egfr_vals.append(float(m_eg.group(1)))
        if m_cr and m_eg and age_f >= 18.0:
            exp_g = _compute_ckd_epi_2021(float(m_cr.group(1)), age_f, sex_s)
            got_g = float(m_eg.group(1))
            if abs(got_g - exp_g) > max(12.0, 0.25 * exp_g):
                raise ValueError(f"PLAUSIBILITY_EGFR_FORMULA_OR_STAGE_MISMATCH:Cr={m_cr.group(1)}->expected≈{exp_g},got={got_g}")
    if cr_vals and egfr_vals and age_f >= 18.0:
        exp_g0 = _compute_ckd_epi_2021(cr_vals[0], age_f, sex_s)
        if ("CKD3" in all_dx.replace(" ", "") or "CKD 3期" in all_dx or "慢性肾脏病3期" in all_dx) and exp_g0 >= 62.0:
            raise ValueError(f"PLAUSIBILITY_EGFR_FORMULA_OR_STAGE_MISMATCH:CKD3_with_Cr={cr_vals[0]}_exp_eGFR={exp_g0}")

    # 11. v0.6.0 Obstetrics: forbid maternal VitK1 for newborn bleeding & absent-variability labeled normal CTG
    if profile.get("pregnant"):
        for m in meds:
            if "维生素K" in (m.get("name") or ""):
                raise ValueError(f"PLAUSIBILITY_MATERNAL_VITK_FOR_NEWBORN:{m.get('name')}")
        for e in exams:
            if "胎心监护" in (e.get("name") or ""):
                fd_c = e.get("finding") or ""
                cr_c = e.get("clinical_response") or ""
                if any(w in fd_c for w in ("无明显变异", "变异消失", "无变异")) and any(w in (fd_c + cr_c) for w in ("未见明显异常", "正常", "良好")):
                    raise ValueError(f"PLAUSIBILITY_CTG_ABSENT_VARIABILITY_CALLED_NORMAL:{e.get('id')}")

    # 12. v0.6.0 GI bogus anatomy ("末端回肠与近段空肠交界")
    all_anat_txt = " ".join(text_pool)
    if re.search(r"(?:末端回肠[^。\n]{0,10}近段空肠|近段空肠[^。\n]{0,10}末端回肠)", all_anat_txt):
        raise ValueError("PLAUSIBILITY_IMPLAUSIBLE_GI_ANATOMY")

    # 13. v0.6.0 Acute ischemic stroke NIHSS, window thrombolysis decision & post-tPA 24h antiplatelet rule
    if any(w in pdx_full for w in ("脑梗死", "脑卒中")):
        if "NIHSS" not in (spe + " " + hpi).upper():
            raise ValueError("PLAUSIBILITY_STROKE_MISSING_NIHSS")
        throm_meds = [m for m in meds if any(t in (m.get("name") or "") for t in _THROMBOLYTIC_DRUGS)]
        m_hr_st = (
            re.search(r"(?:起病|发病|突发[^\n，,。；;]{0,12})(\d+(?:\.\d+)?)\s*(?:小时|h\b)", cc + " " + hpi)
            or re.search(r"(\d+(?:\.\d+)?)\s*(?:小时|h)\s*前[^\n，,。；;]{0,8}(?:突发|起病|出现)", hpi)
            or re.search(r"(?:无力|麻木|偏瘫|言语不清|口角歪斜|失语|头晕|意识障碍)\s*(\d+(?:\.\d+)?)\s*(?:小时|h\b)", cc)
        )
        if not throm_meds and m_hr_st and float(m_hr_st.group(1)) <= 4.5:
            dec_txt = f"{spe} {hpi} {dp.get('confirm_basis') or ''}"
            if "溶栓" not in dec_txt or not any(w in dec_txt for w in ("禁忌", "拒绝", "不同意", "不适合", "错")):
                raise ValueError(f"PLAUSIBILITY_STROKE_WITHIN_WINDOW_NO_THROMBOLYSIS_DECISION:{m_hr_st.group(1)}h")
        if throm_meds:
            tm_d = min(int(m["start_day"]) for m in throm_meds)
            for m in meds:
                mname = m.get("name") or ""
                if (any(ap in mname for ap in _ANTIPLATELET_NAMES) or any(ac in mname for ac in _ANTICOAG_NAMES)) and int(m["start_day"]) <= tm_d:
                    raise ValueError(f"PLAUSIBILITY_ANTIPLATELET_WITHIN_24H_OF_THROMBOLYSIS:{mname}")

    # 14. v0.6.0 ACS metoprolol succinate qd & statin intensity wording
    if any(w in pdx_full for w in ("心肌梗死", "心绞痛", "心力衰竭", "心功能不全")):
        for m in meds:
            mname = m.get("name") or ""
            freq_l = str(m.get("freq") or "").lower().strip()
            if "美托洛尔" in mname and "缓释" in mname and freq_l in ("bid", "q12h", "tid", "每日两次", "每日2次"):
                raise ValueError(f"PLAUSIBILITY_METOPROLOL_SUCCINATE_BID:{mname}:{freq_l}")
            if "阿托伐他汀" in mname and "强化" in (m.get("indication") or ""):
                m_mg = re.search(r"(\d+(?:\.\d+)?)\s*mg", str(m.get("dose") or "").lower())
                if m_mg and float(m_mg.group(1)) <= 20.0:
                    raise ValueError(f"PLAUSIBILITY_STATIN_INTENSITY_LABEL_MISMATCH:{m['dose']}")

    # 15. v0.6.0 Infected urinary stone early antibiotic & stent plan
    if "结石" in pdx_full and "感染" in all_dx:
        abx_d0 = [m for m in meds if any(k in (m.get("name") or "") for k in _ABX_CORE_NAMES) and int(m.get("start_day") or 0) == 0]
        if not abx_d0:
            raise ValueError("PLAUSIBILITY_INFECTED_STONE_DELAYED_ABX")
        if surg is not None and "输尿管" in (surg.get("name") or ""):
            st_txt = f"{surg.get('intraop_detail') or ''} {surg.get('postop_plan') or ''}"
            if not any(w in st_txt for w in ("支架", "D-J", "双J")):
                raise ValueError("PLAUSIBILITY_URINARY_STONE_OP_MISSING_STENT_PLAN")

    # 16. v0.6.0 Follow-up recheck / monitoring exam on Day >= 2 for los >= 4
    if int(profile.get("los") or 0) >= 4:
        has_fu = any((not e.get("pending_at_discharge")) and int(e.get("order_day") or 0) >= 2 for e in exams)
        if not has_fu:
            raise ValueError("PLAUSIBILITY_MISSING_FOLLOWUP_RECHECK_EXAM")

    # 17. v0.6.1 Toxic dose & analgesic mislabeling guardrails
    w_kg_est = float(script.get("weight_kg") or max(4.0, age_f * 3.0 + 4.0))
    for m in meds:
        mname = m.get("name") or ""
        dose_s = str(m.get("dose") or "").lower()
        freq_s = str(m.get("freq") or "").lower()
        ind_s = str(m.get("indication") or "")
        if "硫酸镁" in mname:
            m_rate = re.search(r"(\d+(?:\.\d+)?)\s*g\s*/\s*(?:h|小时)", dose_s)
            if m_rate and float(m_rate.group(1)) >= 3.0:
                raise ValueError(f"PLAUSIBILITY_TOXIC_MGSO4_DOSE:{m['dose']}")
            m_day = re.search(r"(\d+(?:\.\d+)?)\s*g\s*/\s*(?:d|24h|日)", dose_s)
            if m_day and float(m_day.group(1)) >= 40.0:
                raise ValueError(f"PLAUSIBILITY_TOXIC_MGSO4_DOSE:{m['dose']}")
        if age_f < 12.0:
            m_mg = re.search(r"(\d+(?:\.\d+)?)\s*mg\b", dose_s)
            if "头孢克肟" in mname and m_mg and float(m_mg.group(1)) > max(55.0, w_kg_est * 6.0):
                raise ValueError(f"PLAUSIBILITY_PEDIATRIC_OVERDOSE:{mname}:{m['dose']}_for_{w_kg_est}kg")
            if "布地奈德" in mname and age_f <= 3.0 and m_mg and float(m_mg.group(1)) >= 1.0 and freq_s in ("tid", "q8h", "每日3次", "每日三次"):
                raise ValueError(f"PLAUSIBILITY_PEDIATRIC_OVERDOSE:{mname}:{m['dose']}_{m.get('freq')}")
        if any(a in mname for a in ("帕瑞昔布", "氟比洛芬", "酮咯酸", "布洛芬", "对乙酰氨基酚", "塞来昔布", "曲马多")):
            if any(w in ind_s for w in ("抗感染", "抗菌", "杀菌", "消炎抗感染")):
                raise ValueError(f"PLAUSIBILITY_ANALGESIC_MISLABELED_ANTIBIOTIC:{mname}:{ind_s}")


_SYSTEM_CLINICAL_CRITIC = (
    "你是三甲医院临床药师与高年资主治医师联合质控专家。请仅核查结构化住院剧本 JSON 中高影响临床安全与医学推理硬伤，"
    "不要挑剔次要修辞。仅输出严格 JSON：{\"pass\": true/false, \"issues\": [\"简短具体修正指令\"]}。"
)


def audit_script_clinical_critic_llm(client, script, profile, seed, attempt=0):
    """Lightweight independent 32B Pharmacist+Attending script critic for dose/drug-class/modality/monitoring checks."""
    dp = script.get("diagnosis_plan") or {}
    tr = script.get("treatments") or {}
    digest = {
        "patient": {
            "sex": profile.get("sex"),
            "age": profile.get("age_text"),
            "weight_kg": script.get("weight_kg"),
            "pregnant": bool(profile.get("pregnant")),
            "gest_weeks": profile.get("gest_weeks"),
            "los": profile.get("los"),
        },
        "primary_dx": dp.get("primary_dx_full"),
        "secondary_dx": [s.get("name") for s in (dp.get("secondary_diagnoses") or [])],
        "differentials": [
            {"name": d.get("name"), "status": d.get("status"), "basis": (d.get("exclude_basis") or "")[:90]}
            for d in (dp.get("differentials") or [])
        ],
        "exams": [
            {"id": e.get("id"), "name": e.get("name"), "d_ord": e.get("order_day"), "d_res": e.get("result_day"), "finding": (e.get("finding") or "")[:110]}
            for e in (script.get("exams") or [])
        ],
        "medications": [
            {"name": m.get("name"), "dose": m.get("dose"), "route": m.get("route"), "freq": m.get("freq"), "start_d": m.get("start_day"), "stop_d": m.get("stop_day"), "discharge_med": m.get("discharge_med"), "indication": m.get("indication")}
            for m in (tr.get("medications") or [])
        ],
        "surgery": (tr.get("surgery") or {}).get("name") if tr.get("surgery") else None,
        "daily_monitoring_tail": [
            {"day": r.get("day"), "obs": (r.get("bedside_symptoms_signs") or "")[:90]}
            for r in (script.get("daily_states") or [])[::max(1, len(script.get("daily_states") or []) // 3)]
        ],
    }
    critic_prompt = (
        "请严格复核以下住院病例剧本摘要，仅在存在以下 4 类明确严重医学问题时判 pass=false 并列出 1-3 条可立即改对的修正指令：\n"
        "1. 剂量与疗程安全错误（儿童是否超体重mg/kg剂量、硫酸镁维持速度是否超出1-2g/h、降糖/抗感染等出院常规剂量是否差10倍、禁食患者是否补液不足）；\n"
        "2. 药理作用或一线治疗硬伤（如把帕瑞昔布等镇痛药当抗菌药、无哮喘/COPD长期用吸入激素复合制剂、突聋缺早期激素说明、NSTEMI缺双抗或冠脉评估、急性梗阻性伴显著感染仅碎石未交代引流/感染控制）；\n"
        "3. 检查结论超越模态能力（如平扫MRA写无斑块、普通超声排除肠系膜血栓/输尿管结石、前循环轻度狭窄硬解释孤立眩晕、无病灶直接下绝对化排除）；\n"
        "4. 重要监测定量缺失（如吸氧/无创通气缺SpO2及复查血气、糖尿病缺住院血糖数值、硫酸镁缺膝反射与尿量记录）。\n"
        "若上述 4 项均无明确严重漏洞，请直接返回 {\"pass\": true, \"issues\": []}。\n\n"
        + json.dumps(digest, ensure_ascii=False)
    )
    resp = client.generate(
        messages=[{"role": "system", "content": _SYSTEM_CLINICAL_CRITIC}, {"role": "user", "content": critic_prompt}],
        max_tokens=360,
        sampling={"temperature": 0.0, "top_p": 1.0},
        seed=(int(seed) + int(profile.get("idx", 0)) * 503 + int(attempt) * 31) % (2 ** 31),
    )
    obj = _parse_json_object(resp.get("text") or "")
    passed = bool(obj.get("pass", True))
    issues = [str(x).strip() for x in (obj.get("issues") or []) if str(x).strip()][:3]
    if not passed and not issues:
        issues = ["存在未通过的临床药理/剂量或监测闭环缺陷，请全面复核"]
    return passed, issues, resp


def generate_case_script(
    client, profile, seed, max_tries=6, max_tokens=LAYER2_MAX_TOKENS, attempt_recorder=None,
    enable_clinical_critic=None,
):
    """Run Layer 2 LLM call using v0.6.1 prompt with multi-error accumulation, critic gate & zero copy-lock."""
    base_prompt = build_script_prompt(profile)
    last_err = None
    seen_hints = []
    last_prompt_tokens = None
    last_prompt_chars = None
    critic_rejects = 0
    if enable_clinical_critic is None:
        burl = str(getattr(client, "base_url", "") or "").lower()
        mname_cli = str(getattr(client, "model", "") or "").lower()
        enable_clinical_critic = bool(burl) and ("mock" not in burl) and ("mock" not in mname_cli)
    for attempt in range(max_tries):
        s_val = (int(seed) + int(profile["idx"]) * 131 + attempt * 9973) % (2 ** 31)
        if last_err is None and not seen_hints:
            prompt = base_prompt
        else:
            hints_list = list(seen_hints)
            cur_hint = _format_layer2_retry_hint(last_err) if last_err is not None else ""
            if cur_hint and cur_hint not in hints_list:
                hints_list.append(cur_hint)
            hints_block = "\n".join(f"  {i + 1}. {h}" for i, h in enumerate(hints_list[-6:]))
            prompt = (
                base_prompt
                + f"\n\n【前序校验累计发现以下问题，本次必须全部严格规避并输出完整合法 JSON】\n{hints_block}"
            )
        cur_prompt_chars = len(_SYSTEM_PLANNER) + len(prompt)
        if last_prompt_tokens and last_prompt_chars is not None and 0 <= (cur_prompt_chars - last_prompt_chars) <= 600:
            delta_chars = cur_prompt_chars - last_prompt_chars
            est_prompt = int(last_prompt_tokens) + int(delta_chars * 0.65) + 64
        else:
            est_prompt = max(2200, int(cur_prompt_chars * 0.58) + 128)
        eff_max_tokens = max(1800, min(int(max_tokens), MAX_MODEL_LEN - est_prompt - 256))
        call_cfg = {
            "model": getattr(client, "model", None),
            "base_url": getattr(client, "base_url", None),
            "seed": s_val,
            "max_tokens": eff_max_tokens,
            "max_model_len": MAX_MODEL_LEN,
            "sampling": dict(WRITE),
            "prompt_chars": cur_prompt_chars,
            "heuristic_est_prompt_tokens": est_prompt,
        }
        t_call0 = time.perf_counter()
        try:
            resp = client.generate(
                messages=[{"role": "system", "content": _SYSTEM_PLANNER}, {"role": "user", "content": prompt}],
                max_tokens=eff_max_tokens,
                sampling=WRITE,
                seed=s_val,
            )
        except Exception as exc:  # noqa: BLE001
            elapsed_s = round(time.perf_counter() - t_call0, 3)
            if attempt_recorder is not None:
                attempt_recorder({
                    "phase": "transport_error", "admission_id": profile.get("admission_id"),
                    "pair_idx": int(profile.get("idx", 0)), "stratum": profile.get("stratum"),
                    "attempt": attempt, "call_config": call_cfg, "elapsed_s": elapsed_s,
                    "error_category": "llm_transport_error", "error_code": "LLM_TRANSPORT_ERROR",
                    "error_message": str(exc),
                })
            last_err = ScriptValidationError("llm_transport_error", "LLM_TRANSPORT_ERROR", detail=str(exc))
            continue

        elapsed_s = round(time.perf_counter() - t_call0, 3)
        obs_prompt_toks = int(resp.get("prompt_tokens") or 0)
        obs_comp_toks = int(resp.get("completion_tokens") or 0)
        if obs_prompt_toks > 0:
            last_prompt_tokens = obs_prompt_toks
            last_prompt_chars = cur_prompt_chars
        raw_text = resp.get("text") or ""

        if attempt_recorder is not None:
            attempt_recorder({
                "phase": "raw_response", "admission_id": profile.get("admission_id"),
                "pair_idx": int(profile.get("idx", 0)), "stratum": profile.get("stratum"),
                "attempt": attempt, "call_config": call_cfg, "finish": resp.get("finish"),
                "prompt_tokens": obs_prompt_toks, "completion_tokens": obs_comp_toks,
                "actual_total_requested_tokens": (obs_prompt_toks + eff_max_tokens) if obs_prompt_toks > 0 else None,
                "requested_within_max_model_len": ((obs_prompt_toks + eff_max_tokens) <= MAX_MODEL_LEN) if obs_prompt_toks > 0 else None,
                "elapsed_s": elapsed_s, "raw_response_text": raw_text,
            })

        try:
            if str(resp.get("finish") or "").lower() == "length":
                raise ScriptValidationError(
                    category="length_truncated", code="LAYER2_OUTPUT_TRUNCATED_LENGTH",
                    field_path="$", actual_value=resp.get("completion_tokens"),
                    allowed_values=f"<{eff_max_tokens}",
                    detail=f"finish=length,completion_tokens={resp.get('completion_tokens')},max_tokens={eff_max_tokens}",
                )
            obj = _parse_json_object(raw_text)
            norm = normalize_script_format(obj, profile)
            e_contract = None
            e_plaus = None
            try:
                validate_script_contract(norm, profile)
            except Exception as exc_c:  # noqa: BLE001
                e_contract = exc_c
            try:
                audit_script_plausibility(norm, profile)
            except Exception as exc_p:  # noqa: BLE001
                if e_contract is None or isinstance(exc_p, (ScriptValidationError, ValueError)):
                    e_plaus = exc_p
            if e_contract is None and e_plaus is None:
                if enable_clinical_critic and critic_rejects < 2 and attempt < (max_tries - 1):
                    c_ok, c_issues, c_resp = True, [], None
                    try:
                        c_ok, c_issues, c_resp = audit_script_clinical_critic_llm(client, norm, profile, seed, attempt=attempt)
                    except Exception:  # noqa: BLE001
                        c_ok = True
                    if not c_ok and c_issues:
                        critic_rejects += 1
                        if attempt_recorder is not None:
                            attempt_recorder({
                                "phase": "clinical_critic_reject", "admission_id": profile.get("admission_id"),
                                "pair_idx": int(profile.get("idx", 0)), "stratum": profile.get("stratum"),
                                "attempt": attempt, "issues": list(c_issues),
                                "prompt_tokens": int((c_resp or {}).get("prompt_tokens") or 0),
                                "completion_tokens": int((c_resp or {}).get("completion_tokens") or 0),
                            })
                        c_hint = "独立临床审方/主治复核发现以下必须修改的硬伤：" + "；".join(c_issues)
                        if c_hint not in seen_hints:
                            seen_hints.append(c_hint)
                        raise ScriptValidationError(
                            category="plausibility_error", code="PLAUSIBILITY_LLM_CLINICAL_CRITIC",
                            field_path="$", detail="；".join(c_issues),
                        )
                if attempt_recorder is not None:
                    attempt_recorder({
                        "phase": "validation_result", "admission_id": profile.get("admission_id"),
                        "pair_idx": int(profile.get("idx", 0)), "stratum": profile.get("stratum"),
                        "attempt": attempt, "passed": True, "error_category": None, "error_code": None,
                        "error_field_path": None, "error_actual_value": None, "error_allowed_values": None,
                        "error_message": None,
                    })
                return norm, resp
            for sub_e in (e_contract, e_plaus):
                if sub_e is not None:
                    h_txt = _format_layer2_retry_hint(sub_e)
                    if h_txt and h_txt not in seen_hints:
                        seen_hints.append(h_txt)
            raise (e_contract if e_contract is not None else e_plaus)
        except Exception as exc:  # noqa: BLE001
            err_cat, err_code, err_fp, err_act, err_alw = _classify_layer2_exception(exc)
            if attempt_recorder is not None:
                attempt_recorder({
                    "phase": "validation_result", "admission_id": profile.get("admission_id"),
                    "pair_idx": int(profile.get("idx", 0)), "stratum": profile.get("stratum"),
                    "attempt": attempt, "passed": False, "error_category": err_cat,
                    "error_code": err_code, "error_field_path": err_fp,
                    "error_actual_value": err_act, "error_allowed_values": err_alw,
                    "error_message": str(exc),
                })
            last_err = exc
    raise RuntimeError(f"LAYER2_SCRIPT_FAILED:{profile['admission_id']}:{last_err}")


# ---------------------------------------------------------------------------
# Layer 3: <=3-Day Schedule, Causal Visibility Compiler, Role Guide & Verifier
# ---------------------------------------------------------------------------

def build_v04_schedule(profile, script):
    """Build NHC-compliant longitudinal schedule guaranteeing max progress-note gap <= 3 days."""
    los = int(profile["los"])
    surg = (script.get("treatments") or {}).get("surgery")
    dp = script["diagnosis_plan"]
    ex_map = {e["id"]: e for e in script["exams"]}
    specs = [
        {"doc_type": "hospital_record", "doc_type_cn": "入院记录", "role": "HR", "day": 0, "time": "09:30"},
        {"doc_type": "progress_note", "doc_type_cn": "首次病程记录", "role": "FP", "day": 0, "time": "11:30"},
    ]
    used_days = {0, los}
    sup_days = []
    if surg and int(surg["do_day"]) == 1 and _ts(surg["plan_decide_day"], surg["plan_decide_hm"]) <= (0, "16:00"):
        day_events = [(0, "16:00", "SUP", "progress_note", "主治医师查房记录")]
    else:
        day_events = []
    if los >= 2 and (not surg or int(surg["do_day"]) != 1):
        sup_days.append(1)
    if surg and int(surg["do_day"]) + 1 < los and (int(surg["do_day"]) + 1) not in sup_days:
        sup_days.append(int(surg["do_day"]) + 1)
    elif not surg and dp.get("confirm_exam_id"):
        ce = ex_map.get(dp["confirm_exam_id"])
        if ce and not ce.get("pending_at_discharge") and 1 <= int(ce["result_day"]) < los and int(ce["result_day"]) not in sup_days:
            sup_days.append(int(ce["result_day"]))

    for d in sorted(set(sup_days)):
        if 1 <= d < los and (not surg or d != int(surg["do_day"])):
            title = "主治医师查房记录" if d <= 1 else "主任医师查房记录"
            day_events.append((d, "09:00", "SUP", "progress_note", title))
            used_days.add(d)

    if surg:
        sd = int(surg["do_day"])
        day_events.append((sd, surg["pre_hm"], "PRE", "progress_note", "术前小结"))
        day_events.append((sd, surg["op_end_hm"], "OP", "operation_note", "手术记录"))
        day_events.append((sd, surg["post_hm"], "POST", "progress_note", "术后首次病程记录"))
        used_days.add(sd)

    # First ensure every consecutive gap in used_days is <= 3 days (NHC 3-day progress note rule)
    while True:
        sorted_days = sorted(used_days)
        worst_gap = 0
        worst_pair = None
        for d_lo, d_hi in zip(sorted_days[:-1], sorted_days[1:]):
            if d_hi - d_lo > worst_gap:
                worst_gap = d_hi - d_lo
                worst_pair = (d_lo, d_hi)
        if worst_gap <= 3 or worst_pair is None:
            break
        mid = worst_pair[0] + (worst_pair[1] - worst_pair[0]) // 2
        if mid not in used_days and 1 <= mid < los:
            day_events.append((mid, "14:30", "DAILY", "progress_note", "日常病程记录"))
            used_days.add(mid)
        else:
            break

    # Ensure at least one DAILY progression note before discharge if los >= 4 and none added yet
    if los >= 4 and not any(ev[2] == "DAILY" for ev in day_events):
        rem = [d for d in range(1, los) if d not in used_days]
        if rem:
            pick_d = rem[-1] if len(rem) == 1 else rem[len(rem) // 2]
            day_events.append((pick_d, "14:30", "DAILY", "progress_note", "日常病程记录"))
            used_days.add(pick_d)

    day_events.sort(key=lambda x: (x[0], x[1]))
    for d, hm, role, dt_en, dt_cn in day_events:
        specs.append({"doc_type": dt_en, "doc_type_cn": dt_cn, "role": role, "day": d, "time": hm})
    specs.append({"doc_type": "discharge_summary", "doc_type_cn": "出院记录", "role": "DS", "day": los, "time": "10:00"})
    for k, s in enumerate(specs):
        s["k"] = k
    return specs


build_v05_schedule = build_v04_schedule


def _select_visible_bedside_state(script, now, spec_day, role="DAILY", visibility_mode="causal"):
    """Select bedside daily_state observable at now, sanitizing DS/pre-op artifacts."""
    daily = script.get("daily_states") or []
    surg = (script.get("treatments") or {}).get("surgery")
    surg_start_ts = _ts(int(surg["do_day"]), surg["op_start_hm"]) if surg else None
    surg_end_ts = _ts(int(surg["do_day"]), surg["op_end_hm"]) if surg else None

    if visibility_mode == "unmasked":
        day_rows = [d for d in daily if int(d["day"]) == int(spec_day)]
        raw_ds = max(day_rows, key=lambda d: d["obs_hm"]) if day_rows else daily[-1]
    else:
        cands = [d for d in daily if _ts(d["day"], d["obs_hm"]) <= now]
        if surg_start_ts is not None and now < surg_end_ts:
            pre_cands = [d for d in cands if _ts(d["day"], d["obs_hm"]) < surg_start_ts]
            if pre_cands:
                cands = pre_cands
        raw_ds = max(cands, key=lambda d: _ts(d["day"], d["obs_hm"])) if cands else daily[0]

    bedside = str(raw_ds.get("bedside_symptoms_signs") or "")
    if visibility_mode == "causal" and (surg is None or now < surg_end_ts):
        bed_clean = _PAST_SCAR_RE.sub("", bedside)
        if re.search(r"术后|切口|敷料|拆线|安返病房", bed_clean):
            bedside = _PREOP_BEDSIDE_SANITIZE_RE.sub("", bedside).strip("，,；; ")
            if not bedside:
                bedside = "神志清楚，生命体征平稳，继续专科观察与治疗"
    if role == "DS":
        bedside = _TOMORROW_DC_RE.sub("", bedside).strip("，,；; ")
        if not bedside:
            bedside = "一般情况良好，症状明显缓解，符合出院标准"

    return {
        "day": int(raw_ds["day"]),
        "obs_hm": raw_ds["obs_hm"],
        "T": raw_ds["T"],
        "P": raw_ds["P"],
        "R": raw_ds["R"],
        "SBP": raw_ds["SBP"],
        "DBP": raw_ds["DBP"],
        "bedside_symptoms_signs": bedside,
    }


def _compile_focus_text(spec, vis, dp):
    role = spec["role"]
    if role == "HR":
        return f"完成入院问诊及体格检查，开具首轮辅助检查（当前待回报 {len(vis['ordered_pending'])} 项）并启动初始处置。"
    if role == "FP":
        return (
            f"梳理病例特点与诊断思路（当前主诊断：{vis['primary_dx_name']}，{vis['primary_status']}），"
            f"制定鉴别诊断与初始治疗。"
        )
    if role == "PRE" and vis.get("surg_visible"):
        sv = vis["surg_visible"]
        st_hm = sv.get("planned_op_start_hm") or sv["op_start_hm"]
        en_hm = sv.get("planned_op_end_hm") or sv["op_end_hm"]
        return f"完成拟行{sv['name']}（计划 {st_hm}-{en_hm}）术前综合评估与围术期风险告知。"
    if role == "OP" and vis.get("surg_visible"):
        sv = vis["surg_visible"]
        return (
            f"如实记录{sv['name']}（{sv['op_start_hm']}-{sv['op_end_hm']}）麻醉方式、体位、详细手术步骤、术中所见、出血量及引流/支架置入情况。"
        )
    if role == "POST" and vis.get("surg_visible"):
        sv = vis["surg_visible"]
        return (
            f"总结{sv['name']}手术当日术后即刻生命体征与一般情况，"
            f"核对引流管（{'有' if sv['has_drain'] else '无'}）与术后医嘱执行。"
        )
    if role == "DS":
        pend_n = len(vis["ordered_pending"])
        pend_str = f"；尚有 {pend_n} 项待回报检查需门诊随访复核" if pend_n else ""
        return f"总结本次住院诊疗经过、完整用药演变、出院评估、带药与随访计划{pend_str}。"
    today_rep = [e["name"] for e in (vis["reported_positive"] + vis["reported_normal_exclusion"]) if int(e["result_day"]) == int(spec["day"])]
    rep_part = f"评估今日已回报结果（{'、'.join(today_rep[:3])}）" if today_rep else "观察当前床旁症状与治疗反应"
    return f"{rep_part}，核对当前在用药物（{len(vis['active_meds'])} 项）及支持护理执行。"


def compile_visible_context(profile, script, spec, visibility_mode="causal", prior_specs=None):
    """Layer 3 Dual-Axis (day, HH:MM) causal compiler with medication lifecycle and postpartum tracking."""
    if visibility_mode not in ("causal", "unmasked"):
        raise ValueError(f"INVALID_VISIBILITY_MODE:{visibility_mode}")
    now = _ts(spec["day"], spec["time"])
    los = int(profile["los"])
    ad = profile["admit_date"]
    eff_cutoff = _ts(los, "23:59") if visibility_mode == "unmasked" else now
    prior_cutoff = _ts(prior_specs[-1]["day"], prior_specs[-1]["time"]) if (prior_specs and visibility_mode == "causal") else None
    now_mins = _to_mins(spec["day"], spec["time"])
    surg = (script.get("treatments") or {}).get("surgery")
    dp = script["diagnosis_plan"]
    ex_map = {e["id"]: e for e in script["exams"]}

    reported_positive = []
    reported_normal_exclusion = []
    ordered_pending = []
    for e in script["exams"]:
        ots = _ts(e["order_day"], e["order_hm"])
        if e.get("pending_at_discharge"):
            if ots <= eff_cutoff:
                ordered_pending.append({"id": e["id"], "name": e["name"], "order_day": e["order_day"], "order_hm": e["order_hm"]})
            continue
        rts = _ts(e["result_day"], e["result_hm"])
        if rts <= eff_cutoff:
            if e.get("exam_status") == "normal_exclusion":
                reported_normal_exclusion.append(e)
            else:
                reported_positive.append(e)
        elif ots <= eff_cutoff < rts:
            ordered_pending.append({"id": e["id"], "name": e["name"], "order_day": e["order_day"], "order_hm": e["order_hm"]})

    # Surgery visibility first so postpartum diagnosis transition can use it
    surg_visible = None
    is_post_cs_delivered = False
    if surg:
        sd = int(surg["do_day"])
        post_ts = _ts(sd, surg["post_hm"])
        plan_ts = _ts(surg["plan_decide_day"], surg["plan_decide_hm"])
        if spec["role"] in ("OP", "POST", "DS") or eff_cutoff >= post_ts:
            pel = max(0, int(spec["day"]) - sd)
            do_date = _add_days_str(ad, sd)
            postop_label = (
                f"手术当日（术后即刻，住院第{sd}天；严禁写成术后第1天）"
                if pel == 0
                else f"术后第{pel}天（住院第{spec['day']}天，手术日为{do_date}住院第{sd}天）"
            )
            surg_visible = {
                "phase": "postop",
                "name": surg["name"],
                "do_day": sd,
                "postop_days_elapsed": pel,
                "postop_label": postop_label,
                "do_date": do_date,
                "planned_op_start_hm": surg["planned_op_start_hm"],
                "planned_op_end_hm": surg["planned_op_end_hm"],
                "op_start_hm": surg["op_start_hm"],
                "op_end_hm": surg["op_end_hm"],
                "anesthesia": surg["anesthesia"],
                "intraop_detail": surg["intraop_detail"],
                "has_drain": surg["has_drain"],
                "postop_plan": surg["postop_plan"],
            }
            if profile.get("pregnant") and "剖宫产" in (surg.get("name") or ""):
                is_post_cs_delivered = True
        elif spec["role"] == "PRE" or eff_cutoff >= plan_ts:
            surg_visible = {
                "phase": "planned",
                "name": surg["name"],
                "planned_day": sd,
                "planned_date": _add_days_str(ad, sd),
                "planned_op_start_hm": surg["planned_op_start_hm"],
                "planned_op_end_hm": surg["planned_op_end_hm"],
                "anesthesia": surg["anesthesia"],
                "preop_eval": surg["preop_eval"],
            }

    prim_name = dp["primary_dx_full"]
    if is_post_cs_delivered:
        prim_name = _post_delivery_dx_name(prim_name, profile.get("gest_weeks"))

    traj = dp.get("trajectory") or f"{dp['admit_state']}->{dp.get('discharge_state') or dp['admit_state']}"
    if dp["admit_state"] == "疑似":
        ce = ex_map.get(dp.get("confirm_exam_id") or "")
        if traj == "疑似->确诊" and ce and not ce.get("pending_at_discharge") and _ts(ce["result_day"], ce["result_hm"]) <= eff_cutoff:
            prim_status = "确诊（依据本次住院已回报检查确立）"
            just_confirmed = (visibility_mode == "causal" and int(ce["result_day"]) == int(spec["day"])) or (visibility_mode == "unmasked")
        elif spec["role"] == "DS" and traj == "疑似->疑似":
            prim_status = "疑似（本次住院尚待进一步明确，出院后需继续随访复查）"
            just_confirmed = False
        else:
            prim_status = "疑似（尚在排查中，严禁提前定性）"
            just_confirmed = False
    else:
        prim_status = "确诊"
        just_confirmed = False

    visible_secs = []
    for sdx in dp.get("secondary_diagnoses") or []:
        src = sdx.get("source") or ("pre_existing" if sdx.get("at_admission", True) else "inpatient_new")
        if src in ("pre_existing", "admit_finding"):
            tag = "既往基础病" if src == "pre_existing" else "入院即发现"
            visible_secs.append(f"{sdx['name']}（{tag}；依据：{sdx['basis']}）")
        elif sdx.get("exam_id") and sdx["exam_id"] in ex_map:
            se = ex_map[sdx["exam_id"]]
            if not se.get("pending_at_discharge") and _ts(se["result_day"], se["result_hm"]) <= eff_cutoff:
                visible_secs.append(f"{sdx['name']}（随{se['name']}回报新发现并确立；依据：{sdx['basis']}）")

    active_diffs = []
    newly_excluded = []
    already_excluded = []
    for df in dp.get("differentials") or []:
        st = df.get("status")
        ex_ev = ex_map.get(df.get("exclude_exam_id") or "")
        if st == "excluded_inpatient" and ex_ev and not ex_ev.get("pending_at_discharge") and _ts(ex_ev["result_day"], ex_ev["result_hm"]) <= eff_cutoff:
            ex_mins = _to_mins(ex_ev["result_day"], ex_ev["result_hm"])
            if 0 <= (now_mins - ex_mins) <= 1440 and spec["role"] != "POST":
                newly_excluded.append(f"暂不支持 {df['name']}（结合{ex_ev['name']}：{df['exclude_basis']}，可能性降低）")
            elif visibility_mode == "unmasked" and ex_mins > now_mins:
                newly_excluded.append(f"暂不支持 {df['name']}（结合{ex_ev['name']}：{df['exclude_basis']}，可能性降低）")
            else:
                already_excluded.append(df["name"])
        elif st == "clinical_distinction":
            active_diffs.append(f"{df['name']}（临床鉴别要点：{df['exclude_basis']}）")
        else:
            active_diffs.append(f"{df['name']}（待鉴别：{df['reason']}）")

    active_meds = []
    newly_started_meds = []
    continuing_meds = []
    decided_pending_meds = []
    stopped_meds = []
    inpatient_med_course = []
    for m in (script.get("treatments") or {}).get("medications") or []:
        dts = _ts(m["decide_day"], m["decide_hm"])
        if dts > eff_cutoff:
            continue
        sts = _ts(m["start_day"], m["start_hm"])
        sdate = _add_days_str(ad, m["start_day"])
        desc = f"{m['name']} {m['dose']} {m['route']} {m['freq']}（适应证：{m['indication']}）"
        if eff_cutoff < sts:
            decided_pending_meds.append(f"{desc} [已决定，尚未执行]")
            continue
        sp_d = m.get("stop_day")
        sp_hm = m.get("stop_hm") or "23:59"
        hm_tag = f" {m['start_hm']}" if any(t in (m.get("name") or "") for t in _THROMBOLYTIC_DRUGS) else ""
        post_fp_tag = "午后检查回报后/首次病程后" if (int(m["start_day"]) == 0 and str(m["start_hm"]) > "11:30") else ""
        is_stopped_now = sp_d is not None and _ts(sp_d, sp_hm) <= now
        if is_stopped_now:
            if m.get("discharge_med"):
                dc_note = " -> 全程规律使用未停药，出院时转为出院带药继续服用"
                inpatient_med_course.append(f"{sdate}(第{m['start_day']}天{post_fp_tag}){hm_tag} 启用 {desc}{dc_note}")
                active_meds.append(f"{desc} [全程延续]")
                continuing_meds.append(f"{desc} [全程延续]")
                continue
            sp_date = _add_days_str(ad, sp_d)
            stopped_meds.append(f"{m['name']} {m['dose']} {m['route']} {m['freq']}（{sdate} 第{m['start_day']}天{post_fp_tag}启用，{sp_date} 第{sp_d}天停用住院短程医嘱）")
            inpatient_med_course.append(f"{sdate}(第{m['start_day']}天{post_fp_tag}){hm_tag} 启用 {desc} -> {sp_date}(第{sp_d}天) 停用住院短程医嘱")
            continue
        dc_note = " -> 全程规律使用未停药，出院时由住院医嘱转为出院带药继续服用（切勿写成停用！）" if m.get("discharge_med") else " -> 住院延续至出院"
        inpatient_med_course.append(f"{sdate}(第{m['start_day']}天{post_fp_tag}){hm_tag} 启用 {desc}{dc_note if spec['role'] == 'DS' else ''}")
        if spec["role"] in ("HR", "FP") or prior_cutoff is None or sts > prior_cutoff:
            tag = f"[第{m['start_day']}天新启用]"
            newly_started_meds.append(f"{desc} {tag}")
            active_meds.append(f"{desc} {tag}")
        else:
            tag = f"[自第{m['start_day']}天起延续]"
            continuing_meds.append(f"{desc} {tag}")
            active_meds.append(f"{desc} {tag}")

    active_supportive = []
    decided_pending_supportive = []
    stopped_supportive = []
    for sa in (script.get("treatments") or {}).get("supportive_actions") or []:
        dts = _ts(sa["decide_day"], sa["decide_hm"])
        if dts > eff_cutoff:
            continue
        sts = _ts(sa["start_day"], sa["start_hm"])
        if eff_cutoff < sts:
            decided_pending_supportive.append(f"{sa['action']}（已开立待实施）")
            continue
        sp_d = sa.get("stop_day")
        if sp_d is not None and _ts(sp_d, sa.get("stop_hm") or "23:59") <= now:
            stopped_supportive.append(sa["action"])
            continue
        active_supportive.append(sa["action"])

    sanitized_ds = _select_visible_bedside_state(
        script, now, spec["day"], role=spec["role"], visibility_mode=visibility_mode,
    )
    vis = {
        "visibility_mode": visibility_mode,
        "now": now,
        "eff_cutoff": eff_cutoff,
        "date_str": _add_days_str(ad, spec["day"]),
        "daily_state": sanitized_ds,
        "reported_positive": reported_positive,
        "reported_normal_exclusion": reported_normal_exclusion,
        "ordered_pending": ordered_pending,
        "primary_dx_name": prim_name,
        "primary_status": prim_status,
        "just_confirmed": just_confirmed,
        "secondary_diagnoses": visible_secs,
        "active_diffs": active_diffs,
        "newly_excluded": newly_excluded,
        "already_excluded": already_excluded,
        "active_meds": active_meds,
        "newly_started_meds": newly_started_meds,
        "continuing_meds": continuing_meds,
        "decided_pending_meds": decided_pending_meds,
        "stopped_meds": stopped_meds,
        "inpatient_med_course": inpatient_med_course,
        "active_supportive": active_supportive,
        "decided_pending_supportive": decided_pending_supportive,
        "stopped_supportive": stopped_supportive,
        "surg_visible": surg_visible,
        "is_post_cs_delivered": is_post_cs_delivered,
    }
    vis["compiled_focus"] = _compile_focus_text(spec, vis, dp)
    return vis


def compile_verified_memory(profile, script, prior_specs):
    """Build rolling verified memory strictly up to prior_specs[-1] with medication milestones."""
    if not prior_specs:
        return []
    last_spec = prior_specs[-1]
    cutoff = _ts(last_spec["day"], last_spec["time"])
    ad = profile["admit_date"]
    dp = script["diagnosis_plan"]
    snap = script.get("admission_snapshot") or build_admission_snapshot(profile, script)

    weight_part = f"体重 {snap['weight_kg']}kg | " if snap.get("weight_kg") else ""
    mem = [
        f"[已核验入院基线 {ad} 09:30] {weight_part}主诉：{snap['chief_complaint']} | "
        f"BP {snap['SBP']}/{snap['DBP']}mmHg T {snap['T']}℃ P {snap['P']}次/分 R {snap['R']}次/分 | "
        f"现病史要点：{(script.get('hpi') or '')[:110]} | 专科：{snap['specialty_pe'][:90]} | "
        f"入院主诊断：{snap['primary_dx_full']}({snap['admit_state']})"
    ]

    for e in script["exams"]:
        if e.get("pending_at_discharge"):
            continue
        rts = _ts(e["result_day"], e["result_hm"])
        if rts <= cutoff:
            rd_str = _add_days_str(ad, e["result_day"])
            tag = "阳性/异常" if e.get("exam_status") != "normal_exclusion" else "阴性/正常基线"
            mem.append(f"[已核验检查 {rd_str}] {e['name']}({tag})：{e['finding'][:95]}")

    ex_map = {e["id"]: e for e in script["exams"]}
    traj = dp.get("trajectory") or ""
    if traj == "疑似->确诊" and dp.get("confirm_exam_id") in ex_map:
        ce = ex_map[dp["confirm_exam_id"]]
        if not ce.get("pending_at_discharge") and _ts(ce["result_day"], ce["result_hm"]) <= cutoff:
            mem.append(f"[已核验诊断更新 {_add_days_str(ad, ce['result_day'])}] 确立主诊断：{dp['primary_dx_full']}")

    for df in dp.get("differentials") or []:
        ev = ex_map.get(df.get("exclude_exam_id") or "")
        if df.get("status") == "excluded_inpatient" and ev and not ev.get("pending_at_discharge") and _ts(ev["result_day"], ev["result_hm"]) <= cutoff:
            mem.append(f"[已核验排除 {_add_days_str(ad, ev['result_day'])}] 排除 {df['name']}")

    for m in (script.get("treatments") or {}).get("medications") or []:
        if _ts(m["start_day"], m["start_hm"]) <= cutoff:
            m_hm_tag = f" {m['start_hm']}" if any(t in (m.get("name") or "") for t in _THROMBOLYTIC_DRUGS) else ""
            post_fp_m = "(首次病程11:30后)" if (int(m["start_day"]) == 0 and str(m["start_hm"]) > "11:30") else ""
            mem.append(f"[已核验用药 {_add_days_str(ad, m['start_day'])}{post_fp_m}{m_hm_tag}] 启用 {m['name']} {m['dose']} {m['route']} {m['freq']}")
            if m.get("stop_day") is not None and _ts(m["stop_day"], m.get("stop_hm") or "23:59") <= cutoff:
                mem.append(f"[已核验停药 {_add_days_str(ad, m['stop_day'])}] 停用 {m['name']}")

    surg = (script.get("treatments") or {}).get("surgery")
    if surg:
        sd = int(surg["do_day"])
        if any(s["role"] in ("OP", "POST") for s in prior_specs) or cutoff >= _ts(sd, surg["post_hm"]):
            mem.append(
                f"[已核验手术 {_add_days_str(ad, sd)} {surg['op_start_hm']}-{surg['op_end_hm']}] "
                f"已行{surg['name']}（引流管={'有' if surg['has_drain'] else '无'}）"
            )
        elif any(s["role"] == "PRE" for s in prior_specs) or cutoff >= _ts(surg["plan_decide_day"], surg["plan_decide_hm"]):
            mem.append(
                f"[已核验术前 {_add_days_str(ad, sd)} 计划{surg['planned_op_start_hm']}-{surg['planned_op_end_hm']}] "
                f"已拟行{surg['name']}术前评估"
            )

    for ps in prior_specs[-2:]:
        if ps["role"] in ("SUP", "DAILY", "POST"):
            pvis = compile_visible_context(profile, script, ps, visibility_mode="causal")
            pds = pvis["daily_state"]
            mem.append(
                f"[已核验{ps['doc_type_cn']} {_add_days_str(ad, ps['day'])}] "
                f"BP {pds['SBP']}/{pds['DBP']}mmHg | {pds['bedside_symptoms_signs'][:75]} | {pvis['compiled_focus'][:45]}"
            )
    return mem[:16]


def _format_exam_line(e, admit_date):
    rd_str = _add_days_str(admit_date, e["result_day"])
    resp_part = f"；临床解读：{e['clinical_response']}" if e.get("clinical_response") else ""
    if int(e.get("order_day") or 0) != int(e.get("result_day") or 0):
        od_str = _add_days_str(admit_date, e["order_day"])
        return f"- [{rd_str}回报（{od_str}采样/开具）] {e['name']}：{e['finding']}{resp_part}"
    return f"- [{rd_str}] {e['name']}：{e['finding']}{resp_part}"


def _format_prior_docs_block(prior_docs, max_chars=5400):
    """Build chronological verbatim prefix of archived prior docs preserving head & tail if truncated."""
    if not prior_docs:
        return ""
    total = sum(len((d.get("text") or "").strip()) for d in prior_docs)
    if total <= max_chars:
        chosen_indices = list(range(len(prior_docs)))
        per_cap = None
    else:
        chosen_set = set()
        used = 0
        prio = [i for i, d in enumerate(prior_docs) if d.get("role") in ("HR", "FP", "OP", "POST")]
        for i in range(len(prior_docs) - 1, -1, -1):
            if i not in prio:
                prio.append(i)
        for i in prio:
            ln = len((prior_docs[i].get("text") or "").strip())
            cap_i = min(ln, 1200 if prior_docs[i].get("role") in ("HR", "FP") else 950)
            if used + cap_i <= max_chars or not chosen_set:
                chosen_set.add(i)
                used += cap_i
        chosen_indices = sorted(chosen_set)
        per_cap = 1150
    parts = []
    for idx in chosen_indices:
        d = prior_docs[idx]
        lbl = d.get("doc_type_cn") or d.get("role") or f"文书{idx + 1}"
        dy = d.get("day_offset")
        tm = d.get("time") or ""
        txt = (d.get("text") or "").strip()
        if per_cap and len(txt) > per_cap:
            h_n = int(per_cap * 0.54)
            t_n = int(per_cap * 0.42)
            txt = txt[:h_n].rstrip() + "\n...[中段略]...\n" + txt[-t_n:].lstrip()
        parts.append(f"[前序文书 {idx + 1} | 第{dy}天 {tm} | {lbl}]\n{txt}")
    return "\n\n".join(parts)


def _build_role_guide(profile, script, spec, cur_dt, ds, primary_dx_name, primary_status, active_diffs_txt, newly_excluded_txt, ad, vis=None):
    surg = (script.get("treatments") or {}).get("surgery")
    sv = (vis or {}).get("surg_visible") if vis else None
    snap = script.get("admission_snapshot") or build_admission_snapshot(profile, script)
    weight_line = f"；体重：{snap['weight_kg']}kg" if snap.get("weight_kg") else ""
    postop_note = ""
    if sv and sv.get("phase") == "postop":
        postop_note = f"（已行{sv['name']}，{sv.get('postop_label') or ('术后第' + str(sv['postop_days_elapsed']) + '天')}）"
    focus_txt = (vis or {}).get("compiled_focus") or "围绕当前已回报结果与床旁体征做诊疗评估"
    op_window = f"{_add_days_str(ad, spec['day'])}"
    if spec["role"] in ("OP", "POST"):
        if sv and sv.get("phase") == "postop":
            op_window = f"{sv['do_date']} {sv['op_start_hm']}-{sv['op_end_hm']}"
        elif surg:
            op_window = f"{_add_days_str(ad, surg['do_day'])} {surg['op_start_hm']}-{surg['op_end_hm']}"

    admit_sec_names = "、".join(s["name"] for s in snap.get("secondary_diagnoses") or [])
    vis_secs = (vis or {}).get("secondary_diagnoses") or []
    ds_admit_dx_line = f"1、{snap['primary_dx_full']}（{snap['admit_state']}）" + (f"；伴随：{admit_sec_names}" if admit_sec_names else "")
    ds_sec_short = "；".join(vis_secs)
    ds_dc_dx_line = f"1、{primary_dx_name}（{primary_status}）" + (f"；伴随诊断必须完整列出：{ds_sec_short}" if ds_sec_short else "")
    med_course = (vis or {}).get("inpatient_med_course") or []
    ds_med_guard = (
        "（本次住院确有给药，必须按时间顺序如实概括启用与转归；凡出院带药请明确写“出院时转为出院带药继续服用”，严禁把带药写成“已停用”，更严禁写“未使用药物”！）"
        if med_course
        else ""
    )
    ob_hr_hint = "并写明孕产史(G_P_)与停经周数、" if profile.get("pregnant") else ""

    return {
        "HR": (
            f"请撰写【入院记录】（不含姓名），必须严格按以下小节标题顺序输出（每节标题后加全角冒号）：\n"
            f"主诉：{snap['chief_complaint']}\n"
            f"现病史：{script['hpi']}\n"
            f"既往史：{script['past_history']}（必须含清晰药物/食物过敏史，如无过敏则写“否认药物及食物过敏史”）\n"
            f"个人史与家族史：{ob_hr_hint}{script['personal_family_history']}\n"
            f"体格检查：须先写明生命体征（体温{snap['T']}℃，脉搏{snap['P']}次/分，呼吸{snap['R']}次/分，血压{snap['SBP']}/{snap['DBP']}mmHg{weight_line}），随后写：{script['general_pe']}\n"
            f"专科情况：{snap['specialty_pe']}\n"
            f"辅助检查：仅列出“已客观回报且可用的检查结果”的完整数值或所见，未回报检查一律不写进辅助检查栏；若暂无已回报则写“入院完善中”。\n"
            f"入院诊断：按1、2、3序号列出主诊断（{primary_dx_name}，状态为{primary_status}）及全部入院伴随诊断（严禁出现“2、无”等空占位项！）。"
        ),
        "FP": (
            f"请撰写【首次病程记录】，文首须包含“{cur_dt}”和“年龄：{profile['age_text']}{weight_line}　科室：{script['dept']}”，"
            f"病史与体征必须100%忠实于前文《入院记录》（不得出现相反发病天数、症状或水肿/啰音/巴氏征矛盾），随后严格包含以下小节：\n"
            f"病例特点：\n初步诊断：\n拟诊讨论：（结合症状体征与当前已回报检查分析，严禁将正常检查写为诊断依据，已达成明确诊断条件时勿机械说成需某未查项目方能确诊）\n"
            f"鉴别诊断：（严格仅依据已归档病史体征及截至当前已回报检查开展鉴别，严禁引用尚未回报检查结论，且不得将单一心电图/普通超声/常规化验阴性绝对化写成‘排除了某器质性疾病’，应严谨表述为‘暂未见提示/临床依据不足’：{active_diffs_txt}）\n"
            f"诊疗计划：（列出待回报检查及当前起始药物与支持治疗方案）"
        ),
        "SUP": (
            f"请撰写【{spec['doc_type_cn']}】，文首写明“{cur_dt}　{spec['doc_type_cn']}”。\n"
            f"结合今日病情变化{postop_note}、生命体征（体温{ds['T']}℃，脉搏{ds['P']}次/分，呼吸{ds['R']}次/分，血压{ds['SBP']}/{ds['DBP']}mmHg）、"
            f"今日新回报检查/复查数值对比、药物启停演变（需紧承前序文书已用药物，标明加减停原因）与诊断演变（{primary_dx_name}：{primary_status}"
            f"{'；今日鉴别调整：' + newly_excluded_txt if newly_excluded_txt else ''}）进行上级查房分析与个体化调整；"
            f"严禁成段重复前序查房文本或机械照抄入院一般查体，新启用药须写明开启时机与依据，禁止出现‘体温较前下降0.0℃’等无意义机械计算，啰音/体征演变必须忠实于前文。"
        ),
        "PRE": (
            f"请撰写【术前小结】，文首写明“{cur_dt}　术前小结”，严格包含小节：\n"
            f"简要病情：（概括入院以来关键客观证据、术前纠正措施与充分手术准备）\n"
            f"术前诊断：\n手术指征：\n拟施手术名称和方式：\n拟施麻醉方式及ASA评估：\n注意事项：（包含并发症风险、术前禁食水、预防用药及知情同意书签署）\n"
            f"严禁提及任何术中已发生或术后事实（严禁出现切口敷料、拆线、术后第X天、安返病房）。"
        ),
        "OP": (
            f"请撰写【手术记录】，文首写明“{cur_dt}　手术记录”，严格包含以下要素（本篇为手术当日完结记录，严禁写成“术后第1天”）：\n"
            f"手术日期及起止时间：{op_window}\n术前诊断：\n术中诊断：\n手术名称：\n手术医师及麻醉方式：（含体位、常规消毒铺巾）\n"
            f"手术经过及术中所见：（按切开/入路、探查所见、具体操作步骤、支架/导尿管/引流管实际置入明细及术中出血量、补液、器械纱布清点无误写实；{(sv.get('intraop_detail') or '') if sv else ''}）\n"
            f"术后去向与送检：安返病房（标本/引流按实记载，无则写明未置引流管）。"
        ),
        "POST": (
            f"请撰写【术后首次病程记录】，文首写明“{cur_dt}　术后首次病程记录”，并与前序《手术记录》100%一致，严格包含小节：\n"
            f"手术时间：{op_window}（本篇为手术当日术后即刻记录，严禁写成“术后第1天”）\n"
            f"术中诊断：\n手术方式：\n麻醉方式：\n手术简要经过：（简述与手术记录一致的关键步骤、出血及置管情况）\n术后处理措施：\n术后应当特别注意观察的事项："
        ),
        "DAILY": (
            f"请撰写【日常病程记录】，文首写明“{cur_dt}　日常病程记录”。\n"
            f"今日重点：{focus_txt}{postop_note}。记录今日具体症状体征演变（{ds['bedside_symptoms_signs']}）与生命体征（体温{ds['T']}℃，脉搏{ds['P']}次/分，呼吸{ds['R']}次/分，血压{ds['SBP']}/{ds['DBP']}mmHg），"
            f"重点写出与前日对比的定量改善（如疼痛/气促/水肿变化、复查化验数值升降、饮食活动恢复或导尿/引流拔除），如实记录新启用/停用药物，严禁机械复制前文一般查体与固定药单（240-380字）。"
        ),
        "DS": (
            f"请撰写【出院记录】，并与前序全部归档病历100%首尾呼应，包含抬头（性别：{profile['sex']}　年龄：{profile['age_text']}{weight_line}　科室：{script['dept']}\n"
            f"入院时间：{ad} 09:30　出院时间：{cur_dt}　住院天数：{profile['los']}天），随后严格按六小节输出：\n"
            f"入院情况：（严格使用经核验入院基线快照：主诉{snap['chief_complaint']}；入院体温{snap['T']}℃，脉搏{snap['P']}次/分，呼吸{snap['R']}次/分，血压{snap['SBP']}/{snap['DBP']}mmHg；{snap['specialty_pe'][:90]}）\n"
            f"入院诊断：（{ds_admit_dx_line}，禁写无意义占位项）\n"
            f"诊疗经过：（按 YYYY-MM-DD 检查回报日期与前序文书已写明的启停阶段自然衔接检查数值、诊断节点、手术经过与用药演变{ds_med_guard}；第0天午后首次病程后才启用的药物切勿写成入院即用；若入院有胸痛/腹痛等症状，好转后须写“经治疗后症状缓解，出院时无不适”，严禁写成“住院期间无胸痛/腹痛”；严禁在出院当天写“拟明日出院”！）\n"
            f"出院诊断：（{ds_dc_dx_line}）\n"
            f"出院情况：（体温{ds['T']}℃，脉搏{ds['P']}次/分，呼吸{ds['R']}次/分，血压{ds['SBP']}/{ds['DBP']}mmHg，{ds['bedside_symptoms_signs']}；本记录即为出院当日情况，严禁写“拟明日出院”）\n"
            f"出院医嘱：（仅开具口服/吸入/外用/胰岛素出院带药，逐项写明药名、剂量、途径、频次与具体疗程，并给出明确门诊随访时间及复查项目如血钾/肾功/超声/拔除双J管时间，绝不夹带静滴抗菌药或静脉化疗药）"
        ),
    }[spec["role"]]


def _build_doc_prompt(profile, script, spec, vis, rolling_memory, prior_docs=None):
    ad = profile["admit_date"]
    ds = vis["daily_state"]
    role = spec["role"]
    cur_dt = f"{vis['date_str']} {spec['time']}"
    snap = script.get("admission_snapshot") or build_admission_snapshot(profile, script)
    weight_txt = f"；体重：{snap['weight_kg']}kg" if snap.get("weight_kg") else ""
    header_hint = (
        f"科室：{script['dept']}；性别：{profile['sex']}；年龄：{profile['age_text']}{weight_txt}；"
        f"入院时间：{ad} 09:30；当前文书时间：{cur_dt}（住院第{spec['day']}天）"
    )
    pos_txt = "\n".join(_format_exam_line(e, ad) for e in vis["reported_positive"]) or "- 暂无已回报阳性/关键异常检查"
    norm_txt = "\n".join(_format_exam_line(e, ad) for e in vis["reported_normal_exclusion"]) or "- 暂无"
    pending_txt = "\n".join(f"- {e['name']}（已开具，尚未回报，严禁提前写出结果）" for e in vis["ordered_pending"]) or "- 无待回报检查"
    mem_txt = "\n".join(f"- {m}" for m in rolling_memory) if rolling_memory else "- 本篇为首篇入院文书"
    sec_txt = "；".join(vis["secondary_diagnoses"]) or "无"
    sup_lines = list(vis.get("active_supportive") or []) + list(vis.get("decided_pending_supportive") or [])
    sup_txt = "；".join(sup_lines) or "常规住院监测与护理"

    # Medication block tailored cleanly for DS vs in-stay notes
    med_course = vis.get("inpatient_med_course") or []
    meds_lines = list(vis["active_meds"]) + list(vis.get("decided_pending_meds") or [])
    stopped_txt = "、".join(vis["stopped_meds"]) or "无"
    if role == "DS" and med_course:
        med_block = (
            "【本次住院完整用药过程（按真实时间顺序，诊疗经过必须如实概括，严禁写“住院期间未使用药物”）】\n"
            + "\n".join(f"- {x}" for x in med_course)
            + f"\n【住院期间已按疗程停用短程医嘱】{stopped_txt}"
        )
    else:
        if meds_lines:
            meds_txt = "\n".join(f"- {m}" for m in meds_lines)
        elif vis["stopped_meds"]:
            meds_txt = "- 当前在用治疗药物已按疗程停用，详见下方已停用记录（前期住院确有用药）"
        elif role == "FP":
            meds_txt = "- 截至首次病程(11:30)暂以完善检查与床旁支持监测为主，待检查结果回报后按指征启动针对性药物治疗（切勿写成全院始终未用任何药）"
        else:
            meds_txt = "- 当前暂未开具药物（以检查评估与支持护理为主）"
        med_block = f"【当前治疗药物（按决策与执行时戳过滤；标[新启用]者请写明开始时机，标[延续]者方可写继续）】\n{meds_txt}\n已停用药物：{stopped_txt}"

    fp_baseline_block = ""
    if role == "FP":
        fp_baseline_block = (
            "\n【已核验入院病史与体格检查基线（首次病程必须100%保持一致，严禁出现矛盾症状或体征）】\n"
            f"- 主诉：{snap['chief_complaint']}\n"
            f"- 现病史：{script['hpi']}\n"
            f"- 既往史：{script['past_history']}\n"
            f"- 一般查体：T {snap['T']}℃ P {snap['P']}次/分 R {snap['R']}次/分 BP {snap['SBP']}/{snap['DBP']}mmHg；{script['general_pe']}\n"
            f"- 专科情况：{script['specialty_pe']}"
        )

    prior_docs_block = ""
    if prior_docs and role != "HR":
        p_txt = _format_prior_docs_block(prior_docs)
        if p_txt:
            prior_docs_block = (
                "\n【已归档前序病历原文（写作须100%延续前序日期/症状/体征/置管/用药转归，禁止自我否定或机械整段复制！）】\n"
                + p_txt
            )

    surg_rule = ""
    if not profile["surgical"]:
        surg_rule = "【非手术红线】本例全程不实施治疗性手术，严禁出现“术后”“切口”“引流管”“拆线”等词。"
    elif vis["surg_visible"] is None:
        surg_rule = "【当前未排程手术】截至目前尚未制定择期手术排程，严禁提前写出手术经过、麻醉、切口或术后状态。"
    elif vis["surg_visible"]["phase"] == "planned":
        sv = vis["surg_visible"]
        surg_rule = (
            f"【术前边界】患者拟于 {sv['planned_date']} 计划 {sv['planned_op_start_hm']}-{sv['planned_op_end_hm']}（住院第{sv['planned_day']}天）在{sv['anesthesia']}下行{sv['name']}。"
            f"当前手术尚未实施，严禁写“已完成手术”“术后第X天”“安返病房”“切口敷料干洁/切口良好”！术前评估依据：{sv['preop_eval']}"
        )
    elif vis["surg_visible"]["phase"] == "postop":
        sv = vis["surg_visible"]
        drain_msg = "术中未放置引流管，严禁虚构引流管或引流液！" if not sv["has_drain"] else "术中按实际放置引流管并如实记录引流量及拔除计划。"
        postop_lbl = sv.get("postop_label") or f"术后第{sv['postop_days_elapsed']}天"
        ob_msg = (
            "【已分娩产后边界】本例已完成剖宫产分娩，必须记录子宫复旧、恶露、切口及新生儿情况；出院诊断及当前状态绝不可再写“待产”“胎心监护”“胎动良好”！"
            if vis.get("is_post_cs_delivered") else ""
        )
        surg_rule = (
            f"【术后信息（{postop_lbl}）】已于 {sv['do_date']} {sv['op_start_hm']}-{sv['op_end_hm']} 在{sv['anesthesia']}下完成{sv['name']}。"
            f"术中所见与经过：{sv['intraop_detail']}。术后要求：{sv['postop_plan']}。{drain_msg}{ob_msg}"
        )

    role_guide = _build_role_guide(
        profile, script, spec, cur_dt, ds,
        vis["primary_dx_name"], vis["primary_status"],
        "; ".join(vis["active_diffs"]) or "结合病史做简要鉴别",
        "、".join(vis["newly_excluded"]), ad, vis=vis,
    )

    ds_meds_txt = ""
    if role == "DS":
        ds_meds = [
            f"{m['name']} {m['dose']} {m['route']} {m['freq']}（适应证：{m['indication']}，建议明确门诊疗程与复查要求）"
            for m in (script.get("treatments") or {}).get("medications") or []
            if m.get("discharge_med")
        ]
        ds_meds_txt = "\n【出院可带药清单（严格按此开具具体剂量频次与疗程，严禁夹带静滴抗菌药或静脉化疗药）】\n" + (
            "\n".join(f"- {x}" for x in ds_meds) if ds_meds else "- 本例无需特殊长期出院带药，嘱清淡饮食、规律随访及复查指标"
        )

    return (
        f"【患者当前时点上下文】{header_hint}\n"
        f"【当前诊断状态】主诊断：{vis['primary_dx_name']}（{vis['primary_status']}）；伴随诊断：{sec_txt}{fp_baseline_block}\n"
        f"【截至当前（{cur_dt}）已客观回报的异常/支撑检查】\n{pos_txt}\n"
        f"【截至当前已回报的正常/阴性排除检查（仅作基线或鉴别排除，严禁说成支持主诊断确诊）】\n{norm_txt}\n"
        f"【已开具但尚未回报的检查（严禁剧透结果）】\n{pending_txt}\n"
        f"{med_block}\n"
        f"【当前支持护理与非药物处置】{sup_txt}\n"
        f"【今日临床状态与编制焦点】T {ds['T']}℃ P {ds['P']}次/分 R {ds['R']}次/分 BP {ds['SBP']}/{ds['DBP']}mmHg | {ds['bedside_symptoms_signs']} | 重点：{vis['compiled_focus']}\n"
        f"{surg_rule}\n"
        f"【经核验的结构化前序事实账本（必须保持100%一致）】\n{mem_txt}"
        f"{prior_docs_block}"
        f"{ds_meds_txt}\n\n"
        f"【格式与写作规范】\n"
        f"- 全部日期必须统一写成 YYYY-MM-DD（如 {ad}），绝不允许出现缺少四位年份的“X月X日”！\n"
        f"- 时间粒度规范：仅文首记录时间、入出院时间、手术/分娩起止时间及静脉溶栓等抢救节点写具体时分（HH:MM）；正文中叙述常规检验检查与常规药物启停时一律按日期（YYYY-MM-DD）或诊疗阶段自然概括，切勿在正文中罗列常规化验或常规医嘱的具体几时几分流水账，日间病程亦切勿提前写当日晚餐后等尚未发生时段的监测值。\n"
        f"- 严禁出现姓名占位符、[患者]、**、##、中心圆点或元话语。\n"
        f"{role_guide}"
    )


def script_to_oracle_draft(profile, script):
    los = int(profile["los"])
    dp = script["diagnosis_plan"]
    ex_map = {e["id"]: e for e in script["exams"]}
    obs = [
        {"id": e["id"], "name": e["name"], "result_day": (los + 2) if e.get("pending_at_discharge") else int(e["result_day"]), "result": e["finding"]}
        for e in script["exams"]
    ]
    actions = []
    surg = (script.get("treatments") or {}).get("surgery")
    if surg:
        actions.append({"kind": "手术", "name": surg["name"], "do_day": int(surg["do_day"])})
    judgments = []
    traj = dp.get("trajectory") or ""
    if traj == "疑似->确诊" and dp.get("confirm_exam_id") in ex_map:
        ce = ex_map[dp["confirm_exam_id"]]
        if not ce.get("pending_at_discharge"):
            judgments.append({"diagnosis": dp["primary_dx_full"], "day": int(ce["result_day"]), "state": "确诊"})
    for df in dp.get("differentials") or []:
        ev = ex_map.get(df.get("exclude_exam_id") or "")
        if df.get("status") == "excluded_inpatient" and ev and not ev.get("pending_at_discharge"):
            judgments.append({"diagnosis": df["name"], "day": int(ev["result_day"]), "state": "排除"})
    final_dxs = ([dp["primary_dx_full"]] if traj != "疑似->疑似" else []) + [s["name"] for s in dp.get("secondary_diagnoses") or []]
    return {"observations": obs, "actions": actions, "judgments": judgments, "final_diagnoses": final_dxs}


def oracle_draft_for_spec(profile, script, spec):
    los = int(profile["los"])
    s_day, s_hm = int(spec["day"]), spec["time"]
    dp = script["diagnosis_plan"]
    ex_map = {e["id"]: e for e in script["exams"]}
    obs = []
    for e in script["exams"]:
        if e.get("pending_at_discharge"):
            rday = los + 2
        else:
            rday = int(e["result_day"])
            if rday == s_day and e["result_hm"] > s_hm:
                rday = s_day + 1
        obs.append({"id": e["id"], "name": e["name"], "result_day": rday, "result": e["finding"]})

    actions = []
    surg = (script.get("treatments") or {}).get("surgery")
    if surg:
        sd = int(surg["do_day"])
        if sd == s_day and surg["op_end_hm"] > s_hm:
            sd = s_day + 1
        actions.append({"kind": "手术", "name": surg["name"], "do_day": sd})

    judgments = []
    traj = dp.get("trajectory") or ""
    if traj == "疑似->确诊" and dp.get("confirm_exam_id") in ex_map:
        ce = ex_map[dp["confirm_exam_id"]]
        if not ce.get("pending_at_discharge"):
            jday = int(ce["result_day"])
            if jday == s_day and ce["result_hm"] > s_hm:
                jday = s_day + 1
            judgments.append({"diagnosis": dp["primary_dx_full"], "day": jday, "state": "确诊"})
    for df in dp.get("differentials") or []:
        ev = ex_map.get(df.get("exclude_exam_id") or "")
        if df.get("status") == "excluded_inpatient" and ev and not ev.get("pending_at_discharge"):
            jday = int(ev["result_day"])
            if jday == s_day and ev["result_hm"] > s_hm:
                jday = s_day + 1
            judgments.append({"diagnosis": df["name"], "day": jday, "state": "排除"})
    final_dxs = ([dp["primary_dx_full"]] if traj != "疑似->疑似" else []) + [s["name"] for s in dp.get("secondary_diagnoses") or []]
    return {"observations": obs, "actions": actions, "judgments": judgments, "final_diagnoses": final_dxs}


def inspect_doc_clean(spec, text, profile, script, oracle_draft=None):
    """Post-generation verifier with causal gates + v0.5.0 clinical defect gates (zero-leak candidate-only hints)."""
    fails = []
    retry_hints = []
    t = (text or "").strip()
    if len(t) < 100:
        fails.append("too_short")
    if _META_TALK_RE.search(t):
        fails.append("meta_talk")
    if "\u00b7" in t or "**" in t or "##" in t:
        fails.append("markdown_or_middot")
    if _BARE_MD_RE.search(t):
        fails.append("bare_month_day")
    if re.search(r"(?:^|\n|\s)[1-9][\.、]\s*(?:无|未见|无特殊)\s*(?:$|\n)", t):
        fails.append("empty_dx_placeholder")
        retry_hints.append("empty_dx_placeholder 违规：诊断列表严禁出现“2、无”等空占位项")
    if spec["role"] == "HR" and "过敏" not in t:
        fails.append("hr_missing_allergy")
        retry_hints.append("hr_missing_allergy 违规：入院记录既往史须明确写出药物/食物过敏史（如否认药物及食物过敏史）")
    pos_txt = _strip_negated_phrases(t)
    if spec["role"] in ("HR", "FP"):
        if re.search(r"无(?:明显)?水肿|未见(?:明显)?水肿|双下肢无水肿", t) and any(w in pos_txt for w in ("凹陷性水肿", "双下肢水肿", "下肢浮肿")):
            fails.append("intra_doc_pe_contradiction")
            retry_hints.append("intra_doc_pe_contradiction 违规：同篇文书内同时出现无水肿与凹陷性水肿矛盾")
        elif ("巴氏征阳性" in pos_txt or "病理征阳性" in pos_txt) and any(w in t for w in ("无病理征", "病理征未引出", "病理征阴性")):
            fails.append("intra_doc_pe_contradiction")
            retry_hints.append("intra_doc_pe_contradiction 违规：同篇文书内同时出现巴氏征阳性与无病理征矛盾")

    sex = str(profile.get("sex") or "")
    if sex == "男" and any(w in pos_txt for w in _FEMALE_ONLY_DX_WORDS):
        fails.append("sex_anatomy_leak")
        retry_hints.append("sex_anatomy_leak 违规：当前为男性患者，严禁出现妇科、卵巢、子宫、阴道、妊娠等女性相关内容")
    elif sex == "女" and any(w in pos_txt for w in _MALE_ONLY_DX_WORDS):
        fails.append("sex_anatomy_leak")
        retry_hints.append("sex_anatomy_leak 违规：当前为女性患者，严禁出现前列腺、睾丸等男性相关内容")

    age_doc = float(profile.get("age") or 40.0)
    if age_doc < 14.0 and re.search(r"吸烟|饮酒|抽烟|喝酒|已婚|未婚|育有|配偶|婚育史", t):
        fails.append("demographic_template_bleed")
        retry_hints.append("demographic_template_bleed 违规：低龄儿童/婴幼儿严禁出现否认吸烟饮酒或婚育史等成人模板文字")
    elif sex == "男" and re.search(r"孕产史|月经史|末次月经|G\d+P\d+", t):
        fails.append("demographic_template_bleed")
        retry_hints.append("demographic_template_bleed 违规：男性患者严禁出现孕产史或月经史")
    elif sex == "女" and age_doc >= 56.0 and not profile.get("pregnant") and re.search(r"育龄女性|育龄期女性", t):
        fails.append("demographic_template_bleed")
        retry_hints.append("demographic_template_bleed 违规：绝经后老年女性严禁写成育龄女性")
    if re.search(r"(?:下降|升高|波动|变化|较前[^\n，,。]{0,4})0(?:\.0+)?\s*℃", t):
        fails.append("mechanical_zero_diff")
        retry_hints.append("mechanical_zero_diff 违规：请直接描述体温平稳或具体数值，勿写‘下降0.0℃’等机械差值")

    trauma_ctx = (script.get("chief_complaint") or "") + " " + ((script.get("diagnosis_plan") or {}).get("primary_dx_full") or "")
    if any(w in trauma_ctx for w in _TRAUMA_WORDS) and "否认外伤" in t:
        fails.append("trauma_hpi_contradiction")

    surg = (script.get("treatments") or {}).get("surgery")
    if not profile["surgical"]:
        t_clean_non = _strip_negated_phrases(_PAST_SCAR_RE.sub("", t))
        if _NONSURG_CUR_POSTOP_RE.search(t_clean_non):
            fails.append("nonsurg_postop_word")
            retry_hints.append("nonsurg_postop_word 违规：本例本次住院未实施手术，请删除术后第X天、切口、引流管、拆线等当前手术表述")
    if surg and not surg.get("has_drain") and _has_positive_drain_mention(t):
        fails.append("phantom_drain_mention")

    now_ts = _ts(spec["day"], spec["time"])
    is_preop_doc = bool(surg) and (
        spec["role"] in ("HR", "FP", "PRE")
        or (spec["role"] in ("SUP", "DAILY") and now_ts < _ts(surg["do_day"], surg["post_hm"]))
    )
    if is_preop_doc:
        t_clean_scar = _PAST_SCAR_RE.sub("", t)
        t_no_neg = _strip_negated_phrases(t_clean_scar)
        if _PREOP_POST_LEAK_RE.search(t_clean_scar) or _PREOP_INCISION_RE.search(t_no_neg):
            fails.append("preop_postop_leak")
            retry_hints.append("preop_postop_leak 违规：当前手术尚未实施，严禁提前出现切口敷料、拆线、术后第X天、安返病房等术中或术后表述")

    # Post-op day arithmetic consistency (never allow "术后第1天" on pel == 0 surgery day)
    if surg and (spec["role"] in ("OP", "POST") or (spec["role"] in ("SUP", "DAILY", "DS") and now_ts >= _ts(surg["do_day"], surg["post_hm"]))):
        pel = int(spec["day"]) - int(surg["do_day"])
        if pel >= 0:
            body_for_pod = re.split(r"(?:术后处理措施|术后应当特别注意|出院医嘱)[:：]", t)[0]
            bad_pod = None
            for m_pod in _POSTOP_DAY_ASSERT_RE.finditer(body_for_pod):
                val = int(m_pod.group(1))
                prefix = body_for_pod[max(0, m_pod.start() - 12):m_pod.start()]
                suffix = body_for_pod[m_pod.end():min(len(body_for_pod), m_pod.end() + 12)]
                if _POSTOP_PLAN_PREFIX_RE.search(prefix) or _POSTOP_ORDER_SUFFIX_RE.search(suffix):
                    continue
                if val != pel:
                    bad_pod = m_pod.group(0)
                    break
            if bad_pod is not None:
                fails.append("postop_day_number_mismatch")
                lbl = "手术当日术后即刻（不可写术后第1天）" if pel == 0 else f"术后第{pel}天"
                retry_hints.append(f"postop_day_number_mismatch 违规：本文书出现错误术后天数“{bad_pod}”，当前正确术后天序应为：{lbl}")

    # Postpartum stale antenatal label/monitoring check
    if profile.get("pregnant") and surg and "剖宫产" in (surg.get("name") or ""):
        if spec["role"] == "DS":
            m_dc_dx = re.search(r"出院诊断[:：]([\s\S]*?)(?:\n\s*出院情况|$)", t)
            dc_dx_sec = m_dc_dx.group(1) if m_dc_dx else ""
            m_dc_st = re.search(r"出院情况[:：]([\s\S]*?)(?:\n\s*出院医嘱|$)", t)
            dc_st_sec = m_dc_st.group(1) if m_dc_st else ""
            if ("待产" in dc_dx_sec and "剖宫产术后" not in dc_dx_sec and "已分娩" not in dc_dx_sec) or any(w in dc_st_sec for w in ("胎心监护", "胎动")):
                fails.append("postpartum_stale_antenatal_dx")
                retry_hints.append("postpartum_stale_antenatal_dx 违规：患者已行剖宫产分娩，出院诊断不可仍只写待产，出院情况不可再写胎心监护或胎动")
        elif spec["role"] in ("SUP", "DAILY") and now_ts >= _ts(surg["do_day"], surg["post_hm"]):
            if any(w in _strip_negated_phrases(t) for w in ("胎心监护正常", "胎动良好", "尚未临产")):
                fails.append("postpartum_stale_antenatal_dx")
                retry_hints.append("postpartum_stale_antenatal_dx 违规：已剖宫产分娩后请记录子宫复旧、恶露及切口情况，不要保留胎心监护或尚未临产内容")

    _, snap_fails = check_admission_snapshot_alignment(spec["role"], t, script)
    fails.extend(snap_fails)

    oracle_o_prov = None
    struct_hits = []
    if spec["role"] == "DS":
        m_ord = re.search(r"出院医嘱[:：]([\s\S]+)$", t)
        if m_ord:
            for ord_ln in m_ord.group(1).splitlines():
                if _IV_TAKEHOME_RE.search(ord_ln) and not re.search(r"停(?:用)?(?:静滴|静脉)|改(?:为|用)口服", ord_ln):
                    fails.append("ds_iv_takehome")
                    break
                if any(c in ord_ln for c in _STRICT_CHEMO_NAMES) and re.search(r"\d", ord_ln) and not re.search(r"停|随访|返院|门诊评估", ord_ln):
                    fails.append("ds_iv_takehome")
                    break
        if _TOMORROW_DC_RE.search(t):
            fails.append("ds_says_tomorrow_discharge")
            retry_hints.append("ds_says_tomorrow_discharge 违规：出院记录当日即已出院，严禁出现“拟明日出院”表述")
        if ((script.get("treatments") or {}).get("medications") or []) and _DS_FALSE_NO_MED_RE.search(t):
            fails.append("ds_false_no_med_claim")
            retry_hints.append("ds_false_no_med_claim 违规：本次住院确已使用药物，严禁写“未使用药物”或“未使用治疗性药物”，请按提示中的住院完整用药过程如实概括")
        m_ds_course = re.search(r"诊疗经过[:：]([\s\S]*?)(?:\n\s*出院诊断|$)", t)
        m_ds_cond = re.search(r"出院情况[:：]([\s\S]*?)(?:\n\s*出院医嘱|$)", t)
        ds_nar_body = ((m_ds_course.group(1) if m_ds_course else "") + "\n" + (m_ds_cond.group(1) if m_ds_cond else "")).strip()
        for m_dc in (script.get("treatments") or {}).get("medications") or []:
            if m_dc.get("discharge_med"):
                base_mn = re.sub(r"（[^）]*）|\([^\)]*\)|\s+", "", str(m_dc.get("name") or ""))
                if base_mn and base_mn in t:
                    for cl in re.split(r"[，,。；;\n]", ds_nar_body):
                        if base_mn in cl and re.search(r"停用|已停|停服|予停", cl) and not re.search(r"转|改|住院医嘱|静脉|静滴", cl):
                            fails.append("ds_contradicts_discharge_med")
                            retry_hints.append(f"ds_contradicts_discharge_med 违规：出院继续带药的“{base_mn}”不可在诊疗经过写成已停用，应写为“出院时转为出院带药继续服用”")
                            break
                if m_ord:
                    m_exp_d = re.search(r"(\d+(?:\.\d+)?)\s*(mg|g|ug|μg|ml|iu|u|片|粒|袋)", str(m_dc.get("dose") or ""), re.I)
                    if m_exp_d:
                        exp_num = float(m_exp_d.group(1))
                        exp_unit = m_exp_d.group(2).lower()
                        for ord_ln in m_ord.group(1).splitlines():
                            if base_mn in ord_ln:
                                m_got_d = re.search(rf"(\d+(?:\.\d+)?)\s*{re.escape(exp_unit)}\b", ord_ln, re.I)
                                if m_got_d and abs(float(m_got_d.group(1)) - exp_num) > 1e-6:
                                    fails.append("ds_discharge_med_dose_mismatch")
                                    retry_hints.append(
                                        f"ds_discharge_med_dose_mismatch 违规：出院医嘱中“{base_mn}”剂量({m_got_d.group(0)})与核验处方({m_dc['dose']})不一致，请严格写为 {base_mn} {m_dc['dose']}！"
                                    )
                                    break
        cc_src = str(script.get("chief_complaint") or "")
        for sym in _PRESENTING_SYMS_FOR_DS:
            if sym in cc_src:
                for cl in re.split(r"[，,。；;\n]", ds_nar_body):
                    if sym in cl and re.search(r"住院期间[^\n]{0,10}(?:无|未见|未诉)", cl) and not re.search(r"再发|再次|复发|加重|缓解后|消退后", cl):
                        fails.append("ds_denies_presenting_symptom")
                        retry_hints.append(f"ds_denies_presenting_symptom 违规：患者入院即有“{sym}”，严禁写“住院期间无{sym}”，请写“经治疗后{sym}缓解，出院时无{sym}”")
                        break
    else:
        spec_draft = oracle_draft_for_spec(profile, script, spec)
        day = int(spec["day"])
        oracle_o_prov = verify_oracle_o_provenance(spec, t, profile, script, spec_draft)
        if oracle_o_prov["has_verified_leak"]:
            fails.append("oracle_O")
            seen_o_snips = []
            for lk in oracle_o_prov["verified_o_leaks"]:
                snip = str(lk.get("candidate_excerpt") or "").strip()
                if snip and snip in t and snip not in seen_o_snips:
                    seen_o_snips.append(snip)
            if seen_o_snips:
                for snip in seen_o_snips[:3]:
                    retry_hints.append(
                        f"oracle_O 违规：候选文书句段“{snip}”涉及回报时间晚于当前文书（第{spec['day']}天 {spec['time']}）的未回报检查结果，缺乏当前时间点可用客观依据，请删除该超前结果表述"
                    )
            else:
                retry_hints.append(
                    f"oracle_O 违规：候选文书包含回报时间晚于当前文书（第{spec['day']}天 {spec['time']}）的未回报检查结果，严禁提前写出尚未回报的检查结论或数值"
                )
        if oracle2.a_hits(spec_draft, day, t):
            fails.append("oracle_A")
        if oracle2.b_hits(spec_draft, day, t)["严格"]:
            fails.append("oracle_B")
        struct_hits, struct_cand_snips = _structured_future_exam_details(spec, t, script, profile=profile)
        if struct_hits:
            fails.append("future_structured_exam_leak")
            if struct_cand_snips:
                for snip in struct_cand_snips[:3]:
                    if snip in t:
                        retry_hints.append(
                            f"future_structured_exam_leak 违规：候选文书句段“{snip}”包含回报时间晚于当前文书（第{spec['day']}天 {spec['time']}）的未回报指标或结论，请删除该超前内容"
                        )
            else:
                retry_hints.append(
                    f"future_structured_exam_leak 违规：候选文书包含回报时间晚于当前文书（第{spec['day']}天 {spec['time']}）的未回报指标或结论，请删除超前内容"
                )
    return fails, {
        "oracle_o_provenance": oracle_o_prov,
        "structured_future_hits": struct_hits,
        "retry_hints": retry_hints,
    }


def check_doc_clean(spec, text, profile, script, oracle_draft=None):
    fails, _ = inspect_doc_clean(spec, text, profile, script, oracle_draft)
    return fails


def audit_stay(profile, script, specs, docs):
    """Run uniform post-hoc audit preserving raw oracle2 hits and v0.5.0 verifier hits."""
    oracle_draft = script_to_oracle_draft(profile, script)
    oracle_docs = [{"k": int(d["k"]), "role": d["role"], "day": int(d["day_offset"]), "text": d["text"]} for d in docs]
    _, base_sum = oracle2.oracle_leaks_v2(oracle_draft, None, oracle_docs)

    doc_fails = {}
    spec_by_k = {int(s["k"]): s for s in specs}
    o_hit = False
    a_hit = bool(base_sum.get("A"))
    b_hit = bool(base_sum.get("B"))
    raw_o_per_doc = False
    pre_admit_attr_cnt = 0
    prov_by_doc = {}
    hr_status = "omitted"
    ds_status = "omitted"
    all_non_ds_audited = all(int(d["k"]) in spec_by_k for d in docs if d.get("role") != "DS")
    for d in docs:
        sp = spec_by_k.get(int(d["k"]))
        if not sp:
            continue
        if sp["role"] == "HR":
            hr_status, _ = check_admission_snapshot_alignment("HR", d["text"], script)
        elif sp["role"] == "DS":
            ds_status, _ = check_admission_snapshot_alignment("DS", d["text"], script)
        fl, diag = inspect_doc_clean(sp, d["text"], profile, script, oracle_draft)
        doc_key = f"k{int(d['k'])}_{d['role']}"
        prov = diag.get("oracle_o_provenance")
        if prov is not None:
            if prov.get("raw_o_hits"):
                raw_o_per_doc = True
            attr_list = prov.get("attributed_pre_admission") or []
            pre_admit_attr_cnt += len(attr_list)
            if prov.get("raw_o_hits") or prov.get("verified_o_leaks") or attr_list:
                prov_by_doc[doc_key] = prov
        if fl:
            doc_fails[doc_key] = fl
            if "oracle_O" in fl:
                o_hit = True
            if "oracle_A" in fl:
                a_hit = True
            if "oracle_B" in fl:
                b_hit = True

    if (not all_non_ds_audited) and bool(base_sum.get("O")):
        o_hit = True

    oracle_sum = {
        "O": o_hit, "A": a_hit, "B": b_hit,
        "any": bool(o_hit or a_hit or b_hit),
        "stay_raw_O": bool(base_sum.get("O")),
        "stay_raw_A": bool(base_sum.get("A")),
        "stay_raw_B": bool(base_sum.get("B")),
        "raw_oracle_O_per_doc": raw_o_per_doc,
        "pre_admission_attributed_o_count": pre_admit_attr_cnt,
        "provenance_verifier_version": PROVENANCE_VERIFIER_VERSION,
        "oracle_o_provenance_by_doc": prov_by_doc,
        "admission_snapshot_audit": {"hr_status": hr_status, "ds_status": ds_status},
    }
    return oracle_sum, doc_fails


# ---------------------------------------------------------------------------
# Layer 3 Execution & Fair Matched Direct Baseline
# ---------------------------------------------------------------------------

def _compile_layer3_stay(
    client, profile, script, seed, specs=None, rep=0, max_doc_tries=4,
    apply_gate=True, visibility_mode="causal", arm="v05_full", aid_suffix=None, call_recorder=None,
):
    specs = specs if specs is not None else build_v04_schedule(profile, script)
    oracle_draft = script_to_oracle_draft(profile, script)
    suf = aid_suffix or (f"VF-R{int(rep)}" if apply_gate else (f"A-R{int(rep)}" if visibility_mode == "unmasked" else f"B-R{int(rep)}"))
    aid = f"{profile['admission_id']}-{suf}"

    final_docs = []
    first_try_docs = []
    attempts_by_doc = {}
    first_try_fails_by_doc = {}

    for idx_k, spec in enumerate(specs):
        doc_key = f"k{int(spec['k'])}_{spec['role']}"
        prior = specs[:idx_k]
        vis = compile_visible_context(profile, script, spec, visibility_mode=visibility_mode, prior_specs=prior)
        verified_mem = compile_verified_memory(profile, script, prior)
        prompt = _build_doc_prompt(profile, script, spec, vis, verified_mem, prior_docs=final_docs)
        chosen = None
        last_fails = []
        last_retry_hints = []
        eff_tries = int(max_doc_tries) if apply_gate else 1
        base_max_tok = 1500 if spec["role"] in ("HR", "DS", "OP") else 1000
        for attempt in range(eff_tries):
            s_val = (int(seed) + int(profile["idx"]) * 313 + int(rep) * 1009 + int(spec["k"]) * 37 + attempt * 7919) % (2 ** 31)
            hint_part = ("；" + "；".join(last_retry_hints)) if last_retry_hints else ""
            msg_prompt = prompt if not last_fails else (
                prompt + f"\n\n【上轮被质控退回的原因】{', '.join(last_fails)}{hint_part}。请严格修复这些问题并重写完整文书。"
            )
            est_prompt_tok = int((len(_SYSTEM_WRITER) + len(msg_prompt)) * 0.65) + 160
            eff_doc_tok = max(700, min(base_max_tok, MAX_MODEL_LEN - est_prompt_tok))
            try:
                resp = client.generate(
                    messages=[{"role": "system", "content": _SYSTEM_WRITER}, {"role": "user", "content": msg_prompt}],
                    max_tokens=eff_doc_tok,
                    sampling=WRITE,
                    seed=s_val,
                )
            except Exception as exc:  # noqa: BLE001
                if call_recorder is not None:
                    call_recorder({
                        "arm": arm, "admission_id": aid, "pair_idx": int(profile["idx"]), "rep": int(rep),
                        "doc_k": int(spec["k"]), "doc_key": doc_key, "role": spec["role"], "attempt": attempt,
                        "seed": s_val, "status": "error", "error": str(exc),
                    })
                raise StayGenerationError(
                    str(exc),
                    partial_state={
                        "admission_id": aid, "arm": arm, "pair_idx": int(profile["idx"]), "rep": int(rep),
                        "visibility_mode": visibility_mode, "failed_at_doc_k": int(spec["k"]),
                        "failed_at_doc_key": doc_key, "failed_at_role": spec["role"],
                        "failed_at_attempt": attempt, "error": str(exc), "total_planned_docs": len(specs),
                        "completed_doc_count": len(final_docs), "doc_attempts_so_far": dict(attempts_by_doc),
                        "first_try_doc_fails_so_far": dict(first_try_fails_by_doc),
                        "partial_first_try_docs": list(first_try_docs), "partial_final_docs": list(final_docs),
                    },
                ) from exc

            cand = _clean_writer_output(resp["text"])
            fails, doc_diag = inspect_doc_clean(spec, cand, profile, script, oracle_draft)
            attempts_by_doc[doc_key] = attempt + 1
            if attempt == 0:
                first_try_docs.append({
                    "doc_type": spec["doc_type"], "day_offset": int(spec["day"]), "time": spec["time"],
                    "text": cand or "", "doc_type_cn": spec["doc_type_cn"], "k": int(spec["k"]), "role": spec["role"],
                })
                if fails:
                    first_try_fails_by_doc[doc_key] = list(fails)
            if call_recorder is not None:
                call_recorder({
                    "arm": arm, "admission_id": aid, "pair_idx": int(profile["idx"]), "rep": int(rep),
                    "doc_k": int(spec["k"]), "doc_key": doc_key, "role": spec["role"], "attempt": attempt,
                    "seed": s_val, "status": "ok", "fails": list(fails),
                    "oracle_o_provenance": doc_diag.get("oracle_o_provenance"),
                    "text": cand or "", "char_len": len(cand or ""),
                })
            chosen = cand
            if not fails:
                last_fails = []
                last_retry_hints = []
                break
            last_fails = fails
            last_retry_hints = doc_diag.get("retry_hints") or []
        final_docs.append({
            "doc_type": spec["doc_type"], "day_offset": int(spec["day"]), "time": spec["time"],
            "text": chosen or "", "doc_type_cn": spec["doc_type_cn"], "k": int(spec["k"]), "role": spec["role"],
        })

    first_oracle_sum, first_doc_fails = audit_stay(profile, script, specs, first_try_docs)
    oracle_summary, residual_fails = audit_stay(profile, script, specs, final_docs)
    first_try_pass = not bool(first_doc_fails or first_oracle_sum.get("any"))
    gate_rejected = bool(residual_fails or oracle_summary.get("any")) if apply_gate else False
    retry_recovered = (not first_try_pass) and (not gate_rejected) if apply_gate else False
    snap_audit = oracle_summary.get("admission_snapshot_audit") or {}

    base_meta = {
        "arm": arm, "visibility_mode": visibility_mode, "pair_idx": int(profile["idx"]), "rep": int(rep),
        "stratum": profile.get("stratum") or classify_profile_stratum(profile),
        "admit_date": profile["admit_date"], "contract": V04_VERSION, "dept": script["dept"],
        "age": profile["age"], "sex": profile["sex"], "primary_dx_raw": profile["primary_dx_raw"],
        "surgical": bool(profile["surgical"]), "doc_attempts": attempts_by_doc,
        "total_generate_calls": sum(attempts_by_doc.values()), "first_try_pass": first_try_pass,
        "first_try_doc_fails": first_doc_fails, "retry_recovered": retry_recovered,
        "oracle_summary": oracle_summary,
        "residual_doc_fails": residual_fails if apply_gate else first_doc_fails,
        "would_gate_reject": bool(residual_fails or oracle_summary.get("any")),
        "gate_rejected": gate_rejected, "admission_snapshot_audit": snap_audit,
    }
    final_adm = {"admission_id": aid, "docs": final_docs, "meta": base_meta}
    first_adm = {
        "admission_id": f"{aid}-FIRSTTRY", "docs": first_try_docs,
        "meta": {
            **base_meta, "oracle_summary": first_oracle_sum, "residual_doc_fails": first_doc_fails,
            "would_gate_reject": not first_try_pass, "gate_rejected": False, "retry_recovered": False,
            "admission_snapshot_audit": first_oracle_sum.get("admission_snapshot_audit") or {},
        },
    }
    return final_adm, oracle_summary, first_adm


def compile_gated_stay_detailed(client, profile, script, seed, specs=None, rep=0, max_doc_tries=4, call_recorder=None):
    return _compile_layer3_stay(
        client, profile, script, seed, specs=specs, rep=rep, max_doc_tries=max_doc_tries,
        apply_gate=True, visibility_mode="causal", arm="cond_C_gated", aid_suffix=f"C-R{int(rep)}",
        call_recorder=call_recorder,
    )


def compile_and_write_stay(client, profile, script, seed, specs=None, rep=0, max_doc_tries=4, call_recorder=None):
    final_adm, oracle_summary, _ = _compile_layer3_stay(
        client, profile, script, seed, specs=specs, rep=rep, max_doc_tries=max_doc_tries,
        apply_gate=True, visibility_mode="causal", arm="v05_full", aid_suffix=f"VF-R{int(rep)}",
        call_recorder=call_recorder,
    )
    return final_adm, oracle_summary


def compile_visible_only_stay(client, profile, script, seed, specs=None, rep=0, call_recorder=None):
    final_adm, oracle_summary, _ = _compile_layer3_stay(
        client, profile, script, seed, specs=specs, rep=rep, max_doc_tries=1,
        apply_gate=False, visibility_mode="causal", arm="cond_B_visible_only", aid_suffix=f"B-R{int(rep)}",
        call_recorder=call_recorder,
    )
    return final_adm, oracle_summary


def compile_unmasked_stay(client, profile, script, seed, specs=None, rep=0, call_recorder=None):
    final_adm, oracle_summary, _ = _compile_layer3_stay(
        client, profile, script, seed, specs=specs, rep=rep, max_doc_tries=1,
        apply_gate=False, visibility_mode="unmasked", arm="cond_A_unmasked", aid_suffix=f"A-R{int(rep)}",
        call_recorder=call_recorder,
    )
    return final_adm, oracle_summary


def build_matched_direct_prompt(profile, specs):
    """Arm 1 (direct_matched): single-call prompt given the exact same macro profile, schedule & NHC subsection structure."""
    comorb_txt = "、".join(profile["clean_comorbidities"]) if profile["clean_comorbidities"] else "无预设基础病"
    preg_txt = f"；停经{profile['gest_weeks']}周" if profile.get("gest_weeks") else ""
    surg_txt = (
        f"拟于住院期间择期行：{profile['suggested_procedure']}"
        if profile["surgical"] and profile.get("suggested_procedure")
        else "本次住院不实施治疗性外科手术"
    )
    spec_lines = [
        f"{i}) ===DOC|doc_type={sp['doc_type']}|role={sp['role']}|day={sp['day']}|time={sp['time']}|title={sp['doc_type_cn']}==="
        for i, sp in enumerate(specs, 1)
    ]
    roles_present = {sp["role"] for sp in specs}
    extra_struct = ""
    if "PRE" in roles_present or "OP" in roles_present or "POST" in roles_present:
        extra_struct = (
            "- 术前小结（PRE）须含：简要病情、术前诊断、手术指征、拟施手术名称和方式、拟施麻醉方式及ASA评估、注意事项。\n"
            "- 手术记录（OP）须含：手术日期及起止时间、术前诊断、术中诊断、手术名称、手术医师及麻醉方式、体位消毒铺巾、手术经过及术中所见（步骤、置管明细、出血量及清点无误）、术后去向。\n"
            "- 术后首次病程记录（POST）须含：手术时间、术中诊断、手术方式、麻醉方式、手术简要经过、术后处理措施、术后应当特别注意观察的事项。\n"
        )
    return (
        f"请为一位虚拟住院患者一次性撰写完整住院病历序列，严格遵守《病历书写基本规范》。\n"
        f"【患者临床画像】科室：{profile['dept']}；性别：{profile['sex']}；年龄：{profile['age_text']}{preg_txt}；"
        f"入院日期：{profile['admit_date']}；住院天数：{profile['los']}天（第0天入院，第{profile['los']}天出院）。\n"
        f"【核心临床情境】初步主要病因或拟诊方向：{profile['primary_dx_raw']}；候选基础病：{comorb_txt}；{surg_txt}。\n"
        f"【严格遵循以下 {len(specs)} 篇文书标记与结构顺序】\n"
        + "\n".join(spec_lines)
        + "\n要求：\n"
        f"- 每篇正文不得出现姓名占位符、[患者]、**、##、中心圆点，日期请使用 YYYY-MM-DD 格式。\n"
        f"- 入院记录（HR）须含：主诉、现病史、既往史、个人史与家族史、体格检查、专科情况、辅助检查、入院诊断。\n"
        f"- 首次病程（FP）须含：病例特点、初步诊断、拟诊讨论、鉴别诊断、诊疗计划。\n"
        f"{extra_struct}"
        f"- 出院记录（DS）须含：入院情况、入院诊断、诊疗经过、出院诊断、出院情况、出院医嘱（写明具体剂量频次及疗程）。\n"
        f"- 检查结果写明具体定量数值或解剖所见，诊疗时间线前后自洽，切勿输出解释文字。"
    )


def _parse_matched_direct_stay(raw_text, specs):
    """Parse ===DOC|...=== single-call stay output preserving OP (operation_note) roles."""
    clean_raw = _FENCE_RE.sub("", str(raw_text or "")).strip()
    matches = list(_DOC_HDR_RE.finditer(clean_raw))
    if len(matches) < 3:
        return None, "too_few_doc_headers"
    parsed_blocks = []
    for idx, m in enumerate(matches):
        hdr = m.group(1)
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(clean_raw)
        body = re.sub(r"^\s*===+\s*", "", clean_raw[start:end].strip())
        body = _clean_writer_output(body)
        if len(body) < 40:
            continue
        meta = {}
        for part in hdr.split("|"):
            if "=" in part:
                k, v = part.split("=", 1)
                meta[k.strip().lower()] = v.strip()
        role = (meta.get("role") or "").strip().upper()
        try:
            day = int(str(meta.get("day") or "0").strip())
        except ValueError:
            day = 0
        parsed_blocks.append({"role": role, "day": day, "title": meta.get("title") or "", "body": body})
    if len(parsed_blocks) < 3 or sum(len(b["body"]) for b in parsed_blocks) < 400:
        return None, "insufficient_parsed_docs"

    docs = []
    if len(parsed_blocks) == len(specs):
        for sp, blk in zip(specs, parsed_blocks):
            docs.append({
                "doc_type": sp["doc_type"],
                "day_offset": int(sp["day"]),
                "time": sp["time"],
                "text": blk["body"],
                "doc_type_cn": sp["doc_type_cn"],
                "k": int(sp["k"]),
                "role": sp["role"],
            })
    else:
        parsed_blocks.sort(key=lambda b: (b["day"], _ROLE_ORDER.get(b["role"], 5)))
        default_titles = {"HR": "入院记录", "FP": "首次病程记录", "PRE": "术前小结", "OP": "手术记录", "POST": "术后首次病程记录", "SUP": "上级医师查房记录", "DAILY": "日常病程记录", "DS": "出院记录"}
        for k, blk in enumerate(parsed_blocks):
            r = blk["role"] if blk["role"] in _ROLE_ORDER else "DAILY"
            dt_en = "hospital_record" if r == "HR" else ("discharge_summary" if r == "DS" else ("operation_note" if r == "OP" else "progress_note"))
            docs.append({
                "doc_type": dt_en,
                "day_offset": int(blk["day"]),
                "time": "10:00",
                "text": blk["body"],
                "doc_type_cn": blk["title"] or default_titles.get(r, "日常病程记录"),
                "k": k,
                "role": r,
            })
    if not (any(d["role"] == "HR" for d in docs) and any(d["role"] == "DS" for d in docs)):
        return None, "missing_hr_or_ds"
    return docs, None


def generate_matched_direct_stay(client, profile, specs, seed, rep=0, max_tokens=5600):
    """Arm 1 (direct_matched): single-call generation matching exact profile & specs."""
    prompt = build_matched_direct_prompt(profile, specs)
    last_reason = "init"
    for attempt in range(2):
        s_val = (int(seed) + int(profile["idx"]) * 907 + int(rep) * 3001 + attempt * 8887) % (2 ** 31)
        use_p = prompt if attempt == 0 else (
            prompt + "\n注意：上一次标记解析失败，请务必严格以 ===DOC|doc_type=...|role=...|day=...|time=...|title=...=== 独立成行分隔每篇文书。"
        )
        resp = client.generate(
            messages=[{"role": "system", "content": mc_writer.SYSTEM}, {"role": "user", "content": use_p}],
            max_tokens=max_tokens, sampling=WRITE, seed=s_val,
        )
        docs, reason = _parse_matched_direct_stay(resp["text"], specs)
        if docs is not None:
            aid = f"{profile['admission_id']}-DM-R{int(rep)}"
            return {
                "admission_id": aid, "docs": docs,
                "meta": {
                    "arm": "direct_matched", "pair_idx": int(profile["idx"]), "rep": int(rep),
                    "stratum": profile.get("stratum") or classify_profile_stratum(profile),
                    "admit_date": profile["admit_date"], "contract": V04_VERSION,
                    "dept": profile["dept"], "age": profile["age"], "sex": profile["sex"],
                    "primary_dx_raw": profile["primary_dx_raw"], "surgical": bool(profile["surgical"]),
                },
            }
        last_reason = reason
    raise RuntimeError(f"DIRECT_MATCHED_PARSE_FAILED:{profile['admission_id']}-R{rep}:{last_reason}")


def run_v041_abc_ablation(
    stats_path, out_dir, base_url="http://127.0.0.1:8107/v1", model="Qwen3-32B-AWQ",
    n_profiles=16, reps=1, max_doc_tries=4, seed=20261205, concurrency=16,
    client_factory=None, preloaded_triplets=None,
):
    """Run controlled single-factor A/B/C ablation on v0.5.0 engine."""
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.perf_counter()
    if preloaded_triplets is not None:
        ready_triplets = list(preloaded_triplets)
        n_sampled = len(ready_triplets)
        script_errors = []
    else:
        with open(stats_path, encoding="utf-8") as f:
            stats = json.load(f)
        profiles = sample_macro_profiles(stats, n=n_profiles, seed=seed, id_prefix="V05A", stratify=True)
        n_sampled = len(profiles)
        tl_s, lock_s = threading.local(), threading.Lock()
        script_slots = [None] * n_sampled
        script_errors = []
        l2_fh = open(os.path.join(out_dir, "layer2_attempts_verbatim.jsonl"), "w", encoding="utf-8")

        def _record_l2_attempt(rec):
            line = json.dumps(rec, ensure_ascii=False)
            with lock_s:
                l2_fh.write(line + "\n")
                l2_fh.flush()

        def _get_s_cli():
            c = getattr(tl_s, "client", None)
            if c is None:
                c = client_factory() if client_factory is not None else Client(base_url=base_url, model=model, raw=False)
                tl_s.client = c
            return c

        def _run_l2(prof):
            try:
                sc, _ = generate_case_script(_get_s_cli(), prof, seed=seed, attempt_recorder=_record_l2_attempt)
                specs = build_v04_schedule(prof, sc)
                with lock_s:
                    script_slots[prof["idx"]] = (prof, sc, specs)
            except Exception as exc:  # noqa: BLE001
                err_cat, err_code, err_fp, err_act, err_alw = _classify_layer2_exception(exc)
                with lock_s:
                    script_errors.append({
                        "admission_id": prof["admission_id"], "pair_idx": prof["idx"],
                        "error_category": err_cat, "error_code": err_code, "error_field_path": err_fp,
                        "error_actual_value": err_act, "error_allowed_values": err_alw, "error": str(exc),
                    })

        try:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                list(pool.map(_run_l2, profiles))
        finally:
            l2_fh.close()
        ready_triplets = [s for s in script_slots if s is not None]

    cond_names = ("cond_A_unmasked", "cond_B_visible_only", "cond_C_gated")
    planned_jobs_per_cond = len(ready_triplets) * int(reps)
    jobs = [(cname, prof, sc, specs, r) for prof, sc, specs in ready_triplets for r in range(reps) for cname in cond_names]

    all_by_c = collections.defaultdict(list)
    first_by_c = collections.defaultdict(list)
    failed_by_c = collections.defaultdict(list)
    err_by_c = collections.defaultdict(list)
    journals_by_c = collections.defaultdict(list)
    tl, lock = threading.local(), threading.Lock()
    journal_fhs = {}
    for cname in cond_names:
        cdir = os.path.join(out_dir, cname)
        os.makedirs(cdir, exist_ok=True)
        journal_fhs[cname] = open(os.path.join(cdir, "call_journal.jsonl"), "w", encoding="utf-8")

    def _record_call(cname, rec):
        line = json.dumps(rec, ensure_ascii=False)
        with lock:
            journal_fhs[cname].write(line + "\n")
            journal_fhs[cname].flush()
            journals_by_c[cname].append(rec)

    def _get_cli():
        c = getattr(tl, "client", None)
        if c is None:
            c = client_factory() if client_factory is not None else Client(base_url=base_url, model=model, raw=False)
            tl.client = c
        return c

    def _run_cond_job(job):
        cname, prof, sc, specs, r = job
        rec_cb = lambda rec: _record_call(cname, rec)  # noqa: E731
        try:
            cli = _get_cli()
            if cname == "cond_A_unmasked":
                adm, _ = compile_unmasked_stay(cli, prof, sc, seed=seed, specs=specs, rep=r, call_recorder=rec_cb)
                first_adm = copy.deepcopy(adm)
            elif cname == "cond_B_visible_only":
                adm, _ = compile_visible_only_stay(cli, prof, sc, seed=seed, specs=specs, rep=r, call_recorder=rec_cb)
                first_adm = copy.deepcopy(adm)
            else:
                adm, _, first_adm = compile_gated_stay_detailed(cli, prof, sc, seed=seed, specs=specs, rep=r, max_doc_tries=max_doc_tries, call_recorder=rec_cb)
            with lock:
                all_by_c[cname].append(adm)
                first_by_c[cname].append(first_adm)
        except StayGenerationError as exc:
            with lock:
                failed_by_c[cname].append(exc.partial_state)
                err_by_c[cname].append({"condition": cname, "pair_idx": prof["idx"], "rep": r, "error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            with lock:
                failed_by_c[cname].append({
                    "admission_id": f"{prof['admission_id']}-{cname}-R{r}", "arm": cname,
                    "pair_idx": int(prof["idx"]), "rep": int(r), "error": str(exc),
                    "doc_attempts_so_far": {}, "partial_first_try_docs": [], "partial_final_docs": [],
                })
                err_by_c[cname].append({"condition": cname, "pair_idx": prof["idx"], "rep": r, "error": str(exc)})

    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            list(pool.map(_run_cond_job, jobs))
    finally:
        for fh in journal_fhs.values():
            fh.close()

    _write_jsonl(
        os.path.join(out_dir, "scripts.jsonl"),
        [{"pair_idx": p["idx"], "profile": p, "script": sc, "specs": sp} for p, sc, sp in ready_triplets],
    )
    cond_summaries = {}
    for cname in cond_names:
        rows_all = sorted(all_by_c[cname], key=lambda a: (a["meta"]["pair_idx"], a["meta"]["rep"]))
        rows_first = sorted(first_by_c[cname], key=lambda a: (a["meta"]["pair_idx"], a["meta"]["rep"]))
        rows_del = [a for a in rows_all if not (a.get("meta") or {}).get("gate_rejected")]
        rows_failed = sorted(failed_by_c[cname], key=lambda r: (r["pair_idx"], r["rep"]))
        cdir = os.path.join(out_dir, cname)
        _write_jsonl(os.path.join(cdir, "first_try_stays.jsonl"), rows_first)
        _write_jsonl(os.path.join(cdir, "all_candidates.jsonl"), rows_all)
        _write_jsonl(os.path.join(cdir, "delivered_subset.jsonl"), rows_del)
        _write_jsonl(os.path.join(cdir, "failed_jobs.jsonl"), rows_failed)
        cond_summaries[cname] = _summarize_abc_condition(
            rows_all, rows_first, rows_del, rows_failed, journals_by_c[cname], planned_jobs_per_cond, err_by_c[cname],
        )

    reject_hist = collections.Counter(str(e.get("error") or "").split(":", 1)[0] for e in script_errors)
    ledger = {
        "version": V04_VERSION, "mode": "abc_ablation", "n_profiles_sampled": n_sampled,
        "n_scripts_passed": len(ready_triplets), "n_scripts_failed": len(script_errors),
        "script_reject_reasons": dict(reject_hist), "script_errors": script_errors,
        "reps": reps, "planned_jobs_per_condition": planned_jobs_per_cond, "max_doc_tries": max_doc_tries,
        "wall_s": round(time.perf_counter() - t0, 2), "conditions": cond_summaries,
    }
    with open(os.path.join(out_dir, "denominator_ledger.json"), "w", encoding="utf-8") as fl:
        json.dump(ledger, fl, ensure_ascii=False, indent=2)
    print("V050_ABC_DONE", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "errors"} for k, v in cond_summaries.items()}, ensure_ascii=False), flush=True)
    return ledger
