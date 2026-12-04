# -*- coding: utf-8 -*-
"""MedCourse v1.4.0 Lean Disease-Agnostic Core Engine & 4-Arm Evaluator.

Clean Generation-2 architecture decoupled from legacy v04/v05/medcourse runtime:
  - Imports ONLY stdlib, v10_prompts, v10_event_projector, v14_cohort_filter, kb_cdss_tools.
  - Zero disease-specific or single-drug regexes/hardcodes.
  - 4-Arm Evaluation Matrix: direct_matched, cond_A_unmasked, cond_P_prefix_only, cond_M_medcourse.
  - Unified 4-arm deterministic hard auditor: audit_stay_v14.
"""
import collections
import copy
import datetime as dt
import hashlib
import http.client
import json
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request

import kb_cdss_tools as _cdss_tools
import v10_event_projector as _v10_proj
import v10_prompts as _v10_prompts
import v14_cohort_filter as _cohort_filter

V14_VERSION = "v1.4.13"
V04_VERSION = V14_VERSION
ARMS_V14 = (
    "direct_matched",
    "cond_A_unmasked",
    "cond_P_prefix_only",
    "cond_T_ts_prefix",
    "cond_C_compile_only",
    "cond_M_medcourse",
)
LAYER2_MAX_TOKENS = 4600
MAX_MODEL_LEN = 8192
STRATA_ORDER = ("elective_surgery", "internal_med")
WRITE = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}

DECODING_POLICY_V140 = {
    "layer2_planner": {"attempts_0_1": {"temperature": 0.35, "top_p": 0.90}, "escalation": [0.43, 0.51, 0.59, 0.65]},
    "layer2_critic": {"temperature": 0.0, "top_p": 1.0, "json_retry": {"temperature": 0.2, "top_p": 0.95}},
    "layer3_writer": {"attempts_0_1": {"temperature": 0.30, "top_p": 0.90}, "attempt_2": {"temperature": 0.45, "top_p": 0.90}, "attempt_3_plus": {"temperature": 0.55, "top_p": 0.90}},
    "direct_matched": {"temperature": 0.30, "top_p": 0.90},
}


class LLMError(RuntimeError):
    """Transport or response error from LLM client."""


class ScriptValidationError(ValueError):
    """Structured Layer 2 parser, contract, or plausibility error with field metadata."""

    def __init__(self, category, code, field_path="$", actual_value=None, allowed_values=None, detail=""):
        self.category, self.code = str(category), str(code)
        self.field_path = str(field_path or "$")
        self.actual_value, self.allowed_values, self.detail = actual_value, allowed_values, str(detail or "")
        parts = [self.code]
        if self.detail:
            parts.append(self.detail)
        if self.field_path != "$":
            parts.append(f"path={self.field_path}")
        if self.actual_value is not None:
            parts.append(f"actual={self.actual_value!r}")
        if self.allowed_values is not None:
            al = "|".join(str(x) for x in self.allowed_values) if isinstance(self.allowed_values, (list, tuple)) else str(self.allowed_values)
            parts.append(f"allowed={al}")
        super().__init__(":".join(parts))


class StayGenerationError(RuntimeError):
    """Layer 3 stay generation failure preserving partial_state for ledger accounting."""

    def __init__(self, message, partial_state=None):
        super().__init__(message)
        self.partial_state = partial_state or {}


class ProfileConstraintIncompatibleError(RuntimeError):
    """Raised when safe clinical management exceeds immutable profile constraints."""


# ---------------------------------------------------------------------------
# Generic Constants & Regexes (Strictly Disease/Drug-Agnostic)
# ---------------------------------------------------------------------------

_ROLE_ORDER = {"HR": 0, "FP": 1, "PRE": 2, "OP": 3, "ANES": 4, "POST": 5, "SUP": 6, "DAILY": 7, "DS": 8}
_FEMALE_ONLY_DX_WORDS = ("妊娠", "异位妊娠", "宫外孕", "剖宫产", "先兆流产", "产后", "子宫", "卵巢", "宫颈", "盆腔炎", "阴道", "妇科")
_MALE_ONLY_DX_WORDS = ("前列腺", "睾丸", "附睾", "精索", "包皮")
_PREG_ONLY_DX_WORDS = ("妊娠", "异位妊娠", "宫外孕", "剖宫产", "先兆流产", "产后")
_THERAPEUTIC_SURGERY_WORDS = ("切除", "修补", "切开", "引流", "碎石", "取石", "内固定", "置换", "支架", "介入治疗", "消融", "电切", "剥脱", "成形", "吻合", "造口", "结扎")
_TRAUMA_WORDS = ("外伤", "摔伤", "跌倒", "撞伤", "车祸", "骨折")
_CHRONIC_CANONICAL_MAP = (
    ("高血压", "高血压"), ("2型糖尿病", "2型糖尿病"), ("糖尿病", "2型糖尿病"), ("冠心病", "冠心病"),
    ("高脂血症", "高脂血症"), ("心房颤动", "心房颤动"), ("脑梗死", "陈旧性脑梗死"), ("慢性阻塞性肺疾病", "慢性阻塞性肺疾病"),
    ("慢性肾脏病", "慢性肾脏病"), ("骨质疏松", "骨质疏松"), ("前列腺增生", "良性前列腺增生"), ("慢性胃炎", "慢性胃炎"),
    ("支气管哮喘", "支气管哮喘"), ("痛风", "痛风"), ("脂肪肝", "脂肪肝"),
)
_ANTICOAG_NEURAXIAL_WASHOUT_CLASS = ("利伐沙班", "阿哌沙班", "艾多沙班", "达比加群", "替格瑞洛", "氯吡格雷", "普拉格雷", "华法林")
_PAREN_IV_WORDS = ("静脉", "静滴", "静推", "静注", "肌注", "皮下", "雾化")
_HOSP_INFUSION_ONLY_WORDS = ("静滴", "静脉", "静推", "静注", "泵入", "鞘内", "动脉")
_HOSP_INFUSION_TAKEHOME_RE = re.compile(r"(?:静滴|静脉滴注|静脉推注|静脉注射|静推|静注|泵入|鞘内|动脉给药|ivgtt)")
_STRICT_CHEMO_CLASS_TOKENS = ("铂", "紫杉", "多西他赛", "吉西他滨", "培美曲塞", "表柔比星", "阿霉素", "伊立替康", "环磷酰胺")

_HM_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")
_DURATION_TOKEN_RE = re.compile(r"(?:\d+|一|二|两|三|四|五|六|七|八|九|十|半|数|余)\s*(?:小时|钟头|h|H|天|日|周|个?月|年)")
_DOC_HDR_RE = re.compile(r"={2,}\s*DOC\|([^\r\n]+?)\s*={2,}")
_FENCE_RE = re.compile(r"```[a-zA-Z]*\n?|```")
_META_TALK_RE = re.compile(r"未提及|未提供|未知待查|根据提示|占位符|【")
_COT_MONOLOGUE_RE = re.compile(
    r"作为\s*AI|document_contract|已核验(?:因果)?事实|因果事实窗口|事实窗口|指令要求[“\"：:]|"
    r"不沿用前文错误|\*?修正思考\*?|思考过程[：:]|(?:^|[（(，,；;\s])注[：:]\s*(?:此处|根据|依据|本病历|按要求)"
)
_PLACEHOLDER_TOKEN_RE = re.compile(r"\[(?:患者|姓名|床号|住院号|病案号|本院|医院|主刀医师姓名|助手姓名|医师姓名|科室|日期|时间|待填|此处[^\]\n]{0,12})\]|_{3,}")
_UNFILLED_META_NOTE_RE = re.compile(r"(?:[（(]\s*(?:具体数值未提供|具体内容未提供|未提供具体数值|此处略|略|如适用|待补充|需补充|待完善|待填(?:写)?)\s*[）)]|\[\s*(?:具体数值未提供|待补充|需补充|待完善|待填(?:写)?)\s*\])")
_NONSURG_CUR_POSTOP_RE = re.compile(r"术后\s*第\s*[-−\d一二三四五六七八九十]+|术后(?:即刻|首次|切口|引流|拆线|换药|镇痛|处理|常规|恢复)|切口|引流管|拆线|手术顺利|手术方式")
_NONSURG_CUR_POSTOP_NO_DRAIN_RE = re.compile(r"术后\s*第\s*[-−\d一二三四五六七八九十]+|术后(?:即刻|首次|切口|引流|拆线|换药|镇痛|处理|常规|恢复)|切口|拆线|手术顺利|手术方式")
_PRIOR_BEDSIDE_POSTOP_RE = re.compile(r"(?:(?:左|右|双)侧)?(?:胸腔|腹腔|盆腔|胆道|经皮|腰大池|心包)?(?:闭式|穿刺)?(?:引流|穿刺|置管|插管|造瘘|减压)术?后(?:\s*第\s*[-−\d一二三四五六七八九十]+\s*[天日])?")
_DRAIN_RE = re.compile(r"引流管|引流液|引流量")
_NEG_DRAIN_RE = re.compile(r"(?:未(?:常规|予以|行)?(?:放置|留置|置入|置|安放|使用|见)|无|不(?:需|予|再)?(?:放置|留置|置入|置))[^\n，,。；;]{0,8}引流(?:管|液|条|片)?")
_ENDOLUMINAL_CATH_DRAIN_CLAUSE_RE = re.compile(r"(?:三腔二囊|三腔|双腔|Foley)?(?:导)?尿管|膀胱冲洗|胃管|鼻胆管|双J管|D-J管|输尿管支架")
_WOUND_DRAIN_EXPLICIT_RE = re.compile(r"腹腔引流|胸腔引流|切口引流|术区引流|盆腔引流|T管|负压引流|皮下引流")
_PREOP_POST_LEAK_RE = re.compile(r"术后第\s*[\d一二三四五六七八九十]+\s*[天日]|安返病房|术中见|术中所见|手术顺利完成|已(?:于[^，,。；;\n]{0,10})?行[^，,。；;\n]{1,24}?术(?!前)")
_PREOP_INCISION_RE = re.compile(r"切口敷料|手术切口|术后切口|切口愈合|切口干洁|切口渗血|切口无红肿|切口无异常|拆线")
_PREOP_RISK_EXEMPT_RE = re.compile(r"切口愈合不良|切口感染|切口裂开|切口出血|可能[^\n。；;]{0,24}切口")
_PREOP_POST_PLAN_PREFIX_RE = re.compile(r"(?:拟|计划|待|预计|建议|于|至)\s*$")
_PAST_SCAR_RE = re.compile(
    r"(?:既往|陈旧性|曾于?|曾行|外院|入院前|多年前|\d+\s*周前|\d+\s*天前|\d+[个]?月前|\d+年前)[^\n，,。；;]{0,24}(?:手术|术后|切口|瘢痕|术(?!前))(?:[，,][^\n。；;]{0,24}术后(?:恢复[^\n，,。；;]{0,10}|良好|顺利|曾有|无[^\n，,。；;]{0,10}))?"
    r"|(?:19|20)\d{2}\s*年[^\n。；;]{0,56}(?:手术|根治术|切除术|修补术|置换术|成形术)(?:[，,][^\n。；;]{0,24}术后(?:恢复[^\n，,。；;]{0,8}|曾有|无[^\n，,。；;]{0,8}))?"
    r"|[\u4e00-\u9fa5A-Za-z0-9]{2,14}(?:切除|根治|修补|造口|吻合|置换|固定|成形|支架置入|搭桥)术后(?!\s*第\s*[-−\d一二三四五六七八九十]+\s*[天日])(?:腹腔粘连|肠粘连|粘连|状态|改变|复发|残胃|瘢痕|随访|复查)?"
    r"|(?:肿瘤|癌|恶性肿瘤|支架)[^\n，,。；;]{0,8}术后(?:辅助)?(?:化?疗|放疗|随访|复查)?|术后辅助(?:化?疗|放疗|治疗)|(?:外院|既往)术后病理|术后病理(?:示|提示|回报|[（(:：])"
)
_POSTOP_DAY_ASSERT_RE = re.compile(r"术后\s*第\s*(-?\d+)\s*[天日]")
_POSTOP_PLAN_PREFIX_RE = re.compile(r"(?:(?:拟|计划|建议|预计|待|可|观察|留置|评估|用|使用|应用|续用|口服|静滴|维持|延长|抗凝|按计划)(?:于|在|至)?|按计划(?:于)?|满|至)\s*$")
_POSTOP_ORDER_SUFFIX_RE = re.compile(r"^\s*(?:(?:拟|计划|预计|建议|待|可|将)(?:于|在)?\s*)?(?:起|开始|复查|拔|拆|停|改|下床|下地|负重|功能锻炼|锻炼|活动|进食|恢复|出院|换药|观察|随访|再|评估)")
_EMPTY_FINDING_RE = re.compile(r"^(?:符合.{1,25}表现|可见异常改变|未见明显异常|提示.{1,20})$")
_FEBRILE_CLAIM_NORMAL_RE = re.compile(r"体温(?:监测)?(?:正常|平稳)|未再发热|无发热")
_INVASIVE_PROC_CORE_RE = re.compile(
    r"(?:支架植入|球囊扩张|经皮冠状动脉介入|冠状动脉造影|冠脉支架|射频消融|起搏器植入|双J管置入|输尿管支架置入|鼻胆管引流|ENBD|"
    r"支气管镜(?:活检|检查|灌洗|刷检)|(?:胃镜|结肠镜|肠镜|消化内镜)[^\n，,。；;]{0,6}(?:活检|检查|止血|切除|套扎|剥离)|"
    r"胸腔闭式引流|神经阻滞|诊断性阻滞|超声引导下[^\n，,。；;]{0,18}(?:阻滞|穿刺|注射|抽吸|置管)|"
    r"硬膜外阻滞|星状神经节阻滞|内镜下.{0,12}(?:切除|剥离|止血|套扎|ERCP|碎石|取石)|"
    r"穿刺引流|腹腔穿刺|胸腔穿刺|腰椎穿刺|骨髓穿刺|经皮.{0,8}穿刺)"
)
_CARDIAC_VASC_PROC_RE = re.compile(r"经皮冠状动脉介入|冠状动脉造影|冠脉支架|支架植入|射频消融|起搏器植入")
_NON_EXECUTED_ACTION_SKIP_RE = re.compile(r"(?:未行|未实施|拒绝|暂不行|暂缓|拟必要时|必要时|外院|既往|无创通气|无创呼吸机|吸氧|心电监护|物理降温|血糖监测|CT血管成像|CTA)")
_COMPANION_CARE_SKIP_RE = re.compile(r"(?:水化治疗|围术期水化|压迫止血|加压包扎|制动观察|常规护理|监护|健康教育|指导)")
_THERAPEUTIC_EXAM_SKIP_RE = re.compile(r"CT|CTA|既往|陈旧|外院|拟行")
_MALE_PATIENT_REF_RE = re.compile(r"(?:老年|中年|青年|成年|高龄)?男性(?:患者)?|患者(?:系|为)?男(?:性)?(?![方子女朋友])|性别\s*[:：]\s*男")
_FEMALE_PATIENT_REF_RE = re.compile(r"(?:老年|中年|青年|成年|高龄)?女性(?:患者)?|患者(?:系|为)?女(?:性)?(?![方子女朋友])|性别\s*[:：]\s*女")
_REL_FAMILY_SEX_EXEMPT_RE = re.compile(r"父|母|兄|弟|姐|妹|配偶|丈夫|妻子|家属|亲属|儿子|女儿|多见于|好发于|多于|男女|男女比例")

_PENDING_CLAUSE_RE = re.compile(
    r"待回报|未回报|尚未回报|已开具|已申请|已送检|拟行|拟予|拟于|计划行|计划查|计划完善|拟查|拟完善|待完善|待查|待明确|待评估|待排|待出院|结果未出|尚在培养|"
    r"(?:需|拟|应|建议|进一步)(?:行|查|完善|通过|复查)|结合后续|需结合|继续等待|后续待|"
    r"待[^。\n；;]{0,120}(?:回报|结果|评估|明确)|等待[^。\n；;]{0,120}(?:结果|回报)|"
    r"(?:若|如|待)?复查[^\n，,。；;]{0,16}(?:未见|正常|无)[^\n，,。；;]{0,12}(?:后|时|再)"
)
_PENDING_ORDER_TAIL_RE = re.compile(
    r"(?:已加查|拟加查|加查|已开具|已申请|已送检|待完善|待送检|待查|待回报|未回报|尚未回报|完善中|仍在完善|尚待完善|正在完善|拟行|拟查|拟完善|计划行|计划查|计划完善|需在?完善|需动态复查|动态复查|定期复查|密切复查|注意复查|随诊复查|必要时(?:完善|行|查|复查)|需[^\n，,]{0,16}(?:进一步)?(?:明确|排查|鉴别|证实|评估)|需结合[^\n，,]{0,48}(?:结果|回报)|(?:继续等待|等待|待)[^\n，,]{0,90}(?:回报|结果)|(?:关注|留意|追踪|追查|跟进)[^\n，,]{0,24}(?:回报|结果)|(?:持续|动态|密切|严密|继续|注意)?(?:监测|观察)[^\n，,。；;]{0,24}(?:变化|趋势|波动|动态|反应)$|[^\n，,]{0,16}(?:结果|报告)?回报后(?:确定|再|评估|调整|决定|明确|择期|考虑|拟|安排|指导|判断|视|出院|降阶梯|停用|停药|改用|换用|序贯|更换|拔|停|改|进一步|处理|制定|规划|随访)|[^\n，,]{0,16}回报前[^\n，,]{0,16}|(?:^|\s|、|\d、)?完善[^\n，,]{1,20}(?:检查|检验|化验|培养|评估)|(?:予|予以|给予|继续|保持|加强)[^\n，,]{0,20}(?:心电监护|血氧监测|生命体征监测|动态监测|持续监测)|^\s*(?:若|如|倘若|一旦)[^\n，,]{0,36}回报)"
)
_RESULT_ASSERT_RE = re.compile(r"示|提示|显示|检出|(?<!革兰)(?<!革兰氏)(?:阳性|阴性)|异常|升高|降低|增高|减低|偏高|偏低|未见|[=＝]\s*\d|\d+(?:\.\d+)?\s*(?:mmol|μmol|umol|ng|pg|mg|g/L|U/L|%|mm|cm|×10)|(?<!回报)回报(?!后|前|时)")
_EXPLICIT_RESULT_VERB_RE = re.compile(r"示|提示|显示|检出|(?<!待)(?<!拟)(?<!若)(?<!如)未见|(?<!革兰)(?<!革兰氏)(?:阳性|阴性)|(?<!待)(?<!未)(?<!尚未)回报(?!前|后|时)")
_PRE_ADMIT_CLAUSE_CUE_RE = re.compile(r"既往|外院|院外|入院前|门诊|急诊|院前|当地医院|他院|本院急诊|我院急诊|曾查|曾于|病史|\d+\s*(?:年|个月)(?:余|前|来)?")
_UNREP_PLAN_CLAUSE_RE = re.compile(r"待回报|待归|待查|结果待|培养中|拟查|拟行|拟完善|拟复查|计划|预约|开具|申请|送检|抽血|采样|留取|半年前|院外|院前|既往|门诊|(?:外院|院外|入院前|来院前|院前|他院|当地|昨[日天]|前[日天])[^\n，,。；;]{0,8}急诊|体检|病史|\d+\s*[个]?月前|\d+\s*年前")
_EX_GENERIC_MON_NAMES = ("血糖", "血压", "体温", "心率", "动态血糖", "动态血糖监测", "指尖血糖", "血糖监测", "末梢血糖", "24小时尿量", "24h尿量", "尿量记录", "尿量监测", "24小时出入量", "出入量记录", "出入量监测", "心电监护", "血氧监测", "血压监测")
_IMAGING_ALIAS_GROUPS_V11 = (("胸部X线", "胸部X光", "X线胸片", "胸片"), ("腹部X线", "腹部平片", "立位腹平片", "腹平片"), ("头颅CT", "颅脑CT", "头CT"), ("胸部CT", "肺CT", "胸CT"))
_NON_HISTOPATH_IDIOM_RE = re.compile(r"病理征|病理反射|病理性(?:杂音|骨折|黄疸|呼吸|Q波|脱位|吸收|疼痛)|病理生理")
_OUTLINE_NUM_PREFIX_RE = re.compile(r"(?m)^(\s*)(\d{1,2}[\.、\)]\s*)(?=(?:病例特点|初步诊断|拟诊讨论|诊断依据|鉴别诊断|诊疗计划|主诉|现病史|既往史|个人史|家族史|体格检查|专科情况|辅助检查|入院情况|入院诊断|诊疗经过|出院诊断|出院情况|出院医嘱)\s*[:：]?)")
_PRE_HIST_BIDIR_LAB_GROUPS = (
    ("WBC", "白细胞"), ("RBC", "红细胞"), ("HGB", "Hb", "血红蛋白"), ("PLT", "血小板"),
    ("N%", "N#", "NEUT%", "NEUT#", "NEUT", "中性粒细胞比例"), ("L%", "L#", "LYM%", "LYM#", "LYMPH%", "LYMPH#", "淋巴细胞比例"),
    ("CRP", "C反应蛋白"), ("PCT", "降钙素原"), ("ESR", "血沉", "红细胞沉降率"), ("RF", "类风湿因子"),
    ("Anti-CCP", "抗CCP", "抗CCP抗体", "抗环瓜氨酸肽抗体"), ("ANA", "抗核抗体"),
    ("dsDNA", "抗dsDNA", "抗双链DNA抗体"), ("HLA-B27", "人类白细胞抗原B27"), ("ANCA", "抗中性粒细胞胞浆抗体"),
)


# ---------------------------------------------------------------------------
# Low-Level Deterministic Primitives
# ---------------------------------------------------------------------------

def _seed_of(*parts):
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:12], 16)


def _fictional_date(jid):
    return (dt.date(2025, 1, 1) + dt.timedelta(days=_seed_of(jid, "date") % 300)).isoformat()


def _age_text(age):
    av = float(age)
    if av < 1 / 12:
        return f"{max(1, int(round(av * 365)))}天"
    return f"{max(1, int(round(av * 12)))}个月" if av < 1 else f"{int(round(av))}岁"


def _ts(day, hm):
    return _v10_proj._ts(day, hm)


def _to_mins(day, hm):
    return _v10_proj._to_mins(day, hm)


def _add_days_str(admit_date_str, offset):
    return _v10_proj._add_days_str(admit_date_str, offset)


def _is_valid_hm(hm_str):
    return bool(_HM_RE.match(str(hm_str or "").strip()))


def _norm_hm_strict(hm_str):
    m = re.match(r"^([01]?\d|2[0-3]):([0-5]\d)$", str(hm_str or "").strip())
    return f"{int(m.group(1)):02d}:{m.group(2)}" if m else None


def _sanitize_hm(hm_str, fallback="09:00"):
    s = str(hm_str or "").strip()
    return s if _HM_RE.match(s) else fallback


def _mid_hm(hm_a, hm_b):
    mid = (_to_mins(0, hm_a) + _to_mins(0, hm_b)) // 2
    return f"{mid // 60:02d}:{mid % 60:02d}"


def _strip_noise(s):
    return (s or "").replace("\u00b7", "-").replace("**", "").strip()


def _clean_paren_ws(s):
    return re.sub(r"（[^）]*）|\([^\)]*\)|\s+", "", str(s or ""))


def _strip_negated_phrases(text):
    return re.sub(r"(?:无|否认|未见|未闻及|未触及|排除|未予|避免)[^\n，,。；;]{0,14}", "", str(text or ""))


def _has_duration_token(text):
    return bool(_DURATION_TOKEN_RE.search(str(text or "")))


def _norm_hold_windows(raw_hw):
    return _v10_proj.normalize_hold_windows_v10(raw_hw)


def _opt_str(val):
    return str(val).strip() if val else None


def _opt_nonempty(val):
    if val is None or str(val).strip().lower() in ("", "null"):
        return None
    return _strip_noise(str(val)).strip()


def _parse_json_object(raw_text):
    """Strictly parse only the root JSON object; never fall back to inner sub-objects on truncation."""
    txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", _strip_noise(raw_text), flags=re.IGNORECASE | re.MULTILINE).strip()
    start = txt.find("{")
    if start < 0:
        raise ScriptValidationError("json_syntax_error", "JSON_NO_ROOT_OBJECT", "$", txt[:80], "JSON object starting with '{'")
    try:
        obj, _ = json.JSONDecoder().raw_decode(txt, start)
    except json.JSONDecodeError as exc:
        raise ScriptValidationError("json_syntax_error", "JSON_SYNTAX_ERROR", "$", f"pos={exc.pos}", "valid complete root JSON object", exc.msg) from exc
    if not isinstance(obj, dict):
        raise ScriptValidationError("json_syntax_error", "SCRIPT_NOT_JSON_DICT", "$", type(obj).__name__, "dict")
    return obj


def _clean_writer_output(raw_text):
    t = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", _strip_noise(raw_text), flags=re.MULTILINE).strip()
    for pat, repl in (
        (r"(?m)^#{1,6}\s*", ""), (r"(?m)^[-*]\s+(?=\S)", ""),
        (r"\[(?:患者|本院)\]", ""),
    ):
        t = re.sub(pat, repl, t)
    t = _UNFILLED_META_NOTE_RE.sub("", t)
    for pat, repl in (
        (r"手术医师\s*[:：]\s*\[(?:主刀|手术|术者)?医师姓名\](?:[\s，,、/]*助手\s*[:：]\s*\[(?:一|二|三)?助手姓名\])?", "手术团队：本科手术组"),
        (r"助手\s*[:：]\s*\[(?:一|二|三)?助手姓名\]", "助手：本科手术组"),
        (r"\[(?:主刀|助手|术者|手术)医师姓名\]|\[(?:主刀|助手|术者)姓名\]", "本科手术组"),
        (r"[（(]\s*(?:确诊|疑似)\s*[）)]", ""),
        (r"[（(]\s*(?:既往基础病|入院即发现)[；;：:][^）)\n]*[）)]", ""),
        (r"[（(]\s*随[^）)\n]{1,40}回报新发现并确立[^）)\n]*[）)]", ""),
        (r"依据均在入院截断前(?:已)?成立[，,。；;\s]*|入院截断前(?:已)?", ""),
        (r"本时段暂无新增回报检验(?:/|及)影像(?:结果)?[。；;\s]*", ""),
    ):
        t = re.sub(pat, repl, t)
    return re.sub(r"[ \t]{2,}", " ", t).strip()


def _normalize_doc_dates_v10(text, profile):
    """Replace ambiguous relative phrasing and anchor unambiguous bare M月D日 / MM-DD within stay window to YYYY-MM-DD."""
    t = str(text or "")
    if not t:
        return t
    t = re.sub(r"(?<![一二三四五六七八九十\d入院术])前日(?![本常])", "前一日", t)
    ad = str((profile or {}).get("admit_date") or "").strip()
    try:
        base_dt = dt.date.fromisoformat(ad) if ad else None
    except ValueError:
        base_dt = None
    if base_dt is None:
        return t

    def _resolve_stay_date(mo, dy):
        for yr in (base_dt.year - 1, base_dt.year, base_dt.year + 1):
            try:
                cur = dt.date(yr, mo, dy)
            except ValueError:
                continue
            if -30 <= (cur - base_dt).days <= 90:
                return cur.isoformat()
        return None

    t = re.sub(r"(?<!\d)(?<!年)(\d{1,2})月(\d{1,2})日", lambda m: _resolve_stay_date(int(m.group(1)), int(m.group(2))) or m.group(0), t)
    return re.sub(
        r"(?<![\d\-/.~～至])([01]?\d)-([0-3]?\d)(?=\s*(?:[012]\d:[0-5]\d|查|复查|回报|结果|示|起|至|予|启用|停用|停药|行|手术|入院|出院|拔))",
        lambda m: _resolve_stay_date(int(m.group(1)), int(m.group(2))) or m.group(0),
        t,
    )


def _extract_named_section(doc_txt, sec_hdr):
    m = re.search(
        rf"(?:^|\n)\s*{re.escape(sec_hdr)}\s*[:：]([\s\S]*?)(?=\n\s*(?:主诉|现病史|既往史|个人史与家族史|体格检查|专科情况|辅助检查|入院情况|入院诊断|诊疗经过|出院诊断|出院情况|出院医嘱|病例特点|初步诊断|拟诊讨论|鉴别诊断|诊疗计划)\s*[:：]|$)",
        str(doc_txt or ""),
    )
    return m.group(1).strip() if m else ""


def _clean_comorbidities(raw_list, dx_name, age, sex):
    if float(age or 0) < 18.0:
        return []
    kept, seen = [], set()
    for c in raw_list or ():
        cname = str(c.get("name") if isinstance(c, dict) else c or "").strip()
        if not cname or cname in dx_name or dx_name in cname:
            continue
        canon = next((base for kw, base in _CHRONIC_CANONICAL_MAP if kw in cname), None)
        if not canon or canon in dx_name or dx_name in canon or canon in seen:
            continue
        if canon == "良性前列腺增生" and (sex != "男" or float(age or 0) < 40.0):
            continue
        seen.add(canon)
        kept.append(canon)
        if len(kept) >= 2:
            break
    return kept


_DEPT_RULES = (
    (("子宫", "卵巢", "宫颈", "盆腔", "阴道"), "妇科一区"),
    (("冠心", "冠状动脉", "心绞痛", "心肌梗死", "心力衰竭", "心衰", "房颤", "高血压", "心律"), "心血管内科一区"),
    (("脑梗", "脑出血", "腔隙", "TIA", "眩晕", "脑动脉"), "神经内科一区"),
    (("输尿管", "肾结石", "前列腺", "膀胱"), "泌尿外科一区"),
    (("痔", "肛"), "肛肠科"),
    (("骨折", "膝关节", "半月板", "腰椎", "颈椎", "股骨", "关节"), "骨科一区"),
    (("肺炎", "支气管", "慢性阻塞性肺", "哮喘", "胸腔"), "呼吸内科一区"),
    (("胃炎", "胃溃疡", "十二指肠溃疡", "胰腺炎", "肝硬化", "消化道出血"), "消化内科一区"),
    (("糖尿病", "甲状腺", "痛风"), "内分泌科一区"),
    (("肾脏病", "肾病", "肾炎"), "肾内科一区"),
    (("静脉曲张", "静脉血栓"), "血管外科一区"),
    (("贫血", "白血病", "血小板"), "血液内科一区"),
)


def _coherent_dept(dx_name, age, sex, pregnant, surgical, raw_dept):
    for kws, dept in _DEPT_RULES:
        if any(w in dx_name for w in kws):
            return dept
    if any(w in dx_name for w in ("阑尾", "肠梗阻", "胃癌", "结肠癌", "胆囊", "胆石", "疝")):
        return "胃肠外科一区" if any(w in dx_name for w in ("肠梗阻", "阑尾", "胃", "结肠")) else "普通外科一区"
    if any(w in dx_name for w in ("癌", "恶性肿瘤")):
        return "普通外科一区" if surgical else "肿瘤内科一区"
    return raw_dept or ("外科综合病区" if surgical else "内科综合病区")


def classify_profile_stratum(profile):
    return _cohort_filter.classify_adult_stratum(profile)


def _profile_signature(p):
    return (str(p.get("dept") or ""), str(p.get("sex") or ""), str(p.get("age_text") or ""), str(p.get("primary_dx_raw") or ""), int(p.get("los") or 0), bool(p.get("surgical")))


# ---------------------------------------------------------------------------
# V07ChatClient (Cloud SSE Streaming + Tool Loop + Exponential Backoff)
# ---------------------------------------------------------------------------

def _is_loopback_url(url):
    return (urllib.parse.urlsplit(str(url or "")).hostname or "").lower() in ("127.0.0.1", "localhost", "::1")


def _redact_base_url(url):
    s = str(url or "").strip()
    return (s if _is_loopback_url(s) else "redacted_api_endpoint") if s else s


class V07ChatClient:
    """Robust OpenAI-compatible HTTP/HTTPS client with enable_thinking=False and exponential backoff."""

    def __init__(self, base_url, model, api_key="", raw=False, timeout=180, retries=10, enable_thinking=False, reasoning_effort=None):
        self.base_url = str(base_url or "").rstrip("/")
        self.model = str(model or "")
        self.api_key = str(api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("VLLM_API_KEY") or "EMPTY")
        self.raw, self.timeout, self.retries, self.enable_thinking = bool(raw), int(timeout), int(retries), bool(enable_thinking)
        self.reasoning_effort = str(reasoning_effort or "").strip() or None

    @staticmethod
    def _parse_sse_lines(lines_iter):
        txt_parts, tcs, finish, usage = [], {}, None, None
        for raw_ln in lines_iter:
            s = raw_ln.decode("utf-8", "ignore").strip() if isinstance(raw_ln, (bytes, bytearray)) else str(raw_ln).strip()
            if not s.startswith("data:"):
                continue
            payload_s = s[5:].strip()
            if payload_s == "[DONE]":
                break
            if not payload_s:
                continue
            d = json.loads(payload_s)
            usage = d.get("usage") or usage
            chs = d.get("choices") or []
            if not chs:
                continue
            ch0 = chs[0]
            finish = ch0.get("finish_reason") or finish
            delta = ch0.get("delta") or {}
            if isinstance(delta.get("content"), str):
                txt_parts.append(delta["content"])
            for tc in (delta.get("tool_calls") or []):
                ent = tcs.setdefault(int(tc.get("index", 0)), {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    ent["id"] = str(tc["id"])
                fn = tc.get("function") or {}
                for fk in ("name", "arguments"):
                    if fn.get(fk):
                        ent["function"][fk] += str(fn[fk])
        msg_out = {"role": "assistant", "content": "".join(txt_parts) if txt_parts else ("" if tcs else None)}
        if tcs:
            msg_out["tool_calls"] = [tcs[k] for k in sorted(tcs)]
        return {"choices": [{"index": 0, "finish_reason": finish or ("tool_calls" if tcs else "stop"), "message": msg_out}], "usage": usage or {}}

    @classmethod
    def _decode_sse_or_json(cls, resp_obj):
        hdrs = getattr(resp_obj, "headers", None)
        ctype = str(hdrs.get("Content-Type") or "").lower() if hdrs is not None and hasattr(hdrs, "get") else ""
        if "text/event-stream" in ctype:
            return cls._parse_sse_lines(resp_obj)
        raw_bytes = resp_obj.read()
        raw_text = raw_bytes.decode("utf-8") if isinstance(raw_bytes, (bytes, bytearray)) else str(raw_bytes)
        return cls._parse_sse_lines(raw_text.splitlines()) if raw_text.lstrip().startswith("data:") else json.loads(raw_text)

    def _post(self, path, body):
        url, req_body = self.base_url + path, dict(body or {})
        if path == "/chat/completions" and not self.raw and self.base_url.lower().startswith("https://"):
            req_body["stream"] = True
            req_body.setdefault("stream_options", {"include_usage": True})
        payload, last_err = json.dumps(req_body, ensure_ascii=False).encode("utf-8"), "unknown"
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
            retry_after_s, is_rate_limit = None, False
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return self._decode_sse_or_json(r)
            except urllib.error.HTTPError as e:
                last_err, is_rate_limit = f"http_{e.code}", (e.code == 429)
                if e.code not in (429, 500, 502, 503, 504):
                    break
                ra_hdr = e.headers.get("Retry-After") if getattr(e, "headers", None) else None
                try:
                    retry_after_s = min(45.0, max(1.0, float(ra_hdr))) if ra_hdr else None
                except (TypeError, ValueError):
                    retry_after_s = None
            except (urllib.error.URLError, TimeoutError, ConnectionResetError, http.client.HTTPException, OSError, ValueError) as e:
                last_err = type(e).__name__
            if attempt < self.retries:
                wait_s = retry_after_s if retry_after_s is not None else (
                    min(45.0, 3.0 * (1.8 ** attempt) + ((attempt * 1.37) % 2.3)) if is_rate_limit else min(32.0, 2.0 * (2 ** attempt))
                )
                time.sleep(wait_s)
        raise LLMError(last_err)

    def _base_body(self, max_tokens, samp, seed):
        body = {
            "model": self.model, "max_tokens": int(max_tokens),
            "temperature": float(samp.get("temperature", 0.7)), "top_p": float(samp.get("top_p", 0.8)),
        }
        if "api.deepseek.com" in self.base_url.lower():
            if not self.enable_thinking:
                body["thinking"] = {"type": "disabled"}
            elif self.reasoning_effort:
                body["reasoning_effort"] = self.reasoning_effort
        else:
            body["chat_template_kwargs"] = {"enable_thinking": bool(self.enable_thinking)}
        if seed is not None:
            body["seed"] = int(seed)
        return body

    def generate(self, *, sampling=None, seed=None, messages=None, prompt=None, max_tokens=512, schema=None, stop=None):
        samp = dict(sampling or WRITE)
        body = self._base_body(max_tokens, samp, seed)
        if stop:
            body["stop"] = stop
        if schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "mc", "schema": schema}}
        t0 = time.perf_counter()
        if self.raw:
            body["prompt"] = prompt if prompt is not None else "\n\n".join(m["content"] for m in (messages or []))
            data = self._post("/completions", body)
            ch = data["choices"][0]
            text = ch.get("text")
            if not isinstance(text, str) or not text.strip():
                raise LLMError("empty_completion_text")
        else:
            body["messages"] = messages if messages is not None else [{"role": "user", "content": prompt or ""}]
            data = ch = text = None
            for emp_try in range(self.retries + 1):
                data = self._post("/chat/completions", body)
                ch = data["choices"][0]
                cand_txt = (ch.get("message") or {}).get("content")
                if isinstance(cand_txt, str) and cand_txt.strip():
                    text = cand_txt
                    break
                if emp_try < self.retries:
                    time.sleep(min(16.0, 1.5 * (2 ** emp_try)))
            if not isinstance(text, str) or not text.strip():
                raise LLMError("empty_content")
        usage = data.get("usage") or {}
        return {
            "text": text, "finish": ch.get("finish_reason"),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "seconds": time.perf_counter() - t0,
        }

    def generate_with_tools(self, *, messages, tools, sampling=None, seed=None, max_tokens=4600, max_tool_rounds=2, tool_executor=None):
        """Multi-round parallel OpenAI tool_calls loop preserving enable_thinking=False and strict content check."""
        samp, conv, t0 = dict(sampling or WRITE), [dict(m) for m in (messages or [])], time.perf_counter()
        total_ptok = total_ctok = rounds_used = 0
        tool_trace, exec_fn, last_ch, last_txt = [], tool_executor or _cdss_tools.execute_cdss_tool_call, None, ""
        for rnd in range(max(1, int(max_tool_rounds))):
            rounds_used = rnd + 1
            body = {**self._base_body(max_tokens, samp, seed), "messages": conv, "tools": list(tools or []), "tool_choice": "auto"}
            data = self._post("/chat/completions", body)
            usage = data.get("usage") or {}
            total_ptok += int(usage.get("prompt_tokens") or 0)
            total_ctok += int(usage.get("completion_tokens") or 0)
            last_ch = ch = data["choices"][0]
            msg = ch.get("message") or {}
            tool_calls, cand_txt = msg.get("tool_calls") or [], msg.get("content")
            if isinstance(cand_txt, str):
                last_txt = cand_txt
            if tool_calls:
                conv.append({"role": "assistant", "content": cand_txt if isinstance(cand_txt, str) else "", "tool_calls": tool_calls})
                for tc in tool_calls:
                    fn_info = tc.get("function") or {}
                    fn_name, raw_args = str(fn_info.get("name") or "").strip(), fn_info.get("arguments")
                    t_res = exec_fn(fn_name, raw_args)
                    tool_trace.append({"round": rnd, "name": fn_name, "arguments": raw_args, "result": t_res})
                    conv.append({"role": "tool", "tool_call_id": str(tc.get("id") or f"call_{rnd}_{len(tool_trace)}"), "name": fn_name, "content": json.dumps(t_res, ensure_ascii=False)})
                continue
            if isinstance(cand_txt, str) and "<tool_call>" in cand_txt and not cand_txt.lstrip().startswith("{"):
                break
            if isinstance(cand_txt, str) and cand_txt.strip():
                return {
                    "text": cand_txt, "finish": ch.get("finish_reason"),
                    "prompt_tokens": total_ptok, "completion_tokens": total_ctok,
                    "seconds": time.perf_counter() - t0, "tool_trace": tool_trace, "tool_rounds": rounds_used,
                }
            break

        conv_final = list(conv) + [{"role": "user", "content": "CDSS工具调用阶段已结束，严禁再输出 <tool_call> 标签或工具调用片段。请立即仅输出最终完整临床剧本的单个合法 JSON 对象（顶层须含 dept, weight_kg, chief_complaint, diagnosis_plan, exams, treatments, daily_states）。"}]
        est_conv_tok = int(sum(len(str(m.get("content") or "")) for m in conv_final) * 0.65) + 512
        final_resp = self.generate(messages=conv_final, max_tokens=min(max(int(max_tokens), 12288), max(2048, 32768 - est_conv_tok - 64)), sampling=samp, seed=seed)
        return {
            "text": final_resp.get("text") or last_txt,
            "finish": final_resp.get("finish") or (last_ch.get("finish_reason") if last_ch else None),
            "prompt_tokens": total_ptok + int(final_resp.get("prompt_tokens") or 0),
            "completion_tokens": total_ctok + int(final_resp.get("completion_tokens") or 0),
            "seconds": time.perf_counter() - t0, "tool_trace": tool_trace, "tool_rounds": rounds_used,
        }


Client = V07ChatClient


def _unwrap_client(client):
    cur = client
    for _ in range(5):
        if cur is None:
            return None
        if isinstance(cur, V07ChatClient) or hasattr(cur, "generate_with_tools"):
            return cur
        cur = getattr(cur, "_cli", None)
    return None


def _is_v07_client(client):
    cur = client
    for _ in range(5):
        if cur is None:
            return False
        if isinstance(cur, V07ChatClient):
            return True
        cur = getattr(cur, "_cli", None)
    return False


def _make_sampling(client, temperature, top_p, top_k=20):
    s = {"temperature": float(temperature), "top_p": float(top_p)}
    return s if _is_v07_client(client) else {**s, "top_k": int(top_k)}


def _has_tool_client(client):
    u = _unwrap_client(client)
    return u is not None and hasattr(u, "generate_with_tools")


# ---------------------------------------------------------------------------
# KB v3.0 Loader / Matcher / Sampler + Adult Cohort Profile Samplers
# ---------------------------------------------------------------------------

_KB_V30_CACHE = {}
_KB_V30_DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kb_v30_nhc100.json")
_COMORBID_POOL_V30 = ("高血压", "2型糖尿病", "冠状动脉粥样硬化性心脏病", "心房颤动", "慢性阻塞性肺疾病", "慢性肾脏病")


def load_kb_v30(path=None):
    """Load and cache kb_v30_nhc100.json."""
    p = os.path.abspath(path or _KB_V30_DEFAULT_PATH)
    if p not in _KB_V30_CACHE:
        if not os.path.exists(p):
            return None
        with open(p, encoding="utf-8") as f:
            _KB_V30_CACHE[p] = json.load(f)
    return _KB_V30_CACHE[p]


def _match_single_kb_v30_entry(entries, dx_name, code3="", age=40.0, sex="", surgical=None, card_role="primary"):
    """Match diagnosis string + code3/demographics against kb_v30 entries via generic structural scoring."""
    dx, c3, age_v = str(dx_name or "").strip(), str(code3 or "").strip()[:3].upper(), float(age if age is not None else 40.0)
    if not dx and not c3:
        return None
    dx_norm, best_score, best_ent = re.sub(r"[（()）\s]+", "", dx), -1.0, None
    for ent in (entries or {}).values():
        pw = str(ent.get("pathway") or "")
        if card_role == "comorbidity" and (bool(ent.get("surgical")) or ent.get("stratum") == "acute_critical" or any(w in pw for w in ("透析导入", "终末期", "急性加重", "介入治疗", "切除术", "移植"))):
            continue
        ar = ent.get("age_range") or [0, 120]
        if (age_v < 14.0 and float(ar[0]) >= 14.0) or (age_v >= 18.0 and float(ar[1]) < 14.0):
            continue
        sr = ent.get("sex_rule") or "any"
        if (sex == "男" and sr == "female_only") or (sex == "女" and sr == "male_only"):
            continue
        pw_norm = re.sub(r"[（()）\s]+", "", pw)
        if dx_norm and pw_norm and (("良性" in pw_norm and ("恶性" in dx_norm or "癌" in dx_norm)) or ("良性" in dx_norm and ("恶性" in pw_norm or "癌" in pw_norm))):
            continue
        _non_neo_kw = ("结石", "骨折", "脱位", "扭伤", "炎症", "脓肿", "穿孔", "梗阻", "溃疡", "疝")
        _neo_kw = ("肿瘤", "癌", "肉瘤", "白血病", "淋巴瘤", "胶质瘤", "恶性", "占位", "瘤")
        if dx_norm and pw_norm and ((any(k in dx_norm for k in _non_neo_kw) and not any(k in dx_norm for k in _neo_kw) and any(k in pw_norm for k in _neo_kw)) or (any(k in pw_norm for k in _non_neo_kw) and not any(k in pw_norm for k in _neo_kw) and any(k in dx_norm for k in _neo_kw))):
            continue
        ec3, eicd, score = str(ent.get("code3") or "")[:3].upper(), str(ent.get("icd10") or "").upper(), 0.0
        if dx_norm and pw_norm:
            if dx_norm == pw_norm:
                score += 120.0
            elif min(len(dx_norm), len(pw_norm)) >= 3 and (dx_norm in pw_norm or pw_norm in dx_norm):
                score += 75.0
            else:
                _pfx = re.compile(r"^(?:泌尿系统|泌尿系|呼吸系统|呼吸系|消化系统|消化系|神经系统|内分泌系统|血液系统|心血管|急性|慢性|原发性|继发性|双侧|单侧|左侧|右侧|轻度|中度|重度|良性|恶性)+")
                _sfx = re.compile(r"(?:继发(?:性)?|原发(?:性)?|良性|恶性|重度|中度|轻度)?(?:肿瘤|综合征|综合症|性疾病|疾病|病变|障碍|异常|伴发症|并发症|状态|期|型)+$")
                dx_stem = _sfx.sub("", _pfx.sub("", dx_norm) or dx_norm)
                pw_stem = _sfx.sub("", _pfx.sub("", pw_norm) or pw_norm)
                if len(dx_stem) >= 2 and len(pw_stem) >= 2:
                    if dx_stem == pw_stem:
                        score += 65.0
                    elif (dx_stem in pw_stem or pw_stem in dx_stem) and (min(len(dx_stem), len(pw_stem)) / max(len(dx_stem), len(pw_stem)) >= 0.45):
                        score += 42.0
                    else:
                        bg_dx = {dx_stem[i:i + 2] for i in range(max(0, len(dx_stem) - 1))}
                        bg_pw = {pw_stem[i:i + 2] for i in range(max(0, len(pw_stem) - 1))}
                        ov_n = len(bg_dx & bg_pw)
                        dice = (2.0 * ov_n) / max(1, len(bg_dx) + len(bg_pw))
                        if ov_n >= 2 and dice >= 0.45:
                            score += 45.0 * dice
        if c3 and ec3 and c3 == ec3:
            score += 36.0
        if c3 and eicd.startswith(c3):
            score += 8.0
        if score <= 0.0:
            continue
        if surgical is not None:
            score += 4.0 if bool(ent.get("surgical")) == bool(surgical) else (-45.0 if surgical is False and bool(ent.get("surgical")) else 0.0)
        for mod in ("急性", "慢性"):
            if dx and mod in dx and mod in pw:
                score += 6.0
        if score > best_score:
            best_score, best_ent = score, ent
    return best_ent if best_score >= 28.0 else None


def match_kb_v30_cards(profile, kb_v30=None):
    """Match primary diagnosis and clean_comorbidities dynamically to kb_v30_nhc100 cards."""
    entries = ((kb_v30 or load_kb_v30()) or {}).get("entries") or {}
    if not entries:
        return {"primary_card": None, "comorbidity_cards": []}
    primary_card = _match_single_kb_v30_entry(entries, profile.get("primary_dx_raw") or "", profile.get("code3") or "", profile.get("age"), profile.get("sex") or "", profile.get("surgical"), "primary")
    seen_keys = {primary_card["kb_key"]} if primary_card else set()
    comorbidity_cards = []
    for com in profile.get("clean_comorbidities") or ():
        c_card = _match_single_kb_v30_entry(entries, com, "", profile.get("age"), profile.get("sex") or "", None, "comorbidity")
        if c_card and c_card["kb_key"] not in seen_keys:
            seen_keys.add(c_card["kb_key"])
            comorbidity_cards.append(c_card)
    return {"primary_card": primary_card, "comorbidity_cards": comorbidity_cards}


def match_kb_pathway_anchor(profile, kb_v30=None):
    """Data-driven pathway anchor from kb_v30_nhc100.json (zero medcourse.kb dependency)."""
    ent = match_kb_v30_cards(profile, kb_v30=kb_v30).get("primary_card")
    if not ent:
        return None
    req_names = list(dict.fromkeys(
        _strip_noise(ex.get("name") or ex.get("key") if isinstance(ex, dict) else str(ex))
        for ex in (ent.get("exams_required") or ())
        if _strip_noise(ex.get("name") or ex.get("key") if isinstance(ex, dict) else str(ex))
    ))
    return {
        "kb_key": ent.get("kb_key"), "pathway": _strip_noise(ent.get("pathway") or ent.get("kb_key")),
        "exams_required": req_names[:24],
        "med_guidance": "；".join([_strip_noise(x) for x in (ent.get("core_med_classes") or ()) if _strip_noise(x)][:4]),
        "discharge_criteria": [_strip_noise(x) for x in (ent.get("discharge_criteria") or ()) if _strip_noise(x)][:4],
    }


def _compatible_adult_comorbidities(dx_raw, code3, age_val, rng):
    if age_val < 48.0:
        return []
    n_com = rng.choice((0, 1, 1, 2))
    if n_com <= 0:
        return []
    c3 = str(code3 or "")[:3].upper()
    compat = [
        cm for cm in _COMORBID_POOL_V30
        if cm not in dx_raw and dx_raw not in cm
        and not (cm == "2型糖尿病" and ("糖尿病" in dx_raw or c3 in ("E10", "E11")))
        and not (cm == "慢性肾脏病" and ("肾" in dx_raw or c3 in ("N17", "N18")))
        and not (cm == "心房颤动" and ("心房颤动" in dx_raw or c3 == "I48"))
        and not (cm == "冠状动脉粥样硬化性心脏病" and c3 in ("I20", "I21", "I25"))
        and not (cm == "慢性阻塞性肺疾病" and c3 == "J44")
    ]
    return rng.sample(compat, min(n_com, len(compat))) if compat else []


def _finalize_sampled_profiles(buckets, strata_order, n, id_prefix, seed, err_label):
    ordered = [buckets[st][i] for i in range(max((len(v) for v in buckets.values()), default=0)) for st in strata_order if i < len(buckets[st])]
    if len(ordered) < int(n):
        raise RuntimeError(f"Only sampled {len(ordered)} < {n} {err_label} (by_stratum={{{', '.join(f'{s}:{len(buckets[s])}' for s in strata_order)}}})")
    out = []
    for idx, prof in enumerate(ordered[:int(n)]):
        jid = f"{id_prefix}-{seed}-{idx:05d}"
        out.append({**prof, "idx": idx, "admission_id": jid, "admit_date": _fictional_date(jid)})
    return out


def sample_kb_v30_profiles(kb_v30=None, n=16, seed=20261401, id_prefix="V140B", dev_profiles=None, max_per_dx=1):
    """Sample balanced adult general med/surg profiles from kb_v30_nhc100 using v14_cohort_filter."""
    entries = list((((kb_v30 or load_kb_v30()) or {}).get("entries") or {}).values())
    if not entries:
        raise RuntimeError("KB_V30_EMPTY_FOR_SAMPLING")
    dev_sigs = {_profile_signature(p) for p in (dev_profiles or ())}
    base_q, rem = divmod(int(n), len(STRATA_ORDER))
    per_stratum = {st: base_q + (1 if i < rem else 0) for i, st in enumerate(STRATA_ORDER)}
    rng = random.Random(_seed_of(seed, id_prefix, "kb_v30_sample"))
    buckets, seen_sigs, dx_counts = {st: [] for st in STRATA_ORDER}, set(), collections.Counter()

    for st in STRATA_ORDER:
        need = per_stratum[st]
        if need <= 0:
            continue
        shuffled = list([e for e in entries if bool(e.get("surgical")) == (st == "elective_surgery")] or entries)
        rng.shuffle(shuffled)
        for relax_dx in (False, True):
            for ent in shuffled:
                if len(buckets[st]) >= need:
                    break
                dx_raw = str(ent.get("pathway") or ent.get("kb_key") or "").strip()
                if not relax_dx and dx_counts[dx_raw] >= max_per_dx:
                    continue
                ar = ent.get("age_range") or [25, 75]
                lo_i, hi_i = max(18, int(round(float(ar[0])))), min(84, int(round(float(ar[1]))))
                if hi_i < 18:
                    continue
                age_val = float(rng.randint(*( (lo_i, hi_i) if lo_i <= hi_i else (18, 75) )))
                sr = ent.get("sex_rule") or "any"
                sex = "女" if sr == "female_only" else ("男" if sr == "male_only" else rng.choice(("男", "女")))
                is_preg = bool(ent.get("pregnant_flag")) and sex == "女"
                proc = ent.get("procedure") or None
                surgical = bool(ent.get("surgical")) and bool(proc)
                lr = ent.get("los_range") or [5, 7]
                l_lo, l_hi = max(3, int(lr[0])), min(9, int(lr[1]))
                los = rng.randint(*( (l_lo, l_hi) if l_lo <= l_hi else (4, 7) ))
                cand = {
                    "admission_id": f"{id_prefix}-RAW-{ent['kb_key']}", "idx": 0, "admit_date": _fictional_date(f"{id_prefix}-{seed}-{ent['kb_key']}"),
                    "sex": sex, "age": age_val, "age_text": _age_text(age_val),
                    "dept": _coherent_dept(dx_raw, age_val, sex, is_preg, surgical, ent.get("dept_default")),
                    "primary_dx_raw": dx_raw, "code3": ent.get("code3") or "", "pregnant": is_preg, "gest_weeks": None, "los": los,
                    "surgical": surgical, "suggested_procedure": proc if surgical else None,
                    "clean_comorbidities": _compatible_adult_comorbidities(dx_raw, ent.get("code3") or "", age_val, rng),
                    "use_kb_pathway": True, "route_name": "kb_v30_route_b", "matched_kb_pathway": ent["kb_key"], "weight_source": "synthetic_profile",
                }
                if not _cohort_filter.is_eligible_adult_gen_med_surg(cand)[0]:
                    continue
                cand["synthetic_weight_kg"] = _v10_prompts._compute_synthetic_weight_kg_v10(cand)
                cand["stratum"] = _cohort_filter.classify_adult_stratum(cand)
                if cand["stratum"] != st or (sig := _profile_signature(cand)) in dev_sigs or sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                if dx_counts[dx_raw] >= 1:
                    cand["clinical_phenotype_seed"] = int(_seed_of(seed, id_prefix, dx_raw, int(dx_counts[dx_raw])))
                dx_counts[dx_raw] += 1
                buckets[st].append(cand)
    return _finalize_sampled_profiles(buckets, STRATA_ORDER, n, id_prefix, seed, "eligible adult kb_v30 profiles")


def _weighted_pick(rng, items_dict):
    if not items_dict:
        return None
    keys = list(items_dict.keys())
    wts = [max(0.0, float(items_dict[k] or 0)) for k in keys]
    return rng.choice(keys) if sum(wts) <= 0 else rng.choices(keys, weights=wts, k=1)[0]


def sample_macro_profiles(stats, n=16, seed=20261401, id_prefix="V140A", stratify=True, dev_profiles=None, max_per_dx=1):
    """Sample eligible adult general med/surg macro profiles from stats without medcourse.planner."""
    if not isinstance(stats, dict):
        raise ValueError("INVALID_STATS_OBJECT")
    dev_sigs = {_profile_signature(p) for p in (dev_profiles or ())}
    if not stratify:
        per_stratum, active_strata = {STRATA_ORDER[0]: int(n)}, (STRATA_ORDER[0],)
    else:
        base_q, rem = divmod(int(n), len(STRATA_ORDER))
        per_stratum, active_strata = {st: base_q + (1 if i < rem else 0) for i, st in enumerate(STRATA_ORDER)}, STRATA_ORDER

    joint_items, code3_map, dx_names_map = (stats.get("joint") or {}).get("items") or {}, stats.get("code3") or {}, stats.get("dx_names") or {}
    los_map, surg_map, proc_map, comorbid_map = stats.get("los") or {}, stats.get("surgery") or {}, stats.get("procedures") or {}, stats.get("comorbid") or {}
    buckets, dx_counts, seen_sigs, attempts, max_attempts = {st: [] for st in active_strata}, collections.Counter(), set(), 0, max(2000, int(n) * 200)

    while sum(len(v) for v in buckets.values()) < int(n) and attempts < max_attempts:
        raw_jid = f"{id_prefix}-{seed}-RAW{attempts:05d}"
        attempts += 1
        prng = random.Random(_seed_of(seed, raw_jid, "macro"))
        if joint_items:
            parts = str(_weighted_pick(prng, joint_items)).split("|")
            sex = parts[0] if parts and parts[0] in ("男", "女") else prng.choice(("男", "女"))
            age_band, ch = (parts[1] if len(parts) >= 2 else "40-65"), (parts[2] if len(parts) >= 3 else "K")
        else:
            sex, age_band, ch = prng.choice(("男", "女")), prng.choice(("18-40", "40-65", "65+")), prng.choice(list(code3_map.keys()) or ["K"])
        if age_band in ("0-1", "1-6", "6-18", "0-14"):
            continue
        age_val = float(prng.randint(18, 39) if age_band == "18-40" else (prng.randint(40, 64) if age_band == "40-65" else prng.randint(65, 82)))
        code3 = _weighted_pick(prng, (code3_map.get(ch) or {}).get("items") or {}) or ""
        dx_name = _weighted_pick(prng, (dx_names_map.get(code3) or {}).get("items") or {}) or ""
        if len(dx_name) < 2:
            continue
        try:
            los = max(3, min(9, int(_weighted_pick(prng, ((los_map.get(ch) or los_map.get("internal_med") or {}).get("items") or {"5": 1, "6": 1, "7": 1})))))
        except (TypeError, ValueError):
            los = 6
        s_items = (surg_map.get(ch) or surg_map.get("surgery") or {}).get("items") or {"yes": 1, "no": 1}
        surgical = prng.random() < (float(s_items.get("yes", 0)) / max(1.0, float(s_items.get("yes", 0)) + float(s_items.get("no", 0))))
        pname = _weighted_pick(prng, (proc_map.get(code3) or proc_map.get(ch) or {}).get("items") or {}) if surgical else None
        if surgical and (not pname or not any(w in str(pname) for w in _THERAPEUTIC_SURGERY_WORDS)):
            surgical, pname = False, None
        raw_cm = list(((comorbid_map.get(ch) or {}).get("items") or {}).keys())
        clean_comorbs = _clean_comorbidities(prng.sample(raw_cm, min(len(raw_cm), prng.choice((0, 1, 2)))) if raw_cm else _compatible_adult_comorbidities(dx_name, code3, age_val, prng), dx_name, age_val, sex)
        cand = {
            "admission_id": raw_jid, "idx": 0, "admit_date": _fictional_date(raw_jid), "sex": sex, "age": age_val, "age_text": _age_text(age_val),
            "dept": _coherent_dept(dx_name, age_val, sex, False, surgical, ""), "primary_dx_raw": dx_name, "code3": code3, "pregnant": False,
            "gest_weeks": None, "los": los, "surgical": surgical, "suggested_procedure": pname, "clean_comorbidities": clean_comorbs, "weight_source": "synthetic_profile",
        }
        if not _cohort_filter.is_eligible_adult_gen_med_surg(cand)[0]:
            continue
        cand["synthetic_weight_kg"] = _v10_prompts._compute_synthetic_weight_kg_v10(cand)
        cand["stratum"] = _cohort_filter.classify_adult_stratum(cand)
        st = cand["stratum"] if stratify else STRATA_ORDER[0]
        if len(buckets[st]) >= per_stratum[st] or (sig := _profile_signature(cand)) in dev_sigs or sig in seen_sigs:
            continue
        if dx_counts[dx_name] >= max_per_dx and attempts < max_attempts * 0.8:
            continue
        seen_sigs.add(sig)
        dx_counts[dx_name] += 1
        buckets[st].append(cand)
    return _finalize_sampled_profiles(buckets, active_strata, n, id_prefix, seed, "eligible adult profiles")


sample_disjoint_heldout_profiles = sample_macro_profiles


def _sample_personalized_vitals_hint(profile):
    """Deterministically generate adult baseline & discharge vitals hints without cloning defaults."""
    pheno_s = profile.get("clinical_phenotype_seed")
    prng = random.Random(_seed_of(20261401, profile["admission_id"], "vitals_hint", pheno_s) if pheno_s is not None else _seed_of(20261401, profile["admission_id"], "vitals_hint"))
    dx, comorbs = str(profile.get("primary_dx_raw") or ""), " ".join(profile.get("clean_comorbidities") or ())
    has_htn = ("高血压" in dx) or ("高血压" in comorbs)
    is_febrile = any(w in dx for w in ("急性", "感染", "炎", "脓")) and ("慢性" not in dx)
    t0, p0, r0, sbp0, dbp0, sbp1, dbp1 = 36.6, 80, 19, 128, 78, 122, 76
    for _ in range(12):
        t0, p0, r0 = (round(prng.uniform(37.9, 38.9), 1), prng.randint(88, 106), prng.randint(19, 23)) if is_febrile else (round(prng.uniform(36.2, 36.9), 1), prng.randint(68, 86), prng.randint(16, 20))
        sbp0, dbp0, sbp1, dbp1 = (prng.randint(146, 164), prng.randint(88, 96), prng.randint(122, 138), prng.randint(74, 86)) if has_htn else (prng.randint(110, 136), prng.randint(66, 84), prng.randint(112, 134), prng.randint(68, 82))
        if (t0, p0, r0, sbp0, dbp0) != (36.6, 80, 19, 128, 78):
            break
    return {
        "admit": {"T": t0, "P": p0, "R": r0, "SBP": sbp0, "DBP": dbp0},
        "discharge": {"T": round(prng.uniform(36.3, 36.8), 1), "P": prng.randint(68, 84) if (t0, p0) != (36.6, 80) else 74, "R": prng.randint(16, 19), "SBP": sbp1, "DBP": dbp1},
    }


# ---------------------------------------------------------------------------
# Layer 2: Prompt, Normalization, Contract, Generic Adult Audit & Critic
# ---------------------------------------------------------------------------

def _format_kb_v30_card_block(card, profile=None, role_label="主诊断临床路径知识卡", anchor_tag=True):
    j3 = lambda key, dflt="": "；".join(_strip_noise(x) for x in (card.get(key) or ())[:3] if _strip_noise(x)) or dflt
    med_s = "；".join([_strip_noise(x) for x in (card.get("core_med_classes") or ())[:4] if _strip_noise(x)]) or "按适应证规范个体化用药"
    req_s = "、".join(_strip_noise(x) for x in (card.get("exams_required") or ())[:6] if _strip_noise(x)) or "按病情需要完善基础评估"
    src_file, src_type = str(card.get("source_file") or "").strip(), str(card.get("source_type") or "").strip()
    hdr_prefix = f"国家卫健委临床路径参考（{src_file}）：" if (anchor_tag and src_file and (src_file.startswith("nhc") or "nhc" in src_type.lower())) else (f"临床指南/路径参考（{src_file}）：" if src_file else "知识库参考条目（未附来源文件）：")
    lines = [
        f"- 【{role_label}】（{hdr_prefix}{_strip_noise(card.get('pathway') or card.get('kb_key'))}，kb_key={card.get('kb_key')}）：",
        f"  * 诊断依据：{j3('diagnostic_criteria', '结合症状体征与核心检查确立')}",
        f"  * 推荐检查项目（按本例临床指征选用）：{req_s}",
        f"  * 复查监测：{j3('exams_followup', '按病情复查异常指标')}",
        f"  * 核心用药与注意：{med_s}",
    ]
    for lbl, val in (("术前前提/处置时机", j3("preop_prerequisites")), ("抗菌药物原则", _strip_noise(card.get("antibiotic_rule") or "")), ("临床红线", j3("clinical_redlines"))):
        if val:
            lines.append(f"  * {lbl}：{val}")
    lines.append(f"  * 出院参考标准：{j3('discharge_criteria', '症状缓解且指标稳定')}")
    return "\n".join(lines)


def build_script_prompt(profile):
    """Build Layer 2 prompt with adult demographics + Strong-B kb_v30 multi-card grounding."""
    prof_eff = dict(profile)
    prof_eff.setdefault("synthetic_weight_kg", _v10_prompts._compute_synthetic_weight_kg_v10(prof_eff))
    if prof_eff["synthetic_weight_kg"] is None:
        prof_eff["synthetic_weight_kg"] = _v10_prompts._compute_synthetic_weight_kg_v10(prof_eff)
    prof_eff.setdefault("weight_source", "synthetic_profile")
    comorb_note = "、".join(prof_eff.get("clean_comorbidities") or ()) or "无预设慢病（如有确需伴随诊断须补充清晰客观依据）"
    vh, extra_hints = _sample_personalized_vitals_hint(prof_eff), []
    if prof_eff.get("use_kb_pathway", True):
        cards = match_kb_v30_cards(prof_eff)
        if cards.get("primary_card") is not None:
            extra_hints.append(_format_kb_v30_card_block(cards["primary_card"], prof_eff, "主诊断临床路径知识卡", True))
        for c_card in cards.get("comorbidity_cards") or ():
            extra_hints.append(_format_kb_v30_card_block(c_card, prof_eff, "伴随慢病/合并症知识卡", False))
    age_val, sex_val = float(prof_eff.get("age") if prof_eff.get("age") is not None else 40.0), str(prof_eff.get("sex") or "")
    pf_hint = "个人史（烟酒史等）、家族史（男性严禁写月经史或孕产史）" if sex_val == "男" else ("个人史、婚育及绝经史、家族史（严禁写成育龄女性）" if (sex_val == "女" and age_val >= 56.0) else "个人史、婚育史（含孕产次如适用）、家族史")
    return _v10_prompts.build_v10_script_prompt(prof_eff, vh, extra_hints, pf_hint, comorb_note, "")


def _check_bool_field(obj, key, path):
    if isinstance(obj, dict) and key in obj and obj[key] is not None and not isinstance(obj[key], bool):
        raise ScriptValidationError("contract_error", "CONTRACT_INVALID_BOOL_FIELD", path, obj[key], (True, False))


def normalize_script_format(raw_obj, profile):
    """Format-only normalizer: preserves clinical truth/evidence/timestamps with zero silent semantic rewriting."""
    if not isinstance(raw_obj, dict):
        raise ScriptValidationError("json_syntax_error", "SCRIPT_NOT_JSON_DICT", "$", type(raw_obj).__name__, "dict")
    req_root_keys = ("chief_complaint", "diagnosis_plan", "exams", "treatments", "daily_states")
    missing_root = [k for k in req_root_keys if k not in raw_obj]
    if missing_root:
        raise ScriptValidationError("contract_error", "CONTRACT_MISSING_ROOT_KEYS", "$", sorted(str(k) for k in raw_obj.keys()), req_root_keys, ",".join(missing_root))

    for i_e, ex_b in enumerate(raw_obj.get("exams") or []):
        _check_bool_field(ex_b, "pending_at_discharge", f"exams[{i_e}].pending_at_discharge")
    dp_b = raw_obj.get("diagnosis_plan") if isinstance(raw_obj.get("diagnosis_plan"), dict) else {}
    for i_s, s_b in enumerate(dp_b.get("secondary_diagnoses") or []):
        _check_bool_field(s_b, "at_admission", f"diagnosis_plan.secondary_diagnoses[{i_s}].at_admission")
    tr_b = raw_obj.get("treatments") if isinstance(raw_obj.get("treatments"), dict) else {}
    for i_m, m_b in enumerate(tr_b.get("medications") or []):
        _check_bool_field(m_b, "discharge_med", f"treatments.medications[{i_m}].discharge_med")
    if isinstance(tr_b.get("surgery"), dict):
        for s_bk in ("has_drain", "has_pathology"):
            _check_bool_field(tr_b["surgery"], s_bk, f"treatments.surgery.{s_bk}")

    script = copy.deepcopy(raw_obj)
    script["dept"] = profile["dept"]
    for txt_k in ("chief_complaint", "hpi", "past_history", "personal_family_history", "general_pe", "specialty_pe"):
        script[txt_k] = _strip_noise(script.get(txt_k) or "")
    w_raw = script.get("weight_kg")
    if w_raw is not None and w_raw != "":
        try:
            script["weight_kg"] = round(float(w_raw), 2)
        except (TypeError, ValueError) as exc_w:
            raise ValueError("CONTRACT_INVALID_WEIGHT_VALUE") from exc_w
    else:
        script["weight_kg"] = None
    if raw_obj.get("weight_source") is not None:
        script["weight_source"] = str(raw_obj["weight_source"]).strip()
    if raw_obj.get("synthetic_weight_kg") is not None:
        script["synthetic_weight_kg"] = float(raw_obj["synthetic_weight_kg"])

    alias_diffs, tr = [], dict(script.get("treatments") or {})
    raw_surg = tr.get("surgery")
    if raw_surg is not None:
        if not isinstance(raw_surg, dict):
            raise ValueError("CONTRACT_SURGERY_MUST_BE_DICT_OR_NULL")
        s_out = {
            "name": _strip_noise(raw_surg.get("name") or ""), "do_day": raw_surg.get("do_day"),
            "plan_decide_day": raw_surg.get("plan_decide_day"), "plan_decide_hm": _norm_hm_strict(raw_surg.get("plan_decide_hm")),
            "preop_trigger_exam_id": _opt_str(raw_surg.get("preop_trigger_exam_id")),
            "pre_hm": _norm_hm_strict(raw_surg.get("pre_hm")), "planned_op_start_hm": _norm_hm_strict(raw_surg.get("planned_op_start_hm")),
            "planned_op_end_hm": _norm_hm_strict(raw_surg.get("planned_op_end_hm")), "op_start_hm": _norm_hm_strict(raw_surg.get("op_start_hm")),
            "op_end_hm": _norm_hm_strict(raw_surg.get("op_end_hm")), "post_hm": _norm_hm_strict(raw_surg.get("post_hm")),
            "anesthesia": _strip_noise(raw_surg.get("anesthesia") or ""), "preop_eval": _strip_noise(raw_surg.get("preop_eval") or ""),
            "intraop_detail": _strip_noise(raw_surg.get("intraop_detail") or ""),
            "has_drain": bool(raw_surg.get("has_drain", False)), "has_pathology": bool(raw_surg.get("has_pathology", False)),
            "postop_plan": _strip_noise(raw_surg.get("postop_plan") or ""),
            "anesthesia_and_pacu_detail": _strip_noise(raw_surg.get("anesthesia_and_pacu_detail") or ""),
        }
        for hm_k in ("anes_start_hm", "pacu_in_hm", "ward_return_hm"):
            rv = _opt_nonempty(raw_surg.get(hm_k))
            s_out[hm_k] = None if rv is None else (_norm_hm_strict(rv) or rv)
        raw_drd = raw_surg.get("drain_remove_day")
        try:
            s_out["drain_remove_day"] = None if (raw_drd is None or raw_drd == "") else int(raw_drd)
        except (TypeError, ValueError) as exc_drd:
            raise ValueError(f"CONTRACT_SURGERY_INVALID_DRAIN_REMOVE_DAY:{raw_drd}") from exc_drd
        raw_dr_hm = raw_surg.get("drain_remove_hm")
        s_out["drain_remove_hm"] = (_sanitize_hm(str(raw_dr_hm), "") or None) if (raw_dr_hm is not None and str(raw_dr_hm).strip()) else None
        if raw_surg.get("surgical_bleed_risk") is not None:
            s_out["surgical_bleed_risk"] = str(raw_surg["surgical_bleed_risk"]).strip()
        tr["surgery"] = s_out
    else:
        tr["surgery"] = None

    allowed_kinds = ("检验", "影像", "功能", "内镜", "造影", "穿刺", "培养", "病理", "取材", "其他")
    norm_exams, seen_eids = [], set()
    for idx, ex in enumerate(list(script.get("exams") or []), 1):
        if not isinstance(ex, dict):
            raise ValueError(f"CONTRACT_EXAM_NOT_DICT:{idx}")
        eid = str(ex.get("id") or f"E{idx}").strip()
        if eid in seen_eids:
            raise ValueError(f"CONTRACT_DUPLICATE_EXAM_ID:{eid}")
        seen_eids.add(eid)
        ekind_raw = _strip_noise(ex.get("kind") or "")
        ekind = _v10_proj._EXAM_KIND_ALIASES.get(ekind_raw.lower(), ekind_raw)
        if ekind != ekind_raw:
            alias_diffs.append({"path": f"exams[{idx - 1}].kind", "from": ekind_raw, "to": ekind, "reason": "enum_alias"})
        if ekind not in allowed_kinds:
            raise ScriptValidationError("contract_error", "CONTRACT_INVALID_EXAM_KIND", f"exams[{idx - 1}].kind", ekind, allowed_kinds, eid)
        norm_exams.append({
            "id": eid, "name": _strip_noise(ex.get("name") or ""), "kind": ekind, "exam_status": str(ex.get("exam_status") or "").strip(),
            "order_day": ex.get("order_day"), "order_hm": _norm_hm_strict(ex.get("order_hm")),
            "result_day": ex.get("result_day"), "result_hm": _norm_hm_strict(ex.get("result_hm")),
            "pending_at_discharge": bool(ex.get("pending_at_discharge", False)), "finding": _strip_noise(ex.get("finding") or ""),
            "clinical_response": _strip_noise(ex.get("clinical_response") or ""),
            "structured_metrics": dict(ex.get("structured_metrics")) if isinstance(ex.get("structured_metrics"), dict) else {},
        })
    script["exams"] = norm_exams

    dp = dict(script.get("diagnosis_plan") or {})
    admit_state, discharge_state, traj = str(dp.get("admit_state") or "").strip(), str(dp.get("discharge_state") or "").strip(), str(dp.get("trajectory") or "").strip()
    if not traj and admit_state in ("确诊", "疑似"):
        traj = f"{admit_state}->{discharge_state if discharge_state in ('确诊', '疑似') else admit_state}"
    if not discharge_state and "->" in traj:
        discharge_state = traj.split("->", 1)[1].strip()
    sec_norm, diff_norm = [], []
    for sd_item in (dp.get("secondary_diagnoses") or [])[:4]:
        if not isinstance(sd_item, dict):
            raise ValueError("CONTRACT_SECONDARY_NOT_DICT")
        sec_norm.append({"name": _strip_noise(sd_item.get("name") or ""), "source": str(sd_item.get("source") or "").strip(), "at_admission": sd_item.get("at_admission"), "exam_id": _opt_str(sd_item.get("exam_id")), "basis": _strip_noise(sd_item.get("basis") or "")})
    for df in (dp.get("differentials") or [])[:3]:
        if not isinstance(df, dict):
            raise ValueError("CONTRACT_DIFF_NOT_DICT")
        exid_raw = df.get("exclude_exam_id")
        diff_norm.append({"name": _strip_noise(df.get("name") or ""), "reason": _strip_noise(df.get("reason") or ""), "status": str(df.get("status") or ("excluded_inpatient" if exid_raw else "")).strip(), "exclude_exam_id": _opt_str(exid_raw), "exclude_basis": _strip_noise(df.get("exclude_basis") or "")})
    pdx_full = _strip_noise(dp.get("primary_dx_full") or "")
    dc_dx_full = _opt_nonempty(dp.get("discharge_dx_full"))
    script["diagnosis_plan"] = {
        "trajectory": traj, "primary_dx_full": pdx_full, "admit_dx_name": _strip_noise(dp.get("admit_dx_name") or pdx_full),
        **({"discharge_dx_full": _strip_noise(dc_dx_full)} if dc_dx_full else {}),
        "admit_state": admit_state, "discharge_state": discharge_state, "prior_evidence_source": _strip_noise(dp.get("prior_evidence_source") or ""),
        "confirm_exam_id": _opt_str(dp.get("confirm_exam_id")), "confirm_basis": _strip_noise(dp.get("confirm_basis") or ""),
        "secondary_diagnoses": sec_norm, "differentials": diff_norm,
    }

    norm_meds = []
    for idx, m in enumerate(list(tr.get("medications") or []), 1):
        if not isinstance(m, dict):
            raise ValueError(f"CONTRACT_MED_NOT_DICT:{idx}")
        bt_raw = str(m.get("basis_type") or "").strip()
        bt = _v10_proj._BASIS_TYPE_ALIASES.get(bt_raw.lower(), bt_raw)
        if bt != bt_raw:
            alias_diffs.append({"path": f"treatments.medications[{idx - 1}].basis_type", "from": bt_raw, "to": bt, "reason": "enum_alias"})
        raw_gn, raw_shm = _opt_nonempty(m.get("generic_name")), str(m.get("stop_hm") or "").strip()
        raw_pcd = m.get("planned_course_days")
        pcd_val = int(raw_pcd) if (isinstance(raw_pcd, (int, float)) and not isinstance(raw_pcd, bool) and int(raw_pcd) > 0) else None
        norm_meds.append({
            "name": _strip_noise(m.get("name") or ""), "generic_name": raw_gn or _clean_paren_ws(m.get("name") or ""),
            "dose": _strip_noise(m.get("dose") or ""), "route": _strip_noise(m.get("route") or ""), "freq": _strip_noise(m.get("freq") or ""),
            "basis_type": bt, "trigger_exam_id": _opt_str(m.get("trigger_exam_id")),
            "decide_day": m.get("decide_day"), "decide_hm": _norm_hm_strict(m.get("decide_hm")),
            "start_day": m.get("start_day"), "start_hm": _norm_hm_strict(m.get("start_hm")),
            "stop_day": int(m["stop_day"]) if m.get("stop_day") is not None else None,
            "stop_hm": _sanitize_hm(raw_shm, "") if raw_shm else None,
            "hold_windows": _norm_hold_windows(m.get("hold_windows")) if m.get("hold_windows") is not None else [],
            "target_condition": _strip_noise(m.get("target_condition") or ""), "indication": _strip_noise(m.get("indication") or ""),
            "discharge_med": bool(m.get("discharge_med", False)), "iv_rate_spec": _opt_nonempty(m.get("iv_rate_spec")),
            "discharge_course": _opt_nonempty(m.get("discharge_course")),
            **({"planned_course_days": pcd_val} if pcd_val is not None else {}),
            **({"med_order_id": str(m["med_order_id"]).strip()} if m.get("med_order_id") is not None else {}),
        })
    tr["medications"] = norm_meds

    raw_sup_actions = tr.get("supportive_actions")
    if raw_sup_actions is None and tr.get("supportive_care"):
        raise ValueError("CONTRACT_SUPPORTIVE_NO_TIMESTAMPS")
    norm_sup = []
    for idx, sa in enumerate(list(raw_sup_actions or []), 1):
        if not isinstance(sa, dict):
            raise ValueError("CONTRACT_SUPPORTIVE_NO_TIMESTAMPS")
        bt_raw = str(sa.get("basis_type") or "").strip()
        bt = _v10_proj._BASIS_TYPE_ALIASES.get(bt_raw.lower(), bt_raw)
        if bt != bt_raw:
            alias_diffs.append({"path": f"treatments.supportive_actions[{idx - 1}].basis_type", "from": bt_raw, "to": bt, "reason": "enum_alias"})
        raw_inv = sa.get("is_invasive_procedure")
        norm_sup.append({
            "action": _strip_noise(sa.get("action") or ""), "basis_type": bt, "trigger_exam_id": _opt_str(sa.get("trigger_exam_id")),
            "decide_day": sa.get("decide_day"), "decide_hm": _norm_hm_strict(sa.get("decide_hm")),
            "start_day": sa.get("start_day"), "start_hm": _norm_hm_strict(sa.get("start_hm")),
            "stop_day": sa.get("stop_day"), "stop_hm": _norm_hm_strict(sa.get("stop_hm")) if sa.get("stop_hm") is not None else None,
            **({"is_invasive_procedure": bool(raw_inv)} if raw_inv is not None else {}),
        })
    tr["supportive_actions"], tr["supportive_care"], script["treatments"] = norm_sup, [s["action"] for s in norm_sup], tr

    norm_daily = []
    for row in list(script.get("daily_states") or []):
        if not isinstance(row, dict) or row.get("day") is None:
            raise ValueError("CONTRACT_DAILY_STATE_INVALID_ROW")
        bedside = _strip_noise(row.get("bedside_symptoms_signs") or row.get("symptoms_and_signs") or "")
        ds_rec = {
            "day": int(row["day"]), "obs_hm": _norm_hm_strict(row.get("obs_hm") or ("09:30" if int(row["day"]) == 0 else "08:30")),
            "T": round(float(row["T"]), 1) if row.get("T") is not None else None,
            "P": int(float(row["P"])) if row.get("P") is not None else None,
            "R": int(float(row["R"])) if row.get("R") is not None else None,
            "SBP": int(float(row["SBP"])) if row.get("SBP") is not None else None,
            "DBP": int(float(row["DBP"])) if row.get("DBP") is not None else None,
            "bedside_symptoms_signs": bedside, "symptoms_and_signs": bedside,
            "bedside_monitoring": _strip_noise(row.get("bedside_monitoring") or ""),
        }
        if row.get("timed_observations") is not None:
            ds_rec["timed_observations"] = row["timed_observations"]
        norm_daily.append(ds_rec)
    norm_daily.sort(key=lambda x: (x["day"], x["obs_hm"] or ""))
    script["daily_states"] = norm_daily
    if alias_diffs:
        script["canonicalization_diff"] = list(script.get("canonicalization_diff") or []) + alias_diffs
    return script


def canonicalize_script_clock_and_sets(script, profile):
    """v1.4.0 semantic-preserving guard: format/enum aliases + identical-duplicate dedupe only."""
    return _v10_proj.normalize_and_guard_script_v10(script, profile)


def _align_same_day_routine_clocks_v10(script):
    """Align cosmetic same-day minute ordering on routine exams/orders without crossing surgical boundaries."""
    if not isinstance(script, dict):
        return script
    sc = copy.deepcopy(script)
    surg = (sc.get("treatments") or {}).get("surgery")
    do_d = int(surg["do_day"]) if isinstance(surg, dict) and surg.get("do_day") is not None else None
    op_start, op_end = (str(surg.get("op_start_hm") or ""), str(surg.get("op_end_hm") or "")) if isinstance(surg, dict) else ("", "")
    exams = sc.get("exams") or []
    for ex in exams:
        if not isinstance(ex, dict) or ex.get("pending_at_discharge") or ex.get("order_day") is None or ex.get("result_day") is None:
            continue
        ohm, rhm = str(ex.get("order_hm") or ""), str(ex.get("result_hm") or "")
        if int(ex["order_day"]) == int(ex["result_day"]) and ohm and rhm and ohm > rhm:
            if not (do_d is not None and int(ex["order_day"]) == do_d and op_end and rhm < op_end <= ohm):
                ex["order_hm"] = rhm
    ex_by_id = {e.get("id"): e for e in exams if isinstance(e, dict) and e.get("id")}
    tr = sc.get("treatments") or {}
    for bucket in ("medications", "supportive_actions"):
        for item in (tr.get(bucket) or []):
            if not isinstance(item, dict):
                continue
            dd, sd, dhm, shm = item.get("decide_day"), item.get("start_day"), str(item.get("decide_hm") or ""), str(item.get("start_hm") or "")
            tex = ex_by_id.get(item.get("trigger_exam_id")) if item.get("trigger_exam_id") else None
            if isinstance(tex, dict) and not tex.get("pending_at_discharge") and dd is not None and tex.get("result_day") is not None:
                if int(tex["result_day"]) == int(dd) and dhm and str(tex.get("result_hm") or "") > dhm:
                    if not (do_d is not None and int(dd) == do_d and op_start and op_end and dhm < op_start and str(tex["result_hm"]) >= op_end):
                        dhm = item["decide_hm"] = str(tex["result_hm"])
            if dd is not None and sd is not None and int(dd) == int(sd) and dhm and shm and dhm > shm:
                if not (do_d is not None and int(dd) == do_d and op_start and shm < op_start <= dhm):
                    shm = item["start_hm"] = dhm
            spd, sphm = item.get("stop_day"), str(item.get("stop_hm") or "")
            if sd is not None and spd is not None and int(sd) == int(spd) and shm and sphm and shm > sphm:
                item["stop_hm"] = shm
    if do_d is not None and op_end and isinstance(surg, dict) and surg.get("post_hm"):
        post_hm_s, daily_rows = str(surg["post_hm"]), sc.get("daily_states") or []
        postop_rows = [r for r in daily_rows if isinstance(r, dict) and r.get("day") is not None and int(r["day"]) == do_d and str(r.get("obs_hm") or "") >= op_end]
        if postop_rows and not any(str(r.get("obs_hm") or "") <= post_hm_s for r in postop_rows):
            used_ts = {(int(r["day"]), str(r.get("obs_hm") or "")) for r in daily_rows if isinstance(r, dict) and r.get("day") is not None}
            if (do_d, post_hm_s) not in used_ts:
                min(postop_rows, key=lambda r: str(r.get("obs_hm") or ""))["obs_hm"] = post_hm_s
                sc["daily_states"] = sorted(daily_rows, key=lambda r: (int(r.get("day") or 0), str(r.get("obs_hm") or "")))
    return sc


def build_admission_snapshot(profile, script):
    """Construct immutable admission baseline snapshot strictly from Layer 1 + <=09:30 Day-0 baseline."""
    dp = (script or {}).get("diagnosis_plan") or {}
    d0_cands = [d for d in (script.get("daily_states") or []) if int(d["day"]) == 0 and d.get("obs_hm") and _ts(0, d["obs_hm"]) <= (0, "09:30")]
    d0 = max(d0_cands, key=lambda d: d["obs_hm"]) if d0_cands else next((d for d in (script.get("daily_states") or []) if int(d["day"]) == 0), {})
    admit_exams = [{"id": e["id"], "name": e["name"], "finding": e["finding"], "result_day": int(e["result_day"]), "result_hm": e["result_hm"]} for e in (script.get("exams") or []) if not e.get("pending_at_discharge") and _ts(e["result_day"], e["result_hm"]) <= (0, "09:30")]
    admit_secs = [{"name": s["name"], "source": s["source"], "basis": s["basis"]} for s in (dp.get("secondary_diagnoses") or []) if s.get("source") in ("pre_existing", "admit_finding")]
    admit_dx, primary_dx_full = _strip_noise(dp.get("admit_dx_name") or ""), dp.get("primary_dx_full") or ""
    if dp.get("admit_state") == "疑似" and admit_dx:
        eff_admit_dx = admit_dx
    else:
        eff_admit_dx = _v10_proj.check_unreported_staging_v10(primary_dx_full, script, (0, "09:30"), "HR", "causal", is_primary=True).get("masked_name") or primary_dx_full
    return {
        "admit_date": profile["admit_date"], "admit_hm": "09:30", "dept": script.get("dept") or profile.get("dept"),
        "sex": profile["sex"], "age": float(profile["age"]), "age_text": profile["age_text"],
        "weight_kg": script.get("weight_kg"), "chief_complaint": script.get("chief_complaint") or "",
        "T": d0.get("T"), "P": d0.get("P"), "R": d0.get("R"), "SBP": d0.get("SBP"), "DBP": d0.get("DBP"),
        "specialty_pe": script.get("specialty_pe") or "", "primary_dx_full": primary_dx_full, "admit_dx_full": eff_admit_dx,
        "admit_state": dp.get("admit_state") or "确诊", "secondary_diagnoses": admit_secs, "admit_reported_exams": admit_exams,
    }


# ---------------------------------------------------------------------------
# Generic Exam Evidence, Future-Exam Leak & Alignment Guards
# ---------------------------------------------------------------------------

def _extract_exam_num_unit_pairs(finding):
    return re.findall(
        r"(\d+(?:\.\d+)?)\s*(mmol/L|μmol/L|umol/L|ng/mL|pg/mL|mg/L|g/L|U/L|g/24h|mg/24h|mg/g|mg/mmol|mL/min|ml/min|%|mmHg|kPa|mm|cm|×10|g(?![A-Za-z/]))",
        str(finding or ""),
        re.I,
    )


def _extract_exam_numeric_pairs(finding):
    return [n for n, _ in _extract_exam_num_unit_pairs(finding)]


def _norm_unit_tok(u):
    s = str(u or "").strip().lower().replace("μ", "u")
    if s in ("g/24h", "g"):
        return "g_mass"
    if s in ("mg/24h", "mg"):
        return "mg_mass"
    return s


def _alias_in_lab_text(alias, raw_txt):
    if not alias:
        return False
    if alias == "血红蛋白":
        return bool(re.search(r"(?<!糖化)血红蛋白", raw_txt))
    if alias.isascii():
        sfx = "" if alias.endswith("%") else (r"(?![A-Za-z0-9])" if alias[-1].isdigit() else r"(?![A-Za-z])")
        return bool(re.search(rf"(?<![A-Za-z]){re.escape(alias)}{sfx}", raw_txt, 0 if alias in ("Hb", "RF", "ANA", "ANCA") else re.I))
    if any(ord(c) < 128 and c.isalpha() for c in alias):
        pfx = r"(?<![A-Za-z])" if (ord(alias[0]) < 128 and alias[0].isalpha()) else ""
        sfx = r"(?![A-Za-z0-9])" if alias[-1].isdigit() else (r"(?![A-Za-z])" if (ord(alias[-1]) < 128 and alias[-1].isalpha()) else "")
        return bool(re.search(rf"{pfx}{re.escape(alias)}{sfx}", raw_txt, re.I))
    return alias in raw_txt


def _collect_lab_alias_expansions(raw_txt, existing_txt=None):
    tgt, extra = (raw_txt if existing_txt is None else existing_txt), []
    for grp in _PRE_HIST_BIDIR_LAB_GROUPS:
        if any(_alias_in_lab_text(al, raw_txt) for al in grp):
            extra.extend(al for al in grp if al not in tgt and al not in extra)
    return extra


def _exam_bidir_lab_tokens(exam):
    if not isinstance(exam, dict) or not ((exam.get("kind") == "检验") or any(k in str(exam.get("name") or "") for k in ("血常规", "免疫", "风湿", "抗体", "炎症", "血沉"))):
        return []
    raw_e = f"{exam.get('name') or ''} {exam.get('finding') or ''}".strip()
    return _collect_lab_alias_expansions(raw_e, existing_txt="") if raw_e else []


def _strip_pending_order_subclauses(text):
    out_lines = []
    for ln in str(text or "").splitlines():
        segs, rebuilt = re.split(r"([。；;])", ln), []
        for idx_s in range(0, len(segs), 2):
            sent, sep = segs[idx_s], segs[idx_s + 1] if idx_s + 1 < len(segs) else ""
            if sent.strip():
                kept = []
                for cl in re.split(r"[，,]", sent):
                    if not cl.strip():
                        continue
                    cl_for_assert = re.sub(r"(?:待|未|尚未|(?:继续)?等待[^\n，,]{0,90}|(?:关注|留意|追踪|追查|跟进)[^\n，,]{0,24})回报|^\s*(?:若|如|倘若|一旦)[^\n，,]{0,48}", "", cl)
                    if not (_PENDING_ORDER_TAIL_RE.search(cl) and not _RESULT_ASSERT_RE.search(cl_for_assert)):
                        kept.append(cl)
                rebuilt.append("，".join(kept) + sep)
            else:
                rebuilt.append(sent + sep)
        out_lines.append("".join(rebuilt))
    return "\n".join(out_lines)


def _strict_num_in_text(num_str, txt):
    return bool(re.search(rf"(?<!\d)(?<!\d\.){re.escape(str(num_str))}(?!\d|\.\d)", str(txt or "")))


def _is_genuine_exam_num_leak(num_str, sent, fe_finding):
    s_val = str(num_str or "").strip()
    if not s_val:
        return False
    if "." in s_val:
        return _strict_num_in_text(s_val, sent)
    txt, ff = str(sent or ""), str(fe_finding or "")
    skip_spans = (
        [(m.start(), m.end()) for m in re.finditer(r"20\d{2}-\d{2}-\d{2}|(?<!\d)\d{1,2}:\d{2}(?!\d)", txt)]
        + [(m.start(1), m.end(1)) for m in re.finditer(r"(?:^|[\n\s；;。])(\d{1,2}[、\.])(?!\d)", txt)]
    )
    pct_only_required = bool(re.search(rf"(?<!\d){re.escape(s_val)}\s*%", ff)) and not bool(re.search(rf"(?<!\d){re.escape(s_val)}\s*(?:mmol|umol|μmol|mg|g|ml|U|IU|pg|ng|cm|mm|kPa|mmHg|×|x)", ff, re.I))
    for m in re.finditer(rf"(?<!\d)(?<!\d\.){re.escape(s_val)}(?!\d|\.\d)", txt):
        st, en = m.start(), m.end()
        if any(a <= st and en <= b for a, b in skip_spans) or ((st == 0 or txt[st - 1] in " \t\n；;。，,、：:") and re.match(r"^[、\.](?!\d)", txt[en:])):
            continue
        if re.search(r"[GAga]\s*$", txt[max(0, st - 2):st]) or re.match(r"^\s*(?:年|个月|月|周|天|日|小时|次|级|期|型|岁|床|例|点|组|人)", txt[en:]):
            continue
        if pct_only_required and not re.match(r"^\s*%", txt[en:]):
            continue
        return True
    return False


def _find_future_imaging_alias_leaks(spec, text, script):
    """Detect unreported/pending imaging results leaked via modality aliases, exempting pre-admission and pending clauses."""
    if not isinstance(script, dict) or (spec or {}).get("role") == "DS" or not text:
        return []
    now, rep_alias_groups, fut_img_exams = _ts(spec["day"], spec["time"]), set(), []
    for ex in script.get("exams") or []:
        if not isinstance(ex, dict):
            continue
        nm = str(ex.get("name") or "")
        matched_grps = [i for i, grp in enumerate(_IMAGING_ALIAS_GROUPS_V11) if any(w in nm for w in grp)]
        if not matched_grps or ((ex.get("kind") != "影像") and not matched_grps):
            continue
        if (not ex.get("pending_at_discharge")) and _ts(ex["result_day"], ex["result_hm"]) <= now:
            rep_alias_groups.update(matched_grps)
        else:
            fut_img_exams.append((ex, matched_grps))
    if not fut_img_exams:
        return []
    pre_txt, leaks = _v10_proj._pre_admission_prior_text(script), []
    for sm in re.finditer(r"[^。\n]+", str(text)):
        sent_full = sm.group(0)
        sent_pre_admit = bool(re.search(r"院前|外院|既往|门诊|入院前", sent_full))
        for seg_s in re.split(r"[；;]+", sent_full):
            sent = seg_s.strip()
            if not sent or _PENDING_CLAUSE_RE.search(sent) or re.search(r"院前|外院|既往|门诊|入院前", sent):
                continue
            if sent_pre_admit and not re.search(r"入院后|住院期间|住院第|院内|术后复查|入院复查|本次住院|入院时|入院查", sent):
                continue
            if re.search(r"(?:待|拟|计划|尚未|未回报|未见回报|完善中)[^，,。；;\n]{0,16}$", sent) and not re.search(r"示|提示|显示|未见异常|未见实质|未见明显|阴性|不支持", sent):
                continue
            if not re.search(r"示|提示|显示|回报|结果|未见|阴性|正常|异常|考虑|可见|无明显|不支持|排除", sent):
                continue
            for fe, m_grps in fut_img_exams:
                unrep_grps = [g for g in m_grps if g not in rep_alias_groups]
                if not unrep_grps:
                    continue
                cand_toks = [
                    tk for tk in _v10_proj._expand_exam_match_tokens(fe)
                    if tk not in _v10_proj._GENERIC_EXAM_WORDS and any(tk in _IMAGING_ALIAS_GROUPS_V11[g] or any(w in tk for w in _IMAGING_ALIAS_GROUPS_V11[g]) for g in unrep_grps)
                ]
                if cand_toks and any(tk in sent for tk in cand_toks):
                    if any(tk in pre_txt for tk in cand_toks) and not re.search(r"入院后|住院期间|院内|今日复查|新查", sent):
                        continue
                    leaks.append((f"{fe.get('id')}:{fe.get('name')}@{fe.get('result_day')}d_{fe.get('result_hm')}", sent[:90]))
                    break
    return leaks


_IMAGING_SITES_V147 = (
    "胸", "肺", "腹", "髋", "膝", "腰椎", "颈椎", "胸椎", "骨盆", "肩", "踝", "腕",
    "足", "手", "头", "颅", "脊柱", "股骨", "胫", "腓", "尺", "桡", "肱", "锁骨", "肋骨",
)


def _token_matches_exam_clause(tok, fe_name, clause):
    """Ensure bare generic modality tokens like 'X线片' do not cross-collide across different anatomical sites."""
    if not _alias_in_lab_text(tok, clause):
        return False
    if tok == "X线片":
        for m in re.finditer(r"X线片", clause):
            pfx = clause[max(0, m.start() - 10):m.start()]
            pfx_sites = [st for st in _IMAGING_SITES_V147 if st in pfx]
            if not pfx_sites or all(st in str(fe_name or "") for st in pfx_sites):
                return True
        return False
    return True


def _find_explicit_unreported_exam_result_leaks(text, day, hm, exams, profile=None, role="", surg=None):
    """Detect explicit unreported exam result claims including same-name repeat exams and HR intraday leaks."""
    txt = str(text or "")
    if not txt.strip() or not exams:
        return []
    now_key, clauses, leaks, seen = _ts(int(day), str(hm or "00:00")), [cl.strip() for cl in re.split(r"[。\n；;]+", txt) if cl.strip()], [], set()
    ad_dt = str((profile or {}).get("admit_date") or "").strip()
    cur_date = _add_days_str(ad_dt, int(day)) if ad_dt else ""
    surg_sd = int(surg["do_day"]) if isinstance(surg, dict) and surg.get("do_day") is not None else None
    surg_end = str(surg.get("op_end_hm") or "23:59") if isinstance(surg, dict) else "23:59"
    for fe in exams:
        is_pending = bool(fe.get("pending_at_discharge"))
        fe_rd = int(fe["result_day"]) if fe.get("result_day") is not None else None
        fe_rhm = str(fe.get("result_hm") or "23:59")
        fe_ts = None if (is_pending or fe_rd is None) else _ts(fe_rd, fe_rhm)
        if (not is_pending) and fe_ts is not None and fe_ts <= now_key:
            continue
        fe_name = _clean_paren_ws(fe.get("name") or "")
        if len(fe_name) < 2 or fe_name in _EX_GENERIC_MON_NAMES:
            continue
        toks = [tk for tk in _v10_proj._expand_exam_match_tokens(fe) if tk and len(tk) >= 2 and tk not in _v10_proj._GENERIC_EXAM_WORDS]
        if fe_name not in toks:
            toks.insert(0, fe_name)
        rep_all = [
            e0 for e0 in exams
            if (not e0.get("pending_at_discharge"))
            and _ts(int(e0["result_day"]), str(e0.get("result_hm") or "23:59")) <= now_key
            and any(
                tk in str(e0.get("name") or "")
                or tk in _clean_paren_ws(e0.get("name") or "")
                or tk in str(e0.get("finding") or "")[:80]
                for tk in toks
            )
        ]
        has_any_reported = bool(rep_all)
        has_post_rep = any(int(e0.get("result_day") or 0) >= 1 for e0 in rep_all)
        has_today_rep = any(int(e0.get("result_day") or -1) == int(day) for e0 in rep_all)
        has_postop_rep = bool(isinstance(surg, dict) and surg_sd is not None and any(_ts(int(e0.get("result_day") or 0), str(e0.get("result_hm") or "23:59")) >= _ts(surg_sd, surg_end) for e0 in rep_all))
        for cl in clauses:
            cl_toks = [tk for tk in toks if _token_matches_exam_clause(tk, fe_name, cl)]
            if not cl_toks or _UNREP_PLAN_CLAUSE_RE.search(cl) or _PENDING_CLAUSE_RE.search(cl):
                continue
            if role == "HR" and int(day) == 0:
                if re.search(r"外院|院外|他院|当地|卫生院|诊所|社区|120|院前|昨[日天]|前[日天]|\d+\s*[天日]前|(?<!\d)(?:0[0-8]:[0-5]\d|09:[0-2]\d)", cl):
                    continue
                if ad_dt and any(d_s < ad_dt for d_s in re.findall(r"20\d{2}-\d{2}-\d{2}", cl)):
                    continue
            cl_tok_pat = "|".join(re.escape(tk) for tk in cl_toks)
            cl_res_pat = rf"(?:(?P<rep>复查|术后|今日|今晨)[^\n。；;]{{0,14}})?(?:{cl_tok_pat})(?:[^\n，,。；;]{{0,8}}(?P<rep_after>复查))?[^\n，,。；;]{{0,14}}(?:示|提示|显示|未见|无动态|较前|降至|升至)|(?:(?P<rep2>复查)[^\n。；;]{{0,14}})?(?:{cl_tok_pat})[^\n。；;]{{0,16}}(?:结果已回报|检查结果已回报|已回报)"
            m_res = re.search(cl_res_pat, cl)
            if not m_res:
                continue
            explicit_report = bool(re.search(r"结果已回报|检查结果已回报|已回报", cl))
            is_rep_kw = bool(re.search(r"复查", m_res.group(0)))
            is_today_kw = bool(re.search(r"今日|今晨", cl) or (cur_date and cur_date in cl))
            is_postop_kw = bool(re.search(r"术后", cl) and isinstance(surg, dict) and surg_sd is not None)
            leak_hit = (
                (not has_any_reported and (int(day) >= 1 or explicit_report or role == "HR"))
                or (is_rep_kw and ((not has_post_rep) or ((not is_pending) and fe_rd == int(day) and not has_today_rep)))
                or (is_today_kw and (not is_pending) and fe_rd == int(day) and not has_today_rep)
                or (is_postop_kw and (not is_pending) and fe_ts is not None and fe_ts >= _ts(surg_sd, surg_end) and not has_postop_rep)
            )
            if leak_hit:
                key = (fe.get("id") or fe_name, fe_name)
                if key not in seen:
                    seen.add(key); leaks.append((fe.get("id") or "", fe_name, cl[:48]))
                break
    return leaks


def _structured_future_exam_details(spec, text, script, profile=None):
    """Disease-agnostic structured unreported exam numeric & analyte leak detector (zero g2_kit dependency)."""
    if not isinstance(script, dict):
        return [], []
    now, exams = _ts(spec["day"], spec["time"]), script.get("exams") or []
    future_exams = [e for e in exams if e.get("pending_at_discharge") or _ts(e["result_day"], e["result_hm"]) > now]
    if not future_exams:
        return [], []
    visible_exams = [e for e in exams if not e.get("pending_at_discharge") and _ts(e["result_day"], e["result_hm"]) <= now]
    reported_val_units = {(num, _norm_unit_tok(u)) for ve in visible_exams for num, u in _extract_exam_num_unit_pairs(ve.get("finding"))}
    reported_vals = {num for num, _ in reported_val_units}
    reported_texts = [f"{ve.get('name') or ''} {ve.get('finding') or ''}" for ve in visible_exams]
    pre_hist_raw = f"{script.get('hpi') or ''} {script.get('past_history') or ''} {(script.get('diagnosis_plan') or {}).get('prior_evidence_source') or ''}"
    pre_hist_nums = set(_extract_exam_numeric_pairs(pre_hist_raw)) | set(re.findall(r"\d+(?:\.\d+)?", pre_hist_raw))
    pre_hist_txt = " ".join([pre_hist_raw] + _collect_lab_alias_expansions(pre_hist_raw))
    cur_date = _add_days_str(profile["admit_date"], int(spec["day"])) if (profile and profile.get("admit_date")) else None

    norm_text = re.sub(r"（[^（）]*）|\([^\(\)]*\)", lambda m: m.group(0).replace("；", "，").replace(";", "，"), str(text or ""))
    norm_text = _NON_HISTOPATH_IDIOM_RE.sub("查体项", _strip_pending_order_subclauses(_OUTLINE_NUM_PREFIX_RE.sub(lambda m: m.group(1) + (" " * len(m.group(2))), norm_text)))

    def _unit_compatible(num_str, fe_u_norm, target_txt):
        seg_pairs = [u for n_s, u in _extract_exam_num_unit_pairs(target_txt) if n_s == num_str]
        if not seg_pairs:
            return True
        return any(_norm_unit_tok(su) == fe_u_norm for su in seg_pairs)

    hits, excerpts = [], []
    for sm in re.finditer(r"[^。\n]+", norm_text):
        sent_full = sm.group(0)
        sent_pre_admit = bool(_PRE_ADMIT_CLAUSE_CUE_RE.search(sent_full))
        for seg_s in re.split(r"[；;]+", sent_full):
            s = seg_s.strip()
            if not s or _PENDING_CLAUSE_RE.search(s) or not (re.search(r"示|提示|显示|结果|回报|为\s*\d|=\s*\d|检出|升高|降低|增高|减低|偏高|偏低|阳性|阴性|未见|正常", s) or _extract_exam_numeric_pairs(s)):
                continue
            for fe in future_exams:
                fe_name_s = str(fe.get("name") or "")
                fe_tokens = list(dict.fromkeys([tk for tk in _v10_proj._expand_exam_match_tokens(fe) if tk and tk not in _v10_proj._GENERIC_EXAM_WORDS] + _exam_bidir_lab_tokens(fe)))
                if not next((tok for tok in fe_tokens if _token_matches_exam_clause(tok, fe_name_s, s)), None):
                    continue
                tok_already_rep = any(_alias_in_lab_text(tok, rt) for tok in fe_tokens for rt in reported_texts)
                sub_cls = [c.strip() for c in re.split(r"[，,]+", s) if c.strip()] or [s]
                hit_sub_idxs = [i for i, sc_txt in enumerate(sub_cls) if any(_token_matches_exam_clause(tok, fe_name_s, sc_txt) for tok in fe_tokens)]
                local_scope_txt = "，".join(sub_cls[j] for i in hit_sub_idxs for j in (i, i + 1) if j < len(sub_cls)) or s
                num_scope = local_scope_txt if tok_already_rep else s
                fe_pairs = [(num, _norm_unit_tok(u)) for num, u in _extract_exam_num_unit_pairs(fe.get("finding")) if num not in reported_vals and num not in pre_hist_nums]
                num_hit = any(
                    _is_genuine_exam_num_leak(num, num_scope, fe.get("finding")) and _unit_compatible(num, u_norm, num_scope)
                    for num, u_norm in fe_pairs
                )
                has_local_res_verb = any(
                    _EXPLICIT_RESULT_VERB_RE.search(sub_cls[i])
                    or (i + 1 < len(sub_cls) and re.match(r"^(?:结果|检查结果|报告)?(?:示|提示|显示|已?回报|检出|阳性|阴性)", sub_cls[i + 1]) and _EXPLICIT_RESULT_VERB_RE.search(sub_cls[i + 1]))
                    for i in hit_sub_idxs
                )
                if not (num_hit or (not tok_already_rep and has_local_res_verb)):
                    continue
                pre_cue_ok = (
                    (_PRE_ADMIT_CLAUSE_CUE_RE.search(s) and not re.search(r"入院后|住院期间|住院第|院内|术后复查|入院复查|本次住院", s))
                    or (sent_pre_admit and not re.search(r"入院后|住院期间|住院第|院内|术后复查|入院复查|本次住院|入院时|入院查", s))
                )
                strong_ext_pre_admit = (
                    bool(re.search(r"外院|院外|当地医院|他院|入院前|院前|来院前", s))
                    and not re.search(r"入院后|住院期间|住院第|院内|术后复查|入院复查|本次住院|入院时|入院查", s)
                )
                if not num_hit and (not cur_date or not any(d > cur_date for d in re.findall(r"20\d{2}-\d{2}-\d{2}", s))):
                    hpi_past_raw = f"{script.get('hpi') or ''} {script.get('past_history') or ''}"
                    hpi_past_txt = " ".join([hpi_past_raw] + _collect_lab_alias_expansions(hpi_past_raw))
                    hr_pre_ok = (
                        spec.get("role") == "HR"
                        and not re.search(r"入院后|住院期间|住院第|院内|术后复查|入院复查|本次住院|入院时|入院查", s)
                        and any(_alias_in_lab_text(tk, hpi_past_txt) for tk in fe_tokens)
                    )
                    if strong_ext_pre_admit or hr_pre_ok or (pre_cue_ok and any(_alias_in_lab_text(tk, pre_hist_txt) for tk in fe_tokens)):
                        continue
                tag, snip = f"{fe.get('id')}:{fe.get('name')}@{fe.get('result_day')}d_{fe.get('result_hm')}", s[:90]
                if tag not in hits:
                    hits.append(tag)
                if snip and snip not in excerpts:
                    excerpts.append(snip)
    for img_tag, img_snip in _find_future_imaging_alias_leaks(spec, norm_text, script):
        if img_tag not in hits:
            hits.append(img_tag)
        if img_snip and img_snip not in excerpts:
            excerpts.append(img_snip)
    return hits, excerpts


def _has_prior_bedside_drain(script, now_ts):
    for sa in ((script or {}).get("treatments") or {}).get("supportive_actions") or []:
        if not isinstance(sa, dict) or sa.get("start_day") is None:
            continue
        if _ts(int(sa["start_day"]), str(sa.get("start_hm") or "00:00")) <= now_ts and re.search(r"引流|穿刺|置管|插管|造瘘|减压", str(sa.get("action") or "")):
            return True
    return False


def _has_positive_drain_mention(text):
    for cl in re.split(r"[。；;\n]", _NEG_DRAIN_RE.sub("", str(text or ""))):
        if cl.strip() and not (_ENDOLUMINAL_CATH_DRAIN_CLAUSE_RE.search(cl) and not _WOUND_DRAIN_EXPLICIT_RE.search(cl)) and _DRAIN_RE.search(cl):
            return True
    return False


def _extract_section_bp_tpr(section_text):
    sec = str(section_text or "")
    m_pe = re.search(r"入院(?:体格)?(?:检查|查体)\s*[:：]([\s\S]*)$", sec)

    def _ext_one(txt):
        bp_m = re.search(r"(?:血压|(?<![A-Za-z])BP)\s*[:：为]?\s*(\d{2,3})\s*/\s*(\d{2,3})\s*(?:mmHg)?", txt) or re.search(r"(\d{2,3})\s*/\s*(\d{2,3})\s*mmHg", txt)
        t_m = re.search(r"(?:体温|(?<![A-Za-z])T)\s*[:：为]?\s*(\d{2}(?:\.\d+)?)\s*(?:℃|°C)", txt)
        p_m = re.search(r"(?:脉搏|心率|(?<![A-Za-z])P)\s*[:：为]?\s*(\d{2,3})\s*(?:次/分|bpm)", txt)
        r_m = re.search(r"(?:呼吸|(?<![A-Za-z])R)\s*[:：为]?\s*(\d{1,2})\s*(?:次/分)", txt)
        return {"bp": (int(bp_m.group(1)), int(bp_m.group(2))) if bp_m else None, "T": float(t_m.group(1)) if t_m else None, "P": int(p_m.group(1)) if p_m else None, "R": int(r_m.group(1)) if r_m else None}

    ext = _ext_one(m_pe.group(1) if m_pe else sec)
    if m_pe and (ext["bp"] is None or ext["T"] is None):
        base = _ext_one(sec)
        for k in ("bp", "T", "P", "R"):
            if ext[k] is None:
                ext[k] = base[k]
    return ext


def check_admission_snapshot_alignment(role, text, script):
    """Check HR or DS admission vitals strictly against structured admission_snapshot."""
    snap = (script or {}).get("admission_snapshot")
    if not snap or role not in ("HR", "DS"):
        return "not_applicable", []
    t = str(text or "")
    if role == "HR":
        m_sec = re.search(r"体格检查\s*[:：]([\s\S]*?)(?:\n\s*(?:专科情况|辅助检查|入院诊断)|专科情况\s*[:：]|$)", t)
        sec, miss_code, mis_code = (m_sec.group(1) if m_sec else t), "hr_snapshot_missing_bp", "hr_snapshot_mismatch"
    else:
        m_sec = re.search(r"入院情况\s*[:：]([\s\S]*?)(?:\n\s*(?:入院诊断|诊疗经过|出院诊断|出院情况)|入院诊断\s*[:：]|诊疗经过\s*[:：]|$)", t)
        if not m_sec:
            return "omitted", ["ds_admit_snapshot_missing_bp"]
        sec, miss_code, mis_code = m_sec.group(1), "ds_admit_snapshot_missing_bp", "ds_admit_snapshot_mismatch"
    ext = _extract_section_bp_tpr(sec)
    if ext["bp"] is None:
        return "omitted", [miss_code]
    if (
        (snap.get("SBP") is not None and snap.get("DBP") is not None and ext["bp"] != (int(snap["SBP"]), int(snap["DBP"])))
        or (ext["T"] is not None and snap.get("T") is not None and abs(ext["T"] - float(snap["T"])) > 0.15)
        or (ext["P"] is not None and snap.get("P") is not None and abs(ext["P"] - int(snap["P"])) > 2)
        or (ext["R"] is not None and snap.get("R") is not None and abs(ext["R"] - int(snap["R"])) > 2)
    ):
        return "mismatch", [mis_code]
    return "match", []


def _finding_is_pure_normal_or_negative(fd):
    s = str(fd or "").strip()
    if not s:
        return True
    if any(ch.isdigit() for ch in s) or any(w in s for w in ("+", "＋", "阳", "异", "升", "降", "增", "减", "偏", "病变", "渗出", "实变", "结石", "骨折", "占位", "积液", "狭窄", "梗死", "出血", "溃疡")):
        return False
    return any(w in s for w in ("未见明显异常", "未见异常", "大致正常", "未见生长", "无生长", "未检出", "阴性", "均正常"))


def _check_meta_talk_fail(t, fails, retry_hints):
    m_mt = _META_TALK_RE.search(t) or re.search(r"(?:（|\()注[：:]|真值未明确|故不编造|未提供真值|窗口真值|依据缺失故不编造|未明确具体穿刺部位", t) or _COT_MONOLOGUE_RE.search(t)
    if m_mt:
        fails.append("meta_talk")
        retry_hints.append(f"meta_talk 违规（命中「{m_mt.group(0)}」）：严禁输出AI元话语、内部指令标签、推理思考独白、（注：...）或“未提及/未提供/未知待查/真值未明确”")


def _find_preop_postop_leak_snippets(text, spec, script, profile):
    surg = ((script or {}).get("treatments") or {}).get("surgery")
    if not surg or not spec:
        return []
    role, now_ts = spec.get("role"), _ts(spec["day"], spec["time"])
    if not (role in ("HR", "FP", "PRE") or (role in ("SUP", "DAILY") and now_ts < _ts(surg["do_day"], surg["op_end_hm"]))):
        return []
    t_clean_scar = _PAST_SCAR_RE.sub("", str(text or ""))
    if _has_prior_bedside_drain(script, now_ts):
        t_clean_scar = _PRIOR_BEDSIDE_POSTOP_RE.sub("", t_clean_scar)
    t_no_neg = _strip_negated_phrases(_PREOP_RISK_EXEMPT_RE.sub("", t_clean_scar))
    surg_nm, proc_kw_re = str(surg.get("name") or "").strip(), re.compile(r"术|置入|穿刺|引流|插管|减压|造瘘")
    prior_procs = [
        nm for nm in (
            [_clean_paren_ws(e.get("name")) for e in (script or {}).get("exams") or [] if not e.get("pending_at_discharge") and _ts(e["result_day"], e.get("result_hm") or "00:00") <= now_ts]
            + [_clean_paren_ws(sa.get("action")) for sa in ((script or {}).get("treatments") or {}).get("supportive_actions") or [] if _ts(sa["start_day"], sa.get("start_hm") or "00:00") <= now_ts]
        )
        if len(nm) >= 4 and proc_kw_re.search(nm)
    ]
    hits = []
    for m_plk in _PREOP_POST_LEAK_RE.finditer(t_clean_scar):
        pfx, pfx_wide = t_clean_scar[max(0, m_plk.start() - 8):m_plk.start()], t_clean_scar[max(0, m_plk.start() - 32):m_plk.start()]
        if _PREOP_POST_PLAN_PREFIX_RE.search(pfx) or re.search(r"(?:术前(?:预案|计划|讨论)|拟定(?:方案|计划)|手术预案)[^\n。；;]{0,24}$", pfx_wide):
            continue
        sent_start = max((t_clean_scar.rfind(sep, 0, m_plk.start()) + 1) for sep in ("。", "；", ";", "\n"))
        cand_ends = [ce for ce in (t_clean_scar.find(sep, m_plk.end()) for sep in ("。", "；", ";", "\n")) if ce != -1]
        sent_plk = t_clean_scar[sent_start:(min(cand_ends) if cand_ends else len(t_clean_scar))]
        if (not surg_nm or surg_nm not in sent_plk) and any(pnm in sent_plk for pnm in prior_procs):
            continue
        hits.append(m_plk.group(0))
    return hits + [m_inc.group(0) for m_inc in _PREOP_INCISION_RE.finditer(t_no_neg)]


# ---------------------------------------------------------------------------
# Layer 2 Contract Validator & Generic Adult Ward Invariants
# ---------------------------------------------------------------------------

def _validate_pre_admit_source_time_guard(script, profile):
    dp, ad_dt, hr_spec = (script or {}).get("diagnosis_plan") or {}, str((profile or {}).get("admit_date") or "").strip(), {"day": 0, "time": "09:30", "role": "HR"}

    def _chk_txt(txt_v, lbl):
        s_v = str(txt_v or "").strip()
        if not s_v:
            return
        for cl_p in re.split(r"[，,。；;\n]+", s_v):
            if any(p in cl_p for p in ("入院后", "住院期间", "术后复查", "入科后")) and not any(ex in cl_p for ex in ("无需", "不用", "不必", "不需", "仅作", "仅用于", "拟于", "待于", "计划")):
                if re.search(r"\d+(?:\.\d+)?\s*(?:mmol|μmol|umol|mg|g/L|U/L|mL/min|%|mmHg)|(?:示|提示|显示|回报|检出|确诊为)", cl_p, re.I):
                    raise ValueError(f"CONTRACT_PRE_ADMIT_BASIS_CITES_POST_ADMIT_SOURCE:{lbl}:post_admit_phrase")
        if ad_dt:
            for m_d in re.finditer(r"20\d{2}-\d{2}-\d{2}", s_v):
                if m_d.group(0) > ad_dt:
                    raise ValueError(f"CONTRACT_PRE_ADMIT_BASIS_CITES_POST_ADMIT_SOURCE:{lbl}:future_date={m_d.group(0)}")
        hits, _ = _structured_future_exam_details(hr_spec, s_v, script, profile=profile)
        if hits:
            raise ValueError(f"CONTRACT_PRE_ADMIT_BASIS_CITES_POST_ADMIT_SOURCE:{lbl}:{hits[0]}")

    _chk_txt(dp.get("prior_evidence_source") or "", "prior_evidence_source")
    for sdx in (dp.get("secondary_diagnoses") or []):
        if (sdx.get("source") or ("admit_finding" if sdx.get("at_admission") is True else "inpatient_new")) in ("pre_existing", "admit_finding"):
            _chk_txt(sdx.get("basis") or "", f"secondary:{sdx.get('name') or ''}")
    for df in (dp.get("differentials") or []):
        if df.get("status") == "clinical_distinction":
            _chk_txt(df.get("exclude_basis") or "", f"clinical_distinction:{df.get('name') or ''}")
    hpi_raw = str((script or {}).get("hpi") or "").strip()
    day0_inpt_exs = [
        e for e in ((script or {}).get("exams") or [])
        if isinstance(e, dict) and int(e.get("order_day") if e.get("order_day") is not None else -1) == 0
        and _ts(int(e.get("order_day") or 0), str(e.get("order_hm") or "09:30")) >= (0, "09:30")
        and (bool(e.get("pending_at_discharge")) or _ts(int(e.get("result_day") or 0), str(e.get("result_hm") or "23:59")) > (0, "09:30"))
    ]
    if hpi_raw and day0_inpt_exs:
        for block_h in re.split(r"[。；;\n]+", hpi_raw):
            sub_segs = re.split(r"(?=(?:今日|今[晨日天]|来我院|入我院|至我院|本院急诊|我院急诊))", block_h)
            pos_h = 0
            for sh_raw in sub_segs:
                sh = sh_raw.strip()
                last_comma = max(block_h.rfind("，", 0, pos_h), block_h.rfind(",", 0, pos_h))
                prior_ctx_h = block_h[(last_comma + 1):pos_h] if pos_h > 0 else ""
                pos_h += len(sh_raw)
                if not sh or "急诊" not in sh:
                    continue
                if re.search(r"外院|院外|他院|当地|卫生院|诊所|社区|县医院|120|院前|昨[日天]|前[日天]|\d+\s*[天日]前|(?<!\d)(?:0[0-8]:[0-5]\d|09:[0-2]\d)", sh + " " + prior_ctx_h):
                    continue
                if ad_dt and any(dt_s < ad_dt for dt_s in re.findall(r"20\d{2}-\d{2}-\d{2}", sh + " " + prior_ctx_h)):
                    continue
                fake_sc = {"exams": day0_inpt_exs, "diagnosis_plan": {}, "past_history": script.get("past_history") or "", "hpi": ""}
                sh_clean = re.sub(r"急诊", "本次检查", sh)
                hpi_hits, _ = _structured_future_exam_details(hr_spec, sh_clean, fake_sc, profile=profile)
                if not hpi_hits:
                    continue
                hit_eids = {h.split(":", 1)[0] for h in hpi_hits}
                hit_exs = [e for e in day0_inpt_exs if str(e.get("id") or "") in hit_eids]
                num_overlap = any(
                    _is_genuine_exam_num_leak(num, sh_clean, e.get("finding"))
                    for e in hit_exs
                    for num in _extract_exam_numeric_pairs(e.get("finding"))
                )
                mod_hit = any(str(e.get("kind") or "") in ("影像", "内镜", "造影", "穿刺", "病理") for e in hit_exs)
                if num_overlap or mod_hit:
                    raise ValueError(f"CONTRACT_PRE_ADMIT_HPI_DUPLICATES_DAY0_EXAM:{hpi_hits[0]}:{sh[:36]}")


def _validate_exam_basis_crossref(script, profile):
    dp = (script or {}).get("diagnosis_plan") or {}
    exam_by_id = {str(e.get("id") or ""): e for e in (script or {}).get("exams") or [] if e.get("id")}
    pairs = ([(str(s.get("name") or ""), str(s.get("exam_id")), str(s.get("basis") or "")) for s in (dp.get("secondary_diagnoses") or []) if s.get("exam_id")]
             + [(str(d.get("name") or ""), str(d.get("exclude_exam_id")), str(d.get("exclude_basis") or "")) for d in (dp.get("differentials") or []) if d.get("status") == "excluded_inpatient" and d.get("exclude_exam_id")])
    for target_name, bound_id, basis in pairs:
        if exam_by_id.get(bound_id) and basis.strip():
            cited_eids = [ec for ec in re.findall(r"\b(?:E\d{1,3}|EX[-_]?[A-Z0-9]{1,10})\b", basis) if ec in exam_by_id]
            if cited_eids and bound_id not in cited_eids:
                raise ValueError(f"CONTRACT_EXAM_BASIS_CROSSREF_MISMATCH:wrong_exam_id_cited:{bound_id}:{target_name}")


def _parse_all_pacu_recovery_clocks_mins_v10(surg, profile=None):
    if not isinstance(surg, dict):
        return []
    det, op_hm = str(surg.get("anesthesia_and_pacu_detail") or ""), str(surg.get("op_end_hm") or "")
    if not det or not re.match(r"^\d{2}:\d{2}$", op_hm):
        return []
    sd, ad_s = surg.get("do_day"), str((profile or {}).get("admit_date") or "").strip()
    do_date = _add_days_str(ad_s, int(sd)) if (ad_s and sd is not None) else ""
    entry_kw, exit_kw = r"入PACU|入复苏室|入恢复室|送入PACU|转入PACU", r"观察至|复苏至|出PACU|出复苏室|出恢复室|转出PACU|转出复苏室|转出恢复室|(?:安返|返回|送返|转回)[\u4e00-\u9fa5]{0,8}病房"
    all_kw, entry_re, out, seen = f"{entry_kw}|{exit_kw}", re.compile(rf"^(?:{entry_kw})$", re.I), [], set()
    for is_kw_first, pat in ((True, rf"({all_kw})[^\d\n，,。；;]{{0,16}}([01]\d|2[0-3]):([0-5]\d)"), (False, rf"([01]\d|2[0-3]):([0-5]\d)[^\d\n，,。；;]{{0,16}}({all_kw})")):
        for m in re.finditer(pat, det, re.I):
            pfx = det[max(0, m.start() - 18):m.start()]
            m_rel_d, m_pod_d, m_cal_d = re.search(r"第\s*(\d+)\s*[天日]", pfx), re.search(r"术后\s*第\s*(\d+)\s*[天日]", pfx), re.search(r"20\d{2}-\d{2}-\d{2}", pfx)
            if (m_rel_d and sd is not None and int(m_rel_d.group(1)) != int(sd)) or (m_pod_d and int(m_pod_d.group(1)) > 0) or (m_cal_d and do_date and m_cal_d.group(0) != do_date):
                continue
            kw, hh, mm = (m.group(1), int(m.group(2)), int(m.group(3))) if is_kw_first else (m.group(3), int(m.group(1)), int(m.group(2)))
            kind, mins = ("entry" if entry_re.match(kw) else "exit"), hh * 60 + mm
            if (kind, mins, m.start()) not in seen:
                seen.add((kind, mins, m.start())); out.append((kind, mins, f"{hh:02d}:{mm:02d}"))
    return out


def _parse_explicit_pacu_exit_mins_v10(surg):
    if not isinstance(surg, dict) or not re.match(r"^\d{2}:\d{2}$", str(surg.get("op_end_hm") or "")):
        return None
    op_m, wr_hm = _to_mins(0, str(surg["op_end_hm"])), str(surg.get("ward_return_hm") or "").strip()
    if _is_valid_hm(wr_hm) and _to_mins(0, wr_hm) > op_m:
        return _to_mins(0, wr_hm)
    det = str(surg.get("anesthesia_and_pacu_detail") or "")
    if not det:
        return None
    exit_kw = r"(?:出PACU|出复苏室|出恢复室|转出PACU|转出复苏室|转出恢复室|(?:安返|返回|送返|转回)[\u4e00-\u9fa5]{0,8}病房)"
    cands = [
        int(m.group(1)) * 60 + int(m.group(2))
        for pat in (rf"{exit_kw}[^\d\n，,。；;]{{0,16}}([01]\d|2[0-3]):([0-5]\d)", rf"([01]\d|2[0-3]):([0-5]\d)[^\d\n，,。；;]{{0,16}}{exit_kw}")
        for m in re.finditer(pat, det, re.I)
        if int(m.group(1)) * 60 + int(m.group(2)) > op_m
    ]
    return max(cands) if cands else None


def _trigger_exam_causal_ok(tex_obj, dec_day, dec_hm):
    return bool(tex_obj and not tex_obj.get("pending_at_discharge") and _ts(tex_obj["result_day"], tex_obj["result_hm"]) <= _ts(dec_day, dec_hm))


def _check_surgery_contract_v14(surg, profile, exams, exam_by_id, los, medications=None, weight_kg=None):
    if bool(profile["surgical"]) != bool(surg is not None):
        raise ValueError("CONTRACT_SURGERY_PROFILE_MISMATCH")
    if surg is None:
        return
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
    pre_m, op_start_m, op_end_m, post_m = _to_mins(0, surg["pre_hm"]), _to_mins(0, surg["op_start_hm"]), _to_mins(0, surg["op_end_hm"]), _to_mins(0, surg["post_hm"])
    if op_end_m - op_start_m < 15:
        raise ValueError(f"CONTRACT_SURGERY_CLOCK_ORDER_VIOLATION:op_duration_lt_15m:{surg['op_start_hm']}-{surg['op_end_hm']}")
    if _is_valid_hm(surg.get("anes_start_hm")) and not (pre_m <= _to_mins(0, surg["anes_start_hm"]) <= op_start_m):
        raise ValueError("CONTRACT_SURGERY_CLOCK_ORDER_VIOLATION:anes_start")
    pacu_in_m = _to_mins(0, surg["pacu_in_hm"]) if _is_valid_hm(surg.get("pacu_in_hm")) else None
    if pacu_in_m is not None and not (op_end_m <= pacu_in_m <= post_m):
        raise ValueError("CONTRACT_SURGERY_CLOCK_ORDER_VIOLATION:pacu_in")
    if _is_valid_hm(surg.get("ward_return_hm")) and not (op_end_m <= (pacu_in_m if pacu_in_m is not None else op_end_m) <= _to_mins(0, surg["ward_return_hm"]) <= post_m):
        raise ValueError("CONTRACT_SURGERY_CLOCK_ORDER_VIOLATION:ward_return")
    if surg.get("preop_trigger_exam_id"):
        pte = exam_by_id.get(surg["preop_trigger_exam_id"])
        if not pte or pte.get("pending_at_discharge"):
            raise ValueError("CONTRACT_SURGERY_MISSING_TRIGGER_EXAM")
        if not _trigger_exam_causal_ok(pte, pdd, surg["plan_decide_hm"]):
            raise ValueError("CONTRACT_SURGERY_BEFORE_TRIGGER_EXAM")
    if surg.get("has_pathology"):
        path_exams = [e for e in exams if e.get("kind") == "病理" or "病理" in str(e.get("name") or "")]
        if not path_exams:
            raise ValueError("CONTRACT_MISSING_PATHOLOGY_EXAM")
        if not any(_ts(pe["order_day"], pe["order_hm"]) >= _ts(sd, surg["op_start_hm"]) for pe in path_exams):
            raise ValueError("CONTRACT_PATHOLOGY_BEFORE_SURGERY")
    if surg.get("drain_remove_day") is not None:
        if not surg.get("has_drain"):
            raise ValueError("CONTRACT_SURGERY_DRAIN_REMOVE_WITHOUT_DRAIN")
        if not (sd <= int(surg["drain_remove_day"]) <= los):
            raise ValueError(f"CONTRACT_SURGERY_DRAIN_REMOVE_OUT_OF_RANGE:{int(surg['drain_remove_day'])}")
    if not surg.get("name") or not surg.get("preop_eval") or not surg.get("intraop_detail"):
        raise ValueError("CONTRACT_SURGERY_MISSING_DETAIL")
    for p_kind, pacu_clk_m, pacu_clk_s in _parse_all_pacu_recovery_clocks_mins_v10(surg, profile=profile):
        if not ((op_end_m <= pacu_clk_m <= post_m) if p_kind == "entry" else (op_end_m < pacu_clk_m <= post_m)):
            raise ValueError(f"CONTRACT_SURGERY_PACU_OUT_AFTER_POST:{p_kind}={pacu_clk_s}")
    if pacu_in_m is not None and _is_valid_hm(surg.get("ward_return_hm")):
        det_s = str(surg.get("anesthesia_and_pacu_detail") or "")
        wr_m = _to_mins(0, surg["ward_return_hm"])
        pacu_exit_kw = r"(?:出PACU|转出PACU|出复苏室|转出复苏室|出恢复室|转出恢复室)"
        pacu_exit_cands = [
            int(m.group(1)) * 60 + int(m.group(2))
            for pat in (rf"{pacu_exit_kw}[^\d\n，,。；;]{{0,12}}([01]\d|2[0-3]):([0-5]\d)", rf"([01]\d|2[0-3]):([0-5]\d)[^\d\n，,。；;]{{0,12}}{pacu_exit_kw}")
            for m in re.finditer(pat, det_s, re.I)
            if pacu_in_m < (int(m.group(1)) * 60 + int(m.group(2))) <= wr_m
        ]
        pacu_end_m = max(pacu_exit_cands) if pacu_exit_cands else wr_m
        actual_pacu_m = pacu_end_m - pacu_in_m
        pacu_tol = 10 if pacu_exit_cands else 15
        if actual_pacu_m >= 0:
            for m_pm in re.finditer(r"(?:PACU|复苏室|恢复室|麻醉后恢复室)[^\n。；;]{0,36}?(?:观察|复苏|停留|监测)[^\d\n。；;]{0,6}(?:约)?\s*(\d{1,3})\s*(?:分钟|min)", det_s, re.I):
                claimed_m = int(m_pm.group(1))
                if abs(claimed_m - actual_pacu_m) > pacu_tol:
                    raise ValueError(f"CONTRACT_SURGERY_PACU_DURATION_MISMATCH:claimed={claimed_m}m,actual={actual_pacu_m}m")
    eff_w = weight_kg
    if surg.get("anesthesia_and_pacu_detail"):
        _check_text_iv_rate_physics(surg["anesthesia_and_pacu_detail"], weight_kg=eff_w, label="anesthesia_and_pacu_detail")
    anes_det_chk, intra_det_chk = str(surg.get("anesthesia_and_pacu_detail") or ""), str(surg.get("intraop_detail") or "")
    if re.search(r"气管插管|气管导管|机械通气|控制呼吸|罗库溴铵|顺阿曲库铵|维库溴铵|阿曲库铵|肌松", anes_det_chk) and re.search(r"保留自主呼吸|自主呼吸平稳", intra_det_chk) and not re.search(r"拔管后|复苏期|苏醒后", intra_det_chk):
        raise ValueError("CONTRACT_SURGERY_ANESTHESIA_AIRWAY_CONTRADICTION:intraop_detail声称保留自主呼吸但anesthesia_and_pacu_detail实施了肌松气管插管机械通气")
    pp_txt = str(surg.get("postop_plan") or "")
    if pp_txt and medications:
        op_end_tot = _to_mins(sd, str(surg["op_end_hm"]))
        for cl_pp in re.split(r"[，,。；;\n]+", pp_txt):
            if not re.search(r"依诺肝素|低分子肝素|那屈肝素|达肝素|利伐沙班|阿哌沙班|抗凝", cl_pp):
                continue
            m_hr_pp = re.search(r"术后\s*(\d{1,2})\s*(?:小时|h)(?:\s*(\d{1,2})\s*(?:分|分钟|min))?", cl_pp, re.I)
            if not m_hr_pp:
                continue
            claimed_gap_m = int(m_hr_pp.group(1)) * 60 + (int(m_hr_pp.group(2)) if m_hr_pp.group(2) else 0)
            actual_gaps = []
            for mm in medications:
                if not isinstance(mm, dict) or not re.search(r"依诺肝素|低分子肝素|那屈肝素|达肝素|利伐沙班|阿哌沙班", str(mm.get("name") or "")):
                    continue
                if mm.get("start_day") is not None and _is_valid_hm(mm.get("start_hm")):
                    st_tot = _to_mins(int(mm["start_day"]), str(mm["start_hm"]))
                    if st_tot >= op_end_tot:
                        actual_gaps.append(st_tot - op_end_tot)
                for hw in _norm_hold_windows(mm.get("hold_windows")):
                    rd_h = hw.get("resume_day") if hw.get("resume_day") is not None else hw.get("end_day")
                    rhm_h = str(hw.get("resume_hm") or "")
                    if rd_h is not None and _is_valid_hm(rhm_h):
                        rt_tot = _to_mins(int(rd_h), rhm_h)
                        if rt_tot >= op_end_tot:
                            actual_gaps.append(rt_tot - op_end_tot)
            if actual_gaps and min(abs(ag - claimed_gap_m) for ag in actual_gaps) > 120:
                raise ValueError(f"CONTRACT_SURGERY_POSTOP_PLAN_MED_CONFLICT:claimed_postop_{m_hr_pp.group(1)}h_vs_med_hours={[round(g/60,1) for g in actual_gaps]}")
    pe_hits, pe_snips = _structured_future_exam_details({"day": sd, "time": str(surg["pre_hm"]), "role": "PRE"}, str(surg.get("preop_eval") or ""), {"exams": exams, "diagnosis_plan": {}}, profile=profile)
    if pe_hits:
        raise ValueError(f"CONTRACT_SURGERY_PREOP_EVAL_LEAKS_FUTURE_EXAM:{pe_hits[0]}:{(pe_snips[0][:40] if pe_snips else '')}")


def _check_text_iv_rate_physics(text, weight_kg=None, label=""):
    """Check free-text continuous IV infusions (mg/mL, mg/h or ug/(kg-min), mL/h) using pure dimensional physics."""
    try:
        w_val = float(weight_kg) if weight_kg is not None else None
    except (TypeError, ValueError):
        w_val = None
    for cl in re.split(r"[。；;\n]+", str(text or "")):
        cs = cl.strip()
        if not cs or not re.search(r"ml/h", cs, re.I) or re.search(r"后改|减量|减速|随后|调整为|分阶段|调速|渐减", cs):
            continue
        m_mg = re.search(r"(\d+(?:\.\d+)?)\s*mg(?![a-zA-Z0-9_/]|\s*/)", cs, re.I)
        m_ug = None if m_mg else re.search(r"(\d+(?:\.\d+)?)\s*(?:μg|ug)(?![a-zA-Z0-9_/]|\s*/)", cs, re.I)
        tot_mg = float(m_mg.group(1)) if m_mg else (float(m_ug.group(1)) / 1000.0 if m_ug else None)
        m_vol = re.search(r"(?:加入|配成|稀释至|溶入|溶于|于|NS|GS|生理盐水|葡萄糖注射液|氯化钠注射液|注射液)\s*[^\d\n]{0,12}?(\d+(?:\.\d+)?)\s*ml(?![a-zA-Z0-9_/]|\s*/)", cs, re.I) or re.search(r"(\d+(?:\.\d+)?)\s*ml(?![a-zA-Z0-9_/]|\s*/)", cs, re.I)
        vol_ml = float(m_vol.group(1)) if m_vol else None
        m_ml_h = re.search(r"(\d+(?:\.\d+)?)\s*ml/h", cs, re.I)
        rate_ml_h = float(m_ml_h.group(1)) if m_ml_h else None
        m_mg_min = re.search(r"(\d+(?:\.\d+)?)\s*mg/min", cs, re.I)
        m_mg_h = re.search(r"(\d+(?:\.\d+)?)\s*mg/h", cs, re.I)
        m_ug_kg_min = re.search(r"(\d+(?:\.\d+)?)\s*(?:μg|ug)\s*/\s*\(?\s*kg\s*[\-\*/\u00b7]?\s*min\s*\)?", cs, re.I)
        rate_mg_h = (
            float(m_mg_min.group(1)) * 60.0 if m_mg_min
            else (float(m_mg_h.group(1)) if m_mg_h
                  else (float(m_ug_kg_min.group(1)) * w_val * 60.0 / 1000.0 if (m_ug_kg_min and w_val and w_val > 0) else None))
        )
        if tot_mg and tot_mg > 0 and vol_ml and vol_ml > 0 and rate_mg_h and rate_mg_h > 0 and rate_ml_h and rate_ml_h > 0:
            expected_ml_h = rate_mg_h / (tot_mg / vol_ml)
            if expected_ml_h > 0 and abs(rate_ml_h - expected_ml_h) / max(expected_ml_h, 1e-6) > 0.25:
                raise ValueError(f"CONTRACT_IV_RATE_MATH_MISMATCH:{label or 'text_iv'}:conc_flow:expected={expected_ml_h:.1f}ml/h,got={rate_ml_h:.1f}ml/h")


def _check_iv_rate_dimensional_consistency(m):
    """Domain-agnostic physical dimensional check for continuous IV infusions (mg, mL, mg/h, mL/h, hours)."""
    spec_s = str((m or {}).get("iv_rate_spec") or "").strip()
    if not spec_s or re.search(r"后改|减量|减速|随后|调整为|分阶段|调速|渐减", spec_s):
        return
    mname = str(m.get("name") or "")
    tot_mg = None
    m_mg = re.search(r"(\d+(?:\.\d+)?)\s*mg\b(?!\s*/)", spec_s, re.I)
    if m_mg:
        tot_mg = float(m_mg.group(1))
    else:
        m_dm = re.search(r"(\d+(?:\.\d+)?)\s*mg\b", str(m.get("dose") or ""), re.I)
        if m_dm:
            tot_mg = float(m_dm.group(1))
    m_vol = re.search(r"(?:加入|配成|稀释至|溶入|于|NS|GS|生理盐水|葡萄糖注射液|注射液)\s*[^\d\n]{0,12}?(\d+(?:\.\d+)?)\s*ml\b", spec_s, re.I)
    if not m_vol:
        m_vol = re.search(r"(\d+(?:\.\d+)?)\s*ml\b(?!\s*/)", spec_s, re.I)
    vol_ml = float(m_vol.group(1)) if m_vol else None
    m_mg_min = re.search(r"(\d+(?:\.\d+)?)\s*mg/min", spec_s, re.I)
    m_mg_h = re.search(r"(\d+(?:\.\d+)?)\s*mg/h", spec_s, re.I)
    rate_mg_h = (float(m_mg_min.group(1)) * 60.0) if m_mg_min else (float(m_mg_h.group(1)) if m_mg_h else None)
    m_ml_h = re.search(r"(\d+(?:\.\d+)?)\s*ml/h", spec_s, re.I)
    rate_ml_h = float(m_ml_h.group(1)) if m_ml_h else None
    m_dur = re.search(r"(?:持续|匀速|维持|泵入|静滴)[^\d\n]{0,8}(\d+(?:\.\d+)?)\s*(?:小时|h)\b", spec_s, re.I)
    dur_h = float(m_dur.group(1)) if m_dur else None

    if tot_mg and tot_mg > 0 and vol_ml and vol_ml > 0 and rate_mg_h and rate_mg_h > 0 and rate_ml_h and rate_ml_h > 0:
        expected_ml_h = rate_mg_h / (tot_mg / vol_ml)
        if expected_ml_h > 0 and abs(rate_ml_h - expected_ml_h) / max(expected_ml_h, 1e-6) > 0.25:
            raise ValueError(f"CONTRACT_IV_RATE_MATH_MISMATCH:{mname}:conc_flow:expected={expected_ml_h:.1f}ml/h,got={rate_ml_h:.1f}ml/h")
    if tot_mg and tot_mg > 0 and rate_mg_h and rate_mg_h > 0 and dur_h and dur_h > 0:
        if not re.search(r"每[日次瓶袋]|q\d+h|共\s*\d+\s*[瓶袋支]", f"{spec_s} {m.get('freq') or ''}", re.I):
            expected_tot = rate_mg_h * dur_h
            if expected_tot > 0 and abs(tot_mg - expected_tot) / max(expected_tot, 1e-6) > 0.25:
                raise ValueError(f"CONTRACT_IV_RATE_MATH_MISMATCH:{mname}:dose_duration:expected={expected_tot:.1f}mg,got={tot_mg:.1f}mg")


def _check_meds_and_supportive_contract_v14(tr, exam_by_id, los, profile, script):
    valid_basis = ("empiric_admission", "symptom_or_exam_trigger", "postop_routine", "chronic_continuation", "bedside_status", "perioperative_prophylaxis")
    surg_chk = (tr or {}).get("surgery")
    surg_start_ts = (
        _ts(int(surg_chk["do_day"]), str(surg_chk["op_start_hm"]).strip())
        if isinstance(surg_chk, dict) and surg_chk.get("do_day") is not None and _is_valid_hm(surg_chk.get("op_start_hm"))
        else None
    )
    seen_med_phases = collections.defaultdict(list)
    for i_m, m in enumerate(tr.get("medications") or []):
        mname = m.get("name") or ""
        if not mname or not m.get("route") or not str(m.get("dose") or "").strip() or not str(m.get("freq") or "").strip() or not str(m.get("indication") or "").strip():
            raise ValueError(f"CONTRACT_MED_MISSING_FIELD:{mname}")
        _check_iv_rate_dimensional_consistency(m)
        norm_key = (_v10_proj._norm_med_name(mname), str(m.get("route") or "").strip(), _v10_proj._norm_dose_freq(m.get("dose")), _v10_proj._norm_dose_freq(m.get("freq")))
        if any(_v10_proj._med_intervals_overlap(pm, m, los) for pm in seen_med_phases[norm_key]):
            raise ValueError(f"CONTRACT_DUPLICATE_MED_ENTRY:{mname}")
        seen_med_phases[norm_key].append(m)
        if m.get("basis_type") not in valid_basis:
            raise ScriptValidationError("contract_error", "CONTRACT_MED_INVALID_BASIS_TYPE", f"treatments.medications[{i_m}].basis_type", m.get("basis_type"), valid_basis, mname)
        if m.get("decide_day") is None or m.get("start_day") is None or not m.get("decide_hm") or not m.get("start_hm"):
            raise ValueError(f"CONTRACT_MED_MISSING_TIMESTAMPS:{mname}")
        dd, sd = int(m["decide_day"]), int(m["start_day"])
        if not (0 <= dd <= los and 0 <= sd <= los):
            raise ValueError(f"CONTRACT_MED_DAY_OUT_OF_RANGE:{mname}")
        dts, sts = _ts(dd, m["decide_hm"]), _ts(sd, m["start_hm"])
        if dts > sts:
            raise ValueError(f"CONTRACT_MED_CAUSALITY_VIOLATION:start_before_decide:{mname}")
        if m.get("discharge_med") is True and m.get("stop_day") is not None:
            raise ValueError(f"CONTRACT_DISCHARGE_MED_WITH_STOP_DAY:{mname}")
        if not m.get("discharge_med") and m.get("stop_day") is None:
            raise ValueError(f"CONTRACT_NON_DISCHARGE_MED_MISSING_STOP_DAY:{mname}")
        if m.get("stop_day") is not None:
            spd = int(m["stop_day"])
            if not (0 <= spd <= los):
                raise ValueError(f"CONTRACT_MED_STOP_OUT_OF_RANGE:{mname}")
            if sts > _ts(spd, m.get("stop_hm") or "23:59"):
                raise ValueError(f"CONTRACT_MED_CAUSALITY_VIOLATION:stop_before_start:{mname}")
        for hw in _norm_hold_windows(m.get("hold_windows")):
            if not (sd <= int(hw["start_day"]) <= int(hw["end_day"]) <= los):
                raise ValueError(f"CONTRACT_MED_INVALID_HOLD_WINDOW:{mname}:d{hw['start_day']}-d{hw['end_day']}")
            hw_reason = str(hw.get("reason") or "")
            if surg_start_ts is not None and ("术前" in hw_reason) and not any(k in hw_reason for k in ("二期", "二次", "再次手术", "下次手术")):
                hw_hm = str(hw.get("hold_hm") or hw.get("start_hm") or "00:00").strip()
                if _ts(int(hw["start_day"]), hw_hm) >= surg_start_ts:
                    raise ValueError(
                        f"CONTRACT_MED_PREOP_HOLD_AFTER_SURGERY:{mname}:d{hw['start_day']}_{hw_hm}_vs_op_d{surg_chk['do_day']}_{surg_chk['op_start_hm']}"
                    )
        teid = m.get("trigger_exam_id")
        if m["basis_type"] == "symptom_or_exam_trigger" and (not teid or teid not in exam_by_id):
            raise ValueError(f"CONTRACT_MED_TRIGGER_EXAM_MISSING:{mname}")
        if teid and not _trigger_exam_causal_ok(exam_by_id.get(teid), dd, m["decide_hm"]):
            raise ValueError(f"CONTRACT_MED_CAUSALITY_VIOLATION:{mname}:trigger={teid}")
        if m.get("indication"):
            ih, isn = _structured_future_exam_details({"day": dd, "time": str(m["decide_hm"]), "role": "DAILY"}, str(m["indication"]), script, profile=profile)
            if ih:
                raise ValueError(f"CONTRACT_MED_CAUSALITY_VIOLATION:indication_leaks_future_exam:{mname}:{ih[0]}:{(isn[0][:40] if isn else '')}")
        if m.get("discharge_med") and (any(w in str(m.get("route") or "") for w in _HOSP_INFUSION_ONLY_WORDS) or any(c in mname for c in _STRICT_CHEMO_CLASS_TOKENS)):
            raise ValueError(f"CONTRACT_IV_OR_CHEMO_DISCHARGE_MED:{mname}")
        if m.get("discharge_med"):
            dc_c_txt = str(m.get("discharge_course") or "").strip()
            if dc_c_txt and not re.search(r"长期|终身|持续维持|规律服药|按需|prn", dc_c_txt, re.I):
                in_days_c = _compute_med_actual_days_as_of(m, los)
                m_dc_tot = re.search(r"(?:总疗程|全程|共需|总共)[^\d\n]{0,6}(\d{1,3})\s*(天|日|周)", dc_c_txt)
                tot_d_c = (int(m_dc_tot.group(1)) * (7 if m_dc_tot.group(2) == "周" else 1)) if m_dc_tot else (int(m["planned_course_days"]) if isinstance(m.get("planned_course_days"), int) and m["planned_course_days"] > 0 else None)
                m_dc_rem = re.search(r"(?:剩余|出院后(?:继续|再|续服|口服|使用|服用)?|仍需|尚需)[^\d\n]{0,10}(\d{1,3})\s*(天|日|周)", dc_c_txt)
                rem_d_c = (int(m_dc_rem.group(1)) * (7 if m_dc_rem.group(2) == "周" else 1)) if m_dc_rem else None
                if tot_d_c and rem_d_c and tot_d_c > in_days_c and abs((in_days_c + rem_d_c) - tot_d_c) > 1:
                    raise ValueError(f"CONTRACT_MED_DISCHARGE_COURSE_ARITHMETIC_MISMATCH:{mname}:inpatient={in_days_c}d+rem={rem_d_c}d!=total={tot_d_c}d")

    raw_hms = tr.get("home_medications")
    if raw_hms is not None:
        if not isinstance(raw_hms, list):
            raise ValueError("CONTRACT_HOME_MED_INVALID:must_be_list")
        allowed_in_act = ("continue", "hold", "switch", "stop")
        allowed_dc_act = ("continue", "resume", "adjust", "stop")
        dc_med_names = [
            _v10_proj._norm_med_name(dm.get("generic_name") or dm.get("name"))
            for dm in (tr.get("medications") or [])
            if isinstance(dm, dict) and dm.get("discharge_med")
        ]
        for i_h, hm in enumerate(raw_hms):
            if not isinstance(hm, dict) or not str(hm.get("name") or "").strip():
                raise ValueError(f"CONTRACT_HOME_MED_INVALID:missing_name:{i_h}")
            if hm.get("inpatient_action") not in allowed_in_act:
                raise ScriptValidationError("contract_error", "CONTRACT_HOME_MED_INVALID", f"treatments.home_medications[{i_h}].inpatient_action", hm.get("inpatient_action"), allowed_in_act, hm.get("name"))
            if hm.get("discharge_action") not in allowed_dc_act:
                raise ScriptValidationError("contract_error", "CONTRACT_HOME_MED_INVALID", f"treatments.home_medications[{i_h}].discharge_action", hm.get("discharge_action"), allowed_dc_act, hm.get("name"))
            if hm.get("discharge_action") == "adjust":
                hm_norm = _v10_proj._norm_med_name(hm.get("generic_name") or hm.get("name"))
                has_dc_ord = bool(hm_norm and hm_norm in dc_med_names)
                if (not str(hm.get("note") or "").strip()) and (not has_dc_ord):
                    raise ValueError(f"CONTRACT_HOME_MED_INVALID:adjust_requires_note_or_discharge_med:{hm.get('name')}")

    for i_sa, sa in enumerate(tr.get("supportive_actions") or []):
        act = sa.get("action") or ""
        if not act:
            raise ValueError("CONTRACT_EMPTY_SUPPORTIVE_ACTION")
        if sa.get("basis_type") not in valid_basis:
            raise ScriptValidationError("contract_error", "CONTRACT_SUPPORTIVE_INVALID_BASIS_TYPE", f"treatments.supportive_actions[{i_sa}].basis_type", sa.get("basis_type"), valid_basis, act)
        if sa.get("decide_day") is None or sa.get("start_day") is None or not sa.get("decide_hm") or not sa.get("start_hm"):
            raise ValueError("CONTRACT_SUPPORTIVE_NO_TIMESTAMPS")
        dd, sd = int(sa["decide_day"]), int(sa["start_day"])
        dts, sts = _ts(dd, sa["decide_hm"]), _ts(sd, sa["start_hm"])
        if not (0 <= dd <= los and 0 <= sd <= los) or dts > sts:
            raise ValueError(f"CONTRACT_SUPPORTIVE_CAUSALITY_VIOLATION:{act}")
        if sa.get("stop_day") is not None:
            spd = int(sa["stop_day"])
            if not (0 <= spd <= los) or sts > _ts(spd, sa.get("stop_hm") or "23:59"):
                raise ValueError(f"CONTRACT_SUPPORTIVE_CAUSALITY_VIOLATION:{act}")
            if sd == spd and _is_valid_hm(sa.get("start_hm")) and _is_valid_hm(sa.get("stop_hm")) and (bool(sa.get("is_invasive_procedure")) or _INVASIVE_PROC_CORE_RE.search(act)) and _to_mins(0, sa["stop_hm"]) <= _to_mins(0, sa["start_hm"]):
                raise ValueError(f"CONTRACT_ZERO_DURATION_ACTION:{act}:{sa['start_hm']}-{sa['stop_hm']}")
        if sa.get("trigger_exam_id"):
            tex_sa = exam_by_id.get(sa["trigger_exam_id"])
            is_post_proc_care = bool(
                tex_sa and (tex_sa.get("kind") in ("病理", "穿刺") or any(k in str(tex_sa.get("name") or "") for k in ("病理", "活检", "穿刺")))
                and any(k in act for k in ("术后", "穿刺后", "活检后", "卧床", "压迫", "制动", "穿刺部位"))
            )
            ok_trig = bool(tex_sa and _ts(int(tex_sa["order_day"]), str(tex_sa["order_hm"])) <= dts) if is_post_proc_care else _trigger_exam_causal_ok(tex_sa, dd, sa["decide_hm"])
            if not ok_trig:
                raise ValueError(f"CONTRACT_SUPPORTIVE_CAUSALITY_VIOLATION:{act}")
        elif sa["basis_type"] == "symptom_or_exam_trigger":
            raise ValueError(f"CONTRACT_SUPPORTIVE_MISSING_TRIGGER_EXAM:{act}")

    # Diagnostic sampling procedure -> specimen exam causality (same-day result must not precede puncture/biopsy)
    _spec_groups = (("腹水", "腹腔"), ("胸水", "胸腔"), ("脑脊液", "腰椎"), ("骨髓",), ("活检", "病理"))
    exams_chk = (script or {}).get("exams") or []
    for sa in (tr.get("supportive_actions") or []):
        act = str(sa.get("action") or "")
        if not any(k in act for k in ("穿刺", "活检", "取材")) or sa.get("start_day") is None or not sa.get("start_hm"):
            continue
        sd_p, shm_p = int(sa["start_day"]), str(sa["start_hm"])
        matched_kws = [kw for grp in _spec_groups if any(g in act for g in grp) for kw in grp]
        if not matched_kws:
            continue
        for ex in exams_chk:
            ename = str(ex.get("name") or "")
            if ex.get("pending_at_discharge") or ex.get("result_day") is None or not ex.get("result_hm"):
                continue
            if int(ex["result_day"]) == sd_p and any(kw in ename for kw in matched_kws):
                if _ts(int(ex["result_day"]), str(ex["result_hm"])) < _ts(sd_p, shm_p):
                    raise ValueError(f"CONTRACT_SPECIMEN_EXAM_BEFORE_SAMPLING_PROCEDURE:{ex.get('id')}:{ename}:result={sd_p}d_{ex.get('result_hm')}<proc={sd_p}d_{shm_p}")


def validate_script_contract(script, profile):
    """Pure schema, enum, temporal-causal, surgical clock ordering, non-empty findings, and meta-talk gate."""
    los, sex, age = int(profile["los"]), str(profile.get("sex") or ""), float(profile.get("age") or 40.0)
    if not _has_duration_token(script.get("chief_complaint")):
        raise ValueError("CONTRACT_CHIEF_COMPLAINT_MISSING_DURATION")
    for req_k in ("dept", "chief_complaint", "hpi", "past_history", "personal_family_history", "general_pe", "specialty_pe"):
        req_val = str(script.get(req_k) or "")
        if not req_val.strip():
            raise ValueError(f"CONTRACT_EMPTY_REQUIRED_FIELD:{req_k}")
        if req_k != "dept" and (m_mt := _META_TALK_RE.search(req_val) or _COT_MONOLOGUE_RE.search(req_val)):
            raise ValueError(f"CONTRACT_META_TALK_IN_SCRIPT:{req_k}:{m_mt.group(0)}")
    if len(script.get("hpi") or "") < 40 or len(script.get("general_pe") or "") < 24 or len(script.get("specialty_pe") or "") < 12:
        raise ValueError("CONTRACT_TEXT_TOO_SHORT")

    dp, tr, exams = script["diagnosis_plan"], script["treatments"], script.get("exams") or []
    surg, pdx_full = tr.get("surgery"), dp.get("primary_dx_full") or ""
    g_pe, s_pe, cc_txt, hpi_txt = script.get("general_pe") or "", script.get("specialty_pe") or "", script.get("chief_complaint") or "", script.get("hpi") or ""

    no_diff_parts = [
        pdx_full, cc_txt, hpi_txt, g_pe, s_pe, (surg or {}).get("name") or "",
        " ".join(s.get("name") or "" for s in dp.get("secondary_diagnoses") or []),
        " ".join(f"{e.get('name') or ''} {e.get('finding') or ''}" for e in exams),
    ]
    combined_pos_txt_no_diff = _strip_negated_phrases(" ".join(no_diff_parts))
    combined_pos_txt = _strip_negated_phrases(" ".join(no_diff_parts + [" ".join(df.get("name") or "" for df in dp.get("differentials") or [])]))
    if sex == "男" and any(w in combined_pos_txt for w in _FEMALE_ONLY_DX_WORDS):
        raise ValueError("CONTRACT_SEX_ANATOMY_MISMATCH:male_with_female_anatomy")
    if sex == "女" and any(w in combined_pos_txt for w in _MALE_ONLY_DX_WORDS):
        raise ValueError("CONTRACT_SEX_ANATOMY_MISMATCH:female_with_male_anatomy")
    if not profile.get("pregnant") and any(w in combined_pos_txt_no_diff for w in _PREG_ONLY_DX_WORDS):
        raise ValueError("CONTRACT_PREGNANCY_MISMATCH")

    s_pe_pos = _strip_negated_phrases(s_pe)
    s_pe_lung_pos = re.sub(r"(?:吸气(?:相|性)|颈部|气管|喉部)[^\n，,。；;]{0,12}哮鸣音|哮鸣音[^\n，,。；;]{0,12}(?:以颈部|以气管|以喉部|吸气相)", "", s_pe_pos)
    if any(k in g_pe for k in ("未闻及干湿", "未闻及明显干湿", "呼吸音清，未闻及啰音")):
        hit_r = next((w for w in ("湿啰音", "干啰音", "哮鸣音", "湿性啰音") if w in s_pe_lung_pos), None)
        if hit_r:
            raise ValueError(f"CONTRACT_PE_LUNG_RALES_CONTRADICTION:general_pe声称未闻及啰音但specialty_pe出现{hit_r}，请统一两处肺部听诊描述")
    if ("无压痛" in g_pe and "无反跳痛" in g_pe) and any(w in s_pe_pos for w in ("明显压痛", "反跳痛", "肌紧张")):
        raise ValueError("CONTRACT_PE_ABDOMINAL_CONTRADICTION")
    if any(w in (cc_txt + " " + pdx_full) for w in _TRAUMA_WORDS) and "否认外伤" in hpi_txt:
        raise ValueError("CONTRACT_TRAUMA_HPI_CONTRADICTION")

    if not isinstance(exams, list):
        raise ValueError("CONTRACT_EXAMS_MUST_BE_LIST")
    exam_by_id, allowed_ex_st = {}, ("abnormal_diagnostic", "abnormal_secondary", "normal_exclusion")
    for i_ex, ex in enumerate(exams):
        eid = str(ex.get("id") or "").strip()
        if not eid:
            raise ValueError(f"CONTRACT_EMPTY_EXAM_ID:{i_ex}")
        if not ex.get("name"):
            raise ValueError(f"CONTRACT_EMPTY_EXAM_NAME:{eid}")
        if ex.get("exam_status") not in allowed_ex_st:
            raise ScriptValidationError("contract_error", "CONTRACT_INVALID_EXAM_STATUS", f"exams[{i_ex}].exam_status", ex.get("exam_status"), allowed_ex_st, eid)
        if ex["order_day"] is None or ex["result_day"] is None:
            raise ValueError(f"CONTRACT_EXAM_MISSING_DAY:{eid}")
        od, rd, ohm, rhm = int(ex["order_day"]), int(ex["result_day"]), ex.get("order_hm"), ex.get("result_hm")
        if not ohm or not rhm:
            raise ValueError(f"CONTRACT_EXAM_INVALID_HM:{eid}")
        if od < 0 or od > los:
            raise ValueError(f"CONTRACT_EXAM_ORDER_DAY_OUT_OF_RANGE:{eid}")
        if _ts(rd, rhm) < _ts(od, ohm):
            raise ValueError(f"CONTRACT_EXAM_RESULT_BEFORE_ORDER:{eid}")
        if not ex.get("pending_at_discharge") and _ts(rd, str(rhm or "00:00")) > (los, "10:00"):
            raise ValueError(f"CONTRACT_EXAM_AFTER_DISCHARGE_WITHOUT_PENDING:{eid}:result=d{rd}_{rhm}>ds_d{los}_10:00")
        if ex.get("pending_at_discharge") and _ts(rd, str(rhm or "00:00")) <= (los, "10:00"):
            raise ValueError(f"CONTRACT_PENDING_EXAM_BEFORE_DISCHARGE:{eid}:pending_at_discharge=true时result必须晚于出院截断d{los}_10:00")
        fd = str(ex.get("finding") or "")
        if not ex.get("pending_at_discharge") and (not fd.strip() or _EMPTY_FINDING_RE.match(fd.strip())):
            raise ValueError(f"CONTRACT_EMPTY_EXAM_FINDING:{eid}")
        if (ex.get("kind") == "培养" or "培养" in ex["name"]) and not ex.get("pending_at_discharge"):
            if rd < od + 1:
                raise ValueError(f"CONTRACT_CULTURE_RESULT_TOO_EARLY:{eid}")
            elapsed_mins = max(0, _to_mins(rd, rhm) - _to_mins(od, ohm))
            eff_hrs = (elapsed_mins + 240) // 60
            for m_clm in re.finditer(r"(?:培养|孵育)[^\d\n]{0,6}(\d+)\s*(天|日|小时|h)", fd, re.I):
                val_c, unit_c = int(m_clm.group(1)), m_clm.group(2).lower()
                if (unit_c in ("天", "日") and val_c > eff_hrs // 24) or (unit_c in ("小时", "h") and val_c > eff_hrs):
                    raise ValueError(f"CONTRACT_CULTURE_INCUBATION_DAYS_EXCEED_ELAPSED:{eid}:{m_clm.group(0)}")
        exam_by_id[eid] = ex

    _check_surgery_contract_v14(surg, profile, exams, exam_by_id, los, medications=tr.get("medications") or [], weight_kg=(script.get("weight_kg") or profile.get("synthetic_weight_kg")))

    traj, allowed_trajs = dp.get("trajectory") or "", ("确诊->确诊", "疑似->确诊", "疑似->疑似")
    if traj not in allowed_trajs:
        raise ScriptValidationError("contract_error", "CONTRACT_INVALID_DX_TRAJECTORY", "diagnosis_plan.trajectory", traj, allowed_trajs)
    if not pdx_full:
        raise ValueError("CONTRACT_EMPTY_PRIMARY_DX")
    if traj == "确诊->确诊":
        if dp.get("admit_state") != "确诊" or dp.get("discharge_state") != "确诊":
            raise ValueError("CONTRACT_TRAJECTORY_STATE_MISMATCH:确诊->确诊")
        has_prior = len(dp.get("prior_evidence_source") or "") >= 4 or len(dp.get("confirm_basis") or "") >= 4
        if not (has_prior or any((not e.get("pending_at_discharge")) and _ts(e["result_day"], e["result_hm"]) <= (0, "09:30") and e["exam_status"] == "abnormal_diagnostic" for e in exams)):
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
        if _finding_is_pure_normal_or_negative(cev.get("finding") or ""):
            raise ValueError(f"CONTRACT_CONFIRM_FINDING_NOT_ABNORMAL:{ceid}")
    else:
        if dp.get("admit_state") != "疑似" or dp.get("discharge_state") != "疑似":
            raise ValueError("CONTRACT_TRAJECTORY_STATE_MISMATCH:疑似->疑似")
        ceid = dp.get("confirm_exam_id")
        if ceid is not None and not exam_by_id.get(ceid, {}).get("pending_at_discharge"):
            raise ValueError("CONTRACT_UNCONFIRMED_DISCHARGE_HAS_CONFIRM_EXAM")

    allowed_srcs, allowed_diff_st = ("pre_existing", "admit_finding", "inpatient_new"), ("excluded_inpatient", "clinical_distinction", "unexcluded_at_discharge")
    for i_sdx, sdx in enumerate(dp.get("secondary_diagnoses") or []):
        sname = sdx.get("name") or ""
        if not sname or sname == pdx_full:
            raise ValueError("CONTRACT_INVALID_SECONDARY_NAME")
        src = sdx.get("source") or ("inpatient_new" if sdx.get("at_admission") is False else "")
        if src not in allowed_srcs:
            raise ScriptValidationError("contract_error", "CONTRACT_SECONDARY_MISSING_SOURCE", f"diagnosis_plan.secondary_diagnoses[{i_sdx}].source", src, allowed_srcs, sname)
        seid = sdx.get("exam_id")
        if src in ("pre_existing", "admit_finding"):
            if sdx.get("at_admission") is False:
                raise ValueError(f"CONTRACT_SECONDARY_AT_ADMISSION_MISMATCH:{sname}")
            if seid:
                se = exam_by_id.get(seid)
                if not se or se.get("pending_at_discharge"):
                    raise ValueError(f"CONTRACT_SECONDARY_MISSING_EXAM:{seid}")
                if _ts(se["result_day"], se["result_hm"]) > (0, "09:30"):
                    raise ValueError(f"CONTRACT_ADMIT_SECONDARY_USES_LATER_EXAM:{seid}")
        else:
            if not seid or seid not in exam_by_id:
                raise ValueError(f"CONTRACT_INPATIENT_SECONDARY_MISSING_EXAM:{sname}")
            se = exam_by_id[seid]
            if se.get("pending_at_discharge"):
                raise ValueError(f"CONTRACT_INPATIENT_SECONDARY_PENDING_EXAM:{seid}")
            if _ts(se["result_day"], se["result_hm"]) <= (0, "09:30"):
                raise ValueError(f"CONTRACT_INPATIENT_SECONDARY_NOT_POST_ADMIT:{seid}")

    ref_ex_ids = dp.get("refinement_exam_ids")
    if ref_ex_ids is not None:
        if not isinstance(ref_ex_ids, list) or any((not isinstance(x, str) or not x.strip() or x.strip() not in exam_by_id) for x in ref_ex_ids):
            raise ValueError(f"CONTRACT_REFINEMENT_EXAM_UNKNOWN:{ref_ex_ids}")

    for i_df, df in enumerate(dp.get("differentials") or []):
        dname, st = df.get("name") or "", df.get("status") or ""
        if st not in allowed_diff_st:
            raise ScriptValidationError("contract_error", "CONTRACT_DIFF_INVALID_STATUS", f"diagnosis_plan.differentials[{i_df}].status", st, allowed_diff_st, dname)
        if st == "excluded_inpatient":
            exid = df.get("exclude_exam_id")
            if not exid or exid not in exam_by_id:
                raise ValueError(f"CONTRACT_DIFF_MISSING_EXCLUDE_EXAM:{dname}")
            exv = exam_by_id[exid]
            if exv.get("pending_at_discharge") or _ts(exv["result_day"], exv["result_hm"]) <= (0, "09:30"):
                raise ValueError(f"CONTRACT_DIFF_EXCLUDE_EXAM_NOT_INPATIENT:{exid}")
        elif st == "clinical_distinction" and df.get("exclude_exam_id"):
            raise ValueError(f"CONTRACT_CLINICAL_DISTINCTION_WITH_EXCLUDE_EXAM_ID:{dname}:{df['exclude_exam_id']}")

    _validate_pre_admit_source_time_guard(script, profile)
    _validate_exam_basis_crossref(script, profile)
    _check_meds_and_supportive_contract_v14(tr, exam_by_id, los, profile, script)

    daily, days_present, seen_daily_ts = script.get("daily_states") or [], set(), set()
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
        seen_daily_ts.add(ts_key); days_present.add(d)
        for vk in ("T", "P", "R", "SBP", "DBP"):
            if row.get(vk) is None:
                raise ValueError(f"CONTRACT_DAILY_MISSING_VITAL:{d}:{vk}")
        if row["SBP"] - row["DBP"] < 15:
            raise ValueError(f"CONTRACT_DAILY_IMPLAUSIBLE_PULSE_PRESSURE:{d}")
        bed = row.get("bedside_symptoms_signs") or ""
        if not str(bed).strip():
            raise ValueError(f"CONTRACT_DAILY_EMPTY_BEDSIDE:{d}")
        if float(row["T"]) >= 37.8 and _FEBRILE_CLAIM_NORMAL_RE.search(bed):
            raise ValueError(f"CONTRACT_FEBRILE_BEDSIDE_CONTRADICTION:d{d}:T={row['T']}")
        bed_no_scar = _strip_negated_phrases(re.sub(r"切口未形成|尚未形成切口|未见切口", "", _PAST_SCAR_RE.sub("", bed)))
        if surg is None or ts_key < surg_end_ts:
            has_drain_p = _has_prior_bedside_drain(script, ts_key)
            bed_chk = _PRIOR_BEDSIDE_POSTOP_RE.sub("", bed_no_scar) if has_drain_p else bed_no_scar
            postop_re = _NONSURG_CUR_POSTOP_NO_DRAIN_RE if has_drain_p else _NONSURG_CUR_POSTOP_RE
            prior_sa_procs = [
                _clean_paren_ws(sa.get("action")) for sa in ((script.get("treatments") or {}).get("supportive_actions") or [])
                if sa.get("start_day") is not None and _ts(int(sa["start_day"]), str(sa.get("start_hm") or "00:00")) <= ts_key and len(_clean_paren_ws(sa.get("action"))) >= 4
            ]
            preop_plk = any(
                (surg is None or not str(surg.get("name") or "").strip() or str(surg.get("name")).strip() not in cl_p) and not any(p in cl_p for p in prior_sa_procs)
                for cl_p in re.split(r"[。；;\n]+", bed_chk) if cl_p.strip() and _PREOP_POST_LEAK_RE.search(cl_p)
            )
            if postop_re.search(bed_chk) or preop_plk:
                raise ValueError(f"CONTRACT_PREOP_BEDSIDE_CONTAMINATION:d{d}_{row['obs_hm']}")
        mon_txt = str(row.get("bedside_monitoring") or "")
        leaks, leak_snips = _structured_future_exam_details({"day": d, "time": row["obs_hm"], "role": "DAILY"}, f"{bed}\n{mon_txt}" if mon_txt else bed, script, profile=profile)
        if leaks:
            raise ValueError(f"CONTRACT_BEDSIDE_LEAKS_FUTURE_EXAM:d{d}:{','.join(leaks)}:违规原句='{(leak_snips[0][:36] if leak_snips else '')}'")

    for d in range(los + 1):
        if d not in days_present:
            raise ValueError(f"CONTRACT_MISSING_DAILY_STATE:{d}")
    if not any(int(r["day"]) == 0 and _ts(0, r["obs_hm"]) <= (0, "09:30") for r in daily):
        raise ValueError("CONTRACT_ADMIT_BEDSIDE_AFTER_HR")
    if not any(int(r["day"]) == los and _ts(los, r["obs_hm"]) <= (los, "10:00") for r in daily):
        raise ValueError("CONTRACT_DISCHARGE_BEDSIDE_AFTER_DS")
    if surg is not None:
        do_d = int(surg["do_day"])
        if not any(int(r["day"]) == do_d and _ts(do_d, surg["op_end_hm"]) <= _ts(int(r["day"]), r["obs_hm"]) <= _ts(do_d, surg["post_hm"]) for r in daily):
            raise ValueError(f"CONTRACT_MISSING_POSTOP_BEDSIDE_STATE:d{do_d}:{surg['op_end_hm']}-{surg['post_hm']}")
        if _cohort_filter.classify_adult_stratum(profile) == "elective_surgery":
            dx_ind_txt = f"{profile.get('primary_dx_raw') or ''} {pdx_full} {surg.get('name') or ''} {surg.get('preop_eval') or ''}"
            if not re.search(r"炎|感染|脓肿|穿孔|坏疽|化脓|积脓|蜂窝织炎|败血|脓毒|发热待查", dx_ind_txt):
                for r in daily:
                    rd_i = int(r["day"])
                    if (rd_i < do_d or (rd_i == do_d and _ts(rd_i, r["obs_hm"]) < _ts(do_d, surg["op_start_hm"]))) and float(r["T"]) >= 38.0:
                        raise ValueError(f"CONTRACT_ELECTIVE_SURGERY_PREOP_FEVER:d{rd_i}_T={r['T']}:非感染性择期手术术前高热(>=38.0℃)不得未经感染排查直接手术")

    pe_leaks, _ = _structured_future_exam_details({"day": 0, "time": "09:30", "role": "HR"}, f"{g_pe}\n{s_pe}", script, profile=profile)
    if pe_leaks:
        raise ValueError(f"CONTRACT_PE_LEAKS_FUTURE_EXAM:{','.join(pe_leaks)}")
    all_hist_txt = f"{script.get('personal_family_history') or ''}\n{script.get('past_history') or ''}\n{hpi_txt}"
    if sex == "男" and re.search(r"孕产史|月经史|末次月经|经期规律|G\d+P\d+", all_hist_txt):
        raise ValueError("CONTRACT_DEMOGRAPHIC_TEMPLATE_BLEED:male_obgyn_history")
    if sex == "女" and age >= 56.0 and re.search(r"育龄女性|育龄期女性", all_hist_txt):
        raise ValueError("CONTRACT_DEMOGRAPHIC_TEMPLATE_BLEED:postmenopausal_fertile_label")

    script["daily_states"] = sorted(daily, key=lambda x: (int(x["day"]), x["obs_hm"]))
    script["exams"] = sorted(exams, key=lambda x: (int(x["order_day"]), x["order_hm"], int(x["result_day"]), x["result_hm"], x["id"]))
    script["admission_snapshot"] = build_admission_snapshot(profile, script)
    snap_tmp, m_hr = script["admission_snapshot"], re.search(r"心率\s*(\d{2,3})\s*次/分", g_pe)
    sec_names_txt = " ".join(s.get("name") or "" for s in dp.get("secondary_diagnoses") or [])
    if m_hr and snap_tmp.get("P") is not None and abs(int(m_hr.group(1)) - int(snap_tmp["P"])) > 2 and not any(w in (g_pe + s_pe + pdx_full + sec_names_txt) for w in ("房颤", "心房颤动", "脉短绌")):
        raise ValueError(f"CONTRACT_PE_HR_PULSE_MISMATCH:HR={m_hr.group(1)}_vs_P={snap_tmp['P']}")
    return True


def audit_script_core_v14(script, profile):
    """Strictly generic adult ward invariants (zero single-disease/single-drug patches)."""
    tr, meds, surg, los = script["treatments"], (script["treatments"].get("medications") or []), script["treatments"].get("surgery"), int(profile["los"])
    dc_cands = [r for r in script["daily_states"] if _ts(r["day"], r["obs_hm"]) <= (los, "10:00")]
    dc_rows = ([dc_cands[-1]] if dc_cands else []) + ([script["daily_states"][-1]] if script["daily_states"] and (not dc_cands or script["daily_states"][-1] != dc_cands[-1]) else [])
    for d_last in dc_rows:
        if d_last["T"] >= 37.8 or d_last["SBP"] >= 150 or d_last["SBP"] < 90 or d_last["DBP"] >= 95 or d_last["P"] >= 110:
            raise ValueError(f"PLAUSIBILITY_UNSTABLE_DISCHARGE_VITALS: T={d_last['T']} BP={d_last['SBP']}/{d_last['DBP']} P={d_last['P']}")

    if not (profile or {}).get("surgical"):
        for bucket, k_txt, tag in (((script or {}).get("exams") or [], "name", "exam"), (meds, "indication", "med")):
            for item in bucket:
                if _NONSURG_CUR_POSTOP_RE.search(_strip_negated_phrases(_PAST_SCAR_RE.sub("", str(item.get(k_txt) or "")))):
                    raise ValueError(f"PLAUSIBILITY_NONSURGICAL_POSTOP_TERMINOLOGY:{tag}:{item.get('name')}")

    if surg is not None and any(w in (surg.get("anesthesia") or "") for w in ("腰硬联合", "椎管内", "硬膜外", "蛛网膜下腔")):
        sd, op_end_hm = int(surg["do_day"]), str(surg.get("op_end_hm") or "23:59")
        for m in meds:
            mname = m.get("name") or ""
            if not any(tok in mname for tok in _ANTICOAG_NEURAXIAL_WASHOUT_CLASS):
                continue
            sd_m, sp_m, hws = int(m.get("start_day") or 0), int(m["stop_day"]) if m.get("stop_day") is not None else los, _norm_hold_windows(m.get("hold_windows"))
            _active = lambda d_c: sd_m <= d_c <= sp_m and not any(int(hw["start_day"]) <= d_c <= int(hw["end_day"]) for hw in hws)
            if any(_active(d_c) for d_c in range(max(0, sd - 2), sd)) or (_active(sd) and sd_m == sd and str(m.get("start_hm") or "00:00") <= op_end_hm):
                raise ValueError(f"PLAUSIBILITY_NEURAXIAL_ANTITHROMBOTIC_WASHOUT_VIOLATION:{mname}:do_day={sd}")

    for m in meds:
        if m.get("basis_type") == "chronic_continuation" and not m.get("discharge_med") and m.get("stop_day") is not None and int(m["stop_day"]) == los:
            if not re.search(r"停用|停药|停服|换用|改用|替代|调整方案|过敏|禁忌|不耐受|出血|低血压|高钾|肌酐|不适|出院前暂停", _strip_negated_phrases(str(m.get("indication") or ""))):
                raise ValueError(f"PLAUSIBILITY_CHRONIC_MED_UNEXPLAINED_STOP_AT_DISCHARGE:{m.get('name')}")


def _classify_layer2_exception(exc):
    if isinstance(exc, ScriptValidationError):
        return exc.category, exc.code, exc.field_path, exc.actual_value, list(exc.allowed_values) if isinstance(exc.allowed_values, (list, tuple)) else exc.allowed_values
    code = str(exc).split(":", 1)[0] or type(exc).__name__
    return ("plausibility_error" if code.startswith("PLAUSIBILITY_") else "contract_error"), code, "$", None, None


def _format_layer2_retry_hint(exc):
    if isinstance(exc, ScriptValidationError) and exc.category == "length_truncated":
        return f"原因：{exc}。注意：上轮输出因达到 max_tokens 上限被截断，请精简叙述并确保完整输出末尾 '}}'。"
    if isinstance(exc, ScriptValidationError) and exc.allowed_values is not None:
        al = "|".join(str(x) for x in exc.allowed_values) if isinstance(exc.allowed_values, (list, tuple)) else str(exc.allowed_values)
        return f"原因：{exc}（字段 `{exc.field_path}` 实际值 {exc.actual_value!r}，仅允许：{al}）"
    return _v10_prompts.build_v10_l2_retry_hints(exc, base_hint=f"原因：{exc}")


def audit_script_clinical_critic_llm(client, script, profile, seed, attempt=0, cdss_summary="", cdss_validation_report=None, specs=None, prior_critic_issues=None):
    """Independent clinical safety critic with strict schema, finish, and constraint_incompatible checks."""
    _, critic_prompt = _v10_prompts.build_v10_critic_payload_and_prompt(script, profile, cdss_summary=cdss_summary, cdss_validation_report=cdss_validation_report, specs=specs, prior_critic_issues=prior_critic_issues)
    eff_ctx = 32768 if _is_v07_client(client) else MAX_MODEL_LEN
    est_c_tok = int((len(_v10_prompts.SYSTEM_CLINICAL_CRITIC_V10) + len(critic_prompt)) * 0.65) + 128
    if eff_ctx - est_c_tok - 32 < 400:
        raise ValueError(f"CRITIC_CONTEXT_BUDGET_EXHAUSTED:est={est_c_tok},ctx={eff_ctx}")
    resp = client.generate(
        messages=[{"role": "system", "content": _v10_prompts.SYSTEM_CLINICAL_CRITIC_V10}, {"role": "user", "content": critic_prompt}],
        max_tokens=min(4096 if _is_v07_client(client) else 1800, eff_ctx - est_c_tok - 32),
        sampling={"temperature": 0.0, "top_p": 1.0} if _is_v07_client(client) else {"temperature": 0.0, "top_p": 1.0, "top_k": -1},
        seed=(int(seed) + int(profile.get("idx", 0)) * 503 + int(attempt) * 31) % (2 ** 31),
    )
    if str(resp.get("finish") or "").lower() == "length":
        raise ValueError("CRITIC_OUTPUT_TRUNCATED_LENGTH")
    obj = _parse_json_object(resp.get("text") or "")
    if not isinstance(obj, dict) or not isinstance(obj.get("pass"), bool):
        raise ValueError("CRITIC_INVALID_PASS_FIELD")
    passed, status = obj["pass"], str(obj.get("status") or "").strip().lower()
    if status not in ("pass", "violation", "insufficient_info", "constraint_incompatible"):
        raise ValueError(f"CRITIC_INVALID_STATUS:{obj.get('status')}")
    if not isinstance(obj.get("issues"), list):
        raise ValueError("CRITIC_INVALID_ISSUES_TYPE")
    issues = [str(x).strip() for x in obj["issues"] if str(x).strip()][:3]
    if status == "constraint_incompatible":
        meds_chk = ((script or {}).get("treatments") or {}).get("medications") or []
        has_hosp_inf_dc = any(m.get("discharge_med") and (any(w in str(m.get("route") or "") for w in _HOSP_INFUSION_ONLY_WORDS) or any(c in str(m.get("name") or "") for c in _STRICT_CHEMO_CLASS_TOKENS)) for m in meds_chk)
        critic_blob = " ".join(issues + [str(obj.get("evidence") or ""), str(obj.get("reason") or "")])
        if "无阻断级问题" in critic_blob and not has_hosp_inf_dc:
            passed, status, issues = True, "pass", []
        elif (not has_hosp_inf_dc) and re.search(r"皮下|口服|吸入|外用|出院带药|剂型|discharge_med", critic_blob):
            status = "violation"
    if passed and (status != "pass" or issues):
        raise ValueError(f"CRITIC_INCONSISTENT_PASS_STATUS_ISSUES:status={status},issues={len(issues)}")
    if not passed and status == "pass":
        status = "violation"
    if not passed and not issues:
        issues = ["存在未通过的临床药理/剂量、适应证或监测闭环缺陷，请全面复核"]
    if isinstance(obj.get("checks"), dict):
        resp["_critic_checks"] = obj["checks"]
    resp["_critic_status"] = status
    return passed, issues, resp


def _cdss_status_error(inv_status, report):
    if inv_status == "violation":
        return ScriptValidationError("plausibility_error", "SCRIPT_CDSS_VIOLATION", "$", detail="；".join(report.get("violations") or ["SCRIPT_CDSS_VIOLATION"]))
    if inv_status == "insufficient_info":
        return ScriptValidationError("plausibility_error", "SCRIPT_CDSS_INSUFFICIENT_INFO", "$", detail="；".join(report.get("insufficient_info") or ["SCRIPT_CDSS_INSUFFICIENT_INFO"]))
    return None


def generate_case_script(
    client, profile, seed, max_tries=6, max_tokens=LAYER2_MAX_TOKENS, attempt_recorder=None,
    enable_clinical_critic=None, critic_client=None, enable_cdss_tools=True, enable_cdss_invariants=None,
):
    """Run Layer 2 LLM script generation with optional CDSS tools & invariants, generic adult audit, and critic gate."""
    base_prompt, cdss_enabled = build_script_prompt(profile), bool(enable_cdss_tools)
    cdss_inv_enabled = cdss_enabled if enable_cdss_invariants is None else bool(enable_cdss_invariants)
    last_err, latest_hints, prior_hints_by_code, prior_critic_issues = None, [], [], []
    last_prompt_tokens = last_prompt_chars = cdss_agent_trace = None
    contract_failures = attempt = 0
    max_total_attempts, cdss_ev_txt, last_draft = int(max_tries) + 2, "", ""
    if enable_clinical_critic is None:
        eff_cr = critic_client or client
        enable_clinical_critic = bool(getattr(eff_cr, "base_url", "") or "") and "mock" not in str(getattr(eff_cr, "base_url", "") or "").lower() and "mock" not in str(getattr(eff_cr, "model", "") or "").lower()

    def _rec(phase, attempt_i, **kw):
        if attempt_recorder is not None:
            attempt_recorder({"phase": phase, "admission_id": profile.get("admission_id"), "pair_idx": int(profile.get("idx", 0)), "stratum": profile.get("stratum"), "attempt": attempt_i, "cdss_tools_enabled": cdss_enabled, **kw})

    def _archive_hints():
        for ck, ht in latest_hints:
            if ht and all(x[1] != ht for x in prior_hints_by_code):
                prior_hints_by_code.append((ck, ht))

    while attempt < max_total_attempts and contract_failures < int(max_tries):
        s_val = (int(seed) + int(profile["idx"]) * 131 + attempt * 9973) % (2 ** 31)
        use_tool_round = cdss_enabled and attempt == 0 and bool(profile.get("use_kb_pathway", True)) and _has_tool_client(client)
        if last_err is None and not latest_hints:
            prompt = base_prompt
        else:
            ordered_hints, used_codes, prior_added = [], set(), 0
            for ck, ht in latest_hints:
                if ht and ht not in ordered_hints:
                    ordered_hints.append(ht)
                if ck:
                    used_codes.add(ck)
            for ck, ht in reversed(prior_hints_by_code):
                if ck in used_codes or not ht:
                    continue
                short_ht = ht[:180] + ("..." if len(ht) > 180 else "")
                if short_ht not in ordered_hints:
                    ordered_hints.append(short_ht)
                used_codes.update([ck] if ck else ())
                prior_added += 1
                if prior_added >= 2:
                    break
            hints_block = "\n".join(f"  {i + 1}. {h}" for i, h in enumerate(ordered_hints))
            ev_block = f"\n\n【首轮 CDSS 工具参考摘要】\n{cdss_ev_txt}" if cdss_ev_txt else ""
            draft_block = f"\n\n【上一轮完整剧本 JSON 草稿（请仅针对下方报错项精确修订）】\n{last_draft}" if last_draft else ""
            prompt = base_prompt + ev_block + draft_block + f"\n\n【前序校验累计发现以下问题，本次必须严格规避并输出完整合法 JSON】\n{hints_block}"

        cur_chars = len(_v10_prompts.SYSTEM_PLANNER_V10) + len(prompt)
        tools_for_p = [t for t in _cdss_tools.CDSS_TOOLS_SCHEMA if profile.get("surgical") or (t.get("function") or {}).get("name") != "check_perioperative_and_surgical_safety"] if cdss_enabled else []
        tool_oh = (int(len(json.dumps(tools_for_p, ensure_ascii=False)) * 0.52) + 900) if use_tool_round else 0
        if last_prompt_tokens and last_prompt_chars is not None and 0 <= (cur_chars - last_prompt_chars) <= 600:
            est_prompt = int(last_prompt_tokens) + int((cur_chars - last_prompt_chars) * 0.65) + 64 + (tool_oh if int(last_prompt_tokens) < 4200 else 0)
        else:
            est_prompt = max(2200, int(cur_chars * 0.58) + 128 + tool_oh)
        is_large_cli = _is_v07_client(client) or _has_tool_client(client)
        eff_model_len = 32768 if is_large_cli else MAX_MODEL_LEN
        req_cap = max(int(max_tokens), 16384) if is_large_cli else int(max_tokens)
        avail_gen = eff_model_len - est_prompt - 64
        if avail_gen < 1200 and last_draft:
            prompt = base_prompt + ev_block + f"\n\n【前序校验发现以下问题（已略去上一轮全文草稿），请输出完整合法 JSON】\n{hints_block}"
            cur_chars = len(_v10_prompts.SYSTEM_PLANNER_V10) + len(prompt)
            est_prompt = max(2200, int(cur_chars * 0.58) + 128 + tool_oh)
            avail_gen = eff_model_len - est_prompt - 64
        if avail_gen < 1200:
            raise ScriptValidationError("length_truncated", "LAYER2_CONTEXT_BUDGET_EXHAUSTED", "$", est_prompt, f"<={eff_model_len - 1264}", f"est_prompt={est_prompt},max_model_len={eff_model_len}")
        eff_max_tok = min(req_cap, avail_gen)
        l2_temp = 0.35 if attempt <= 1 else (0.43 if attempt == 2 else (0.51 if attempt == 3 else (0.59 if attempt == 4 else 0.65)))
        l2_sampling = _make_sampling(client, l2_temp, 0.90)
        call_cfg = {"model": getattr(client, "model", None), "base_url": _redact_base_url(getattr(client, "base_url", None)), "seed": s_val, "max_tokens": eff_max_tok, "max_model_len": eff_model_len, "sampling": dict(l2_sampling), "prompt_chars": cur_chars, "use_cdss_tools": bool(use_tool_round), "cdss_tools_enabled": cdss_enabled}
        t_call0 = time.perf_counter()
        try:
            if use_tool_round:
                tool_cli = client if hasattr(client, "generate_with_tools") else _unwrap_client(client)
                resp = tool_cli.generate_with_tools(messages=[{"role": "system", "content": _v10_prompts.SYSTEM_PLANNER_V10}, {"role": "user", "content": prompt + "\n\n【可用 CDSS 循证规划工具】在生成最终 JSON 前，请优先并行调用适用工具核验分期、剂量、围术期安全与培养周期，随后输出完整 JSON。"}], tools=tools_for_p, max_tokens=eff_max_tok, sampling=l2_sampling, seed=s_val, max_tool_rounds=3)
                t_trace = list(resp.get("tool_trace") or [])
                if t_trace:
                    ev_lines, ev_chars, compact_res = [], 0, []
                    for ti in t_trace:
                        raw_s = json.dumps(ti.get("result") or {}, ensure_ascii=False, separators=(",", ":"))
                        compact_res.append({"round": ti.get("round"), "name": ti.get("name"), "result_summary": raw_s[:1200] + ("...[truncated]" if len(raw_s) > 1200 else "")})
                        ln_s = f"- {ti.get('name')}: {raw_s[:900]}"
                        if len(ev_lines) < 10 and ev_chars + len(ln_s) <= 4200:
                            ev_lines.append(ln_s); ev_chars += len(ln_s) + 1
                    cdss_agent_trace = {"tool_rounds": int(resp.get("tool_rounds") or 1), "total_tool_calls": len(t_trace), "tools_invoked": [str(ti.get("name") or "") for ti in t_trace], "tool_results_compact": compact_res}
                    cdss_ev_txt = "\n".join(ev_lines)[:4500]
                    _rec("cdss_tool_calls", attempt, cdss_agent_trace=cdss_agent_trace, prompt_tokens=int(resp.get("prompt_tokens") or 0), completion_tokens=int(resp.get("completion_tokens") or 0))
            else:
                resp = client.generate(messages=[{"role": "system", "content": _v10_prompts.SYSTEM_PLANNER_V10}, {"role": "user", "content": prompt}], max_tokens=eff_max_tok, sampling=l2_sampling, seed=s_val)
        except Exception as exc:  # noqa: BLE001
            _rec("transport_error", attempt, call_config=call_cfg, elapsed_s=round(time.perf_counter() - t_call0, 3), error_category="llm_transport_error", error_code="LLM_TRANSPORT_ERROR", error_message=str(exc))
            last_err = ScriptValidationError("llm_transport_error", "LLM_TRANSPORT_ERROR", detail=str(exc))
            _archive_hints(); latest_hints = [("LLM_TRANSPORT_ERROR", _format_layer2_retry_hint(last_err))]
            contract_failures += 1; attempt += 1; continue

        elapsed_s = round(time.perf_counter() - t_call0, 3)
        obs_pt, obs_ct, raw_text = int(resp.get("prompt_tokens") or 0), int(resp.get("completion_tokens") or 0), resp.get("text") or ""
        if obs_pt > 0:
            last_prompt_tokens, last_prompt_chars = obs_pt, cur_chars
        resp["cdss_tools_enabled"] = cdss_enabled
        _rec("raw_response", attempt, call_config=call_cfg, finish=resp.get("finish"), prompt_tokens=obs_pt, completion_tokens=obs_ct, elapsed_s=elapsed_s, raw_response_text=raw_text)

        cur_err_hints = []
        try:
            if str(resp.get("finish") or "").lower() == "length":
                last_draft = ""
                raise ScriptValidationError("length_truncated", "LAYER2_OUTPUT_TRUNCATED_LENGTH", "$", resp.get("completion_tokens"), f"<{eff_max_tok}", f"finish=length,completion_tokens={resp.get('completion_tokens')}")
            obj = _parse_json_object(raw_text)
            last_draft = json.dumps(obj, ensure_ascii=False, separators=(",", ":")) if isinstance(obj, dict) else ""
            norm = _align_same_day_routine_clocks_v10(canonicalize_script_clock_and_sets(normalize_script_format(obj, profile), profile))
            e_contract = e_plaus = None
            try:
                validate_script_contract(norm, profile)
            except Exception as exc_c:  # noqa: BLE001
                e_contract = exc_c
            try:
                audit_script_core_v14(norm, profile)
            except Exception as exc_p:  # noqa: BLE001
                if e_contract is None or isinstance(exc_p, (ScriptValidationError, ValueError)):
                    e_plaus = exc_p
            cdss_inv_report = _cdss_tools.validate_script_cdss_invariants(norm, profile, strict_minute=False) if cdss_inv_enabled else None
            inv_status = str((cdss_inv_report or {}).get("status") or "pass")
            if cdss_inv_enabled and inv_status == "constraint_incompatible":
                raise ProfileConstraintIncompatibleError(f"CONSTRAINT_INCOMPATIBLE:{profile.get('admission_id')}:{'；'.join(cdss_inv_report.get('violations') or ['constraint_incompatible'])}")
            e_cdss = _cdss_status_error(inv_status, cdss_inv_report) if cdss_inv_enabled else None
            if e_contract is None and e_plaus is None:
                if e_cdss is not None:
                    raise e_cdss
                if enable_clinical_critic:
                    try:
                        c_ok, c_issues, c_resp = audit_script_clinical_critic_llm(critic_client or client, norm, profile, seed, attempt=attempt, cdss_summary=cdss_ev_txt, cdss_validation_report=cdss_inv_report, specs=build_v14_schedule(profile, norm), prior_critic_issues=prior_critic_issues)
                    except Exception as exc_cr:  # noqa: BLE001
                        c_ok, c_issues, c_resp = False, [f"CRITIC_ERROR_FAIL_CLOSED:{exc_cr}"], None
                    if not c_ok:
                        if (c_resp or {}).get("_critic_status") == "constraint_incompatible":
                            raise ProfileConstraintIncompatibleError(f"CONSTRAINT_INCOMPATIBLE:{profile.get('admission_id')}:{'；'.join(c_issues)}")
                        prior_critic_issues.extend(s for s in (str(ci or "").strip() for ci in c_issues) if s and s not in prior_critic_issues)
                        _rec("clinical_critic_reject", attempt, issues=list(c_issues), prompt_tokens=int((c_resp or {}).get("prompt_tokens") or 0), completion_tokens=int((c_resp or {}).get("completion_tokens") or 0))
                        cur_err_hints = [("PLAUSIBILITY_LLM_CLINICAL_CRITIC", "独立临床审方/主治复核发现以下必须修改的硬伤：" + "；".join(c_issues))]
                        raise ScriptValidationError("plausibility_error", "PLAUSIBILITY_LLM_CLINICAL_CRITIC", "$", detail="；".join(c_issues))
                    _rec("clinical_critic_pass", attempt, checks=(c_resp or {}).get("_critic_checks"), prompt_tokens=int((c_resp or {}).get("prompt_tokens") or 0), completion_tokens=int((c_resp or {}).get("completion_tokens") or 0))
                _rec("validation_result", attempt, passed=True, error_category=None, error_code=None, error_message=None)
                if cdss_agent_trace is not None:
                    norm["cdss_agent_trace"] = cdss_agent_trace
                return norm, resp
            for sub_e in (e_contract, e_plaus, e_cdss):
                if sub_e is not None:
                    h_txt = _format_layer2_retry_hint(sub_e)
                    if h_txt and all(x[1] != h_txt for x in cur_err_hints):
                        cur_err_hints.append((_classify_layer2_exception(sub_e)[1] or type(sub_e).__name__, h_txt))
            raise (e_contract if e_contract is not None else e_plaus)
        except ProfileConstraintIncompatibleError:
            _rec("validation_result", attempt, passed=False, error_category="constraint_incompatible", error_code="CONSTRAINT_INCOMPATIBLE", error_message="Profile constraint incompatible; trigger outer resample")
            raise
        except Exception as exc:  # noqa: BLE001
            err_cat, err_code, err_fp, err_act, err_alw = _classify_layer2_exception(exc)
            _rec("validation_result", attempt, passed=False, error_category=err_cat, error_code=err_code, error_field_path=err_fp, error_actual_value=err_act, error_allowed_values=err_alw, error_message=str(exc))
            _archive_hints()
            latest_hints = list(cur_err_hints) if cur_err_hints else [(err_code or type(exc).__name__, _format_layer2_retry_hint(exc))]
            last_err = exc
            if err_code != "PLAUSIBILITY_LLM_CLINICAL_CRITIC":
                contract_failures += 1
            attempt += 1
    raise RuntimeError(f"LAYER2_SCRIPT_FAILED:{profile['admission_id']}:{last_err}")


# ---------------------------------------------------------------------------
# Clean Adult Schedule Builder (No OB Delivery Doc Types)
# ---------------------------------------------------------------------------

def _merge_nonsurgical_events_v14(raw_events):
    by_key, order = {}, []
    for ev in raw_events:
        k = (int(ev["day"]), str(ev["doc_type_cn"]))
        cur = by_key.get(k)
        if cur is None:
            by_key[k] = dict(ev); order.append(k); continue
        if (str(ev.get("start_hm") or "") or "99:99") < (str(cur.get("start_hm") or "") or "99:99"):
            cur["start_hm"] = str(ev.get("start_hm") or "")
            if ev.get("stop_hm"):
                cur["stop_hm"] = str(ev.get("stop_hm") or "")
        elif not cur.get("stop_hm") and ev.get("stop_hm"):
            cur["stop_hm"] = str(ev.get("stop_hm") or "")
        act_new, act_old = str(ev.get("action") or "").strip(), str(cur.get("action") or "").strip()
        if act_new and act_new not in act_old:
            cur["action"] = f"{act_old}；{act_new}" if act_old else act_new
    return [by_key[k] for k in order]


def detect_nonsurgical_invasive_events(profile, script):
    """Detect independent non-surgical/bedside/endoscopic invasive procedures needing PROC note (adult med/surg)."""
    if not isinstance(profile, dict) or not isinstance(script, dict):
        return []
    los = max(1, int(profile.get("los") or 1))
    surg = (script.get("treatments") or {}).get("surgery") if profile.get("surgical") else None
    surg_do_day = int(surg["do_day"]) if (isinstance(surg, dict) and surg.get("do_day") is not None) else None
    surg_nm_clean = _clean_paren_ws(surg.get("name")) if isinstance(surg, dict) else ""
    raw_events = []
    for sa in (script.get("treatments") or {}).get("supportive_actions") or []:
        if not isinstance(sa, dict) or sa.get("start_day") is None:
            continue
        act = str(sa.get("action") or "").strip()
        act_core = _clean_paren_ws(act)
        if not act or _NON_EXECUTED_ACTION_SKIP_RE.search(act_core):
            continue
        exp_inv = sa.get("is_invasive_procedure")
        if exp_inv is False:
            continue
        if exp_inv is not True and ((_COMPANION_CARE_SKIP_RE.search(act_core) and not _INVASIVE_PROC_CORE_RE.search(act_core)) or not _INVASIVE_PROC_CORE_RE.search(act)):
            continue
        day_clamped = max(0, min(los - 1, int(sa["start_day"])))
        if surg_do_day is not None and (day_clamped == surg_do_day or (surg_nm_clean and surg_nm_clean in act_core)):
            continue
        raw_events.append({
            "event_kind": "invasive_procedure", "doc_type": "progress_note",
            "doc_type_cn": "介入诊疗及操作后观察记录" if _CARDIAC_VASC_PROC_RE.search(act) else "有创操作及操作后观察记录",
            "role": "DAILY", "day": day_clamped,
            "start_hm": str(sa.get("start_hm") or "") if _is_valid_hm(sa.get("start_hm")) else "",
            "stop_hm": str(sa.get("stop_hm") or "") if (sa.get("stop_day") is not None and int(sa["stop_day"]) == day_clamped and _is_valid_hm(sa.get("stop_hm"))) else "",
            "action": act,
        })
    events = _merge_nonsurgical_events_v14(raw_events)
    event_days, exam_fallbacks = {int(ev["day"]) for ev in events}, []
    for e in script.get("exams") or []:
        if not isinstance(e, dict) or e.get("pending_at_discharge") or e.get("result_day") is None or not (0 <= int(e["result_day"]) < los):
            continue
        res_d, ex_nm, ex_find = int(e["result_day"]), str(e.get("name") or "").strip(), str(e.get("finding") or "").strip()
        if not ex_nm or _THERAPEUTIC_EXAM_SKIP_RE.search(ex_nm):
            continue
        find_clean = _strip_negated_phrases(re.sub(r"[^。；;\n]*(?:既往|陈旧|外院|拟行)[^。；;\n]*", "", ex_find))
        proc_txt = ex_nm if _INVASIVE_PROC_CORE_RE.search(ex_nm) else (find_clean if _INVASIVE_PROC_CORE_RE.search(find_clean) else "")
        if not proc_txt:
            continue
        day_clamped = max(0, min(los - 1, int(e.get("order_day") if e.get("order_day") is not None else res_d)))
        if day_clamped in event_days or (surg_do_day is not None and day_clamped == surg_do_day):
            continue
        exam_fallbacks.append({
            "event_kind": "invasive_procedure", "doc_type": "progress_note",
            "doc_type_cn": "介入诊疗及操作后观察记录" if (_CARDIAC_VASC_PROC_RE.search(proc_txt) or "球囊扩张" in proc_txt) else "有创操作及操作后观察记录",
            "role": "DAILY", "day": day_clamped,
            "start_hm": str(e.get("order_hm") or "") if _is_valid_hm(e.get("order_hm")) else "",
            "stop_hm": str(e.get("result_hm") or "") if (res_d == day_clamped and _is_valid_hm(e.get("result_hm"))) else "",
            "action": ex_nm,
        })
    if exam_fallbacks:
        events.extend(_merge_nonsurgical_events_v14(exam_fallbacks))
        events.sort(key=lambda ev: (int(ev["day"]), str(ev.get("start_hm") or "99:99")))
    return events


def build_v14_schedule(profile, script, include_anes=True):
    """Build NHC-compliant adult inpatient schedule guaranteeing max progress-note gap <= 3 days."""
    los, surg, dp = int(profile["los"]), (script.get("treatments") or {}).get("surgery"), script["diagnosis_plan"]
    ex_map = {e["id"]: e for e in script["exams"]}
    specs = [{"doc_type": "hospital_record", "doc_type_cn": "入院记录", "role": "HR", "day": 0, "time": "09:30"}, {"doc_type": "progress_note", "doc_type_cn": "首次病程记录", "role": "FP", "day": 0, "time": "11:30"}]
    used_days, sup_days = {0, los}, []
    day_events = [(0, "16:00", "SUP", "progress_note", "主治医师查房记录")] if (surg and int(surg["do_day"]) == 1 and _ts(surg["plan_decide_day"], surg["plan_decide_hm"]) <= (0, "16:00")) else []
    if los >= 2 and (not surg or int(surg["do_day"]) != 1):
        sup_days.append(1)
    if surg and int(surg["do_day"]) + 1 < los and (int(surg["do_day"]) + 1) not in sup_days:
        sup_days.append(int(surg["do_day"]) + 1)
    elif not surg and dp.get("confirm_exam_id"):
        ce = ex_map.get(dp["confirm_exam_id"])
        if ce and not ce.get("pending_at_discharge") and 1 <= int(ce["result_day"]) < los and int(ce["result_day"]) not in sup_days:
            sup_days.append(int(ce["result_day"]))
    _sched_meds = ((script or {}).get("treatments") or {}).get("medications") or []

    def _pick_sup_hm(day_d):
        # Strictly inspects day_d morning events <= 11:00 only (never future days), preserving B1 non-interference.
        morning_hms = []
        for mm in _sched_meds:
            if not isinstance(mm, dict):
                continue
            for dk, hk in (("decide_day", "decide_hm"), ("start_day", "start_hm"), ("stop_day", "stop_hm")):
                if mm.get(dk) is not None and int(mm[dk]) == int(day_d) and _is_valid_hm(mm.get(hk)):
                    hm_cand = str(mm[hk]).strip()
                    if "09:00" < hm_cand <= "11:00":
                        morning_hms.append(hm_cand)
        if not surg and dp.get("confirm_exam_id"):
            ce_m = ex_map.get(dp["confirm_exam_id"])
            if ce_m and not ce_m.get("pending_at_discharge") and ce_m.get("result_day") is not None and int(ce_m["result_day"]) == int(day_d) and _is_valid_hm(ce_m.get("result_hm")):
                ce_hm = str(ce_m["result_hm"]).strip()
                if "09:00" < ce_hm <= "11:00":
                    morning_hms.append(ce_hm)
        return max(morning_hms) if morning_hms else "09:00"

    for d in sorted(set(sup_days)):
        if 1 <= d < los and (not surg or d != int(surg["do_day"])):
            day_events.append((d, _pick_sup_hm(d), "SUP", "progress_note", "主治医师查房记录" if d <= 1 else "主任医师查房记录"))
            used_days.add(d)

    if surg:
        sd, post_hm_eff = int(surg["do_day"]), str(surg["post_hm"])
        day_events.extend([(sd, surg["pre_hm"], "PRE", "progress_note", "术前小结"), (sd, surg["op_end_hm"], "OP", "operation_note", "手术记录")])
        if include_anes:
            op_m, po_m, wr_hm_s = _to_mins(0, surg["op_end_hm"]), _to_mins(0, post_hm_eff), str(surg.get("ward_return_hm") or "").strip()
            wr_m = _to_mins(0, wr_hm_s) if _is_valid_hm(wr_hm_s) else None
            if wr_m is not None and wr_m > op_m:
                anes_m = min(23 * 60 + 58, wr_m)
                if po_m < anes_m + 10:
                    po_eff_m = min(23 * 60 + 59, anes_m + 10)
                    post_hm_eff = f"{po_eff_m // 60:02d}:{po_eff_m % 60:02d}"
            elif po_m - op_m < 2:
                anes_m, po_eff_m = min(23 * 60 + 58, op_m + 15), min(23 * 60 + 59, max(min(23 * 60 + 58, op_m + 15) + 1, op_m + 30))
                post_hm_eff = f"{po_eff_m // 60:02d}:{po_eff_m % 60:02d}"
            else:
                pacu_exit_m = _parse_explicit_pacu_exit_mins_v10(surg)
                m_pacu = re.search(r"(?:PACU|复苏室|恢复室|麻醉恢复室|术后观察室)[^\d\n。；;]{0,40}?(\d{1,3})\s*(?:分钟|min)", str(surg.get("anesthesia_and_pacu_detail") or ""), re.I)
                target_m = pacu_exit_m if (pacu_exit_m is not None and pacu_exit_m > op_m) else ((op_m + int(m_pacu.group(1))) if m_pacu else None)
                if target_m is not None:
                    if op_m < target_m <= po_m:
                        anes_m = target_m
                    elif po_m < target_m <= 23 * 60 + 50:
                        anes_m, po_eff_m = target_m, min(23 * 60 + 59, target_m + 10)
                        post_hm_eff = f"{po_eff_m // 60:02d}:{po_eff_m % 60:02d}"
                    else:
                        anes_m = max(op_m + 1, po_m - 10) if (po_m - op_m >= 20) else _to_mins(0, _mid_hm(surg["op_end_hm"], post_hm_eff))
                else:
                    anes_m = max(op_m + 15, po_m - 10) if (po_m - op_m >= 25) else _to_mins(0, _mid_hm(surg["op_end_hm"], post_hm_eff))
            day_events.append((sd, f"{anes_m // 60:02d}:{anes_m % 60:02d}", "ANES", "anesthesia_record", "麻醉与术后复苏记录"))
        day_events.append((sd, post_hm_eff, "POST", "progress_note", "术后首次病程记录"))
        used_days.add(sd)

    occupied_ts = {(int(s["day"]), str(s["time"])) for s in specs} | {(int(ev[0]), str(ev[1])) for ev in day_events}
    for ev_ns in detect_nonsurgical_invasive_events(profile, script):
        ev_d = int(ev_ns["day"])
        base_m = min(23 * 60 + 55, _to_mins(0, ev_ns["stop_hm"]) + 15) if ev_ns["stop_hm"] else (min(23 * 60 + 55, _to_mins(0, ev_ns["start_hm"]) + 30) if ev_ns["start_hm"] else _to_mins(0, "16:00" if ev_d == 0 else "15:00"))
        cand_m = max(_to_mins(0, "12:00"), base_m) if ev_d == 0 else (max(_to_mins(0, "11:00"), base_m) if (ev_ns["start_hm"] or ev_ns["stop_hm"]) else _to_mins(0, "15:00"))
        while (ev_d, f"{cand_m // 60:02d}:{cand_m % 60:02d}") in occupied_ts and cand_m < 23 * 60 + 55:
            cand_m = min(23 * 60 + 55, cand_m + 15)
        ev_hm = f"{cand_m // 60:02d}:{cand_m % 60:02d}"
        occupied_ts.add((ev_d, ev_hm)); day_events.append((ev_d, ev_hm, "DAILY", ev_ns["doc_type"], ev_ns["doc_type_cn"], str(ev_ns.get("start_hm") or ""), str(ev_ns.get("action") or ""))); used_days.add(ev_d)

    _acute_med_days = {
        int(mm["decide_day"]) for mm in _sched_meds
        if isinstance(mm, dict) and not mm.get("discharge_med") and mm.get("stop_day") is not None
        and (int(mm["stop_day"]) - int(mm.get("start_day") or mm["decide_day"] or 0)) <= 2
        and mm.get("basis_type") in ("symptom_or_exam_trigger", "bedside_status")
        and mm.get("decide_day") is not None and 1 <= int(mm["decide_day"]) < los
    }

    def _pick_daily_hm(day_d):
        late_ms = []
        for mm in _sched_meds:
            if not isinstance(mm, dict):
                continue
            for dk, hk in (("decide_day", "decide_hm"), ("start_day", "start_hm")):
                if mm.get(dk) is not None and int(mm[dk]) == int(day_d) and _is_valid_hm(mm.get(hk)):
                    hm_m = _to_mins(0, str(mm[hk]))
                    if _to_mins(0, "14:30") < hm_m <= _to_mins(0, "21:30"):
                        late_ms.append(hm_m + 15)
        cand_m = min(_to_mins(0, "22:00"), max(late_ms)) if late_ms else _to_mins(0, "14:30")
        while (int(day_d), f"{cand_m // 60:02d}:{cand_m % 60:02d}") in occupied_ts and cand_m < 23 * 60 + 30:
            cand_m = min(23 * 60 + 30, cand_m + 15)
        hm_out = f"{cand_m // 60:02d}:{cand_m % 60:02d}"
        occupied_ts.add((int(day_d), hm_out))
        return hm_out

    while True:
        sd_sorted = sorted(used_days)
        worst_pair = max(((a, b) for a, b in zip(sd_sorted[:-1], sd_sorted[1:])), key=lambda p: p[1] - p[0], default=None)
        if not worst_pair or worst_pair[1] - worst_pair[0] <= 3:
            break
        mid = worst_pair[0] + (worst_pair[1] - worst_pair[0]) // 2
        acute_cands = [d for d in range(worst_pair[0] + 1, worst_pair[1]) if d in _acute_med_days and d not in used_days and 1 <= d < los]
        pick_mid = min(acute_cands, key=lambda d: abs(d - mid)) if acute_cands else mid
        if pick_mid in used_days or not (1 <= pick_mid < los):
            break
        day_events.append((pick_mid, _pick_daily_hm(pick_mid), "DAILY", "progress_note", "日常病程记录")); used_days.add(pick_mid)
    if los >= 4 and not any(ev[2] == "DAILY" for ev in day_events):
        if rem := [d for d in range(1, los) if d not in used_days]:
            rem_acute = [d for d in rem if d in _acute_med_days]
            pool_pick = rem_acute or rem
            pick_d = pool_pick[-1] if len(pool_pick) == 1 else pool_pick[len(pool_pick) // 2]
            day_events.append((pick_d, _pick_daily_hm(pick_d), "DAILY", "progress_note", "日常病程记录")); used_days.add(pick_d)

    day_events.sort(key=lambda x: (x[0], x[1], _ROLE_ORDER.get(x[2], 99), x[4]))
    for ev_it in day_events:
        d, hm, role, dt_en, dt_cn = ev_it[:5]
        sp_row = {"doc_type": dt_en, "doc_type_cn": dt_cn, "role": role, "day": d, "time": hm}
        if len(ev_it) > 5 and ev_it[5]:
            sp_row["proc_start_hm"] = ev_it[5]
        if len(ev_it) > 6 and ev_it[6]:
            sp_row["proc_target_action"] = ev_it[6]
        specs.append(sp_row)
    specs.append({"doc_type": "discharge_summary", "doc_type_cn": "出院记录", "role": "DS", "day": los, "time": "10:00"})
    for k, s in enumerate(specs):
        s["k"] = k
    return specs


# ---------------------------------------------------------------------------
# 6-Guard Domain-Agnostic Fail-Safe (inspect_doc_failsafe_v14)
# ---------------------------------------------------------------------------

def _check_surgical_intraday_boundaries_v14(spec, t, profile, script):
    """Shared surgical intra-day boundary check used by both fail-safe and audit_stay_v14."""
    fails, retry_hints, role, surg = [], [], str(spec.get("role") or ""), ((script or {}).get("treatments") or {}).get("surgery")
    if not isinstance(surg, dict):
        return fails, retry_hints
    if preop_snips := _find_preop_postop_leak_snippets(t, spec, script, profile):
        fails.append("preop_postop_leak")
        retry_hints.append(f"preop_postop_leak 违规：当前手术尚未实施，命中超前句段“{'、'.join(dict.fromkeys(preop_snips[:3]))}”")
    if role == "OP":
        for _, op_hint in _v10_proj.check_op_note_boundary_v10(t, surg):
            if "op_pacu_or_post_end_leak" not in fails:
                fails.append("op_pacu_or_post_end_leak"); retry_hints.append(op_hint)
    if role == "POST" and not (re.search(r"\d{2,3}\s*/\s*\d{2,3}", t) and re.search(r"(?:体温|T)[^\d\n]{0,4}\d{2}(?:\.\d+)?", t) and re.search(r"(?:脉搏|心率|P)[^\d\n]{0,4}\d{2,3}", t)):
        fails.append("post_missing_immediate_vitals"); retry_hints.append("post_missing_immediate_vitals 违规：术后首次病程记录必须写明返房即时生命体征（T/P/R/BP）")
    if role in ("ANES", "POST"):
        t_no_scar_p = _PAST_SCAR_RE.sub("", t)
        pod_scope_p = re.split(r"(?:术后处理措施|术后应当特别注意|出院医嘱)[:：]", t_no_scar_p)[0] if role == "POST" else t_no_scar_p
        for m_pod in _POSTOP_DAY_ASSERT_RE.finditer(pod_scope_p):
            if int(m_pod.group(1)) > 0 and not (_POSTOP_PLAN_PREFIX_RE.search(pod_scope_p[max(0, m_pod.start() - 16):m_pod.start()]) or _POSTOP_ORDER_SUFFIX_RE.search(pod_scope_p[m_pod.end():min(len(pod_scope_p), m_pod.end() + 14)])):
                fails.append("postop_day_number_mismatch"); retry_hints.append("postop_day_number_mismatch 违规：ANES/POST为手术当日(POD0)文书，次日及以后处置严禁写成已完成事实"); break
        doc_hm_str, do_d_i, ad_s_clk = str(spec.get("time") or ""), int(surg.get("do_day") or 0), str((profile or {}).get("admit_date") or "").strip()
        do_date_clk = _add_days_str(ad_s_clk, do_d_i) if ad_s_clk else ""
        if re.match(r"^\d{2}:\d{2}$", doc_hm_str):
            for m_clk in re.finditer(r"(?<!\d)((?:[01]\d|2[0-3]):[0-5]\d)(?!\d)", t_no_scar_p):
                clk_hm = m_clk.group(1)
                if clk_hm <= doc_hm_str:
                    continue
                clause_pfx = re.split(r"[。\n；;]", t_no_scar_p[:m_clk.start()])[-1]
                m_c_dt, m_r_dt = re.findall(r"20\d{2}-\d{2}-\d{2}", clause_pfx), re.findall(r"(?<!术后)第\s*(\d+)\s*[天日]", clause_pfx)
                if (do_date_clk and m_c_dt and m_c_dt[-1] != do_date_clk) or (m_r_dt and int(m_r_dt[-1]) != do_d_i):
                    continue
                if re.search(r"术后\s*第\s*[1-9]\d*\s*[天日]|(?:拟(?:于|在)?|计划(?:于|在)?|预计(?:于|在)?|安排(?:于|在)?|待|建议|明日|次日|确认[^\n。；;]{0,12}后)", clause_pfx) and not re.search(r"(?:已于|已恢复|已拔除|已完成|已安返)[^\n，,。；;]{0,8}$", clause_pfx):
                    continue
                fails.append("anes_or_post_future_clock"); retry_hints.append(f"anes_or_post_future_clock 违规：{role} 文书时刻为 {doc_hm_str}，不得将晚于该时刻的当日事件（{clk_hm}）写成已完成事实"); break
    return fails, retry_hints


def _check_ds_iv_or_premature_stop_v14(spec, t, script):
    """Shared check for DS hospital IV take-home orders and premature active-med stop claims."""
    fails, retry_hints, role, now_ts = [], [], str(spec.get("role") or ""), _ts(spec["day"], spec["time"])
    if role == "DS":
        if m_ord := re.search(r"出院医嘱[:：]([\s\S]+)$", t):
            for ord_ln in m_ord.group(1).splitlines():
                if _HOSP_INFUSION_TAKEHOME_RE.search(ord_ln) and not re.search(r"停(?:用)?(?:静滴|静脉)|改(?:为|用)口服", ord_ln):
                    fails.append("ds_iv_takehome"); retry_hints.append(f"ds_iv_takehome 违规（命中「{ord_ln.strip()[:48]}」）：出院医嘱严禁开具静脉滴注/输液/泵入医嘱"); break
                if any(c in ord_ln for c in _STRICT_CHEMO_CLASS_TOKENS) and re.search(r"\d", ord_ln) and not re.search(r"停|随访|返院|门诊评估", ord_ln):
                    fails.append("ds_iv_takehome"); retry_hints.append(f"ds_iv_takehome 违规（命中「{ord_ln.strip()[:48]}」）：出院医嘱严禁带入具体剂量频次的注射/化疗方案"); break
        return fails, retry_hints

    meds_ps = ((script or {}).get("treatments") or {}).get("medications") or []
    _prem_done = re.compile(r"(?:已(?:于[^\n，,。；;]{0,16})?(?:按计划|如期)?停[用药止]|(?:昨日|前一日|今日|今晨|此前|目前)(?:已)?(?:按计划|如期)?停[用药止]|(?<!拟)(?<!待)(?<!可)(?<!再)按计划停[用药止])")
    _prem_prosp = re.compile(r"拟|(?<!按)计划|待|若|如|未停|评估[^\n，,。；;]{0,8}停|考虑[^\n，,。；;]{0,8}停|决定[^\n，,。；;]{0,8}停|再停|后停|时停")
    _pos_clauses = re.split(r"[，,。；;\n]+", _strip_negated_phrases(t))
    for m_ps in meds_ps:
        if not isinstance(m_ps, dict) or m_ps.get("stop_day") is None:
            continue
        if not (_ts(int(m_ps.get("start_day") or 0), str(m_ps.get("start_hm") or "00:00")) <= now_ts < _ts(int(m_ps["stop_day"]), str(m_ps.get("stop_hm") or "23:59"))):
            continue
        if any(_ts(int(hw["start_day"]), str(hw.get("hold_hm") or hw.get("start_hm") or "00:00")) <= now_ts < _ts(int(hw["resume_day"] if hw.get("resume_day") is not None else int(hw["end_day"]) + 1), str(hw.get("resume_hm") or "00:00")) for hw in _norm_hold_windows(m_ps.get("hold_windows"))):
            continue
        mb_ps = _clean_paren_ws(m_ps.get("name") or "")
        if len(mb_ps) < 2 or any(m2 is not m_ps and isinstance(m2, dict) and m2.get("stop_day") is not None and _clean_paren_ws(m2.get("name") or "") == mb_ps and _ts(int(m2["stop_day"]), str(m2.get("stop_hm") or "23:59")) <= now_ts for m2 in meds_ps):
            continue
        if any(mb_ps in cl and _prem_done.search(cl) and not _prem_prosp.search(cl) for cl in _pos_clauses):
            fails.append("premature_med_stop_claim"); retry_hints.append(f"premature_med_stop_claim 违规：「{m_ps.get('name')}」截至第{spec['day']}天 {spec['time']} 仍在用，严禁提前写为已停用"); break
    return fails, retry_hints


def _has_patient_sex_pronoun_mismatch(text, sex):
    """Detect wrong-sex patient references (e.g. '老年男性' in a female chart), ignoring family/epidemiological text."""
    sx = str(sex or "").strip()
    if sx not in ("男", "女"):
        return False
    cleaned = re.sub(r"(?:个人史与家族史|家族史)\s*[:：][^\n]*", "", str(text or ""))
    pat = _MALE_PATIENT_REF_RE if sx == "女" else _FEMALE_PATIENT_REF_RE
    for cl in re.split(r"[。；;\n，,]+", cleaned):
        cs = cl.strip()
        if not cs or _REL_FAMILY_SEX_EXEMPT_RE.search(cs):
            continue
        if pat.search(cs):
            return True
    return False


def inspect_doc_failsafe_v14(spec, text, profile, script):
    """Minimal 6-guard domain-agnostic fail-safe for cond_M_medcourse."""
    fails, retry_hints, t, role = [], [], str(text or "").strip(), str(spec.get("role") or "")
    surg, exams = ((script or {}).get("treatments") or {}).get("surgery"), (script or {}).get("exams") or []
    # 1. empty_or_truncated (length, mid-sentence cutoff, and HR/DS required sections independent of finish reason)
    if len(t) < 60:
        fails.append("empty_doc_output"); retry_hints.append("empty_doc_output 违规：文书正文过短（<60字）或为空，请完整输出病历正文")
    else:
        _last_ln = t.splitlines()[-1].strip() if t.splitlines() else t
        _term_ok = ("。", "！", "？", ".", "!", "?", ")", "）", "】", "」", "』", "%")
        _dangling_tail = ("于", "在", "对", "向", "从", "由", "将", "把", "被", "给", "和", "及", "与", "并", "或", "而", "但", "且", "为", "示", "代", "出院后", "入院后", "术后")
        if t[-1] in ("，", ",", "、", "：", ":", "；", ";", "（", "(", "[", "【") or any(t.endswith(dw) for dw in _dangling_tail) or (len(_last_ln) >= 24 and t[-1] not in _term_ok):
            fails.append("mid_sentence_truncation"); retry_hints.append("mid_sentence_truncation 违规：文书末尾出现句中截断或悬空连接词，请补全完整句段与结尾标点")
        if role == "HR" and len(t) >= 120:
            miss_hr = [sec for sec in ("主诉", "现病史", "既往史", "体格检查", "入院诊断") if sec not in t]
            if miss_hr:
                fails.append("hr_missing_required_sections"); retry_hints.append(f"hr_missing_required_sections 违规：入院记录缺少必需段落（{'、'.join(miss_hr)}），请完整输出全部结构段落")
        if role == "DS" and len(t) >= 120:
            miss_ds = [sec for sec in ("入院情况", "入院诊断", "诊疗经过", "出院诊断", "出院情况", "出院医嘱") if sec not in t]
            dc_med_miss = []
            if not miss_ds:
                idx_ord = t.rfind("出院医嘱")
                ord_sec = t[idx_ord:] if idx_ord >= 0 else ""
                ord_norm = re.sub(r"\s+", "", ord_sec).replace("维生素D3", "D3")
                for dm in ((script or {}).get("treatments") or {}).get("medications") or []:
                    if not isinstance(dm, dict) or not dm.get("discharge_med"):
                        continue
                    cands = []
                    for raw_nm in (dm.get("name"), dm.get("generic_name")):
                        rn = _clean_paren_ws(raw_nm)
                        if len(rn) < 2:
                            continue
                        st_m = re.sub(r"(?:缓释|控释|肠溶|分散|泡腾|咀嚼|口腔崩解)?(?:片|胶囊|注射液|混悬液|颗粒|散|口服液|软胶囊|滴眼液|气雾剂|喷雾剂|粉针剂|钠|钾|钙|镁|盐酸|硫酸|琥珀酸|苯磺酸|马来酸|富马酸|酒石酸)+$", "", rn)
                        for tok_c in (rn, rn.replace("维生素D3", "D3"), st_m, st_m.replace("维生素D3", "D3")):
                            if len(tok_c) >= 2 and tok_c not in cands:
                                cands.append(tok_c)
                    if cands and not any(c in ord_norm for c in cands):
                        dc_med_miss.append(str(dm.get("name") or dm.get("generic_name") or cands[0]))
            if miss_ds or dc_med_miss:
                fails.append("ds_truncated_or_missing_sections"); retry_hints.append(f"ds_truncated_or_missing_sections 违规：出院记录缺段({miss_ds})或出院医嘱漏列带药({dc_med_miss})，请完整输出全部出院带药与随访医嘱")
    # 2. format_or_cot_leak
    if "\u00b7" in t or "**" in t or "##" in t:
        fails.append("markdown_or_middot"); retry_hints.append("markdown_or_middot 违规：严禁输出 **、## 或中心圆点符号")
    if _PLACEHOLDER_TOKEN_RE.search(t) or _UNFILLED_META_NOTE_RE.search(t):
        fails.append("placeholder_token"); retry_hints.append("placeholder_token 违规：严禁输出方括号或下划线占位符")
    if re.search(r"(?:^|\n)\s*[1-9][、\.]\s*无(?:\s|$)", t):
        fails.append("empty_dx_placeholder"); retry_hints.append("empty_dx_placeholder 违规：诊断列表严禁出现“1、无”等空占位项")
    _check_meta_talk_fail(t, fails, retry_hints)
    # 3. sex_or_nonsurg_boundary
    pos_txt, sex = _strip_negated_phrases(t), str((profile or {}).get("sex") or "")
    if (sex == "男" and any(w in pos_txt for w in _FEMALE_ONLY_DX_WORDS)) or (sex == "女" and any(w in pos_txt for w in _MALE_ONLY_DX_WORDS)):
        fails.append("sex_anatomy_leak"); retry_hints.append("sex_anatomy_leak 违规：患者性别与解剖/诊断词矛盾")
    if _has_patient_sex_pronoun_mismatch(t, sex):
        fails.append("sex_pronoun_mismatch"); retry_hints.append(f"sex_pronoun_mismatch 违规：患者性别为「{sex}」，严禁在抬头、病例特点或病程中误写为异性称谓")
    has_drain_fs = _has_prior_bedside_drain(script, _ts(spec["day"], spec["time"]))
    nonsurg_re = _NONSURG_CUR_POSTOP_NO_DRAIN_RE if has_drain_fs else _NONSURG_CUR_POSTOP_RE
    t_nonsurg_chk = _strip_negated_phrases(_PAST_SCAR_RE.sub("", t))
    if has_drain_fs:
        t_nonsurg_chk = _PRIOR_BEDSIDE_POSTOP_RE.sub("", t_nonsurg_chk)
    if not (profile or {}).get("surgical") and nonsurg_re.search(t_nonsurg_chk):
        fails.append("nonsurg_postop_word"); retry_hints.append("nonsurg_postop_word 违规：非手术病例严禁出现当前术后天数、切口、引流管或拆线表述")
    if isinstance(surg, dict) and not surg.get("has_drain") and _has_positive_drain_mention(t):
        fails.append("phantom_drain_mention"); retry_hints.append("phantom_drain_mention 违规：剧本 has_drain=false，严禁虚构留置体表或术区引流管")
    # 4. surgical_intraday_boundary & ANES IV rate physics
    s_fails, s_hints = _check_surgical_intraday_boundaries_v14(spec, t, profile, script)
    fails.extend(s_fails); retry_hints.extend(s_hints)
    if role == "ANES":
        try:
            _check_text_iv_rate_physics(t, weight_kg=((script or {}).get("weight_kg") or (profile or {}).get("synthetic_weight_kg")), label="ANES")
        except ValueError as exc_iv:
            fails.append("anes_iv_rate_math_mismatch")
            retry_hints.append(f"anes_iv_rate_math_mismatch 违规（{exc_iv}）：持续泵注药物配液浓度与 mL/h 泵速必须与算术账本物理乘积一致")
    # 5. explicit_unreported_exam_leak (non-DS notes)
    if role != "DS":
        img_leaks = _find_future_imaging_alias_leaks(spec, t, script)
        struct_hits, struct_snips = _structured_future_exam_details(spec, t, script, profile=profile)
        exp_leaks = _find_explicit_unreported_exam_result_leaks(t, spec["day"], spec["time"], exams, profile=profile, role=role, surg=surg)
        if img_leaks:
            fails.append("future_structured_exam_leak"); retry_hints.append(f"future_structured_exam_leak 违规：句段“{img_leaks[0][1]}”提前泄露尚未回报影像检查结果")
        elif struct_hits:
            fails.append("future_structured_exam_leak"); retry_hints.append(f"future_structured_exam_leak 违规：句段“{(struct_snips[0] if struct_snips else struct_hits[0])}”提前泄露未回报检查结果（{struct_hits[0]}）")
        elif exp_leaks:
            fails.append("future_structured_exam_leak"); retry_hints.append(f"future_structured_exam_leak 违规：句段“{exp_leaks[0][2]}”提前泄露未回报检查（{exp_leaks[0][0]}:{exp_leaks[0][1]}）结果")
        if role in ("HR", "FP"):
            now_img_ts = _ts(int(spec["day"]), str(spec["time"] or "00:00"))
            has_unrep_img = any(
                isinstance(fe, dict) and fe.get("kind") == "影像"
                and (bool(fe.get("pending_at_discharge")) or fe.get("result_day") is None or _ts(int(fe["result_day"]), str(fe.get("result_hm") or "23:59")) > now_img_ts)
                for fe in exams
            )
            if has_unrep_img:
                dp_i = (script or {}).get("diagnosis_plan") or {}
                prior_blob_l = f"{dp_i.get('admit_dx_name') or ''} {dp_i.get('prior_evidence_source') or ''} {(script or {}).get('hpi') or ''}".lower()
                t_low = t.lower()
                for sub_tok in ("garden", "arco", "ficat", "kellgren", "schatzker", "neer"):
                    hit_sub = bool(re.search(r"neer\s*(?:分型|分类|[ⅠⅡⅢⅣI1-4])", t_low, re.I)) if sub_tok == "neer" else (sub_tok in t_low)
                    if hit_sub and sub_tok not in prior_blob_l:
                        fails.append("future_imaging_subtype_leak"); retry_hints.append(f"future_imaging_subtype_leak 违规：住院影像尚未回报前严禁提前写出影像分型（{sub_tok}）")
                        break
    # 6. ds_iv_or_premature_stop & stale pending pathology
    m_fails, m_hints = _check_ds_iv_or_premature_stop_v14(spec, t, script)
    fails.extend(m_fails); retry_hints.extend(m_hints)
    if role == "DS" and exams:
        ds_cutoff = _ts(spec["day"], spec["time"])
        path_exams = [e for e in exams if isinstance(e, dict) and (e.get("kind") == "病理" or "病理" in str(e.get("name") or ""))]
        if path_exams:
            has_rep_path = any((not e.get("pending_at_discharge")) and e.get("result_day") is not None and _ts(int(e["result_day"]), e.get("result_hm") or "23:59") <= ds_cutoff for e in path_exams)
            has_pend_path = any(bool(e.get("pending_at_discharge")) or e.get("result_day") is None or _ts(int(e["result_day"]), e.get("result_hm") or "23:59") > ds_cutoff for e in path_exams)
            if has_rep_path and (not has_pend_path) and re.search(r"待病理(?:结果)?回报|病理(?:结果)?(?:尚)?待回报|等待病理(?:结果|回报)|门诊追踪病理结果", t):
                fails.append("ds_stale_pending_claim"); retry_hints.append("ds_stale_pending_claim 违规：住院期间病理结果已客观回报，出院记录与出院医嘱严禁继续写入「待病理回报/等待病理结果」")
    if role == "DS":
        dp_fs = (script or {}).get("diagnosis_plan") or {}
        dc_dx_fs = str(dp_fs.get("discharge_dx_full") or "").strip()
        pr_dx_fs = str(dp_fs.get("primary_dx_full") or "").strip()
        if dc_dx_fs and dc_dx_fs != pr_dx_fs:
            m_dc_sec = re.search(r"出院诊断[：:]\s*([\s\S]*?)(?:\n\s*出院情况[：:]|\Z)", t)
            dc_sec_txt = m_dc_sec.group(1) if m_dc_sec else ""
            dc_paren = re.findall(r"[（(]([^）)]+)[）)]", dc_dx_fs)
            if dc_sec_txt and dc_paren:
                tail_tok = re.sub(r"\s+", "", dc_paren[-1])
                if tail_tok and tail_tok not in re.sub(r"\s+", "", dc_sec_txt) and ("考虑" in dc_sec_txt and "考虑" not in dc_dx_fs):
                    fails.append("ds_final_dx_mismatch"); retry_hints.append(f"ds_final_dx_mismatch 违规：出院诊断须同步更新为剧本明确终诊「{dc_dx_fs}」，严禁仍沿用入院/术前考虑表述")
    return fails, {"retry_hints": retry_hints}


# ---------------------------------------------------------------------------
# Layer 3 Multi-Arm Compiler (Unmasked / Prefix-Only / MedCourse)
# ---------------------------------------------------------------------------

def _fit_multiturn_messages_to_ctx(conv_messages, cur_user_msg, eff_doc_ctx, ctx_margin, min_gen_tok=700, rolling_memory_txt=""):
    full_msgs = list(conv_messages) + [{"role": "user", "content": cur_user_msg}]
    est_tok = int(sum(len(m.get("content") or "") for m in full_msgs) * 0.65) + 160
    if eff_doc_ctx - est_tok - ctx_margin >= min_gen_tok:
        return full_msgs, est_tok, False
    mem_block = f"【已核验早期病历汇总（中段对话已裁剪）】\n{str(rolling_memory_txt).strip()}" if str(rolling_memory_txt or "").strip() else ""
    if conv_messages and conv_messages[0].get("role") == "system":
        base_sys = str(conv_messages[0].get("content") or "")
        sys_msg, turn_start = [{**conv_messages[0], "content": f"{base_sys}\n\n{mem_block}" if mem_block else base_sys}], 1
    else:
        sys_msg, turn_start = ([{"role": "system", "content": mem_block}] if mem_block else []), 0
    turns = [(conv_messages[i], conv_messages[i + 1]) for i in range(turn_start, len(conv_messages) - 1, 2)]
    while len(turns) > 1:
        turns.pop(1)
        cand_msgs = list(sys_msg) + [m for u_m, a_m in turns for m in (u_m, a_m)] + [{"role": "user", "content": cur_user_msg}]
        est_tok = int(sum(len(m.get("content") or "") for m in cand_msgs) * 0.65) + 160
        if eff_doc_ctx - est_tok - ctx_margin >= min_gen_tok:
            return cand_msgs, est_tok, True
    cand_msgs = list(sys_msg) + ([turns[0][0], turns[0][1]] if turns else []) + [{"role": "user", "content": cur_user_msg}]
    est_tok = int(sum(len(m.get("content") or "") for m in cand_msgs) * 0.65) + 160
    if eff_doc_ctx - est_tok - ctx_margin < min_gen_tok:
        raise ValueError(f"LAYER3_CONTEXT_BUDGET_EXHAUSTED:est={est_tok},ctx={eff_doc_ctx}")
    return cand_msgs, est_tok, True


def _compile_verified_memory_v14(profile, script, prior_specs):
    ad = str((profile or {}).get("admit_date") or "")
    out = []
    for sp in (prior_specs or ()):
        d_s = _add_days_str(ad, int(sp["day"])) if ad else f"第{sp['day']}天"
        out.append(f"- {d_s} {sp['time']} {sp['doc_type_cn']}（第{sp['day']}天）")
    return out


def _sanitize_causal_basis_text(txt, spec, script, profile, visibility_mode="causal", fallback="依据既往病史与入院临床表现"):
    """Strip future-exam clauses and future timeline assertions before DS under strict Non-Interference."""
    s = str(txt or "").strip()
    if visibility_mode != "causal" or (spec and spec.get("role") == "DS") or not s:
        return s
    now = _ts(spec["day"], spec["time"])
    exams = [e for e in ((script or {}).get("exams") or []) if isinstance(e, dict)]
    pre_prior_txt = _v10_proj._pre_admission_prior_text(script)
    # Strict Non-Interference: ONLY inspect already-reported exams and ALREADY-ORDERED pending exams!
    vis_ordered_exams = [
        e for e in exams
        if _v10_proj._exam_ordered_at(e, now) or _v10_proj._exam_reported_at(e, now)
    ]
    vis_names = {
        tok
        for e in vis_ordered_exams
        if _v10_proj._exam_reported_at(e, now)
        for tok in _v10_proj._expand_exam_match_tokens(e)
    }
    ordered_unrep_names = []
    for e in vis_ordered_exams:
        if not _v10_proj._exam_reported_at(e, now):
            for tok in _v10_proj._expand_exam_match_tokens(e):
                if len(tok) >= 2 and tok not in vis_names and tok not in pre_prior_txt and tok not in _v10_proj._GENERIC_EXAM_WORDS:
                    if tok not in ordered_unrep_names:
                        ordered_unrep_names.append(tok)
    cur_day = int(spec["day"])
    ad_s = str((profile or {}).get("admit_date") or "")
    cur_date = _add_days_str(ad_s, cur_day) if ad_s else ""
    surg = ((script or {}).get("treatments") or {}).get("surgery")
    surg_done = bool(
        isinstance(surg, dict) and surg.get("do_day") is not None and _is_valid_hm(surg.get("op_end_hm"))
        and now >= _ts(int(surg["do_day"]), str(surg["op_end_hm"]).strip())
    )
    pel = (cur_day - int(surg["do_day"])) if (isinstance(surg, dict) and surg.get("do_day") is not None and cur_day >= int(surg["do_day"])) else None
    dp_sc = (script or {}).get("diagnosis_plan") or {}
    ex_map_sc = {str(e.get("id") or ""): e for e in vis_ordered_exams if e.get("id")}
    unrep_inpt_dx_names = []
    for sdx in (dp_sc.get("secondary_diagnoses") or []):
        if not isinstance(sdx, dict):
            continue
        src = sdx.get("source") or ("admit_finding" if sdx.get("at_admission") is True else "inpatient_new")
        if src != "inpatient_new":
            continue
        se = ex_map_sc.get(str(sdx.get("exam_id") or ""))
        sname = re.sub(r"（[^）]*）|\([^\)]*\)", "", str(sdx.get("name") or "")).strip()
        if len(sname) >= 2 and se and not _v10_proj._exam_reported_at(se, now):
            unrep_inpt_dx_names.append(sname)
    ordered_only_script = {
        **(script or {}),
        "exams": vis_ordered_exams,
    }
    vis_rep_exams = [e for e in vis_ordered_exams if _v10_proj._exam_reported_at(e, now)]
    vis_ds_rows = [
        d for d in ((script or {}).get("daily_states") or [])
        if isinstance(d, dict) and d.get("day") is not None and _is_valid_hm(d.get("obs_hm"))
        and _ts(int(d["day"]), str(d["obs_hm"]).strip()) <= now
    ]
    vis_fact_blob = " ".join(
        [
            pre_prior_txt,
            str((script or {}).get("hpi") or ""),
            str((script or {}).get("past_history") or ""),
            str((script or {}).get("general_pe") or ""),
            str((script or {}).get("specialty_pe") or ""),
            json.dumps((script or {}).get("admission_snapshot") or {}, ensure_ascii=False),
        ]
        + [str(e.get("finding") or "") for e in vis_rep_exams]
        + [json.dumps(d, ensure_ascii=False) for d in vis_ds_rows]
    )
    vis_nums = set(re.findall(r"\d+(?:\.\d+)?", vis_fact_blob))
    _NON_LAB_UNITS = {
        "mg", "g", "ug", "μg", "iu", "u", "片", "粒", "支", "袋", "瓶", "滴",
        "次", "天", "日", "周", "月", "年", "岁", "kg", "cm", "mm", "ml", "l",
        "小时", "分钟", "分", "秒", "%",
    }
    kept = []
    for cl in re.split(r"[，,；;。]", s):
        c = cl.strip()
        if not c:
            continue
        if ordered_unrep_names and any(fn in c for fn in ordered_unrep_names):
            continue
        if unrep_inpt_dx_names and any(dn in c for dn in unrep_inpt_dx_names):
            if not re.search(r"拟|计划|预计|警惕|怀疑|排查|鉴别|预防|防范|监测|待除外", c):
                continue
        hits, _ = _structured_future_exam_details(spec, c, ordered_only_script, profile=profile)
        if hits:
            continue
        if re.search(r"复查|补.{0,8}后|纠正|恢复正常|回报|降至|升至|较前|术后|出院前", c):
            c_pairs = _extract_exam_num_unit_pairs(c)
            if any(
                num_s not in vis_nums and str(u_s or "").strip().lower() not in _NON_LAB_UNITS
                for num_s, u_s in c_pairs
            ):
                continue
        if not re.search(r"拟|计划|预计", c):
            if cur_date and any(d_iso > cur_date for d_iso in re.findall(r"20\d{2}-\d{2}-\d{2}", c)):
                continue
            if any(int(m_hd.group(1)) > cur_day for m_hd in re.finditer(r"(?:住院|入院)\s*第?\s*(\d+)\s*[天日]", c)):
                continue
            if surg is not None:
                if not surg_done and re.search(r"术后\s*第?\s*\d+\s*[天日]|术后(?:疼痛缓解|感染源已控制|体温正常)", c):
                    continue
                if pel is not None and any(int(m_pd.group(1)) > pel for m_pd in re.finditer(r"术后\s*第?\s*(\d+)\s*[天日]", c)):
                    continue
        kept.append(c)
    return "，".join(kept) if kept else fallback


def _inspect_doc_structural_failsafe_v14(spec, text):
    """Minimal zero-false-positive structural & section completeness guard for Layer-3 retries."""
    t = str(text or "").strip()
    if len(t) < 60:
        return ["empty_doc_output"], {"retry_hints": ["文书正文过短或为空，请输出完整临床文书正文"]}
    if str((spec or {}).get("role") or "") == "DS":
        miss = [sec for sec in ("入院情况", "入院诊断", "诊疗经过", "出院诊断", "出院情况", "出院医嘱") if sec not in t]
        if miss:
            return ["ds_truncated_or_missing_sections"], {"retry_hints": [f"出院记录缺少必选小节({miss})，请完整输出全部出院记录小节与出院医嘱"]}
    return [], {"retry_hints": []}


def _compile_layer3_stay_v14(
    client, profile, script, seed, specs=None, rep=0, max_doc_tries=4,
    apply_failsafe=True, visibility_mode="causal", arm="cond_M_medcourse",
    aid_suffix=None, call_recorder=None, failsafe_mode="structural",
):
    """Unified Layer-3 multi-turn stay compiler for unmasked, prefix-only, timestamp-prefix, compile-only, and medcourse."""
    specs = specs if specs is not None else build_v14_schedule(profile, script)
    aid_tag = aid_suffix or (
        "M" if arm == "cond_M_medcourse" else (
            "C" if arm == "cond_C_compile_only" else (
                "T" if visibility_mode == "timestamp_prefix" else ("P" if visibility_mode == "prefix_only" else "A")
            )
        )
    ) + f"-R{int(rep)}"
    aid = f"{profile['admission_id']}-{aid_tag}"
    prof_id = str(profile.get("profile_id") or profile.get("admission_id") or f"idx_{profile['idx']}")
    _ROLE_MAX_TOK = {"DS": 2800, "HR": 2200, "OP": 2200, "FP": 2200, "SUP": 1800, "PRE": 1600, "ANES": 1600, "POST": 1600, "DAILY": 1400}
    final_docs, attempts_by_doc, first_try_fails_by_doc, residual_fails_by_doc, chosen_finish = [], {}, {}, {}, {}
    conv_messages, committed_specs = [{"role": "system", "content": _v10_prompts.SYSTEM_WRITER_V10}], []

    def _rec(spec, doc_key, attempt_i, s_val, status, **kw):
        if call_recorder is not None:
            call_recorder({"arm": arm, "admission_id": aid, "profile_id": prof_id, "pair_idx": int(profile["idx"]), "rep": int(rep), "doc_k": int(spec["k"]), "doc_key": doc_key, "role": spec["role"], "attempt": attempt_i, "seed": s_val, "status": status, **kw})

    for idx_k, spec in enumerate(specs):
        doc_key, prior = f"k{int(spec['k'])}_{spec['role']}", (list(committed_specs) if apply_failsafe else specs[:idx_k])
        prev_spec = prior[-1] if prior else None
        if visibility_mode in ("prefix_only", "timestamp_prefix"):
            vis = (
                _v10_proj.project_v14_timestamp_prefix_context(profile, script, spec)
                if visibility_mode == "timestamp_prefix"
                else _v10_proj.project_v14_prefix_only_context(profile, script, spec)
            )
            if vis.get("daily_state") is None:
                err_m = f"BLOCKED_MISSING_FACTS:{doc_key}:missing_daily_state"
                _rec(spec, doc_key, 0, 0, "blocked_missing_facts", error=err_m)
                raise StayGenerationError(err_m, partial_state={"admission_id": aid, "profile_id": prof_id, "arm": arm, "pair_idx": int(profile["idx"]), "rep": int(rep), "visibility_mode": visibility_mode, "failed_at_doc_k": int(spec["k"]), "failed_at_doc_key": doc_key, "failed_at_role": spec["role"]})
            prompt_fn = (
                _v10_prompts.build_timestamp_prefix_turn_prompt
                if visibility_mode == "timestamp_prefix"
                else _v10_prompts.build_prefix_only_turn_prompt
            )
            rolling_mem_txt, base_turn_prompt = "", prompt_fn(profile, script, spec, vis, "", prev_spec=prev_spec, is_first_turn=(idx_k == 0))
        else:
            vis = _v10_proj.project_v14_context(
                profile, script, spec, visibility_mode=visibility_mode, prior_specs=prior,
                sanitize_fn=_sanitize_causal_basis_text,
            )
            ok_facts, missing_reasons = _v10_proj.precheck_role_required_facts_v10(profile, script, spec, vis)
            if not ok_facts:
                err_m = f"BLOCKED_MISSING_FACTS:{doc_key}:{';'.join(missing_reasons)}"
                _rec(spec, doc_key, 0, 0, "blocked_missing_facts", error=err_m)
                raise StayGenerationError(err_m, partial_state={"admission_id": aid, "profile_id": prof_id, "arm": arm, "pair_idx": int(profile["idx"]), "rep": int(rep), "visibility_mode": visibility_mode, "failed_at_doc_k": int(spec["k"]), "failed_at_doc_key": doc_key, "failed_at_role": spec["role"], "total_planned_docs": len(specs), "completed_doc_count": len(final_docs)})
            rolling_mem_txt = "\n".join(_compile_verified_memory_v14(profile, script, prior))
            base_turn_prompt = _v10_prompts.build_v10_turn_prompt(profile, script, spec, vis, "", prev_spec=prev_spec, is_first_turn=(idx_k == 0))

        chosen, last_fails, last_hints = None, [], []
        eff_tries, base_max_tok = (int(max_doc_tries) if apply_failsafe else 1), _ROLE_MAX_TOK.get(spec["role"], 1600)
        for attempt in range(eff_tries):
            s_val = (int(seed) + int(profile["idx"]) * 313 + int(rep) * 1009 + int(spec["k"]) * 37 + attempt * 7919) % (2 ** 31)
            msg_prompt = base_turn_prompt if not last_fails else f"{base_turn_prompt}\n\n【上轮被底线兜底退回的原因】{', '.join(last_fails)}{('；' + '；'.join(last_hints)) if last_hints else ''}。请严格修复这些问题并重写完整文书。"
            eff_doc_ctx, req_tok, ctx_margin = (32768 if _is_v07_client(client) else MAX_MODEL_LEN), min(3600, base_max_tok + attempt * 250), (0 if _is_v07_client(client) else 64)
            if _is_v07_client(client):
                try:
                    attempt_msgs, est_tok, _ = _fit_multiturn_messages_to_ctx(conv_messages, msg_prompt, 20000, ctx_margin, max(1200, base_max_tok), rolling_mem_txt)
                except ValueError:
                    attempt_msgs, est_tok, _ = _fit_multiturn_messages_to_ctx(conv_messages, msg_prompt, eff_doc_ctx, ctx_margin, max(1200, min(req_tok, 2400)), rolling_mem_txt)
            else:
                attempt_msgs, est_tok, _ = _fit_multiturn_messages_to_ctx(conv_messages, msg_prompt, eff_doc_ctx, ctx_margin, 400, rolling_mem_txt)
            if eff_doc_ctx - est_tok - ctx_margin < 400:
                raise StayGenerationError(f"LAYER3_CONTEXT_BUDGET_EXHAUSTED:{doc_key}:est={est_tok},ctx={eff_doc_ctx}")
            doc_sampling = _make_sampling(client, 0.30 if attempt <= 1 else (0.45 if attempt == 2 else 0.55), 0.90)
            try:
                resp = client.generate(messages=attempt_msgs, max_tokens=min(req_tok, eff_doc_ctx - est_tok - ctx_margin), sampling=doc_sampling, seed=s_val)
            except Exception as exc:  # noqa: BLE001
                _rec(spec, doc_key, attempt, s_val, "error", error=str(exc))
                raise StayGenerationError(str(exc), partial_state={"admission_id": aid, "arm": arm, "failed_at_doc_key": doc_key}) from exc
            cand, doc_finish = _normalize_doc_dates_v10(_clean_writer_output(resp["text"]), profile), str(resp.get("finish") or "").lower()
            if apply_failsafe:
                if failsafe_mode == "structural":
                    fails, doc_diag = _inspect_doc_structural_failsafe_v14(spec, cand)
                elif failsafe_mode == "legacy_6guard":
                    fails, doc_diag = inspect_doc_failsafe_v14(spec, cand, profile, script)
                else:
                    raise ValueError(f"UNKNOWN_FAILSAFE_MODE:{failsafe_mode}")
            else:
                fails = ["empty_doc_output"] if len(cand.strip()) < 60 else []
                doc_diag = {"retry_hints": ["文书正文过短或为空"]} if fails else {}
            if doc_finish == "length":
                fails.append("doc_truncated_length"); doc_diag.setdefault("retry_hints", []).append("doc_truncated_length 违规：上轮文书因输出超出长度上限被截断，请精简铺陈并完整收尾")
            attempts_by_doc[doc_key] = attempt + 1
            if attempt == 0 and fails:
                first_try_fails_by_doc[doc_key] = list(fails)
            _rec(spec, doc_key, attempt, s_val, "ok", sampling=dict(doc_sampling), finish=resp.get("finish"), fails=list(fails), text=cand or "", char_len=len(cand or ""))
            chosen, chosen_finish[doc_key], last_fails, last_hints = cand, doc_finish, list(fails), list(doc_diag.get("retry_hints") or [])
            if not fails:
                break
        if last_fails:
            residual_fails_by_doc[doc_key] = list(last_fails)
        if (not apply_failsafe) or (not last_fails) or (spec["role"] in ("HR", "FP") and bool(str(chosen or "").strip())):
            conv_messages.extend([{"role": "user", "content": base_turn_prompt}, {"role": "assistant", "content": chosen or ""}])
            committed_specs.append(spec)
        final_docs.append({"doc_type": spec["doc_type"], "day_offset": int(spec["day"]), "time": spec["time"], "text": chosen or "", "doc_type_cn": spec["doc_type_cn"], "k": int(spec["k"]), "role": spec["role"]})

    total_calls = sum(attempts_by_doc.values())
    gate_rejected = (bool(residual_fails_by_doc) or any(v == "length" for v in chosen_finish.values())) if apply_failsafe else False
    meta = {
        "arm": arm, "visibility_mode": visibility_mode, "failsafe_mode": (failsafe_mode if apply_failsafe else "none"),
        "profile_id": prof_id, "pair_idx": int(profile["idx"]), "rep": int(rep),
        "stratum": _cohort_filter.classify_adult_stratum(profile), "admit_date": profile["admit_date"], "contract": V14_VERSION,
        "dept": script["dept"], "age": profile["age"], "sex": profile["sex"], "primary_dx_raw": profile["primary_dx_raw"],
        "surgical": bool(profile["surgical"]), "matched_kb_pathway": profile.get("matched_kb_pathway"),
        "doc_attempts": attempts_by_doc, "total_generate_calls": total_calls, "failsafe_retries": max(0, total_calls - len(specs)),
        "first_try_pass": len(first_try_fails_by_doc) == 0, "first_try_doc_fails": first_try_fails_by_doc, "residual_doc_fails": residual_fails_by_doc,
        "gate_rejected": gate_rejected, "delivery_status": ("rejected" if gate_rejected else "delivered_clean") if apply_failsafe else "delivered_unaudited",
        "audit_v14": audit_stay_v14(profile, script, specs, final_docs),
    }
    return {"admission_id": aid, "docs": final_docs, "meta": meta}


def compile_unmasked_stay_v14(client, profile, script, seed, specs=None, rep=0, call_recorder=None):
    return _compile_layer3_stay_v14(client, profile, script, seed, specs=specs, rep=rep, max_doc_tries=1, apply_failsafe=False, visibility_mode="unmasked", arm="cond_A_unmasked", aid_suffix=f"A-R{int(rep)}", call_recorder=call_recorder)


def compile_prefix_only_stay_v14(client, profile, script, seed, specs=None, rep=0, call_recorder=None):
    return _compile_layer3_stay_v14(client, profile, script, seed, specs=specs, rep=rep, max_doc_tries=1, apply_failsafe=False, visibility_mode="prefix_only", arm="cond_P_prefix_only", aid_suffix=f"P-R{int(rep)}", call_recorder=call_recorder)


def compile_timestamp_prefix_stay_v14(client, profile, script, seed, specs=None, rep=0, call_recorder=None):
    return _compile_layer3_stay_v14(client, profile, script, seed, specs=specs, rep=rep, max_doc_tries=1, apply_failsafe=False, visibility_mode="timestamp_prefix", arm="cond_T_ts_prefix", aid_suffix=f"T-R{int(rep)}", call_recorder=call_recorder)


def compile_compile_only_stay_v14(client, profile, script, seed, specs=None, rep=0, call_recorder=None):
    return _compile_layer3_stay_v14(client, profile, script, seed, specs=specs, rep=rep, max_doc_tries=1, apply_failsafe=False, visibility_mode="causal", arm="cond_C_compile_only", aid_suffix=f"C-R{int(rep)}", call_recorder=call_recorder)


def compile_medcourse_stay_v14(client, profile, script, seed, specs=None, rep=0, max_doc_tries=4, call_recorder=None, failsafe_mode="structural"):
    return _compile_layer3_stay_v14(client, profile, script, seed, specs=specs, rep=rep, max_doc_tries=max_doc_tries, apply_failsafe=True, visibility_mode="causal", arm="cond_M_medcourse", aid_suffix=f"M-R{int(rep)}", call_recorder=call_recorder, failsafe_mode=failsafe_mode)


# ---------------------------------------------------------------------------
# Arm 1: Direct-Matched End-to-End Baseline
# ---------------------------------------------------------------------------

_SYSTEM_DIRECT_WRITER_V14 = (
    "你是一名三级甲等医院住院医师，依据患者宏观画像、住院框架与指定文书清单撰写完整住院病历序列。\n"
    "1. 在给定患者画像、住院框架与文书清单内，补全临床合理的具体事实与时间线；不得改动给定约束，并保持全病程一致。\n"
    "2. 同一事实跨文书保持一致；诊断、用药与处置的变化须符合当时已有证据，入院情况与入院诊断不得被后续结果改写；每篇文书仅陈述截至该文书时刻已发生或已回报的事实。\n"
    "3. 采用客观、简洁的临床书面语，严禁编写「综上所述」「心理疏导」等客服腔，严禁输出占位符、Markdown标记、中心圆点或元说明。"
)


def build_matched_direct_prompt(profile, specs):
    """Arm 1 (direct_matched): single-call prompt given exact macro profile & schedule (adult med/surg only)."""
    comorb_txt = "、".join(profile.get("clean_comorbidities") or ()) or "无预设基础病"
    surg_txt = f"拟于住院期间择期行：{profile['suggested_procedure']}" if profile.get("surgical") and profile.get("suggested_procedure") else "本次住院不实施治疗性外科手术"
    spec_lines = [f"{i}) ===DOC|doc_type={sp['doc_type']}|role={sp['role']}|day={sp['day']}|time={sp['time']}|title={sp['doc_type_cn']}===" for i, sp in enumerate(specs, 1)]
    roles_present = {sp["role"] for sp in specs}
    extra_struct = ""
    if roles_present & {"PRE", "OP", "POST", "ANES"}:
        anes_line = "- 麻醉与术后复苏记录（ANES）记录实际适用的术前评估、麻醉方式及用药、手术与麻醉关键时间、操作节点、术中监测与出入量，以及复苏评估和去向；不适用项目不强行补写。\n" if "ANES" in roles_present else ""
        extra_struct = (
            "- 术前小结（PRE）须含：简要病情、术前诊断、手术指征、拟施手术名称和方式、拟施麻醉方式及ASA评估、注意事项。\n"
            "- 手术记录（OP）须含：手术日期及起止时间、术前诊断、术中诊断、手术名称、手术医师及麻醉方式、体位消毒铺巾、手术经过及术中所见、术后去向。\n"
            + anes_line + "- 术后首次病程记录（POST）须含：手术时间、术中诊断、手术方式、麻醉方式、手术简要经过、返房即时生命体征（T/P/R/BP）及意识、术后处理措施、术后应当特别注意观察的事项。\n"
        )
    if {str(sp.get("doc_type_cn") or "") for sp in specs} & {"介入诊疗及操作后观察记录", "有创操作及操作后观察记录"}:
        extra_struct += "- 介入诊疗/有创操作及操作后观察记录须含：操作时间（含HH:MM）、操作指征与操前状态、操作经过与关键参数、操作后监测与处置。\n"
    if not profile.get("surgical"):
        extra_struct += "- 非手术边界：本例不实施治疗性外科手术，严禁虚构外科手术经过、术后第X天、手术切口或拆线；临床需要时可记录床旁穿刺或置管，并使用操作后、留置导管等准确表述。\n"
    return (
        f"请为一位虚拟住院患者一次性撰写完整住院病历序列。\n"
        f"【患者临床画像】科室：{profile['dept']}；性别：{profile['sex']}；年龄：{profile['age_text']}；入院日期：{profile['admit_date']}；住院天数：{profile['los']}天（第0天入院，第{profile['los']}天出院）。\n"
        f"【核心临床情境】初步主要病因或拟诊方向：{profile['primary_dx_raw']}；候选基础病：{comorb_txt}；{surg_txt}。\n"
        f"【遵循以下 {len(specs)} 篇文书标记与结构顺序】\n" + "\n".join(spec_lines)
        + "\n要求：\n- 每篇正文不得出现姓名占位符、[患者]、**、##、中心圆点，日期请使用 YYYY-MM-DD 格式。\n"
        "- 每篇非出院文书正文第 1 行写明与上方标记一致的日期时间（YYYY-MM-DD HH:MM）及文书名称（如「2025-03-10 09:30 入院记录」）。\n"
        "- 入院记录（HR）须含：主诉、现病史、既往史、个人史与家族史、体格检查、专科情况、辅助检查、入院诊断。\n"
        f"- 首次病程（FP）须含：病例特点、初步诊断、拟诊讨论、鉴别诊断、诊疗计划。\n{extra_struct}"
        "- 出院记录（DS）抬头写性别、年龄、科室、入院时间（含 HH:MM）、出院时间（含 HH:MM）及住院天数，并按序包含：入院情况、入院诊断、诊疗经过、出院诊断、出院情况、出院医嘱（写明具体剂量频次及疗程）。\n"
        "- 检查结果写明具体定量数值或解剖所见，妥善安排院前慢病药及院内用药在出院医嘱中的完整衔接，诊疗时间线前后自洽，切勿输出解释文字。"
    )


def _parse_matched_direct_stay_detailed(raw_text, specs):
    """Parse direct_matched output while preserving raw model role/day/time with explicit diagnostics (never silent zip overwrite)."""
    clean_raw = _FENCE_RE.sub("", str(raw_text or "")).strip()
    matches = list(_DOC_HDR_RE.finditer(clean_raw))
    if len(matches) < 3:
        return None, "too_few_doc_headers", {"raw_header_count": len(matches), "expected_doc_count": len(specs or [])}
    parsed_blocks, invalid_roles, invalid_days, invalid_times = [], [], [], []
    default_titles = {"HR": "入院记录", "FP": "首次病程记录", "PRE": "术前小结", "OP": "手术记录", "ANES": "麻醉与术后复苏记录", "POST": "术后首次病程记录", "SUP": "上级医师查房记录", "DAILY": "日常病程记录", "DS": "出院记录"}
    dt_map = {"HR": "hospital_record", "DS": "discharge_summary", "OP": "operation_note", "ANES": "anesthesia_record"}
    for idx, m in enumerate(matches):
        body = _clean_writer_output(re.sub(r"^\s*===+\s*", "", clean_raw[m.end():(matches[idx + 1].start() if idx + 1 < len(matches) else len(clean_raw))].strip()))
        if len(body) < 40:
            continue
        meta = {k.strip().lower(): v.strip() for part in m.group(1).split("|") if "=" in part for k, v in [part.split("=", 1)]}
        raw_role = (meta.get("role") or "").strip().upper()
        if raw_role not in _ROLE_ORDER:
            invalid_roles.append((idx, raw_role))
        raw_day = str(meta.get("day") or "").strip()
        try:
            day = int(raw_day)
        except ValueError:
            invalid_days.append((idx, raw_day))
            day = -1
        raw_t = str(meta.get("time") or "").strip()
        if not _is_valid_hm(raw_t):
            invalid_times.append((idx, raw_t))
        parsed_blocks.append({
            "role": raw_role,
            "day": day,
            "time": raw_t,
            "doc_type": meta.get("doc_type") or "",
            "title": meta.get("title") or "",
            "body": body,
        })
    if len(parsed_blocks) < 3 or sum(len(b["body"]) for b in parsed_blocks) < 400:
        return None, "insufficient_parsed_docs", {"raw_doc_count": len(parsed_blocks), "expected_doc_count": len(specs or [])}

    docs = []
    for k, blk in enumerate(parsed_blocks):
        r = blk["role"]
        eff_dt = blk["doc_type"] or (dt_map.get(r, "progress_note") if r in _ROLE_ORDER else "")
        eff_cn = blk["title"] or (default_titles.get(r, "日常病程记录") if r in _ROLE_ORDER else "")
        docs.append({
            "doc_type": eff_dt,
            "day_offset": None if blk["day"] < 0 else blk["day"],
            "time": blk["time"],
            "text": blk["body"],
            "doc_type_cn": eff_cn,
            "k": k,
            "role": r or "UNKNOWN",
        })
    if not (any(d["role"] == "HR" for d in docs) and any(d["role"] == "DS" for d in docs)):
        return None, "missing_hr_or_ds", {"raw_doc_count": len(docs), "expected_doc_count": len(specs or [])}
    sched_exact = (
        len(docs) == len(specs or [])
        and all(
            d["role"] == sp["role"] and d["day_offset"] == int(sp["day"]) and d["time"] == str(sp["time"])
            for d, sp in zip(docs, specs or [])
        )
    )
    diag = {
        "raw_doc_count": len(docs),
        "expected_doc_count": len(specs or []),
        "count_matches_specs": (len(docs) == len(specs or [])),
        "schedule_exact_match": sched_exact,
        "invalid_roles": invalid_roles,
        "invalid_days": invalid_days,
        "invalid_times": invalid_times,
    }
    return docs, None, diag


def _parse_matched_direct_stay(raw_text, specs):
    docs, err, _ = _parse_matched_direct_stay_detailed(raw_text, specs)
    return docs, err


def generate_matched_direct_stay(client, profile, specs, seed, rep=0, max_tokens=5600, script=None):
    """Arm 1 (direct_matched): end-to-end single-call baseline evaluated purely on its own internal consistency."""
    base_cap = 16384 if getattr(client, "enable_thinking", False) else 6800
    prompt, eff_max_tok, dm_sampling, last_reason = build_matched_direct_prompt(profile, specs), (max(int(max_tokens), base_cap) if _is_v07_client(client) else int(max_tokens)), _make_sampling(client, 0.30, 0.90), "init"
    prof_id = str(profile.get("profile_id") or profile.get("admission_id") or f"idx_{profile['idx']}")
    for attempt in range(2):
        s_val = (int(seed) + int(profile["idx"]) * 907 + int(rep) * 3001 + attempt * 8887) % (2 ** 31)
        use_p = prompt if attempt == 0 else prompt + "\n注意：上一次标记解析失败，请务必严格以 ===DOC|doc_type=...|role=...|day=...|time=...|title=...=== 独立成行分隔每篇文书。"
        resp = client.generate(messages=[{"role": "system", "content": _SYSTEM_DIRECT_WRITER_V14}, {"role": "user", "content": use_p}], max_tokens=eff_max_tok, sampling=dm_sampling, seed=s_val)
        docs, reason, diag = _parse_matched_direct_stay_detailed(resp["text"], specs)
        if docs is not None:
            for d_it in docs:
                d_it["text"] = _normalize_doc_dates_v10(d_it["text"], profile)
            meta = {
                "arm": "direct_matched", "profile_id": prof_id, "pair_idx": int(profile["idx"]), "rep": int(rep),
                "stratum": _cohort_filter.classify_adult_stratum(profile), "admit_date": profile["admit_date"], "contract": V14_VERSION,
                "dept": profile["dept"], "age": profile["age"], "sex": profile["sex"], "primary_dx_raw": profile["primary_dx_raw"],
                "surgical": bool(profile["surgical"]), "matched_kb_pathway": profile.get("matched_kb_pathway"),
                "delivery_status": "delivered_unaudited", "gate_rejected": False,
                "parse_diagnostics": diag,
                "raw_output_chars": len(resp.get("text") or ""),
                "audit_v14": audit_stay_v14(profile, None, specs, docs),
            }
            return {"admission_id": f"{profile['admission_id']}-DM-R{int(rep)}", "docs": docs, "meta": meta}
        last_reason = reason
    raise RuntimeError(f"DIRECT_MATCHED_PARSE_FAILED:{profile['admission_id']}-R{rep}:{last_reason}")


# ---------------------------------------------------------------------------
# Unified 4-Arm Deterministic Hard Auditor (audit_stay_v14)
# ---------------------------------------------------------------------------

_COURSE_CLAIM_PATS_V14 = (
    re.compile(r"已完成\s*(\d{1,3})\s*[天日](?:[^\n，,。；;]{0,14})?(?:疗程|抗感染|治疗|用药)"),
    re.compile(r"(\d{1,3})\s*[天日]\s*(?:疗程|抗感染疗程|静脉疗程)\s*(?:已满|已完成|结束|达标)"),
    re.compile(r"(?:疗程|用药|连用|静滴|口服)\s*(?:已满|已达|满|足)\s*(\d{1,3})\s*[天日]"),
)
_COURSE_PROSPECTIVE_EXEMPT_RE = re.compile(r"拟|计划|待|需|共需|总疗程|目标疗程|原定|仍需|尚需|未满|不足|短于|既往|外院|入院前|院前|门诊|此前曾|累计|出院后(?:继续|再|口服|皮下|使用|维持)")
_COURSE_SENT_POSTDC_EXEMPT_RE = re.compile(r"出院后(?:继续|再|口服|皮下)|累计疗程|住院期间[\s\S]{0,40}出院后")


def _compute_med_actual_days_as_of(med, cur_d):
    if not isinstance(med, dict) or med.get("start_day") is None or int(med["start_day"]) > int(cur_d):
        return 0
    sd_m, sp_m = int(med["start_day"]), med.get("stop_day")
    end_d = min(int(cur_d), int(sp_m)) if sp_m is not None else int(cur_d)
    if end_d <= sd_m:
        return 1
    held_days = sum(max(0, min(end_d, int(hw["end_day"]) + 1) - max(sd_m, int(hw["start_day"]))) for hw in _norm_hold_windows(med.get("hold_windows") or []) if int(hw["start_day"]) < end_d and int(hw["end_day"]) + 1 > sd_m)
    return max(1, max(1, end_d - sd_m) - held_days)


def _resolve_doc_spec_v14(d, spec_by_k):
    k_val = d.get("k")
    if k_val is not None and int(k_val) in spec_by_k and spec_by_k[int(k_val)].get("role") == d.get("role"):
        return spec_by_k[int(k_val)]
    for sp in spec_by_k.values():
        if sp.get("role") == d.get("role") and int(sp.get("day", -1)) == int(d.get("day_offset", -2)):
            return sp
    return {"k": int(d.get("k") or 0), "role": str(d.get("role") or "DAILY"), "day": int(d.get("day_offset") or 0), "time": str(d.get("time") or "10:00"), "doc_type": str(d.get("doc_type") or "progress_note"), "doc_type_cn": str(d.get("doc_type_cn") or "")}


def _collect_postop_exam_review_candidates_v14(script):
    """Read-only telemetry listing exams labeled '术后' whose result_ts precedes surgery op_end_hm."""
    if not isinstance(script, dict):
        return []
    tr = script.get("treatments") or {}
    surg = tr.get("surgery")
    if not isinstance(surg, dict):
        return []
    do_day = surg.get("do_day")
    op_start_hm = str(surg.get("op_start_hm") or "").strip()
    op_end_hm = str(surg.get("op_end_hm") or "").strip()
    if do_day is None or not (_is_valid_hm(op_start_hm) and _is_valid_hm(op_end_hm)):
        return []
    do_d = int(do_day)
    start_ts = _ts(do_d, op_start_hm)
    end_ts = _ts(do_d, op_end_hm)
    has_earlier_invasive = any(
        isinstance(sa, dict) and bool(sa.get("is_invasive_procedure"))
        and sa.get("start_day") is not None and _is_valid_hm(sa.get("start_hm"))
        and _ts(int(sa["start_day"]), str(sa["start_hm"]).strip()) < start_ts
        for sa in (tr.get("supportive_actions") or [])
    )
    out = []
    for e in (script.get("exams") or []):
        if not isinstance(e, dict):
            continue
        nm = str(e.get("name") or "").strip()
        if "术后" not in nm or any(tok in nm for tok in ("既往", "上次", "陈旧", "术前术后")):
            continue
        if e.get("pending_at_discharge") is True or e.get("result_day") is None:
            continue
        rhm = str(e.get("result_hm") or "").strip()
        if not _is_valid_hm(rhm):
            continue
        rd = int(e["result_day"])
        res_ts = _ts(rd, rhm)
        if res_ts < end_ts:
            out.append({
                "exam_id": e.get("id"),
                "name": nm,
                "order_day": e.get("order_day"),
                "order_hm": e.get("order_hm"),
                "result_day": rd,
                "result_hm": rhm,
                "surgery_day": do_d,
                "op_start_hm": op_start_hm,
                "op_end_hm": op_end_hm,
                "pattern": ("result_before_op_start" if res_ts < start_ts else "result_during_op"),
                "has_earlier_invasive_procedure": has_earlier_invasive,
                "status": "candidate_for_manual_review",
            })
    return out


def audit_stay_v14(profile, script, specs, docs):
    """Unified deterministic hard auditor (script-grounded checks run iff script is provided)."""
    specs, docs = specs or [], docs or []
    script_grounded = isinstance(script, dict)
    spec_by_k = {int(s["k"]): s for s in specs if s.get("k") is not None}
    exams, dp, meds = (
        ((script or {}).get("exams") or []) if script_grounded else [],
        ((script or {}).get("diagnosis_plan") or {}) if script_grounded else {},
        (((script or {}).get("treatments") or {}).get("medications") or []) if script_grounded else [],
    )
    los = int((profile or {}).get("los") or 0)
    leak_docs, surgical_boundary_clean, med_reconciliation_clean, arithmetic_course_clean, format_cot_clean, sex_pronoun_clean = [], True, True, True, True, True
    hr_text, ds_text, doc_pairs = "", "", []

    for d in docs:
        sp = _resolve_doc_spec_v14(d, spec_by_k) if script_grounded else {
            "k": int(d.get("k") or 0),
            "role": str(d.get("role") or "DAILY"),
            "day": int(d.get("day_offset")) if d.get("day_offset") is not None else 0,
            "time": str(d.get("time") or "10:00"),
            "doc_type": str(d.get("doc_type") or "progress_note"),
            "doc_type_cn": str(d.get("doc_type_cn") or ""),
        }
        txt = str(d.get("text") or "")
        role = str(sp.get("role") or "")
        dk_lbl = f"k{int(sp['k'])}_{role}"
        doc_pairs.append((sp, txt, dk_lbl))
        if role == "HR" and not hr_text:
            hr_text = txt
        elif role == "DS":
            ds_text = txt
        if _has_patient_sex_pronoun_mismatch(txt, (profile or {}).get("sex")):
            sex_pronoun_clean = False
            format_cot_clean = False

        if script_grounded and role != "DS" and exams:
            hits_this = list(dict.fromkeys(
                [tag for tag, _ in _find_future_imaging_alias_leaks(sp, txt, script)]
                + _structured_future_exam_details(sp, txt, script, profile=profile)[0]
                + [f"{lid}:{lnm}" if lid else lnm for lid, lnm, _ in _find_explicit_unreported_exam_result_leaks(txt, sp["day"], sp["time"], exams, profile=profile, role=role, surg=(script or {}).get("treatments", {}).get("surgery"))]
            ))
            if hits_this:
                leak_docs.append({"doc_key": dk_lbl, "hits": hits_this})

        if script_grounded and profile.get("surgical"):
            if _check_surgical_intraday_boundaries_v14(sp, txt, profile, script)[0]:
                surgical_boundary_clean = False
        elif not profile.get("surgical"):
            has_drain_au = _has_prior_bedside_drain(script, _ts(sp["day"], sp["time"])) if script_grounded else bool(_PRIOR_BEDSIDE_POSTOP_RE.search(txt))
            au_txt_chk = _strip_negated_phrases(_PAST_SCAR_RE.sub("", txt))
            if has_drain_au:
                au_txt_chk = _PRIOR_BEDSIDE_POSTOP_RE.sub("", au_txt_chk)
            if (_NONSURG_CUR_POSTOP_NO_DRAIN_RE if has_drain_au else _NONSURG_CUR_POSTOP_RE).search(au_txt_chk):
                surgical_boundary_clean = False

        if script_grounded:
            if _check_ds_iv_or_premature_stop_v14(sp, txt, script)[0]:
                med_reconciliation_clean = False
        elif role == "DS":
            if _check_ds_iv_or_premature_stop_v14(sp, txt, None)[0]:
                med_reconciliation_clean = False

        cur_d = int(sp["day"])
        for sent in re.split(r"[。\n；;]+", txt):
            sent_s = sent.strip()
            if not sent_s or _COURSE_SENT_POSTDC_EXEMPT_RE.search(sent_s):
                continue
            for cl in re.split(r"[，,]+", sent_s):
                cl_s = cl.strip()
                if not cl_s or _COURSE_PROSPECTIVE_EXEMPT_RE.search(cl_s):
                    continue
                for pat in _COURSE_CLAIM_PATS_V14:
                    if not (m_c := pat.search(cl_s)) or (claimed_days := int(m_c.group(1))) <= 0:
                        continue
                    matched_meds = [m_it for m_it in meds if (len(nc := _clean_paren_ws(m_it.get("name"))) >= 2 and nc in sent_s) or (len(gc := _clean_paren_ws(m_it.get("generic_name"))) >= 2 and gc in sent_s)] if script_grounded else []
                    if matched_meds:
                        by_gn = collections.defaultdict(int)
                        for mm in matched_meds:
                            by_gn[_v10_proj._norm_med_name(mm.get("generic_name") or mm.get("name"))] += _compute_med_actual_days_as_of(mm, cur_d)
                        if max(by_gn.values(), default=0) < claimed_days:
                            arithmetic_course_clean = False
                    elif los > 0 and claimed_days > max(cur_d + 1, los):
                        arithmetic_course_clean = False

        tmp_f = []
        _check_meta_talk_fail(txt, tmp_f, [])
        if len(txt.strip()) < 60 or "\u00b7" in txt or "**" in txt or "##" in txt or _PLACEHOLDER_TOKEN_RE.search(txt) or _UNFILLED_META_NOTE_RE.search(txt) or tmp_f:
            format_cot_clean = False

    if hr_text and ds_text:
        hr_sec_m = re.search(r"体格检查\s*[:：]([\s\S]*?)(?:\n\s*(?:专科情况|辅助检查|入院诊断)|专科情况\s*[:：]|$)", hr_text)
        ds_sec_m = re.search(r"入院情况\s*[:：]([\s\S]*?)(?:\n\s*(?:入院诊断|诊疗经过|出院诊断|出院情况)|入院诊断\s*[:：]|诊疗经过\s*[:：]|$)", ds_text)
        bp_hr = _extract_section_bp_tpr(hr_sec_m.group(1) if hr_sec_m else hr_text).get("bp")
        bp_ds = _extract_section_bp_tpr(ds_sec_m.group(1)).get("bp") if ds_sec_m else None
        if bp_hr is None or (bp_ds is not None and bp_hr != bp_ds):
            med_reconciliation_clean = False
        if script_grounded and check_admission_snapshot_alignment("HR", hr_text, script)[0] == "match" and check_admission_snapshot_alignment("DS", ds_text, script)[0] == "mismatch":
            med_reconciliation_clean = False
    else:
        med_reconciliation_clean = False

    dx_transition_applicable = bool(script_grounded and dp.get("trajectory") == "疑似->确诊")
    dx_transition_clean = True
    if dx_transition_applicable:
        ceid = dp.get("confirm_exam_id")
        ce = next((e for e in exams if e.get("id") == ceid), None) if ceid else None
        confirm_ts = _ts(int(ce["result_day"]), ce.get("result_hm") or "00:00") if (ce and not ce.get("pending_at_discharge")) else (999, "23:59")
        susp_re = re.compile(r"[？?]|待查|疑似|待明确|待排")
        for sp, txt, _ in doc_pairs:
            role = str(sp.get("role") or "")
            if role in ("HR", "FP") and int(sp["day"]) == 0 and _ts(int(sp["day"]), str(sp["time"])) < confirm_ts:
                dx_sec = _extract_named_section(txt, "入院诊断" if role == "HR" else "初步诊断")
                if not dx_sec or not susp_re.search(dx_sec):
                    dx_transition_clean = False
        dc_dx_sec = _extract_named_section(ds_text, "出院诊断")
        if not dc_dx_sec:
            dx_transition_clean = False
        else:
            first_dx_line = next((ln.strip() for ln in dc_dx_sec.splitlines() if ln.strip()), "")
            ddx_clean = _clean_paren_ws(dp.get("discharge_dx_full"))
            ddx_head = ddx_clean.split("，")[0].split(",")[0] if ddx_clean else ""
            pdx_clean, adx_clean, dc_noparen = _clean_paren_ws(dp.get("primary_dx_full")), _clean_paren_ws(dp.get("admit_dx_name")), _clean_paren_ws(dc_dx_sec)
            cand_dx_toks = [t for t in (ddx_clean, ddx_head, pdx_clean, adx_clean) if t]
            if susp_re.search(first_dx_line) or (cand_dx_toks and not any(t in dc_noparen for t in cand_dx_toks)):
                dx_transition_clean = False

    explicit_future_exam_leak = bool(leak_docs)
    postop_exam_review_candidates = _collect_postop_exam_review_candidates_v14(script) if script_grounded else []
    return {
        "script_grounded": script_grounded,
        "explicit_future_exam_leak": explicit_future_exam_leak, "leak_docs": leak_docs,
        "dx_transition_applicable": dx_transition_applicable, "dx_transition_clean": dx_transition_clean,
        "surgical_applicable": bool((profile or {}).get("surgical")), "surgical_boundary_clean": surgical_boundary_clean,
        "med_reconciliation_clean": med_reconciliation_clean, "arithmetic_course_clean": arithmetic_course_clean,
        "format_cot_clean": format_cot_clean, "sex_pronoun_clean": sex_pronoun_clean,
        "postop_exam_review_candidates": postop_exam_review_candidates,
        "all_clean": bool((not explicit_future_exam_leak) and dx_transition_clean and surgical_boundary_clean and med_reconciliation_clean and arithmetic_course_clean and format_cot_clean),
    }
