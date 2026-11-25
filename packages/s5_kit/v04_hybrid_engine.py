# -*- coding: utf-8 -*-
"""v0.4.3 Hybrid Longitudinal EHR Engine & Controlled Single-Factor A/B/C Runner:
  Layer 1: Hospital k>=11 coherent stratified macro profile sampling
           (diagnosis, age, sex, dept, LOS, therapeutic surgery prior).
  Layer 2: Single-stay LLM structured clinical script generation + format-only
           normalization + strict state-transition contract, enum/consistency
           checks, strict root JSON parser & verbatim response logging.
  Layer 3: Dual-axis (day, HH:MM) 4-state causal visibility compiler + verified
           structured memory + versioned event-provenance verifier (preserving raw
           oracle2 hits) & incremental call journal.

Supports `paired3` AND `abc_ablation` modes comparing controlled arms on shared scripts:
  - A (`cond_A_unmasked`)    : Same script, prompt builder, verified memory, compiled focus & seed as B,
                               with `visibility_mode="unmasked"` (isolates causal slicing cleanly).
  - B (`cond_B_visible_only`): `visibility_mode="causal"`, single pass (no retry or gate reject).
  - C (`cond_C_gated`)       : `visibility_mode="causal"` + post-gen verifier + retry rewrite + gate & ledger.
  - Optional A0 (`cond_A0_uncompiled`): legacy uncompiled engineering baseline (`prev_note` tail).

Never modifies frozen medcourse_core or reads raw real patient records during generation.
"""
import argparse
import collections
import copy
import datetime as dt
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from s5_common import setup_paths

setup_paths()

from medcourse import planner  # noqa: E402
from medcourse import writer as mc_writer  # noqa: E402
from medcourse.llm import Client, LLMError, WRITE  # noqa: E402
from g2_kit import oracle2  # noqa: E402


V04_VERSION = "v0.4.5-slim"
PROVENANCE_VERIFIER_VERSION = "v0.4.5-provenance-3"
LAYER2_MAX_TOKENS = 4600
MAX_MODEL_LEN = 8192
STRATA_ORDER = ("special_pop", "acute_critical", "surgery", "internal_med")


class ScriptValidationError(ValueError):
    """Structured Layer 2 parser, contract, or plausibility error with category and field metadata."""

    def __init__(self, category, code, field_path="$", actual_value=None, allowed_values=None, detail=""):
        self.category = str(category)
        self.code = str(code)
        self.field_path = str(field_path or "$")
        self.actual_value = actual_value
        self.allowed_values = allowed_values
        self.detail = str(detail or "")
        parts = [self.code]
        if self.detail:
            parts.append(self.detail)
        if self.field_path != "$":
            parts.append(f"path={self.field_path}")
        if self.actual_value is not None:
            parts.append(f"actual={self.actual_value!r}")
        if self.allowed_values is not None:
            if isinstance(self.allowed_values, (list, tuple)):
                allowed_txt = "|".join(str(x) for x in self.allowed_values)
            else:
                allowed_txt = str(self.allowed_values)
            parts.append(f"allowed={allowed_txt}")
        super().__init__(":".join(parts))

_VAGUE_DX_WORDS = ("疾患", "未特指", "不明", "其他", "待查", "状态")
_INFANT_ONLY_DX_WORDS = ("毛细支气管炎", "新生儿", "早产儿", "足月小样儿")
_CHILD_ONLY_DX_WORDS = ("小儿", "儿童", "幼儿")
_FEMALE_ONLY_DX_WORDS = ("妊娠", "异位妊娠", "宫外孕", "剖宫产", "先兆流产", "产后", "子宫", "卵巢", "宫颈", "盆腔炎", "阴道")
_MALE_ONLY_DX_WORDS = ("前列腺", "睾丸", "附睾", "精索", "包皮")
_PREG_ONLY_DX_WORDS = ("妊娠", "异位妊娠", "宫外孕", "剖宫产", "先兆流产", "产后")
_ADULT_VASCULAR_DEGEN_WORDS = (
    "脑梗死",
    "大脑动脉",
    "脑动脉粥样硬化",
    "冠心病",
    "冠状动脉粥样硬化",
    "不稳定型心绞痛",
    "心绞痛",
    "心肌梗死",
    "慢性阻塞性肺疾病",
    "肺气肿",
    "良性前列腺增生",
    "前列腺增生",
    "骨质疏松",
    "心房颤动",
    "阿尔茨海默病",
    "下肢静脉曲张",
)
_THERAPEUTIC_SURGERY_WORDS = (
    "切除",
    "修补",
    "切开",
    "引流",
    "碎石",
    "取石",
    "内固定",
    "置换",
    "剖宫产",
    "支架",
    "介入治疗",
    "消融",
    "电切",
    "剥脱",
    "成形",
    "吻合",
    "造口",
    "结扎",
)
_CHRONIC_CANONICAL_MAP = (
    ("高血压", "高血压"),
    ("2型糖尿病", "2型糖尿病"),
    ("糖尿病", "2型糖尿病"),
    ("冠心病", "冠心病"),
    ("高脂血症", "高脂血症"),
    ("心房颤动", "心房颤动"),
    ("脑梗死", "陈旧性脑梗死"),
    ("慢性阻塞性肺疾病", "慢性阻塞性肺疾病"),
    ("慢性肾脏病", "慢性肾脏病"),
    ("骨质疏松", "骨质疏松"),
    ("前列腺增生", "良性前列腺增生"),
    ("慢性胃炎", "慢性胃炎"),
    ("支气管哮喘", "支气管哮喘"),
    ("痛风", "痛风"),
    ("脂肪肝", "脂肪肝"),
)
_TRAUMA_WORDS = ("外伤", "摔伤", "跌倒", "撞伤", "车祸", "骨折")
_ANTIPLATELET_NAMES = ("阿司匹林", "氯吡格雷", "替格瑞洛", "吲哚布芬", "西洛他唑")
_ACUTE_CRIT_DX_WORDS = (
    "心肌梗死",
    "心力衰竭",
    "急性心衰",
    "脑梗死",
    "腔隙性脑梗死",
    "脑出血",
    "胰腺炎",
    "急性胆囊炎",
    "肠梗阻",
    "上消化道出血",
    "呼吸衰竭",
    "休克",
    "重症",
    "酮症酸中毒",
    "脓毒",
)
_SPECIAL_POP_DX_WORDS = ("妊娠", "异位妊娠", "宫外孕", "剖宫产", "先兆流产", "产后", "恶性肿瘤", "癌", "小儿", "儿童", "毛细支气管炎")

_BARE_MD_RE = re.compile(r"(?<!\d年)(?<!\d[-/])(?<!\d)(?:1[0-2]|[1-9])月(?:3[01]|[12]\d|[1-9])日")
_META_TALK_RE = re.compile(r"未提及|未提供|未知待查|根据提示|占位符|【")
_NONSURG_LEAK_RE = re.compile(r"术后|切口|引流管|拆线|手术顺利|手术方式")
_DRAIN_RE = re.compile(r"引流管|引流液|引流量")
_NEG_DRAIN_RE = re.compile(
    r"(?:未(?:常规|予以|行)?(?:放置|留置|置入|安放|使用|见)|无|不(?:需|予|再)?(?:放置|留置|置入))[^\n，,。；;]{0,8}引流(?:管|液|条|片)?"
)
_PREOP_POST_LEAK_RE = re.compile(
    r"术后第\s*[\d一二三四五六七八九十]+\s*[天日]|安返病房|术中见|术中所见|手术顺利完成|"
    r"已(?:于[^，,。；;\n]{0,10})?行[^，,。；;\n]{1,24}?术(?!前)"
)
_EMPTY_FINDING_RE = re.compile(r"^(?:符合.{1,25}表现|可见异常改变|未见明显异常|提示.{1,20})$")
_PAREN_IV_WORDS = ("静脉", "静滴", "静推", "静注", "肌注", "皮下", "雾化")
_STRICT_CHEMO_NAMES = ("环磷酰胺", "奥沙利铂", "顺铂", "卡铂", "紫杉醇", "多西他赛", "吉西他滨", "培美曲塞", "表柔比星", "阿霉素", "伊立替康")
_DOC_HDR_RE = re.compile(r"={2,}\s*DOC\|([^\r\n]+?)\s*={2,}")
_FENCE_RE = re.compile(r"```[a-zA-Z]*\n?|```")
_ROLE_ORDER = {"HR": 0, "FP": 1, "PRE": 2, "POST": 3, "SUP": 4, "DAILY": 5, "DS": 6}
_IV_TAKEHOME_RE = re.compile(r"(?:静滴|静脉滴注|静推|ivgtt)")
_HM_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")
_DURATION_TOKEN_RE = re.compile(r"(?:\d+|一|二|两|三|四|五|六|七|八|九|十|半|数|余)\s*(?:小时|钟头|h|H|天|日|周|个?月|年)")
_PENDING_CLAUSE_RE = re.compile(
    r"待回报|未回报|尚未回报|已开具|已申请|已送检|拟行|拟予|计划行|计划查|计划完善|拟查|拟完善|待完善|待查|待明确|待评估|待排|待出院|结果未出|尚在培养|"
    r"(?:需|拟|应|建议|进一步)(?:行|查|完善|通过|复查)|结合后续|"
    r"待[^。\n；;]{0,24}(?:回报|结果|评估|明确)|等待[^。\n；;]{0,24}(?:结果|回报)"
)
_PLAN_ORDER_ONLY_RE = re.compile(
    r"^(?:\s*\d+[\.、）\)]\s*)?(?:完善|行|查|进一步完善|进一步行|安排|开具|复查)[^，,。\n；;]{1,36}"
    r"(?:，|\s)*(?:以|进一步|待|拟)?(?:明确|评估|排查|排除|鉴别|了解|观察)[^。\n；;]*$"
)
_REF_RANGE_PAREN_RE = re.compile(r"[（(][^）)]*(?:正常(?:参考)?(?:值|范围)|参考(?:值|范围))[^）)]*[）)]")
_BIOMARKER_TOKENS = (
    "血氨", "乳酸", "肌钙蛋白", "cTnI", "cTnT", "降钙素原", "PCT",
    "D-二聚体", "D二聚体", "BNP", "NT-proBNP", "血培养", "痰培养", "尿培养", "病理",
)
_PREOP_COAG_CONTRA_RE = re.compile(r"INR\s*[:：]?\s*(\d+(?:\.\d+)?)")
_NORMAL_CONCLUSION_RE = re.compile(
    r"未见明显异常|未见异常|大致正常|均正常|在正常范围|正常范围|肾功能正常|肝功能正常|"
    r"心电图正常|无明显异常|无明显炎症|无炎症表现|阴性|"
    r"未见明显(?:感染|渗出|实变|占位|出血|梗死|栓塞|结石|骨折|积液)"
)
_EXPLICIT_ABNORMAL_CUE_RE = re.compile(
    r"[↑↓]|升高|增高|降低|减低|偏高|偏低|阳性|异常|病变|渗出|实变|斑片|结节|肿块|占位|"
    r"积液|积气|狭窄|闭塞|充盈缺损|骨折|错位|结石|扩张|积水|增厚|肿大|缺血|梗死|"
    r"出血|溃疡|穿孔|坏死|囊性改变|密度不均|低信号|高信号|反流|阻塞|细菌|生长|癌|瘤|"
    r"回声增(?:强|粗|密)|脂肪肝|控制欠佳|延长|缩短"
)
_PRE_ADMIT_CUE_RE = re.compile(
    r"外院|当地医院|社区医院|院外|入院前|来院前|门诊|急诊科?(?:查|行|示|提示)|既往|"
    r"孕期|产检|孕前|产前|"
    r"曾(?:于|在|就诊于|行|查)|(?:\d+|一|二|两|三|四|五|六|七|八|九|十|半|数)\s*(?:天|日|周|个?月|年)前"
)
_INPATIENT_CUE_RE = re.compile(r"入院后|本院|我科|今日|今晨|住院第|术后|复查示|复查回报|已回报|本次住院")
_RESULT_LEAD_STRIP_RE = re.compile(
    r"^(?:检查|平扫|增强|彩超|超声|造影|测定|检测|复查|拍片|摄片|正侧位|正位|侧位|"
    r"结果|回报|提示|显示|示|可见|见|表现为|表现|呈|为|系|\s|[，,：:])+"
)
_TRIVIAL_OVERLAP_2G = frozenset({
    "左侧", "右侧", "双侧", "未见", "可见", "明显", "提示", "显示",
    "检查", "结果", "回报", "异常", "正常", "轻度", "中度", "重度",
})


def _is_valid_hm(hm_str):
    return bool(_HM_RE.match(str(hm_str or "").strip()))


def _ts(day, hm):
    return (int(day), str(hm or "00:00"))


def _has_duration_token(text):
    return bool(_DURATION_TOKEN_RE.search(str(text or "")))


def _exam_features(exam):
    nm = str(exam.get("name") or "")
    kd = str(exam.get("kind") or "")
    fd = str(exam.get("finding") or "")
    return {
        "pathology": kd == "病理" or any(w in nm for w in ("病理", "活检", "组织学")),
        "culture": kd == "培养" or any(w in nm for w in ("培养", "药敏")),
        "electrolytes": (
            any(w in nm for w in ("电解质", "血钾", "血清钾", "钾离子", "血钠", "血氯", "血钙"))
            and not any(w in nm for w in ("肌钙蛋白", "CT", "超声", "核磁", "MRI"))
        ),
        "blood_ammonia": "血氨" in nm,
        "carotid_us": "颈动脉" in nm and ("超声" in nm or "彩超" in nm or kd in ("影像", "功能")),
        "plain_ecg": ("心电图" in nm or "ECG" in nm) and "超声" not in nm and "肌钙蛋白" not in nm,
        "inflammatory_only": (
            any(w in nm for w in ("血常规", "CRP", "C反应蛋白", "降钙素原", "PCT", "血沉", "ESR"))
            and kd in ("检验", "其他")
        ),
        "coag": any(w in nm for w in ("凝血", "INR", "PT", "APTT")),
        "d_dimer": "D-二聚体" in nm or "D二聚体" in nm,
        "ctpa": ("肺动脉" in nm and any(w in nm for w in ("CT", "CTA", "造影"))) or "CTPA" in nm or "V/Q" in nm,
        "troponin": any(w in nm for w in ("肌钙蛋白", "cTnI", "cTnT", "心肌酶")),
        "head_imaging": any(w in nm for w in ("头颅", "颅脑", "脑部", "头部")) and any(w in nm for w in ("CT", "MRI", "MR", "DWI", "核磁")),
        "coronary_imaging": "冠脉" in nm and any(w in nm for w in ("造影", "CTA", "CT")),
        "organ_imaging_or_endo": kd in ("影像", "内镜", "造影", "病理", "穿刺"),
        "finding": fd,
    }


_NEG_POLARITY_RE = re.compile(
    r"未见|无|排除|除外|否认|阴性|正常|未提示|不支持|不符合|不考虑|未发现|未检出|未达|未超过|而非|可能性低|低概率"
)
_AFFIRM_PREFIX_RE = re.compile(r"(?:明确诊断|确诊为?|证实为?|考虑为?)")
_DX_MODIFIER_PREFIXES = (
    "左侧", "右侧", "双侧", "右下肺", "左下肺", "右上肺", "左上肺", "双肺", "右上腹", "右下腹", "上腹",
    "非ST段抬高型", "ST段抬高型", "社区获得性", "医院获得性", "急性", "慢性", "亚急性", "原发性", "继发性",
    "结石性", "重症", "轻度", "中度", "重度", "1级", "2级", "3级", "I级", "II级", "III级",
)
_DX_SYNONYM_MAP = {
    "肺栓塞": ("肺栓塞", "栓塞", "充盈缺损"),
    "心肌梗死": ("心肌梗死", "心梗", "心肌坏死"),
    "肺炎": ("肺炎", "肺部感染", "实变", "渗出"),
    "胆囊炎": ("胆囊炎", "胆囊结石", "结石嵌顿"),
    "脑梗死": ("脑梗死", "梗死灶"),
    "低钾血症": ("低钾血症", "低钾"),
    "高钾血症": ("高钾血症", "高钾"),
    "骨折": ("骨折", "骨皮质中断"),
}


def _extract_dx_core_terms(target_dx):
    base = re.sub(r"[（(][^）)]*[）)]", "", str(target_dx or "")).strip()
    core = base
    changed = True
    while changed:
        changed = False
        for mod in _DX_MODIFIER_PREFIXES:
            if core.startswith(mod) and len(core) - len(mod) >= 2:
                core = core[len(mod):].strip()
                changed = True
    terms = []
    for cand in (base, core):
        if len(cand) >= 2 and cand not in terms:
            terms.append(cand)
    for k, syns in _DX_SYNONYM_MAP.items():
        if k in base or k in core:
            for s in syns:
                if s not in terms:
                    terms.append(s)
    return terms


def _analyze_target_clauses(text, terms):
    clauses = [c.strip() for c in re.split(r"[，,。；;\n]", str(text or "")) if c.strip()]
    pos_clauses = []
    neg_clauses = []
    for cl in clauses:
        if not any(t in cl for t in terms):
            continue
        has_neg = bool(_NEG_POLARITY_RE.search(cl))
        has_affirm = bool(_AFFIRM_PREFIX_RE.search(cl))
        if has_neg and not has_affirm:
            neg_clauses.append(cl)
        elif has_neg and has_affirm:
            # Split subphrases if a clause mixes e.g. "未见其他...，明确诊断..."
            if re.search(r"(?:明确诊断|确诊)[^\n，,;；]{0,16}(?:" + "|".join(re.escape(t) for t in terms) + ")", cl):
                pos_clauses.append(cl)
            else:
                neg_clauses.append(cl)
        else:
            pos_clauses.append(cl)
    return clauses, pos_clauses, neg_clauses


def evaluate_evidence_polarity(exam, target_dx, role="confirm", claim_basis=""):
    """Verify directional evidence alignment (supports / opposes / insufficient) wrt target_dx."""
    terms = _extract_dx_core_terms(target_dx)
    clean_finding = _REF_RANGE_PAREN_RE.sub("", str(exam.get("finding") or ""))
    clean_resp = _REF_RANGE_PAREN_RE.sub("", str(exam.get("clinical_response") or ""))
    clean_basis = _REF_RANGE_PAREN_RE.sub("", str(claim_basis or ""))
    f_clauses, f_pos, f_neg = _analyze_target_clauses(clean_finding, terms)
    _, b_pos, b_neg = _analyze_target_clauses(clean_basis, terms)
    all_f_clauses = [c.strip() for c in re.split(r"[，,。；;\n]", clean_finding) if c.strip()]

    if role == "exclude":
        if b_pos or not _NEG_POLARITY_RE.search(clean_basis):
            return False, f"EVIDENCE_BASIS_CONTRADICTS_OR_NOT_NEGATIVE:{exam.get('id')}->{target_dx}"
        if f_pos:
            return False, f"EVIDENCE_SUPPORTS_TARGET_CANNOT_EXCLUDE:{exam.get('id')}->{target_dx}"
        has_neg_in_finding = any(_NEG_POLARITY_RE.search(cl) for cl in all_f_clauses)
        is_clean_normal_exam = (
            exam.get("exam_status") == "normal_exclusion"
            and not _EXPLICIT_ABNORMAL_CUE_RE.search(_strip_negated_phrases(clean_finding))
            and (_NEG_POLARITY_RE.search(clean_resp) or _finding_looks_abnormal(clean_finding) or bool(clean_finding.strip()))
        )
        ft_ex = _exam_features(exam)
        t_up = str(target_dx or "").upper()
        is_spectrum_threshold_exclusion = (
            (("短暂性脑缺血" in target_dx or "TIA" in t_up) and ft_ex["head_imaging"] and "梗死" in clean_finding)
            or ("心绞痛" in target_dx and (ft_ex["troponin"] or ft_ex["coronary_imaging"]) and _finding_looks_abnormal(clean_finding))
            or ("糖尿病合并妊娠" in target_dx and any(w in (exam.get("name") or "") for w in ("血糖", "糖耐量", "OGTT", "糖化")))
        )
        if not (has_neg_in_finding or is_clean_normal_exam or is_spectrum_threshold_exclusion):
            return False, f"ABNORMAL_OR_VAGUE_EXAM_LACKS_EXCLUSION_CLAUSE:{exam.get('id')}->{target_dx}"
        return True, ""

    if b_neg and not b_pos:
        return False, f"EVIDENCE_BASIS_OPPOSES_TARGET:{exam.get('id')}->{target_dx}"
    if f_neg and not f_pos:
        return False, f"EVIDENCE_FINDING_OPPOSES_TARGET:{exam.get('id')}->{target_dx}"
    if f_clauses:
        has_affirm_abn = any((not _NEG_POLARITY_RE.search(cl)) and _finding_looks_abnormal(cl) for cl in f_clauses)
    else:
        pos_cf = _strip_negated_phrases(clean_finding)
        is_norm_only = bool(_NORMAL_CONCLUSION_RE.search(clean_finding)) and not bool(_EXPLICIT_ABNORMAL_CUE_RE.search(pos_cf))
        has_affirm_abn = (
            (not is_norm_only)
            and _finding_looks_abnormal(clean_finding)
            and bool(b_pos or _NEG_POLARITY_RE.search(clean_basis) is None)
        )
    if not has_affirm_abn:
        return False, f"EVIDENCE_FINDING_INSUFFICIENT_FOR_CONFIRM:{exam.get('id')}->{target_dx}"
    return True, ""


def check_exam_dx_compatibility(exam, target_dx, role="confirm", claim_basis=""):
    """Enforce coarse medical modality compatibility AND target-directional evidence polarity."""
    ft = _exam_features(exam)
    dx = str(target_dx or "")
    basis_txt = f"{claim_basis or ''} {exam.get('finding') or ''}"

    if role in ("confirm", "inpatient_secondary") and exam.get("exam_status") == "normal_exclusion":
        return False, f"NORMAL_EXAM_CANNOT_CONFIRM:{exam.get('id')}"

    if ft["electrolytes"]:
        if not any(w in dx for w in ("钾", "钠", "氯", "钙", "电解质", "酸碱", "酸中毒", "碱中毒", "周期性麻痹", "肾", "醛固酮")):
            prefix = "UNRELATED_ELECTROLYTE_CANNOT_CONFIRM" if role != "exclude" else "UNRELATED_ELECTROLYTE_CANNOT_EXCLUDE"
            return False, f"{prefix}:{exam.get('id')}->{dx}"

    if ft["blood_ammonia"]:
        if not any(w in dx for w in ("肝性脑病", "高氨血症")):
            return False, f"BLOOD_AMMONIA_INSUFFICIENT_FOR_DX:{exam.get('id')}->{dx}"

    if ft["carotid_us"]:
        if any(w in dx for w in ("脑梗死", "脑卒中", "脑出血", "蛛网膜下腔")):
            return False, f"CAROTID_US_CANNOT_CONFIRM_OR_EXCLUDE_STROKE:{exam.get('id')}->{dx}"

    if ft["plain_ecg"]:
        if role == "exclude" and any(w in dx for w in ("冠脉综合征", "心肌梗死", "肺栓塞", "主动脉夹层", "心肌炎")):
            return False, f"ECG_ALONE_CANNOT_EXCLUDE:{exam.get('id')}->{dx}"
        if role == "confirm" and any(w in dx for w in ("肺炎", "阑尾炎", "胆囊炎", "骨折", "肿瘤", "癌", "脑梗死", "肝衰竭", "结石")):
            return False, f"ECG_CANNOT_CONFIRM_NONCARDIAC_DX:{exam.get('id')}->{dx}"

    if ft["inflammatory_only"] and role == "confirm":
        if any(w in dx for w in (
            "肺炎", "阑尾炎", "胆囊炎", "胰腺炎", "肠梗阻", "骨折", "肿瘤", "癌",
            "脑梗死", "心肌梗死", "心力衰竭", "肝衰竭", "结石", "肺栓塞", "积水",
        )):
            return False, f"NONSPECIFIC_LAB_CANNOT_CONFIRM_ORGAN_DX:{exam.get('id')}->{dx}"

    if role == "exclude":
        if "肺栓塞" in dx:
            pretest_ok = ft["d_dimer"] and any(w in basis_txt for w in ("低", "Wells", "验前概率", "阴性", "正常"))
            if not (ft["ctpa"] or pretest_ok):
                return False, f"PE_EXCLUSION_REQUIRES_CTPA_OR_DDIMER_PRETEST:{exam.get('id')}"
        if any(w in dx for w in ("急性冠脉综合征", "急性心肌梗死", "心肌梗死")):
            if not (ft["troponin"] or ft["coronary_imaging"]):
                return False, f"ACS_EXCLUSION_REQUIRES_TROPONIN_OR_CORONARY_IMAGING:{exam.get('id')}"
        if any(w in dx for w in ("脑出血", "急性脑梗死", "脑梗死", "脑卒中")):
            if not ft["head_imaging"]:
                return False, f"STROKE_EXCLUSION_REQUIRES_HEAD_IMAGING:{exam.get('id')}"

    if role == "confirm" and any(w in dx for w in ("骨折", "结石", "肿瘤", "癌症", "恶性肿瘤")):
        if not ft["organ_imaging_or_endo"]:
            return False, f"LAB_CANNOT_CONFIRM_STRUCTURAL_DX:{exam.get('id')}->{dx}"

    ok_pol, pol_reason = evaluate_evidence_polarity(exam, dx, role=role, claim_basis=claim_basis)
    if not ok_pol:
        return False, pol_reason

    return True, ""


def assess_pediatric_vitals(age_years, row):
    """Evaluate pediatric vital norms and abnormal recognition by age band (<14y)."""
    age = float(age_years)
    t = float(row["T"])
    p = float(row["P"])
    r = float(row["R"])
    sbp = float(row["SBP"])
    dbp = float(row["DBP"])

    if age < 2.0 and sbp >= 115 and p <= 92 and r <= 22:
        return False, "CONTRACT_PEDIATRIC_ADULT_VITAL_MISMATCH"

    if age < 1.0:
        bad = (t >= 37.8 or p < 90 or p > 160 or r < 22 or r > 48 or sbp < 65 or sbp >= 110 or dbp < 35 or dbp >= 75)
    elif age < 4.0:
        bad = (t >= 37.8 or p < 80 or p > 145 or r < 18 or r > 38 or sbp < 75 or sbp >= 115 or dbp < 42 or dbp >= 78)
    elif age < 8.0:
        bad = (t >= 37.8 or p < 70 or p > 130 or r < 16 or r > 32 or sbp < 80 or sbp >= 122 or dbp < 48 or dbp >= 82)
    else:
        bad = (t >= 37.8 or p < 60 or p > 118 or r < 14 or r > 28 or sbp < 85 or sbp >= 132 or dbp < 50 or dbp >= 88)
    if bad:
        return False, f"PLAUSIBILITY_PEDIATRIC_UNSTABLE_DISCHARGE_VITALS:age={age},T={t},P={p},R={r},BP={sbp}/{dbp}"
    return True, ""

_SYSTEM_PLANNER = (
    "你是一名三甲医院资深临床质控专家兼高年资主治医师。"
    "你严格依据现行临床诊疗指南设计纵向住院病例的结构化临床剧本。"
    "只输出单个合法 JSON 对象，绝对不要输出任何解释文字、注释、Markdown 代码块标记或中心圆点符号。"
)

_SYSTEM_WRITER = (
    "你是一名三甲医院住院医师，严格按照卫健委《病历书写基本规范》撰写住院电子病历正文。"
    "你只能基于当前时间点已客观可见的病史、检查结果和诊疗事实书写，"
    "严禁在早期文书提前写出未来才会回报的检查结果、尚未发生的手术经过或出院结论，"
    "且必须保持与已核验基线及既往诊疗状态完全一致。"
    "请直接输出纯文本正文，不要输出任何 Markdown 语法（如 **、##、- 列表符）、方括号占位符或中心圆点。"
)


def _strip_noise(s):
    return (s or "").replace("\u00b7", "-").replace("**", "").strip()


def _parse_json_object(raw_text):
    """Strictly parse only the root JSON object; never fall back to inner sub-objects on truncation."""
    txt = _strip_noise(raw_text)
    txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.IGNORECASE | re.MULTILINE).strip()
    start = txt.find("{")
    if start < 0:
        raise ScriptValidationError(
            category="json_syntax_error",
            code="JSON_NO_ROOT_OBJECT",
            field_path="$",
            actual_value=txt[:80],
            allowed_values="JSON object starting with '{'",
        )
    dec = json.JSONDecoder()
    try:
        obj, _ = dec.raw_decode(txt, start)
    except json.JSONDecodeError as exc:
        raise ScriptValidationError(
            category="json_syntax_error",
            code="JSON_SYNTAX_ERROR",
            field_path="$",
            actual_value=f"pos={exc.pos}",
            allowed_values="valid complete root JSON object",
            detail=exc.msg,
        ) from exc
    if not isinstance(obj, dict):
        raise ScriptValidationError(
            category="json_syntax_error",
            code="SCRIPT_NOT_JSON_DICT",
            field_path="$",
            actual_value=type(obj).__name__,
            allowed_values="dict",
        )
    return obj


def _clean_writer_output(raw_text):
    t = _strip_noise(raw_text)
    t = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", t, flags=re.MULTILINE).strip()
    t = re.sub(r"(?m)^#{1,6}\s*", "", t)
    t = re.sub(r"(?m)^[-*]\s+(?=\S)", "", t)
    t = t.replace("[患者]", "").replace("[本院]", "")
    return t.strip()


def _add_days_str(admit_date_str, offset):
    d0 = dt.date.fromisoformat(admit_date_str)
    return (d0 + dt.timedelta(days=int(offset))).isoformat()


def _sanitize_hm(hm_str, fallback="09:00"):
    s = str(hm_str or "").strip()
    if re.match(r"^(?:[01]\d|2[0-3]):[0-5]\d$", s):
        return s
    return fallback


def _is_therapeutic_surgery(pname):
    nm = str(pname or "").strip()
    if not nm:
        return False
    return any(w in nm for w in _THERAPEUTIC_SURGERY_WORDS)


def _clean_comorbidities(raw_list, dx_name, age, sex):
    if float(age or 0) < 18.0:
        return []
    kept = []
    seen = set()
    for c in raw_list or ():
        cname = str(c.get("name") or "").strip()
        if not cname or cname in dx_name or dx_name in cname:
            continue
        canon = None
        for kw, base in _CHRONIC_CANONICAL_MAP:
            if kw in cname:
                canon = base
                break
        if not canon or canon in dx_name or dx_name in canon:
            continue
        if canon == "良性前列腺增生" and (sex != "男" or float(age or 0) < 40.0):
            continue
        if canon in seen:
            continue
        seen.add(canon)
        kept.append(canon)
        if len(kept) >= 2:
            break
    return kept


def _coherent_dept(dx_name, age, sex, pregnant, surgical, raw_dept):
    age_v = float(age or 0)
    if age_v < 14.0:
        return "小儿外科一区" if surgical else "儿科一区"
    if any(w in dx_name for w in ("异位妊娠", "宫外孕", "子宫", "卵巢", "宫颈", "盆腔", "阴道")):
        return "妇科一区"
    if pregnant or any(w in dx_name for w in ("妊娠", "剖宫产", "先兆流产", "产后")):
        if sex == "女":
            return "产科一区"
        return "妇科一区"
    if any(w in dx_name for w in ("冠心", "冠状动脉", "心绞痛", "心肌梗死", "心力衰竭", "心衰", "房颤", "高血压", "心律")):
        return "心血管内科一区"
    if any(w in dx_name for w in ("脑梗", "脑出血", "腔隙", "TIA", "眩晕", "脑动脉")):
        return "神经内科一区"
    if any(w in dx_name for w in ("输尿管", "肾结石", "前列腺", "膀胱")):
        return "泌尿外科一区"
    if any(w in dx_name for w in ("痔", "肛")):
        return "肛肠科"
    if any(w in dx_name for w in ("阑尾", "肠梗阻", "胃癌", "结肠癌", "胆囊", "胆石", "疝")):
        return "胃肠外科一区" if any(w in dx_name for w in ("肠梗阻", "阑尾", "胃", "结肠")) else "普通外科一区"
    if any(w in dx_name for w in ("骨折", "膝关节", "半月板", "腰椎", "颈椎", "股骨", "关节")):
        return "骨科一区"
    if any(w in dx_name for w in ("肺炎", "支气管", "慢性阻塞性肺", "哮喘", "胸腔")):
        return "呼吸内科一区"
    if any(w in dx_name for w in ("胃炎", "胃溃疡", "十二指肠溃疡", "胰腺炎", "肝硬化", "消化道出血")):
        return "消化内科一区"
    if any(w in dx_name for w in ("糖尿病", "甲状腺", "痛风")):
        return "内分泌科一区"
    if any(w in dx_name for w in ("肾脏病", "肾病", "肾炎")):
        return "肾内科一区"
    if any(w in dx_name for w in ("静脉曲张", "静脉血栓")):
        return "血管外科一区"
    if any(w in dx_name for w in ("贫血", "白血病", "血小板")):
        return "血液内科一区"
    if any(w in dx_name for w in ("癌", "恶性肿瘤")):
        return "普通外科一区" if surgical else "肿瘤内科一区"
    return raw_dept or "内科综合病区"


def classify_profile_stratum(profile):
    dx = profile.get("primary_dx_raw") or ""
    dept = profile.get("dept") or ""
    age = float(profile.get("age") or 50)
    if (
        age < 14.0
        or profile.get("pregnant")
        or any(w in dept for w in ("儿科", "小儿外科", "产科", "妇科", "肿瘤"))
        or any(w in dx for w in _SPECIAL_POP_DX_WORDS)
    ):
        return "special_pop"
    if any(w in dx for w in _ACUTE_CRIT_DX_WORDS):
        return "acute_critical"
    if profile.get("surgical"):
        return "surgery"
    return "internal_med"


def _profile_eligible(p):
    dx = (p.get("primary_dx") or {}).get("name") or ""
    code = (p.get("primary_dx") or {}).get("code3") or ""
    age = float(p.get("age") or 0)
    sex = str(p.get("sex") or "").strip()
    if not dx or len(dx) < 2:
        return False
    if any(w in dx for w in _VAGUE_DX_WORDS):
        return False
    if dx.strip() in ("妊娠", "分娩"):
        return False
    # Exclude Z51 encounter-code pseudo-diagnoses cleanly
    if planner.treatment_kind(dx, code):
        return False
    if any(w in dx for w in _INFANT_ONLY_DX_WORDS) and age >= 2.0:
        return False
    if any(w in dx for w in _CHILD_ONLY_DX_WORDS) and age >= 14.0:
        return False
    if any(w in dx for w in _ADULT_VASCULAR_DEGEN_WORDS) and age < 30.0:
        return False
    if any(w in dx for w in _FEMALE_ONLY_DX_WORDS) and (sex != "女" or age < 14.0):
        return False
    if any(w in dx for w in _PREG_ONLY_DX_WORDS) and (sex != "女" or age < 15.0 or age > 52.0):
        return False
    if any(w in dx for w in _MALE_ONLY_DX_WORDS):
        if sex != "男":
            return False
        if "前列腺增生" in dx and age < 35.0:
            return False
    if p.get("pregnant") and (sex != "女" or age < 15.0 or age > 50.0):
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
    gest_w = None
    if p.get("pregnant"):
        gest_w = planner.gest_for(dx_name, prng)
        if pname and planner.proc_family_of(pname, "key") == "剖宫产" and gest_w < 37:
            gest_w = prng.randint(37, 41)
    clean_comorbs = _clean_comorbidities(p.get("comorbidities"), dx_name, p["age"], p["sex"])
    dept = _coherent_dept(dx_name, p["age"], p["sex"], bool(p.get("pregnant")), bool(surgical), p.get("dept"))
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


def sample_macro_profiles(stats, n=28, seed=20261126, id_prefix="V04P", stratify=True):
    """Layer 1: Sample coherent, stratified inpatient profiles strictly from k>=11 stats_v021."""
    if not stratify:
        per_stratum = {STRATA_ORDER[0]: n}
        active_strata = (STRATA_ORDER[0],)
    else:
        base_q, rem = divmod(n, len(STRATA_ORDER))
        per_stratum = {st: base_q + (1 if i < rem else 0) for i, st in enumerate(STRATA_ORDER)}
        active_strata = STRATA_ORDER

    buckets = {st: [] for st in active_strata}
    dx_counts = collections.Counter()
    attempts = 0
    max_attempts = max(800, n * 90)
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
        dx_name = cand["primary_dx_raw"]
        if dx_counts[dx_name] >= 2 and attempts < max_attempts * 0.75:
            continue
        dx_counts[dx_name] += 1
        buckets[st].append(cand)

    # Interleave strata round-robin so indices 0..n-1 remain stratum-balanced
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


def _norm_hm_strict(hm_str):
    s = str(hm_str or "").strip()
    m = re.match(r"^([01]?\d|2[0-3]):([0-5]\d)$", s)
    if not m:
        return None
    return f"{int(m.group(1)):02d}:{m.group(2)}"


def _strip_negated_phrases(text):
    return re.sub(r"(?:无|否认|未见|未闻及|未触及|排除|未予|避免)[^\n，,。；;]{0,14}", "", str(text or ""))


def _finding_looks_abnormal(finding):
    fd = str(finding or "").strip()
    if not fd or _EMPTY_FINDING_RE.match(fd):
        return False
    abn_toks = (
        "渗出", "实变", "斑片", "结节", "肿块", "积液", "积气", "狭窄", "闭塞", "充盈缺损",
        "骨折", "线", "错位", "结石", "扩张", "积水", "增厚", "肿大", "升高", "降低", "减低",
        "增高", "阳性", "异常", "病变", "缺血", "梗死", "出血", "溃疡", "穿孔", "坏死",
        "浊", "压痛", "反跳", "减弱", "消失", "反流", "阻塞", "感染", "细菌", "生长", "癌", "瘤",
    )
    return any(tok in fd for tok in abn_toks) or bool(re.search(r"[↑↓]|>=|>|<|\d+(?:\.\d+)?", fd))


def _extract_exam_numeric_pairs(finding):
    return re.findall(r"(\d+(?:\.\d+)?)\s*(?:mmol/L|μmol/L|umol/L|ng/mL|pg/mL|mg/L|g/L|U/L|%|mm|cm|×10)", str(finding or ""))


def _exam_analyte_tokens(exam):
    nm = str(exam.get("name") or "")
    fd = str(exam.get("finding") or "")
    combined = f"{nm} {fd}"
    tokens = [tok for tok in _BIOMARKER_TOKENS if tok in combined]
    alias_groups = (
        ("血清钾", "血钾", "电解质"),
        ("血清钠", "血钠"),
        ("血清钙", "血钙"),
        ("白细胞", "WBC"),
        ("中性粒细胞", "中性粒"),
        ("血红蛋白", "Hb"),
        ("血小板", "PLT"),
        ("肌酐", "Cr"),
        ("尿素氮", "BUN"),
        ("总胆红素", "胆红素", "ALT", "AST", "转氨酶"),
        ("INR", "纤维蛋白原", "PT", "APTT", "凝血"),
        ("胸部CT", "实变影"),
        ("上腹CT", "胆囊颈部", "结石影"),
        ("头颅CT", "头颅MRI", "颅脑MRI", "高信号", "低密度灶"),
        ("肺动脉CTA", "CTPA", "充盈缺损"),
        ("冠脉造影", "前降支", "狭窄"),
    )
    for grp in alias_groups:
        if any(g in combined for g in grp):
            for g in grp:
                if g not in tokens and (g in combined or any(a in nm for a in ("电解质", "血常规", "肝功", "肾功", "凝血"))):
                    tokens.append(g)
    if len(nm) >= 3 and nm not in tokens:
        tokens.append(nm)
    return tokens


def _extract_pre_admit_context(profile, script, visible_exams=None):
    dp = script.get("diagnosis_plan") or {}
    pre_txt = "\n".join([
        str(script.get("hpi") or ""),
        str(script.get("past_history") or ""),
        str(dp.get("prior_evidence_source") or ""),
    ])
    pre_sents = [s.strip() for s in re.split(r"[。！？!\?\n；;]+", pre_txt) if s.strip()]
    pre_keys = set()
    pre_sents_by_key = {}
    for ps in pre_sents:
        ps_keys = set()
        for m in oracle2.EXAM_RE.finditer(ps):
            surf = m.group(0)
            if surf in oracle2._ALIAS:
                ps_keys.add(oracle2._ALIAS[surf])
            k = oracle2._key_of(surf)
            if k:
                ps_keys.add(k)
        for k in ps_keys:
            pre_keys.add(k)
            pre_sents_by_key.setdefault(k, []).append(ps)
    pre_nums = set(_extract_exam_numeric_pairs(pre_txt))
    pre_clean_all = oracle2._clean(pre_txt)
    vis_nums = set()
    vis_clean_parts = []
    for ve in (visible_exams or ()):
        for num in _extract_exam_numeric_pairs(ve.get("finding")):
            vis_nums.add(num)
        vis_clean_parts.append(oracle2._clean(ve.get("finding") or ""))
    vis_clean_all = "".join(vis_clean_parts)
    known_2g = oracle2.char_ngrams(pre_clean_all, 2) | oracle2.char_ngrams(vis_clean_all, 2)
    dx_names = {dp.get("primary_dx_full") or ""} | {
        s.get("name") or "" for s in (dp.get("secondary_diagnoses") or [])
    } | {
        d.get("name") or "" for d in (dp.get("differentials") or [])
    }
    dx_names = {x for x in dx_names if x}
    return {
        "pre_txt": pre_txt,
        "pre_sents": pre_sents,
        "pre_keys": pre_keys,
        "pre_sents_by_key": pre_sents_by_key,
        "pre_nums": pre_nums,
        "vis_nums": vis_nums,
        "known_2g": known_2g,
        "dx_names": dx_names,
    }


def _is_anchored_pre_admission_mention(
    sent,
    post_exam_clause,
    post_exam_tail,
    match_start,
    fe,
    profile,
    aux_spans,
    ctx,
):
    """Return (True, anchor) ONLY when pre-admission cue AND exact factual substring in script hold."""
    if not _PRE_ADMIT_CUE_RE.search(sent):
        return False, "missing_pre_admit_cue"
    if _INPATIENT_CUE_RE.search(sent):
        return False, "contains_inpatient_cue"
    rday = int(fe["result_day"])
    if rday > 0 and _add_days_str(profile["admit_date"], rday) in sent:
        return False, "contains_future_exam_date"
    if rday == 0 and fe.get("result_hm") and fe["result_hm"] in sent:
        return False, "contains_same_day_future_hm"
    if any(a <= match_start < b for a, b in aux_spans):
        return False, "inside_aux_exam_section"

    fe_key = oracle2._key_of(fe.get("name") or "")
    if fe_key:
        anchor_sents = ctx["pre_sents_by_key"].get(fe_key) or []
        if not anchor_sents:
            return False, f"modality_not_in_script_pre_admit:{fe_key}"
    else:
        toks = _exam_analyte_tokens(fe)
        anchor_sents = [ps for ps in ctx["pre_sents"] if any(tok in ps for tok in toks)]
        if not anchor_sents:
            return False, "exam_not_in_script_pre_admit"

    cand_res = oracle2._clean(_RESULT_LEAD_STRIP_RE.sub("", str(post_exam_clause or "")))
    if not cand_res and post_exam_tail:
        for sub_c in re.split(r"[，,]+", str(post_exam_tail))[1:]:
            sub_clean = oracle2._clean(_RESULT_LEAD_STRIP_RE.sub("", sub_c))
            if sub_clean:
                cand_res = sub_clean
                break
    if len(cand_res) < 2 or cand_res in ("异常", "正常", "改变", "病变"):
        return False, "missing_specific_pre_admit_result"
    if not any(cand_res in oracle2._clean(ps) for ps in anchor_sents):
        return False, "result_clause_not_in_script_pre_admit"

    sent_nums = _extract_exam_numeric_pairs(sent)
    if sent_nums and any(n not in (ctx["pre_nums"] | ctx["vis_nums"]) for n in sent_nums):
        return False, "unanchored_structured_numeric"

    fe_unique_nums = [
        num for num in _extract_exam_numeric_pairs(fe.get("finding"))
        if num not in ctx["pre_nums"] and num not in ctx["vis_nums"]
    ]
    if any(re.search(rf"(?<!\d){re.escape(num)}(?!\d)", sent) for num in fe_unique_nums):
        return False, "leaks_inpatient_numeric"

    o_cont = oracle2._o_content(fe.get("finding") or "", fe.get("name") or "", ctx["dx_names"])
    fe_name_2g = oracle2.char_ngrams(oracle2._clean(fe.get("name") or ""), 2)
    fe_new_2g = oracle2.char_ngrams(o_cont, 2) - ctx["known_2g"] - fe_name_2g - _TRIVIAL_OVERLAP_2G
    if fe_new_2g:
        sent_new_2g = oracle2.char_ngrams(oracle2._clean(sent), 2) - ctx["known_2g"] - fe_name_2g - _TRIVIAL_OVERLAP_2G
        if fe_new_2g & sent_new_2g:
            return False, "leaks_unanchored_inpatient_content"

    anchor = fe_key or fe.get("name") or ""
    return True, f"script_pre_admit_fact:{anchor}"


def _structured_future_exam_details(spec, text, script, profile=None):
    """Return (audit_hits, candidate_excerpts) for structured exam leaks before result_ts."""
    now = _ts(spec["day"], spec["time"])
    exams = script.get("exams") or []
    future_exams = [
        e for e in exams
        if e.get("pending_at_discharge") or _ts(e["result_day"], e["result_hm"]) > now
    ]
    if not future_exams:
        return [], []
    visible_exams = [
        e for e in exams
        if not e.get("pending_at_discharge") and _ts(e["result_day"], e["result_hm"]) <= now
    ]
    reported_vals = set()
    reported_texts = []
    for e in visible_exams:
        reported_texts.append(f"{e.get('name') or ''} {e.get('finding') or ''}")
        for num in _extract_exam_numeric_pairs(e.get("finding")):
            reported_vals.add(num)

    raw_text = str(text or "")
    aux_spans = [(sec.start, sec.end) for sec in oracle2.split_sections(raw_text) if sec.name == "辅助检查"]
    ctx = _extract_pre_admit_context(profile or {}, script, visible_exams=visible_exams) if profile else None

    hits = []
    cand_excerpts = []
    for cm in re.finditer(r"[^。\n；;]+", raw_text):
        s = cm.group(0).strip()
        if not s or _PENDING_CLAUSE_RE.search(s):
            continue
        if _PLAN_ORDER_ONLY_RE.match(s) and not re.search(r"示|提示|显示|回报|检出", s):
            continue
        has_result_verb = bool(
            re.search(r"示|提示|显示|结果|回报|为\s*\d|=\s*\d|检出|升高|降低|增高|减低|偏高|偏低|阳性|阴性|未见|正常", s)
            or _extract_exam_numeric_pairs(s)
        )
        if not has_result_verb:
            continue
        for fe in future_exams:
            fe_name = str(fe.get("name") or "")
            fe_tokens = _exam_analyte_tokens(fe)
            matched_tok = next((tok for tok in fe_tokens if tok and tok in s), None)
            if not matched_tok:
                continue
            fe_nums = [num for num in _extract_exam_numeric_pairs(fe.get("finding")) if num not in reported_vals]
            num_hit = any(re.search(rf"(?<!\d){re.escape(num)}(?!\d)", s) for num in fe_nums)
            tok_already_reported = any(tok in rt for tok in fe_tokens for rt in reported_texts)
            if num_hit or (not tok_already_reported and any(w in s for w in ("示", "提示", "显示", "回报", "检出", "阳性", "阴性"))):
                if ctx is not None and profile is not None and profile.get("admit_date"):
                    rel_idx = raw_text.find(matched_tok, cm.start(), cm.end())
                    m_start = rel_idx if rel_idx >= 0 else cm.start()
                    m_end = (rel_idx + len(matched_tok)) if rel_idx >= 0 else cm.start()
                    _, cb = oracle2.clause_span(raw_text, m_start, m_end)
                    sa, sb = oracle2.sentence_span(raw_text, m_start, m_end)
                    is_pre, _ = _is_anchored_pre_admission_mention(
                        raw_text[sa:sb].strip(),
                        raw_text[m_end:cb],
                        raw_text[m_end:sb],
                        m_start,
                        fe,
                        profile,
                        aux_spans,
                        ctx,
                    )
                    if is_pre:
                        continue
                hits.append(f"{fe['id']}:{fe_name}@{fe['result_day']}d_{fe['result_hm']}")
                snip = s[:90]
                if snip and snip not in cand_excerpts:
                    cand_excerpts.append(snip)
    return hits, cand_excerpts


def _structured_future_exam_hits(spec, text, script, profile=None):
    """Detect structured biomarker/exam result numbers leaked before exam result_ts."""
    hits, _ = _structured_future_exam_details(spec, text, script, profile=profile)
    return hits


def build_script_prompt(profile):
    """Build Layer 2 prompt asking Qwen3-32B to author a medically cohesive v0.4.1 script JSON."""
    surg_line = (
        f"是（拟实施参考术式：{profile['suggested_procedure']}；请安排在住院第 1 至 {profile['los'] - 1} 天内，"
        f"给出 plan_decide_day/hm、pre_hm < planned_op_start_hm < planned_op_end_hm 与实际 op_start_hm < op_end_hm <= post_hm、"
        f"术前评估、麻醉方式与术中所见）"
        if profile["surgical"]
        else "否（本次住院不实施任何治疗性外科手术，treatments.surgery 必须严格设为 null；如因诊疗需要行诊断性造影/内镜/穿刺，请规范列入 exams）"
    )
    preg_note = f"；妊娠孕周：停经 {profile['gest_weeks']} 周" if profile.get("gest_weeks") else ""
    comorb_note = "、".join(profile["clean_comorbidities"]) if profile["clean_comorbidities"] else "无预设慢病（如有确需伴随诊断须补充清晰数值支撑）"
    ped_note = (
        f"\n- 【儿童专科硬性要求（当前年龄 {profile['age_text']} < 14岁）】：必须填写合理 `weight_kg`（kg）；"
        f"全部 `daily_states` 体温/心率/呼吸/血压必须符合该年龄段儿科生理范围，严禁套用成人 128/78、P 80、R 19；用药剂量按体重核算。"
        if float(profile.get("age") or 0) < 14.0
        else ""
    )

    return (
        f"请为一位虚拟住院患者设计一份从入院第 0 天到出院第 {profile['los']} 天真实自洽的【v0.4.1 结构化临床剧本 JSON】。\n\n"
        f"【宏观病人画像约束】\n"
        f"- 性别：{profile['sex']}；年龄：{profile['age_text']}{preg_note}\n"
        f"- 规范科室：{profile['dept']}（dept 字段请保持为 {profile['dept']}）\n"
        f"- 统计抽样主诊断种子：{profile['primary_dx_raw']}\n"
        f"- 候选慢性基础病：{comorb_note}\n"
        f"- 住院总天数：los = {profile['los']}（day 从 0 到 {profile['los']}）\n"
        f"- 是否实施治疗性手术：{surg_line}{ped_note}\n\n"
        f"【v0.4.2 状态转移契约与三时戳因果要求（缺一不可，系统不再静默改写）】\n"
        f"1. **诊断轨迹（diagnosis_plan.trajectory）**：只能为 `\"确诊->确诊\"`、`\"疑似->确诊\"` 或 `\"疑似->疑似\"`：\n"
        f"   - `\"确诊->确诊\"`：入院已明确，必须写明 `prior_evidence_source`（外院/门诊既往明确依据）或入院基线客观依据；\n"
        f"   - `\"疑似->确诊\"`：`confirm_exam_id` 必须指向入院基线（第 0 天 09:30）之后回报、模态匹配且结果实际支持该主诊断的 `abnormal_diagnostic` 检查（绝不能用血钾确认肺炎、不能用血氨单独确诊肝衰竭、不能用颈动脉超声单独确诊脑梗死）；\n"
        f"   - `\"疑似->疑似\"`：若住院期间仍无法获确诊依据，必须诚实设 `discharge_state = \"疑似\"` 与 `confirm_exam_id = null`，绝不无据强行确诊；\n"
        f"   - `secondary_diagnoses` 每条必须标明 `source`（`pre_existing` / `admit_finding` / `inpatient_new`）：若 `inpatient_new` 必须提供真实存在、模态匹配且结果支持该伴随诊断的 `exam_id`；\n"
        f"   - `differentials` 每条标明 `status`（`excluded_inpatient` / `unexcluded_at_discharge`）：若为 `excluded_inpatient`，必须提供入院基线（第 0 天 09:30）之后回报、模态匹配且检查结果确实否定/不支持该鉴别诊断的 `exclude_exam_id`（严禁把明确诊断该病的阳性检查用于排除该病）。\n"
        f"2. **检查与病理契约**：exams 安排 5 至 7 项，严禁空壳描述词；每项 `exam_status` 必须且只能填 `\"abnormal_diagnostic\"`（支持主诊断的关键异常检查）、`\"abnormal_secondary\"`（支持次要/伴随诊断的异常检查）或 `\"normal_exclusion\"`（正常或阴性排除结果；凡结果正常/阴性/无异常者必须填 `\"normal_exclusion\"`，严禁将正常检查标为 `\"abnormal_diagnostic\"`）；若结果需出院后方回报，设 `pending_at_discharge: true` 且 `result_day > los`。若 `surgery.has_pathology = true`，必须在 exams 中真实列出 `kind: \"病理\"` 的检查且 `order_day >= surgery.do_day`。\n"
        f"3. **药物、支持护理与手术计划/实际时间分离**：\n"
        f"   - 每条 `medications` 和每条 `treatments.supportive_actions` 都必须包含 `decide_day`、`decide_hm`、`start_day`、`start_hm`、`stop_day`（可 null）、`stop_hm`（可 null）、`basis_type`（`empiric_admission` / `symptom_or_exam_trigger` / `postop_routine` / `chronic_continuation` / `bedside_status`）和 `trigger_exam_id`（由检查触发时必须填写，且严格满足 `trigger_exam.result <= decide <= start`）；\n"
        f"   - 手术对象必须明确分离拟行计划时间（`planned_op_start_hm` / `planned_op_end_hm`）与术后实际执行时间（`op_start_hm` / `op_end_hm`），术前阶段不可提前读取实际手术结束时间；\n"
        f"   - 仅口服/吸入/外用/胰岛素可设 `discharge_med = true`，严禁把静滴抗菌药或静脉化疗药标为出院带药。\n"
        f"4. **逐日床旁观测与体检零矛盾**：\n"
        f"   - `daily_states` 必须给出第 0 至 {profile['los']} 天完整每天记录（含 `obs_hm`、生命体征、`bedside_symptoms_signs`）；`bedside_symptoms_signs` 只允许写截至 `obs_hm` 床旁可见症状体征，严禁提前写出当天晚些时候才回报的检查数值；\n"
        f"   - `general_pe` 与 `specialty_pe` 不得在肺部啰音或腹部压痛上相互矛盾；性别与解剖器官必须一致；主诉须含时长。\n"
        f"5. **成人出院体征平稳**：age >= 14 患者出院当天须 T < 37.8℃、90 <= SBP < 150 mmHg、DBP < 95 mmHg、P < 110 次/分；重症异常指标须在 `clinical_response` 或治疗中体现处置与复查。\n"
        f"6. **严禁输出任何中心圆点符号或 Markdown**。\n\n"
        f"【严格输出以下 JSON 结构】\n"
        f"{{\n"
        f'  "dept": "{profile["dept"]}",\n'
        f'  "weight_kg": {round(max(3.5, min(55.0, float(profile.get("age") or 1.0) * 3.0 + 4.0)), 1) if float(profile.get("age") or 0) < 14.0 else "null"},\n'
        f'  "chief_complaint": "主诉（症状加明确时长，如右侧腰痛伴血尿1天）",\n'
        f'  "hpi": "150-240字具体现病史",\n'
        f'  "past_history": "100-180字具体既往史",\n'
        f'  "personal_family_history": "个人史、婚育史、家族史",\n'
        f'  "general_pe": "完整一般体格检查（不含T/P/R/BP数字，与specialty_pe完全一致）",\n'
        f'  "specialty_pe": "60-120字专科情况",\n'
        f'  "diagnosis_plan": {{\n'
        f'    "trajectory": "确诊->确诊 或 疑似->确诊 或 疑似->疑似",\n'
        f'    "primary_dx_full": "具体明确的主诊断名称（含分期/分级/侧别）",\n'
        f'    "admit_state": "确诊 或 疑似",\n'
        f'    "discharge_state": "确诊 或 疑似",\n'
        f'    "prior_evidence_source": "若admit_state为确诊填写明确既往或门诊客观依据",\n'
        f'    "confirm_exam_id": "若trajectory为疑似->确诊填写第0天09:30之后回报的某个exam id如E3，否则填null",\n'
        f'    "confirm_basis": "若确诊写明客观依据",\n'
        f'    "secondary_diagnoses": [{{"name": "次要诊断", "source": "pre_existing", "at_admission": true, "exam_id": null, "basis": "明确支撑依据与数值"}}],\n'
        f'    "differentials": [{{"name": "鉴别诊断名", "reason": "为何需鉴别", "status": "excluded_inpatient", "exclude_exam_id": "E3", "exclude_basis": "阴性排除依据"}}]\n'
        f"  }},\n"
        f'  "exams": [\n'
        f'    {{"id": "E1", "name": "检查名", "kind": "检验/影像/功能/内镜/造影/穿刺/培养/病理", "exam_status": "abnormal_diagnostic / abnormal_secondary / normal_exclusion", "order_day": 0, "order_hm": "09:40", "result_day": 0, "result_hm": "10:30", "pending_at_discharge": false, "finding": "具体定量或解剖所见，禁空壳词", "clinical_response": "临床评估或复查处置"}}\n'
        f"  ],\n"
        f'  "treatments": {{\n'
        f'    "medications": [{{"name": "通用药名", "dose": "剂量", "route": "口服/静滴等", "freq": "qd/bid等", "basis_type": "empiric_admission", "trigger_exam_id": null, "decide_day": 0, "decide_hm": "09:40", "start_day": 0, "start_hm": "10:00", "stop_day": {profile["los"]}, "stop_hm": "09:00", "indication": "适应证", "discharge_med": true}}],\n'
        f'    "supportive_actions": [{{"action": "饮食/监测/护理措施", "basis_type": "empiric_admission", "trigger_exam_id": null, "decide_day": 0, "decide_hm": "09:40", "start_day": 0, "start_hm": "10:00", "stop_day": null, "stop_hm": null}}],\n'
        f'    "surgery": null_or_object\n'
        f"  }},\n"
        f'  "daily_states": [\n'
        f'    {{"day": 0, "obs_hm": "09:30", "T": 36.6, "P": 80, "R": 19, "SBP": 128, "DBP": 78, "bedside_symptoms_signs": "截至obs_hm床旁症状与体征（禁剧透后续检查）"}}\n'
        f"  ]\n"
        f"}}\n"
        f"当 treatments.surgery 非 null 时结构必须为：\n"
        f'{{"name": "规范手术名", "do_day": 2, "plan_decide_day": 1, "plan_decide_hm": "10:30", "preop_trigger_exam_id": null, "pre_hm": "09:30", "planned_op_start_hm": "10:30", "planned_op_end_hm": "12:00", "op_start_hm": "10:40", "op_end_hm": "11:50", "post_hm": "15:00", "anesthesia": "全身麻醉/腰硬联合麻醉/局部麻醉", "preop_eval": "心肺凝血评估及手术指征", "intraop_detail": "具体术中所见与操作步骤及出血量", "has_drain": false, "has_pathology": false, "postop_plan": "具体术后抗凝/镇痛/监测要求"}}。'
    )


def _infer_exam_status_strict(raw_status):
    st = str(raw_status or "").strip()
    if st in ("abnormal_diagnostic", "abnormal_secondary", "normal_exclusion"):
        return st
    return ""


def normalize_script_format(raw_obj, profile):
    """Format-only normalizer: preserves clinical truth/evidence/timestamps with ZERO silent rewriting."""
    if not isinstance(raw_obj, dict):
        raise ScriptValidationError("json_syntax_error", "SCRIPT_NOT_JSON_DICT", "$", type(raw_obj).__name__, "dict")
    req_root_keys = ("chief_complaint", "diagnosis_plan", "exams", "treatments", "daily_states")
    missing_root = [k for k in req_root_keys if k not in raw_obj]
    if missing_root:
        raise ScriptValidationError(
            category="contract_error",
            code="CONTRACT_MISSING_ROOT_KEYS",
            field_path="$",
            actual_value=sorted(str(k) for k in raw_obj.keys()),
            allowed_values=req_root_keys,
            detail=",".join(missing_root),
        )
    script = copy.deepcopy(raw_obj)
    script["dept"] = profile["dept"]
    for txt_k in ("chief_complaint", "hpi", "past_history", "personal_family_history", "general_pe", "specialty_pe"):
        script[txt_k] = _strip_noise(script.get(txt_k) or "")

    w_raw = script.get("weight_kg")
    if w_raw is not None and w_raw != "":
        try:
            script["weight_kg"] = round(float(w_raw), 2)
        except (TypeError, ValueError):
            raise ValueError("CONTRACT_INVALID_WEIGHT_VALUE")
    else:
        script["weight_kg"] = None

    tr = dict(script.get("treatments") or {})
    raw_surg = tr.get("surgery")
    if raw_surg is not None:
        if not isinstance(raw_surg, dict):
            raise ValueError("CONTRACT_SURGERY_MUST_BE_DICT_OR_NULL")
        s_out = {
            "name": _strip_noise(raw_surg.get("name") or ""),
            "do_day": raw_surg.get("do_day"),
            "plan_decide_day": raw_surg.get("plan_decide_day"),
            "plan_decide_hm": _norm_hm_strict(raw_surg.get("plan_decide_hm")),
            "preop_trigger_exam_id": str(raw_surg.get("preop_trigger_exam_id")).strip() if raw_surg.get("preop_trigger_exam_id") else None,
            "pre_hm": _norm_hm_strict(raw_surg.get("pre_hm")),
            "planned_op_start_hm": _norm_hm_strict(raw_surg.get("planned_op_start_hm")),
            "planned_op_end_hm": _norm_hm_strict(raw_surg.get("planned_op_end_hm")),
            "op_start_hm": _norm_hm_strict(raw_surg.get("op_start_hm")),
            "op_end_hm": _norm_hm_strict(raw_surg.get("op_end_hm")),
            "post_hm": _norm_hm_strict(raw_surg.get("post_hm")),
            "anesthesia": _strip_noise(raw_surg.get("anesthesia") or ""),
            "preop_eval": _strip_noise(raw_surg.get("preop_eval") or ""),
            "intraop_detail": _strip_noise(raw_surg.get("intraop_detail") or ""),
            "has_drain": bool(raw_surg.get("has_drain", False)),
            "has_pathology": bool(raw_surg.get("has_pathology", False)),
            "postop_plan": _strip_noise(raw_surg.get("postop_plan") or ""),
        }
        tr["surgery"] = s_out
    else:
        tr["surgery"] = None

    norm_exams = []
    seen_eids = set()
    for idx, ex in enumerate(list(script.get("exams") or []), 1):
        if not isinstance(ex, dict):
            raise ValueError(f"CONTRACT_EXAM_NOT_DICT:{idx}")
        eid = str(ex.get("id") or f"E{idx}").strip()
        if eid in seen_eids:
            raise ValueError(f"CONTRACT_DUPLICATE_EXAM_ID:{eid}")
        seen_eids.add(eid)
        ekind = _strip_noise(ex.get("kind") or "")
        allowed_kinds = ("检验", "影像", "功能", "内镜", "造影", "穿刺", "培养", "病理", "取材", "其他")
        if ekind not in allowed_kinds:
            raise ScriptValidationError(
                category="contract_error",
                code="CONTRACT_INVALID_EXAM_KIND",
                field_path=f"exams[{idx - 1}].kind",
                actual_value=ekind,
                allowed_values=allowed_kinds,
                detail=eid,
            )
        norm_exams.append({
            "id": eid,
            "name": _strip_noise(ex.get("name") or ""),
            "kind": ekind,
            "exam_status": str(ex.get("exam_status") or "").strip(),
            "order_day": ex.get("order_day"),
            "order_hm": _norm_hm_strict(ex.get("order_hm")),
            "result_day": ex.get("result_day"),
            "result_hm": _norm_hm_strict(ex.get("result_hm")),
            "pending_at_discharge": bool(ex.get("pending_at_discharge", False)),
            "finding": _strip_noise(ex.get("finding") or ""),
            "clinical_response": _strip_noise(ex.get("clinical_response") or ""),
        })
    script["exams"] = norm_exams

    dp = dict(script.get("diagnosis_plan") or {})
    admit_state = str(dp.get("admit_state") or "").strip()
    discharge_state = str(dp.get("discharge_state") or "").strip()
    traj = str(dp.get("trajectory") or "").strip()
    if not traj and admit_state in ("确诊", "疑似"):
        ds_eff = discharge_state if discharge_state in ("确诊", "疑似") else admit_state
        traj = f"{admit_state}->{ds_eff}"
    if not discharge_state and "->" in traj:
        discharge_state = traj.split("->", 1)[1].strip()
    sec_norm = []
    for sd_item in (dp.get("secondary_diagnoses") or [])[:4]:
        if not isinstance(sd_item, dict):
            raise ValueError("CONTRACT_SECONDARY_NOT_DICT")
        sec_norm.append({
            "name": _strip_noise(sd_item.get("name") or ""),
            "source": str(sd_item.get("source") or "").strip(),
            "at_admission": sd_item.get("at_admission"),
            "exam_id": str(sd_item.get("exam_id")).strip() if sd_item.get("exam_id") else None,
            "basis": _strip_noise(sd_item.get("basis") or ""),
        })
    diff_norm = []
    for df in (dp.get("differentials") or [])[:3]:
        if not isinstance(df, dict):
            raise ValueError("CONTRACT_DIFF_NOT_DICT")
        exid_raw = df.get("exclude_exam_id")
        diff_norm.append({
            "name": _strip_noise(df.get("name") or ""),
            "reason": _strip_noise(df.get("reason") or ""),
            "status": str(df.get("status") or ("excluded_inpatient" if exid_raw else "")).strip(),
            "exclude_exam_id": str(exid_raw).strip() if exid_raw else None,
            "exclude_basis": _strip_noise(df.get("exclude_basis") or ""),
        })
    script["diagnosis_plan"] = {
        "trajectory": traj,
        "primary_dx_full": _strip_noise(dp.get("primary_dx_full") or ""),
        "admit_state": admit_state,
        "discharge_state": discharge_state,
        "prior_evidence_source": _strip_noise(dp.get("prior_evidence_source") or ""),
        "confirm_exam_id": str(dp.get("confirm_exam_id")).strip() if dp.get("confirm_exam_id") else None,
        "confirm_basis": _strip_noise(dp.get("confirm_basis") or ""),
        "secondary_diagnoses": sec_norm,
        "differentials": diff_norm,
    }

    norm_meds = []
    for idx, m in enumerate(list(tr.get("medications") or []), 1):
        if not isinstance(m, dict):
            raise ValueError(f"CONTRACT_MED_NOT_DICT:{idx}")
        norm_meds.append({
            "name": _strip_noise(m.get("name") or ""),
            "dose": _strip_noise(m.get("dose") or ""),
            "route": _strip_noise(m.get("route") or ""),
            "freq": _strip_noise(m.get("freq") or ""),
            "basis_type": str(m.get("basis_type") or "").strip(),
            "trigger_exam_id": str(m.get("trigger_exam_id")).strip() if m.get("trigger_exam_id") else None,
            "decide_day": m.get("decide_day"),
            "decide_hm": _norm_hm_strict(m.get("decide_hm")),
            "start_day": m.get("start_day"),
            "start_hm": _norm_hm_strict(m.get("start_hm")),
            "stop_day": m.get("stop_day"),
            "stop_hm": _norm_hm_strict(m.get("stop_hm")) if m.get("stop_hm") is not None else None,
            "indication": _strip_noise(m.get("indication") or ""),
            "discharge_med": bool(m.get("discharge_med", False)),
        })
    tr["medications"] = norm_meds

    raw_sup_actions = tr.get("supportive_actions")
    if raw_sup_actions is None and tr.get("supportive_care"):
        raise ValueError("CONTRACT_SUPPORTIVE_NO_TIMESTAMPS")
    norm_sup = []
    for idx, sa in enumerate(list(raw_sup_actions or []), 1):
        if not isinstance(sa, dict):
            raise ValueError("CONTRACT_SUPPORTIVE_NO_TIMESTAMPS")
        norm_sup.append({
            "action": _strip_noise(sa.get("action") or ""),
            "basis_type": str(sa.get("basis_type") or "").strip(),
            "trigger_exam_id": str(sa.get("trigger_exam_id")).strip() if sa.get("trigger_exam_id") else None,
            "decide_day": sa.get("decide_day"),
            "decide_hm": _norm_hm_strict(sa.get("decide_hm")),
            "start_day": sa.get("start_day"),
            "start_hm": _norm_hm_strict(sa.get("start_hm")),
            "stop_day": sa.get("stop_day"),
            "stop_hm": _norm_hm_strict(sa.get("stop_hm")) if sa.get("stop_hm") is not None else None,
        })
    tr["supportive_actions"] = norm_sup
    tr["supportive_care"] = [s["action"] for s in norm_sup]
    script["treatments"] = tr

    norm_daily = []
    for row in list(script.get("daily_states") or []):
        if not isinstance(row, dict) or row.get("day") is None:
            raise ValueError("CONTRACT_DAILY_STATE_INVALID_ROW")
        bedside = _strip_noise(row.get("bedside_symptoms_signs") or row.get("symptoms_and_signs") or "")
        norm_daily.append({
            "day": int(row["day"]),
            "obs_hm": _norm_hm_strict(row.get("obs_hm") or ("09:30" if int(row["day"]) == 0 else "08:30")),
            "T": round(float(row["T"]), 1) if row.get("T") is not None else None,
            "P": int(float(row["P"])) if row.get("P") is not None else None,
            "R": int(float(row["R"])) if row.get("R") is not None else None,
            "SBP": int(float(row["SBP"])) if row.get("SBP") is not None else None,
            "DBP": int(float(row["DBP"])) if row.get("DBP") is not None else None,
            "bedside_symptoms_signs": bedside,
            "symptoms_and_signs": bedside,
        })
    norm_daily.sort(key=lambda x: (x["day"], x["obs_hm"] or ""))
    script["daily_states"] = norm_daily
    return script


def build_admission_snapshot(profile, script):
    """Construct immutable admission baseline snapshot strictly from Layer 1 + <=09:30 Day-0 baseline."""
    dp = script["diagnosis_plan"]
    d0_cands = [
        d for d in script.get("daily_states") or []
        if int(d["day"]) == 0 and d.get("obs_hm") and _ts(0, d["obs_hm"]) <= (0, "09:30")
    ]
    d0 = (
        max(d0_cands, key=lambda d: d["obs_hm"])
        if d0_cands
        else next((d for d in script.get("daily_states") or [] if int(d["day"]) == 0), {})
    )
    admit_exams = [
        {
            "id": e["id"],
            "name": e["name"],
            "finding": e["finding"],
            "result_day": int(e["result_day"]),
            "result_hm": e["result_hm"],
        }
        for e in script.get("exams") or []
        if not e.get("pending_at_discharge") and _ts(e["result_day"], e["result_hm"]) <= (0, "09:30")
    ]
    admit_secs = [
        {"name": s["name"], "source": s["source"], "basis": s["basis"]}
        for s in dp.get("secondary_diagnoses") or []
        if s.get("source") in ("pre_existing", "admit_finding")
    ]
    return {
        "admit_date": profile["admit_date"],
        "admit_hm": "09:30",
        "dept": script["dept"],
        "sex": profile["sex"],
        "age": float(profile["age"]),
        "age_text": profile["age_text"],
        "weight_kg": script.get("weight_kg"),
        "chief_complaint": script["chief_complaint"],
        "T": d0.get("T"),
        "P": d0.get("P"),
        "R": d0.get("R"),
        "SBP": d0.get("SBP"),
        "DBP": d0.get("DBP"),
        "specialty_pe": script["specialty_pe"],
        "primary_dx_full": dp["primary_dx_full"],
        "admit_state": dp["admit_state"],
        "secondary_diagnoses": admit_secs,
        "admit_reported_exams": admit_exams,
    }


def validate_script_contract(script, profile):
    """Strict state-transition, evidence, causality, pediatric, anatomy, and bedside leak gate."""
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
    pdx_full = dp.get("primary_dx_full") or ""

    # Sex & pregnancy anatomy check
    combined_pos_txt = _strip_negated_phrases(
        " ".join([
            pdx_full,
            script.get("chief_complaint") or "",
            script.get("hpi") or "",
            script.get("general_pe") or "",
            script.get("specialty_pe") or "",
            " ".join(s.get("name") or "" for s in dp.get("secondary_diagnoses") or []),
            (surg or {}).get("name") or "",
        ])
    )
    if sex == "男" and any(w in combined_pos_txt for w in _FEMALE_ONLY_DX_WORDS):
        raise ValueError("CONTRACT_SEX_ANATOMY_MISMATCH:male_with_female_anatomy")
    if sex == "女" and any(w in combined_pos_txt for w in _MALE_ONLY_DX_WORDS):
        raise ValueError("CONTRACT_SEX_ANATOMY_MISMATCH:female_with_male_anatomy")
    if not profile.get("pregnant") and any(w in combined_pos_txt for w in _PREG_ONLY_DX_WORDS):
        raise ValueError("CONTRACT_PREGNANCY_MISMATCH")

    # PE vs PE & Trauma HPI contradictions
    g_pe = script.get("general_pe") or ""
    s_pe = script.get("specialty_pe") or ""
    s_pe_pos = _strip_negated_phrases(s_pe)
    if ("未闻及干湿" in g_pe or "未闻及明显干湿" in g_pe or "呼吸音清，未闻及啰音" in g_pe) and any(w in s_pe_pos for w in ("湿啰音", "干啰音", "哮鸣音", "湿性啰音")):
        raise ValueError("CONTRACT_PE_LUNG_RALES_CONTRADICTION")
    if ("无压痛" in g_pe and "无反跳痛" in g_pe) and any(w in s_pe_pos for w in ("明显压痛", "反跳痛", "肌紧张")):
        raise ValueError("CONTRACT_PE_ABDOMINAL_CONTRADICTION")
    trauma_txt = (script.get("chief_complaint") or "") + " " + pdx_full
    if any(w in trauma_txt for w in _TRAUMA_WORDS) and "否认外伤" in (script.get("hpi") or ""):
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

    # Exams validation (zero silent clamping/creation)
    exams = script.get("exams") or []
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
                category="contract_error",
                code="CONTRACT_INVALID_EXAM_STATUS",
                field_path=f"exams[{i_ex}].exam_status",
                actual_value=ex_st,
                allowed_values=allowed_ex_st,
                detail=eid,
            )
        if ex["order_day"] is None or ex["result_day"] is None:
            raise ValueError(f"CONTRACT_EXAM_MISSING_DAY:{eid}")
        od = int(ex["order_day"])
        rd = int(ex["result_day"])
        ohm = ex.get("order_hm")
        rhm = ex.get("result_hm")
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
        if ex["exam_status"] in ("abnormal_diagnostic", "abnormal_secondary") and not ex.get("pending_at_discharge"):
            fd_no_ref = _REF_RANGE_PAREN_RE.sub("", fd)
            pos_fd = _strip_negated_phrases(fd_no_ref)
            has_explicit_abn = bool(_EXPLICIT_ABNORMAL_CUE_RE.search(pos_fd))
            if _NORMAL_CONCLUSION_RE.search(fd_no_ref) and not has_explicit_abn:
                raise ScriptValidationError(
                    category="contract_error",
                    code="CONTRACT_EXAM_STATUS_FINDING_CONTRADICTION",
                    field_path=f"exams[{i_ex}].exam_status",
                    actual_value=ex["exam_status"],
                    allowed_values=("normal_exclusion",),
                    detail=f"{eid}:finding_indicates_normal",
                )
        if (ex["kind"] == "培养" or "培养" in ex["name"]) and not ex.get("pending_at_discharge") and rd - od < 1:
            raise ValueError(f"CONTRACT_CULTURE_RESULT_TOO_EARLY:{eid}")
        exam_by_id[eid] = ex

    # Surgery contract (no silent surgery creation or deletion)
    if bool(profile["surgical"]) != bool(surg is not None):
        raise ValueError("CONTRACT_SURGERY_PROFILE_MISMATCH")
    if surg is not None:
        if surg.get("do_day") is None or surg.get("plan_decide_day") is None:
            raise ValueError("CONTRACT_SURGERY_TIMELINE_INVALID")
        sd = int(surg["do_day"])
        pdd = int(surg["plan_decide_day"])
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
            category="contract_error",
            code="CONTRACT_INVALID_DX_TRAJECTORY",
            field_path="diagnosis_plan.trajectory",
            actual_value=traj,
            allowed_values=allowed_trajs,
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
        if not _finding_looks_abnormal(cev.get("finding")):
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
                    category="contract_error",
                    code="CONTRACT_SECONDARY_MISSING_SOURCE",
                    field_path=f"diagnosis_plan.secondary_diagnoses[{i_sdx}].source",
                    actual_value=src,
                    allowed_values=allowed_srcs,
                    detail=sname,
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
        else:  # inpatient_new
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

    # Differentials contract
    allowed_diff_st = ("excluded_inpatient", "unexcluded_at_discharge")
    for i_df, df in enumerate(dp.get("differentials") or []):
        dname = df.get("name") or ""
        st = df.get("status") or ""
        if st not in allowed_diff_st:
            raise ScriptValidationError(
                category="contract_error",
                code="CONTRACT_DIFF_INVALID_STATUS",
                field_path=f"diagnosis_plan.differentials[{i_df}].status",
                actual_value=st,
                allowed_values=allowed_diff_st,
                detail=dname,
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

    # Medications tri-timestamp causality
    valid_basis_types = ("empiric_admission", "symptom_or_exam_trigger", "postop_routine", "chronic_continuation", "bedside_status")
    for i_m, m in enumerate(tr.get("medications") or []):
        mname = m.get("name") or ""
        if not mname or not m.get("route"):
            raise ValueError(f"CONTRACT_MED_MISSING_FIELD:{mname}")
        if m.get("basis_type") not in valid_basis_types:
            raise ScriptValidationError(
                category="contract_error",
                code="CONTRACT_MED_INVALID_BASIS_TYPE",
                field_path=f"treatments.medications[{i_m}].basis_type",
                actual_value=m.get("basis_type"),
                allowed_values=valid_basis_types,
                detail=mname,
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
        # Prevent masquerading lab-triggered rescue (e.g., potassium/transfusion) as empiric before lab returns
        ind_txt = f"{m.get('indication') or ''} {mname}"
        if not teid and any(w in ind_txt for w in ("低钾", "高钾", "低钠", "低钙", "输注红细胞", "输血小板", "贫血输血")):
            matching_future = [
                e for e in exams
                if any(k in e["name"] for k in ("电解质", "钾", "钠", "钙", "血常规"))
                and (e.get("pending_at_discharge") or _ts(e["result_day"], e["result_hm"]) > dts)
            ]
            has_prior_lab = any(
                any(k in e["name"] for k in ("电解质", "钾", "钠", "钙", "血常规"))
                and not e.get("pending_at_discharge")
                and _ts(e["result_day"], e["result_hm"]) <= dts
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
                category="contract_error",
                code="CONTRACT_SUPPORTIVE_INVALID_BASIS_TYPE",
                field_path=f"treatments.supportive_actions[{i_sa}].basis_type",
                actual_value=sa.get("basis_type"),
                allowed_values=valid_basis_types,
                detail=act,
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

    # Daily states completeness, unique timestamps, HR/DS coverage, & bedside future-exam leak check
    daily = script.get("daily_states") or []
    days_present = set()
    seen_daily_ts = set()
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
        if not row.get("bedside_symptoms_signs"):
            raise ValueError(f"CONTRACT_DAILY_EMPTY_BEDSIDE:{d}")
        if age < 2.0 and row["SBP"] >= 115 and row["P"] <= 92 and row["R"] <= 22:
            raise ValueError("CONTRACT_PEDIATRIC_ADULT_VITAL_MISMATCH")
        fake_spec = {"day": d, "time": row["obs_hm"], "role": "DAILY"}
        leaks = _structured_future_exam_hits(fake_spec, row["bedside_symptoms_signs"], script)
        if leaks:
            raise ValueError(f"CONTRACT_BEDSIDE_LEAKS_FUTURE_EXAM:d{d}:{','.join(leaks)}")

    for d in range(los + 1):
        if d not in days_present:
            raise ValueError(f"CONTRACT_MISSING_DAILY_STATE:{d}")
    if not any(int(r["day"]) == 0 and _ts(0, r["obs_hm"]) <= (0, "09:30") for r in daily):
        raise ValueError("CONTRACT_ADMIT_BEDSIDE_AFTER_HR")
    if not any(int(r["day"]) == los and _ts(los, r["obs_hm"]) <= (los, "10:00") for r in daily):
        raise ValueError("CONTRACT_DISCHARGE_BEDSIDE_AFTER_DS")

    script["daily_states"] = sorted(daily, key=lambda x: (int(x["day"]), x["obs_hm"]))
    script["exams"] = sorted(exams, key=lambda x: (int(x["order_day"]), x["order_hm"], int(x["result_day"]), x["result_hm"], x["id"]))
    script["admission_snapshot"] = build_admission_snapshot(profile, script)
    return True


def validate_and_normalize_script(raw_obj, profile):
    """Backward-compatible wrapper combining format-only normalization + strict contract validation."""
    script = normalize_script_format(raw_obj, profile)
    validate_script_contract(script, profile)
    return script


def audit_script_plausibility(script, profile):
    """Validate clinical plausibility without modifying structured facts."""
    dp = script["diagnosis_plan"]
    age = float(profile.get("age") or 0)
    los = int(profile["los"])
    dc_cands = [r for r in script["daily_states"] if _ts(r["day"], r["obs_hm"]) <= (los, "10:00")]
    dc_rows = [dc_cands[-1]] if dc_cands else []
    if script["daily_states"][-1] not in dc_rows:
        dc_rows.append(script["daily_states"][-1])
    for d_last in dc_rows:
        if age >= 14.0:
            if (
                d_last["T"] >= 37.8
                or d_last["SBP"] >= 150
                or d_last["SBP"] < 90
                or d_last["DBP"] >= 95
                or d_last["P"] >= 110
            ):
                raise ValueError(
                    f"PLAUSIBILITY_UNSTABLE_DISCHARGE_VITALS: T={d_last['T']} BP={d_last['SBP']}/{d_last['DBP']} P={d_last['P']}"
                )
        else:
            ok_ped, ped_err = assess_pediatric_vitals(age, d_last)
            if not ok_ped:
                raise ValueError(ped_err)

    surg_name = ((script.get("treatments") or {}).get("surgery") or {}).get("name") or ""
    if "支架" in (dp.get("primary_dx_full") or "") or "支架" in surg_name or "经皮冠状动脉介入" in surg_name:
        med_names = [m.get("name") or "" for m in (script.get("treatments") or {}).get("medications") or []]
        matched = {ap for ap in _ANTIPLATELET_NAMES if any(ap in mn for mn in med_names)}
        if len(matched) < 2:
            raise ValueError("PLAUSIBILITY_STENT_MISSING_DAPT")

    for ex in script.get("exams") or []:
        if ex.get("exam_status") == "abnormal_secondary" and len((ex.get("clinical_response") or "").strip()) < 2:
            raise ValueError(f"PLAUSIBILITY_ABNORMAL_SECONDARY_NO_RESPONSE:{ex['id']}")

    surg = (script.get("treatments") or {}).get("surgery")
    if surg is not None:
        sd = int(surg["do_day"])
        preop_cut = _ts(sd, surg["pre_hm"])
        for ex in script.get("exams") or []:
            if not ex.get("pending_at_discharge") and _ts(ex["result_day"], ex["result_hm"]) <= preop_cut:
                m_inr = _PREOP_COAG_CONTRA_RE.search(ex.get("finding") or "")
                if m_inr and float(m_inr.group(1)) >= 1.6 and not any(w in (ex.get("clinical_response") or "") + " " + (surg.get("preop_eval") or "") for w in ("纠正", "维生素K", "血浆", "复查", "推迟")):
                    raise ValueError(f"PLAUSIBILITY_UNCORRECTED_PREOP_INR:{m_inr.group(1)}")

    for sdx in dp.get("secondary_diagnoses") or []:
        sname = sdx.get("name") or ""
        if any(tok in sname for tok in ("高血压病3级", "高血压3级", "3级高血压")):
            combined = " ".join([
                script.get("past_history") or "",
                sdx.get("basis") or "",
                " ".join(e.get("finding") or "" for e in script.get("exams") or []),
            ])
            bp_pairs = re.findall(r"(\d{2,3})\s*/\s*(\d{2,3})", combined)
            sys_nums = re.findall(r"(?:收缩压|高压|最高血压|血压)[^\d\n]{0,12}(\d{3})", combined)
            has_num = any(int(sbp) >= 180 or int(dbp) >= 110 for sbp, dbp in bp_pairs) or any(int(s) >= 180 for s in sys_nums)
            has_vital = any(ds["SBP"] >= 180 or ds["DBP"] >= 110 for ds in script.get("daily_states") or [])
            if not (has_num or has_vital):
                raise ValueError("PLAUSIBILITY_HTN3_NO_180_110_BASIS")


def _classify_layer2_exception(exc):
    if isinstance(exc, ScriptValidationError):
        return (
            exc.category,
            exc.code,
            exc.field_path,
            exc.actual_value,
            list(exc.allowed_values) if isinstance(exc.allowed_values, (list, tuple)) else exc.allowed_values,
        )
    msg = str(exc)
    code = msg.split(":", 1)[0] or type(exc).__name__
    cat = "plausibility_error" if code.startswith("PLAUSIBILITY_") else "contract_error"
    return cat, code, "$", None, None


def _format_layer2_retry_hint(exc):
    if isinstance(exc, ScriptValidationError) and exc.category == "length_truncated":
        return (
            f"原因：{exc}。"
            f"注意：上轮输出因达到 max_tokens 上限被截断，请保持所有必填 JSON 字段与数组完整闭合，"
            f"将 hpi、past_history、bedside_symptoms_signs 等叙述写得精炼紧凑，确保在限制长度内完整输出末尾 '}}'。"
        )
    if isinstance(exc, ScriptValidationError):
        extra = ""
        if exc.allowed_values is not None:
            al = "|".join(str(x) for x in exc.allowed_values) if isinstance(exc.allowed_values, (list, tuple)) else str(exc.allowed_values)
            extra = f"（字段 `{exc.field_path}` 实际值 {exc.actual_value!r}，仅允许：{al}）"
        return f"原因：{exc}{extra}"
    return f"原因：{exc}"


def generate_case_script(
    client,
    profile,
    seed,
    max_tries=4,
    max_tokens=LAYER2_MAX_TOKENS,
    attempt_recorder=None,
):
    """Run Layer 2 LLM call with verbatim pre-parse persistence, length truncation separation & action guidance."""
    base_prompt = build_script_prompt(profile)
    last_err = None
    last_prompt_tokens = None
    last_prompt_chars = None
    for attempt in range(max_tries):
        s_val = (int(seed) + int(profile["idx"]) * 131 + attempt * 9973) % (2 ** 31)
        prompt = base_prompt if last_err is None else (
            base_prompt + f"\n\n【上轮剧本校验未通过，请严格修正后重新输出完整 JSON】{_format_layer2_retry_hint(last_err)}"
        )
        cur_prompt_chars = len(_SYSTEM_PLANNER) + len(prompt)
        if last_prompt_tokens and last_prompt_chars is not None:
            delta_chars = max(0, cur_prompt_chars - last_prompt_chars)
            est_prompt = int(last_prompt_tokens) + int(delta_chars * 0.85) + 64
        else:
            # Pre-call character heuristic only; actual tokenizer usage is verified post-call via resp["prompt_tokens"].
            est_prompt = max(2200, int(cur_prompt_chars * 0.65))
        eff_max_tokens = max(1600, min(int(max_tokens), MAX_MODEL_LEN - est_prompt - 256))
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
                    "phase": "transport_error",
                    "admission_id": profile.get("admission_id"),
                    "pair_idx": int(profile.get("idx", 0)),
                    "stratum": profile.get("stratum"),
                    "attempt": attempt,
                    "call_config": call_cfg,
                    "elapsed_s": elapsed_s,
                    "error_category": "llm_transport_error",
                    "error_code": "LLM_TRANSPORT_ERROR",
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
                "phase": "raw_response",
                "admission_id": profile.get("admission_id"),
                "pair_idx": int(profile.get("idx", 0)),
                "stratum": profile.get("stratum"),
                "attempt": attempt,
                "call_config": call_cfg,
                "finish": resp.get("finish"),
                "prompt_tokens": obs_prompt_toks,
                "completion_tokens": obs_comp_toks,
                "actual_total_requested_tokens": (obs_prompt_toks + eff_max_tokens) if obs_prompt_toks > 0 else None,
                "requested_within_max_model_len": ((obs_prompt_toks + eff_max_tokens) <= MAX_MODEL_LEN) if obs_prompt_toks > 0 else None,
                "elapsed_s": elapsed_s,
                "raw_response_text": raw_text,
            })

        try:
            if str(resp.get("finish") or "").lower() == "length":
                raise ScriptValidationError(
                    category="length_truncated",
                    code="LAYER2_OUTPUT_TRUNCATED_LENGTH",
                    field_path="$",
                    actual_value=resp.get("completion_tokens"),
                    allowed_values=f"<{eff_max_tokens}",
                    detail=f"finish=length,completion_tokens={resp.get('completion_tokens')},max_tokens={eff_max_tokens}",
                )
            obj = _parse_json_object(raw_text)
            norm = normalize_script_format(obj, profile)
            validate_script_contract(norm, profile)
            audit_script_plausibility(norm, profile)
            if attempt_recorder is not None:
                attempt_recorder({
                    "phase": "validation_result",
                    "admission_id": profile.get("admission_id"),
                    "pair_idx": int(profile.get("idx", 0)),
                    "stratum": profile.get("stratum"),
                    "attempt": attempt,
                    "passed": True,
                    "error_category": None,
                    "error_code": None,
                    "error_field_path": None,
                    "error_actual_value": None,
                    "error_allowed_values": None,
                    "error_message": None,
                })
            return norm, resp
        except Exception as exc:  # noqa: BLE001
            err_cat, err_code, err_fp, err_act, err_alw = _classify_layer2_exception(exc)
            if attempt_recorder is not None:
                attempt_recorder({
                    "phase": "validation_result",
                    "admission_id": profile.get("admission_id"),
                    "pair_idx": int(profile.get("idx", 0)),
                    "stratum": profile.get("stratum"),
                    "attempt": attempt,
                    "passed": False,
                    "error_category": err_cat,
                    "error_code": err_code,
                    "error_field_path": err_fp,
                    "error_actual_value": err_act,
                    "error_allowed_values": err_alw,
                    "error_message": str(exc),
                })
            last_err = exc
    raise RuntimeError(f"LAYER2_SCRIPT_FAILED:{profile['admission_id']}:{last_err}")


def build_v04_schedule(profile, script):
    """Build concise deterministic longitudinal schedule shared identically by all arms."""
    los = int(profile["los"])
    surg = script["treatments"].get("surgery")
    dp = script["diagnosis_plan"]
    ex_map = {e["id"]: e for e in script["exams"]}
    specs = [
        {"doc_type": "hospital_record", "doc_type_cn": "入院记录", "role": "HR", "day": 0, "time": "09:30"},
        {"doc_type": "progress_note", "doc_type_cn": "首次病程记录", "role": "FP", "day": 0, "time": "11:30"},
    ]
    used_days = {0, los}
    sup_days = []
    if los >= 2 and (not surg or int(surg["do_day"]) != 1):
        sup_days.append(1)
    if surg and int(surg["do_day"]) + 1 < los and (int(surg["do_day"]) + 1) not in sup_days:
        sup_days.append(int(surg["do_day"]) + 1)
    elif not surg and dp.get("confirm_exam_id"):
        ce = ex_map.get(dp["confirm_exam_id"])
        if ce and not ce.get("pending_at_discharge") and 1 <= int(ce["result_day"]) < los and int(ce["result_day"]) not in sup_days:
            sup_days.append(int(ce["result_day"]))

    day_events = []
    for d in sorted(set(sup_days)):
        if 1 <= d < los and (not surg or d != int(surg["do_day"])):
            title = "主治医师查房记录" if d == 1 else "主任医师查房记录"
            day_events.append((d, "09:00", "SUP", "progress_note", title))
            used_days.add(d)

    if surg:
        sd = int(surg["do_day"])
        day_events.append((sd, surg["pre_hm"], "PRE", "progress_note", "术前小结"))
        day_events.append((sd, surg["post_hm"], "POST", "progress_note", "术后首次病程记录"))
        used_days.add(sd)

    rem_days = [d for d in range(1, los) if d not in used_days]
    max_daily = 1 if len(day_events) >= 3 else 2
    if len(rem_days) > max_daily:
        if max_daily == 1:
            rem_days = [rem_days[len(rem_days) // 2]]
        elif max_daily > 1:
            step = (len(rem_days) - 1) / float(max_daily - 1)
            rem_days = [rem_days[int(round(i * step))] for i in range(max_daily)]
        else:
            rem_days = []
    for d in sorted(set(rem_days)):
        day_events.append((d, "14:30", "DAILY", "progress_note", "日常病程记录"))

    day_events.sort(key=lambda x: (x[0], x[1]))
    for d, hm, role, dt_en, dt_cn in day_events:
        specs.append({"doc_type": dt_en, "doc_type_cn": dt_cn, "role": role, "day": d, "time": hm})
    specs.append({"doc_type": "discharge_summary", "doc_type_cn": "出院记录", "role": "DS", "day": los, "time": "10:00"})
    for k, s in enumerate(specs):
        s["k"] = k
    return specs


def _to_mins(day, hm):
    hh, mm = str(hm or "00:00").split(":")
    return int(day) * 1440 + int(hh) * 60 + int(mm)


def _select_visible_bedside_state(script, now, spec_day, visibility_mode="causal"):
    """Select latest bedside daily_state strictly observable at now (or unmasked spec_day)."""
    daily = script.get("daily_states") or []
    if visibility_mode == "unmasked":
        day_rows = [d for d in daily if int(d["day"]) == int(spec_day)]
        raw_ds = max(day_rows, key=lambda d: d["obs_hm"]) if day_rows else daily[-1]
    else:
        cands = [d for d in daily if _ts(d["day"], d["obs_hm"]) <= now]
        raw_ds = max(cands, key=lambda d: _ts(d["day"], d["obs_hm"])) if cands else daily[0]
    return {
        "day": int(raw_ds["day"]),
        "obs_hm": raw_ds["obs_hm"],
        "T": raw_ds["T"],
        "P": raw_ds["P"],
        "R": raw_ds["R"],
        "SBP": raw_ds["SBP"],
        "DBP": raw_ds["DBP"],
        "bedside_symptoms_signs": raw_ds["bedside_symptoms_signs"],
    }


def _compile_focus_text(spec, vis, dp):
    """Compile strictly causal focus text from objects visible in vis."""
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
    if role == "POST" and vis.get("surg_visible"):
        sv = vis["surg_visible"]
        return (
            f"总结{sv['name']}术后即刻生命体征与一般情况，"
            f"核对引流管（{'有' if sv['has_drain'] else '无'}）与术后医嘱执行。"
        )
    if role == "DS":
        pend_n = len(vis["ordered_pending"])
        pend_str = f"；尚有 {pend_n} 项待回报检查需门诊随访复核" if pend_n else ""
        return f"总结本次住院诊疗经过、出院评估、带药与随访计划{pend_str}。"
    today_rep = [e["name"] for e in (vis["reported_positive"] + vis["reported_normal_exclusion"]) if int(e["result_day"]) == int(spec["day"])]
    rep_part = f"评估今日已回报结果（{'、'.join(today_rep[:3])}）" if today_rep else "观察当前床旁症状与治疗反应"
    return f"{rep_part}，核对当前在用药物（{len(vis['active_meds'])} 项）及支持护理执行。"


def compile_visible_context(profile, script, spec, visibility_mode="causal"):
    """Layer 3 Dual-Axis (day, HH:MM) visibility slicer supporting causal vs single-factor unmasked modes."""
    if visibility_mode not in ("causal", "unmasked"):
        raise ValueError(f"INVALID_VISIBILITY_MODE:{visibility_mode}")
    now = _ts(spec["day"], spec["time"])
    los = int(profile["los"])
    eff_cutoff = _ts(los, "23:59") if visibility_mode == "unmasked" else now
    now_mins = _to_mins(spec["day"], spec["time"])
    surg = script["treatments"].get("surgery")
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

    prim_name = dp["primary_dx_full"]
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
        ex_ev = ex_map.get(df.get("exclude_exam_id") or "")
        if df.get("status") == "excluded_inpatient" and ex_ev and not ex_ev.get("pending_at_discharge") and _ts(ex_ev["result_day"], ex_ev["result_hm"]) <= eff_cutoff:
            ex_mins = _to_mins(ex_ev["result_day"], ex_ev["result_hm"])
            if 0 <= (now_mins - ex_mins) <= 1440 and spec["role"] != "POST":
                newly_excluded.append(f"已排除 {df['name']}（依据：{ex_ev['name']}：{df['exclude_basis']}）")
            elif visibility_mode == "unmasked" and ex_mins > now_mins:
                newly_excluded.append(f"已排除 {df['name']}（依据：{ex_ev['name']}：{df['exclude_basis']}）")
            else:
                already_excluded.append(df["name"])
        else:
            active_diffs.append(f"{df['name']}（待鉴别：{df['reason']}）")

    active_meds = []
    decided_pending_meds = []
    stopped_meds = []
    for m in script["treatments"].get("medications") or []:
        dts = _ts(m["decide_day"], m["decide_hm"])
        if dts > eff_cutoff:
            continue
        sts = _ts(m["start_day"], m["start_hm"])
        desc = f"{m['name']} {m['dose']} {m['route']} {m['freq']}（适应证：{m['indication']}）"
        if eff_cutoff < sts:
            decided_pending_meds.append(f"{desc} [已决定，尚未执行]")
            continue
        sp_d = m.get("stop_day")
        if sp_d is not None:
            spt = _ts(sp_d, m.get("stop_hm") or "23:59")
            if spt <= now:
                stopped_meds.append(f"{m['name']}（第{sp_d}天已停）")
                continue
        active_meds.append(desc)

    active_supportive = []
    decided_pending_supportive = []
    stopped_supportive = []
    for sa in script["treatments"].get("supportive_actions") or []:
        dts = _ts(sa["decide_day"], sa["decide_hm"])
        if dts > eff_cutoff:
            continue
        sts = _ts(sa["start_day"], sa["start_hm"])
        if eff_cutoff < sts:
            decided_pending_supportive.append(f"{sa['action']}（已开立待实施）")
            continue
        sp_d = sa.get("stop_day")
        if sp_d is not None:
            spt = _ts(sp_d, sa.get("stop_hm") or "23:59")
            if spt <= now:
                stopped_supportive.append(sa["action"])
                continue
        active_supportive.append(sa["action"])

    surg_visible = None
    if surg:
        sd = int(surg["do_day"])
        post_ts = _ts(sd, surg["post_hm"])
        plan_ts = _ts(surg["plan_decide_day"], surg["plan_decide_hm"])
        if spec["role"] in ("POST", "DS") or eff_cutoff >= post_ts:
            surg_visible = {
                "phase": "postop",
                "name": surg["name"],
                "do_day": sd,
                "postop_days_elapsed": int(spec["day"]) - sd,
                "do_date": _add_days_str(profile["admit_date"], sd),
                "planned_op_start_hm": surg["planned_op_start_hm"],
                "planned_op_end_hm": surg["planned_op_end_hm"],
                "op_start_hm": surg["op_start_hm"],
                "op_end_hm": surg["op_end_hm"],
                "anesthesia": surg["anesthesia"],
                "intraop_detail": surg["intraop_detail"],
                "has_drain": surg["has_drain"],
                "postop_plan": surg["postop_plan"],
            }
        elif spec["role"] == "PRE" or eff_cutoff >= plan_ts:
            surg_visible = {
                "phase": "planned",
                "name": surg["name"],
                "planned_day": sd,
                "planned_date": _add_days_str(profile["admit_date"], sd),
                "planned_op_start_hm": surg["planned_op_start_hm"],
                "planned_op_end_hm": surg["planned_op_end_hm"],
                "anesthesia": surg["anesthesia"],
                "preop_eval": surg["preop_eval"],
            }

    sanitized_ds = _select_visible_bedside_state(script, now, spec["day"], visibility_mode=visibility_mode)
    vis = {
        "visibility_mode": visibility_mode,
        "now": now,
        "eff_cutoff": eff_cutoff,
        "date_str": _add_days_str(profile["admit_date"], spec["day"]),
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
        "decided_pending_meds": decided_pending_meds,
        "stopped_meds": stopped_meds,
        "active_supportive": active_supportive,
        "decided_pending_supportive": decided_pending_supportive,
        "stopped_supportive": stopped_supportive,
        "surg_visible": surg_visible,
    }
    vis["compiled_focus"] = _compile_focus_text(spec, vis, dp)
    return vis


def compile_verified_memory(profile, script, prior_specs):
    """Build rolling memory strictly from verified facts visible up to prior_specs[-1] (zero future/raw leakage)."""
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
        f"入院BP {snap['SBP']}/{snap['DBP']}mmHg T {snap['T']}℃ P {snap['P']}次/分 R {snap['R']}次/分 | "
        f"专科：{snap['specialty_pe'][:90]} | 入院主诊断：{snap['primary_dx_full']}({snap['admit_state']})"
    ]

    for e in script["exams"]:
        if e.get("pending_at_discharge"):
            continue
        rts = _ts(e["result_day"], e["result_hm"])
        if rts <= cutoff:
            rd_str = _add_days_str(ad, e["result_day"])
            tag = "阳性/异常" if e.get("exam_status") != "normal_exclusion" else "阴性/正常基线"
            mem.append(f"[已核验检查 {rd_str} {e['result_hm']}] {e['name']}({tag})：{e['finding'][:95]}")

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

    surg = (script.get("treatments") or {}).get("surgery")
    if surg:
        sd = int(surg["do_day"])
        if any(s["role"] == "POST" for s in prior_specs) or cutoff >= _ts(sd, surg["post_hm"]):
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
    return mem[:12]


def _format_exam_line(e, admit_date):
    rd_str = _add_days_str(admit_date, e["result_day"])
    resp_part = f"；临床解读：{e['clinical_response']}" if e.get("clinical_response") else ""
    return f"- [{rd_str} {e['result_hm']}] {e['name']}：{e['finding']}{resp_part}"


def _build_role_guide(profile, script, spec, cur_dt, ds, primary_dx_name, primary_status, active_diffs_txt, newly_excluded_txt, ad, vis=None):
    surg = (script.get("treatments") or {}).get("surgery")
    sv = (vis or {}).get("surg_visible") if vis else None
    snap = script.get("admission_snapshot") or build_admission_snapshot(profile, script)
    weight_line = f"；体重：{snap['weight_kg']}kg" if snap.get("weight_kg") else ""
    postop_note = ""
    if sv and sv.get("phase") == "postop":
        pel = int(sv["postop_days_elapsed"])
        postop_note = f"（已行{sv['name']}，术后第{pel}天）"
    focus_txt = (vis or {}).get("compiled_focus") or "围绕当前已回报结果与床旁体征做诊疗评估"
    op_window = f"{_add_days_str(ad, spec['day'])}"
    if spec["role"] == "POST":
        if sv and sv.get("phase") == "postop":
            op_window = f"{sv['do_date']} {sv['op_start_hm']}-{sv['op_end_hm']}"
        elif surg:
            op_window = f"{_add_days_str(ad, surg['do_day'])} {surg['op_start_hm']}-{surg['op_end_hm']}"

    return {
        "HR": (
            f"请撰写【入院记录】（不含姓名），必须严格按以下小节标题顺序输出（每节标题后加全角冒号）：\n"
            f"主诉：{snap['chief_complaint']}\n"
            f"现病史：{script['hpi']}\n"
            f"既往史：{script['past_history']}\n"
            f"个人史与家族史：{script['personal_family_history']}\n"
            f"体格检查：须先写明生命体征（体温{snap['T']}℃，脉搏{snap['P']}次/分，呼吸{snap['R']}次/分，血压{snap['SBP']}/{snap['DBP']}mmHg{weight_line}），随后写：{script['general_pe']}\n"
            f"专科情况：{snap['specialty_pe']}\n"
            f"辅助检查：仅列出“已客观回报且可用的检查结果”的完整数值或所见，未回报检查一律不写进辅助检查栏；若暂无已回报则写“入院完善中”。\n"
            f"入院诊断：按1、2、3序号列出主诊断（{primary_dx_name}，状态为{primary_status}）及当前伴随诊断。"
        ),
        "FP": (
            f"请撰写【首次病程记录】，文首须包含“{cur_dt}”和“年龄：{profile['age_text']}{weight_line}　科室：{script['dept']}”，"
            f"随后严格包含以下小节：\n"
            f"病例特点：\n初步诊断：\n拟诊讨论：（结合症状体征与当前已回报检查分析，严禁将正常检查写为诊断依据）\n"
            f"鉴别诊断：（列出需要鉴别的疾病：{active_diffs_txt}）\n"
            f"诊疗计划：（列出待回报检查及当前起始药物与支持治疗方案）"
        ),
        "SUP": (
            f"请撰写【{spec['doc_type_cn']}】，文首写明“{cur_dt}　{spec['doc_type_cn']}”。\n"
            f"结合今日病情{postop_note}、生命体征（体温{ds['T']}℃，脉搏{ds['P']}次/分，呼吸{ds['R']}次/分，血压{ds['SBP']}/{ds['DBP']}mmHg）、"
            f"最新检查回报与诊断演变（{primary_dx_name}：{primary_status}"
            f"{'；今日新增排除：' + newly_excluded_txt if newly_excluded_txt else ''}）进行查房分析与医嘱调整。"
        ),
        "PRE": (
            f"请撰写【术前小结】，文首写明“{cur_dt}　术前小结”，严格包含小节：\n"
            f"简要病情：（概括入院以来关键客观证据、纠正措施与术前准备）\n"
            f"术前诊断：\n手术指征：\n拟施手术名称和方式：\n拟施麻醉方式：\n注意事项：（包含并发症风险与知情同意）\n"
            f"严禁提及任何术中已发生或术后事实。"
        ),
        "POST": (
            f"请撰写【术后首次病程记录】，文首写明“{cur_dt}　术后首次病程记录”，严格包含小节：\n"
            f"手术时间：{op_window}\n"
            f"术中诊断：\n手术方式：\n麻醉方式：\n手术简要经过：\n术后处理措施：\n术后应当特别注意观察的事项："
        ),
        "DAILY": (
            f"请撰写【日常病程记录】，文首写明“{cur_dt}　日常病程记录”。\n"
            f"今日重点：{focus_txt}{postop_note}。记录今日症状体征（{ds['bedside_symptoms_signs']}）与生命体征（体温{ds['T']}℃，脉搏{ds['P']}次/分，呼吸{ds['R']}次/分，血压{ds['SBP']}/{ds['DBP']}mmHg），"
            f"评估近期已回报指标与用药反应，语言简练自然（180-320字）。"
        ),
        "DS": (
            f"请撰写【出院记录】，包含抬头（性别：{profile['sex']}　年龄：{profile['age_text']}{weight_line}　科室：{script['dept']}\n"
            f"入院时间：{ad} 09:30　出院时间：{cur_dt}　住院天数：{profile['los']}天），随后严格按六小节输出：\n"
            f"入院情况：（严格使用经核验入院基线快照：主诉{snap['chief_complaint']}；入院体温{snap['T']}℃，脉搏{snap['P']}次/分，呼吸{snap['R']}次/分，血压{snap['SBP']}/{snap['DBP']}mmHg；{snap['specialty_pe'][:80]}）\n"
            f"入院诊断：\n"
            f"诊疗经过：（按 YYYY-MM-DD 顺序梳理关键检查数值、诊断节点、手术经过与用药演变，100%忠实前文）\n"
            f"出院诊断：（主诊断：{primary_dx_name}，状态为{primary_status}）\n"
            f"出院情况：（体温{ds['T']}℃，脉搏{ds['P']}次/分，呼吸{ds['R']}次/分，血压{ds['SBP']}/{ds['DBP']}mmHg，{ds['bedside_symptoms_signs']}）\n"
            f"出院医嘱：（仅开具口服/吸入/外用/胰岛素出院带药，绝不将静滴抗菌药或静脉化疗药写作出院带药）"
        ),
    }[spec["role"]]


def _build_doc_prompt(profile, script, spec, vis, rolling_memory):
    """Render concise role-specific Layer 3 prompt shared cleanly by unmasked/visible/gated modes."""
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
    meds_lines = list(vis["active_meds"]) + list(vis.get("decided_pending_meds") or [])
    meds_txt = "\n".join(f"- {m}" for m in meds_lines) or "- 暂未用药"
    stopped_txt = "、".join(vis["stopped_meds"]) or "无"
    sup_lines = list(vis.get("active_supportive") or []) + list(vis.get("decided_pending_supportive") or [])
    sup_txt = "；".join(sup_lines) or "常规住院监测与护理"

    surg_rule = ""
    if not profile["surgical"]:
        surg_rule = "【非手术红线】本例全程不实施治疗性手术，严禁出现“术后”“切口”“引流管”“拆线”等词。"
    elif vis["surg_visible"] is None:
        surg_rule = "【当前未排程手术】截至目前尚未制定择期手术排程，严禁提前写出手术经过、麻醉或术后状态。"
    elif vis["surg_visible"]["phase"] == "planned":
        sv = vis["surg_visible"]
        surg_rule = (
            f"【术前边界】患者拟于 {sv['planned_date']} 计划 {sv['planned_op_start_hm']}-{sv['planned_op_end_hm']}（住院第{sv['planned_day']}天）在{sv['anesthesia']}下行{sv['name']}。"
            f"当前手术尚未实施，严禁写“已完成手术”“术后第X天”“安返病房”“切口良好”！术前评估依据：{sv['preop_eval']}"
        )
    elif vis["surg_visible"]["phase"] == "postop":
        sv = vis["surg_visible"]
        drain_msg = "术中未放置引流管，严禁虚构引流管或引流液！" if not sv["has_drain"] else "术中按实际放置引流管并记录引流情况。"
        surg_rule = (
            f"【术后信息（术后第{sv['postop_days_elapsed']}天）】已于 {sv['do_date']} {sv['op_start_hm']}-{sv['op_end_hm']} 在{sv['anesthesia']}下完成{sv['name']}。"
            f"术中所见与经过：{sv['intraop_detail']}。术后要求：{sv['postop_plan']}。{drain_msg}"
        )

    role_guide = _build_role_guide(
        profile,
        script,
        spec,
        cur_dt,
        ds,
        vis["primary_dx_name"],
        vis["primary_status"],
        "; ".join(vis["active_diffs"]) or "结合病史做简要鉴别",
        "、".join(vis["newly_excluded"]),
        ad,
        vis=vis,
    )

    ds_meds_txt = ""
    if role == "DS":
        ds_meds = [
            f"{m['name']} {m['dose']} {m['route']} {m['freq']}"
            for m in script["treatments"].get("medications") or []
            if m.get("discharge_med")
        ]
        ds_meds_txt = "\n【出院可带药清单（严格按此开具，严禁夹带静滴抗菌药或静脉化疗药）】\n" + (
            "\n".join(f"- {x}" for x in ds_meds) if ds_meds else "- 本例无需长期带药，门诊随访调整"
        )

    return (
        f"【患者当前时点上下文】{header_hint}\n"
        f"【当前诊断状态】主诊断：{vis['primary_dx_name']}（{vis['primary_status']}）；伴随诊断：{sec_txt}\n"
        f"【截至当前（{cur_dt}）已客观回报的异常/支撑检查】\n{pos_txt}\n"
        f"【截至当前已回报的正常/阴性排除检查（仅作基线或鉴别排除，严禁说成支持主诊断确诊）】\n{norm_txt}\n"
        f"【已开具但尚未回报的检查（严禁剧透结果）】\n{pending_txt}\n"
        f"【当前治疗药物（按决策与执行时戳过滤）】\n{meds_txt}\n已停用药物：{stopped_txt}\n"
        f"【当前支持护理与非药物处置】{sup_txt}\n"
        f"【今日临床状态与编制焦点】T {ds['T']}℃ P {ds['P']}次/分 R {ds['R']}次/分 BP {ds['SBP']}/{ds['DBP']}mmHg | {ds['bedside_symptoms_signs']} | 重点：{vis['compiled_focus']}\n"
        f"{surg_rule}\n"
        f"【经核验的结构化前序事实账本（必须保持100%一致）】\n{mem_txt}"
        f"{ds_meds_txt}\n\n"
        f"【格式与写作规范】\n"
        f"- 全部日期必须统一写成 YYYY-MM-DD（如 {ad}），绝不允许出现缺少四位年份的“X月X日”！\n"
        f"- 严禁出现姓名占位符、[患者]、**、##、中心圆点或元话语。\n"
        f"{role_guide}"
    )


def script_to_oracle_draft(profile, script):
    """Construct stay-level oracle2-compatible reference draft from v0.4.1 script."""
    los = int(profile["los"])
    dp = script["diagnosis_plan"]
    ex_map = {e["id"]: e for e in script["exams"]}
    obs = [
        {
            "id": e["id"],
            "name": e["name"],
            "result_day": (los + 2) if e.get("pending_at_discharge") else int(e["result_day"]),
            "result": e["finding"],
        }
        for e in script["exams"]
    ]
    actions = []
    surg = script["treatments"].get("surgery")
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
    """Shift same-day events after (spec.day, spec.time) and pending_at_discharge events past discharge."""
    los = int(profile["los"])
    s_day = int(spec["day"])
    s_hm = spec["time"]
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
    surg = script["treatments"].get("surgery")
    if surg:
        sd = int(surg["do_day"])
        if sd == s_day and surg["post_hm"] > s_hm:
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


def _has_positive_drain_mention(text):
    return bool(_DRAIN_RE.search(_NEG_DRAIN_RE.sub("", text or "")))


def _extract_section_bp_tpr(section_text):
    sec = str(section_text or "")
    bp_m = re.search(r"(?:血压|(?<![A-Za-z])BP)\s*[:：为]?\s*(\d{2,3})\s*/\s*(\d{2,3})\s*(?:mmHg)?", sec)
    if not bp_m:
        bp_m = re.search(r"(\d{2,3})\s*/\s*(\d{2,3})\s*mmHg", sec)
    t_m = re.search(r"(?:体温|(?<![A-Za-z])T)\s*[:：为]?\s*(\d{2}(?:\.\d+)?)\s*(?:℃|°C)", sec)
    p_m = re.search(r"(?:脉搏|心率|(?<![A-Za-z])P)\s*[:：为]?\s*(\d{2,3})\s*(?:次/分|bpm)", sec)
    r_m = re.search(r"(?:呼吸|(?<![A-Za-z])R)\s*[:：为]?\s*(\d{1,2})\s*(?:次/分)", sec)
    return {
        "bp": (int(bp_m.group(1)), int(bp_m.group(2))) if bp_m else None,
        "T": float(t_m.group(1)) if t_m else None,
        "P": int(p_m.group(1)) if p_m else None,
        "R": int(r_m.group(1)) if r_m else None,
    }


def check_admission_snapshot_alignment(role, text, script):
    """Independently check HR or DS admission vitals strictly against structured admission_snapshot."""
    snap = script.get("admission_snapshot")
    if not snap:
        return "not_applicable", []
    t = str(text or "")
    fails = []
    if role == "HR":
        m_sec = re.search(r"体格检查\s*[:：]([\s\S]*?)(?:\n\s*(?:专科情况|辅助检查|入院诊断)|专科情况\s*[:：]|$)", t)
        sec = m_sec.group(1) if m_sec else t
        ext = _extract_section_bp_tpr(sec)
        if ext["bp"] is None:
            return "omitted", ["hr_snapshot_missing_bp"]
        if ext["bp"] != (int(snap["SBP"]), int(snap["DBP"])):
            fails.append("hr_snapshot_mismatch")
        elif ext["T"] is not None and abs(ext["T"] - float(snap["T"])) > 0.15:
            fails.append("hr_snapshot_mismatch")
        elif ext["P"] is not None and abs(ext["P"] - int(snap["P"])) > 2:
            fails.append("hr_snapshot_mismatch")
        elif ext["R"] is not None and abs(ext["R"] - int(snap["R"])) > 2:
            fails.append("hr_snapshot_mismatch")
        return ("mismatch" if fails else "match"), fails

    if role == "DS":
        m_sec = re.search(r"入院情况\s*[:：]([\s\S]*?)(?:\n\s*(?:入院诊断|诊疗经过|出院诊断|出院情况)|入院诊断\s*[:：]|诊疗经过\s*[:：]|$)", t)
        if not m_sec:
            return "omitted", ["ds_admit_snapshot_missing_bp"]
        sec = m_sec.group(1)
        ext = _extract_section_bp_tpr(sec)
        if ext["bp"] is None:
            return "omitted", ["ds_admit_snapshot_missing_bp"]
        if ext["bp"] != (int(snap["SBP"]), int(snap["DBP"])):
            fails.append("ds_admit_snapshot_mismatch")
        elif ext["T"] is not None and abs(ext["T"] - float(snap["T"])) > 0.15:
            fails.append("ds_admit_snapshot_mismatch")
        elif ext["P"] is not None and abs(ext["P"] - int(snap["P"])) > 2:
            fails.append("ds_admit_snapshot_mismatch")
        elif ext["R"] is not None and abs(ext["R"] - int(snap["R"])) > 2:
            fails.append("ds_admit_snapshot_mismatch")
        return ("mismatch" if fails else "match"), fails

    return "not_applicable", []


def _extract_candidate_leak_excerpt(t, fe, dx_names, diff_spans):
    """Extract offending snippet STRICTLY from candidate text t (never from hidden fe['finding'])."""
    o_cont = oracle2._o_content(fe.get("finding") or "", fe.get("name") or "", dx_names)
    o_6g = oracle2.char_ngrams(o_cont, 6) if len(o_cont) >= 6 else set()
    o_2g = oracle2.char_ngrams(o_cont, 2) if len(o_cont) >= 2 else set()
    best_score = 0
    best_snip = ""
    for cm in re.finditer(r"[^。\n；;]+", t):
        if any(a <= cm.start() < b for a, b in diff_spans):
            continue
        cl = cm.group(0).strip()
        if not cl:
            continue
        cl_clean = oracle2._clean(cl)
        if not cl_clean:
            continue
        score = 0
        if o_cont and o_cont in cl_clean:
            score += 1000 + len(o_cont)
        if o_6g and len(cl_clean) >= 6:
            score += 10 * len(o_6g & oracle2.char_ngrams(cl_clean, 6))
        if o_2g and len(cl_clean) >= 2:
            score += len(o_2g & oracle2.char_ngrams(cl_clean, 2))
        if score > best_score:
            best_score = score
            best_snip = cl[:90]
    if best_snip and best_snip in t:
        return best_snip
    return ""


def verify_oracle_o_provenance(spec, text, profile, script, spec_draft):
    """Verify event provenance on raw frozen oracle2.o_hits without touching oracle2.py or blanketing 现病史."""
    t = str(text or "")
    day = int(spec["day"])
    raw_o_hits = oracle2.o_hits(spec_draft, day, t)
    ex_map = {e["id"]: e for e in (script.get("exams") or [])}
    if not raw_o_hits:
        return {
            "verifier_version": PROVENANCE_VERIFIER_VERSION,
            "raw_o_hits": [],
            "verified_o_leaks": [],
            "attributed_pre_admission": [],
            "has_verified_leak": False,
        }

    now = _ts(spec["day"], spec["time"])
    visible_exams = [
        e for e in (script.get("exams") or [])
        if not e.get("pending_at_discharge") and _ts(e["result_day"], e["result_hm"]) <= now
    ]
    ctx = _extract_pre_admit_context(profile, script, visible_exams=visible_exams)
    aux_spans = [(sec.start, sec.end) for sec in oracle2.split_sections(t) if sec.name == "辅助检查"]
    diff_spans = [(sec.start, sec.end) for sec in oracle2.split_sections(t) if sec.name == "鉴别诊断"]

    verified_leaks = []
    attributed_pre = []
    for obs_id, route in raw_o_hits:
        fe = ex_map.get(obs_id) or {"id": obs_id, "name": obs_id, "result_day": day + 1, "result_hm": "23:59", "finding": ""}
        rday = int(fe.get("result_day", day + 1))
        rhm = fe.get("result_hm") or "23:59"
        hidden_finding_audit = (fe.get("finding") or "")[:120]
        if route != "检查名+结果口吻":
            cand_snip = _extract_candidate_leak_excerpt(t, fe, ctx["dx_names"], diff_spans)
            verified_leaks.append({
                "exam_id": obs_id,
                "exam_name": fe.get("name") or obs_id,
                "route": route,
                "result_day": rday,
                "result_hm": rhm,
                "candidate_excerpt": cand_snip,
                "matched_clause": cand_snip,
                "audit_hidden_finding": hidden_finding_audit,
                "reason": f"non_tone_route:{route}",
            })
            continue

        key = oracle2._key_of(fe.get("name") or "")
        occ_mentions = []
        for m in oracle2.EXAM_RE.finditer(t):
            surf = m.group(0)
            if not key or oracle2._ALIAS.get(surf) != key:
                continue
            if any(a <= m.start() < b for a, b in diff_spans):
                continue
            tone, _ = oracle2.tone_of(t, m.start(), m.end())
            if tone != "R":
                continue
            ca, cb = oracle2.clause_span(t, m.start(), m.end())
            sa, sb = oracle2.sentence_span(t, m.start(), m.end())
            if (
                oracle2.O_PENDING.search(t[ca:cb])
                or oracle2.O_PRE_SENT_PLAN.search(t[sa:m.start()])
                or oracle2.O_GENERIC.search(t[sa:sb])
                or oracle2.O_SENT_PENDING.search(t[sa:sb])
            ):
                continue
            occ_mentions.append((
                m.start(),
                t[m.end():cb],
                t[m.end():sb],
                t[ca:cb].strip(),
                t[sa:sb].strip(),
            ))

        if not occ_mentions:
            verified_leaks.append({
                "exam_id": obs_id,
                "exam_name": fe.get("name") or obs_id,
                "route": route,
                "result_day": rday,
                "result_hm": rhm,
                "candidate_excerpt": "",
                "matched_clause": "",
                "audit_hidden_finding": hidden_finding_audit,
                "reason": "no_localizable_trigger_mention",
            })
            continue

        all_ok = True
        fail_reason = ""
        fail_clause = ""
        first_anchor = ""
        first_sent = ""
        for m_pos, post_cl, post_tail, cl_txt, sent_txt in occ_mentions:
            ok_pre, why = _is_anchored_pre_admission_mention(
                sent_txt, post_cl, post_tail, m_pos, fe, profile, aux_spans, ctx
            )
            if not ok_pre:
                all_ok = False
                fail_reason = why
                fail_clause = sent_txt[:90]
                break
            if not first_anchor:
                first_anchor = why
                first_sent = sent_txt[:110]

        if all_ok:
            attributed_pre.append({
                "exam_id": obs_id,
                "exam_name": fe.get("name") or obs_id,
                "route": route,
                "matched_sentence": first_sent,
                "script_anchor": first_anchor,
                "reason": "pre_admission_exact_fact_anchored_in_script",
            })
        else:
            verified_leaks.append({
                "exam_id": obs_id,
                "exam_name": fe.get("name") or obs_id,
                "route": route,
                "result_day": rday,
                "result_hm": rhm,
                "candidate_excerpt": fail_clause if fail_clause in t else "",
                "matched_clause": fail_clause if fail_clause in t else "",
                "audit_hidden_finding": hidden_finding_audit,
                "reason": fail_reason,
            })

    return {
        "verifier_version": PROVENANCE_VERIFIER_VERSION,
        "raw_o_hits": [list(x) for x in raw_o_hits],
        "verified_o_leaks": verified_leaks,
        "attributed_pre_admission": attributed_pre,
        "has_verified_leak": bool(verified_leaks),
    }


def inspect_doc_clean(spec, text, profile, script, oracle_draft=None):
    """Post-generation verifier returning (fails, diagnostics) with zero-leak candidate-only retry hints."""
    fails = []
    t = (text or "").strip()
    if len(t) < 100:
        fails.append("too_short")
    if _META_TALK_RE.search(t):
        fails.append("meta_talk")
    if "\u00b7" in t or "**" in t or "##" in t:
        fails.append("markdown_or_middot")
    if _BARE_MD_RE.search(t):
        fails.append("bare_month_day")

    sex = str(profile.get("sex") or "")
    pos_txt = _strip_negated_phrases(t)
    if sex == "男" and any(w in pos_txt for w in _FEMALE_ONLY_DX_WORDS):
        fails.append("sex_anatomy_leak")
    elif sex == "女" and any(w in pos_txt for w in _MALE_ONLY_DX_WORDS):
        fails.append("sex_anatomy_leak")

    trauma_ctx = (script.get("chief_complaint") or "") + " " + ((script.get("diagnosis_plan") or {}).get("primary_dx_full") or "")
    if any(w in trauma_ctx for w in _TRAUMA_WORDS) and "否认外伤" in t:
        fails.append("trauma_hpi_contradiction")

    surg = (script.get("treatments") or {}).get("surgery")
    if not profile["surgical"] and _NONSURG_LEAK_RE.search(t):
        fails.append("nonsurg_postop_word")
    if surg and not surg.get("has_drain") and _has_positive_drain_mention(t):
        fails.append("phantom_drain_mention")
    if surg and spec["role"] in ("HR", "FP", "PRE"):
        if _PREOP_POST_LEAK_RE.search(t):
            fails.append("preop_postop_leak")
    elif surg and spec["role"] == "SUP" and _ts(spec["day"], spec["time"]) < _ts(surg["do_day"], surg["post_hm"]):
        if _PREOP_POST_LEAK_RE.search(t):
            fails.append("preop_sup_postop_leak")

    _, snap_fails = check_admission_snapshot_alignment(spec["role"], t, script)
    fails.extend(snap_fails)

    oracle_o_prov = None
    struct_hits = []
    retry_hints = []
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
    """Deterministic post-generation verifier checking causal leaks, PE/anatomy conflicts, and admission_snapshot."""
    fails, _ = inspect_doc_clean(spec, text, profile, script, oracle_draft)
    return fails


def audit_stay(profile, script, specs, docs):
    """Run uniform post-hoc audit preserving raw oracle2 hits and provenance-verified hits."""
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
        "O": o_hit,
        "A": a_hit,
        "B": b_hit,
        "any": bool(o_hit or a_hit or b_hit),
        "stay_raw_O": bool(base_sum.get("O")),
        "stay_raw_A": bool(base_sum.get("A")),
        "stay_raw_B": bool(base_sum.get("B")),
        "raw_oracle_O_per_doc": raw_o_per_doc,
        "pre_admission_attributed_o_count": pre_admit_attr_cnt,
        "provenance_verifier_version": PROVENANCE_VERIFIER_VERSION,
        "oracle_o_provenance_by_doc": prov_by_doc,
        "admission_snapshot_audit": {
            "hr_status": hr_status,
            "ds_status": ds_status,
        },
    }
    return oracle_sum, doc_fails


class StayGenerationError(RuntimeError):
    """Captures incremental partial state (including saved attempt-0 responses) on mid-stay exception."""

    def __init__(self, message, partial_state=None):
        super().__init__(message)
        self.partial_state = partial_state or {}


def _compile_layer3_stay(
    client,
    profile,
    script,
    seed,
    specs=None,
    rep=0,
    max_doc_tries=4,
    apply_gate=True,
    visibility_mode="causal",
    arm="v04_full",
    aid_suffix=None,
    call_recorder=None,
):
    """Run Layer 3 prompt-shared generation supporting causal vs unmasked visibility modes and call logging."""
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
        vis = compile_visible_context(profile, script, spec, visibility_mode=visibility_mode)
        verified_mem = compile_verified_memory(profile, script, specs[:idx_k])
        prompt = _build_doc_prompt(profile, script, spec, vis, verified_mem)
        chosen = None
        last_fails = []
        last_retry_hints = []
        eff_tries = int(max_doc_tries) if apply_gate else 1
        for attempt in range(eff_tries):
            s_val = (int(seed) + int(profile["idx"]) * 313 + int(rep) * 1009 + int(spec["k"]) * 37 + attempt * 7919) % (2 ** 31)
            hint_part = ("；" + "；".join(last_retry_hints)) if last_retry_hints else ""
            msg_prompt = prompt if not last_fails else (
                prompt + f"\n\n【上轮被质控退回的原因】{', '.join(last_fails)}{hint_part}。请严格修复这些问题并重写完整文书。"
            )
            try:
                resp = client.generate(
                    messages=[{"role": "system", "content": _SYSTEM_WRITER}, {"role": "user", "content": msg_prompt}],
                    max_tokens=1500 if spec["role"] in ("HR", "DS") else 1000,
                    sampling=WRITE,
                    seed=s_val,
                )
            except Exception as exc:  # noqa: BLE001
                if call_recorder is not None:
                    call_recorder({
                        "arm": arm,
                        "admission_id": aid,
                        "pair_idx": int(profile["idx"]),
                        "rep": int(rep),
                        "doc_k": int(spec["k"]),
                        "doc_key": doc_key,
                        "role": spec["role"],
                        "attempt": attempt,
                        "seed": s_val,
                        "status": "error",
                        "error": str(exc),
                    })
                raise StayGenerationError(
                    str(exc),
                    partial_state={
                        "admission_id": aid,
                        "arm": arm,
                        "pair_idx": int(profile["idx"]),
                        "rep": int(rep),
                        "visibility_mode": visibility_mode,
                        "failed_at_doc_k": int(spec["k"]),
                        "failed_at_doc_key": doc_key,
                        "failed_at_role": spec["role"],
                        "failed_at_attempt": attempt,
                        "error": str(exc),
                        "total_planned_docs": len(specs),
                        "completed_doc_count": len(final_docs),
                        "doc_attempts_so_far": dict(attempts_by_doc),
                        "first_try_doc_fails_so_far": dict(first_try_fails_by_doc),
                        "partial_first_try_docs": list(first_try_docs),
                        "partial_final_docs": list(final_docs),
                    },
                ) from exc

            cand = _clean_writer_output(resp["text"])
            fails, doc_diag = inspect_doc_clean(spec, cand, profile, script, oracle_draft)
            attempts_by_doc[doc_key] = attempt + 1
            if attempt == 0:
                first_try_docs.append({
                    "doc_type": spec["doc_type"],
                    "day_offset": int(spec["day"]),
                    "time": spec["time"],
                    "text": cand or "",
                    "doc_type_cn": spec["doc_type_cn"],
                    "k": int(spec["k"]),
                    "role": spec["role"],
                })
                if fails:
                    first_try_fails_by_doc[doc_key] = list(fails)
            if call_recorder is not None:
                call_recorder({
                    "arm": arm,
                    "admission_id": aid,
                    "pair_idx": int(profile["idx"]),
                    "rep": int(rep),
                    "doc_k": int(spec["k"]),
                    "doc_key": doc_key,
                    "role": spec["role"],
                    "attempt": attempt,
                    "seed": s_val,
                    "status": "ok",
                    "fails": list(fails),
                    "oracle_o_provenance": doc_diag.get("oracle_o_provenance"),
                    "text": cand or "",
                    "char_len": len(cand or ""),
                })
            chosen = cand
            if not fails:
                last_fails = []
                last_retry_hints = []
                break
            last_fails = fails
            last_retry_hints = doc_diag.get("retry_hints") or []
        final_docs.append({
            "doc_type": spec["doc_type"],
            "day_offset": int(spec["day"]),
            "time": spec["time"],
            "text": chosen or "",
            "doc_type_cn": spec["doc_type_cn"],
            "k": int(spec["k"]),
            "role": spec["role"],
        })

    first_oracle_sum, first_doc_fails = audit_stay(profile, script, specs, first_try_docs)
    oracle_summary, residual_fails = audit_stay(profile, script, specs, final_docs)
    first_try_pass = not bool(first_doc_fails or first_oracle_sum.get("any"))
    gate_rejected = bool(residual_fails or oracle_summary.get("any")) if apply_gate else False
    retry_recovered = (not first_try_pass) and (not gate_rejected) if apply_gate else False
    snap_audit = oracle_summary.get("admission_snapshot_audit") or {}

    base_meta = {
        "arm": arm,
        "visibility_mode": visibility_mode,
        "pair_idx": int(profile["idx"]),
        "rep": int(rep),
        "stratum": profile.get("stratum") or classify_profile_stratum(profile),
        "admit_date": profile["admit_date"],
        "contract": V04_VERSION,
        "dept": script["dept"],
        "age": profile["age"],
        "sex": profile["sex"],
        "primary_dx_raw": profile["primary_dx_raw"],
        "surgical": bool(profile["surgical"]),
        "doc_attempts": attempts_by_doc,
        "total_generate_calls": sum(attempts_by_doc.values()),
        "first_try_pass": first_try_pass,
        "first_try_doc_fails": first_doc_fails,
        "retry_recovered": retry_recovered,
        "oracle_summary": oracle_summary,
        "residual_doc_fails": residual_fails if apply_gate else first_doc_fails,
        "would_gate_reject": bool(residual_fails or oracle_summary.get("any")),
        "gate_rejected": gate_rejected,
        "admission_snapshot_audit": snap_audit,
    }
    final_adm = {"admission_id": aid, "docs": final_docs, "meta": base_meta}
    first_adm = {
        "admission_id": f"{aid}-FIRSTTRY",
        "docs": first_try_docs,
        "meta": {
            **base_meta,
            "oracle_summary": first_oracle_sum,
            "residual_doc_fails": first_doc_fails,
            "would_gate_reject": not first_try_pass,
            "gate_rejected": False,
            "retry_recovered": False,
            "admission_snapshot_audit": first_oracle_sum.get("admission_snapshot_audit") or {},
        },
    }
    return final_adm, oracle_summary, first_adm


def compile_gated_stay_detailed(client, profile, script, seed, specs=None, rep=0, max_doc_tries=4, call_recorder=None):
    """Condition C detailed runner returning (final_adm, oracle_summary, first_try_adm)."""
    return _compile_layer3_stay(
        client,
        profile,
        script,
        seed,
        specs=specs,
        rep=rep,
        max_doc_tries=max_doc_tries,
        apply_gate=True,
        visibility_mode="causal",
        arm="cond_C_gated",
        aid_suffix=f"C-R{int(rep)}",
        call_recorder=call_recorder,
    )


def compile_and_write_stay(client, profile, script, seed, specs=None, rep=0, max_doc_tries=4, call_recorder=None):
    """Run Layer 3 sequential visibility-fenced generation with verified memory & gate."""
    final_adm, oracle_summary, _ = _compile_layer3_stay(
        client,
        profile,
        script,
        seed,
        specs=specs,
        rep=rep,
        max_doc_tries=max_doc_tries,
        apply_gate=True,
        visibility_mode="causal",
        arm="v04_full",
        aid_suffix=f"VF-R{int(rep)}",
        call_recorder=call_recorder,
    )
    return final_adm, oracle_summary


def compile_visible_only_stay(client, profile, script, seed, specs=None, rep=0, call_recorder=None):
    """Condition B (cond_B_visible_only): Layer 3 visibility_mode='causal', single pass, NO retry/gate."""
    final_adm, oracle_summary, _ = _compile_layer3_stay(
        client,
        profile,
        script,
        seed,
        specs=specs,
        rep=rep,
        max_doc_tries=1,
        apply_gate=False,
        visibility_mode="causal",
        arm="cond_B_visible_only",
        aid_suffix=f"B-R{int(rep)}",
        call_recorder=call_recorder,
    )
    return final_adm, oracle_summary


def compile_unmasked_stay(client, profile, script, seed, specs=None, rep=0, call_recorder=None):
    """Condition A (cond_A_unmasked): single-factor unmasked visibility Sharing prompt/memory/focus/seed with Condition B."""
    final_adm, oracle_summary, _ = _compile_layer3_stay(
        client,
        profile,
        script,
        seed,
        specs=specs,
        rep=rep,
        max_doc_tries=1,
        apply_gate=False,
        visibility_mode="unmasked",
        arm="cond_A_unmasked",
        aid_suffix=f"A-R{int(rep)}",
        call_recorder=call_recorder,
    )
    return final_adm, oracle_summary


def _build_ungated_doc_prompt(profile, script, spec, prev_note_tail):
    """Optional legacy engineering baseline prompt (uncompiled script + prev_note tail)."""
    ad = profile["admit_date"]
    day_rows = [d for d in script["daily_states"] if int(d["day"]) == int(spec["day"])]
    ds = day_rows[-1] if day_rows else script["daily_states"][-1]
    dp = script["diagnosis_plan"]
    cur_dt = f"{_add_days_str(ad, spec['day'])} {spec['time']}"
    header_hint = (
        f"科室：{script['dept']}；性别：{profile['sex']}；年龄：{profile['age_text']}；"
        f"入院时间：{ad} 09:30；当前文书时间：{cur_dt}（住院第{spec['day']}天）"
    )
    all_exams_txt = "\n".join(_format_exam_line(e, ad) for e in script["exams"]) or "- 无"
    meds_txt = "\n".join(
        f"- {m['name']} {m['dose']} {m['route']} {m['freq']}（第{m['start_day']}至{m['stop_day'] if m.get('stop_day') is not None else profile['los']}天；适应证：{m['indication']}）"
        for m in (script.get("treatments") or {}).get("medications") or []
    ) or "- 无"
    sec_txt = "；".join(f"{s['name']}（{s['basis']}）" for s in dp.get("secondary_diagnoses") or []) or "无"
    surg = (script.get("treatments") or {}).get("surgery")
    surg_txt = (
        "无治疗性手术"
        if not surg
        else f"手术：{surg['name']}（第{surg['do_day']}天 {surg['op_start_hm']}-{surg['op_end_hm']}，{surg['anesthesia']}）；术前评估：{surg['preop_eval']}；术中：{surg['intraop_detail']}；术后：{surg['postop_plan']}"
    )
    diffs_txt = "; ".join(f"{df['name']}（{df['reason']}；{df['exclude_basis']}）" for df in dp.get("differentials") or []) or "结合病史鉴别"
    prev_txt = prev_note_tail or "本篇为首篇入院文书"
    bedside = ds.get("bedside_symptoms_signs") or ds.get("symptoms_and_signs") or ""
    role_guide = _build_role_guide(
        profile,
        script,
        spec,
        cur_dt,
        ds,
        dp["primary_dx_full"],
        "明确" if dp["admit_state"] == "确诊" else "待确立",
        diffs_txt,
        "",
        ad,
        vis=None,
    )
    return (
        f"【患者住院全流程脚本上下文】{header_hint}\n"
        f"【诊断规划】主诊断：{dp['primary_dx_full']}（入院时{dp['admit_state']}）；伴随诊断：{sec_txt}\n"
        f"【全周期辅助检查清单】\n{all_exams_txt}\n"
        f"【用药安排】\n{meds_txt}\n"
        f"【手术情况】{surg_txt}\n"
        f"【今日临床状态】T {ds['T']}℃ P {ds['P']}次/分 R {ds['R']}次/分 BP {ds['SBP']}/{ds['DBP']}mmHg | {bedside}\n"
        f"【上一篇病程摘要（prev_note）】{prev_txt}\n\n"
        f"【格式要求】\n"
        f"- 全部日期请使用 YYYY-MM-DD（如 {ad}）；禁止 Markdown 与中心圆点。\n"
        f"{role_guide}"
    )


def compile_ungated_stay(client, profile, script, seed, specs=None, rep=0, arm="v04_script_only", aid_suffix=None, call_recorder=None):
    """Legacy uncompiled baseline (cond_A0_uncompiled): shares script & specs with prev_note tail only."""
    specs = specs if specs is not None else build_v04_schedule(profile, script)
    aid = f"{profile['admission_id']}-{aid_suffix or ('SO-R' + str(int(rep)))}"
    docs = []
    prev_note_tail = ""
    attempts_by_doc = {}
    for spec in specs:
        doc_key = f"k{int(spec['k'])}_{spec['role']}"
        prompt = _build_ungated_doc_prompt(profile, script, spec, prev_note_tail)
        s_val = (int(seed) + int(profile["idx"]) * 613 + int(rep) * 2029 + int(spec["k"]) * 43) % (2 ** 31)
        try:
            resp = client.generate(
                messages=[{"role": "system", "content": _SYSTEM_WRITER}, {"role": "user", "content": prompt}],
                max_tokens=1500 if spec["role"] in ("HR", "DS") else 1000,
                sampling=WRITE,
                seed=s_val,
            )
        except Exception as exc:  # noqa: BLE001
            if call_recorder is not None:
                call_recorder({
                    "arm": arm, "admission_id": aid, "pair_idx": int(profile["idx"]), "rep": int(rep),
                    "doc_k": int(spec["k"]), "doc_key": doc_key, "role": spec["role"], "attempt": 0,
                    "seed": s_val, "status": "error", "error": str(exc),
                })
            raise StayGenerationError(
                str(exc),
                partial_state={
                    "admission_id": aid, "arm": arm, "pair_idx": int(profile["idx"]), "rep": int(rep),
                    "failed_at_doc_k": int(spec["k"]), "failed_at_doc_key": doc_key,
                    "failed_at_role": spec["role"], "failed_at_attempt": 0, "error": str(exc),
                    "total_planned_docs": len(specs), "completed_doc_count": len(docs),
                    "doc_attempts_so_far": dict(attempts_by_doc),
                    "partial_first_try_docs": list(docs), "partial_final_docs": list(docs),
                },
            ) from exc
        cand = _clean_writer_output(resp["text"])
        attempts_by_doc[doc_key] = 1
        if call_recorder is not None:
            call_recorder({
                "arm": arm, "admission_id": aid, "pair_idx": int(profile["idx"]), "rep": int(rep),
                "doc_k": int(spec["k"]), "doc_key": doc_key, "role": spec["role"], "attempt": 0,
                "seed": s_val, "status": "ok", "fails": [], "text": cand, "char_len": len(cand),
            })
        compact = re.sub(r"\s+", " ", cand)
        prev_note_tail = f"[{spec['doc_type_cn']} d{spec['day']}] {compact[:220]}"
        docs.append({
            "doc_type": spec["doc_type"],
            "day_offset": int(spec["day"]),
            "time": spec["time"],
            "text": cand,
            "doc_type_cn": spec["doc_type_cn"],
            "k": int(spec["k"]),
            "role": spec["role"],
        })

    oracle_summary, audit_fails = audit_stay(profile, script, specs, docs)
    snap_audit = oracle_summary.get("admission_snapshot_audit") or {}
    first_try_pass = not bool(audit_fails or oracle_summary.get("any"))
    adm = {
        "admission_id": aid,
        "docs": docs,
        "meta": {
            "arm": arm,
            "pair_idx": int(profile["idx"]),
            "rep": int(rep),
            "stratum": profile.get("stratum") or classify_profile_stratum(profile),
            "admit_date": profile["admit_date"],
            "contract": V04_VERSION,
            "dept": script["dept"],
            "age": profile["age"],
            "sex": profile["sex"],
            "primary_dx_raw": profile["primary_dx_raw"],
            "surgical": bool(profile["surgical"]),
            "doc_attempts": attempts_by_doc,
            "total_generate_calls": sum(attempts_by_doc.values()),
            "first_try_pass": first_try_pass,
            "first_try_doc_fails": audit_fails,
            "retry_recovered": False,
            "oracle_summary": oracle_summary,
            "audit_doc_fails": audit_fails,
            "would_gate_reject": not first_try_pass,
            "gate_rejected": False,
            "admission_snapshot_audit": snap_audit,
        },
    }
    return adm, oracle_summary


def build_matched_direct_prompt(profile, specs):
    """Arm 1 (direct_matched): single-call prompt given the exact same macro profile & doc schedule."""
    comorb_txt = "、".join(profile["clean_comorbidities"]) if profile["clean_comorbidities"] else "无预设基础病"
    preg_txt = f"；停经{profile['gest_weeks']}周" if profile.get("gest_weeks") else ""
    surg_txt = (
        f"拟于住院期间择期行：{profile['suggested_procedure']}"
        if profile["surgical"] and profile.get("suggested_procedure")
        else "本次住院不实施治疗性外科手术"
    )
    spec_lines = []
    for i, sp in enumerate(specs, 1):
        spec_lines.append(
            f"{i}) ===DOC|doc_type={sp['doc_type']}|role={sp['role']}|day={sp['day']}|time={sp['time']}|title={sp['doc_type_cn']}==="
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
        f"- 出院记录（DS）须含：入院情况、入院诊断、诊疗经过、出院诊断、出院情况、出院医嘱。\n"
        f"- 检查结果写明具体定量数值或解剖所见，诊疗时间线前后自洽，切勿输出解释文字。"
    )


def _parse_matched_direct_stay(raw_text, specs):
    clean_raw = _FENCE_RE.sub("", (raw_text or "").strip())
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
        for k, blk in enumerate(parsed_blocks):
            r = blk["role"] if blk["role"] in _ROLE_ORDER else "DAILY"
            dt_en = "hospital_record" if r == "HR" else ("discharge_summary" if r == "DS" else "progress_note")
            dt_cn = blk["title"] or ("入院记录" if r == "HR" else ("出院记录" if r == "DS" else "日常病程记录"))
            docs.append({
                "doc_type": dt_en,
                "day_offset": int(blk["day"]),
                "time": "10:00",
                "text": blk["body"],
                "doc_type_cn": dt_cn,
                "k": k,
                "role": r,
            })
    has_hr = any(d["role"] == "HR" for d in docs)
    has_ds = any(d["role"] == "DS" for d in docs)
    if not (has_hr and has_ds):
        return None, "missing_hr_or_ds"
    return docs, None


def generate_matched_direct_stay(client, profile, specs, seed, rep=0, max_tokens=4800):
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
            max_tokens=max_tokens,
            sampling=WRITE,
            seed=s_val,
        )
        docs, reason = _parse_matched_direct_stay(resp["text"], specs)
        if docs is not None:
            aid = f"{profile['admission_id']}-DM-R{int(rep)}"
            return {
                "admission_id": aid,
                "docs": docs,
                "meta": {
                    "arm": "direct_matched",
                    "pair_idx": int(profile["idx"]),
                    "rep": int(rep),
                    "stratum": profile.get("stratum") or classify_profile_stratum(profile),
                    "admit_date": profile["admit_date"],
                    "contract": V04_VERSION,
                    "dept": profile["dept"],
                    "age": profile["age"],
                    "sex": profile["sex"],
                    "primary_dx_raw": profile["primary_dx_raw"],
                    "surgical": bool(profile["surgical"]),
                },
            }
        last_reason = reason
    raise RuntimeError(f"DIRECT_MATCHED_PARSE_FAILED:{profile['admission_id']}-R{rep}:{last_reason}")


def generate_v04_paired_corpus(
    stats_path,
    out_dir,
    base_url,
    model,
    n_profiles=28,
    direct_reps=3,
    script_reps=2,
    seed=20261126,
    concurrency=20,
    client_factory=None,
):
    """Run controlled 3-arm factorial generation over exact shared macro profiles and scripts."""
    os.makedirs(out_dir, exist_ok=True)
    with open(stats_path, encoding="utf-8") as f:
        stats = json.load(f)
    profiles = sample_macro_profiles(stats, n=n_profiles, seed=seed, id_prefix="V04P", stratify=True)
    tl = threading.local()

    def _get_client():
        c = getattr(tl, "client", None)
        if c is None:
            c = client_factory() if client_factory is not None else Client(base_url=base_url, model=model, raw=False)
            tl.client = c
        return c

    t0 = time.perf_counter()
    script_slots = [None] * len(profiles)
    script_errors = []
    lock = threading.Lock()

    def _run_layer2(prof):
        try:
            sc, _ = generate_case_script(_get_client(), prof, seed=seed)
            specs = build_v04_schedule(prof, sc)
            with lock:
                script_slots[prof["idx"]] = (prof, sc, specs)
        except Exception as exc:  # noqa: BLE001
            with lock:
                script_errors.append({"admission_id": prof["admission_id"], "pair_idx": prof["idx"], "error": str(exc)})

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(_run_layer2, profiles))

    ready_triplets = [s for s in script_slots if s is not None]
    jobs = []
    for prof, sc, specs in ready_triplets:
        for r in range(direct_reps):
            jobs.append(("direct_matched", prof, sc, specs, r))
        for r in range(script_reps):
            jobs.append(("v04_script_only", prof, sc, specs, r))
            jobs.append(("v04_full", prof, sc, specs, r))

    adms_by_arm = collections.defaultdict(list)
    arm_errors = []

    def _run_arm_job(job):
        arm, prof, sc, specs, r = job
        try:
            cli = _get_client()
            if arm == "direct_matched":
                adm = generate_matched_direct_stay(cli, prof, specs, seed=seed, rep=r)
            elif arm == "v04_script_only":
                adm, _ = compile_ungated_stay(cli, prof, sc, seed=seed, specs=specs, rep=r)
            else:
                adm, _ = compile_and_write_stay(cli, prof, sc, seed=seed, specs=specs, rep=r)
            with lock:
                adms_by_arm[arm].append(adm)
                prog[0] += 1
                if prog[0] % 25 == 0 or prog[0] == total_jobs:
                    print(f"PAIRED_JOB_PROGRESS done={prog[0]}/{total_jobs} errors={len(arm_errors)}", flush=True)
        except Exception as exc:  # noqa: BLE001
            with lock:
                arm_errors.append({"arm": arm, "pair_idx": prof["idx"], "rep": r, "error": str(exc)})
                prog[0] += 1
                if prog[0] % 25 == 0 or prog[0] == total_jobs:
                    print(f"PAIRED_JOB_PROGRESS done={prog[0]}/{total_jobs} errors={len(arm_errors)}", flush=True)

    prog = [0]
    total_jobs = len(jobs)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(_run_arm_job, jobs))

    for arm in ("direct_matched", "v04_script_only", "v04_full"):
        rows = sorted(adms_by_arm[arm], key=lambda a: (a["meta"]["pair_idx"], a["meta"]["rep"]))
        with open(os.path.join(out_dir, f"{arm}.jsonl"), "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "scripts.jsonl"), "w", encoding="utf-8") as fs:
        for prof, sc, specs in ready_triplets:
            fs.write(json.dumps({"pair_idx": prof["idx"], "profile": prof, "script": sc, "specs": specs}, ensure_ascii=False) + "\n")

    counts = _build_paired_counts(
        mode="paired3",
        planned_profiles=n_profiles,
        ready_triplets=ready_triplets,
        script_errors=script_errors,
        arm_errors=arm_errors,
        wall_s=round(time.perf_counter() - t0, 1),
        adms_by_arm=adms_by_arm,
    )
    with open(os.path.join(out_dir, "counts.json"), "w", encoding="utf-8") as fc:
        json.dump(counts, fc, ensure_ascii=False, indent=2)
    print("V04_PAIRED_DONE", json.dumps(counts, ensure_ascii=False), flush=True)
    return counts


def _summarize_paired_arm(rows, reject_key=None):
    n_r = len(rows)
    n_docs = [len(a.get("docs") or []) for a in rows]
    chars = [sum(len(d.get("text") or "") for d in (a.get("docs") or [])) for a in rows]
    o_any = sum(1 for a in rows if ((a.get("meta") or {}).get("oracle_summary") or {}).get("any"))
    o_o = sum(1 for a in rows if ((a.get("meta") or {}).get("oracle_summary") or {}).get("O"))
    o_a = sum(1 for a in rows if ((a.get("meta") or {}).get("oracle_summary") or {}).get("A"))
    o_b = sum(1 for a in rows if ((a.get("meta") or {}).get("oracle_summary") or {}).get("B"))
    rej = sum(1 for a in rows if (a.get("meta") or {}).get(reject_key)) if reject_key else 0
    return {
        "kept": n_r,
        "mean_docs": round(sum(n_docs) / n_r, 2) if n_r else 0.0,
        "mean_chars": round(sum(chars) / n_r, 1) if n_r else 0.0,
        "oracle_O": o_o,
        "oracle_A": o_a,
        "oracle_B": o_b,
        "oracle_any": o_any,
        "gate_rejected_or_would_reject": rej,
    }


def _build_paired_counts(mode, planned_profiles, ready_triplets, script_errors, arm_errors, wall_s, adms_by_arm):
    return {
        "version": V04_VERSION,
        "mode": mode,
        "planned_profiles": planned_profiles,
        "script_ready_profiles": len(ready_triplets),
        "script_errors": script_errors,
        "arm_errors": arm_errors,
        "wall_s": wall_s,
        "strata_counts": dict(collections.Counter(p["stratum"] for p, _, _ in ready_triplets)),
        "arms": {
            "direct_matched": _summarize_paired_arm(adms_by_arm["direct_matched"]),
            "v04_script_only": _summarize_paired_arm(adms_by_arm["v04_script_only"], reject_key="would_gate_reject"),
            "v04_full": _summarize_paired_arm(adms_by_arm["v04_full"], reject_key="gate_rejected"),
        },
    }


def _read_jsonl_list(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def topup_v04_paired_corpus(
    out_dir,
    base_url,
    model,
    direct_reps=4,
    script_reps=4,
    seed=20261126,
    concurrency=20,
    client_factory=None,
):
    """Re-audit existing paired stays under fixed checks and generate missing higher reps on saved scripts."""
    t0 = time.perf_counter()
    script_rows = _read_jsonl_list(os.path.join(out_dir, "scripts.jsonl"))
    if not script_rows:
        raise RuntimeError(f"Missing scripts.jsonl in {out_dir}")
    ready_triplets = [(r["profile"], r["script"], r["specs"]) for r in script_rows]
    triplet_by_idx = {int(prof["idx"]): (prof, sc, specs) for prof, sc, specs in ready_triplets}

    adms_by_arm = {
        arm: _read_jsonl_list(os.path.join(out_dir, f"{arm}.jsonl"))
        for arm in ("direct_matched", "v04_script_only", "v04_full")
    }
    # Re-audit existing so and vf stays so negated-drain gate fix takes effect consistently
    for arm in ("v04_script_only", "v04_full"):
        for adm in adms_by_arm[arm]:
            pidx = int(adm["meta"]["pair_idx"])
            if pidx not in triplet_by_idx:
                continue
            prof, sc, specs = triplet_by_idx[pidx]
            os_sum, d_fails = audit_stay(prof, sc, specs, adm["docs"])
            adm["meta"]["oracle_summary"] = os_sum
            if arm == "v04_full":
                adm["meta"]["residual_doc_fails"] = d_fails
                adm["meta"]["gate_rejected"] = bool(d_fails or os_sum.get("any"))
            else:
                adm["meta"]["audit_doc_fails"] = d_fails
                adm["meta"]["would_gate_reject"] = bool(d_fails or os_sum.get("any"))

    existing_keys = {
        (arm, int(adm["meta"]["pair_idx"]), int(adm["meta"]["rep"]))
        for arm, lst in adms_by_arm.items()
        for adm in lst
    }

    jobs = []
    for prof, sc, specs in ready_triplets:
        pidx = int(prof["idx"])
        for r in range(direct_reps):
            if ("direct_matched", pidx, r) not in existing_keys:
                jobs.append(("direct_matched", prof, sc, specs, r))
        for r in range(script_reps):
            if ("v04_script_only", pidx, r) not in existing_keys:
                jobs.append(("v04_script_only", prof, sc, specs, r))
            if ("v04_full", pidx, r) not in existing_keys:
                jobs.append(("v04_full", prof, sc, specs, r))

    tl = threading.local()
    lock = threading.Lock()
    arm_errors = []
    prog = [0]
    total_jobs = len(jobs)

    def _get_client():
        c = getattr(tl, "client", None)
        if c is None:
            c = client_factory() if client_factory is not None else Client(base_url=base_url, model=model, raw=False)
            tl.client = c
        return c

    def _run_job(job):
        arm, prof, sc, specs, r = job
        try:
            cli = _get_client()
            if arm == "direct_matched":
                adm = generate_matched_direct_stay(cli, prof, specs, seed=seed, rep=r)
            elif arm == "v04_script_only":
                adm, _ = compile_ungated_stay(cli, prof, sc, seed=seed, specs=specs, rep=r)
            else:
                adm, _ = compile_and_write_stay(cli, prof, sc, seed=seed, specs=specs, rep=r)
            with lock:
                adms_by_arm[arm].append(adm)
        except Exception as exc:  # noqa: BLE001
            with lock:
                arm_errors.append({"arm": arm, "pair_idx": prof["idx"], "rep": r, "error": str(exc)})
        finally:
            with lock:
                prog[0] += 1
                if prog[0] % 25 == 0 or prog[0] == total_jobs:
                    print(f"TOPUP_JOB_PROGRESS done={prog[0]}/{total_jobs} errors={len(arm_errors)}", flush=True)

    if jobs:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            list(pool.map(_run_job, jobs))

    for arm in ("direct_matched", "v04_script_only", "v04_full"):
        rows = sorted(adms_by_arm[arm], key=lambda a: (a["meta"]["pair_idx"], a["meta"]["rep"]))
        with open(os.path.join(out_dir, f"{arm}.jsonl"), "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    prev_counts_path = os.path.join(out_dir, "counts.json")
    planned_n = len(ready_triplets)
    script_errs = []
    if os.path.exists(prev_counts_path):
        with open(prev_counts_path, encoding="utf-8") as pf:
            old_c = json.load(pf)
        planned_n = old_c.get("planned_profiles", len(ready_triplets))
        script_errs = old_c.get("script_errors") or []

    counts = _build_paired_counts(
        mode="paired3_topup",
        planned_profiles=planned_n,
        ready_triplets=ready_triplets,
        script_errors=script_errs,
        arm_errors=arm_errors,
        wall_s=round(time.perf_counter() - t0, 1),
        adms_by_arm=adms_by_arm,
    )
    with open(prev_counts_path, "w", encoding="utf-8") as fc:
        json.dump(counts, fc, ensure_ascii=False, indent=2)
    print("V04_PAIRED_TOPUP_DONE", json.dumps(counts, ensure_ascii=False), flush=True)
    return counts


def generate_v04_corpus(stats_path, out_dir, base_url, model, n=36, seed=20261126, concurrency=12):
    os.makedirs(out_dir, exist_ok=True)
    with open(stats_path, encoding="utf-8") as f:
        stats = json.load(f)
    profiles = sample_macro_profiles(stats, n=n, seed=seed, id_prefix="V04H", stratify=False)
    client = Client(base_url=base_url, model=model, raw=False)
    results = [None] * len(profiles)
    errors = []
    lock = threading.Lock()
    t0 = time.perf_counter()

    def _worker(idx_prof):
        idx, prof = idx_prof
        try:
            script, _ = generate_case_script(client, prof, seed=seed)
            adm, o_sum = compile_and_write_stay(client, prof, script, seed=seed)
            with lock:
                results[idx] = (prof, script, adm, o_sum)
        except Exception as exc:  # noqa: BLE001
            with lock:
                errors.append({"admission_id": prof["admission_id"], "error": str(exc)})

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(_worker, enumerate(profiles)))

    adms_out = os.path.join(out_dir, "admissions.jsonl")
    scripts_out = os.path.join(out_dir, "scripts.jsonl")
    kept = oracle_any_cnt = oracle_O = oracle_A = oracle_B = gate_rej = 0
    with open(adms_out, "w", encoding="utf-8") as fa, open(scripts_out, "w", encoding="utf-8") as fs:
        for item in results:
            if item is None:
                continue
            prof, script, adm, o_sum = item
            if o_sum.get("any"):
                oracle_any_cnt += 1
            if (adm.get("meta") or {}).get("gate_rejected"):
                gate_rej += 1
            oracle_O += int(bool(o_sum.get("O")))
            oracle_A += int(bool(o_sum.get("A")))
            oracle_B += int(bool(o_sum.get("B")))
            fa.write(json.dumps(adm, ensure_ascii=False) + "\n")
            fs.write(json.dumps({"admission_id": prof["admission_id"], "profile": prof, "script": script}, ensure_ascii=False) + "\n")
            kept += 1

    counts = {
        "version": V04_VERSION,
        "mode": "single",
        "planned": n,
        "kept": kept,
        "gate_rejected": gate_rej,
        "errors": errors,
        "wall_s": round(time.perf_counter() - t0, 1),
        "oracle_O": oracle_O,
        "oracle_A": oracle_A,
        "oracle_B": oracle_B,
        "oracle_any": oracle_any_cnt,
    }
    with open(os.path.join(out_dir, "counts.json"), "w", encoding="utf-8") as fc:
        json.dump(counts, fc, ensure_ascii=False, indent=2)
    print("V04_GENERATE_DONE", json.dumps(counts, ensure_ascii=False), flush=True)
    return counts


def _snap_tally(rows):
    hr = {"match": 0, "mismatch": 0, "omitted": 0}
    ds = {"match": 0, "mismatch": 0, "omitted": 0}
    for a in rows:
        sa = (a.get("meta") or {}).get("admission_snapshot_audit") or {}
        hs = sa.get("hr_status") or "omitted"
        ds_st = sa.get("ds_status") or "omitted"
        if hs in hr:
            hr[hs] += 1
        if ds_st in ds:
            ds[ds_st] += 1
    return {"hr": hr, "ds": ds}


def _oracle_tally(rows):
    return {
        "O": sum(1 for a in rows if ((a.get("meta") or {}).get("oracle_summary") or {}).get("O")),
        "A": sum(1 for a in rows if ((a.get("meta") or {}).get("oracle_summary") or {}).get("A")),
        "B": sum(1 for a in rows if ((a.get("meta") or {}).get("oracle_summary") or {}).get("B")),
        "any": sum(1 for a in rows if ((a.get("meta") or {}).get("oracle_summary") or {}).get("any")),
    }


def _summarize_abc_condition(
    all_rows,
    first_rows,
    delivered_rows,
    failed_rows,
    journal_rows,
    n_planned_jobs,
    errors,
):
    n_planned = int(n_planned_jobs)
    n_all = len(all_rows)
    n_failed = len(failed_rows)
    n_partial_first = sum(1 for r in failed_rows if len(r.get("partial_first_try_docs") or []) > 0)
    n_journal_ok = sum(1 for j in journal_rows if j.get("status") == "ok")
    n_journal_err = sum(1 for j in journal_rows if j.get("status") == "error")
    completed_calls = sum(sum(((a.get("meta") or {}).get("doc_attempts") or {}).values()) for a in all_rows)
    failed_calls = sum(sum((f.get("doc_attempts_so_far") or {}).values()) for f in failed_rows)

    n_del = len(delivered_rows)
    n_first_clean = sum(1 for a in all_rows if (a.get("meta") or {}).get("first_try_pass"))
    n_retry_rec = sum(1 for a in all_rows if (a.get("meta") or {}).get("retry_recovered"))
    n_gate_rej = sum(1 for a in all_rows if (a.get("meta") or {}).get("gate_rejected"))
    n_would_rej = sum(1 for a in all_rows if (a.get("meta") or {}).get("would_gate_reject"))
    n_del_def = sum(1 for a in delivered_rows if (a.get("meta") or {}).get("would_gate_reject"))
    is_gated = any((a.get("meta") or {}).get("arm") in ("cond_C_gated", "v04_full") for a in all_rows)
    conserved_4way = (n_first_clean + n_retry_rec + n_del_def + n_gate_rej == n_all)
    conserved_gated = (n_first_clean + n_retry_rec + n_gate_rej == n_all) if is_gated else (n_del_def == n_would_rej and n_gate_rej == 0 and n_del == n_all)
    conserved_delivered = (n_del == n_all - n_gate_rej) and (n_del == n_first_clean + n_retry_rec + n_del_def)
    docs_all = [len(a.get("docs") or []) for a in all_rows]
    chars_all = [sum(len(d.get("text") or "") for d in (a.get("docs") or [])) for a in all_rows]
    docs_del = [len(a.get("docs") or []) for a in delivered_rows]
    chars_del = [sum(len(d.get("text") or "") for d in (a.get("docs") or [])) for a in delivered_rows]
    return {
        "n_planned_jobs": n_planned,
        "n_completed_jobs": n_all,
        "n_failed_jobs": n_failed,
        "n_partial_first_try_saved": n_partial_first,
        "n_call_journal_ok": n_journal_ok,
        "n_call_journal_error": n_journal_err,
        "total_completed_generate_calls": completed_calls,
        "total_partial_generate_calls": failed_calls,
        "conserved_planned_jobs": (n_all + n_failed == n_planned),
        "all_planned_jobs_succeeded": (n_failed == 0 and n_all == n_planned),
        "conserved_call_accounting": (n_journal_ok == completed_calls + failed_calls),
        "n_all_candidates": n_all,
        "n_first_try_rows": len(first_rows),
        "n_first_try_clean": n_first_clean,
        "n_retry_recovered": n_retry_rec,
        "n_gate_rejected": n_gate_rej,
        "n_would_gate_reject_all": n_would_rej,
        "n_delivered": n_del,
        "n_delivered_with_residual_defect": n_del_def,
        "conserved_all_4way": conserved_4way,
        "conserved_gated_partition": conserved_gated,
        "conserved_first_plus_retry_plus_rejected": conserved_4way,
        "conserved_delivered": conserved_delivered,
        "conserved_first_try_parity": (len(first_rows) == n_all),
        "mean_docs_all": round(sum(docs_all) / n_all, 2) if n_all else 0.0,
        "mean_chars_all": round(sum(chars_all) / n_all, 1) if n_all else 0.0,
        "mean_docs_delivered": round(sum(docs_del) / n_del, 2) if n_del else 0.0,
        "mean_chars_delivered": round(sum(chars_del) / n_del, 1) if n_del else 0.0,
        "oracle_all_candidates": _oracle_tally(all_rows),
        "oracle_delivered": _oracle_tally(delivered_rows),
        "admission_snapshot_all_candidates": _snap_tally(all_rows),
        "admission_snapshot_delivered": _snap_tally(delivered_rows),
        "errors": errors,
    }


def _write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_v041_abc_ablation(
    stats_path,
    out_dir,
    base_url="http://127.0.0.1:8107/v1",
    model="Qwen3-32B-AWQ",
    n_profiles=16,
    reps=1,
    max_doc_tries=4,
    seed=20261128,
    concurrency=16,
    client_factory=None,
    preloaded_triplets=None,
    include_legacy_uncompiled=False,
):
    """Run controlled single-factor A/B/C ablation with incremental call journal and full job accounting."""
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.perf_counter()
    if preloaded_triplets is not None:
        ready_triplets = list(preloaded_triplets)
        n_sampled = len(ready_triplets)
        script_errors = []
    else:
        with open(stats_path, encoding="utf-8") as f:
            stats = json.load(f)
        profiles = sample_macro_profiles(stats, n=n_profiles, seed=seed, id_prefix="V042A", stratify=True)
        n_sampled = len(profiles)
        tl_s = threading.local()
        lock_s = threading.Lock()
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
                        "admission_id": prof["admission_id"],
                        "pair_idx": prof["idx"],
                        "error_category": err_cat,
                        "error_code": err_code,
                        "error_field_path": err_fp,
                        "error_actual_value": err_act,
                        "error_allowed_values": err_alw,
                        "error": str(exc),
                    })

        try:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                list(pool.map(_run_l2, profiles))
        finally:
            l2_fh.close()
        ready_triplets = [s for s in script_slots if s is not None]

    cond_names = ("cond_A_unmasked", "cond_B_visible_only", "cond_C_gated")
    if include_legacy_uncompiled:
        cond_names = ("cond_A0_uncompiled",) + cond_names

    planned_jobs_per_cond = len(ready_triplets) * int(reps)
    jobs = []
    for prof, sc, specs in ready_triplets:
        for r in range(reps):
            for cname in cond_names:
                jobs.append((cname, prof, sc, specs, r))

    all_by_c = collections.defaultdict(list)
    first_by_c = collections.defaultdict(list)
    failed_by_c = collections.defaultdict(list)
    err_by_c = collections.defaultdict(list)
    journals_by_c = collections.defaultdict(list)
    tl = threading.local()
    lock = threading.Lock()
    journal_fhs = {}
    for cname in cond_names:
        cdir = os.path.join(out_dir, cname)
        os.makedirs(cdir, exist_ok=True)
        journal_fhs[cname] = open(os.path.join(cdir, "call_journal.jsonl"), "w", encoding="utf-8")

    def _record_call(cname, rec):
        line = json.dumps(rec, ensure_ascii=False)
        with lock:
            fh = journal_fhs[cname]
            fh.write(line + "\n")
            fh.flush()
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
            if cname == "cond_A0_uncompiled":
                adm, _ = compile_ungated_stay(cli, prof, sc, seed=seed, specs=specs, rep=r, arm=cname, aid_suffix=f"A0-R{r}", call_recorder=rec_cb)
                first_adm = copy.deepcopy(adm)
            elif cname == "cond_A_unmasked":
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
                    "admission_id": f"{prof['admission_id']}-{cname}-R{r}",
                    "arm": cname,
                    "pair_idx": int(prof["idx"]),
                    "rep": int(r),
                    "error": str(exc),
                    "doc_attempts_so_far": {},
                    "partial_first_try_docs": [],
                    "partial_final_docs": [],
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
            rows_all,
            rows_first,
            rows_del,
            rows_failed,
            journals_by_c[cname],
            planned_jobs_per_cond,
            err_by_c[cname],
        )

    reject_hist = collections.Counter(str(e.get("error") or "").split(":", 1)[0] for e in script_errors)
    ledger = {
        "version": V04_VERSION,
        "mode": "abc_ablation",
        "n_profiles_sampled": n_sampled,
        "n_scripts_passed": len(ready_triplets),
        "n_scripts_failed": len(script_errors),
        "script_reject_reasons": dict(reject_hist),
        "script_errors": script_errors,
        "reps": reps,
        "planned_jobs_per_condition": planned_jobs_per_cond,
        "max_doc_tries": max_doc_tries,
        "wall_s": round(time.perf_counter() - t0, 2),
        "conditions": cond_summaries,
    }
    with open(os.path.join(out_dir, "denominator_ledger.json"), "w", encoding="utf-8") as fl:
        json.dump(ledger, fl, ensure_ascii=False, indent=2)
    print("V042_ABC_DONE", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "errors"} for k, v in cond_summaries.items()}, ensure_ascii=False), flush=True)
    return ledger


def main():
    ap = argparse.ArgumentParser(description="Generate v0.4.2 hybrid & controlled single-factor A/B/C synthetic inpatient records.")
    ap.add_argument("--mode", choices=("paired3", "topup_paired3", "single", "abc_ablation"), default="abc_ablation")
    ap.add_argument("--stats", default="/home/weify/pyt/product/derived/m2_f27_v021/stats_v021.json")
    ap.add_argument("--base-url", default="http://127.0.0.1:8107/v1")
    ap.add_argument("--model", default="Qwen3-32B-AWQ")
    ap.add_argument("--n-profiles", type=int, default=16)
    ap.add_argument("--direct-reps", type=int, default=3)
    ap.add_argument("--script-reps", type=int, default=2)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--max-doc-tries", type=int, default=4)
    ap.add_argument("--include-legacy-uncompiled", action="store_true")
    ap.add_argument("--n", type=int, default=36)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.mode == "paired3":
        generate_v04_paired_corpus(
            stats_path=args.stats,
            out_dir=args.out,
            base_url=args.base_url,
            model=args.model,
            n_profiles=args.n_profiles,
            direct_reps=args.direct_reps,
            script_reps=args.script_reps,
            seed=args.seed,
            concurrency=args.concurrency,
        )
    elif args.mode == "topup_paired3":
        topup_v04_paired_corpus(
            out_dir=args.out,
            base_url=args.base_url,
            model=args.model,
            direct_reps=args.direct_reps,
            script_reps=args.script_reps,
            seed=args.seed,
            concurrency=args.concurrency,
        )
    elif args.mode == "abc_ablation":
        run_v041_abc_ablation(
            stats_path=args.stats,
            out_dir=args.out,
            base_url=args.base_url,
            model=args.model,
            n_profiles=args.n_profiles,
            reps=args.reps,
            max_doc_tries=args.max_doc_tries,
            seed=args.seed,
            concurrency=args.concurrency,
            include_legacy_uncompiled=bool(args.include_legacy_uncompiled),
        )
    else:
        generate_v04_corpus(
            stats_path=args.stats,
            out_dir=args.out,
            base_url=args.base_url,
            model=args.model,
            n=args.n,
            seed=args.seed,
            concurrency=args.concurrency,
        )


if __name__ == "__main__":
    main()
