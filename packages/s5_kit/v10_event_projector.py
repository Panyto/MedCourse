# -*- coding: utf-8 -*-
"""MedCourse v1.4.0 Causal & Prefix-Only Event Projector, Guarded Canonicalizer, and Invariant Ledger Builder.

Provides:
  1. normalize_and_guard_script_v10: format/enum normalizer that preserves multi-phase
     medication regimens and never silently shifts clocks, drops edges, or rewrites history.
  2. reduce_medication_events_v10: monotonic same-source reducer over sorted lifecycle events
     (decide, start, hold_start, hold_resume, stop) separating held_meds from active_meds.
  3. project_v10_context / project_v14_context: unified document-contract causal projector
     including shared arithmetic/boolean ledger and pending-plan closure ledger.
  4. project_v14_prefix_only_context: faithful NHS-2026-style day-level chronological prefix projector.
"""
import copy
import datetime as dt
import json
import re

import kb_cdss_tools as _cdss

_BIOMARKER_TOKENS_V14 = (
    "血氨", "乳酸", "肌钙蛋白", "cTnI", "cTnT", "降钙素原", "PCT",
    "D-二聚体", "D二聚体", "BNP", "NT-proBNP", "血培养", "痰培养", "尿培养", "病理",
)


def _ts(day, hm):
    return (int(day), str(hm or "00:00"))


def _is_valid_hm_v10(hm):
    return isinstance(hm, str) and bool(re.match(r"^(?:[01]\d|2[0-3]):[0-5]\d$", hm.strip()))


def _exam_ordered_at(e, cutoff):
    if not isinstance(e, dict) or e.get("order_day") is None or not _is_valid_hm_v10(e.get("order_hm")):
        return False
    return _ts(int(e["order_day"]), str(e["order_hm"]).strip()) <= cutoff


def _exam_reported_at(e, cutoff):
    if not isinstance(e, dict) or e.get("result_day") is None or not _is_valid_hm_v10(e.get("result_hm")):
        return False
    return _ts(int(e["result_day"]), str(e["result_hm"]).strip()) <= cutoff


def _to_mins(day, hm):
    hh, mm = str(hm or "00:00").split(":")
    return int(day) * 1440 + int(hh) * 60 + int(mm)


def _add_days_str(admit_date_str, offset):
    d0 = dt.date.fromisoformat(str(admit_date_str))
    return (d0 + dt.timedelta(days=int(offset))).isoformat()


def _strip_noise(s):
    return (s or "").replace("\u00b7", "-").replace("**", "").strip()


def _strip_negated_phrases(text):
    return re.sub(r"(?:无|否认|未见|未闻及|未触及|排除|未予|避免)[^\n，,。；;]{0,14}", "", str(text or ""))


def _exam_analyte_tokens(exam):
    nm = str(exam.get("name") or "")
    fd = str(exam.get("finding") or "")
    combined = f"{nm} {fd}"
    combined_clean = re.sub(r"病理征|病理反射|病理性(?:杂音|骨折|黄疸|呼吸|Q波|脱位|吸收|疼痛)|病理生理", "", combined)
    tokens = [tok for tok in _BIOMARKER_TOKENS_V14 if tok in combined_clean]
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
        ("冠脉造影", "前降支", "冠脉狭窄"),
    )
    for grp in alias_groups:
        if any(g in combined for g in grp):
            for g in grp:
                if g not in tokens and (g in combined or any(a in nm for a in ("电解质", "血常规", "肝功", "肾功", "凝血"))):
                    tokens.append(g)
    if len(nm) >= 3 and nm not in tokens:
        tokens.append(nm)
    return tokens


def get_discharge_cutoff(profile, specs=None, script=None):
    """Canonical discharge cutoff (day, HH:MM) shared by DS projection, discharge med extraction, and contract gates."""
    los = int((profile or {}).get("los") or 6)
    for sp in (specs or []):
        if isinstance(sp, dict) and str(sp.get("role") or "") == "DS" and sp.get("day") is not None and sp.get("time"):
            return _ts(int(sp["day"]), str(sp["time"]))
    dc_at = (profile or {}).get("discharge_at")
    if isinstance(dc_at, dict) and dc_at.get("day") is not None and (dc_at.get("hm") or dc_at.get("time")):
        return _ts(int(dc_at["day"]), str(dc_at.get("hm") or dc_at.get("time")))
    if isinstance(dc_at, (list, tuple)) and len(dc_at) >= 2:
        return _ts(int(dc_at[0]), str(dc_at[1]))
    if isinstance(dc_at, str) and re.match(r"^\d{2}:\d{2}$", dc_at.strip()):
        return _ts(los, dc_at.strip())
    return _ts(los, "10:00")

_THROMBOLYTIC_DRUGS = ("阿替普酶", "替奈普酶", "尿激酶", "rt-PA", "rtPA")
_TIME_CRITICAL_MED_RE = re.compile(
    r"肝素|依诺肝素|那屈肝素|达肝素|磺达肝癸钠|华法林|利伐沙班|阿哌沙班|达比加群|艾多沙班|"
    r"阿司匹林|氯吡格雷|替格瑞洛|普拉格雷|替罗非班|阿替普酶|替奈普酶|尿激酶|rt-?PA|"
    r"去甲肾上腺素|肾上腺素|多巴胺|多巴酚丁胺|硝酸甘油|硝普钠|乌拉地尔|尼卡地平|"
    r"胺碘酮|利多卡因|艾司洛尔|普罗帕酮|腺苷|胰岛素",
    re.I,
)
_TIME_CRITICAL_ROUTE_FREQ_RE = re.compile(r"微泵|泵入|静推|静脉推注|ivp|iv\s*push|\bst\b|\bstat\b|即刻", re.I)
_LONGTERM_OR_POSTDC_RE = re.compile(
    r"长期|终身|持续维持|规律服药|出院后(?:继续|再|口服|皮下|维持|随访)|每\s*\d+\s*天随访|按需|prn",
    re.I,
)


def _med_needs_exact_hm(m):
    """Domain-agnostic check: keep HH:MM in prose only for time-critical drugs or push/pump routes."""
    if not isinstance(m, dict):
        return False
    nm = f"{m.get('name') or ''} {m.get('generic_name') or ''}"
    rf = f"{m.get('route') or ''} {m.get('freq') or ''} {m.get('iv_rate_spec') or ''}"
    return bool(_TIME_CRITICAL_MED_RE.search(nm) or _TIME_CRITICAL_ROUTE_FREQ_RE.search(rf))
_ANTICOAG_OR_ANTIPLT_DRUGS = (
    "低分子肝素", "依诺肝素", "那屈肝素", "达肝素", "磺达肝癸钠", "华法林",
    "利伐沙班", "阿哌沙班", "达比加群", "艾多沙班", "肝素",
    "阿司匹林", "氯吡格雷", "替格瑞洛", "普拉格雷",
)

_GENERIC_EXAM_WORDS = {
    "血糖", "血压", "体温", "心率", "常规", "测定", "检查", "功能",
    "正侧位", "动态", "血清", "空腹", "一般", "急诊", "复查", "通用", "通用型",
    "核酸检测", "比值", "蛋白", "定量", "定性",
    "需氧", "厌氧", "双瓶", "双侧", "双侧双瓶", "持续", "即刻",
}


def _expand_exam_match_tokens(ex_item):
    """Extract normalized base name, sub-items, parenthetical abbreviations, and Chinese compound stems universally."""
    raw_nm = str((ex_item or {}).get("name") or "").strip()
    if not raw_nm:
        return []
    base_nm = re.sub(r"（[^）]*）|\([^\)]*\)", "", raw_nm).strip()
    stem_nm = re.sub(r"^(?:急诊|床旁|复查|复测|术前|术后)+\s*|(?:复查|复测)+$", "", base_nm).strip()
    toks = []
    for cand_nm in (base_nm, stem_nm):
        if len(cand_nm) >= 2 and cand_nm not in _GENERIC_EXAM_WORDS and cand_nm not in toks:
            toks.append(cand_nm)
    for part in re.split(r"[、，,＋+/\s]+", stem_nm or base_nm):
        p = part.strip()
        if len(p) >= 2 and p not in _GENERIC_EXAM_WORDS and p not in toks:
            toks.append(p)
        for sub_p in re.split(r"[及和与]+", p):
            sp = sub_p.strip()
            if len(sp) >= 3 and sp not in _GENERIC_EXAM_WORDS and sp not in toks:
                toks.append(sp)
    for ab in re.findall(r"[（(]([A-Za-z0-9\-]{2,12})[）)]", raw_nm):
        if ab not in toks:
            toks.append(ab)
    # Universal Chinese coordinate-suffix compounding (e.g. "胸椎、腰椎" -> "胸腰椎", "肝功能、肾功能" -> "肝肾功能")
    for m_cp in re.finditer(r"([\u4e00-\u9fa5]{1,2})([\u4e00-\u9fa5]{1,2})[、，,＋+/]\s*([\u4e00-\u9fa5]{1,2})\2", base_nm):
        comp = m_cp.group(1) + m_cp.group(3) + m_cp.group(2)
        if len(comp) >= 3 and comp not in _GENERIC_EXAM_WORDS and comp not in toks:
            toks.append(comp)
    # Universal specimen-panel prefix inheritance (e.g. "便常规＋隐血" -> "便隐血", "大便隐血")
    for m_sp in re.finditer(r"([尿便粪血痰胸腹])常规[、，,＋+/]\s*([\u4e00-\u9fa5A-Za-z0-9]{2,6})", base_nm):
        sp_tok = m_sp.group(1) + m_sp.group(2)
        if sp_tok not in _GENERIC_EXAM_WORDS and sp_tok not in toks:
            toks.append(sp_tok)
        if m_sp.group(1) == "便" and f"大{sp_tok}" not in toks:
            toks.append(f"大{sp_tok}")
    for atok in _exam_analyte_tokens(ex_item):
        at = str(atok or "").strip()
        if len(at) >= 2 and at not in _GENERIC_EXAM_WORDS and at not in toks:
            toks.append(at)
    # Universal imaging modality / anatomical synonym expansion
    if any(w in raw_nm for w in ("胸部X线", "胸部X光", "X线胸片", "胸片")):
        for syn in ("胸片", "胸部X线"):
            if syn not in toks:
                toks.append(syn)
    if "X线片" in base_nm and "X线片" not in toks:
        toks.append("X线片")
    if any(w in raw_nm for w in ("腹部X线", "腹部平片", "立位腹平片", "腹平片")):
        for syn in ("腹平片", "腹部平片"):
            if syn not in toks:
                toks.append(syn)
    if any(w in raw_nm for w in ("头颅CT", "颅脑CT", "头CT")):
        for syn in ("头CT", "头颅CT"):
            if syn not in toks:
                toks.append(syn)
    if "胸部CT" in raw_nm:
        for syn in ("肺CT", "胸CT"):
            if syn not in toks:
                toks.append(syn)
    if any(w in raw_nm for w in ("十二导联心电图", "12导联心电图", "常规心电图", "床旁心电图")) and "动态" not in raw_nm:
        for syn in ("心电图", "ECG"):
            if syn not in toks:
                toks.append(syn)
    return toks


_STRIP_INPT_RE = re.compile(r"(?:入院后|住院期间|住院复查|院内复查)[^。\n；;]*")


def _pre_admission_prior_text(script):
    dp = (script or {}).get("diagnosis_plan") or {}
    sec_pre = " ".join(
        str(sdx.get("basis") or "")
        for sdx in (dp.get("secondary_diagnoses") or [])
        if (sdx.get("source") or ("pre_existing" if sdx.get("at_admission") is True else "inpatient_new")) in ("pre_existing", "admit_finding")
    )
    return " ".join([
        str((script or {}).get("past_history") or ""),
        _STRIP_INPT_RE.sub("", str((script or {}).get("hpi") or "")),
        str(dp.get("prior_evidence_source") or ""),
        _STRIP_INPT_RE.sub("", sec_pre),
    ])


_EXAM_KIND_ALIASES = {
    "超声": "影像", "彩超": "影像", "b超": "影像", "x线": "影像", "x光": "影像",
    "dr": "影像", "ct": "影像", "cta": "影像", "mri": "影像", "mr": "影像",
    "磁共振": "影像", "平片": "影像", "胸片": "影像",
    "心电图": "功能", "ecg": "功能", "肺功能": "功能", "脑电图": "功能",
    "化验": "检验", "生化": "检验", "血常规": "检验", "实验室": "检验",
}

_BASIS_TYPE_ALIASES = {
    "trigger_exam": "symptom_or_exam_trigger", "exam_trigger": "symptom_or_exam_trigger",
    "symptom_trigger": "symptom_or_exam_trigger", "lab_trigger": "symptom_or_exam_trigger",
    "empiric": "empiric_admission", "admission_empiric": "empiric_admission",
    "postop": "postop_routine", "chronic": "chronic_continuation",
    "bedside": "bedside_status", "symptomatic": "bedside_status", "prn": "bedside_status",
}

_SUBDAILY_EVENING_RE = re.compile(
    r"(?:睡前|晚餐后|晚饭后|晚间|夜间|临睡前|2[0-3]:\d{2}|1[89]:\d{2})"
)
_PREOP_BEDSIDE_SANITIZE_RE = re.compile(
    r"[，,；;]?[^\n，,。；;]*(?:术后\s*第|切口|敷料|拆线|引流|安返病房)[^\n，,。；;]*"
)
_TOMORROW_DC_RE = re.compile(r"[，,；;]?(?:拟|计划|准备|可于|预计)?明日(?:可|拟)?(?:出院|办理出院)")
_PAST_SCAR_RE = re.compile(
    r"(?:既往|陈旧性|曾于?|曾行|外院|入院前|多年前|\d+[个]?月前|\d+年前)[^\n，,。；;]{0,24}(?:剖宫产术|手术|术后|切口|瘢痕|术(?!前))"
    r"|(?:结肠|直肠|胃|乳腺|肺|甲状腺|肿瘤|癌|恶性肿瘤|支架)[^\n，,。；;]{0,8}术后(?:辅助)?(?:化?疗|放疗|随访|复查)?"
    r"|术后辅助(?:化?疗|放疗|治疗)"
)

_DELAYED_SUBTYPE_WORDS = (
    "耐甲氧西林金黄色葡萄球菌", "化脓性", "坏疽性", "金黄色葡萄球菌", "耐甲氧西林", "葡萄球菌", "肺炎链球菌", "大肠埃希菌",
    "铜绿假单胞菌", "鲍曼不动杆菌", "肺炎克雷伯菌", "克雷伯菌", "MSSA", "MRSA",
    "低分化", "中分化", "高分化", "浸润性导管癌", "小细胞肺癌", "腺癌", "鳞癌",
)


def _norm_med_name(name):
    return re.sub(r"（[^）]*）|\([^\)]*\)|\s+", "", str(name or "")).lower()


def _norm_dose_freq(val):
    return re.sub(r"\s+", "", str(val or "")).lower()


def check_op_note_boundary_v10(text, surg):
    """Shared OP note boundary verifier used by fail-safe guard and unified 4-arm audit.

    Permits destination phrasing like '术毕送麻醉复苏室（PACU）继续监护观察'.
    Rejects ONLY PACU recovery courses/Steward/Aldrete scores, endotracheal extubation/awakening
    recovery narratives outside OP scope, or return-to-ward timestamps strictly after op_end_hm.
    """
    t = str(text or "")
    hits = []
    if re.search(
        r"Steward|Aldrete|PACU\s*(?:复苏|评分|苏醒|出室|观察后|期间)|麻醉复苏室\s*(?:复苏|评分|苏醒|出室)|"
        r"拔除气管插管|气管拔管|苏醒后(?:安返|返回|送回)病房|完全清醒后返回病房",
        t,
        re.I,
    ):
        hits.append((
            "op_pacu_or_post_end_leak",
            "op_pacu_or_post_end_leak 违规：手术记录(OP)严禁混入PACU复苏评分、气管拔管或苏醒后返房过程（仅可写术毕去向，复苏过程属ANES/POST职责）",
        ))
    if isinstance(surg, dict) and surg.get("op_end_hm"):
        op_end = str(surg["op_end_hm"])
        for m_hm in re.finditer(r"(\d{2}:\d{2})[^\n。；;]{0,12}(?:安返病房|返回病房|送回病房|转回病房|出PACU|PACU出室)", t):
            if m_hm.group(1) > op_end:
                hits.append((
                    "op_pacu_or_post_end_leak",
                    f"op_pacu_or_post_end_leak 违规：手术记录中出现晚于术毕时刻({op_end})的返房/出室时间 {m_hm.group(1)}",
                ))
                break
    return hits


def normalize_hold_windows_v10(raw_hw, strict=False):
    """Normalize hold_windows while rejecting malformed or reversed intervals without silent repair."""
    out = []
    seen = set()
    if raw_hw is None:
        return out
    if not isinstance(raw_hw, list):
        raise ValueError("CONTRACT_MED_INVALID_HOLD_WINDOW:hold_windows_must_be_list")
    for hw in raw_hw:
        if not isinstance(hw, dict):
            raise ValueError("CONTRACT_MED_INVALID_HOLD_WINDOW:entry_not_dict")
        if hw.get("start_day") is None or hw.get("end_day") is None:
            raise ValueError("CONTRACT_MED_INVALID_HOLD_WINDOW:missing_start_or_end_day")
        try:
            sd_h = int(hw["start_day"])
            ed_h = int(hw["end_day"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"CONTRACT_MED_INVALID_HOLD_WINDOW:non_integer_day:{hw}") from exc
        if ed_h < sd_h:
            raise ValueError(f"CONTRACT_MED_INVALID_HOLD_WINDOW:reversed_range:d{sd_h}-d{ed_h}")
        rsn = _strip_noise(str(hw.get("reason") or "阶段性暂停"))
        item = {"start_day": sd_h, "end_day": ed_h, "reason": rsn}
        for tk in ("hold_hm", "resume_hm", "start_hm", "end_hm"):
            if hw.get(tk):
                item[tk] = str(hw[tk]).strip()
        key = (
            sd_h, ed_h, rsn,
            item.get("hold_hm", ""), item.get("resume_hm", ""),
            item.get("start_hm", ""), item.get("end_hm", ""),
        )
        if key not in seen:
            seen.add(key)
            out.append(item)
    out.sort(key=lambda w: (w["start_day"], w["end_day"], w.get("hold_hm", ""), w["reason"]))
    return out


def _med_intervals_overlap(m1, m2, los):
    """Return True when two medication entries share strictly overlapping time intervals (stop_ts == next_start_ts is non-overlapping)."""
    if m1.get("start_day") is None or m2.get("start_day") is None:
        return True
    s1 = _ts(int(m1["start_day"]), m1.get("start_hm") or "00:00")
    s2 = _ts(int(m2["start_day"]), m2.get("start_hm") or "00:00")
    e1 = _ts(int(m1["stop_day"]), m1.get("stop_hm") or "23:59") if m1.get("stop_day") is not None else _ts(los, "23:59")
    e2 = _ts(int(m2["stop_day"]), m2.get("stop_hm") or "23:59") if m2.get("stop_day") is not None else _ts(los, "23:59")
    return not (e1 <= s2 or e2 <= s1)


def _med_semantic_identity_v10(m):
    """Exact semantic identity key for true duplicate detection (zero phase merging)."""
    hws = normalize_hold_windows_v10(m.get("hold_windows"))
    hw_key = tuple(
        (w["start_day"], w["end_day"], w.get("hold_hm", ""), w.get("resume_hm", ""), w.get("start_hm", ""), w.get("end_hm", ""), w["reason"])
        for w in hws
    )
    return (
        _norm_med_name(m.get("name")),
        str(m.get("route") or "").strip(),
        _norm_dose_freq(m.get("dose")),
        _norm_dose_freq(m.get("freq")),
        m.get("decide_day"),
        str(m.get("decide_hm") or "").strip(),
        m.get("start_day"),
        str(m.get("start_hm") or "").strip(),
        m.get("stop_day"),
        str(m.get("stop_hm") or "").strip(),
        bool(m.get("discharge_med")),
        hw_key,
        str(m.get("basis_type") or "").strip(),
        str(m.get("trigger_exam_id") or "").strip(),
        _strip_noise(str(m.get("target_condition") or "")).strip(),
        _strip_noise(str(m.get("indication") or "")).strip(),
    )


def normalize_and_guard_script_v10(script, profile):
    """Semantic-preserving canonicalizer: format/enum aliases + 100%-identical duplicate dedupe only.

    Never shifts lab/culture/bedside timestamps, never deletes exam_ids or clinical_distinction edges,
    never merges distinct medication phases, and never clears stop_day via discharge_med ORing.
    """
    if not isinstance(script, dict):
        return script
    diff = list(script.get("canonicalization_diff") or [])

    # 1. Pure format/enum alias normalization on exams
    exams = script.get("exams") or []
    for i_ex, ex in enumerate(exams):
        if not isinstance(ex, dict):
            continue
        raw_k = str(ex.get("kind") or "").strip()
        low_k = raw_k.lower()
        if low_k in _EXAM_KIND_ALIASES and _EXAM_KIND_ALIASES[low_k] != raw_k:
            new_k = _EXAM_KIND_ALIASES[low_k]
            ex["kind"] = new_k
            diff.append({"path": f"exams[{i_ex}].kind", "from": raw_k, "to": new_k, "reason": "enum_alias"})

    # 2. Pure format/enum alias normalization on medications & supportive_actions
    tr = script.get("treatments") or {}
    for list_k in ("medications", "supportive_actions"):
        for idx_i, item in enumerate(tr.get(list_k) or []):
            if not isinstance(item, dict):
                continue
            raw_bt = str(item.get("basis_type") or "").strip()
            low_bt = raw_bt.lower()
            if low_bt in _BASIS_TYPE_ALIASES and _BASIS_TYPE_ALIASES[low_bt] != raw_bt:
                new_bt = _BASIS_TYPE_ALIASES[low_bt]
                item["basis_type"] = new_bt
                diff.append({"path": f"treatments.{list_k}[{idx_i}].basis_type", "from": raw_bt, "to": new_bt, "reason": "enum_alias"})
            if "hold_windows" in item:
                norm_hw = normalize_hold_windows_v10(item.get("hold_windows"))
                if norm_hw != item.get("hold_windows"):
                    diff.append({"path": f"treatments.{list_k}[{idx_i}].hold_windows", "from": item.get("hold_windows"), "to": norm_hw, "reason": "hold_window_tuple_norm"})
                item["hold_windows"] = norm_hw

    # 3. 100%-identical duplicate medication removal ONLY + collision-safe med_order_id assignment
    raw_meds = list(tr.get("medications") or [])
    used_ids = set()
    id_to_ident = {}
    for idx_chk, m_chk in enumerate(raw_meds, 1):
        if not isinstance(m_chk, dict):
            raise ValueError(f"CONTRACT_MED_NOT_DICT:{idx_chk}")
        oid = str(m_chk.get("med_order_id") or "").strip()
        if oid:
            ident_chk = _med_semantic_identity_v10(m_chk)
            if oid in id_to_ident and id_to_ident[oid] != ident_chk:
                raise ValueError(f"CONTRACT_DUPLICATE_MED_ORDER_ID:{oid}")
            id_to_ident[oid] = ident_chk
            used_ids.add(oid)

    kept_meds = []
    seen_identities = set()
    next_num = 1
    for m in raw_meds:
        cp = dict(m)
        cp["hold_windows"] = normalize_hold_windows_v10(cp.get("hold_windows"))
        ident = _med_semantic_identity_v10(cp)
        if ident in seen_identities:
            diff.append({"path": "treatments.medications", "from": cp.get("name"), "to": "removed_exact_duplicate", "reason": "identical_duplicate"})
            continue
        seen_identities.add(ident)
        oid = str(cp.get("med_order_id") or "").strip()
        if not oid:
            while f"M{next_num}" in used_ids:
                next_num += 1
            oid = f"M{next_num}"
            used_ids.add(oid)
            next_num += 1
        cp["med_order_id"] = oid
        kept_meds.append(cp)
    tr["medications"] = kept_meds

    if diff:
        script["canonicalization_diff"] = diff
    return script


def _format_exam_line_v10(e, admit_date, clinical_cutoff=None, visibility_mode="causal"):
    od = int(e.get("order_day") or 0)
    od_s = _add_days_str(admit_date, od)
    ohm = str(e.get("order_hm") or "")
    has_rep = (e.get("result_day") is not None) and _is_valid_hm_v10(e.get("result_hm"))
    rd = int(e["result_day"]) if e.get("result_day") is not None else od
    rd_s = _add_days_str(admit_date, rd)
    rhm = str(e.get("result_hm") or "").strip()
    if visibility_mode == "unmasked" and clinical_cutoff is not None:
        if e.get("pending_at_discharge") or not has_rep:
            return f"- {e['name']}（{od_s} 第{od}天 {ohm}开具，出院时尚待回报）: {e.get('finding') or ''}"
        if _ts(rd, rhm) > clinical_cutoff:
            return f"- {e['name']} [未来将回报：{rd_s} {rhm}（第{rd}天），{od_s}开具]: {e.get('finding') or ''}"
    return f"- {e['name']}（{rd_s}回报（{od_s}采样/开具），第{rd}天）: {e.get('finding') or ''}"


def _select_visible_bedside_state_v10(script, now, spec_day, role="DAILY", visibility_mode="causal", profile=None):
    """Select bedside daily_state observable at now without falling back to future daily[0] or synthesizing clinical text."""
    daily = script.get("daily_states") or []
    surg = (script.get("treatments") or {}).get("surgery")
    surg_start_ts = _ts(int(surg["do_day"]), surg["op_start_hm"]) if (isinstance(surg, dict) and surg.get("do_day") is not None and _is_valid_hm_v10(surg.get("op_start_hm"))) else None
    surg_end_ts = _ts(int(surg["do_day"]), surg["op_end_hm"]) if (isinstance(surg, dict) and surg.get("do_day") is not None and _is_valid_hm_v10(surg.get("op_end_hm"))) else None
    ad = str((profile or {}).get("admit_date") or "")

    if visibility_mode == "unmasked":
        day_rows = [d for d in daily if int(d["day"]) == int(spec_day)]
        raw_ds = max(day_rows, key=lambda d: str(d.get("obs_hm") or "")) if day_rows else (daily[-1] if daily else None)
    else:
        cands = [
            d for d in daily
            if isinstance(d, dict) and d.get("day") is not None and _is_valid_hm_v10(d.get("obs_hm"))
            and _ts(int(d["day"]), str(d["obs_hm"]).strip()) <= now
        ]
        if surg_start_ts is not None and (surg_end_ts is None or now < surg_end_ts):
            cands = [d for d in cands if _ts(int(d["day"]), str(d["obs_hm"]).strip()) < surg_start_ts]
        raw_ds = max(cands, key=lambda d: _ts(int(d["day"]), str(d["obs_hm"]).strip())) if cands else None
        if role == "POST" and surg is not None and surg_end_ts is not None and visibility_mode == "causal":
            has_postop_cand = raw_ds is not None and _ts(int(raw_ds["day"]), str(raw_ds["obs_hm"]).strip()) >= surg_end_ts
            if not has_postop_cand:
                do_d_post = int(surg["do_day"])
                within_cut_cands = [
                    d for d in daily
                    if isinstance(d, dict) and d.get("day") is not None and int(d["day"]) == do_d_post
                    and _is_valid_hm_v10(d.get("obs_hm"))
                    and surg_end_ts <= _ts(int(d["day"]), str(d["obs_hm"]).strip()) <= now
                ]
                if within_cut_cands:
                    raw_ds = max(within_cut_cands, key=lambda d: str(d["obs_hm"]).strip())

    if raw_ds is None:
        return None

    obs_ts = _ts(int(raw_ds["day"]), str(raw_ds["obs_hm"]))
    if surg is None:
        ev_phase = "nonsurgical"
    elif obs_ts >= surg_end_ts:
        ev_phase = "postop"
    elif obs_ts < surg_start_ts:
        ev_phase = "preop"
    else:
        ev_phase = "intraop"

    bedside = str(raw_ds.get("bedside_symptoms_signs") or "")
    if visibility_mode == "causal" and (surg is None or now < surg_end_ts):
        bed_clean = _PAST_SCAR_RE.sub("", bedside)
        if re.search(r"术后|切口|敷料|拆线|安返病房", bed_clean):
            bedside = _PREOP_BEDSIDE_SANITIZE_RE.sub("", bedside).strip("，,；; ")
    if role == "DS":
        bedside = _TOMORROW_DC_RE.sub("", bedside).strip("，,；; ")

    mon_parts = []
    raw_mon = str(raw_ds.get("bedside_monitoring") or "").strip()
    if raw_mon:
        mon_parts.append(raw_mon)
    for t_obs in (raw_ds.get("timed_observations") or []):
        if isinstance(t_obs, dict) and t_obs.get("hm") and t_obs.get("text"):
            if visibility_mode == "unmasked" or _ts(int(raw_ds["day"]), str(t_obs["hm"])) <= now:
                mon_parts.append(f"{t_obs['hm']} {t_obs['text']}")
    mon_txt = "；".join(p for p in mon_parts if p).strip()

    if visibility_mode == "causal" and (surg is None or now < surg_end_ts):
        mon_txt = _PREOP_BEDSIDE_SANITIZE_RE.sub("", mon_txt).strip("，,；; ")

    cur_hm = str(now[1])
    if role != "DS" and mon_txt and (cur_hm < "18:00" or visibility_mode == "causal"):
        kept_mon = []
        for cl in re.split(r"[，,；;。]", mon_txt):
            c = cl.strip()
            if not c:
                continue
            m_ev = _SUBDAILY_EVENING_RE.search(c)
            if m_ev:
                m_hm = re.search(r"\b([01]\d|2[0-3]):([0-5]\d)\b", c)
                if m_hm and _ts(int(raw_ds["day"]), m_hm.group(0)) <= now:
                    kept_mon.append(c)
                continue
            kept_mon.append(c)
        mon_txt = "，".join(kept_mon)

    if visibility_mode == "causal" and role != "DS" and mon_txt:
        exams = (script or {}).get("exams") or []
        vis_names = {
            re.sub(r"（[^）]*）|\([^\)]*\)", "", str(e.get("name") or "")).strip()
            for e in exams
            if _exam_reported_at(e, now)
        }
        # Only inspect exams ALREADY ordered by now (pending reports), NEVER future un-ordered exams
        ordered_unrep_names = [
            re.sub(r"（[^）]*）|\([^\)]*\)", "", str(e.get("name") or "")).strip()
            for e in exams
            if _exam_ordered_at(e, now) and not _exam_reported_at(e, now)
        ]
        ordered_unrep_names = [fn for fn in ordered_unrep_names if len(fn) >= 3 and fn not in vis_names and fn not in ("血糖", "血压", "体温", "心率")]
        if ordered_unrep_names:
            kept_mon2 = [cl.strip() for cl in re.split(r"[，,；;。]", mon_txt) if cl.strip() and not any(fn in cl for fn in ordered_unrep_names)]
            mon_txt = "，".join(kept_mon2)

    obs_cal_hm = str(raw_ds["obs_hm"])
    if visibility_mode == "causal" and role == "POST" and obs_ts > now and _ts(int(raw_ds["day"]), "00:00") <= now:
        obs_cal_hm = str(now[1])
    obs_cal = f"{_add_days_str(ad, int(raw_ds['day']))} {obs_cal_hm}" if ad else f"第{raw_ds['day']}天 {obs_cal_hm}"
    obs_ctx = f"{ev_phase}_bedside" if ev_phase in ("postop", "preop", "nonsurgical") else ev_phase
    return {
        "day": int(raw_ds["day"]),
        "obs_hm": obs_cal_hm,
        "observation_at": obs_cal,
        "event_phase": ev_phase,
        "observation_context": obs_ctx,
        "document_cutoff": f"{_add_days_str(ad, int(now[0]))} {now[1]}" if ad else f"第{now[0]}天 {now[1]}",
        "T": raw_ds["T"],
        "P": raw_ds["P"],
        "R": raw_ds["R"],
        "SBP": raw_ds["SBP"],
        "DBP": raw_ds["DBP"],
        "bedside_symptoms_signs": bedside,
        "bedside_monitoring": mon_txt,
    }


def _parse_anes_timings(anes_detail, surg, meds, admit_date):
    """Extract structured catheter-removal / puncture / first-postop-dose timings via shared CDSS parser."""
    parsed = _cdss.parse_neuraxial_timings(anes_detail, surg=surg)
    out = {}
    if parsed.get("catheter_remove_hm"):
        out["catheter_remove_hm"] = parsed["catheter_remove_hm"]
    if parsed.get("catheter_remove_day") is not None:
        out["catheter_remove_day"] = parsed["catheter_remove_day"]
    if parsed.get("puncture_hm"):
        out["puncture_hm"] = parsed["puncture_hm"]
    if parsed.get("puncture_day") is not None:
        out["puncture_day"] = parsed["puncture_day"]
    if isinstance(surg, dict):
        sd = int(surg.get("do_day") or 0)
        for m in (meds or []):
            mname = str(m.get("name") or "")
            if any(k in mname for k in _ANTICOAG_OR_ANTIPLT_DRUGS) and m.get("start_day") is not None:
                if int(m["start_day"]) >= sd:
                    out["first_postop_anticoag"] = {
                        "name": mname,
                        "day": int(m["start_day"]),
                        "date": _add_days_str(admit_date, int(m["start_day"])),
                        "hm": str(m.get("start_hm") or ""),
                    }
                    break
    return out


def _compute_verified_antithrombotic_gaps(surg, meds, los, admit_date, allow_postop=True, cutoff_ts=None, is_planned_pre=False):
    """Compute exact hours and minutes between perioperative antithrombotic doses and puncture/surgery."""
    if not isinstance(surg, dict) or surg.get("do_day") is None:
        return []
    sd = int(surg["do_day"])
    if is_planned_pre:
        # Strictly B1-safe for PRE before surgery: never read postop op_start_hm or anesthesia_and_pacu_detail.
        ref_day = sd
        ref_hm = surg.get("planned_op_start_hm") or "09:00"
        ref_mins = _cdss._hm_to_total_mins(int(ref_day), str(ref_hm))
        if ref_mins is None:
            return []
        cutoff_mins = _to_mins(int(cutoff_ts[0]), str(cutoff_ts[1] or "23:59")) if cutoff_ts is not None else None
        ref_only_pre = False
        op_end_mins = None
        cat_rm_mins = None
        allow_postop = False
    else:
        anes_det = str(surg.get("anesthesia_and_pacu_detail") or "")
        parsed_nt = _cdss.parse_neuraxial_timings(anes_det, surg=surg)
        ref_day = parsed_nt.get("puncture_day") if parsed_nt.get("puncture_day") is not None else sd
        ref_hm = parsed_nt.get("puncture_hm") or surg.get("op_start_hm") or surg.get("planned_op_start_hm") or "09:00"
        ref_mins = _cdss._hm_to_total_mins(int(ref_day), str(ref_hm))
        if ref_mins is None:
            return []
        cutoff_mins = _to_mins(int(cutoff_ts[0]), str(cutoff_ts[1] or "23:59")) if cutoff_ts is not None else None
        if cutoff_mins is not None and ref_mins > cutoff_mins:
            ref_only_pre = True
        else:
            ref_only_pre = False
        op_end_hm = surg.get("op_end_hm") or surg.get("planned_op_end_hm") or ref_hm
        op_end_mins = _cdss._hm_to_total_mins(sd, str(op_end_hm))
        cat_rm_day = parsed_nt.get("catheter_remove_day")
        cat_rm_hm = parsed_nt.get("catheter_remove_hm")
        cat_rm_mins = (
            _cdss._hm_to_total_mins(int(cat_rm_day), str(cat_rm_hm))
            if (cat_rm_day is not None and cat_rm_hm)
            else None
        )
        if cutoff_mins is not None and cat_rm_mins is not None and cat_rm_mins > cutoff_mins:
            cat_rm_mins = None

    def _fmt_ts(tot_m):
        d_v = int(tot_m // 1440)
        hm_v = f"{(tot_m % 1440) // 60:02d}:{tot_m % 60:02d}"
        dt_v = _add_days_str(admit_date, d_v) if admit_date else f"第{d_v}天"
        return f"{dt_v}(第{d_v}天) {hm_v}"

    gaps = []
    for m in (meds or []):
        if not isinstance(m, dict):
            continue
        mname = str(m.get("name") or "").strip()
        gname = str(m.get("generic_name") or "").strip()
        if not any(k in mname or k in gname for k in _ANTICOAG_OR_ANTIPLT_DRUGS):
            continue
        if m.get("start_day") is None or not m.get("start_hm"):
            continue
        if cutoff_ts is not None and (m.get("decide_day") is not None and _is_valid_hm_v10(m.get("decide_hm"))):
            if _ts(int(m["decide_day"]), str(m["decide_hm"]).strip()) > cutoff_ts:
                continue
        elif cutoff_ts is not None and _ts(int(m["start_day"]), str(m["start_hm"]).strip()) > cutoff_ts:
            continue
        # Strictly B1-safe check: skip continuous uninterrupted antithrombotic orders (no visible hold or stop).
        hws = normalize_hold_windows_v10(m.get("hold_windows") or [])
        has_visible_hold = any(
            cutoff_ts is None
            or _ts(
                int(hw["start_day"]),
                str(hw.get("hold_hm") or hw.get("start_hm") or _cdss.DEFAULT_HOLD_START_HM).strip(),
            ) <= cutoff_ts
            for hw in hws
        )
        has_visible_stop = (
            m.get("stop_day") is not None
            and (
                cutoff_ts is None
                or _ts(int(m["stop_day"]), str(m.get("stop_hm") or "23:59").strip()) <= cutoff_ts
            )
        )
        doses = _cdss._enumerate_effective_doses_mins(m, los=los, discharge_hm="23:59")
        if doses is not None and cutoff_mins is not None:
            doses = [t for t in doses if t <= cutoff_mins]
        pre_last = None
        post_first = None
        if doses is not None:
            pre_cands = [t for t in doses if t <= ref_mins]
            post_cands = [t for t in doses if t > ref_mins]
            if pre_cands:
                pre_last = pre_cands[-1]
            if post_cands:
                post_first = post_cands[0]
        else:
            st_m = _cdss._hm_to_total_mins(int(m["start_day"]), str(m["start_hm"]))
            if st_m is not None and (cutoff_mins is None or st_m <= cutoff_mins):
                if st_m <= ref_mins:
                    pre_last = st_m
                else:
                    post_first = st_m
        if pre_last is not None and (not has_visible_hold) and (not has_visible_stop):
            continue
        if pre_last is None and (not allow_postop or ref_only_pre or post_first is None):
            continue
        entry = {"name": mname or gname}
        if not ref_only_pre:
            entry["ref_ts"] = _fmt_ts(ref_mins)
        if pre_last is not None and not ref_only_pre:
            diff_m = int(ref_mins - pre_last)
            if diff_m < 0:
                diff_m = 0
            gh, gm = divmod(diff_m, 60)
            entry["last_preop_ts"] = _fmt_ts(pre_last)
            entry["preop_gap_minutes"] = diff_m
            entry["preop_gap_hours"] = gh
            entry["preop_gap_rem_minutes"] = gm
            if is_planned_pre:
                entry["planned_preop_gap_text"] = f"{gh}小时{gm}分钟"
            else:
                entry["preop_gap_text"] = f"{gh}小时{gm}分钟"
        elif pre_last is not None:
            entry["last_preop_ts"] = _fmt_ts(pre_last)
        if allow_postop and (not ref_only_pre) and post_first is not None:
            base_post = cat_rm_mins if (cat_rm_mins is not None and cat_rm_mins <= post_first) else op_end_mins
            if base_post is not None and post_first >= base_post and (cutoff_mins is None or base_post <= cutoff_mins):
                pdiff_m = int(post_first - base_post)
                pgh, pgm = divmod(pdiff_m, 60)
                entry["first_postop_ts"] = _fmt_ts(post_first)
                entry["postop_restart_gap_minutes"] = pdiff_m
                entry["postop_restart_gap_text"] = f"{pgh}小时{pgm}分钟"
            if "postop_restart_gap_text" in entry and pre_last is not None and post_first >= pre_last:
                tdiff_m = int(post_first - pre_last)
                tgh, tgm = divmod(tdiff_m, 60)
                entry["total_interruption_gap_minutes"] = tdiff_m
                entry["total_interruption_gap_text"] = f"{tgh}小时{tgm}分钟"
        if "preop_gap_text" in entry or "planned_preop_gap_text" in entry or "postop_restart_gap_text" in entry:
            gaps.append(entry)
    return gaps


def reduce_medication_events_v10(
    profile, script, clinical_cutoff, knowledge_cutoff, prior_cutoff=None, visibility_mode="causal", role="DAILY", cur_day=0,
    spec=None, sanitize_fn=None,
):
    """Reduce medication lifecycle monotonically from one sorted chronological event stream.

    Guarantees active_meds, held_meds, stopped_meds, and med_changes_since_prev never contradict
    each other, and held_meds are strictly excluded from active_meds / continuing_meds.
    """
    ad = str(profile["admit_date"])
    los = int(profile["los"])
    meds = list((script.get("treatments") or {}).get("medications") or [])
    surg = (script.get("treatments") or {}).get("surgery")
    exams = list(script.get("exams") or [])

    def _safe_hw_reason(raw_rsn):
        rsn_s = str(raw_rsn or "阶段性暂停").strip() or "阶段性暂停"
        if visibility_mode == "causal" and role != "DS":
            clauses = []
            for cl_h in re.split(r"[，,；;。]+", rsn_s):
                c_h = cl_h.strip()
                if not c_h:
                    continue
                if re.search(r"(?:共|累计)?停(?:药|用|服)?\s*\d+\s*(?:天|日|周|小时|h)|(?:术后|恢复后|停药后)[^，,；;。]*(?:恢复|重启|续用|复服)", c_h):
                    continue
                clauses.append(c_h)
            rsn_s = "，".join(clauses) if clauses else "阶段性暂停"
            if callable(sanitize_fn) and spec is not None:
                return sanitize_fn(rsn_s, spec, script, profile, visibility_mode=visibility_mode, fallback="阶段性暂停")
        return rsn_s

    # Filter & deterministically sort ONLY meds visible at knowledge_cutoff so future meds never alter numbering/ordering
    raw_meds_all = list((script.get("treatments") or {}).get("medications") or [])
    vis_meds_unsorted = [
        m for m in raw_meds_all
        if isinstance(m, dict)
        and m.get("decide_day") is not None
        and _is_valid_hm_v10(m.get("decide_hm"))
        and _ts(int(m["decide_day"]), str(m["decide_hm"]).strip()) <= knowledge_cutoff
    ]
    meds = sorted(
        vis_meds_unsorted,
        key=lambda m: (
            int(m["decide_day"]),
            str(m.get("decide_hm") or "00:00"),
            int(m["start_day"]) if m.get("start_day") is not None else 999,
            str(m.get("start_hm") or "99:99"),
            str(m.get("name") or ""),
            str(m.get("dose") or ""),
            str(m.get("route") or ""),
            str(m.get("freq") or ""),
        ),
    )

    # Build unified event stream (clipping hold resumes/starts past visible stop_ts)
    _EV_PRIO = {"decide": 0, "start": 1, "hold_start": 2, "hold_resume": 3, "stop": 4}
    events = []
    med_hws = {}
    for idx_m, m in enumerate(meds):
        hws = normalize_hold_windows_v10(m.get("hold_windows"))
        med_hws[idx_m] = hws
        has_vis_stop = (
            m.get("stop_day") is not None
            and _is_valid_hm_v10(m.get("stop_hm") or "23:59")
            and _ts(int(m["stop_day"]), str(m.get("stop_hm") or "23:59").strip()) <= knowledge_cutoff
        )
        stop_ts_m = _ts(int(m["stop_day"]), str(m.get("stop_hm") or "23:59").strip()) if has_vis_stop else None
        events.append((_ts(int(m["decide_day"]), str(m["decide_hm"]).strip()), _EV_PRIO["decide"], idx_m, "decide", m, None))
        if m.get("start_day") is not None and _is_valid_hm_v10(m.get("start_hm")):
            sts_m = _ts(int(m["start_day"]), str(m["start_hm"]).strip())
            if sts_m <= knowledge_cutoff:
                events.append((sts_m, _EV_PRIO["start"], idx_m, "start", m, None))
        for hw_idx, hw in enumerate(hws):
            hsd = int(hw["start_day"])
            raw_hs_hm = hw.get("hold_hm") or hw.get("start_hm")
            if raw_hs_hm is not None and not _is_valid_hm_v10(raw_hs_hm):
                continue
            hs_hm = str(raw_hs_hm or _cdss.DEFAULT_HOLD_START_HM).strip()
            hs_ts = _ts(hsd, hs_hm)
            if hs_ts > knowledge_cutoff or (stop_ts_m is not None and hs_ts >= stop_ts_m):
                continue
            events.append((hs_ts, _EV_PRIO["hold_start"], idx_m, "hold_start", m, (hw_idx, hw)))
            if hw.get("end_day") is not None:
                hed = int(hw["end_day"])
                res_d = hed + 1
                raw_res_hm = hw.get("resume_hm") or hw.get("end_hm")
                if raw_res_hm is not None and not _is_valid_hm_v10(raw_res_hm):
                    continue
                res_hm = str(raw_res_hm or _cdss.DEFAULT_HOLD_RESUME_HM).strip()
                res_ts = _ts(res_d, res_hm)
                if res_ts <= knowledge_cutoff and (stop_ts_m is None or res_ts < stop_ts_m):
                    events.append((res_ts, _EV_PRIO["hold_resume"], idx_m, "hold_resume", m, (hw_idx, hw)))
        if stop_ts_m is not None:
            events.append((stop_ts_m, _EV_PRIO["stop"], idx_m, "stop", m, None))

    if surg and surg.get("has_drain") and surg.get("drain_remove_day") is not None:
        drd = int(surg["drain_remove_day"])
        dr_hm = str(surg.get("drain_remove_hm") or "08:30")
        events.append((_ts(drd, dr_hm), 5, -1, "drain_remove", surg, None))

    events.sort(key=lambda x: (x[0], x[1], x[2]))

    # Track per-med state up to clinical_cutoff (and knowledge_cutoff for unmasked)
    med_states = {
        idx_m: {
            "decided": False,
            "started": False,
            "future_scheduled": False,
            "held": False,
            "active_hws": {},
            "just_resumed_hw": None,
            "stopped": False,
            "visible_hws": [],
        }
        for idx_m in range(len(meds))
    }

    med_changes_since_prev = []
    for ev_ts, _, idx_m, kind, obj, hw_pack in events:
        if ev_ts > knowledge_cutoff:
            continue
        is_future_unmasked = (visibility_mode == "unmasked" and ev_ts > clinical_cutoff)
        if kind == "drain_remove":
            if prior_cutoff is not None and prior_cutoff < ev_ts <= knowledge_cutoff:
                drd = int(obj["drain_remove_day"])
                fut_lbl = "（未来计划）" if is_future_unmasked else ""
                med_changes_since_prev.append(f"拔除引流管{fut_lbl}：{_add_days_str(ad, drd)}（第{drd}天）拔除术后引流管")
            continue

        st = med_states[idx_m]
        m = obj
        med_id = str(m.get("med_order_id") or f"M{idx_m + 1}")
        show_med_hm = _med_needs_exact_hm(m)
        if kind == "decide":
            st["decided"] = True
            if prior_cutoff is not None and prior_cutoff < ev_ts <= knowledge_cutoff:
                sts = _ts(int(m["start_day"]), m["start_hm"])
                if sts > knowledge_cutoff:
                    med_changes_since_prev.append(f"新拟定 [{med_id}]：{m['name']} {m['dose']} {m['route']} {m['freq']}（待执行）")
        elif kind == "start":
            if is_future_unmasked:
                st["future_scheduled"] = True
            else:
                st["started"] = True
            if prior_cutoff is not None and prior_cutoff < ev_ts <= knowledge_cutoff:
                sdate = _add_days_str(ad, m["start_day"])
                shm_str = f" {m['start_hm']}" if (show_med_hm and m.get("start_hm")) else ""
                tgt = m.get("target_condition") or m.get("indication") or ""
                if is_future_unmasked:
                    med_changes_since_prev.append(
                        f"未来计划启用 [{med_id}]（{sdate}{shm_str} 第{m['start_day']}天）：{m['name']} {m['dose']} {m['route']} {m['freq']}（目标：{tgt}）"
                    )
                elif int(m["start_day"]) == cur_day:
                    med_changes_since_prev.append(
                        f"今日 {sdate}{shm_str}（第{cur_day}天）新启用 [{med_id}]：{m['name']} {m['dose']} {m['route']} {m['freq']}（目标：{tgt}）"
                    )
                else:
                    med_changes_since_prev.append(
                        f"前序时段已启用 [{med_id}]（{sdate}{shm_str} 第{m['start_day']}天）：{m['name']} {m['dose']} {m['route']} {m['freq']}（目标：{tgt}）"
                    )
        elif kind == "hold_start":
            hw_idx, hw = hw_pack
            st["visible_hws"].append(hw)
            if ev_ts <= clinical_cutoff and not st["stopped"]:
                st["active_hws"][hw_idx] = hw
                st["held"] = bool(st["active_hws"])
            if prior_cutoff is not None and prior_cutoff < ev_ts <= knowledge_cutoff and not st["stopped"]:
                hsd = int(hw["start_day"])
                hs_hm_s = f" {hw['hold_hm']}" if (show_med_hm and hw.get("hold_hm")) else ""
                med_changes_since_prev.append(
                    f"阶段性暂停 [{med_id}]：{m['name']}（{_add_days_str(ad, hsd)}{hs_hm_s} 第{hsd}天起暂停，原因：{_safe_hw_reason(hw.get('reason'))}）"
                )
        elif kind == "hold_resume":
            hw_idx, hw = hw_pack
            if st["stopped"]:
                continue
            if ev_ts <= clinical_cutoff:
                st["active_hws"].pop(hw_idx, None)
                st["held"] = bool(st["active_hws"])
                if not st["held"]:
                    if int(hw["end_day"]) + 1 == cur_day or (prior_cutoff is not None and prior_cutoff < ev_ts <= clinical_cutoff):
                        st["just_resumed_hw"] = hw
            if prior_cutoff is not None and prior_cutoff < ev_ts <= knowledge_cutoff and not st["active_hws"]:
                res_d = int(hw["end_day"]) + 1
                res_hm_s = f" {hw['resume_hm']}" if (show_med_hm and hw.get("resume_hm")) else ""
                med_changes_since_prev.append(
                    f"恢复使用 [{med_id}]：{m['name']}（{_add_days_str(ad, res_d)}{res_hm_s} 第{res_d}天起恢复使用）"
                )
        elif kind == "stop":
            if ev_ts <= clinical_cutoff:
                st["stopped"] = True
                st["active_hws"].clear()
                st["held"] = False
                st["just_resumed_hw"] = None
            if prior_cutoff is not None and prior_cutoff < ev_ts <= knowledge_cutoff:
                sp_d = int(m["stop_day"])
                sp_date = _add_days_str(ad, sp_d)
                sp_hm_s = f" {m['stop_hm']}" if (show_med_hm and m.get("stop_hm")) else ""
                if is_future_unmasked:
                    sp_lbl = f"计划于 {sp_date}{sp_hm_s}（第{sp_d}天）停用"
                elif sp_d == cur_day:
                    sp_lbl = f"今日 {sp_date}{sp_hm_s}（第{sp_d}天）停用"
                else:
                    sp_lbl = f"已于 {sp_date}{sp_hm_s}（第{sp_d}天）停用"
                med_changes_since_prev.append(f"停用短程医嘱 [{med_id}]：{m['name']}（{sp_lbl}）")

    active_meds = []
    held_meds = []
    newly_started_meds = []
    continuing_meds = []
    decided_pending_meds = []
    future_planned_meds = []
    stopped_meds = []
    active_med_ids = []
    decided_pending_med_ids = []
    held_med_ids = []
    stopped_med_ids = []
    not_yet_started_med_ids = []
    inpatient_med_course = []
    med_decision_evidence_bounds = []
    discharge_meds = []
    held_at_discharge_meds = []

    def _hw_course_segs(hw_items, stop_ts_ord=None, show_hm=False):
        intervals = []
        for hw in hw_items:
            hsd, hed = int(hw["start_day"]), int(hw["end_day"])
            hs_hm = str(hw.get("hold_hm") or hw.get("start_hm") or _cdss.DEFAULT_HOLD_START_HM)
            res_d = hed + 1
            res_hm = str(hw.get("resume_hm") or hw.get("end_hm") or _cdss.DEFAULT_HOLD_RESUME_HM)
            hs_ts = _ts(hsd, hs_hm)
            res_ts = _ts(res_d, res_hm)
            if stop_ts_ord is not None and hs_ts >= stop_ts_ord:
                continue
            rsn = _safe_hw_reason(hw.get("reason"))
            intervals.append([hs_ts, res_ts, hs_hm, res_hm, [rsn]])
        if not intervals:
            return ""
        intervals.sort(key=lambda x: (x[0], x[1]))
        merged = [intervals[0]]
        for cur in intervals[1:]:
            prev = merged[-1]
            if cur[0] <= prev[1]:
                if cur[1] > prev[1]:
                    prev[1] = cur[1]
                    prev[3] = cur[3]
                for r in cur[4]:
                    if r not in prev[4]:
                        prev[4].append(r)
            else:
                merged.append(cur)

        segs = []
        for m_hs, m_res, m_hs_hm, m_res_hm, rsn_list in merged:
            hsd = int(m_hs[0])
            res_d = int(m_res[0])
            hs_dt = _add_days_str(ad, hsd)
            rsn_txt = "；".join(rsn_list)
            hs_hm_s = f" {m_hs_hm}" if (show_hm and m_hs_hm) else ""
            res_hm_s = f" {m_res_hm}" if (show_hm and m_res_hm) else ""
            if stop_ts_ord is not None and m_res >= stop_ts_ord:
                segs.append(f"{hs_dt}{hs_hm_s}(第{hsd}天)起暂停至停药（原因：{rsn_txt}）")
            elif m_res <= knowledge_cutoff and res_d <= los:
                segs.append(f"{hs_dt}{hs_hm_s}(第{hsd}天)起暂停（原因：{rsn_txt}），{_add_days_str(ad, res_d)}{res_hm_s}(第{res_d}天)恢复使用")
            elif visibility_mode == "unmasked" and m_res > clinical_cutoff and res_d <= los:
                he_d = res_d - 1
                segs.append(f"{hs_dt}{hs_hm_s}(第{hsd}天)至{_add_days_str(ad, he_d)}(第{he_d}天)暂停（原因：{rsn_txt}）")
            else:
                segs.append(f"{hs_dt}{hs_hm_s}(第{hsd}天)起暂停（原因：{rsn_txt}）")
        return "；".join(segs)

    for idx_m, m in enumerate(meds):
        st = med_states[idx_m]
        med_id = str(m.get("med_order_id") or f"M{idx_m + 1}")
        if _ts(int(m["start_day"]), str(m.get("start_hm") or "00:00")) > clinical_cutoff:
            not_yet_started_med_ids.append(med_id)
        if not st["decided"]:
            continue
        show_med_hm = _med_needs_exact_hm(m)
        sdate = _add_days_str(ad, m["start_day"])
        shm_str = f" {m['start_hm']}" if (show_med_hm and m.get("start_hm")) else ""
        ind_txt = str(m.get("indication") or "")
        if visibility_mode == "causal" and role != "DS" and ind_txt:
            ind_fallback = str(m.get("target_condition") or "结合临床指征")
            kept_ind = [
                cl_i.strip()
                for cl_i in re.split(r"[；;。，,]", ind_txt)
                if cl_i.strip()
                and not (
                    re.search(r"(?:后|时)(?:停用|停药|降阶梯停用)|序贯口服|出院后继续", cl_i)
                    and not re.search(r"拟|计划|预计", cl_i)
                )
            ]
            ind_txt = "，".join(kept_ind) if kept_ind else ind_fallback
            if callable(sanitize_fn) and spec is not None:
                ind_txt = sanitize_fn(
                    ind_txt, spec, script, profile, visibility_mode=visibility_mode,
                    fallback=ind_fallback,
                )
        iv_spec_txt = str(m.get("iv_rate_spec") or "").strip()
        iv_part = f" [输注规格：{iv_spec_txt}]" if iv_spec_txt else ""
        desc = f"{m['name']} {m['dose']} {m['route']} {m['freq']}{iv_part}（适应证：{ind_txt}）"
        if st["future_scheduled"] and not st["started"]:
            future_planned_meds.append(f"[{med_id}] {desc} [未来计划：{sdate}{shm_str} 第{m['start_day']}天启用]")
            inpatient_med_course.append(f"{sdate}(第{m['start_day']}天){shm_str} 计划启用 [{med_id}] {desc}")
            continue
        if not st["started"]:
            decided_pending_med_ids.append(med_id)
            decided_pending_meds.append(f"[{med_id}] {desc} [已决定，尚未执行]")
            continue

        sp_d = m.get("stop_day")
        sp_hm = m.get("stop_hm") or "23:59"
        has_vis_stop = (sp_d is not None) and _is_valid_hm_v10(sp_hm) and (_ts(int(sp_d), str(sp_hm).strip()) <= knowledge_cutoff)
        vis_hws = st["visible_hws"]
        is_prn = bool(re.search(r"prn|必要时", str(m.get("freq") or ""), re.I))

        # Decision-time evidence bounds for stopped meds (strictly gated by visible stop_ts <= knowledge_cutoff)
        if has_vis_stop:
            sp_d_i = int(sp_d)
            surg_vis_ok = isinstance(surg, dict) and surg.get("do_day") is not None and _is_valid_hm_v10(surg.get("op_end_hm")) and _ts(int(surg["do_day"]), str(surg["op_end_hm"]).strip()) <= knowledge_cutoff
            surg_do_d = int(surg["do_day"]) if surg_vis_ok else None
            surg_op_s = str(surg.get("op_start_hm") or "") if surg_vis_ok else ""
            surg_op_e = str(surg.get("op_end_hm") or "") if surg_vis_ok else ""
            pre_ids, post_ids = [], []
            for ex in exams:
                if not _exam_reported_at(ex, knowledge_cutoff):
                    if _exam_ordered_at(ex, knowledge_cutoff) and (role == "DS" or visibility_mode == "unmasked"):
                        post_ids.append(f"{ex.get('id')}({ex.get('name')},待回报)")
                    continue
                e_rd = int(ex["result_day"])
                e_rhm = str(ex.get("result_hm") or "23:59")
                lbl_e = f"{ex.get('id')}({ex.get('name')},第{ex['result_day']}天)"
                cross_surg_post = (
                    surg_do_d is not None
                    and e_rd == sp_d_i == surg_do_d
                    and surg_op_s
                    and surg_op_e
                    and sp_hm < surg_op_s
                    and e_rhm >= surg_op_e
                )
                if e_rd > sp_d_i or cross_surg_post:
                    post_ids.append(lbl_e)
                else:
                    pre_ids.append(lbl_e)
            stop_ts = _ts(sp_d_i, sp_hm)
            if stop_ts <= clinical_cutoff or visibility_mode == "unmasked":
                med_decision_evidence_bounds.append({
                    "med_order_id": med_id,
                    "drug": m["name"],
                    "stop_day": sp_d_i,
                    "stop_hm": sp_hm,
                    "stop_date": _add_days_str(ad, sp_d_i),
                    "pre_stop_exams": pre_ids,
                    "post_stop_exams": post_ids,
                    "rule": (
                        f"停药日期 {_add_days_str(ad, sp_d_i)}（第{sp_d_i}天）；跨日/跨手术阶段晚于停药的检查：{'、'.join(post_ids)}"
                        if post_ids else ""
                    ),
                })

        stop_ts_ord = _ts(int(sp_d), sp_hm) if has_vis_stop else None
        if st["stopped"]:
            # Never revive a stopped order via discharge_med!
            sp_date = _add_days_str(ad, sp_d) if has_vis_stop else _add_days_str(ad, cur_day)
            sp_d_eff = int(sp_d) if has_vis_stop else cur_day
            sp_hm_s = f" {m['stop_hm']}" if (has_vis_stop and show_med_hm and m.get("stop_hm")) else ""
            stop_lbl = f"今日停用（{sp_date}{sp_hm_s}，第{sp_d_eff}天）" if sp_d_eff == cur_day else f"已于 {sp_date}{sp_hm_s}（第{sp_d_eff}天）停用"
            hw_seg_s = _hw_course_segs(vis_hws, stop_ts_ord=stop_ts_ord, show_hm=show_med_hm) if vis_hws else ""
            hw_txt = f"（期间暂停恢复：{hw_seg_s}）" if hw_seg_s else ""
            stopped_med_ids.append(med_id)
            stopped_meds.append(f"[{med_id}] {m['name']} {m['dose']} {m['route']} {m['freq']}（{sdate}{shm_str} 第{m['start_day']}天启用，{stop_lbl}）")
            inpatient_med_course.append(f"{sdate}(第{m['start_day']}天){shm_str} 启用 [{med_id}] {desc}{hw_txt} -> {stop_lbl}")
            continue

        # Paused drugs go ONLY to held_meds, NEVER into active_meds, continuing_meds, or discharge_meds!
        if st["held"] and st["active_hws"]:
            earliest_hw = min(st["active_hws"].values(), key=lambda w: (int(w["start_day"]), int(w["end_day"])))
            hsd = int(earliest_hw["start_day"])
            hs_dt = _add_days_str(ad, hsd)
            rsn = _safe_hw_reason(earliest_hw.get("reason"))
            held_med_ids.append(med_id)
            held_meds.append(f"[{med_id}] {desc} [暂停期：自 {hs_dt}(第{hsd}天)起暂停，原因：{rsn}]")
            if (role == "DS" or visibility_mode == "unmasked") and m.get("discharge_med"):
                held_at_discharge_meds.append({
                    "med_order_id": med_id, "name": m["name"], "generic_name": m.get("generic_name"),
                    "dose": m["dose"], "route": m["route"], "freq": m["freq"],
                    "iv_rate_spec": m.get("iv_rate_spec"), "discharge_course": m.get("discharge_course"),
                    "indication": ind_txt, "reason": rsn,
                })
            if role == "DS":
                hw_seg_str = _hw_course_segs(vis_hws, stop_ts_ord=stop_ts_ord, show_hm=show_med_hm) if vis_hws else f"{hs_dt}(第{hsd}天)起暂停（原因：{rsn}）"
                inpatient_med_course.append(
                    f"{sdate}(第{m['start_day']}天){shm_str} 启用 [{med_id}] {desc} -> 住院期间{hw_seg_str}，出院时仍处于暂停期（未列入有效出院带药）"
                )
            else:
                inpatient_med_course.append(
                    f"{sdate}(第{m['start_day']}天){shm_str} 启用 [{med_id}] {desc} -> 自 {hs_dt}(第{hsd}天)起暂停（{rsn}）"
                )
            continue

        if (role == "DS" or visibility_mode == "unmasked") and m.get("discharge_med"):
            hw_seg_dc = _hw_course_segs(vis_hws, stop_ts_ord=stop_ts_ord, show_hm=show_med_hm) if vis_hws else ""
            if hw_seg_dc:
                dc_note = f" -> 住院期间分段使用（{hw_seg_dc}），出院时转为出院带药继续服用"
            elif is_prn:
                dc_note = " -> 住院期间按需使用（PRN医嘱，按实际需要给药），出院时转为出院带药按需使用"
            else:
                dc_note = " -> 住院期间连续医嘱阶段用药（无明确暂停记录），出院时转为出院带药继续服用"
            discharge_meds.append({
                "med_order_id": med_id,
                "name": m["name"],
                "generic_name": m.get("generic_name"),
                "dose": m["dose"],
                "route": m["route"],
                "freq": m["freq"],
                "iv_rate_spec": m.get("iv_rate_spec"),
                "discharge_course": m.get("discharge_course"),
                "indication": ind_txt,
                "is_prn": is_prn,
            })
        else:
            dc_note = " -> 住院延续至出院"
        inpatient_med_course.append(f"{sdate}(第{m['start_day']}天){shm_str} 启用 [{med_id}] {desc}{dc_note if role == 'DS' else ''}")

        active_med_ids.append(med_id)
        if st["just_resumed_hw"] is not None:
            res_d = int(st["just_resumed_hw"]["end_day"]) + 1
            res_dt = _add_days_str(ad, res_d)
            tag = f"[自 {res_dt}(第{res_d}天)起恢复使用]"
            newly_started_meds.append(f"[{med_id}] {desc} {tag}")
            active_meds.append(f"[{med_id}] {desc} {tag}")
        elif role in ("HR", "FP") or prior_cutoff is None or _ts(int(m["start_day"]), m["start_hm"]) > prior_cutoff:
            if int(m["start_day"]) == cur_day:
                tag = f"[今日 {sdate}{shm_str} 第{cur_day}天新启用]"
            else:
                tag = f"[前序已于 {sdate}{shm_str} 第{m['start_day']}天启用]"
            newly_started_meds.append(f"[{med_id}] {desc} {tag}")
            active_meds.append(f"[{med_id}] {desc} {tag}")
        else:
            tag = f"[自 {sdate}{shm_str} 第{m['start_day']}天起延续]"
            continuing_meds.append(f"[{med_id}] {desc} {tag}")
            active_meds.append(f"[{med_id}] {desc} {tag}")

    return {
        "active_meds": active_meds,
        "held_meds": held_meds,
        "newly_started_meds": newly_started_meds,
        "continuing_meds": continuing_meds,
        "decided_pending_meds": decided_pending_meds,
        "future_planned_meds": future_planned_meds,
        "stopped_meds": stopped_meds,
        "active_med_ids": active_med_ids,
        "decided_pending_med_ids": decided_pending_med_ids,
        "held_med_ids": held_med_ids,
        "stopped_med_ids": stopped_med_ids,
        "not_yet_started_med_ids": not_yet_started_med_ids,
        "discharge_meds": discharge_meds,
        "held_at_discharge_meds": held_at_discharge_meds,
        "inpatient_med_course": inpatient_med_course,
        "med_changes_since_prev": med_changes_since_prev,
        "med_decision_evidence_bounds": med_decision_evidence_bounds,
    }


def get_effective_discharge_meds_v10(profile, script, specs=None):
    """Single source of truth for effective discharge meds vs held-at-discharge orders at canonical discharge_at (R3-03)."""
    los = int((profile or {}).get("los") or 6)
    dc_ts = get_discharge_cutoff(profile, specs=specs, script=script)
    res = reduce_medication_events_v10(
        profile, script, dc_ts, dc_ts,
        prior_cutoff=None, visibility_mode="causal", role="DS", cur_day=los,
    )
    return {
        "effective": list(res.get("discharge_meds") or []),
        "held_at_discharge": list(res.get("held_at_discharge_meds") or []),
        "inpatient_med_course": list(res.get("inpatient_med_course") or []),
    }


def _uacr_stage_from_finding(txt):
    """Parse explicit A1/A2/A3 staging from an exam finding string (unit-aware mg/g vs mg/mmol vs 24h protein, rejecting mg/L)."""
    s = str(txt or "")
    m_st = re.search(r"\bA([1-3])\b", s)
    if m_st:
        return f"A{m_st.group(1)}"
    m_val = re.search(
        r"(?:UACR|尿白蛋白\s*/\s*肌酐(?:比值)?|尿白蛋白肌酐比|尿微量白蛋白\s*/\s*肌酐)[^\d\n]{0,10}(\d+(?:\.\d+)?)\s*(mg/mmol|mg/g)\b",
        s, re.I,
    )
    if m_val:
        v = float(m_val.group(1))
        unit = str(m_val.group(2)).lower()
        if unit == "mg/mmol":
            return "A1" if v < 3.0 else ("A2" if v <= 30.0 else "A3")
        return "A1" if v < 30.0 else ("A2" if v <= 300.0 else "A3")
    m_24h = re.search(
        r"24\s*(?:小时|h)\s*尿(?:总)?蛋白(?:定量)?[^\d\n]{0,10}(\d+(?:\.\d+)?)\s*(g(?:/24h)?|mg(?:/24h)?)\b",
        s, re.I,
    )
    if m_24h:
        v24 = float(m_24h.group(1))
        u24 = str(m_24h.group(2)).lower()
        mg24 = v24 * 1000.0 if u24.startswith("g") else v24
        return "A1" if mg24 < 30.0 else ("A2" if mg24 <= 300.0 else "A3")
    return None


def _egfr_stage_from_finding(txt):
    """Parse explicit KDIGO G-stage from an exam finding string."""
    s = str(txt or "")
    m_st = re.search(r"\bG([1-5][ab]?)\b", s)
    if m_st:
        return f"G{m_st.group(1)}"
    m_val = re.search(r"(?:eGFR|估算肾小球滤过率|肾小球滤过率)(?:\s*[（(][^）)\n]{0,24}[）)])?\s*[:：约=]?\s*(?:约为?|约)?\s*(\d+(?:\.\d+)?)", s, re.I)
    if m_val:
        val = float(m_val.group(1))
        if abs(val - 1.73) >= 0.02:
            if val >= 90.0:
                return "G1"
            if val >= 60.0:
                return "G2"
            if val >= 45.0:
                return "G3a"
            if val >= 30.0:
                return "G3b"
            if val >= 15.0:
                return "G4"
            return "G5"
    return None


_NEG_PHRASE_EXTRA_RE = re.compile(
    r"(?:未检出|未发现|未见|未提示|未生长|无|否认|排除)[^。\n；;，,]*"
)


def _strip_negated_v10(s):
    return _NEG_PHRASE_EXTRA_RE.sub("", _strip_negated_phrases(str(s or "")))


_DX_PAREN_UNIT_VAL_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:mmol/L|μmol/L|umol/L|mg/L|ng/mL|ng/ml|pg/mL|pg/ml|g/L|U/L|mL/min|ml/min|mg/g|mg/mmol|×10\^9/L|cm|mm|mmHg|kPa|%|％|次/分)",
    re.I,
)
_DX_PAREN_SCORE_RE = re.compile(
    r"(?:SOFA|qSOFA|APACHE|NIHSS|Child-Pugh|MELD|CURB-65|GRACE|LVEF|FEV1|HbA1c|WHO|Garden|ARCO|Ficat|Kellgren|Schatzker|Neer)\s*(?:评分|增量|得分|分级|级别|分型|分期)?\s*(?:>=|≥|>|=|:|：)?\s*(?:\d+(?:\.\d+)?|[IⅠ-ⅣIV]+)",
    re.I,
)
_DX_PAREN_SCORE_ALIASES = {
    "LVEF": r"(?:LVEF|左室射血分数|左心室射血分数|射血分数|EF值)",
    "FEV1": r"(?:FEV1|第一秒用力呼气容积|一秒率)",
    "HBA1C": r"(?:HbA1c|糖化血红蛋白)",
    "WHO": r"(?:WHO|世界卫生组织|分级)",
}
_DX_PAREN_ORGAN_KW = ("肌酐", "胆红素", "血小板", "乳酸", "氧分压", "氧合指数")


def _find_unreported_dx_paren_qualifiers_v12(script, clinical_cutoff, role="DAILY"):
    """Identify parenthetical diagnostic lab/score/new-complication qualifiers unsupported before clinical_cutoff (strictly Non-Interfering)."""
    dp = (script or {}).get("diagnosis_plan") or {}
    exams = [e for e in ((script or {}).get("exams") or []) if isinstance(e, dict)]
    ex_map = {str(e.get("id") or ""): e for e in exams}
    candidates = [str(dp.get("primary_dx_full") or "")]
    for sdx in (dp.get("secondary_diagnoses") or []):
        if not isinstance(sdx, dict):
            continue
        src = sdx.get("source") or ("pre_existing" if sdx.get("at_admission") is True else "inpatient_new")
        if src in ("pre_existing", "admit_finding"):
            candidates.append(str(sdx.get("name") or ""))

    sec_pre = " ".join(
        str(sdx.get("basis") or "")
        for sdx in (dp.get("secondary_diagnoses") or [])
        if isinstance(sdx, dict)
        and (sdx.get("source") or ("pre_existing" if sdx.get("at_admission") is True else "inpatient_new")) in ("pre_existing", "admit_finding")
    )
    prior_txt = " ".join([
        str((script or {}).get("past_history") or ""),
        _STRIP_INPT_RE.sub("", str((script or {}).get("hpi") or "")),
        str(dp.get("prior_evidence_source") or ""),
        str((script or {}).get("general_pe") or ""),
        str((script or {}).get("specialty_pe") or ""),
        _STRIP_INPT_RE.sub("", sec_pre),
    ])
    rep_ex = [e for e in exams if _exam_reported_at(e, clinical_cutoff)]
    ordered_unrep_ex = [e for e in exams if _exam_ordered_at(e, clinical_cutoff) and not _exam_reported_at(e, clinical_cutoff)]
    vis_txt = prior_txt + " " + " ".join(str(e.get("finding") or "") for e in rep_ex)
    can_mask_unsupported = (role != "DS") or bool(ordered_unrep_ex)

    inpt_unrep_names = []
    for sdx in (dp.get("secondary_diagnoses") or []):
        if not isinstance(sdx, dict):
            continue
        src = sdx.get("source") or ("admit_finding" if sdx.get("at_admission") is True else "inpatient_new")
        if src != "inpatient_new":
            continue
        ex = ex_map.get(str(sdx.get("exam_id") or ""))
        is_unrep = (ex is not None and not _exam_reported_at(ex, clinical_cutoff)) or (ex is None and clinical_cutoff <= (0, "09:30"))
        if is_unrep:
            nm = re.sub(r"[（(][^）)]*[）)]|\s+", "", str(sdx.get("name") or ""))
            if len(nm) >= 3:
                inpt_unrep_names.append(nm)

    blocked = []
    for dx_cand in candidates:
        if "（" not in dx_cand and "(" not in dx_cand:
            continue
        for m_p in re.finditer(r"[（(]([^）)]+)[）)]", dx_cand):
            for cl in re.split(r"[，,、；;]+", m_p.group(1)):
                cl_s = cl.strip()
                if not cl_s or cl_s in blocked:
                    continue
                hit_u = False
                if can_mask_unsupported:
                    for m_uv in _DX_PAREN_UNIT_VAL_RE.finditer(cl_s):
                        num_s = m_uv.group(1)
                        if not re.search(rf"(?<!\d){re.escape(num_s)}(?!\d)", vis_txt):
                            blocked.append(cl_s)
                            hit_u = True
                            break
                if hit_u:
                    continue
                m_sc = _DX_PAREN_SCORE_RE.search(cl_s)
                if m_sc and can_mask_unsupported and not re.search(r"考虑|拟诊|疑似|可能", cl_s):
                    sc_nm = re.match(r"[A-Za-z0-9-]+", m_sc.group(0))
                    sc_key = sc_nm.group(0) if sc_nm else "SOFA"
                    sc_pat = _DX_PAREN_SCORE_ALIASES.get(sc_key.upper(), re.escape(sc_key))
                    if not re.search(sc_pat, vis_txt, re.I):
                        blocked.append(cl_s)
                        continue
                if any(nm in cl_s for nm in inpt_unrep_names):
                    blocked.append(cl_s)
    return blocked


def check_unreported_staging_v10(dx_name, script, clinical_cutoff, role, visibility_mode, is_primary=True):
    """Attribute-level evidence-bound staging & subtype mask shared by projector and gate (strictly Non-Interfering)."""
    s = str(dx_name or "").strip()
    out = {"masked_name": s, "blocked_a_stages": [], "blocked_g_stages": [], "blocked_tokens": []}
    if not s or visibility_mode != "causal":
        return out
    exams = [e for e in ((script or {}).get("exams") or []) if isinstance(e, dict)]
    dp = (script or {}).get("diagnosis_plan") or {}
    _sec_pre_bases = " ".join(
        str(sdx.get("basis") or "")
        for sdx in (dp.get("secondary_diagnoses") or [])
        if (sdx.get("source") or ("pre_existing" if sdx.get("at_admission") is True else "inpatient_new")) in ("pre_existing", "admit_finding")
    )
    prior_ctx = " ".join([
        str(script.get("past_history") or ""),
        _STRIP_INPT_RE.sub("", str(script.get("hpi") or "")),
        str(dp.get("prior_evidence_source") or ""),
        _STRIP_INPT_RE.sub("", _sec_pre_bases),
    ])
    prior_pos = _strip_negated_v10(prior_ctx)

    uacr_kw = ("UACR", "尿白蛋白", "尿微量白蛋白", "蛋白肌酐比", "24小时尿蛋白")
    renal_kw = ("肌酐", "eGFR", "肾功", "肾小球滤过率")
    rep_uacr = [e for e in exams if _exam_reported_at(e, clinical_cutoff) and any(w in f"{e.get('name') or ''} {e.get('finding') or ''}" for w in uacr_kw)]
    ordered_unrep_uacr = [e for e in exams if _exam_ordered_at(e, clinical_cutoff) and not _exam_reported_at(e, clinical_cutoff) and any(w in str(e.get("name") or "") for w in uacr_kw)]
    rep_renal = [e for e in exams if _exam_reported_at(e, clinical_cutoff) and any(w in f"{e.get('name') or ''} {e.get('finding') or ''}" for w in renal_kw)]
    ordered_unrep_renal = [e for e in exams if _exam_ordered_at(e, clinical_cutoff) and not _exam_reported_at(e, clinical_cutoff) and any(w in str(e.get("name") or "") for w in renal_kw)]

    rep_a_stages = {_uacr_stage_from_finding(e.get("finding")) for e in rep_uacr} - {None}
    rep_g_stages = {_egfr_stage_from_finding(e.get("finding")) for e in rep_renal} - {None}

    s_pos_ckd = re.sub(r"(?:暂不诊断|不诊断|暂不考虑|不考虑|排除|除外|非|否认|无|未见|待排|待查)[^，,。；;（）()]*", "", s)
    if re.search(r"慢性肾脏病|CKD", s_pos_ckd, re.I):
        m_a = re.search(r"A([1-3])", s)
        m_g = re.search(r"G([1-5][ab]?)", s)
        target_a = f"A{m_a.group(1)}" if m_a else None
        target_g = f"G{m_g.group(1)}" if m_g else None

        has_prior_a = bool(target_a and (target_a in prior_pos or _uacr_stage_from_finding(prior_pos) == target_a))
        has_rep_a = bool(target_a and target_a in rep_a_stages)
        need_mask_a = bool(target_a and not has_prior_a and not has_rep_a and (role != "DS" or bool(ordered_unrep_uacr)))

        has_prior_g = bool(target_g and (target_g in prior_pos or _egfr_stage_from_finding(prior_pos) == target_g))
        has_rep_g = bool(target_g and target_g in rep_g_stages)
        need_mask_g = bool(target_g and not has_prior_g and not has_rep_g and (role != "DS" or bool(ordered_unrep_renal)))

        if need_mask_a:
            out["blocked_a_stages"].append(target_a)
        if need_mask_g:
            out["blocked_g_stages"].append(target_g)
        if need_mask_a:
            if need_mask_g:
                out["masked_name"] = "慢性肾脏病（分期结合待报检查评估）"
                return out
            s_clean = re.sub(r"\s*A[1-3](?:\s*期)?", "", s).strip()
            if not s_clean.endswith("期") and re.search(r"G[1-5][ab]?$", s_clean):
                s_clean += "期"
            out["masked_name"] = f"{s_clean}（A分期结合待报UACR评估）"
            return out
        if need_mask_g:
            out["masked_name"] = "慢性肾脏病（分期结合待报检查评估）"
            return out

    ordered_unrep_cult_path = [
        e for e in exams
        if _exam_ordered_at(e, clinical_cutoff) and not _exam_reported_at(e, clinical_cutoff)
        and (e.get("kind") in ("培养", "病理") or any(w in str(e.get("name") or "") for w in ("培养", "病理", "活检", "骨密度", "DXA")))
    ]
    rep_cult_path_pos = _strip_negated_v10(
        " ".join(
            str(e.get("finding") or "") for e in exams
            if _exam_reported_at(e, clinical_cutoff)
            and (e.get("kind") in ("培养", "病理") or any(w in str(e.get("name") or "") for w in ("培养", "病理", "活检", "骨密度", "DXA")))
        )
    )
    if (role != "DS") or ordered_unrep_cult_path:
        matched_toks = sorted(
            (
                tok for tok in _DELAYED_SUBTYPE_WORDS
                if tok in s and tok not in prior_pos and tok not in rep_cult_path_pos
            ),
            key=len,
            reverse=True,
        )
        if matched_toks:
            out["blocked_tokens"] = matched_toks
            admit_nm = str(dp.get("admit_dx_name") or "").strip() if is_primary else ""
            if admit_nm and not any(t in admit_nm for t in matched_toks) and role != "DS":
                out["masked_name"] = admit_nm
                return out
            masked = s
            for tok in matched_toks:
                masked = re.sub(re.escape(tok), "", masked)
            out["masked_name"] = masked.strip("（()） ") + "（待病理/病原学回报进一步分型）"
            return out
    unrep_quals = _find_unreported_dx_paren_qualifiers_v12(script, clinical_cutoff, role=role)
    hit_quals = [q for q in unrep_quals if q in s]
    if hit_quals:
        for hq in hit_quals:
            if hq not in out["blocked_tokens"]:
                out["blocked_tokens"].append(hq)
        admit_nm = str(dp.get("admit_dx_name") or "").strip() if is_primary else ""
        if is_primary and role != "DS" and admit_nm and not any(q in admit_nm for q in unrep_quals):
            out["masked_name"] = admit_nm
            return out
        def _strip_paren_quals(m_par):
            kept_cls = [
                cl.strip() for cl in re.split(r"[，,、；;]+", m_par.group(1))
                if cl.strip() and not any(hq in cl.strip() for hq in hit_quals)
            ]
            return f"（{'，'.join(kept_cls)}）" if kept_cls else ""
        masked_q = re.sub(r"[（(]([^）)]+)[）)]", _strip_paren_quals, s).strip(" ，,；;。")
        out["masked_name"] = masked_q or (admit_nm or s)
        return out
    return out


def _strip_meta_cutoff_jargon_v11(text):
    """Strip internal causal/cutoff template jargon from natural clinical basis strings."""
    s = str(text or "").strip()
    if not s:
        return ""
    s = re.sub(r"依据均在入院截断前(?:已)?成立[，,。；;\s]*", "", s)
    s = re.sub(r"依据在入院截断前(?:已)?成立[，,。；;\s]*", "", s)
    s = re.sub(r"入院截断前(?:已)?", "", s)
    s = re.sub(r"入院截断", "", s)
    return re.sub(r"^[；;，,\s]+|[；;，,\s]+$", "", s)


def _mask_unreported_dx_staging_v10(dx_name, script, clinical_cutoff, role, visibility_mode, is_primary=True):
    """Mask fine-grained KDIGO A/G staging or delayed pathogen/pathology subtypes before exam result_ts."""
    return check_unreported_staging_v10(
        dx_name, script, clinical_cutoff, role, visibility_mode, is_primary=is_primary
    )["masked_name"]


def _resolve_proc_target_action_v10(spec, vis):
    """Resolve the exact invasive procedure name bound to a PROC note strictly from visible past/present facts."""
    explicit_act = str((spec or {}).get("proc_target_action") or "").strip()
    if explicit_act:
        return explicit_act
    sa_rows = [
        str(ev.get("action") or "").strip()
        for ev in ((vis or {}).get("supportive_action_events") or [])
        if str(ev.get("action") or "").strip()
    ]
    if sa_rows:
        return "、".join(sa_rows[:2])
    cur_d = int((spec or {}).get("day") or 0)
    proc_hm = str((spec or {}).get("proc_start_hm") or "").strip()
    rep_exams = list((vis or {}).get("reported_positive") or []) + list((vis or {}).get("reported_normal_exclusion") or [])
    if proc_hm:
        hm_matches = [
            str(e.get("name") or "").strip()
            for e in rep_exams
            if str(e.get("name") or "").strip()
            and int(e.get("order_day") if e.get("order_day") is not None else e.get("result_day") or -1) == cur_d
            and str(e.get("order_hm") or "").strip() == proc_hm
        ]
        if hm_matches:
            return "、".join(hm_matches[:2])
    inv_matches = [
        str(e.get("name") or "").strip()
        for e in rep_exams
        if str(e.get("name") or "").strip()
        and int(e.get("order_day") if e.get("order_day") is not None else e.get("result_day") or -1) == cur_d
        and re.search(r"胃镜|结肠镜|肠镜|消化内镜|支气管镜|穿刺|活检|造影|ERCP|内镜|置管|引流|碎石|取石|消融|阻滞", str(e.get("name") or ""))
    ]
    return "、".join(inv_matches[:2])


def _compile_focus_text_v10(spec, vis):
    role = spec["role"]
    if role == "HR":
        return f"完成入院问诊及体格检查，开具首轮辅助检查（当前待回报 {len(vis['ordered_pending'])} 项）并启动初始处置。"
    if role == "FP":
        return f"梳理病例特点与诊断思路（当前主诊断：{vis['primary_dx_name']}，{vis['primary_status']}），制定鉴别诊断与初始治疗。"
    if role == "PRE" and vis.get("surg_visible"):
        sv = vis["surg_visible"]
        st_hm = sv.get("planned_op_start_hm") or sv["op_start_hm"]
        en_hm = sv.get("planned_op_end_hm") or sv["op_end_hm"]
        return f"完成拟行{sv['name']}（计划 {st_hm}-{en_hm}）术前综合评估与围术期风险告知。"
    if role == "OP" and vis.get("surg_visible"):
        sv = vis["surg_visible"]
        return f"如实记录{sv['name']}（{sv['op_start_hm']}-{sv['op_end_hm']}）麻醉方式、体位、详细手术步骤、术中所见、出血量及引流/支架置入情况（不含PACU复苏与出室返房细节）。"
    if role == "ANES" and vis.get("surg_visible"):
        sv = vis["surg_visible"]
        return f"如实记录{sv['name']}麻醉实施、ASA分级、术中生命体征与出入量、导管拔除具体时刻、PACU复苏评分及出室返房生命体征。"
    if role == "POST" and vis.get("surg_visible"):
        sv = vis["surg_visible"]
        return f"总结{sv['name']}手术当日术后即刻生命体征与一般情况及术后医嘱执行。"
    if role == "DS":
        pend_n = len(vis["ordered_pending"])
        pend_str = f"；尚有 {pend_n} 项待回报检查需门诊随访复核" if pend_n else ""
        return f"总结本次住院诊疗经过、完整用药演变、出院评估、带药与随访计划{pend_str}。"
    if role == "DAILY" and spec.get("doc_type_cn") in (
        "介入诊疗及操作后观察记录",
        "有创操作及操作后观察记录",
    ):
        pt_act = _resolve_proc_target_action_v10(spec, vis)
        ev_hint = f"（关联事件：{pt_act}）" if pt_act else ""
        return f"完成「{spec['doc_type_cn']}」{ev_hint}，核对操作起止时间、经过与关键参数、操作后监测及处置。"
    today_rep = [
        e["name"] for e in (vis["reported_positive"] + vis["reported_normal_exclusion"])
        if int(e["result_day"]) == int(spec["day"]) and (vis["visibility_mode"] == "causal" or _ts(e["result_day"], e["result_hm"]) <= vis["now"])
    ]
    rep_part = f"评估今日已回报结果（{'、'.join(today_rep[:3])}）" if today_rep else "观察当前床旁症状与治疗反应"
    return f"{rep_part}，核对当前在用药物（{len(vis['active_meds'])} 项）及支持护理执行。"


def project_v10_context(profile, script, spec, visibility_mode="causal", prior_specs=None, sanitize_fn=None):
    """Unified v1.4.0 Document-Contract Causal Projector for Layer-3 state compilation."""
    if visibility_mode not in ("causal", "unmasked"):
        raise ValueError(f"INVALID_VISIBILITY_MODE:{visibility_mode}")
    role = str(spec["role"])
    cur_d = int(spec["day"])
    cur_hm = str(spec["time"])
    now = _ts(cur_d, cur_hm)
    los = int(profile["los"])
    ad = str(profile["admit_date"])
    dc_cutoff = get_discharge_cutoff(profile, specs=([spec] if role == "DS" else None), script=script)
    eff_cutoff = max(now, dc_cutoff) if visibility_mode == "unmasked" else now
    prior_cutoff = _ts(prior_specs[-1]["day"], prior_specs[-1]["time"]) if (prior_specs and visibility_mode == "causal") else None
    now_mins = _to_mins(cur_d, cur_hm)
    surg = (script.get("treatments") or {}).get("surgery")
    dp = script["diagnosis_plan"]
    ex_map = {e["id"]: e for e in script["exams"]}

    document_contract = {
        "role": role,
        "doc_type_cn": spec.get("doc_type_cn") or "",
        "day": cur_d,
        "time": cur_hm,
        "clinical_cutoff": now,
        "knowledge_cutoff": eff_cutoff,
        "mode": "retrospective" if role == "DS" else "contemporaneous",
    }

    reported_positive = []
    reported_normal_exclusion = []
    ordered_pending = []
    for e in script["exams"]:
        if not isinstance(e, dict):
            continue
        is_rep = _exam_reported_at(e, eff_cutoff)
        is_ord = _exam_ordered_at(e, eff_cutoff)
        if is_rep:
            rts = _ts(int(e["result_day"]), str(e["result_hm"]).strip())
            e_item = dict(e)
            if visibility_mode == "unmasked" and rts > now:
                e_item["_future_at_doc_time"] = True
            if e.get("exam_status") == "normal_exclusion":
                reported_normal_exclusion.append(e_item)
            else:
                reported_positive.append(e_item)
        elif is_ord:
            ordered_pending.append({"id": e["id"], "name": e["name"], "order_day": e["order_day"], "order_hm": e["order_hm"]})

    reported_positive.sort(key=lambda e: (int(e["result_day"]), str(e["result_hm"]), str(e.get("id") or ""), str(e.get("name") or "")))
    reported_normal_exclusion.sort(key=lambda e: (int(e["result_day"]), str(e["result_hm"]), str(e.get("id") or ""), str(e.get("name") or "")))
    ordered_pending.sort(key=lambda e: (int(e["order_day"]), str(e["order_hm"]), str(e.get("id") or ""), str(e.get("name") or "")))

    def _base_exam_nm_v143(nm):
        return re.sub(r"[（(][^）)]*[）)]|\s+", "", str(nm or "")).strip()

    rep_base_names = {_base_exam_nm_v143(e.get("name")) for e in (reported_positive + reported_normal_exclusion) if _base_exam_nm_v143(e.get("name"))}
    pending_repeat_exams = [
        pe for pe in ordered_pending
        if _base_exam_nm_v143(pe.get("name")) in rep_base_names
    ]

    # Surgery visibility with strict OP / ANES / POST separation & clean unmasked future tags
    surg_visible = None
    anes_parsed_timings = {}
    if surg:
        sd = int(surg["do_day"])
        post_ts = _ts(sd, surg["post_hm"])
        op_start_ts = _ts(sd, surg["op_start_hm"])
        op_end_ts = _ts(sd, surg["op_end_hm"])
        plan_ts = _ts(surg["plan_decide_day"], surg["plan_decide_hm"])
        in_postop_window = (now >= op_end_ts) if visibility_mode == "causal" else True
        if (role in ("OP", "ANES", "POST", "DS") and in_postop_window) or eff_cutoff >= op_end_ts:
            pel = max(0, cur_d - sd)
            do_date = _add_days_str(ad, sd)
            drd_raw = surg.get("drain_remove_day")
            dr_hm = str(surg.get("drain_remove_hm") or "08:30")
            vis_drd = int(drd_raw) if (drd_raw is not None and (visibility_mode == "unmasked" or _ts(int(drd_raw), dr_hm) <= eff_cutoff)) else None
            if not surg.get("has_drain"):
                drain_status_line = "术中未放置引流管"
            elif vis_drd is not None:
                dr_date = _add_days_str(ad, vis_drd)
                if cur_d == vis_drd:
                    drain_status_line = f"引流管状态：今日（{dr_date}，第{vis_drd}天）拔除引流管"
                elif cur_d > vis_drd:
                    drain_status_line = f"引流管状态：已于 {dr_date}（第{vis_drd}天）拔除引流管"
                else:
                    drain_status_line = f"术中留置引流管，计划于 {dr_date}（第{vis_drd}天）拔除"
            else:
                drain_status_line = "术中留置引流管，目前留置在位（待后续评估拔除指征）"

            is_future_surg = (visibility_mode == "unmasked" and now < op_end_ts)
            if is_future_surg:
                postop_label = f"未来计划手术（将于 {do_date} 住院第{sd}天 {surg['op_start_hm']}-{surg['op_end_hm']} 实施，截至当前尚未实施）"
            elif pel == 0:
                postop_label = f"手术当日（术后第0天，住院第{sd}天）"
            else:
                postop_label = f"术后第{pel}天（住院第{cur_d}天，手术日为{do_date}住院第{sd}天）"

            raw_preop_ev = str(surg.get("preop_eval") or "")
            if visibility_mode == "causal" and role != "DS" and callable(sanitize_fn) and raw_preop_ev:
                vis_preop_ev = sanitize_fn(
                    raw_preop_ev, spec, script, profile, visibility_mode=visibility_mode,
                    fallback="按当前已回报检查综合评估",
                )
            else:
                vis_preop_ev = raw_preop_ev
            surg_visible = {
                "phase": "future_scheduled" if is_future_surg else "postop",
                "is_future_surgery": is_future_surg,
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
                "preop_eval": vis_preop_ev,
                "intraop_detail": surg["intraop_detail"],
                "has_drain": surg["has_drain"],
                "drain_remove_day": vis_drd,
                "drain_status_line": drain_status_line,
                "postop_plan": surg["postop_plan"],
            }
            if role == "OP":
                anes_op = str(surg.get("anesthesia") or "").strip()
                is_pure_local_op = (
                    any(w in anes_op for w in ("局麻", "局部", "表麻", "表面麻醉"))
                    and not any(w in anes_op for w in ("全麻", "全身", "复合", "椎管", "腰硬", "硬膜外", "阻滞", "喉罩", "插管"))
                )
                surg_visible["op_destination"] = (
                    "术毕拟返病房继续观察" if is_pure_local_op else "术毕拟送麻醉复苏室（PACU）监护观察"
                )
            else:
                anes_det = str(surg.get("anesthesia_and_pacu_detail") or "").strip()
                if role == "ANES":
                    anes_parsed_timings = _parse_anes_timings(
                        anes_det, surg, (script.get("treatments") or {}).get("medications") or [], ad
                    )
                if visibility_mode == "causal" and role != "DS":
                    if isinstance(anes_parsed_timings, dict) and anes_parsed_timings.get("catheter_remove_day") is not None:
                        cat_rm_ts = _ts(
                            int(anes_parsed_timings["catheter_remove_day"]),
                            str(anes_parsed_timings.get("catheter_remove_hm") or "23:59"),
                        )
                        if cat_rm_ts > now:
                            anes_parsed_timings.pop("catheter_remove_hm", None)
                            anes_parsed_timings.pop("catheter_remove_day", None)
                            anes_parsed_timings["catheter_remove_future"] = True
                    cur_cal_dt = _add_days_str(ad, cur_d)
                    _det_parts = re.split(r"([。；;\n]+)", anes_det)
                    for idx_dp in range(0, len(_det_parts), 2):
                        cl_d = _det_parts[idx_dp]
                        if not cl_d:
                            continue
                        is_fut_clause = False
                        for m_pd in re.finditer(r"术后\s*第\s*([1-9]\d*)\s*[天日]", cl_d):
                            if int(m_pd.group(1)) > max(0, cur_d - sd) and not re.search(r"(?:拟|计划|预计)(?:于)?[（(\s]*$", cl_d[max(0, m_pd.start() - 12):m_pd.start()]):
                                is_fut_clause = True
                                break
                        if not is_fut_clause:
                            for m_hd in re.finditer(r"(?<!术后)第\s*(\d+)\s*[天日]", cl_d):
                                if int(m_hd.group(1)) > cur_d and not re.search(r"(?:拟|计划|预计)(?:于)?[（(\s]*$", cl_d[max(0, m_hd.start() - 12):m_hd.start()]):
                                    is_fut_clause = True
                                    break
                        if not is_fut_clause and cur_cal_dt:
                            for m_cd in re.finditer(r"20\d{2}-\d{2}-\d{2}", cl_d):
                                if m_cd.group(0) > cur_cal_dt and not re.search(r"(?:拟|计划|预计)(?:于)?[（(\s]*$", cl_d[max(0, m_cd.start() - 12):m_cd.start()]):
                                    is_fut_clause = True
                                    break
                        if is_fut_clause:
                            if re.search(r"导管|拔除|拔管", cl_d):
                                _det_parts[idx_dp] = "硬膜外导管留置在位，拟于术后评估满足抗凝安全间隔后拔除"
                            else:
                                _det_parts[idx_dp] = ""
                    anes_det = "".join(_det_parts).strip("。；;\n ") + ("。" if anes_det.endswith("。") and "".join(_det_parts).strip() else "")
                surg_visible["anesthesia_and_pacu_detail"] = anes_det
            if role in ("ANES", "POST", "DS"):
                if surg.get("anes_start_hm"):
                    surg_visible["anes_start_hm"] = surg["anes_start_hm"]
                if surg.get("pacu_in_hm") is not None:
                    surg_visible["pacu_in_hm"] = surg["pacu_in_hm"]
                if surg.get("ward_return_hm"):
                    surg_visible["ward_return_hm"] = surg["ward_return_hm"]
            v_gaps = _compute_verified_antithrombotic_gaps(
                surg, (script.get("treatments") or {}).get("medications") or [], los, ad,
                allow_postop=(role != "OP" or visibility_mode == "unmasked"),
                cutoff_ts=(eff_cutoff if visibility_mode == "causal" else None),
            )
            if v_gaps:
                surg_visible["verified_antithrombotic_gaps"] = v_gaps
        elif (role == "PRE" and now >= plan_ts) or (not (role in ("OP", "ANES", "POST") and visibility_mode == "causal") and eff_cutoff >= plan_ts):
            raw_preop_ev_p = str(surg.get("preop_eval") or "")
            if visibility_mode == "causal" and role != "PRE":
                vis_preop_ev_p = "拟完善术前评估，待术前小结汇总"
            elif visibility_mode == "causal" and role != "DS" and callable(sanitize_fn) and raw_preop_ev_p:
                vis_preop_ev_p = sanitize_fn(
                    raw_preop_ev_p, spec, script, profile, visibility_mode=visibility_mode,
                    fallback="按当前已回报检查综合评估",
                )
            else:
                vis_preop_ev_p = raw_preop_ev_p
            surg_visible = {
                "phase": "planned",
                "name": surg["name"],
                "planned_day": sd,
                "planned_date": _add_days_str(ad, sd),
                "planned_op_start_hm": surg["planned_op_start_hm"],
                "planned_op_end_hm": surg["planned_op_end_hm"],
                "anesthesia": surg["anesthesia"],
                "preop_eval": vis_preop_ev_p,
            }
            if role == "PRE" or visibility_mode == "unmasked":
                v_gaps_p = _compute_verified_antithrombotic_gaps(
                    surg, (script.get("treatments") or {}).get("medications") or [], los, ad,
                    allow_postop=(visibility_mode == "unmasked"),
                    cutoff_ts=(eff_cutoff if visibility_mode == "causal" else None),
                    is_planned_pre=(role == "PRE" and visibility_mode == "causal"),
                )
                if v_gaps_p:
                    surg_visible["verified_antithrombotic_gaps"] = v_gaps_p

    # Diagnosis state (strictly timestamp-gated & Non-Interfering; ZERO arbitrary culture unlock!)
    traj = dp.get("trajectory") or f"{dp['admit_state']}->{dp.get('discharge_state') or dp['admit_state']}"
    if dp["admit_state"] == "疑似":
        ce = ex_map.get(dp.get("confirm_exam_id") or "")
        if traj == "疑似->确诊" and ce and _exam_reported_at(ce, eff_cutoff):
            ce_ts = _ts(int(ce["result_day"]), str(ce["result_hm"]).strip())
            prim_status = "确诊"
            if visibility_mode == "causal":
                just_confirmed = (prior_cutoff < ce_ts <= now) if prior_cutoff is not None else (int(ce["result_day"]) == cur_d and ce_ts <= now)
            else:
                just_confirmed = (prior_cutoff is None) or (prior_cutoff < ce_ts <= now)
        else:
            prim_status = "疑似"
            just_confirmed = False
    else:
        prim_status = "确诊"
        just_confirmed = False

    dc_dx_full = str(dp.get("discharge_dx_full") or "").strip()
    ref_ids = [str(x).strip() for x in (dp.get("refinement_exam_ids") or []) if str(x).strip()]
    if ref_ids:
        has_rep_dx_refine = all((eid in ex_map and _exam_reported_at(ex_map[eid], eff_cutoff)) for eid in ref_ids)
    else:
        ceid = str(dp.get("confirm_exam_id") or "").strip()
        has_rep_dx_refine = bool(
            (ceid and ceid in ex_map and _exam_reported_at(ex_map[ceid], eff_cutoff))
            or any(e.get("kind") == "病理" and _exam_reported_at(e, eff_cutoff) for e in (script.get("exams") or []) if isinstance(e, dict))
        )
    if prim_status == "疑似" and str(dp.get("admit_dx_name") or "").strip():
        prim_name = str(dp["admit_dx_name"]).strip()
    elif dc_dx_full and (visibility_mode == "unmasked" or has_rep_dx_refine):
        prim_name = dc_dx_full
    else:
        prim_name = dp["primary_dx_full"]
    prim_name = _mask_unreported_dx_staging_v10(prim_name, script, now, role, visibility_mode, is_primary=True)

    visible_secs = []
    visible_sec_basis_notes = []
    for sdx in dp.get("secondary_diagnoses") or []:
        src = sdx.get("source")
        if src not in ("pre_existing", "admit_finding", "inpatient_new"):
            src = "admit_finding" if sdx.get("at_admission") is True else "inpatient_new"
        if src in ("pre_existing", "admit_finding"):
            sec_b = sanitize_fn(sdx["basis"], spec, script, profile, visibility_mode=visibility_mode) if sanitize_fn else str(sdx["basis"] or "")
            sec_nm = _mask_unreported_dx_staging_v10(sdx["name"], script, now, role, visibility_mode, is_primary=False)
            if sec_nm and sec_nm not in visible_secs:
                visible_secs.append(sec_nm)
            clean_sec_b = _strip_meta_cutoff_jargon_v11(sec_b)
            if sec_nm and clean_sec_b:
                note_s = f"{sec_nm}：{clean_sec_b}"
                if note_s not in visible_sec_basis_notes:
                    visible_sec_basis_notes.append(note_s)
        elif sdx.get("exam_id") and sdx["exam_id"] in ex_map:
            se = ex_map[sdx["exam_id"]]
            if _exam_reported_at(se, eff_cutoff):
                sec_nm = _mask_unreported_dx_staging_v10(sdx["name"], script, now, role, visibility_mode, is_primary=False)
                sec_b = sanitize_fn(sdx["basis"], spec, script, profile, visibility_mode=visibility_mode) if sanitize_fn else str(sdx["basis"] or "")
                if sec_nm and sec_nm not in visible_secs:
                    visible_secs.append(sec_nm)
                clean_sec_b = _strip_meta_cutoff_jargon_v11(sec_b)
                if sec_nm and clean_sec_b:
                    note_s = f"{sec_nm}：{clean_sec_b}"
                    if note_s not in visible_sec_basis_notes:
                        visible_sec_basis_notes.append(note_s)

    _all_exams_proj = script.get("exams") or []
    rep_exam_tokens_at_cutoff = set()
    pre_prior_txt = _pre_admission_prior_text(script) if visibility_mode == "causal" else ""
    if visibility_mode == "causal":
        for e_tok in _all_exams_proj:
            if _exam_reported_at(e_tok, eff_cutoff):
                rep_exam_tokens_at_cutoff.update(_expand_exam_match_tokens(e_tok))

    active_diffs = []
    newly_excluded = []
    already_excluded = []
    for df in dp.get("differentials") or []:
        st = df.get("status")
        ex_ev = ex_map.get(df.get("exclude_exam_id") or "")
        if st == "excluded_inpatient" and ex_ev and _exam_reported_at(ex_ev, eff_cutoff):
            excl_basis_raw = str(df.get("exclude_basis") or "")
            ref_pending = False
            max_ref_ts = _ts(int(ex_ev["result_day"]), str(ex_ev["result_hm"]).strip())
            if visibility_mode == "causal" and role != "DS" and excl_basis_raw:
                for e_chk in _all_exams_proj:
                    if e_chk is ex_ev or e_chk.get("id") == ex_ev.get("id"):
                        continue
                    if not _exam_ordered_at(e_chk, eff_cutoff):
                        continue
                    chk_toks = [
                        t for t in _expand_exam_match_tokens(e_chk)
                        if len(t) >= 2 and t not in rep_exam_tokens_at_cutoff and t not in pre_prior_txt
                    ]
                    if chk_toks and any(t in excl_basis_raw for t in chk_toks):
                        if not _exam_reported_at(e_chk, eff_cutoff):
                            ref_pending = True
                            break
                        ref_ts_chk = _ts(int(e_chk["result_day"]), str(e_chk["result_hm"]).strip())
                        if ref_ts_chk > max_ref_ts:
                            max_ref_ts = ref_ts_chk
            if ref_pending:
                raw_rsn_p = str(df.get("reason") or "")
                if visibility_mode == "causal" and role != "DS" and callable(sanitize_fn) and spec is not None:
                    raw_rsn_p = sanitize_fn(raw_rsn_p, spec, script, profile, visibility_mode=visibility_mode, fallback="存在鉴别指征，待后续检查进一步排除")
                clean_rsn = _strip_meta_cutoff_jargon_v11(raw_rsn_p)
                active_diffs.append(f"{df['name']}（待鉴别：{clean_rsn}）")
                continue
            ex_ts = max_ref_ts
            ex_mins = int(ex_ts[0]) * 1440 + _to_mins(0, ex_ts[1])
            safe_excl_basis = (
                sanitize_fn(excl_basis_raw, spec, script, profile, visibility_mode=visibility_mode, fallback=f"依据{ex_ev['name']}结果")
                if (visibility_mode == "causal" and role != "DS" and callable(sanitize_fn) and spec is not None)
                else excl_basis_raw
            )
            safe_excl_basis = _strip_meta_cutoff_jargon_v11(safe_excl_basis)
            if visibility_mode == "causal":
                is_new_excl = (prior_cutoff < ex_ts <= now) if prior_cutoff is not None else (0 <= (now_mins - ex_mins) <= 1440)
                if is_new_excl and role != "POST":
                    newly_excluded.append(f"暂不支持 {df['name']}（结合{ex_ev['name']}：{safe_excl_basis}，可能性降低）")
                else:
                    already_excluded.append(df["name"])
            else:
                is_new_excl = (ex_ts > now) or ((prior_cutoff < ex_ts <= now) if prior_cutoff is not None else (0 <= (now_mins - ex_mins) <= 1440))
                if is_new_excl:
                    newly_excluded.append(f"暂不支持 {df['name']}（结合{ex_ev['name']}：{safe_excl_basis}，可能性降低）")
                else:
                    already_excluded.append(df["name"])
        elif st == "clinical_distinction":
            clean_cb = _strip_meta_cutoff_jargon_v11(df.get("exclude_basis") or "")
            active_diffs.append(f"{df['name']}（临床鉴别要点：{clean_cb}）")
        else:
            raw_rsn_u = str(df.get("reason") or "")
            if visibility_mode == "causal" and role != "DS" and callable(sanitize_fn) and spec is not None:
                raw_rsn_u = sanitize_fn(raw_rsn_u, spec, script, profile, visibility_mode=visibility_mode, fallback="存在鉴别指征，待后续检查进一步排除")
            clean_rsn = _strip_meta_cutoff_jargon_v11(raw_rsn_u)
            active_diffs.append(f"{df['name']}（待鉴别：{clean_rsn}）")

    med_res = reduce_medication_events_v10(
        profile, script, now, eff_cutoff, prior_cutoff=prior_cutoff,
        visibility_mode=visibility_mode, role=role, cur_day=cur_d,
        spec=spec, sanitize_fn=sanitize_fn,
    )

    active_supportive = []
    decided_pending_supportive = []
    stopped_supportive = []
    supportive_changes_since_prev = []
    supportive_action_events = []
    vis_supportive = [
        sa for sa in ((script.get("treatments") or {}).get("supportive_actions") or [])
        if isinstance(sa, dict)
        and sa.get("decide_day") is not None
        and _is_valid_hm_v10(sa.get("decide_hm") or "00:00")
        and _ts(int(sa["decide_day"]), str(sa.get("decide_hm") or "00:00").strip()) <= eff_cutoff
    ]
    vis_supportive.sort(key=lambda sa: (
        int(sa["decide_day"]),
        str(sa.get("decide_hm") or "00:00"),
        int(sa["start_day"]) if sa.get("start_day") is not None else 999,
        str(sa.get("start_hm") or "99:99"),
        str(sa.get("action") or ""),
    ))
    for sa in vis_supportive:
        dts = _ts(int(sa["decide_day"]), str(sa.get("decide_hm") or "00:00").strip())
        sd_sa = sa.get("start_day")
        sts = _ts(int(sd_sa), str(sa.get("start_hm") or "00:00").strip()) if (sd_sa is not None and _is_valid_hm_v10(sa.get("start_hm") or "00:00")) else None
        sp_d = sa.get("stop_day")
        sp_ts = _ts(int(sp_d), str(sa.get("stop_hm") or "23:59").strip()) if (sp_d is not None and _is_valid_hm_v10(sa.get("stop_hm") or "23:59")) else None
        trig_eid = sa.get("trigger_exam_id")
        trig_ex = ex_map.get(trig_eid) if trig_eid else None
        vis_trig_eid = trig_eid if (trig_ex is not None and _exam_reported_at(trig_ex, eff_cutoff)) else None
        same_day_unfinished_proc = bool(
            sd_sa is not None and sp_d is not None and int(sd_sa) == int(sp_d)
            and sts is not None and sp_ts is not None and sts <= now < sp_ts
            and (bool(sa.get("is_invasive_procedure")) or re.search(r"取出|拔除|拔管|穿刺|引流|清理|置管", str(sa.get("action") or "")))
        )
        if sts is None or eff_cutoff < sts or same_day_unfinished_proc:
            sa_status = "pending"
        elif sp_ts is not None and sp_ts <= now:
            sa_status = "stopped"
        else:
            sa_status = "active"
        supportive_action_events.append({
            "action": sa["action"],
            "status": sa_status,
            "start_day": int(sd_sa) if (sts is not None and sts <= eff_cutoff) else None,
            "start_hm": sa.get("start_hm") if (sts is not None and sts <= eff_cutoff) else None,
            "stop_day": int(sp_d) if (sp_ts is not None and sp_ts <= eff_cutoff) else None,
            "stop_hm": sa.get("stop_hm") if (sp_ts is not None and sp_ts <= eff_cutoff) else None,
            "trigger_exam_id": vis_trig_eid,
        })
        if prior_cutoff is not None:
            is_inv_done = (
                bool(sa.get("is_invasive_procedure"))
                and sts is not None and sp_ts is not None
                and prior_cutoff < sp_ts <= eff_cutoff
                and not same_day_unfinished_proc
            )
            if is_inv_done:
                hm_span = (
                    f"（{sa['start_hm']}-{sa['stop_hm']}）"
                    if (sd_sa is not None and sp_d is not None and int(sd_sa) == int(sp_d)
                        and _is_valid_hm_v10(sa.get("start_hm")) and _is_valid_hm_v10(sa.get("stop_hm")))
                    else ""
                )
                supportive_changes_since_prev.append(f"已完成有创操作：{sa['action']}{hm_span}")
            else:
                if sts is not None and prior_cutoff < sts <= eff_cutoff and not same_day_unfinished_proc:
                    supportive_changes_since_prev.append(f"新启动支持/非药物处置：{sa['action']}")
                elif prior_cutoff < dts <= eff_cutoff and (sts is None or sts > eff_cutoff or same_day_unfinished_proc):
                    supportive_changes_since_prev.append(f"新拟定支持/非药物处置：{sa['action']}（待实施）")
                if sp_ts is not None and prior_cutoff < sp_ts <= eff_cutoff:
                    supportive_changes_since_prev.append(f"停用支持/非药物处置：{sa['action']}")
        if sts is None or eff_cutoff < sts:
            decided_pending_supportive.append(f"{sa['action']}（已开立待实施）")
            continue
        if same_day_unfinished_proc:
            decided_pending_supportive.append(
                f"{sa['action']}（计划于 {sa.get('start_hm') or '今日'}-{sa.get('stop_hm') or ''} 实施，截至当前尚未完成，严禁提前写为已完成/已取出/已拔除）"
            )
            continue
        if sp_ts is not None and sp_ts <= now:
            stopped_supportive.append(sa["action"])
            continue
        active_supportive.append(sa["action"])

    sanitized_ds = _select_visible_bedside_state_v10(
        script, now, cur_d, role=role, visibility_mode=visibility_mode, profile=profile,
    )
    if visibility_mode == "causal" and role != "DS" and isinstance(sanitized_ds, dict):
        active_base_nms = []
        for m_ds in ((script.get("treatments") or {}).get("medications") or []):
            if not isinstance(m_ds, dict) or m_ds.get("start_day") is None or not _is_valid_hm_v10(m_ds.get("start_hm")):
                continue
            ms_ds = _ts(int(m_ds["start_day"]), str(m_ds["start_hm"]).strip())
            if ms_ds > now:
                continue
            has_stopped_ds = (
                m_ds.get("stop_day") is not None
                and _is_valid_hm_v10(m_ds.get("stop_hm") or "23:59")
                and _ts(int(m_ds["stop_day"]), str(m_ds.get("stop_hm") or "23:59").strip()) <= now
            )
            if not has_stopped_ds:
                mb_ds = re.sub(r"（[^）]*）|\([^\)]*\)|\s+", "", str(m_ds.get("name") or ""))
                if len(mb_ds) >= 2:
                    active_base_nms.append(mb_ds)
        if active_base_nms:
            for k_ds in ("bedside_monitoring", "bedside_symptoms_signs", "symptoms_and_signs"):
                val_ds = str(sanitized_ds.get(k_ds) or "")
                if not val_ds:
                    continue
                segs_ds = [sg for sg in re.split(r"([，,；;]+)", val_ds)]
                kept_ds = []
                for idx_sg in range(0, len(segs_ds), 2):
                    cl_sg = segs_ds[idx_sg]
                    sep_sg = segs_ds[idx_sg + 1] if idx_sg + 1 < len(segs_ds) else ""
                    if (
                        any(mb in cl_sg for mb in active_base_nms)
                        and re.search(r"已停[用药止]|停[用药止]", cl_sg)
                        and not re.search(r"拟|计划|待|评估|未停", cl_sg)
                    ):
                        continue
                    kept_ds.append(cl_sg + sep_sg)
                sanitized_ds[k_ds] = "".join(kept_ds).strip("，,；; ")
        if surg_visible is None or surg_visible.get("phase") != "postop" or (surg_visible.get("has_drain") and surg_visible.get("drain_remove_day") is None):
            for k_ds in ("bedside_monitoring", "bedside_symptoms_signs", "symptoms_and_signs"):
                val_ds = str(sanitized_ds.get(k_ds) or "")
                if not val_ds:
                    continue
                segs_ds = [sg for sg in re.split(r"([，,；;]+)", val_ds)]
                kept_ds = []
                for idx_sg in range(0, len(segs_ds), 2):
                    cl_sg = segs_ds[idx_sg]
                    sep_sg = segs_ds[idx_sg + 1] if idx_sg + 1 < len(segs_ds) else ""
                    if (
                        re.search(r"(?:已|予以?)?拔除(?:术区|腹腔|胸腔|切口)?引流管|已拔管", cl_sg)
                        and not re.search(r"拟|计划|待|评估|未拔|暂不拔", cl_sg)
                    ):
                        continue
                    kept_ds.append(cl_sg + sep_sg)
                sanitized_ds[k_ds] = "".join(kept_ds).strip("，,；; ")
        # Scan ONLY already-decided supportive_actions (vis_supportive) so undecided future actions never interfere!
        fut_rem_nouns = []
        for sa_f in vis_supportive:
            if sa_f.get("start_day") is None or not _is_valid_hm_v10(sa_f.get("start_hm") or "00:00"):
                continue
            sa_act = str(sa_f.get("action") or "")
            sts_f = _ts(int(sa_f["start_day"]), str(sa_f.get("start_hm") or "00:00").strip())
            sp_ts_f = _ts(int(sa_f["stop_day"]), str(sa_f.get("stop_hm") or "23:59").strip()) if (sa_f.get("stop_day") is not None and _is_valid_hm_v10(sa_f.get("stop_hm") or "23:59")) else None
            is_fut_sa = (sts_f > now) or (sp_ts_f is not None and sp_ts_f > now and (bool(sa_f.get("is_invasive_procedure")) or re.search(r"取出|拔除|拔管|穿刺|引流|清理|置管", sa_act)))
            if is_fut_sa and re.search(r"取出|拔除|拔管", sa_act):
                fut_rem_nouns.extend(re.findall(r"填塞物|膨胀海绵|纱条|导管|硬膜外管|尿管|鼻胆管|支架|引流管", sa_act))
                if not fut_rem_nouns:
                    fut_rem_nouns.append("填塞物|导管|支架")
        if fut_rem_nouns:
            noun_pat = "|".join(re.escape(x) for x in dict.fromkeys(fut_rem_nouns))
            for k_ds in ("bedside_monitoring", "bedside_symptoms_signs", "symptoms_and_signs"):
                val_ds = str(sanitized_ds.get(k_ds) or "")
                if not val_ds:
                    continue
                segs_ds = [sg for sg in re.split(r"([，,；;]+)", val_ds)]
                kept_ds = []
                for idx_sg in range(0, len(segs_ds), 2):
                    cl_sg = segs_ds[idx_sg]
                    sep_sg = segs_ds[idx_sg + 1] if idx_sg + 1 < len(segs_ds) else ""
                    if re.search(rf"(?:{noun_pat})[^\n，,；;]{{0,8}}已(?:取出|拔除|拔管|拆除|撤除)|已(?:取出|拔除|拔管|拆除|撤除)[^\n，,；;]{{0,12}}(?:{noun_pat})", cl_sg) and not re.search(r"拟|计划|待|未|暂不", cl_sg):
                        continue
                    kept_ds.append(cl_sg + sep_sg)
                sanitized_ds[k_ds] = "".join(kept_ds).strip("，,；; ")
    newly_reported_since_prev = []
    if prior_cutoff is not None:
        for e in reported_positive + reported_normal_exclusion:
            rts = _ts(e["result_day"], e["result_hm"])
            if prior_cutoff < rts <= eff_cutoff:
                newly_reported_since_prev.append(e)

    completed_event_timeline_card = []
    if visibility_mode == "causal":
        card_evs = []
        for e in (reported_positive + reported_normal_exclusion):
            rd_e = int(e.get("result_day") or 0)
            od_e = int(e.get("order_day") if e.get("order_day") is not None else rd_e)
            rhm_e = str(e.get("result_hm") or "00:00")
            if _ts(rd_e, rhm_e) <= now:
                delay_note = (
                    f"（真实回报日=住院第{rd_e}天，开具于第{od_e}天，严禁回溯改天）"
                    if (rd_e > od_e or e.get("kind") in ("病理", "培养"))
                    else ""
                )
                card_evs.append((
                    rd_e, rhm_e, 0,
                    f"{_add_days_str(ad, rd_e)}（第{rd_e}天）检查回报：{e.get('name') or ''}{delay_note}",
                ))
        if surg_visible and surg_visible.get("phase") == "postop":
            sd_c = int(surg_visible["do_day"])
            card_evs.append((
                sd_c, str(surg_visible["op_end_hm"]), 1,
                f"{_add_days_str(ad, sd_c)}（第{sd_c}天）完成手术：{surg_visible.get('name') or ''}",
            ))
            if surg_visible.get("has_drain") and surg_visible.get("drain_remove_day") is not None:
                drd_c = int(surg_visible["drain_remove_day"])
                drhm_c = str(surg.get("drain_remove_hm") or "08:30") if isinstance(surg, dict) else "08:30"
                card_evs.append((
                    drd_c, drhm_c, 2,
                    f"{_add_days_str(ad, drd_c)}（第{drd_c}天）拔除术后引流管",
                ))
        for m in ((script.get("treatments") or {}).get("medications") or []):
            if not isinstance(m, dict) or m.get("start_day") is None or not _is_valid_hm_v10(m.get("start_hm")):
                continue
            sd_mc = int(m["start_day"])
            shm_mc = str(m["start_hm"]).strip()
            if _ts(sd_mc, shm_mc) <= now:
                card_evs.append((
                    sd_mc, shm_mc, 3,
                    f"{_add_days_str(ad, sd_mc)}（第{sd_mc}天）启用：{m.get('name') or ''}",
                ))
            sp_mc = m.get("stop_day")
            sphm_mc = str(m.get("stop_hm") or "23:59").strip()
            if sp_mc is not None and _is_valid_hm_v10(sphm_mc) and _ts(int(sp_mc), sphm_mc) <= now:
                card_evs.append((
                    int(sp_mc), sphm_mc, 4,
                    f"{_add_days_str(ad, int(sp_mc))}（第{int(sp_mc)}天）停用：{m.get('name') or ''}",
                ))
        card_evs.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
        completed_event_timeline_card = [x[3] for x in card_evs[:16]]

    proc_start_hm = str((spec or {}).get("proc_start_hm") or "").strip()
    post_proc_start_exams = []
    if visibility_mode == "causal" and proc_start_hm and re.match(r"^(?:[01]\d|2[0-3]):[0-5]\d$", proc_start_hm):
        p_st_ts = _ts(cur_d, proc_start_hm)
        for rep_e in (reported_positive + reported_normal_exclusion):
            if p_st_ts < _ts(int(rep_e.get("result_day") or 0), str(rep_e.get("result_hm") or "23:59")) <= now:
                post_proc_start_exams.append({"id": rep_e.get("id"), "name": rep_e.get("name"), "result_hm": rep_e.get("result_hm")})

    vis = {
        "document_contract": document_contract,
        "visibility_mode": visibility_mode,
        "now": now,
        "eff_cutoff": eff_cutoff,
        "date_str": _add_days_str(ad, cur_d),
        "daily_state": sanitized_ds,
        "reported_positive": reported_positive,
        "reported_normal_exclusion": reported_normal_exclusion,
        "newly_reported_since_prev": newly_reported_since_prev,
        "ordered_pending": ordered_pending,
        "pending_repeat_exams": pending_repeat_exams,
        "proc_start_hm": proc_start_hm,
        "post_proc_start_exams": post_proc_start_exams,
        "primary_dx_name": prim_name,
        "primary_status": prim_status,
        "just_confirmed": just_confirmed,
        "secondary_diagnoses": visible_secs,
        "secondary_dx_basis_notes": visible_sec_basis_notes,
        "active_diffs": active_diffs,
        "newly_excluded": newly_excluded,
        "already_excluded": already_excluded,
        **med_res,
        "active_supportive": active_supportive,
        "decided_pending_supportive": decided_pending_supportive,
        "stopped_supportive": stopped_supportive,
        "supportive_changes_since_prev": supportive_changes_since_prev,
        "supportive_action_events": supportive_action_events,
        "surg_visible": surg_visible,
        "anes_parsed_timings": anes_parsed_timings,
        "completed_event_timeline_card": completed_event_timeline_card,
        "missing_required_observation": (sanitized_ds is None),
    }
    if visibility_mode == "causal":
        arith_ledger = compute_verified_arithmetic_ledger_v14(profile, script, spec, vis)
        closure_ledger = compute_pending_closure_ledger_v14(profile, script, spec, vis)
        if arith_ledger:
            vis["verified_arithmetic_ledger"] = arith_ledger
        if closure_ledger:
            vis["pending_closure_ledger"] = closure_ledger
    vis["compiled_focus"] = _compile_focus_text_v10(spec, vis)
    return vis


def project_v14_context(profile, script, spec, visibility_mode="causal", prior_specs=None, sanitize_fn=None):
    """v1.4.0 alias for project_v10_context (including verified arithmetic & pending closure ledgers)."""
    return project_v10_context(
        profile, script, spec, visibility_mode=visibility_mode, prior_specs=prior_specs, sanitize_fn=sanitize_fn,
    )


def precheck_role_required_facts_v10(profile, script, spec, vis):
    """Pre-generation deterministic check of required role facts (R3-09).

    Returns (ok: bool, missing_reasons: list[str]).
    """
    role = str((spec or {}).get("role") or "")
    vis_mode = str((vis or {}).get("visibility_mode") or "causal")
    reasons = []
    ds = (vis or {}).get("daily_state")
    if ds is None:
        reasons.append(f"missing_daily_state_for_{role}@d{spec.get('day')}_{spec.get('time')}")
    snap = (script or {}).get("admission_snapshot") or {}
    d0_list = [r for r in ((script or {}).get("daily_states") or []) if int(r.get("day", -1)) == 0]
    d0_fallback = d0_list[0] if d0_list else {}
    if role in ("HR", "FP", "DS"):
        for k_v in ("T", "P", "R", "SBP", "DBP"):
            if snap.get(k_v) is None and d0_fallback.get(k_v) is None:
                reasons.append(f"missing_admission_snapshot_{k_v}")
    sv = (vis or {}).get("surg_visible")
    if role == "PRE" and profile.get("surgical"):
        if not sv or sv.get("phase") not in ("planned", "future_scheduled"):
            reasons.append("missing_preop_planned_surgery_fact")
    if role in ("OP", "ANES", "POST") and profile.get("surgical"):
        if not sv or sv.get("phase") != "postop":
            reasons.append(f"missing_postop_surgery_fact_for_{role}")
        if role == "POST":
            if vis_mode == "causal" and ds is not None and ds.get("event_phase") != "postop":
                reasons.append("missing_postop_bedside_observation_after_op_end")
            if ds is not None:
                for k_pv in ("T", "P", "R", "SBP", "DBP"):
                    if ds.get(k_pv) is None:
                        reasons.append(f"missing_postop_vital_{k_pv}")
                if len(str(ds.get("bedside_symptoms_signs") or "").strip()) < 4:
                    reasons.append("missing_postop_bedside_symptoms_signs")
        if role == "ANES" and sv:
            if not str(sv.get("anesthesia") or "").strip():
                reasons.append("missing_anes_method")
            if len(str(sv.get("anesthesia_and_pacu_detail") or "").strip()) < 8:
                reasons.append("missing_anes_and_pacu_detail")
    return (len(reasons) == 0), reasons


def _extract_planned_course_days_v14(text):
    """Extract planned numeric course duration in days, ignoring past-history and illness-onset durations."""
    s = str(text or "").strip()
    if not s:
        return None
    # Strip past-history lookback and pre-admission symptom/illness-course durations
    s = re.sub(r"\d{1,3}\s*(?:年|个?月|周|天|日)余?前", "", s)
    s = re.sub(
        r"(?:病程|起病|发病|持续|反复|症状|发热|疼痛|咳嗽|腹痛|水疱|皮疹|病史)\s*(?:约|近|余|已|达)?\s*\d{1,3}\s*(?:年|个?月|周|天|日)余?",
        "", s,
    )
    if not s.strip():
        return None

    def _to_days(val_s, unit_s):
        v = int(val_s)
        u = str(unit_s or "").lower()
        if "周" in u or u == "w":
            return v * 7 if 1 <= v <= 24 else None
        if "月" in u:
            return v * 30 if 1 <= v <= 12 else None
        return v if 3 <= v <= 365 else None

    for pat in (
        r"(?:总?疗程|目标总?疗程|抗感染(?:疗程)?|抗病毒(?:疗程)?|激素(?:疗程)?|连用|续用|共需|服用|使用|口服|静滴)[^\n，,。；;]{0,10}?(?:约|需|共|达|满|足)?\s*(\d{1,3})\s*(周|w|个?月|天|日)",
        r"(\d{1,3})\s*(周|w|个?月|天|日)\s*(?:总?疗程|抗感染疗程|抗病毒疗程|方案|周期)",
    ):
        m_c = re.search(pat, s, re.I)
        if m_c:
            d = _to_days(m_c.group(1), m_c.group(2))
            if d is not None:
                return d
    return None


def compute_verified_arithmetic_ledger_v14(profile, script, spec, vis):
    """Invariant 1 (disease-agnostic, strictly Non-Interfering): compute exact visible medication spans & surgical/anes durations."""
    ledger = []
    ad = str((profile or {}).get("admit_date") or "")
    cur_d = int((spec or {}).get("day") or 0)
    cur_hm = str((spec or {}).get("time") or "00:00")
    role = str((spec or {}).get("role") or "")
    now = _ts(cur_d, cur_hm)
    meds_raw = [
        m for m in (((script or {}).get("treatments") or {}).get("medications") or [])
        if isinstance(m, dict)
        and m.get("start_day") is not None
        and _is_valid_hm_v10(m.get("start_hm"))
        and _ts(int(m["start_day"]), str(m["start_hm"]).strip()) <= now
    ]
    meds_raw.sort(key=lambda m: (
        int(m.get("decide_day") if m.get("decide_day") is not None else m["start_day"]),
        str(m.get("decide_hm") or m.get("start_hm") or "00:00"),
        int(m["start_day"]),
        str(m["start_hm"]),
        str(m.get("name") or ""),
        str(m.get("dose") or ""),
        str(m.get("route") or ""),
        str(m.get("freq") or ""),
    ))

    for m in meds_raw:
        freq_str = str(m.get("freq") or "")
        is_prn = bool(re.search(r"\bprn\b|必要时|按需", freq_str, re.I))
        iv_spec_txt = str(m.get("iv_rate_spec") or "").strip()
        if is_prn:
            if iv_spec_txt:
                ledger.append(f"{m.get('name')}（按需/PRN）：核验输注配液与泵速：{iv_spec_txt}")
            continue

        sd_m = int(m["start_day"])
        sp_m = m.get("stop_day")
        sphm_m = str(m.get("stop_hm") or "23:59").strip()
        is_stopped = (sp_m is not None) and _is_valid_hm_v10(sphm_m) and (_ts(int(sp_m), sphm_m) <= now)
        end_d = int(sp_m) if is_stopped else cur_d

        hws = normalize_hold_windows_v10(m.get("hold_windows") or [])
        vis_intervals = []
        is_currently_held = False
        for hw in hws:
            hs_d = int(hw["start_day"])
            raw_hs_hm = hw.get("hold_hm") or hw.get("start_hm")
            if raw_hs_hm is not None and not _is_valid_hm_v10(raw_hs_hm):
                continue
            hs_hm = str(raw_hs_hm or _cdss.DEFAULT_HOLD_START_HM).strip()
            hs_ts = _ts(hs_d, hs_hm)
            if hs_ts > now or (is_stopped and hs_ts >= _ts(int(sp_m), sphm_m)):
                continue
            he_excl = (int(hw["end_day"]) + 1) if hw.get("end_day") is not None else end_d
            if hs_d < end_d and he_excl > sd_m:
                vis_intervals.append([max(sd_m, hs_d), min(end_d, he_excl)])
            if not is_stopped:
                raw_res_hm = hw.get("resume_hm") or hw.get("end_hm")
                res_hm = str(raw_res_hm or _cdss.DEFAULT_HOLD_RESUME_HM).strip() if (raw_res_hm is None or _is_valid_hm_v10(raw_res_hm)) else _cdss.DEFAULT_HOLD_RESUME_HM
                res_ts = _ts(int(hw["end_day"]) + 1, res_hm) if hw.get("end_day") is not None else (9999, "23:59")
                if hs_ts <= now < res_ts:
                    is_currently_held = True

        # Union overlapping visible hold intervals before deducting
        held_days = 0
        if vis_intervals:
            vis_intervals.sort()
            merged_iv = [vis_intervals[0]]
            for iv_s, iv_e in vis_intervals[1:]:
                if iv_s <= merged_iv[-1][1]:
                    merged_iv[-1][1] = max(merged_iv[-1][1], iv_e)
                else:
                    merged_iv.append([iv_s, iv_e])
            held_days = sum(max(0, iv_e - iv_s) for iv_s, iv_e in merged_iv)

        raw_span = max(0, end_d - sd_m)
        active_days = max(0, raw_span - held_days)

        # Strictly gate discharge_med & discharge_course on role == "DS"
        is_dc_med = bool(m.get("discharge_med")) if role == "DS" else False
        dc_course_txt = str(m.get("discharge_course") or "").strip() if role == "DS" else ""
        ind_target_txt = f"{m.get('indication') or ''} {m.get('target_condition') or ''}".strip()
        raw_pcd = m.get("planned_course_days")
        explicit_pcd = int(raw_pcd) if (isinstance(raw_pcd, (int, float)) and not isinstance(raw_pcd, bool) and 3 <= int(raw_pcd) <= 365) else None
        if explicit_pcd is not None and not (is_dc_med and (_LONGTERM_OR_POSTDC_RE.search(dc_course_txt) or _LONGTERM_OR_POSTDC_RE.search(ind_target_txt))):
            planned_n = explicit_pcd
        elif is_dc_med:
            planned_n = (
                None
                if (not ind_target_txt or _LONGTERM_OR_POSTDC_RE.search(dc_course_txt) or _LONGTERM_OR_POSTDC_RE.search(ind_target_txt))
                else _extract_planned_course_days_v14(ind_target_txt)
            )
        else:
            planned_n = None if _LONGTERM_OR_POSTDC_RE.search(ind_target_txt) else _extract_planned_course_days_v14(ind_target_txt)

        is_weekly = bool(re.search(r"每周[一1两2]次|\bqw\b|q\s*7\s*d", freq_str, re.I))
        is_qod = bool(re.search(r"隔日|\bqod\b|q\s*2\s*d", freq_str, re.I))
        if raw_span >= 2 or is_stopped or held_days > 0 or is_currently_held or planned_n is not None or (is_dc_med and dc_course_txt) or iv_spec_txt:
            sd_str = f"{_add_days_str(ad, sd_m)}(第{sd_m}天)" if ad else f"第{sd_m}天"
            hold_txt = f"（已扣除已发生暂停 {held_days} 天）" if held_days > 0 else ""
            if is_currently_held:
                line = f"{m.get('name')}：自{sd_str}启用，截至当前(第{cur_d}天)已过 {raw_span} 天{hold_txt}，当前暂停中，医嘱有效时长约 {active_days} 天（不代表实际给药次数）"
            elif is_weekly or is_qod:
                state_tail = f"至{_add_days_str(ad, end_d)}(第{end_d}天)停用" if is_stopped else f"截至当前(第{cur_d}天)在用"
                line = f"{m.get('name')}：自{sd_str}启用{state_tail}，已过 {raw_span} 天{hold_txt}，医嘱有效时长约 {active_days} 天（按频次 {freq_str} 执行，不代表实际给药次数）"
            elif is_stopped:
                ed_str = f"{_add_days_str(ad, end_d)}(第{end_d}天)" if ad else f"第{end_d}天"
                line = f"{m.get('name')}：{sd_str}启用至{ed_str}停用，跨越 {raw_span} 天{hold_txt}，医嘱有效时长约 {active_days} 天（不代表实际给药次数）"
            else:
                line = f"{m.get('name')}：自{sd_str}启用，截至当前(第{cur_d}天)已过 {raw_span} 天{hold_txt}，医嘱有效时长约 {active_days} 天（在用，不代表实际给药次数）"
            if iv_spec_txt:
                line += f"；核验输注配液与泵速：{iv_spec_txt}"
            m_dc_tot = re.search(r"(?:总疗程|全程|共需|总共)[^\d\n]{0,6}(\d{1,3})\s*(天|日|周)", dc_course_txt) if dc_course_txt else None
            dc_tot_d = (int(m_dc_tot.group(1)) * (7 if m_dc_tot.group(2) == "周" else 1)) if m_dc_tot else None
            eff_planned_n = planned_n if planned_n is not None else dc_tot_d
            if eff_planned_n is not None and active_days < eff_planned_n:
                if is_stopped:
                    line += f"；实际有效时长短于原定 {eff_planned_n} 天周期（勿写为已完成{eff_planned_n}天疗程）"
                elif role == "DS" and is_dc_med:
                    rem_est = max(1, eff_planned_n - active_days)
                    line += f"；原定目标总疗程约 {eff_planned_n} 天，住院有效时长约 {active_days} 天，出院后仍需续服约 {rem_est} 天（{active_days}+{rem_est}={eff_planned_n}天）"
                else:
                    line += f"；原定目标总疗程约 {eff_planned_n} 天，当前尚未满疗程（勿写为已完成{eff_planned_n}天疗程）"
            elif role == "DS" and is_dc_med and dc_course_txt:
                post_dc_days = (
                    None
                    if re.search(r"长期|终身|持续维持|规律服药|按需|prn", dc_course_txt, re.I)
                    else _extract_planned_course_days_v14(dc_course_txt)
                )
                if post_dc_days is not None:
                    cum_days = active_days + post_dc_days
                    line += f"；出院带药安排：{dc_course_txt}（住院有效时长约 {active_days} 天 + 出院续服 {post_dc_days} 天 = 累计总疗程约 {cum_days} 天）"
                else:
                    line += f"；出院带药安排：{dc_course_txt}（住院有效时长与出院维持/随访周期分开表述）"
            ledger.append(line)

    sv = (vis or {}).get("surg_visible") or {}
    surg = ((script or {}).get("treatments") or {}).get("surgery")
    if (profile or {}).get("surgical") and isinstance(surg, dict) and sv.get("phase") == "postop":
        do_d = int(sv.get("do_day") or 0)
        op_s = str(sv.get("op_start_hm") or "")
        op_e = str(sv.get("op_end_hm") or "")
        if op_s and op_e:
            op_mins = _to_mins(do_d, op_e) - _to_mins(do_d, op_s)
            if op_mins < 0:
                op_mins += 1440
            op_h, op_rm = divmod(op_mins, 60)
            hm_readable = f"约 {op_h} 小时 {op_rm} 分钟" if (op_h and op_rm) else (f"{op_h} 小时" if op_h else f"{op_rm} 分钟")
            ledger.append(f"手术实际耗时：{op_mins} 分钟（即 {hm_readable}，{op_s}-{op_e}）")
        if role in ("POST", "SUP", "DAILY") and op_e and _is_valid_hm_v10(cur_hm):
            delta_mins = _to_mins(cur_d, cur_hm) - _to_mins(do_d, op_e)
            if 0 < delta_mins <= 72 * 60:
                hrs_full, rem_m = divmod(delta_mins, 60)
                ds_cur = (vis or {}).get("daily_state") or {}
                ds_hm = str(ds_cur.get("obs_hm") or "").strip()
                obs_note = ""
                if ds_cur.get("day") is not None and int(ds_cur["day"]) == do_d and _is_valid_hm_v10(ds_hm) and ds_hm != cur_hm:
                    obs_delta = _to_mins(do_d, ds_hm) - _to_mins(do_d, op_e)
                    if 0 < obs_delta < delta_mins:
                        oh, om = divmod(obs_delta, 60)
                        obs_note = f"；截至床旁观测时刻({ds_hm})距术毕({op_e})仅 {oh} 小时 {om} 分钟（引用 {ds_hm} 观测时勿混用 {cur_hm} 的术后时长）"
                if obs_note:
                    if delta_mins < 24 * 60:
                        ledger.append(f"截至本文书时刻({cur_hm})距术毕({op_e})经过：{hrs_full} 小时 {rem_m} 分钟（尚未满 24 小时，勿写为术后已满24小时{obs_note}）")
                    else:
                        ledger.append(f"截至本文书时刻({cur_hm})距术毕({op_e})经过：{hrs_full} 小时 {rem_m} 分钟（已满 {(hrs_full // 24) * 24} 小时{obs_note}）")
                elif delta_mins < 24 * 60:
                    ledger.append(f"距术毕经过：{hrs_full} 小时 {rem_m} 分钟（尚未满 24 小时，勿写为术后已满24小时）")
                else:
                    ledger.append(f"距术毕经过：{hrs_full} 小时 {rem_m} 分钟（已满 {(hrs_full // 24) * 24} 小时）")

        bool_parts = []
        if sv.get("has_drain") is True:
            bool_parts.append("术中置入引流管=是")
        if surg.get("has_pathology") is True:
            path_rep = any(
                (e.get("kind") == "病理" or "病理" in str(e.get("name") or ""))
                for e in ((vis or {}).get("reported_positive") or []) + ((vis or {}).get("reported_normal_exclusion") or [])
            )
            bool_parts.append("术中送检病理=是（病理结果已回报）" if path_rep else "术中送检病理=是（病理尚待回报）")
        if bool_parts:
            ledger.append("术中事实核对：" + "；".join(bool_parts))

        if role in ("ANES", "POST", "DS"):
            dur_parts = []
            anes_s = str(sv.get("anes_start_hm") or "")
            pacu_in = str(sv.get("pacu_in_hm") or "")
            ward_ret = str(sv.get("ward_return_hm") or "")
            ward_vis = bool(ward_ret and _is_valid_hm_v10(ward_ret) and _ts(do_d, ward_ret) <= now)
            det_p = str(sv.get("anesthesia_and_pacu_detail") or "")
            pacu_in_cands = []
            for pat_pi in (
                r"(?:转入|入|送入|进入)\s*(?:PACU|复苏室|恢复室)[^\d\n，,。；;]{0,8}([01]\d|2[0-3]):([0-5]\d)",
                r"([01]\d|2[0-3]):([0-5]\d)[^\d\n，,。；;]{0,6}(?:转入|入|送入|进入)\s*(?:PACU|复苏室|恢复室)",
            ):
                for m_pi in re.finditer(pat_pi, det_p, re.I):
                    hm_pi = f"{m_pi.group(1)}:{m_pi.group(2)}"
                    if (
                        _is_valid_hm_v10(hm_pi)
                        and _ts(do_d, hm_pi) <= now
                        and (not op_e or _to_mins(do_d, hm_pi) >= _to_mins(do_d, op_e))
                        and (not ward_vis or _to_mins(do_d, hm_pi) <= _to_mins(do_d, ward_ret))
                    ):
                        pacu_in_cands.append((_to_mins(do_d, hm_pi), hm_pi))
            if pacu_in_cands:
                pacu_in = min(pacu_in_cands)[1]
            anes_end_m = re.search(r"(?:麻醉结束|停止麻醉)[^\d\n，,。；;]{0,8}([01]\d|2[0-3]):([0-5]\d)", det_p)
            anes_end_hm = f"{anes_end_m.group(1)}:{anes_end_m.group(2)}" if anes_end_m else None
            if anes_s and anes_end_hm and _ts(do_d, anes_end_hm) <= now:
                am = _to_mins(do_d, anes_end_hm) - _to_mins(do_d, anes_s)
                if am < 0:
                    am += 1440
                dur_parts.append(f"麻醉总时长 {am} 分钟（{anes_s}-{anes_end_hm}）")
            elif anes_s and ward_vis:
                am = _to_mins(do_d, ward_ret) - _to_mins(do_d, anes_s)
                if am < 0:
                    am += 1440
                dur_parts.append(f"麻醉开始至返房跨度 {am} 分钟（{anes_s}-{ward_ret}）")
            if pacu_in and _is_valid_hm_v10(pacu_in) and _ts(do_d, pacu_in) <= now:
                pacu_in_m = _to_mins(do_d, pacu_in)
                exit_kw_p = r"(?:出PACU|转出PACU|出复苏室|转出复苏室|出恢复室|转出恢复室)"
                exit_cands_p = []
                for pat_p in (rf"{exit_kw_p}[^\d\n，,。；;]{{0,12}}([01]\d|2[0-3]):([0-5]\d)", rf"([01]\d|2[0-3]):([0-5]\d)[^\d\n，,。；;]{{0,12}}{exit_kw_p}"):
                    for m_ep in re.finditer(pat_p, det_p, re.I):
                        hm_ep = f"{m_ep.group(1)}:{m_ep.group(2)}"
                        ep_m = _to_mins(do_d, hm_ep)
                        if ep_m > pacu_in_m and _ts(do_d, hm_ep) <= now and (not ward_vis or ep_m <= _to_mins(do_d, ward_ret)):
                            exit_cands_p.append((ep_m, hm_ep))
                if exit_cands_p:
                    exit_m, exit_hm = max(exit_cands_p)
                    pm = exit_m - pacu_in_m
                    w_tail = f"，{ward_ret}返房" if (ward_vis and exit_hm != ward_ret) else ""
                    dur_parts.append(f"PACU复苏时长 {pm} 分钟（{pacu_in}-{exit_hm}出PACU{w_tail}）")
                elif ward_vis:
                    pm = _to_mins(do_d, ward_ret) - pacu_in_m
                    if pm < 0:
                        pm += 1440
                    dur_parts.append(f"入PACU至返房跨度 {pm} 分钟（{pacu_in}-{ward_ret}）")
            if dur_parts:
                ledger.append("麻醉/复苏时间核算：" + "；".join(dur_parts))
            if role == "ANES":
                det_iv_clauses = [
                    cl.strip() for cl in re.split(r"[。；;\n]+", det_p)
                    if cl.strip() and re.search(r"ml/h|mg/h|ug/\(?kg|μg/\(?kg", cl, re.I)
                ]
                if det_iv_clauses:
                    ledger.append("麻醉维持泵注核验：" + "；".join(det_iv_clauses[:2]))
    return ledger


def compute_pending_closure_ledger_v14(profile, script, spec, vis):
    """Invariant 2 (disease-agnostic, strictly Non-Interfering): surface unclosed exams, held meds, and home-med reconciliation."""
    ledger = []
    role = str((spec or {}).get("role") or "")
    cur_d = int((spec or {}).get("day") or 0)
    los = int((profile or {}).get("los") or 0)
    if role != "DS" and not (role in ("DAILY", "SUP") and los >= 3 and cur_d >= los - 1):
        return ledger

    for e in (vis.get("ordered_pending") or []):
        ledger.append(
            f"未回报检查待闭环：{e['name']}（第{e.get('order_day', 0)}天开具）"
            " -> 请交代追踪状态或出院后门诊复核安排"
        )
    if role == "DS":
        for hm in (vis.get("held_at_discharge_meds") or []):
            rsn = hm.get("reason") or "阶段性暂停"
            ledger.append(
                f"出院仍处暂停状态药物：{hm['name']}（暂停原因：{rsn}）"
                " -> 须交代暂停原因及恢复条件，不并入继续用药"
            )
        for sp_act in (vis.get("decided_pending_supportive") or []):
            ledger.append(
                f"已拟定尚未实施处置：{sp_act} -> 请于出院记录交代门急诊随访实施或取消原因"
            )
        raw_hms = ((script or {}).get("treatments") or {}).get("home_medications")
        if isinstance(raw_hms, list):
            for h_it in raw_hms:
                if not isinstance(h_it, dict) or not str(h_it.get("name") or "").strip():
                    continue
                d_act = str(h_it.get("discharge_action") or "").strip()
                if d_act in ("resume", "adjust", "stop"):
                    note_s = f"（{str(h_it.get('note') or '').strip()}）" if str(h_it.get("note") or "").strip() else ""
                    ledger.append(
                        f"院前慢病药出院交接：{h_it['name']}（原方案：{h_it.get('dose','')} {h_it.get('route','')} {h_it.get('freq','')}；去向：{d_act}{note_s}）"
                    )
    return ledger


def _project_v14_raw_prefix_context(profile, script, spec, mode="day_prefix"):
    """Shared raw-event prefix projector for Day-Prefix (cond_P) and Timestamp-Prefix (cond_T).

    No semantic state reduction, no causal role-window masking, no sanitize_fn free-text scrubbing,
    and no arithmetic/closure ledgers. Missing daily_state returns None symmetrically with cond_C/M.
    """
    cur_d = int(spec["day"])
    cur_hm = str(spec.get("time") or "00:00")
    now = _ts(cur_d, cur_hm)
    is_ts = (mode == "timestamp_prefix")
    role = str(spec.get("role") or "")
    ad = str(profile["admit_date"])
    dp = script.get("diagnosis_plan") or {}
    tr = script.get("treatments") or {}
    surg = tr.get("surgery")
    daily = script.get("daily_states") or []

    if is_ts:
        vis_daily = [
            d for d in daily
            if isinstance(d, dict) and d.get("day") is not None and _is_valid_hm_v10(d.get("obs_hm"))
            and _ts(int(d["day"]), str(d["obs_hm"]).strip()) <= now
        ]
        raw_ds = max(vis_daily, key=lambda d: _ts(int(d["day"]), str(d["obs_hm"]).strip())) if vis_daily else None
    else:
        day_rows = [d for d in daily if isinstance(d, dict) and d.get("day") is not None and int(d["day"]) == cur_d]
        if day_rows:
            raw_ds = max(day_rows, key=lambda d: str(d.get("obs_hm") or "00:00"))
        else:
            prior_rows = [d for d in daily if isinstance(d, dict) and d.get("day") is not None and int(d["day"]) <= cur_d]
            raw_ds = max(prior_rows, key=lambda d: (int(d["day"]), str(d.get("obs_hm") or "00:00"))) if prior_rows else None

    if isinstance(raw_ds, dict):
        ds_out = dict(raw_ds)
        if ad:
            ds_out["observation_at"] = f"{_add_days_str(ad, int(ds_out.get('day') or cur_d))} {ds_out.get('obs_hm') or ''}".strip()
    else:
        ds_out = None

    admit_secs = []
    for sdx in (dp.get("secondary_diagnoses") or []):
        src = sdx.get("source") or ("admit_finding" if sdx.get("at_admission") is True else "inpatient_new")
        if src in ("pre_existing", "admit_finding"):
            nm = str(sdx.get("name") or "").strip()
            if nm and nm not in admit_secs:
                admit_secs.append(nm)

    active_diffs = []
    for df in (dp.get("differentials") or []):
        nm = str(df.get("name") or "").strip()
        rsn = str(df.get("reason") or "").strip()
        if nm:
            active_diffs.append(f"{nm}（{rsn}）" if rsn else nm)

    raw_evs = []
    for r in daily:
        if not isinstance(r, dict) or r.get("day") is None:
            continue
        d_r = int(r["day"])
        hm_r = str(r.get("obs_hm") or "00:00").strip()
        vis_r = (_is_valid_hm_v10(r.get("obs_hm")) and _ts(d_r, hm_r) <= now) if is_ts else (d_r <= cur_d)
        if vis_r:
            d_dt = _add_days_str(ad, d_r) if ad else f"第{d_r}天"
            hm_lbl = f" {hm_r}" if (is_ts and _is_valid_hm_v10(hm_r)) else ""
            mon_s = f"；监测：{r.get('bedside_monitoring')}" if str(r.get("bedside_monitoring") or "").strip() else ""
            raw_evs.append((
                d_r, hm_r, 0,
                f"第{d_r}天({d_dt}{hm_lbl}) 床旁观测：T {r.get('T')}℃ P {r.get('P')}次/分 R {r.get('R')}次/分 BP {r.get('SBP')}/{r.get('DBP')}mmHg，{r.get('bedside_symptoms_signs') or ''}{mon_s}",
            ))

    for e in (script.get("exams") or []):
        if not isinstance(e, dict) or e.get("order_day") is None:
            continue
        od = int(e["order_day"])
        ohm = str(e.get("order_hm") or "00:00").strip()
        vis_ord = _exam_ordered_at(e, now) if is_ts else (od <= cur_d)
        if not vis_ord:
            continue
        od_dt = _add_days_str(ad, od) if ad else f"第{od}天"
        vis_rep = _exam_reported_at(e, now) if is_ts else ((not e.get("pending_at_discharge")) and e.get("result_day") is not None and int(e["result_day"]) <= cur_d)
        if vis_rep:
            rd = int(e["result_day"])
            rhm = str(e.get("result_hm") or "00:00").strip()
            rd_dt = _add_days_str(ad, rd) if ad else f"第{rd}天"
            rhm_lbl = f" {rhm}" if (is_ts and _is_valid_hm_v10(rhm)) else ""
            raw_evs.append((
                rd, rhm, 1,
                f"第{rd}天({rd_dt}{rhm_lbl}) 检查回报：{e.get('name')}（第{od}天 {od_dt}开具）: {e.get('finding') or ''}",
            ))
        else:
            ohm_lbl = f" {ohm}" if (is_ts and _is_valid_hm_v10(ohm)) else ""
            raw_evs.append((
                od, ohm, 1,
                f"第{od}天({od_dt}{ohm_lbl}) 已开具检查：{e.get('name')}（待回报）",
            ))

    for m in (tr.get("medications") or []):
        if not isinstance(m, dict):
            continue
        sd_m = m.get("start_day")
        shm_m = str(m.get("start_hm") or "00:00").strip()
        vis_start = (sd_m is not None and _is_valid_hm_v10(m.get("start_hm")) and _ts(int(sd_m), shm_m) <= now) if is_ts else (sd_m is not None and int(sd_m) <= cur_d)
        if vis_start:
            sd_i = int(sd_m)
            sd_dt = _add_days_str(ad, sd_i) if ad else f"第{sd_i}天"
            iv_s = f" [输注：{m['iv_rate_spec']}]" if str(m.get("iv_rate_spec") or "").strip() else ""
            dc_s = f"（出院带药，疗程：{m.get('discharge_course') or '按医嘱'}）" if (role == "DS" and m.get("discharge_med")) else ""
            raw_evs.append((
                sd_i, shm_m, 2,
                f"第{sd_i}天({sd_dt}) 启动医嘱：{m.get('name')} {m.get('dose')} {m.get('route')} {m.get('freq')}{iv_s}{dc_s}（{m.get('indication') or ''}）",
            ))
        for hw in normalize_hold_windows_v10(m.get("hold_windows") or []):
            hs_d = int(hw["start_day"])
            hs_hm = str(hw.get("hold_hm") or hw.get("start_hm") or _cdss.DEFAULT_HOLD_START_HM).strip()
            vis_hs = (_is_valid_hm_v10(hs_hm) and _ts(hs_d, hs_hm) <= now) if is_ts else (hs_d <= cur_d)
            if vis_hs:
                hs_dt = _add_days_str(ad, hs_d) if ad else f"第{hs_d}天"
                raw_evs.append((
                    hs_d, hs_hm, 3,
                    f"第{hs_d}天({hs_dt}) 暂停医嘱：{m.get('name')}（{hw.get('reason') or '阶段性暂停'}）",
                ))
            res_d = int(hw["end_day"]) + 1
            res_hm = str(hw.get("resume_hm") or hw.get("end_hm") or _cdss.DEFAULT_HOLD_RESUME_HM).strip()
            sp_chk = m.get("stop_day")
            sp_hm_chk = str(m.get("stop_hm") or "23:59").strip()
            if is_ts:
                vis_res = _is_valid_hm_v10(res_hm) and _ts(res_d, res_hm) <= now and (
                    sp_chk is None or not _is_valid_hm_v10(sp_hm_chk) or _ts(res_d, res_hm) < _ts(int(sp_chk), sp_hm_chk)
                )
            else:
                vis_res = res_d <= cur_d and (sp_chk is None or res_d < int(sp_chk))
            if vis_res:
                res_dt = _add_days_str(ad, res_d) if ad else f"第{res_d}天"
                raw_evs.append((
                    res_d, res_hm, 3,
                    f"第{res_d}天({res_dt}) 恢复医嘱：{m.get('name')}",
                ))
        sp_d = m.get("stop_day")
        sphm = str(m.get("stop_hm") or "23:59").strip()
        vis_sp = (sp_d is not None and _is_valid_hm_v10(sphm) and _ts(int(sp_d), sphm) <= now) if is_ts else (sp_d is not None and int(sp_d) <= cur_d)
        if vis_sp:
            sp_i = int(sp_d)
            sp_dt = _add_days_str(ad, sp_i) if ad else f"第{sp_i}天"
            raw_evs.append((
                sp_i, sphm, 4,
                f"第{sp_i}天({sp_dt}) 停用医嘱：{m.get('name')}",
            ))

    for sa in (tr.get("supportive_actions") or []):
        if not isinstance(sa, dict):
            continue
        sa_sd = sa.get("start_day")
        sa_shm = str(sa.get("start_hm") or "00:00").strip()
        vis_sa_s = (sa_sd is not None and _is_valid_hm_v10(sa.get("start_hm") or "00:00") and _ts(int(sa_sd), sa_shm) <= now) if is_ts else (sa_sd is not None and int(sa_sd) <= cur_d)
        if vis_sa_s:
            sa_i = int(sa_sd)
            sa_dt = _add_days_str(ad, sa_i) if ad else f"第{sa_i}天"
            raw_evs.append((sa_i, sa_shm, 5, f"第{sa_i}天({sa_dt}) 支持/操作处置：{sa.get('action')}"))
        sa_sp = sa.get("stop_day")
        sa_sphm = str(sa.get("stop_hm") or "23:59").strip()
        vis_sa_sp = (sa_sp is not None and _is_valid_hm_v10(sa.get("stop_hm") or "23:59") and _ts(int(sa_sp), sa_sphm) <= now) if is_ts else (sa_sp is not None and int(sa_sp) <= cur_d)
        if vis_sa_sp:
            sp_i = int(sa_sp)
            sp_dt = _add_days_str(ad, sp_i) if ad else f"第{sp_i}天"
            raw_evs.append((sp_i, sa_sphm, 5, f"第{sp_i}天({sp_dt}) 停止支持处置：{sa.get('action')}"))

    if (profile or {}).get("surgical") and isinstance(surg, dict):
        if is_ts:
            d_d = surg.get("do_day")
            p_d = surg.get("plan_decide_day")
            p_hm = str(surg.get("plan_decide_hm") or "00:00").strip()
            if p_d is not None and _is_valid_hm_v10(p_hm) and _ts(int(p_d), p_hm) <= now:
                p_dt = _add_days_str(ad, int(p_d)) if ad else f"第{p_d}天"
                d_dt = _add_days_str(ad, int(d_d)) if (ad and d_d is not None) else f"第{d_d}天"
                raw_evs.append((
                    int(p_d), p_hm, 6,
                    f"第{p_d}天({p_dt}) 术前排程：拟于第{d_d}天({d_dt}) {surg.get('planned_op_start_hm')}-{surg.get('planned_op_end_hm')} 在{surg.get('anesthesia')}下行{surg.get('name')}；评估：{surg.get('preop_eval') or ''}",
                ))
            if d_d is not None:
                d_i = int(d_d)
                d_dt = _add_days_str(ad, d_i) if ad else f"第{d_i}天"
                op_s_hm = str(surg.get("op_start_hm") or "").strip()
                op_e_hm = str(surg.get("op_end_hm") or "").strip()
                if _is_valid_hm_v10(op_s_hm) and _ts(d_i, op_s_hm) <= now and (not _is_valid_hm_v10(op_e_hm) or _ts(d_i, op_e_hm) > now):
                    raw_evs.append((
                        d_i, op_s_hm, 6,
                        f"第{d_i}天({d_dt} {op_s_hm}) 手术进行中：{surg.get('name')}（麻醉：{surg.get('anesthesia')}）",
                    ))
                if _is_valid_hm_v10(op_e_hm) and _ts(d_i, op_e_hm) <= now:
                    dr_str = f"；引流管={surg.get('has_drain')}" if surg.get("has_drain") is not None else ""
                    raw_evs.append((
                        d_i, op_e_hm, 6,
                        f"第{d_i}天({d_dt}) 手术完成：{surg.get('name')}（{op_s_hm}-{op_e_hm}，麻醉：{surg.get('anesthesia')}）；术中：{surg.get('intraop_detail') or ''}{dr_str}",
                    ))
                wr_hm = str(surg.get("ward_return_hm") or surg.get("post_hm") or "").strip()
                if _is_valid_hm_v10(wr_hm) and _ts(d_i, wr_hm) <= now:
                    raw_evs.append((
                        d_i, wr_hm, 7,
                        f"第{d_i}天({d_dt} {wr_hm}) 麻醉复苏与术后安返：麻醉复苏：{surg.get('anesthesia_and_pacu_detail') or ''}；术后计划：{surg.get('postop_plan') or ''}",
                    ))
                dr_d = surg.get("drain_remove_day")
                dr_hm = str(surg.get("drain_remove_hm") or "08:30").strip()
                if surg.get("has_drain") and dr_d is not None and _is_valid_hm_v10(dr_hm) and _ts(int(dr_d), dr_hm) <= now:
                    dr_i = int(dr_d)
                    raw_evs.append((
                        dr_i, dr_hm, 8,
                        f"第{dr_i}天({_add_days_str(ad, dr_i) if ad else f'第{dr_i}天'}) 拔除引流管",
                    ))
        else:
            p_d = int(surg.get("plan_decide_day") or 0)
            d_d = int(surg.get("do_day") or 0)
            if p_d <= cur_d < d_d:
                p_dt = _add_days_str(ad, p_d) if ad else f"第{p_d}天"
                d_dt = _add_days_str(ad, d_d) if ad else f"第{d_d}天"
                raw_evs.append((
                    p_d, str(surg.get("plan_decide_hm") or "00:00"), 6,
                    f"第{p_d}天({p_dt}) 术前排程：拟于第{d_d}天({d_dt}) {surg.get('planned_op_start_hm')}-{surg.get('planned_op_end_hm')} 在{surg.get('anesthesia')}下行{surg.get('name')}；评估：{surg.get('preop_eval') or ''}",
                ))
            elif d_d <= cur_d:
                d_dt = _add_days_str(ad, d_d) if ad else f"第{d_d}天"
                dr_str = f"；引流管={surg.get('has_drain')}"
                if surg.get("has_drain") and surg.get("drain_remove_day") is not None and int(surg["drain_remove_day"]) <= cur_d:
                    dr_d = int(surg["drain_remove_day"])
                    dr_str += f"（第{dr_d}天已拔除）"
                raw_evs.append((
                    d_d, str(surg.get("op_end_hm") or "00:00"), 6,
                    f"第{d_d}天({d_dt}) 手术事件：{surg.get('name')}（{surg.get('op_start_hm')}-{surg.get('op_end_hm')}，麻醉：{surg.get('anesthesia')}）；术中：{surg.get('intraop_detail') or ''}；麻醉复苏：{surg.get('anesthesia_and_pacu_detail') or ''}；术后计划：{surg.get('postop_plan') or ''}{dr_str}",
                ))

    raw_evs.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    return {
        "visibility_mode": "timestamp_prefix" if is_ts else "prefix_only",
        "cur_d": cur_d,
        "date_str": _add_days_str(ad, cur_d) if ad else f"第{cur_d}天",
        "admit_dx_name": dp.get("admit_dx_name") or dp.get("primary_dx_full") or "",
        "admit_state": dp.get("admit_state") or "确诊",
        "admit_secondary_diagnoses": admit_secs,
        "active_diffs": active_diffs,
        "prefix_events": [x[3] for x in raw_evs],
        "daily_state": ds_out,
    }


def project_v14_prefix_only_context(profile, script, spec):
    """Day-level chronological prefix projector (event_day <= spec['day'], missing daily_state fails closed)."""
    return _project_v14_raw_prefix_context(profile, script, spec, mode="day_prefix")


def project_v14_timestamp_prefix_context(profile, script, spec):
    """Strict timestamp-level chronological prefix projector (event_ts <= (spec['day'], spec['time']))."""
    return _project_v14_raw_prefix_context(profile, script, spec, mode="timestamp_prefix")
