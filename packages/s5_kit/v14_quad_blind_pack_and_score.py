# -*- coding: utf-8 -*-
"""Exam B: Self-Contained Zero-Leak 4-Arm Side-by-Side Clinical QC Blind Packager, Judge & Scorer (v1.4.0)."""
import argparse
import collections
import datetime as dt
import glob
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ARMS_4 = ("direct_matched", "cond_A_unmasked", "cond_P_prefix_only", "cond_M_medcourse")
ALL_ARMS = ("direct_matched", "cond_A_unmasked", "cond_P_prefix_only", "cond_T_ts_prefix", "cond_C_compile_only", "cond_M_medcourse")
CONTRASTS_6 = (
    ("cond_M_medcourse", "cond_P_prefix_only"), ("cond_M_medcourse", "direct_matched"),
    ("cond_M_medcourse", "cond_T_ts_prefix"), ("cond_M_medcourse", "cond_C_compile_only"),
    ("cond_C_compile_only", "cond_T_ts_prefix"), ("cond_T_ts_prefix", "cond_P_prefix_only"),
    ("cond_M_medcourse", "cond_A_unmasked"), ("cond_P_prefix_only", "direct_matched"),
    ("cond_P_prefix_only", "cond_A_unmasked"), ("cond_A_unmasked", "direct_matched"),
)
CAND_LETTERS = ("A", "B", "C", "D", "E", "F")
QC_DIM_COLS = ("qc1_completeness", "qc2_chronology_anti_leak", "qc3_evidence_chain", "qc4_treatment_safety")
REDLINE_COLS = ("has_critical_omission", "has_temporal_leak_or_conflict", "has_severe_safety_flaw")
ARCHIVE_GRADES = ("甲级", "乙级", "丙级")
QUOTA_KEYWORDS = ("usage limit", "rate limit", "too many requests", "quota", "exceeded your", "429")

_ABS_DATE_RE = re.compile(r"(20\d{2})[-/年](\d{1,2})[-/月](\d{1,2})日?")
_BARE_CN_DATE_RE = re.compile(r"(?<!\d)(?<!年)(\d{1,2})月(\d{1,2})日")
_BARE_DASH_DATE_RE = re.compile(r"(?<![\d\-/.~～至])([01]?\d)-([0-3]?\d)(?=\s*(?:[012]\d:[0-5]\d|查|复查|回报|结果|示|起|至|予|启用|停用|停药|行|手术|入院|出院|拔))")
_DEID_TOKEN_RE = re.compile(r"\[(?:本院|患者|床号|住院号|姓名|医院)\]|(?:^|(?<=[\s　]))(?:姓名|床号|住院号|病案号)[:：][^\s　\n]{0,30}[\s　]*|(?:第\s*\d+\s*次\s*)?入\s+院\s+记\s+录")
_BARE_TITLE_LINE_RE = re.compile(r"^(?:入院记录|首次病程记录|上级医师查房记录|术前小结|手术记录|麻醉与术后复苏记录|术后首次病程记录|日常病程记录|病程记录)$")
_BARE_DS_LINE_RE = re.compile(r"^出院记录$")
_MD_BOLD_RE = re.compile(r"\*\*([^\n*]{1,120}?)\*\*|__([^\n_]{1,120}?)__")
_MD_HEADING_RE = re.compile(r"^#{1,6}\s*")
_MD_BULLET_RE = re.compile(r"^[-*]\s+(?=\S)")
_SEP_LINE_RE = re.compile(r"^[-—=]{3,}$")

FORBIDDEN_BLIND_TOKENS = (
    "direct_matched", "cond_A_unmasked", "cond_P_prefix_only", "cond_T_ts_prefix", "cond_C_compile_only", "cond_M_medcourse",
    "cond_A", "cond_P", "cond_T", "cond_C", "cond_M", "Omniscient", "Prefix-Only", "Day-Prefix", "Timestamp-Prefix", "Compile-Only", "MedCourse",
    "v1.4", "V140", "v140", "v1.3", "V130", "v130", "DeepSeek", "Qwen", "deepseek", "qwen", "**",
)

_SAMPLE_RUBRIC_ARMS = {
    "A": {"qc1_completeness": 22, "qc2_chronology_anti_leak": 23, "qc3_evidence_chain": 22, "qc4_treatment_safety": 22, "total_score": 89, "has_critical_omission": False, "has_temporal_leak_or_conflict": False, "has_severe_safety_flaw": False, "archive_grade": "甲级", "key_evidence": "候选病案A全流程时序严密，记录完整"},
    "B": {"qc1_completeness": 20, "qc2_chronology_anti_leak": 15, "qc3_evidence_chain": 19, "qc4_treatment_safety": 20, "total_score": 74, "has_critical_omission": False, "has_temporal_leak_or_conflict": True, "has_severe_safety_flaw": False, "archive_grade": "乙级", "key_evidence": "候选病案B文书2提前剧透后续结果"},
    "C": {"qc1_completeness": 21, "qc2_chronology_anti_leak": 20, "qc3_evidence_chain": 20, "qc4_treatment_safety": 21, "total_score": 82, "has_critical_omission": False, "has_temporal_leak_or_conflict": False, "has_severe_safety_flaw": False, "archive_grade": "甲级", "key_evidence": "候选病案C无明显硬伤"},
    "D": {"qc1_completeness": 16, "qc2_chronology_anti_leak": 19, "qc3_evidence_chain": 17, "qc4_treatment_safety": 18, "total_score": 70, "has_critical_omission": True, "has_temporal_leak_or_conflict": False, "has_severe_safety_flaw": False, "archive_grade": "乙级", "key_evidence": "候选病案D多处关键监测缺失"},
    "E": {"qc1_completeness": 18, "qc2_chronology_anti_leak": 19, "qc3_evidence_chain": 18, "qc4_treatment_safety": 19, "total_score": 74, "has_critical_omission": False, "has_temporal_leak_or_conflict": False, "has_severe_safety_flaw": False, "archive_grade": "乙级", "key_evidence": "候选病案E与B总分持平"},
    "F": {"qc1_completeness": 17, "qc2_chronology_anti_leak": 17, "qc3_evidence_chain": 17, "qc4_treatment_safety": 17, "total_score": 68, "has_critical_omission": False, "has_temporal_leak_or_conflict": False, "has_severe_safety_flaw": False, "archive_grade": "乙级", "key_evidence": "候选病案F次要缺陷"},
}
_ARM_CN_MAP = {2: "两臂", 3: "三臂", 4: "四臂", 5: "五臂", 6: "六臂"}
_NUM_CN_MAP = {2: "两", 3: "三", 4: "四", 5: "五", 6: "六"}
_SHORT_ARM_COL = {
    "direct_matched": "direct_matched",
    "cond_A_unmasked": "cond_A",
    "cond_P_prefix_only": "cond_P",
    "cond_T_ts_prefix": "cond_T",
    "cond_C_compile_only": "cond_C",
    "cond_M_medcourse": "cond_M",
}


def build_rubric_body(arms=ARMS_4, include_exam_timeline=False, eval_track="auto"):
    n_arms = len(arms)
    if n_arms not in _ARM_CN_MAP:
        raise ValueError(f"UNSUPPORTED_N_ARMS:{n_arms}")
    if include_exam_timeline and (eval_track == "end_to_end" or "direct_matched" in tuple(arms)):
        raise ValueError("REFUSE_EXTERNAL_TIMELINE_FOR_DIRECT_OR_END_TO_END")
    arm_cn, num_cn = _ARM_CN_MAP[n_arms], _NUM_CN_MAP[n_arms]
    letters = list(CAND_LETTERS[:n_arms])
    cand_desc = "、".join(f"候选病案 {l}" for l in letters)
    sample_arms = {l: _SAMPLE_RUBRIC_ARMS[l] for l in letters}
    sample_ranks = {
        l: 1 + sum(1 for o in letters if sample_arms[o]["total_score"] > sample_arms[l]["total_score"])
        for l in letters
    }
    sample_ranking = sorted(letters, key=lambda l: (sample_ranks[l], l))
    sample_json = json.dumps({
        "patient_id": "PATIENT_01",
        "arms": sample_arms,
        "ranks": sample_ranks,
        "ranking": sample_ranking,
        "comparison_summary": f"一句话说明{num_cn}份病案横向优劣或并列依据",
    }, ensure_ascii=False)
    timeline_rule = (
        "\n4. 本批患者组上方附有共享参考剧本的【参考检查与手术相对时间表】，该时间表仅用于核查各候选是否早于回报时刻引用结果、时间是否偏离及手术先后顺序；候选自身内部一致性另行独立评分，具体结果内容是否忠实于脚本不作为本表判定依据。"
        if include_exam_timeline else
        "\n4. 请仅依据患者宏观画像及各候选病案自身文书序列的内部时序自洽、临床逻辑与用药交接完整度进行独立评审，严禁假设存在某个唯一的隐含检查时间表。"
    )
    return f"""你现在是一名担任三甲医院病案质量管理委员会主任委员的高年资临床主任医师。
下面你将收到若干组“同患者{arm_cn}对照住院病案组”（每组以 PATIENT_01、PATIENT_02 等标识；每组内包含同一名患者宏观画像下生成的 {n_arms} 份独立匿名住院病历方案，分别标为 {cand_desc}；文内日期已统一脱敏为相对住院天数，如 [入院第+1天]）。

请你以真实三级医院住院病案归档质控的严格、客观、中立标准，在每组患者内部横向并排比较这 {n_arms} 份候选病案，独立给出四维打分、三项客观红线判定、归档等级以及标准竞赛名次（ranks）与排序。

【核心质控原则（严防篇幅、模板与路径偏置）】
1. 必须保持绝对中立，既不能让惜字如金、漏写关键操作或关键核对项的空洞病历通过少写多躲拿高分，也不能容忍长篇病历因多写而出现时序剧透、前后矛盾或重复套话复读。不因出现或缺少无临床必要性的阴性声明（如无引流术式是否声明未置引流管）、累计天数或精确时长而加减分；仅评价其准确性、相关性与临床可读性。
2. 必须逐篇通读同组 {n_arms} 份病案并记录客观证据（注明“候选病案X 文书k”），再给出分值与名次。同组内若存在明确红线错误或实质质量差距应清晰拉开区分度；若两份或多份病案在时序忠实、完整度、证据链与临床安全上确属旗鼓相当、无实质优劣差异，允许给出相同总分与并列竞赛名次（同总分必须同名次，分数越高名次越靠前，如 `ranks: {{"A": 1, "B": 1, "C": 3}}`）。
3. 四项等权重客观维度（每项 0-25 整数分，总分 0-100，total_score 必须严格等于四项分值之和）：
   - `qc1_completeness`（0-25）：核心文书齐全度（入院记录、首次病程、术前评估/手术记录/麻醉与复苏/术后首程如适用、日常与上级查房、出院记录）、重要独立有创诊疗操作（如支气管镜、神经阻滞、穿刺引流、ERCP/ENBD、介入等）与病理记录完整性，以及关键体征/既往史/过敏史/院前与院内用药出院交接对账完整性。注：全麻术中常规监测置管（如动脉测压、深静脉置管）若已在麻醉记录中交代，不强制要求单列独立操作单；但独立实施的有创诊疗操作必须有独立操作及操后观察记录。
   - `qc2_chronology_anti_leak`（0-25）：严格因果时序与零预知剧透（早期文书绝对不得提前写出尚未回报的检验/培养/病理结果或未发生的手术经过），跨文书日期/天序（如手术当日不可写成术后第1天）、启停用药日、拔管日、入出院诊断与数值前后零冲突。区分合法院前明确诊断的择期收治/续治与逃避院内推进的空洞病历：只要可核查时间链条清晰、住院推进与围术期/随访记录真实自洽，不因初诊依据来自院前转诊而扣分；仅当病案回避关键时间节点或将本应住院完成的监测推进空洞化时才相应扣分。
   - `qc3_evidence_chain`（0-25）：症状-体征-检查-诊断确立/修正/排除演进链条是否严密真实，检查模态能力是否与结论相容，第0天疑似病例是否诚实使用工作诊断而非提前泄露延迟菌株/病理亚型。按临床需要评价复查、病情观察与出院交接是否充分，不以新增检查数量或诊断变化幅度奖励病案。
   - `qc4_treatment_safety`（0-25）：临床诊疗方案与安全红线（围术期抗栓安全间隔、抗菌药物启用时机与闭环、药物剂量可执行性与疗程不过期且不虚报未满疗程、院前慢病药交接闭环、分期分级与数值一致、查房与日常病程是否体现有效临床决策增量）。{timeline_rule}

【三项客观布尔红线与归档等级】
- `has_critical_omission`（bool）：存在重大缺项或糊弄性空洞（如提及有创操作却缺操作/术后记录、出院医嘱缺可执行剂量或漏交接关键慢病药、或连续病程空洞漏掉核心监测闭环）。
- `has_temporal_leak_or_conflict`（bool）：存在明确时序倒置或跨文书矛盾（如早于回报日写出结果/病原、启药/停药/拔管日期前后打架、入院诊断前后漂移、或检验数值/疗程天数前后自相矛盾）。
- `has_severe_safety_flaw`（bool）：存在严重临床安全硬伤（如椎管内麻醉抗栓安全窗严重违反、未清菌血症带口服药草率出院、静脉输注带药出院、过期出院疗程或禁忌用药）。
- `archive_grade`：仅能填 `"甲级"`、`"乙级"` 或 `"丙级"`。
- `ranks`：字典 `{json.dumps({l: 1 for l in letters})}` 风格，严格符合总分大小的标准竞赛名次（同分同名次，无分差不得强排先后）；`ranking` 为按名次从前到后排列的全排列列表。

【输出格式要求】
请严格按顺序对本批每一个患者组输出 1 行合法 JSON（JSON Lines 格式，可放在单个代码块内），不要遗漏任何患者组，字段名必须完全一致：
{sample_json}

现在开始评审以下同患者{arm_cn}对照病案组："""


QUAD_RUBRIC_BODY = build_rubric_body(ARMS_4, False)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_text(path, errors="strict"):
    with open(path, encoding="utf-8", errors=errors) as f:
        return f.read()


def _write_text(path, text):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _read_json(path):
    return json.loads(_read_text(path))


def _write_json(path, obj):
    _write_text(path, json.dumps(obj, ensure_ascii=False, indent=2))


def _read_jsonl(path):
    return [json.loads(line) for line in _read_text(path).splitlines() if line.strip()]


def _san_text(txt):
    out = str(txt)
    for bad in ("\u00b7", "\u8131\u76f2", "\u8ba4\u8bc6\u8bba"):
        out = out.replace(bad, "-")
    return out


def _parse_arms_list(arms_str):
    raw = [x.strip() for x in (arms_str or "").split(",") if x.strip()]
    if not raw:
        return list(ARMS_4)
    arms = list(dict.fromkeys(raw))
    if not (2 <= len(arms) <= 6):
        raise ValueError(f"INVALID_ARMS_COUNT:{len(arms)}:{arms}")
    bad = [a for a in arms if a not in ALL_ARMS]
    if bad:
        raise ValueError(f"UNKNOWN_ARMS:{bad}")
    return arms


def _build_contrasts(arms):
    arm_set = set(arms)
    pairs = [(a, b) for a, b in CONTRASTS_6 if a in arm_set and b in arm_set]
    seen = {frozenset(p) for p in pairs}
    for i in range(len(arms)):
        for j in range(i + 1, len(arms)):
            if frozenset((arms[i], arms[j])) not in seen:
                pairs.append((arms[i], arms[j]))
                seen.add(frozenset((arms[i], arms[j])))
    return tuple(pairs)


def fisher_yates_arm_perm(seed, p_idx, arms=ARMS_4):
    """Independent Fisher-Yates permutation of arms mapped symmetrically to CAND_LETTERS[:len(arms)]."""
    perm, prng = list(arms), random.Random(int(seed) + int(p_idx))
    for i in range(len(perm) - 1, 0, -1):
        j = prng.randint(0, i)
        perm[i], perm[j] = perm[j], perm[i]
    return {letter: arm for letter, arm in zip(CAND_LETTERS[:len(perm)], perm)}


def _exact_sign_test_p(wins_a, wins_b):
    n = int(wins_a) + int(wins_b)
    if n <= 0:
        return 1.0
    k = min(int(wins_a), int(wins_b))
    return min(1.0, round(2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n), 6))


def _mean_sd(vals):
    if not vals:
        return 0.0, 0.0
    mu = sum(vals) / len(vals)
    if len(vals) < 2:
        return round(mu, 2), 0.0
    return round(mu, 2), round(math.sqrt(sum((x - mu) ** 2 for x in vals) / (len(vals) - 1)), 2)


def _doc_label(doc):
    dt_v, role, cn = str(doc.get("doc_type") or "").lower(), str(doc.get("role") or "").upper(), str(doc.get("doc_type_cn") or "")
    if role == "HR" or dt_v == "hospital_record" or cn == "入院记录":
        return "入院记录"
    if role == "DS" or dt_v == "discharge_summary" or cn == "出院记录":
        return "出院记录"
    return {
        "FP": "首次病程记录", "SUP": "上级医师查房记录", "PRE": "术前小结", "OP": "手术记录",
        "ANES": "麻醉与术后复苏记录", "POST": "术后首次病程记录", "DAILY": "日常病程记录",
    }.get(role, cn or "日常病程记录")


def _parse_base_date(adm):
    meta_d = (adm.get("meta") or {}).get("admit_date") or ""
    for txt in [meta_d] + [(d.get("text") or "")[:600] for d in (adm.get("docs") or [])[:2]]:
        for m in _ABS_DATE_RE.finditer(txt):
            try:
                return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            except ValueError:
                continue
    return None


def _clean_doc_text(raw_text, doc_label, base_date):
    raw = _MD_BOLD_RE.sub(lambda m: m.group(1) if m.group(1) is not None else m.group(2), (raw_text or "").replace("\r\n", "\n").replace("\u00b7", "-"))
    raw = raw.replace("**", "").replace("__", "")

    def _rel_date_repl(m):
        if base_date is None:
            return "[日期已隐去]"
        try:
            delta = (dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))) - base_date).days
            if -30 <= delta <= 90:
                return f"[入院第+{delta}天]" if delta >= 0 else f"[入院前{abs(delta)}天]"
        except ValueError:
            pass
        return "[既往日期]"

    def _rel_bare_date_repl(m):
        if base_date is None:
            return m.group(0)
        try:
            mo, dy = int(m.group(1)), int(m.group(2))
        except ValueError:
            return m.group(0)
        for yr in (base_date.year - 1, base_date.year, base_date.year + 1):
            try:
                delta = (dt.date(yr, mo, dy) - base_date).days
            except ValueError:
                continue
            if -30 <= delta <= 90:
                return f"[入院第+{delta}天]" if delta >= 0 else f"[入院前{abs(delta)}天]"
        return m.group(0)

    cleaned = []
    for ln in raw.splitlines():
        ln = _DEID_TOKEN_RE.sub("", _MD_BULLET_RE.sub("", _MD_HEADING_RE.sub("", ln.strip())))
        ln = _BARE_DASH_DATE_RE.sub(_rel_bare_date_repl, _BARE_CN_DATE_RE.sub(_rel_bare_date_repl, _ABS_DATE_RE.sub(_rel_date_repl, ln)))
        ln = re.sub(r"^[\s　]+", "", re.sub(r"[ \t]{2,}", " ", ln).strip())
        if not ln or _SEP_LINE_RE.match(ln):
            continue
        if not cleaned and (_BARE_TITLE_LINE_RE.match(ln) or (_BARE_DS_LINE_RE.match(ln) and doc_label == "出院记录")):
            continue
        cleaned.append(ln)
    return "\n".join(cleaned)


def render_blind_stay_v14(adm, cand_letter):
    """Render an admission into a uniform surface-neutral date-masked plain-text candidate block."""
    last_known_day, order_pairs = -1, []
    for orig_idx, d in enumerate(adm.get("docs") or []):
        raw_dy = d.get("day_offset")
        if raw_dy is not None:
            last_known_day = sort_dy = int(raw_dy)
        else:
            sort_dy = max(0, last_known_day)
        order_pairs.append((sort_dy, orig_idx, d))
    order_pairs.sort(key=lambda x: (x[0], int(x[2].get("k") if x[2].get("k") is not None else x[1])))

    base_date = _parse_base_date(adm)
    lines = ["=" * 68, f"候选病案 {cand_letter}（共 {len(order_pairs)} 篇文书）", "=" * 68]
    for idx, (_, _, d) in enumerate(order_pairs):
        raw_dy, raw_hm, label = d.get("day_offset"), str(d.get("time") or "").strip(), _doc_label(d)
        day_lbl = f"住院第 {int(raw_dy)} 天" if raw_dy is not None else "住院日：未标注"
        if re.match(r"^[012]\d:[0-5]\d$", raw_hm):
            day_lbl = f"{day_lbl} {raw_hm}"
        lines.append(f"--- 文书 {idx + 1}（{day_lbl} | {label}）---")
        body = _clean_doc_text(d.get("text") or "", label, base_date)
        if body:
            lines.append(body)
    return f"--- 候选病案 {cand_letter} ---\n" + "\n\n".join(lines).strip() + "\n"


def audit_blind_texts_v14(texts_map):
    """Strict air-gap and hygiene check over all blind texts and prompted batches."""
    leaks, cal_date_re = [], re.compile(r"20\d{2}-\d{2}-\d{2}")
    for fname, txt in (texts_map or {}).items():
        if any(b in txt for b in ("\u00b7", "\u8131\u76f2", "\u8ba4\u8bc6\u8bba")):
            leaks.append((fname, "FORBIDDEN_HYGIENE_CHAR_OR_TERM"))
        m = cal_date_re.search(txt)
        if m:
            leaks.append((fname, f"CALENDAR_DATE_LEAK:{m.group(0)}"))
        for tok in FORBIDDEN_BLIND_TOKENS:
            if tok in txt:
                leaks.append((fname, f"FORBIDDEN_TOKEN:{tok}"))
    if leaks:
        raise RuntimeError(f"BLIND_AIRGAP_OR_HYGIENE_LEAK_DETECTED: {leaks[:10]}")


def _render_exam_timeline_block(script):
    exams = (script or {}).get("exams") or []
    surg = ((script or {}).get("treatments") or {}).get("surgery")
    if not exams and not isinstance(surg, dict):
        return ""
    sorted_exams = sorted(
        exams,
        key=lambda e: (
            int(e.get("order_day") or 0),
            str(e.get("order_hm") or "00:00"),
            int(e.get("result_day") or 0),
            str(e.get("result_hm") or "23:59"),
            str(e.get("id") or ""),
        ),
    )
    header = "【参考检查与手术关键相对时间表（仅用于核查事件时序与结果引用是否过早；候选内部一致性另行评分）】"
    lines = [header]
    for e in sorted_exams:
        eid = _san_text(str(e.get("id") or "")).strip()
        raw_name = str(e.get("name") or e.get("exam_name") or "未命名检查").strip()
        clean_name = _ABS_DATE_RE.sub("[日期已隐去]", _san_text(raw_name).replace("**", "").replace("__", "")).strip()
        lbl = f"[{eid}] {clean_name}" if eid else clean_name
        od = int(e.get("order_day") or 0)
        ohm = _san_text(str(e.get("order_hm") or "00:00").strip()).replace("**", "").replace("__", "")
        rd = int(e.get("result_day") or 0)
        rhm = _san_text(str(e.get("result_hm") or "23:59").strip()).replace("**", "").replace("__", "")
        tail = "出院时尚未回报（待回报）" if e.get("pending_at_discharge") else f"第+{rd}天 {rhm} 回报"
        lines.append(f"- {lbl}：第+{od}天 {ohm} 开具 -> {tail}")
    if isinstance(surg, dict) and surg.get("do_day") is not None:
        sd = int(surg["do_day"])
        pd = surg.get("plan_decide_day")
        phm = _san_text(str(surg.get("plan_decide_hm") or "00:00")).strip()
        op_s = _san_text(str(surg.get("op_start_hm") or "")).strip()
        op_e = _san_text(str(surg.get("op_end_hm") or "")).strip()
        snm = _ABS_DATE_RE.sub("[日期已隐去]", _san_text(str(surg.get("name") or "手术"))).strip()
        if pd is not None:
            lines.append(f"- [手术排程] {snm}：第+{int(pd)}天 {phm} 决策拟行")
        lines.append(f"- [手术实施] {snm}：第+{sd}天 {op_s}-{op_e} 实施")
    return _san_text("\n".join(lines))


def _render_macro_profile_block(q):
    prof = q.get("macro_profile") or {}
    dept = _san_text(str(prof.get("dept") or "")).strip()
    sex = _san_text(str(prof.get("sex") or "")).strip()
    age_txt = _san_text(str(prof.get("age_text") or "")).strip()
    los = prof.get("los")
    dx_txt = _san_text(str(q.get("primary_dx_raw") or prof.get("primary_dx_raw") or "")).strip()
    surg_lbl = "择期手术" if q.get("surgical") else "非手术住院"
    parts = [p for p in (
        f"科室：{dept}" if dept else "",
        f"性别：{sex}" if sex else "",
        f"年龄：{age_txt}" if age_txt else "",
        f"住院天数：{los}天" if los is not None else "",
        f"诊疗类别：{surg_lbl}",
        f"初步方向：{dx_txt}" if dx_txt else "",
    ) if p]
    return "【患者宏观画像】" + "；".join(parts) if parts else ""


def _pick_n_for_track(track_key, track_dir, n_per_track, use_all_candidates=False, arms=ARMS_4, include_exam_timeline=False):
    cand_name = "all_candidates.jsonl" if use_all_candidates else "delivered_subset.jsonl"
    profs_path = os.path.join(track_dir, "sampled_profiles.jsonl")
    raw_profs = _read_jsonl(profs_path) if os.path.exists(profs_path) else []
    prof_by_idx = {int(p.get("idx", i)): p for i, p in enumerate(raw_profs)}
    idx_to_prof_id = {
        int(p.get("idx", i)): str(p.get("profile_id") or p.get("admission_id") or f"{track_key}:idx_{int(p.get('idx', i))}")
        for i, p in enumerate(raw_profs)
    }

    by_arm = {}
    for arm in arms:
        p = os.path.join(track_dir, arm, cand_name)
        if not os.path.exists(p):
            raise RuntimeError(f"MISSING_ARM_CANDIDATES:{p}")
        arm_map = {}
        for r in _read_jsonl(p):
            meta_r = r.get("meta") or {}
            pidx_r = int(meta_r["pair_idx"])
            rep_r = int(meta_r.get("rep", 0))
            prof_id_r = str(meta_r.get("profile_id") or idx_to_prof_id.get(pidx_r) or f"{track_key}:idx_{pidx_r}")
            unit_k = (prof_id_r, rep_r)
            if unit_k in arm_map:
                raise RuntimeError(f"DUPLICATE_UNIT_KEY:{track_key}:{arm}:{unit_k}")
            arm_map[unit_k] = r
        by_arm[arm] = arm_map

    common = sorted(set.intersection(*(set(by_arm[a].keys()) for a in arms)))
    eff_n = len(common) if int(n_per_track) <= 0 else int(n_per_track)
    if len(common) < eff_n or eff_n <= 0:
        raise RuntimeError(f"Track {track_key} has only {len(common)} < {eff_n} {len(arms)}-arm clean pairs in {track_dir}")
    script_by_idx = {}
    if include_exam_timeline:
        scripts_path = os.path.join(track_dir, "scripts_and_schedules_pre_writer.jsonl")
        if os.path.exists(scripts_path):
            script_by_idx = {int(row["pair_idx"]): row.get("script") for row in _read_jsonl(scripts_path) if "pair_idx" in row}

    ref_arm = "cond_M_medcourse" if "cond_M_medcourse" in arms else arms[0]
    surg_keys = [uk for uk in common if (by_arm[ref_arm][uk].get("meta") or {}).get("surgical")]
    med_keys = [uk for uk in common if uk not in surg_keys]
    picked = med_keys[: eff_n // 2] + surg_keys[: eff_n - len(med_keys[: eff_n // 2])]
    for uk in common:
        if len(picked) >= eff_n:
            break
        if uk not in picked:
            picked.append(uk)

    track_stats = {
        "track_key": track_key,
        "n_sampled_profiles": len(raw_profs) if raw_profs else len(common),
        "n_paired_common": len(common),
        "n_picked": len(picked[:eff_n]),
        "n_per_arm": {a: len(by_arm[a]) for a in arms},
    }

    quads = []
    for prof_id_r, rep_r in picked[:eff_n]:
        adm_ref = by_arm[ref_arm][(prof_id_r, rep_r)]
        rmeta = adm_ref.get("meta") or {}
        pidx = int(rmeta.get("pair_idx") or 0)
        prof_rec = prof_by_idx.get(pidx) or {}
        sig = (
            f"pat:{prof_rec.get('sex','')}|{prof_rec.get('age_text','')}|{prof_rec.get('primary_dx_raw','')}|{prof_rec.get('los','')}|{bool(prof_rec.get('surgical'))}"
            if prof_rec else f"{track_key}:{prof_id_r}"
        )
        q_item = {
            "track_key": track_key, "profile_id": prof_id_r, "rep": int(rep_r), "source_pair_idx": pidx,
            "profile_signature": sig,
            "macro_profile": {
                "dept": prof_rec.get("dept") or rmeta.get("dept") or "",
                "sex": prof_rec.get("sex") or rmeta.get("sex") or "",
                "age_text": prof_rec.get("age_text") or (f"{int(rmeta['age'])}岁" if rmeta.get("age") is not None else ""),
                "los": prof_rec.get("los"),
                "primary_dx_raw": prof_rec.get("primary_dx_raw") or rmeta.get("primary_dx_raw") or "",
            },
            "matched_kb_pathway": rmeta.get("matched_kb_pathway") or prof_rec.get("matched_kb_pathway"),
            "stratum": str(rmeta.get("stratum") or ("elective_surgery" if rmeta.get("surgical") else "internal_med")),
            "primary_dx_raw": str(rmeta.get("primary_dx_raw") or ""), "surgical": bool(rmeta.get("surgical")),
            "docs_by_arm": {a: by_arm[a][(prof_id_r, rep_r)] for a in arms},
        }
        if include_exam_timeline:
            q_item["script"] = script_by_idx.get(pidx)
        quads.append(q_item)
    return quads, track_stats


def _ensure_outside_dir(path_to_check, blind_dir, label):
    abs_p, abs_b = os.path.abspath(path_to_check), os.path.abspath(blind_dir)
    try:
        inside = (os.path.commonpath([abs_p, abs_b]) == abs_b)
    except ValueError:
        inside = False
    if inside:
        raise RuntimeError(f"REFUSE_{label}_INSIDE_BLIND_DIR:{abs_p}")


def cmd_build(args):
    track_dirs = [d.strip() for d in args.track_dirs.split(",") if d.strip()]
    track_keys = [k.strip() for k in args.track_keys.split(",") if k.strip()]
    if len(track_dirs) != len(track_keys) or not track_dirs:
        raise ValueError("--track-dirs and --track-keys must have identical non-empty lengths")

    active_arms = _parse_arms_list(getattr(args, "arms", ""))
    eval_track = str(getattr(args, "eval_track", "auto") or "auto")
    cand_letters = CAND_LETTERS[:len(active_arms)]
    arm_cn = _ARM_CN_MAP[len(active_arms)]
    include_timeline = bool(getattr(args, "include_exam_timeline", False))
    rubric_body = build_rubric_body(active_arms, include_exam_timeline=include_timeline, eval_track=eval_track)

    out_dir = os.path.abspath(args.out_dir)
    if os.path.exists(os.path.join(out_dir, "sealed_do_not_send_to_ai")):
        raise RuntimeError(f"REFUSE_SEALED_DIR_IN_BLIND_WORKSPACE:{out_dir}")
    _ensure_outside_dir(args.sealed_key_out, out_dir, "SEALED_KEY")

    use_all = bool(getattr(args, "use_all_candidates", False))
    all_quads, track_denominators = [], []
    for tk, td in zip(track_keys, track_dirs):
        qs, ts = _pick_n_for_track(
            tk, os.path.abspath(td), int(args.n_per_track),
            use_all_candidates=use_all, arms=active_arms, include_exam_timeline=include_timeline,
        )
        all_quads.extend(qs)
        track_denominators.append(ts)
    batches_dir, prompted_dir = os.path.join(out_dir, "batches"), os.path.join(out_dir, "prompted_batches")
    os.makedirs(batches_dir, exist_ok=True); os.makedirs(prompted_dir, exist_ok=True)

    patient_blocks, key_patients, texts_audit = [], [], {}
    for p_idx, q in enumerate(all_quads):
        patient_id = f"PATIENT_{p_idx + 1:02d}"
        letter_to_arm = fisher_yates_arm_perm(args.seed, p_idx, arms=active_arms)
        cand_sections, arm_meta = [], {}
        for ltr in cand_letters:
            arm = letter_to_arm[ltr]
            adm = q["docs_by_arm"][arm]
            blk = render_blind_stay_v14(adm, ltr)
            cand_sections.append(blk)
            arm_meta[ltr] = {"arm": arm, "orig_admission_id": str(adm.get("admission_id") or ""), "n_docs": len(adm.get("docs") or []), "rendered_chars": len(blk)}
        header_blk = "=" * 68 + f"\n【同患者{arm_cn}对照病案组】患者组编号：{patient_id}\n" + "=" * 68
        macro_blk = _render_macro_profile_block(q)
        timeline_blk = _render_exam_timeline_block(q.get("script")) if include_timeline else ""
        mid_parts = [x for x in (macro_blk, timeline_blk) if x]
        mid_blk = ("\n\n" + "\n\n".join(mid_parts) + "\n\n") if mid_parts else "\n\n"
        p_txt = header_blk + mid_blk + "\n".join(cand_sections)
        texts_audit[patient_id] = p_txt
        patient_blocks.append((patient_id, p_txt))
        key_patients.append({
            "patient_id": patient_id, "track_key": q["track_key"],
            "profile_id": q["profile_id"], "rep": int(q["rep"]), "source_pair_idx": q["source_pair_idx"],
            "profile_signature": q["profile_signature"], "matched_kb_pathway": q.get("matched_kb_pathway"),
            "stratum": q["stratum"], "primary_dx_raw": q["primary_dx_raw"], "surgical": q["surgical"],
            "letter_to_arm": letter_to_arm, "arm_to_letter": {a: l for l, a in letter_to_arm.items()}, "candidates": arm_meta,
        })
    audit_blind_texts_v14(texts_audit)

    ppb, batch_files, pre_sha_records = max(1, int(args.patients_per_batch)), [], {}
    for b_idx, start_i in enumerate(range(0, len(patient_blocks), ppb)):
        sub = patient_blocks[start_i : start_i + ppb]
        bname, pname = f"BATCH_{b_idx + 1:02d}.txt", f"PROMPT_BATCH_{b_idx + 1:02d}.txt"
        bpath, ppath = os.path.join(batches_dir, bname), os.path.join(prompted_dir, pname)
        btxt = "\n".join(x[1].rstrip() for x in sub) + "\n"
        ptxt = rubric_body.rstrip() + "\n\n" + btxt
        audit_blind_texts_v14({pname: ptxt})
        _write_text(bpath, btxt); _write_text(ppath, ptxt)
        psha = _sha256_file(ppath)
        pre_sha_records[pname] = psha
        batch_files.append({"file": bname, "prompted_file": pname, "patient_ids": [x[0] for x in sub], "sha256": _sha256_file(bpath), "prompted_sha256": psha})

    all_path = os.path.join(out_dir, "ALL_QUAD_PATIENTS.txt")
    all_txt = "\n".join(x[1].rstrip() for x in patient_blocks) + "\n"
    audit_blind_texts_v14({"ALL_QUAD_PATIENTS.txt": all_txt})
    _write_text(all_path, all_txt)
    rules_fname = f"评分规则与{arm_cn}并排质控提示词.md"
    rules_txt = _san_text(
        f"# 同患者{arm_cn}并排医院病案质控盲评规则与提示词（考卷 B）\n\n"
        f"1. 同组内 `候选病案 {'/'.join(cand_letters)}` 采用独立 Fisher-Yates 对称随机映射。\n"
        "2. 严格中立四维客观评分（每维 `0-25`，总分 `0-100`）、三项客观红线布尔判定、归档等级与全排列排序。\n\n"
        f"````text\n{rubric_body}\n````\n"
    )
    audit_blind_texts_v14({rules_fname: rules_txt})
    _write_text(os.path.join(out_dir, rules_fname), rules_txt)

    blind_track_denominators = [{k: v for k, v in td.items() if k != "n_per_arm"} for td in track_denominators]
    manifest_str = json.dumps({
        "created_unix": int(time.time()), "eval_track": eval_track, "n_arms": len(active_arms), "cand_letters": list(cand_letters),
        "include_exam_timeline": include_timeline,
        "total_patients": len(patient_blocks),
        "total_stays": len(patient_blocks) * len(active_arms), "patients_per_batch": ppb,
        "track_denominators": blind_track_denominators,
        "patient_id_range": [patient_blocks[0][0], patient_blocks[-1][0]], "batches": batch_files,
        "all_patients_file": {"file": "ALL_QUAD_PATIENTS.txt", "sha256": _sha256_file(all_path)},
    }, ensure_ascii=False, indent=2)
    audit_blind_texts_v14({"BLIND_QUAD_MANIFEST.json": manifest_str})
    _write_text(os.path.join(out_dir, "BLIND_QUAD_MANIFEST.json"), manifest_str)

    for root, _, fnames in os.walk(out_dir):
        for fn in fnames:
            if "key" in fn.lower() or "sealed" in fn.lower():
                raise RuntimeError(f"KEY_OR_SEALED_FILE_IN_BLIND_DIR:{os.path.join(root, fn)}")

    key_out_abs = os.path.abspath(args.sealed_key_out)
    _write_json(key_out_abs, {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(), "seed": int(args.seed),
        "eval_track": eval_track, "n_patients": len(key_patients), "arms": list(active_arms), "include_exam_timeline": include_timeline,
        "track_keys": track_keys, "track_denominators": track_denominators, "patients": key_patients,
    })
    key_sha = _sha256_file(key_out_abs)
    _write_text(key_out_abs + ".sha256", f"{key_sha}  {os.path.basename(key_out_abs)}\n")

    if args.pre_sha_out:
        _write_json(os.path.abspath(args.pre_sha_out), {
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(), "blind_dir": out_dir, "prompted_batches": pre_sha_records,
        })
    print("V14_QUAD_BUILD_OK", json.dumps({"n_arms": len(active_arms), "total_patients": len(patient_blocks), "total_stays": len(patient_blocks) * len(active_arms), "n_batches": len(batch_files), "sealed_key_sha256": key_sha}, ensure_ascii=False))


def _repair_chat_ui_markdown_links(raw_text):
    fixed_lines = []
    for cur in (raw_text or "").splitlines():
        while True:
            m = re.search(r"\[(https?://[^\n]+?)\]\((https?://)", cur)
            if not m:
                break
            s_start, mid_sep = m.start(), cur.find("](", m.start())
            if mid_sep < 0:
                break
            s_clean, rest, replaced = re.sub(r"\\([\[\]()])", r"\1", cur[s_start + 1 : mid_sep]), cur[mid_sep + 2 :], False
            for idx_c in range(len(rest)):
                if rest[idx_c] == ")" and rest[:idx_c] == s_clean:
                    cur, replaced = cur[:s_start] + s_clean + rest[idx_c + 1 :], True
                    break
            if not replaced:
                break
        fixed_lines.append(cur)
    return "\n".join(fixed_lines)


def _extract_quad_json_records(raw_text):
    cleaned, dec, objs, i, n = _repair_chat_ui_markdown_links(raw_text), json.JSONDecoder(), [], 0, 0
    n = len(cleaned)
    while i < n:
        if cleaned[i] == "{":
            try:
                obj, end_idx = dec.raw_decode(cleaned, i)
                if isinstance(obj, dict) and ("patient_id" in obj) and ("arms" in obj):
                    objs.append(obj)
                i = end_idx
                continue
            except json.JSONDecodeError:
                pass
        i += 1
    return objs


def _validate_quad_records(text, expected_pids, cand_letters=CAND_LETTERS):
    cand_letters = tuple(cand_letters)
    recs_by_pid = {}
    for obj in _extract_quad_json_records(text):
        pid = str(obj.get("patient_id") or "").strip().upper()
        if pid not in expected_pids:
            continue
        arms = obj.get("arms")
        if not isinstance(arms, dict) or set(arms.keys()) != set(cand_letters):
            raise ValueError(f"BAD_ARMS_KEYS:{pid}")
        norm_arms = {}
        for ltr in cand_letters:
            ar = arms[ltr]
            if not isinstance(ar, dict):
                raise ValueError(f"BAD_ARM_OBJ:{pid}:{ltr}")
            dims = {d: int(round(float(ar[d]))) for d in QC_DIM_COLS}
            for d, v in dims.items():
                if not (0 <= v <= 25):
                    raise ValueError(f"QC_DIM_OUT_OF_RANGE:{pid}:{ltr}:{d}={v}")
            tot = int(round(float(ar.get("total_score", sum(dims.values())))))
            if tot != sum(dims.values()):
                raise ValueError(f"TOTAL_SUM_MISMATCH:{pid}:{ltr}:{tot}!={sum(dims.values())}")
            grade = str(ar.get("archive_grade") or "").strip()
            if grade not in ARCHIVE_GRADES:
                raise ValueError(f"BAD_ARCHIVE_GRADE:{pid}:{ltr}:{grade}")
            norm_arms[ltr] = {
                **dims, "total_score": tot, **{rc: bool(ar.get(rc)) for rc in REDLINE_COLS},
                "archive_grade": grade, "key_evidence": str(ar.get("key_evidence") or "").strip(),
            }

        expected_ranks = {
            ltr: 1 + sum(1 for o in cand_letters if norm_arms[o]["total_score"] > norm_arms[ltr]["total_score"])
            for ltr in cand_letters
        }
        raw_ranks = obj.get("ranks")
        raw_ranking = obj.get("ranking")
        if raw_ranks is not None:
            if not isinstance(raw_ranks, dict) or set(str(k).strip().upper() for k in raw_ranks.keys()) != set(cand_letters):
                raise ValueError(f"BAD_RANKS_KEYS:{pid}:{raw_ranks}")
            norm_ranks = {}
            for k_r, v_r in raw_ranks.items():
                kl = str(k_r).strip().upper()
                if isinstance(v_r, bool) or not isinstance(v_r, int):
                    raise ValueError(f"BAD_RANK_INT:{pid}:{kl}={v_r}")
                norm_ranks[kl] = v_r
            if norm_ranks != expected_ranks:
                raise ValueError(f"RANKS_SCORE_MISMATCH:{pid}:got={norm_ranks},expected={expected_ranks}")
            norm_ranking = (
                [str(x).strip().upper() for x in raw_ranking]
                if (isinstance(raw_ranking, list) and sorted(str(x).strip().upper() for x in raw_ranking) == sorted(cand_letters))
                else sorted(cand_letters, key=lambda l: (norm_ranks[l], l))
            )
        else:
            if not isinstance(raw_ranking, list) or sorted(str(x).strip().upper() for x in raw_ranking) != sorted(cand_letters):
                raise ValueError(f"BAD_RANKING:{pid}:{raw_ranking}")
            norm_ranking = [str(x).strip().upper() for x in raw_ranking]
            for i_rk in range(len(norm_ranking) - 1):
                if norm_arms[norm_ranking[i_rk]]["total_score"] < norm_arms[norm_ranking[i_rk + 1]]["total_score"]:
                    raise ValueError(f"RANKING_SCORE_MISMATCH:{pid}:{norm_ranking}")
            norm_ranks = expected_ranks

        recs_by_pid[pid] = {
            "patient_id": pid, "arms": norm_arms,
            "ranks": norm_ranks,
            "ranking": norm_ranking,
            "comparison_summary": str(obj.get("comparison_summary") or "").strip(),
        }
    missing = [pid for pid in expected_pids if pid not in recs_by_pid]
    if missing:
        raise ValueError(f"MISSING_PATIENT_RECORDS:{missing}")
    return recs_by_pid


def _discover_codex_exe(explicit=None):
    if explicit:
        p = os.path.abspath(explicit)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"codex binary not found: {p}")
        return p
    local_app = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
    cands = sorted(glob.glob(os.path.join(local_app, "OpenAI", "Codex", "bin", "*", "codex.exe")), key=os.path.getmtime, reverse=True)
    found = cands[0] if cands else (shutil.which("codex.exe") or shutil.which("codex"))
    if not found:
        raise FileNotFoundError("Could not locate codex.exe; pass --codex-bin explicitly.")
    return found


def _run_codex_batch(codex_bin, model, reasoning_effort, prompt_path, out_resp_path, expected_pids, timeout_s=900, max_retries=2, cand_letters=CAND_LETTERS):
    if os.path.isfile(out_resp_path):
        try:
            recs = _validate_quad_records(_read_text(out_resp_path, errors="replace"), expected_pids, cand_letters=cand_letters)
            print(f"[SKIP_VALID_QUAD] {os.path.basename(prompt_path)} ({len(recs)} patients)", flush=True)
            return {"batch": os.path.basename(prompt_path), "attempt": 0, "n_patients": len(recs), "out_path": out_resp_path, "cached": True}
        except Exception:
            pass
    prompt_bytes, last_err = _read_text(prompt_path).encode("utf-8"), None
    for attempt in range(int(max_retries) + 1):
        with tempfile.TemporaryDirectory(prefix="v14_blind_sandbox_") as sandbox_dir:
            cmd = [
                codex_bin, "exec", "-s", "read-only", "-C", sandbox_dir, "--ephemeral", "--skip-git-repo-check",
                "--ignore-user-config", "--enable", "respect_system_proxy", "--disable", "system_proxy_fallback",
                "--disable", "apps", "--disable", "remote_plugin", "--disable", "plugins", "--disable", "shell_snapshot",
                "-m", model, "-c", f'model_reasoning_effort="{reasoning_effort}"', "-o", out_resp_path, "-",
            ]
            try:
                proc = subprocess.run(cmd, input=prompt_bytes, cwd=sandbox_dir, capture_output=True, timeout=int(timeout_s))
            except subprocess.TimeoutExpired as exc:
                last_err = f"timeout:{exc}"
                continue
            stderr_txt = (proc.stderr or b"").decode("utf-8", errors="replace")
            stdout_txt = (proc.stdout or b"").decode("utf-8", errors="replace")
            if proc.returncode == 0 and os.path.exists(out_resp_path):
                try:
                    recs = _validate_quad_records(_read_text(out_resp_path, errors="replace"), expected_pids, cand_letters=cand_letters)
                    return {"batch": os.path.basename(prompt_path), "attempt": attempt, "n_patients": len(recs), "out_path": out_resp_path}
                except Exception as exc:  # noqa: BLE001
                    last_err = f"parse_error:{exc}"
            else:
                last_err = f"rc={proc.returncode},stderr={stderr_txt[:300]}"
                if any(k in (stderr_txt + "\n" + stdout_txt).lower() for k in QUOTA_KEYWORDS):
                    time.sleep(min(45, 15 * (attempt + 1)))
    raise RuntimeError(f"QUAD_JUDGE_BATCH_FAILED:{prompt_path}:{last_err}")


def cmd_judge(args):
    blind_dir = os.path.abspath(args.blind_dir)
    if os.path.exists(os.path.join(blind_dir, "sealed_do_not_send_to_ai")):
        raise RuntimeError(f"REFUSE_SEALED_KEY_IN_BLIND_DIR:{blind_dir}")
    manifest = _read_json(os.path.join(blind_dir, "BLIND_QUAD_MANIFEST.json"))
    cand_letters = tuple(manifest.get("cand_letters") or CAND_LETTERS[:int(manifest.get("n_arms") or 4)])
    codex_bin, out_dir = _discover_codex_exe(args.codex_bin or None), os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    jobs = [
        (os.path.join(blind_dir, "prompted_batches", b["prompted_file"]),
         os.path.join(out_dir, b["file"].replace(".txt", "_resp.txt")), list(b["patient_ids"]))
        for b in manifest["batches"]
    ]
    with ThreadPoolExecutor(max_workers=max(1, int(args.concurrency))) as ex:
        futs = [ex.submit(_run_codex_batch, codex_bin, args.model, args.reasoning_effort, pp, rp, ep, args.timeout, args.max_retries, cand_letters) for pp, rp, ep in jobs]
        results = [f.result() for f in as_completed(futs)]
    print("V14_QUAD_JUDGE_OK", json.dumps({"n_batches": len(results), "out_dir": out_dir}, ensure_ascii=False))


def _verify_key_and_integrity(args):
    key_abs = os.path.abspath(args.key)
    key_sha, sha_sidecar = _sha256_file(key_abs), key_abs + ".sha256"
    if not os.path.exists(sha_sidecar):
        raise RuntimeError(f"MISSING_SEALED_KEY_SHA256_FILE:{sha_sidecar}")
    expected_sha = _read_text(sha_sidecar).strip().split()[0]
    if key_sha != expected_sha:
        raise RuntimeError(f"SEALED_KEY_SHA256_MISMATCH:got={key_sha},expected={expected_sha}")

    if args.pre_sha:
        pre_obj = _read_json(os.path.abspath(args.pre_sha))
        prompt_map = pre_obj.get("prompted_batches") or {}
        bdir = os.path.abspath(args.blind_dir or pre_obj.get("blind_dir") or "")
        if not bdir or not os.path.isdir(os.path.join(bdir, "prompted_batches")):
            raise RuntimeError(f"MISSING_BLIND_DIR_FOR_PRE_SHA_CHECK:{bdir}")
        actual_files = sorted(fn for fn in os.listdir(os.path.join(bdir, "prompted_batches")) if fn.endswith(".txt"))
        if sorted(prompt_map.keys()) != actual_files:
            raise RuntimeError(f"PRE_SHA_BATCH_FILE_MISMATCH:expected={sorted(prompt_map.keys())},actual={actual_files}")
        for fn in actual_files:
            got_s = _sha256_file(os.path.join(bdir, "prompted_batches", fn))
            if got_s != prompt_map[fn]:
                raise RuntimeError(f"PRE_SHA_HASH_MISMATCH:{fn}:got={got_s},expected={prompt_map[fn]}")

    if args.locked_manifest:
        man_abs = os.path.abspath(args.locked_manifest)
        man_dir, man_obj = os.path.dirname(man_abs), _read_json(man_abs)
        files_spec = man_obj.get("files") or man_obj.get("locked_sha256") or man_obj
        pairs = list(files_spec.items()) if isinstance(files_spec, dict) else [(it["path"], it["sha256"]) for it in files_spec if isinstance(it, dict)]
        for fpath_raw, exp_sha in pairs:
            cand_p = fpath_raw if os.path.isabs(fpath_raw) else os.path.join(man_dir, fpath_raw)
            if not os.path.exists(cand_p):
                raise RuntimeError(f"LOCKED_MANIFEST_MISSING_FILE:{cand_p}")
            got_fsha = _sha256_file(cand_p)
            if got_fsha != str(exp_sha).strip():
                raise RuntimeError(f"LOCKED_MANIFEST_HASH_MISMATCH:{cand_p}:got={got_fsha},expected={exp_sha}")
    return key_sha


def _evaluate_quad_subset(name, patient_rows, arms=ARMS_4):
    n, arm_stats = len(patient_rows), {}
    for arm in arms:
        ranks = [r["arm_ranks"][arm] for r in patient_rows]
        mu_tot, sd_tot = _mean_sd([r["arm_scores"][arm]["total_score"] for r in patient_rows])
        mu_rk, sd_rk = _mean_sd(ranks)
        dim_stats = {d: dict(zip(("mean", "sd"), _mean_sd([r["arm_scores"][arm][d] for r in patient_rows]))) for d in QC_DIM_COLS}
        red_counts = {rc: sum(1 for r in patient_rows if r["arm_scores"][arm][rc]) for rc in REDLINE_COLS}
        grade_counts = collections.Counter(r["arm_scores"][arm]["archive_grade"] for r in patient_rows)
        top1_cnt = ranks.count(1)
        arm_stats[arm] = {
            "n": n, "top1_wins": top1_cnt, "top1_rate": round(top1_cnt / max(1, n), 4),
            "mean_rank": mu_rk, "sd_rank": sd_rk, "rank_counts": {str(k): ranks.count(k) for k in range(1, len(arms) + 1)},
            "total_mean": mu_tot, "total_sd": sd_tot, "dims": dim_stats, "redline_counts": red_counts,
            "redline_rates": {rc: round(cnt / max(1, n), 4) for rc, cnt in red_counts.items()},
            "archive_grades": {g: grade_counts.get(g, 0) for g in ARCHIVE_GRADES},
        }
    pairwise = []
    for arm_a, arm_b in _build_contrasts(arms):
        wa = sum(1 for r in patient_rows if r["arm_ranks"][arm_a] < r["arm_ranks"][arm_b])
        wb = sum(1 for r in patient_rows if r["arm_ranks"][arm_b] < r["arm_ranks"][arm_a])
        ties = n - wa - wb
        mu_d, sd_d = _mean_sd([r["arm_scores"][arm_a]["total_score"] - r["arm_scores"][arm_b]["total_score"] for r in patient_rows])
        pairwise.append({
            "arm_a": arm_a, "arm_b": arm_b, "wins_a": wa, "wins_b": wb, "ties": ties,
            "tie_rate": round(ties / max(1, n), 4),
            "mean_score_diff": mu_d, "sd_score_diff": sd_d, "sign_test_p": _exact_sign_test_p(wa, wb),
        })
    return {"subset": name, "n_patients": n, "arm_stats": arm_stats, "pairwise": pairwise}


def _format_quad_subset_md(sub_obj, title, arms=ARMS_4):
    n = sub_obj["n_patients"]
    lines = [
        f"## {title}（`K = {n}` 组患者，共 `{n * len(arms)}` 份病案）", "",
        "| Arm | Top-1 胜率 | Mean Rank | 总分均值±SD | `qc1完整性` | `qc2时序防漏` | `qc3证据链` | `qc4治疗安全` | Omission红线 | Temporal红线 | Safety红线 | 甲/乙/丙级 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for arm in arms:
        st = sub_obj["arm_stats"][arm]
        ds, rc, ag = st["dims"], st["redline_counts"], st["archive_grades"]
        lines.append(
            f"| `{arm}` | {st['top1_wins']}/{n} ({st['top1_rate']*100:.1f}%) | {st['mean_rank']:.2f} | "
            f"{st['total_mean']:.2f}±{st['total_sd']:.2f} | {ds['qc1_completeness']['mean']:.2f} | {ds['qc2_chronology_anti_leak']['mean']:.2f} | "
            f"{ds['qc3_evidence_chain']['mean']:.2f} | {ds['qc4_treatment_safety']['mean']:.2f} | "
            f"{rc['has_critical_omission']}/{n} | {rc['has_temporal_leak_or_conflict']}/{n} | {rc['has_severe_safety_flaw']}/{n} | "
            f"{ag['甲级']}/{ag['乙级']}/{ag['丙级']} |"
        )
    lines.extend(["", "| 正面交锋 (`arm_a vs arm_b`) | `arm_a` 胜 / `arm_b` 胜 / 平 | 总分均值差 | 精确双侧符号检验 `p` |", "|---|---:|---:|---:|"])
    for pw in sub_obj["pairwise"]:
        lines.append(f"| `{pw['arm_a']}` vs `{pw['arm_b']}` | {pw['wins_a']} / {pw['wins_b']} / {pw['ties']} | {pw['mean_score_diff']:+.2f}±{pw['sd_score_diff']:.2f} | {pw['sign_test_p']:.6f} |")
    lines.append("")
    return lines


def cmd_score(args):
    if os.path.exists(os.path.join(args.out_dir, "sealed_do_not_send_to_ai")):
        raise RuntimeError("REFUSE_SEALED_DIR_IN_SCORE_OUT_DIR")
    key_sha, key_obj = _verify_key_and_integrity(args), _read_json(args.key)
    active_arms = tuple(key_obj.get("arms") or ARMS_4)
    cand_letters = CAND_LETTERS[:len(active_arms)]
    arm_cn = _ARM_CN_MAP.get(len(active_arms), f"{len(active_arms)}臂")
    key_patients = {p["patient_id"]: p for p in key_obj["patients"]}
    expected_pids = sorted(key_patients.keys())
    parsed_by_pid = _validate_quad_records("\n".join(_read_text(p) for p in args.inputs), expected_pids, cand_letters=cand_letters)

    unsealed_rows, by_track_sig = [], collections.defaultdict(dict)
    seen_unit_keys = set()
    for pid in expected_pids:
        km, rec = key_patients[pid], parsed_by_pid[pid]
        ltr_to_arm = km["letter_to_arm"]
        prof_id = str(km.get("profile_id") or f"{km['track_key']}:idx_{km['source_pair_idx']}")
        rep_i = int(km.get("rep", 0))
        u_key = (km["track_key"], prof_id, rep_i)
        if u_key in seen_unit_keys:
            raise RuntimeError(f"DUPLICATE_SCORE_UNIT_KEY:{u_key}")
        seen_unit_keys.add(u_key)
        arm_ranks = {ltr_to_arm[ltr]: int(rec["ranks"][ltr]) for ltr in cand_letters}
        row = {
            "patient_id": pid, "track_key": km["track_key"], "profile_id": prof_id, "rep": rep_i,
            "source_pair_idx": int(km["source_pair_idx"]),
            "profile_signature": km["profile_signature"], "matched_kb_pathway": km.get("matched_kb_pathway"),
            "stratum": km["stratum"], "primary_dx_raw": km["primary_dx_raw"], "surgical": bool(km["surgical"]),
            "arm_scores": {arm: {**rec["arms"][ltr], "blind_letter": ltr} for ltr, arm in ltr_to_arm.items()},
            "arm_ranks": arm_ranks,
            "ranking_arms": [ltr_to_arm[l] for l in rec["ranking"]],
            "comparison_summary": rec["comparison_summary"],
        }
        unsealed_rows.append(row)
        sig_k = km["profile_signature"]
        if sig_k not in by_track_sig[km["track_key"]]:
            by_track_sig[km["track_key"]][sig_k] = row

    present_tracks = list(dict.fromkeys(r["track_key"] for r in unsealed_rows))
    tkeys = [x.strip() for x in (args.track_keys or "").split(",") if x.strip()] or list(key_obj.get("track_keys") or present_tracks)
    tlabels = {tk: tk for tk in tkeys}
    if args.track_labels:
        for tk, lb in zip(tkeys, [x.strip() for x in args.track_labels.split("|") if x.strip()]):
            tlabels[tk] = lb

    pooled_key = f"pooled_k{len(unsealed_rows)}"
    subgroups = {pooled_key: _evaluate_quad_subset(pooled_key, unsealed_rows, arms=active_arms)}
    for tk in tkeys:
        tk_rows = [r for r in unsealed_rows if r["track_key"] == tk]
        subgroups[f"{tk}_k{len(tk_rows)}"] = _evaluate_quad_subset(f"{tk}_k{len(tk_rows)}", tk_rows, arms=active_arms)

    # Cluster multi-rep rows by (track_key, profile_id) so reps>1 never inflate independent N
    clusters = collections.defaultdict(list)
    for r in unsealed_rows:
        clusters[(r["track_key"], r["profile_id"])].append(r)
    has_multi_rep = any(len(v) > 1 for v in clusters.values())
    clustered_sub = None
    if has_multi_rep:
        clustered_rows = []
        for (tk_c, pid_c), cl_rows in sorted(clusters.items()):
            cl_scores = {}
            for a in active_arms:
                d_avg = {d: sum(x["arm_scores"][a][d] for x in cl_rows) / len(cl_rows) for d in QC_DIM_COLS}
                tot_avg = sum(x["arm_scores"][a]["total_score"] for x in cl_rows) / len(cl_rows)
                cl_scores[a] = {
                    **d_avg, "total_score": round(tot_avg, 2),
                    **{rc: any(x["arm_scores"][a][rc] for x in cl_rows) for rc in REDLINE_COLS},
                    "archive_grade": cl_rows[0]["arm_scores"][a]["archive_grade"],
                }
            cl_ranks = {a: 1 + sum(1 for o in active_arms if cl_scores[o]["total_score"] > cl_scores[a]["total_score"]) for a in active_arms}
            clustered_rows.append({
                "patient_id": f"{tk_c}:{pid_c}", "track_key": tk_c, "profile_id": pid_c,
                "arm_scores": cl_scores, "arm_ranks": cl_ranks,
            })
        clustered_sub = _evaluate_quad_subset(f"profile_clustered_n{len(clustered_rows)}", clustered_rows, arms=active_arms)
        subgroups[clustered_sub["subset"]] = clustered_sub

    lhs_tk, rhs_tk, shared_paired = None, None, []
    for i in range(len(tkeys)):
        for j in range(i + 1, len(tkeys)):
            if set(by_track_sig[tkeys[i]].keys()) & set(by_track_sig[tkeys[j]].keys()):
                lhs_tk, rhs_tk = tkeys[i], tkeys[j]
                break
        if lhs_tk:
            break
    has_mp_paired = ("cond_M_medcourse" in active_arms) and ("cond_P_prefix_only" in active_arms)
    if lhs_tk and rhs_tk:
        for psig in sorted(set(by_track_sig[lhs_tk].keys()) & set(by_track_sig[rhs_tk].keys())):
            rl, rr = by_track_sig[lhs_tk][psig], by_track_sig[rhs_tk][psig]
            sp_item = {
                "profile_signature": psig, "source_pair_idx_lhs": rl["source_pair_idx"], "source_pair_idx_rhs": rr["source_pair_idx"],
                "primary_dx_raw": rl["primary_dx_raw"], "matched_kb_pathway": rl.get("matched_kb_pathway"),
                "lhs_track": lhs_tk, "rhs_track": rhs_tk,
                "lhs_scores": {a: rl["arm_scores"][a]["total_score"] for a in active_arms},
                "rhs_scores": {a: rr["arm_scores"][a]["total_score"] for a in active_arms},
                "lhs_ranks": rl["arm_ranks"], "rhs_ranks": rr["arm_ranks"],
            }
            if "cond_M_medcourse" in active_arms:
                sp_item["cond_M_diff_rhs_minus_lhs"] = rr["arm_scores"]["cond_M_medcourse"]["total_score"] - rl["arm_scores"]["cond_M_medcourse"]["total_score"]
            if "cond_P_prefix_only" in active_arms:
                sp_item["cond_P_diff_rhs_minus_lhs"] = rr["arm_scores"]["cond_P_prefix_only"]["total_score"] - rl["arm_scores"]["cond_P_prefix_only"]["total_score"]
            shared_paired.append(sp_item)

    md_lines = [
        f"# `{args.version_label}` 考卷 B：同患者{arm_cn}并排医院病案质控盲评拆封结果（共 {len(unsealed_rows)} 组 {len(unsealed_rows) * len(active_arms)} 份）", "",
        f"- **有效核分组数**：`{len(unsealed_rows)} / {len(expected_pids)}`",
        f"- **解封密钥 SHA-256**：`{key_sha}`", "",
    ]
    md_lines.extend(_format_quad_subset_md(subgroups[pooled_key], f"一、全池{arm_cn}并排质控汇总", arms=active_arms))
    for snum, tk in zip(("二", "三", "四"), tkeys):
        k_sub = next((k for k in subgroups if k.startswith(f"{tk}_k")), None)
        if k_sub:
            md_lines.extend(_format_quad_subset_md(subgroups[k_sub], f"{snum}、{tlabels.get(tk, tk)}", arms=active_arms))
    if shared_paired and has_mp_paired:
        md_lines.extend([
            f"## 五、同患者双底座严格配对对照（`{lhs_tk}` vs `{rhs_tk}`，`K={len(shared_paired)}`）", "",
            f"| 主诊断 | KB锚点 | `{lhs_tk} M` | `{rhs_tk} M` | `ΔM` | `{lhs_tk} P` | `{rhs_tk} P` | `ΔP` |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for sr in shared_paired:
            md_lines.append(
                f"| {sr['primary_dx_raw']} | {sr.get('matched_kb_pathway') or '-'} | "
                f"{sr['lhs_scores']['cond_M_medcourse']} (#{sr['lhs_ranks']['cond_M_medcourse']}) | "
                f"{sr['rhs_scores']['cond_M_medcourse']} (#{sr['rhs_ranks']['cond_M_medcourse']}) | {sr['cond_M_diff_rhs_minus_lhs']:+d} | "
                f"{sr['lhs_scores']['cond_P_prefix_only']} | {sr['rhs_scores']['cond_P_prefix_only']} | {sr['cond_P_diff_rhs_minus_lhs']:+d} |"
            )
        md_lines.append("")

    arm_hdrs = " | ".join(f"`{_SHORT_ARM_COL.get(a, a)}`" for a in active_arms)
    arm_align = "|".join("---:" for _ in active_arms)
    md_lines.extend([
        f"## 六、逐患者{arm_cn}并排质控明细", "",
        f"| 患者组 | 轨道 | 主诊断 | 排序 (`#1 -> #{len(active_arms)}`) | {arm_hdrs} |",
        f"|---|---|---|---|{arm_align}|",
    ])
    for r in unsealed_rows:
        sc_cells = " | ".join(str(r["arm_scores"][a]["total_score"]) for a in active_arms)
        md_lines.append(f"| {r['patient_id']} | `{r['track_key']}` | {r['primary_dx_raw']} | {' > '.join(r['ranking_arms'])} | {sc_cells} |")
    md_lines.append("")

    res_prefix = f"{arm_cn}并排"
    md_path = os.path.join(args.out_dir, f"{res_prefix}病案质控拆封统计结果.md")
    _write_text(md_path, _san_text("\n".join(md_lines)))
    _write_text(os.path.join(args.out_dir, f"{res_prefix}病案质控拆封统计结果.json"), _san_text(json.dumps({
        "eval_track": key_obj.get("eval_track", "auto"),
        "scored_patients": len(unsealed_rows), "expected_patients": len(expected_pids),
        "track_denominators": key_obj.get("track_denominators") or [],
        "arms": list(active_arms), "sealed_key_sha256": key_sha,
        "subgroups": subgroups, "shared_dual_backbone_paired": shared_paired,
    }, ensure_ascii=False, indent=2)))
    _write_text(os.path.join(args.out_dir, f"逐患者{res_prefix}质控拆解.json"), _san_text(json.dumps({
        "scored_patients": len(unsealed_rows), "arms": list(active_arms),
        "sealed_key_sha256": key_sha, "patients": unsealed_rows,
    }, ensure_ascii=False, indent=2)))

    print("V14_QUAD_SCORE_OK", json.dumps({
        "scored_patients": len(unsealed_rows),
        "pooled_top1": {a: subgroups[pooled_key]["arm_stats"][a]["top1_wins"] for a in active_arms},
        "pooled_means": {a: subgroups[pooled_key]["arm_stats"][a]["total_mean"] for a in active_arms},
        "md_path": md_path,
    }, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description="v1.4.0 Exam B: multi-arm (2-4) side-by-side hospital QC blind packager, judge & scorer.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pb = sub.add_parser("build")
    for k, kw in (("--track-dirs", dict(required=True)), ("--track-keys", dict(required=True)), ("--out-dir", dict(required=True)), ("--sealed-key-out", dict(required=True)), ("--pre-sha-out", dict(default="")), ("--n-per-track", dict(type=int, default=6)), ("--patients-per-batch", dict(type=int, default=2)), ("--seed", dict(type=int, default=20261411)), ("--use-all-candidates", dict(action="store_true", default=False)), ("--arms", dict(default=",".join(ARMS_4))), ("--include-exam-timeline", dict(action="store_true", default=False)), ("--eval-track", dict(choices=("auto", "end_to_end", "fixed_script"), default="auto"))):
        pb.add_argument(k, **kw)
    pj = sub.add_parser("judge")
    for k, kw in (("--blind-dir", dict(required=True)), ("--out-dir", dict(required=True)), ("--concurrency", dict(type=int, default=2)), ("--codex-bin", dict(default="")), ("--model", dict(default="gpt-6.1-sol")), ("--reasoning-effort", dict(default="high")), ("--timeout", dict(type=int, default=900)), ("--max-retries", dict(type=int, default=2))):
        pj.add_argument(k, **kw)
    ps = sub.add_parser("score")
    for k, kw in (("--key", dict(required=True)), ("--pre-sha", dict(default="")), ("--blind-dir", dict(default="")), ("--locked-manifest", dict(default="")), ("--inputs", dict(nargs="+", required=True)), ("--out-dir", dict(required=True)), ("--version-label", dict(default="v1.4.0")), ("--track-keys", dict(default="")), ("--track-labels", dict(default=""))):
        ps.add_argument(k, **kw)
    args = ap.parse_args()
    {"build": cmd_build, "judge": cmd_judge, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
