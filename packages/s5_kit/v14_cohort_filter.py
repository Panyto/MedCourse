# -*- coding: utf-8 -*-
"""MedCourse v1.4.0 Pre-Sampling Clinical Cohort Filter.

Restricts cohort evaluation to adult general internal medicine and adult elective
surgery (age >= 18, los >= 3, non-pregnant), excluding:
  - OB / perinatal / congenital ICD chapters (O, P, Q) and OB/perinatal dx tokens
  - Pediatric (<18) and pediatric-specific dx tokens
  - Hyper-acute emergent reperfusion / ICU resuscitation diagnoses
  - Structural surgical-only diagnoses marked non-surgical (e.g. non-surgical
    fracture or non-surgical benign ovarian tumor)
"""
import collections

COHORT_FILTER_VERSION = "v1.4.5-adult-gen-med-surg"

OB_PERINATAL_ICD_PREFIXES = ("O", "P", "Q")
HYPERACUTE_EMERGENT_ICU_ICD_PREFIXES = ("I21",)

OB_PERINATAL_DX_TOKENS = (
    "孕",
    "产",
    "分娩",
    "引产",
    "剖宫产",
    "胎盘",
    "早产",
    "流产",
    "异位妊娠",
    "子痫",
    "先兆早产",
    "产后",
    "妊娠",
    "宫外孕",
)

PEDIATRIC_DX_TOKENS = (
    "小儿",
    "儿童",
    "新生儿",
    "婴儿",
    "幼儿",
    "毛细支气管炎",
    "川崎病",
)

HYPERACUTE_EMERGENT_ICU_TOKENS = (
    "急性ST段抬高心肌梗死",
    "STEMI",
    "NSTEMI",
    "不稳定型心绞痛介入",
    "休克",
    "心跳骤停",
    "呼吸衰竭",
    "呼吸窘迫",
    "ARDS",
    "重症",
    "主动脉夹层",
    "急性肺栓塞",
)


def _extract_dx_name(profile):
    if not isinstance(profile, dict):
        return ""
    dx = profile.get("primary_dx_raw")
    if dx:
        return str(dx).strip()
    pdx = profile.get("primary_dx")
    if isinstance(pdx, dict):
        return str(pdx.get("name") or "").strip()
    return str(profile.get("pathway") or "").strip()


def _extract_code3(profile):
    if not isinstance(profile, dict):
        return ""
    c3 = profile.get("code3")
    if c3:
        return str(c3).strip().upper()
    pdx = profile.get("primary_dx")
    if isinstance(pdx, dict):
        return str(pdx.get("code3") or "").strip().upper()
    return ""


def _is_nonsurgical_structural_mismatch(dx_name, surgical):
    if surgical:
        return False
    if "骨折" in dx_name:
        return True
    if "卵巢" in dx_name and any(tok in dx_name for tok in ("良性", "囊肿", "畸胎瘤", "肿瘤")):
        return True
    return False


def is_eligible_adult_gen_med_surg(profile):
    """Determine if a profile belongs to the v1.4.0 adult general med/surg cohort.

    Returns:
        (eligible: bool, reason: str)
        When eligible is True, reason is "eligible".
    """
    if not isinstance(profile, dict):
        return False, "invalid_profile"

    raw_age = profile.get("age")
    try:
        age_val = float(raw_age) if raw_age is not None else -1.0
    except (TypeError, ValueError):
        age_val = -1.0
    if age_val < 18.0:
        return False, "pediatric_lt18"

    raw_los = profile.get("los")
    try:
        los_val = int(raw_los) if raw_los is not None else 0
    except (TypeError, ValueError):
        los_val = 0
    if los_val < 3:
        return False, "short_stay_lt3"

    if bool(profile.get("pregnant")):
        return False, "pregnant_flag"

    code3 = _extract_code3(profile)
    if code3 and code3[0] in OB_PERINATAL_ICD_PREFIXES:
        return False, "icd_ob_perinatal_congenital"
    if code3 and code3 in HYPERACUTE_EMERGENT_ICU_ICD_PREFIXES:
        return False, "hyperacute_emergent_icu"

    dx_name = _extract_dx_name(profile)
    if any(tok in dx_name for tok in OB_PERINATAL_DX_TOKENS):
        return False, "ob_perinatal_dx"

    if any(tok in dx_name for tok in PEDIATRIC_DX_TOKENS):
        return False, "pediatric_dx"

    if any(tok in dx_name for tok in HYPERACUTE_EMERGENT_ICU_TOKENS) or ("心肌梗死" in dx_name and "陈旧" not in dx_name):
        return False, "hyperacute_emergent_icu"

    surgical = bool(profile.get("surgical"))
    if _is_nonsurgical_structural_mismatch(dx_name, surgical):
        return False, "nonsurgical_structural_mismatch"

    return True, "eligible"


def classify_adult_stratum(profile):
    """Classify an eligible adult profile into 'elective_surgery' or 'internal_med'."""
    if isinstance(profile, dict) and bool(profile.get("surgical")):
        return "elective_surgery"
    return "internal_med"


def filter_cohort(profiles):
    """Filter an iterable of candidate profiles into (eligible, excluded_by_reason)."""
    eligible = []
    excluded_by_reason = collections.defaultdict(list)
    for prof in (profiles or ()):
        ok, reason = is_eligible_adult_gen_med_surg(prof)
        if ok:
            eligible.append(prof)
        else:
            excluded_by_reason[reason].append(prof)
    return eligible, dict(excluded_by_reason)


def summarize_cohort_filter(profiles):
    """Return structured counts for eligible strata and exclusion reasons."""
    eligible, excluded = filter_cohort(profiles)
    strata_counts = collections.Counter(classify_adult_stratum(p) for p in eligible)
    excluded_counts = {reason: len(items) for reason, items in sorted(excluded.items())}
    return {
        "filter_version": COHORT_FILTER_VERSION,
        "total_input": len(eligible) + sum(excluded_counts.values()),
        "total_eligible": len(eligible),
        "total_excluded": sum(excluded_counts.values()),
        "eligible_strata": dict(strata_counts),
        "excluded_by_reason": excluded_counts,
    }
