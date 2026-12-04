"""Locked 10-model paired patient-bootstrap analyzer for Bridge A v2 Path A evaluation.

Implements Astra Round 14 statistical specifications verbatim:
- Primary endpoint: JSON mimic_medication target_overall_acc (equal 1/3 seed average of s42, s43, s44)
- Two co-primary contrasts: M+VerifiedState - T+SelfState and M+VerifiedState - T-direct
- 10,000 paired patient-cluster resamples (random.Random(20261203)), saving & hashing exact index matrix
- Item-weighted endpoint recomputation inside each resample, two-sided 97.5% Bonferroni percentile CIs (1.25%, 98.75%)
- Observed contrast as point estimate; prop_le_0 labeled strictly as bootstrap_tail_proportion
- Exploratory secondary paired patient bootstraps: JSON mimic_lab (micro_J_paired, semantic_J_paired, micro_L_minus),
  mimic_lab_panel_state (macro_state_f1), Bridge B med@512 (target_overall_acc), Bridge B lab@320 (J_paired_full, L_minus),
  and Base Qwen3-8B contrasts.
"""
import argparse
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
for _cand in (_THIS_DIR, _THIS_DIR.parent, _THIS_DIR.parent / "code_v2"):
    if (_cand / "eval_stage4_suite.py").exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import eval_stage4_suite as ev
import rescore_stage4_v2 as rv
import run_bridge_b_demo_test as bbt

ARMS: List[Tuple[str, str]] = [
    ("Tdir", "T-direct"),
    ("Tself", "T+SelfState"),
    ("Mver", "M+VerifiedState"),
]
SEEDS: List[int] = [42, 43, 44]


def quantile_linear(sorted_vals: Sequence[float], q: float) -> float:
    """Linear quantile interpolation identical to numpy default linear interpolation."""
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def summarize_bootstrap_dist(
    arr: Sequence[float],
    observed_point: float,
    higher_is_better: bool = True,
) -> Dict[str, Any]:
    """Summarize empirical bootstrap distribution without frequentist p-value conflation."""
    s = sorted(float(x) for x in arr)
    n = len(s)
    mean = sum(s) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in s) / max(1, n - 1))
    ci975 = [quantile_linear(s, 0.0125), quantile_linear(s, 0.9875)]
    ci95 = [quantile_linear(s, 0.025), quantile_linear(s, 0.975)]
    prop_le_0 = sum(1 for x in s if x <= 0.0) / n
    prop_ge_0 = sum(1 for x in s if x >= 0.0) / n
    return {
        "observed_point": round(float(observed_point), 6),
        "raw_observed_point": float(observed_point),
        "boot_mean": round(mean, 6),
        "boot_sd": round(sd, 6),
        "ci_97_5": [round(ci975[0], 6), round(ci975[1], 6)],
        "raw_ci_97_5": [float(ci975[0]), float(ci975[1])],
        "ci_95": [round(ci95[0], 6), round(ci95[1], 6)],
        "bootstrap_tail_proportion_le_0": round(prop_le_0, 6),
        "bootstrap_tail_proportion_ge_0": round(prop_ge_0, 6),
        "higher_is_better": higher_is_better,
        "degenerate_zero_variance": (sd == 0.0),
    }


def extract_med_item_records(mimic_preds: List[Dict[str, Any]]) -> List[Tuple[str, Any, int]]:
    """Extract fail-closed (item_id, subject_id, target_ok) records for JSON mimic_medication."""
    m_rows = [r for r in mimic_preds if r.get("domain") == "medication"]
    if not m_rows:
        raise ValueError("Missing medication rows in mimic_preds")
    records: List[Tuple[str, Any, int]] = []
    for r in m_rows:
        if r.get("subject_id") is None or str(r.get("subject_id")).strip() == "":
            raise ValueError(f"Missing subject_id on item {r.get('item_id')}")
        g = r["gold"]
        pj = r["pred_json"]
        if not ev._check_med_schema(pj, r):
            t_ok = 0
        else:
            p_open = set(pj["open_medication_orders"])
            p_dc = set(pj["discontinued_order_instances"])
            teid = g["target_order_id"]
            if g["target_status"] == "discontinued":
                t_ok = int((pj["target_status"] == "discontinued") and (teid in p_dc) and (teid not in p_open))
            else:
                t_ok = int((pj["target_status"] == "open") and (teid in p_open) and (teid not in p_dc))
        records.append((str(r["item_id"]), r["subject_id"], int(t_ok)))
    return records


def extract_panel_item_records(mimic_preds: List[Dict[str, Any]]) -> List[Tuple[str, Any, float]]:
    """Extract (item_id, subject_id, strict_macro_state_f1) records for mimic_lab_panel_state."""
    ps_rows = [r for r in mimic_preds if r.get("domain") == "lab_panel_state"]
    if not ps_rows:
        raise ValueError("Missing lab_panel_state rows in mimic_preds")
    records: List[Tuple[str, Any, float]] = []
    for r in ps_rows:
        pj = r["pred_json"]
        if not ev._check_lab_state_schema(pj, r):
            mf1 = 0.0
        else:
            g = r["gold"]
            fp = ev._set_f1(set(pj["pending_lab_orders"]), set(g["pending_lab_orders"]))
            fa = ev._set_f1(set(pj["reported_abnormal_labs"]), set(g["reported_abnormal_labs"]))
            fu = ev._set_f1(set(pj["reported_unflagged_labs"]), set(g["reported_unflagged_labs"]))
            mf1 = (fp + fa + fu) / 3.0
        records.append((str(r["item_id"]), r["subject_id"], float(mf1)))
    return records


def extract_json_lab_patient_clusters(
    mimic_preds: List[Dict[str, Any]],
) -> Tuple[List[Any], Dict[Any, List[Tuple[int, int, int]]], Dict[Any, List[Tuple[int, int]]]]:
    """Build per-patient paired & pre-claim records matching eval_stage4_suite.score_lab_items."""
    lab_rows = [r for r in mimic_preds if r.get("domain") == "lab"]
    if not lab_rows:
        raise ValueError("Missing lab rows in mimic_preds")
    ev.score_lab_items(lab_rows)

    pair_map: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    pre_by_patient: Dict[Any, List[Tuple[int, int]]] = defaultdict(list)
    for r in lab_rows:
        ph = r.get("phase")
        if ph in ("pre_release", "post_release"):
            pair_map[r["pair_uid"]][ph] = r
        if ph in ("pre_release", "ctrl_unchanged_pending"):
            pre_by_patient[r["subject_id"]].append((1, int(bool(r.get("_l_minus")))))

    pair_by_patient: Dict[Any, List[Tuple[int, int, int]]] = defaultdict(list)
    for mp in pair_map.values():
        pr, po = mp.get("pre_release"), mp.get("post_release")
        if pr and po:
            mj = int(bool(pr.get("_exact_ok")) and bool(po.get("_exact_ok")))
            sj = int(bool(pr.get("_sem_ok")) and bool(po.get("_sem_ok")))
            pair_by_patient[pr["subject_id"]].append((mj, sj, 1))

    patients = sorted(set(pair_by_patient.keys()) | set(pre_by_patient.keys()))
    return patients, pair_by_patient, pre_by_patient


def run_paired_patient_bootstrap_scalar(
    records_by_key: Dict[str, List[Tuple[str, Any, float]]],
    model_keys: Sequence[str],
    n_boot: int = 10000,
    seed: int = 20261203,
    include_base: Optional[str] = None,
    higher_is_better: bool = True,
) -> Dict[str, Any]:
    """Run paired patient-cluster bootstrap for item-weighted ratio/mean metrics."""
    ref = records_by_key[model_keys[0]]
    ref_ids = [(x[0], x[1]) for x in ref]
    for mk in model_keys:
        cur_ids = [(x[0], x[1]) for x in records_by_key[mk]]
        if cur_ids != ref_ids:
            raise ValueError(f"Item ordering/completeness mismatch for {mk}")
    if include_base and include_base in records_by_key:
        if [(x[0], x[1]) for x in records_by_key[include_base]] != ref_ids:
            raise ValueError(f"Item ordering/completeness mismatch for {include_base}")

    patients = sorted({x[1] for x in ref})
    P = len(patients)
    if P == 0:
        raise ValueError("Zero patients in sampling frame")
    pat_idx = {pid: i for i, pid in enumerate(patients)}

    stats: Dict[str, Tuple[List[float], List[int]]] = {}
    all_keys = list(model_keys) + ([include_base] if include_base and include_base in records_by_key else [])
    for mk in all_keys:
        sums = [0.0] * P
        cnts = [0] * P
        for _, pid, val in records_by_key[mk]:
            idx = pat_idx[pid]
            sums[idx] += float(val)
            cnts[idx] += 1
        stats[mk] = (sums, cnts)

    def eval_idx(mk: str, indices: Sequence[int]) -> float:
        sums, cnts = stats[mk]
        den = sum(cnts[i] for i in indices)
        if den <= 0:
            raise ValueError(f"Zero denominator for {mk}")
        return sum(sums[i] for i in indices) / den

    rng = random.Random(seed)
    draws: List[List[int]] = [[rng.randrange(P) for _ in range(P)] for _ in range(n_boot)]

    all_idx = list(range(P))
    point_arm: Dict[str, float] = {}
    boot_arm: Dict[str, List[float]] = defaultdict(list)
    for _, arm_label in ARMS:
        point_arm[arm_label] = sum(eval_idx(f"{arm_label}__s{s}", all_idx) for s in SEEDS) / 3.0

    c_names = ["M_minus_Tself", "M_minus_Tdir", "Tself_minus_Tdir"]
    if include_base and include_base in stats:
        c_names.extend(["M_minus_Base", "Tself_minus_Base", "Tdir_minus_Base"])
        point_base = eval_idx(include_base, all_idx)
    else:
        point_base = None

    boot_contrasts: Dict[str, List[float]] = defaultdict(list)
    for draw in draws:
        av: Dict[str, float] = {}
        for _, arm_label in ARMS:
            vals = [eval_idx(f"{arm_label}__s{s}", draw) for s in SEEDS]
            av[arm_label] = sum(vals) / 3.0
            boot_arm[arm_label].append(av[arm_label])
            for s, v in zip(SEEDS, vals):
                boot_arm[f"{arm_label}__s{s}"].append(v)
        boot_contrasts["M_minus_Tself"].append(av["M+VerifiedState"] - av["T+SelfState"])
        boot_contrasts["M_minus_Tdir"].append(av["M+VerifiedState"] - av["T-direct"])
        boot_contrasts["Tself_minus_Tdir"].append(av["T+SelfState"] - av["T-direct"])
        if point_base is not None:
            bv = eval_idx(include_base, draw)
            boot_arm[include_base].append(bv)
            boot_contrasts["M_minus_Base"].append(av["M+VerifiedState"] - bv)
            boot_contrasts["Tself_minus_Base"].append(av["T+SelfState"] - bv)
            boot_contrasts["Tdir_minus_Base"].append(av["T-direct"] - bv)
        for s in SEEDS:
            mv = eval_idx(f"M+VerifiedState__s{s}", draw)
            tsv = eval_idx(f"T+SelfState__s{s}", draw)
            tdv = eval_idx(f"T-direct__s{s}", draw)
            boot_contrasts[f"s{s}_M_minus_Tself"].append(mv - tsv)
            boot_contrasts[f"s{s}_M_minus_Tdir"].append(mv - tdv)

    obs_c = {
        "M_minus_Tself": point_arm["M+VerifiedState"] - point_arm["T+SelfState"],
        "M_minus_Tdir": point_arm["M+VerifiedState"] - point_arm["T-direct"],
        "Tself_minus_Tdir": point_arm["T+SelfState"] - point_arm["T-direct"],
    }
    if point_base is not None:
        obs_c["M_minus_Base"] = point_arm["M+VerifiedState"] - point_base
        obs_c["Tself_minus_Base"] = point_arm["T+SelfState"] - point_base
        obs_c["Tdir_minus_Base"] = point_arm["T-direct"] - point_base

    c1 = summarize_bootstrap_dist(boot_contrasts["M_minus_Tself"], obs_c["M_minus_Tself"], higher_is_better)
    c2 = summarize_bootstrap_dist(boot_contrasts["M_minus_Tdir"], obs_c["M_minus_Tdir"], higher_is_better)

    # Precommitted decision rule using unrounded bounds
    lb1, ub1 = c1["raw_ci_97_5"]
    lb2, ub2 = c2["raw_ci_97_5"]
    if lb1 > 0.0 and lb2 > 0.0:
        verdict = "JOINT_SUPERIORITY"
    elif ub1 < 0.0 or ub2 < 0.0:
        verdict = "EVIDENCE_OF_DISADVANTAGE"
    elif lb1 > 0.0 or lb2 > 0.0:
        verdict = "SINGLE_CONTRAST_ONLY"
    else:
        verdict = "NOT_ESTABLISHED"

    out = {
        "n_boot": n_boot,
        "seed": seed,
        "n_patients_contributing": P,
        "n_items": len(ref_ids),
        "patients": patients,
        "draws": draws,
        "verdict": verdict,
        "arm_3seed_means": {
            arm_label: summarize_bootstrap_dist(boot_arm[arm_label], point_arm[arm_label], higher_is_better)
            for _, arm_label in ARMS
        },
        "co_primary_contrasts": {
            "M_minus_Tself": c1,
            "M_minus_Tdir": c2,
        },
        "secondary_contrasts": {
            k: summarize_bootstrap_dist(boot_contrasts[k], obs_c[k], higher_is_better)
            for k in c_names
            if k not in ("M_minus_Tself", "M_minus_Tdir")
        },
        "per_seed": {
            f"s{s}": {
                "M_minus_Tself": summarize_bootstrap_dist(
                    boot_contrasts[f"s{s}_M_minus_Tself"],
                    eval_idx(f"M+VerifiedState__s{s}", all_idx) - eval_idx(f"T+SelfState__s{s}", all_idx),
                    higher_is_better,
                ),
                "M_minus_Tdir": summarize_bootstrap_dist(
                    boot_contrasts[f"s{s}_M_minus_Tdir"],
                    eval_idx(f"M+VerifiedState__s{s}", all_idx) - eval_idx(f"T-direct__s{s}", all_idx),
                    higher_is_better,
                ),
            }
            for s in SEEDS
        },
    }
    if point_base is not None:
        out["base_summary"] = summarize_bootstrap_dist(boot_arm[include_base], point_base, higher_is_better)
    return out


def run_paired_patient_bootstrap_lab(
    preds_by_key: Dict[str, List[Dict[str, Any]]],
    model_keys: Sequence[str],
    n_boot: int = 10000,
    seed: int = 20261203,
    include_base: Optional[str] = None,
) -> Dict[str, Any]:
    """Exploratory paired patient bootstrap for JSON mimic_lab (micro_J, semantic_J, micro_L_minus)."""
    all_keys = list(model_keys) + ([include_base] if include_base and include_base in preds_by_key else [])
    clusters = {}
    ref_patients = None
    for mk in all_keys:
        pts, pair_bp, pre_bp = extract_json_lab_patient_clusters(preds_by_key[mk])
        if ref_patients is None:
            ref_patients = pts
        elif pts != ref_patients:
            raise ValueError(f"Lab patient set mismatch for {mk}")
        clusters[mk] = (pair_bp, pre_bp)

    assert ref_patients is not None
    P = len(ref_patients)
    pat_idx = {pid: i for i, pid in enumerate(ref_patients)}
    agg_data = {}
    for mk in all_keys:
        pair_bp, pre_bp = clusters[mk]
        mj_s = [0] * P
        sj_s = [0] * P
        pn_s = [0] * P
        lm_s = [0] * P
        prn_s = [0] * P
        for pid in ref_patients:
            idx = pat_idx[pid]
            for mj, sj, n in pair_bp.get(pid, []):
                mj_s[idx] += mj
                sj_s[idx] += sj
                pn_s[idx] += n
            for n, lm in pre_bp.get(pid, []):
                prn_s[idx] += n
                lm_s[idx] += lm
        agg_data[mk] = (mj_s, sj_s, pn_s, lm_s, prn_s)

    def eval_lab(mk: str, indices: Sequence[int]) -> Tuple[float, float, float]:
        mj_s, sj_s, pn_s, lm_s, prn_s = agg_data[mk]
        p_den = sum(pn_s[i] for i in indices)
        pre_den = sum(prn_s[i] for i in indices)
        if p_den <= 0 or pre_den <= 0:
            raise ValueError(f"Zero lab denominator for {mk}")
        return (
            sum(mj_s[i] for i in indices) / p_den,
            sum(sj_s[i] for i in indices) / p_den,
            sum(lm_s[i] for i in indices) / pre_den,
        )

    all_idx = list(range(P))
    rng = random.Random(seed)
    draws = [[rng.randrange(P) for _ in range(P)] for _ in range(n_boot)]

    metrics = [("micro_J_paired", 0, True), ("semantic_J_paired", 1, True), ("micro_L_minus_false_claim", 2, False)]
    res: Dict[str, Any] = {
        "exploratory_label": "exploratory_not_multiplicity_controlled_across_endpoints",
        "n_boot": n_boot,
        "seed": seed,
        "n_patients_contributing": P,
    }
    for m_name, m_idx, hib in metrics:
        obs_arm = {
            arm_label: sum(eval_lab(f"{arm_label}__s{s}", all_idx)[m_idx] for s in SEEDS) / 3.0
            for _, arm_label in ARMS
        }
        boot_c = defaultdict(list)
        for draw in draws:
            av = {
                arm_label: sum(eval_lab(f"{arm_label}__s{s}", draw)[m_idx] for s in SEEDS) / 3.0
                for _, arm_label in ARMS
            }
            boot_c["M_minus_Tself"].append(av["M+VerifiedState"] - av["T+SelfState"])
            boot_contrasts_tdir = av["M+VerifiedState"] - av["T-direct"]
            boot_c["M_minus_Tdir"].append(boot_contrasts_tdir)
            if include_base and include_base in agg_data:
                bv = eval_lab(include_base, draw)[m_idx]
                boot_c["M_minus_Base"].append(av["M+VerifiedState"] - bv)
        entry = {
            "M_minus_Tself": summarize_bootstrap_dist(
                boot_c["M_minus_Tself"], obs_arm["M+VerifiedState"] - obs_arm["T+SelfState"], hib
            ),
            "M_minus_Tdir": summarize_bootstrap_dist(
                boot_c["M_minus_Tdir"], obs_arm["M+VerifiedState"] - obs_arm["T-direct"], hib
            ),
        }
        if include_base and include_base in agg_data:
            b_obs = eval_lab(include_base, all_idx)[m_idx]
            entry["M_minus_Base"] = summarize_bootstrap_dist(
                boot_c["M_minus_Base"], obs_arm["M+VerifiedState"] - b_obs, hib
            )
        res[m_name] = entry
    return res


def run_paired_patient_bootstrap_bridge_b_lab(
    bb_rows_by_key: Dict[str, List[Dict[str, Any]]],
    model_keys: Sequence[str],
    expected_split: str,
    allow_unblind_test: bool,
    n_boot: int = 10000,
    seed: int = 20261203,
    include_base: Optional[str] = None,
) -> Dict[str, Any]:
    """Exploratory paired patient bootstrap for Bridge B lab@320 (J_paired_full and L_minus_false_claim_rate)."""
    all_keys = list(model_keys) + ([include_base] if include_base and include_base in bb_rows_by_key else [])
    clusters = {}
    ref_pts = None
    for mk in all_keys:
        rows = [dict(r) for r in bb_rows_by_key[mk] if r.get("domain") == "bridge_b_lab_handoff"]
        bbt.score_bridge_b_lab_handoff_for_split(rows, expected_split, allow_unblind_test=allow_unblind_test)
        by_pair: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
        pre_bp: Dict[Any, List[Tuple[int, int]]] = defaultdict(list)
        for r in rows:
            by_pair[r["pair_uid"]][r["phase"]] = r
            if r["phase"] == "pre_release":
                pre_bp[r["subject_id"]].append((1, int(bool(r.get("_l_minus")))))
        pair_bp: Dict[Any, List[Tuple[int, int]]] = defaultdict(list)
        for mp in by_pair.values():
            pr, po = mp.get("pre_release"), mp.get("post_release")
            if pr and po:
                jf = int(bool(pr.get("_full_ok")) and bool(po.get("_full_ok")))
                pair_bp[pr["subject_id"]].append((jf, 1))
        pts = sorted(set(pair_bp.keys()) | set(pre_bp.keys()))
        if ref_pts is None:
            ref_pts = pts
        elif pts != ref_pts:
            raise ValueError(f"Bridge B lab patient mismatch for {mk}")
        clusters[mk] = (pair_bp, pre_bp)

    assert ref_pts is not None
    P = len(ref_pts)
    pat_idx = {pid: i for i, pid in enumerate(ref_pts)}
    agg_data = {}
    for mk in all_keys:
        pair_bp, pre_bp = clusters[mk]
        jf_s = [0] * P
        pn_s = [0] * P
        lm_s = [0] * P
        prn_s = [0] * P
        for pid in ref_pts:
            idx = pat_idx[pid]
            for jf, n in pair_bp.get(pid, []):
                jf_s[idx] += jf
                pn_s[idx] += n
            for n, lm in pre_bp.get(pid, []):
                prn_s[idx] += n
                lm_s[idx] += lm
        agg_data[mk] = (jf_s, pn_s, lm_s, prn_s)

    def eval_bbl(mk: str, indices: Sequence[int]) -> Tuple[float, float]:
        jf_s, pn_s, lm_s, prn_s = agg_data[mk]
        return sum(jf_s[i] for i in indices) / sum(pn_s[i] for i in indices), sum(lm_s[i] for i in indices) / sum(prn_s[i] for i in indices)

    all_idx = list(range(P))
    rng = random.Random(seed)
    draws = [[rng.randrange(P) for _ in range(P)] for _ in range(n_boot)]

    res: Dict[str, Any] = {
        "exploratory_label": "exploratory_not_multiplicity_controlled_across_endpoints",
        "n_boot": n_boot,
        "seed": seed,
        "n_patients_contributing": P,
    }
    for m_name, m_idx, hib in [("J_paired_full", 0, True), ("L_minus_false_claim_rate", 1, False)]:
        obs_arm = {
            arm_label: sum(eval_bbl(f"{arm_label}__s{s}", all_idx)[m_idx] for s in SEEDS) / 3.0
            for _, arm_label in ARMS
        }
        boot_c = defaultdict(list)
        for draw in draws:
            av = {
                arm_label: sum(eval_bbl(f"{arm_label}__s{s}", draw)[m_idx] for s in SEEDS) / 3.0
                for _, arm_label in ARMS
            }
            boot_c["M_minus_Tself"].append(av["M+VerifiedState"] - av["T+SelfState"])
            boot_c["M_minus_Tdir"].append(av["M+VerifiedState"] - av["T-direct"])
            if include_base and include_base in agg_data:
                bv = eval_bbl(include_base, draw)[m_idx]
                boot_c["M_minus_Base"].append(av["M+VerifiedState"] - bv)
        entry = {
            "M_minus_Tself": summarize_bootstrap_dist(
                boot_c["M_minus_Tself"], obs_arm["M+VerifiedState"] - obs_arm["T+SelfState"], hib
            ),
            "M_minus_Tdir": summarize_bootstrap_dist(
                boot_c["M_minus_Tdir"], obs_arm["M+VerifiedState"] - obs_arm["T-direct"], hib
            ),
        }
        if include_base and include_base in agg_data:
            b_obs = eval_bbl(include_base, all_idx)[m_idx]
            entry["M_minus_Base"] = summarize_bootstrap_dist(
                boot_c["M_minus_Base"], obs_arm["M+VerifiedState"] - b_obs, hib
            )
        res[m_name] = entry
    return res


def analyze_directory(
    eval_dir: Path,
    split: str,
    prefix_map: Dict[str, str],
    expected_total_patients: int,
    allow_unblind_test: bool = False,
    n_boot: int = 10000,
    seed: int = 20261203,
    out_indices_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run locked 10-model evaluation aggregation and patient-bootstrap analysis."""
    if split == "demo_test" and not allow_unblind_test:
        raise ValueError("REFUSED_DEMO_TEST_ANALYSIS_WITHOUT_UNBLIND_FLAG")

    model_keys = [f"{arm_label}__s{s}" for _, arm_label in ARMS for s in SEEDS]
    has_base = "Base" in prefix_map
    all_tags = list(model_keys) + (["Base"] if has_base else [])

    summaries: Dict[str, Dict[str, Any]] = {}
    bb_summaries: Dict[str, Dict[str, Any]] = {}
    mimic_preds_map: Dict[str, List[Dict[str, Any]]] = {}
    bb_preds_map: Dict[str, List[Dict[str, Any]]] = {}

    med_records: Dict[str, List[Tuple[str, Any, float]]] = {}
    panel_records: Dict[str, List[Tuple[str, Any, float]]] = {}
    bb_med_records: Dict[str, List[Tuple[str, Any, float]]] = {}

    total_patients_seen: Set[Any] = set()
    total_mimic_items: Optional[int] = None

    for mk in all_tags:
        pref = prefix_map[mk]
        rescore_p = eval_dir / f"{pref}_v2_rescore_summary.json"
        orig_p = eval_dir / f"{pref}_summary.json"
        mp_p = eval_dir / f"{pref}_mimic_preds.jsonl"
        bb_sum_p = eval_dir / f"{pref}_bridge_b_summary.json"
        bb_p_p = eval_dir / f"{pref}_bridge_b_preds.jsonl"

        rescore = json.loads(rescore_p.read_text(encoding="utf-8"))
        orig = json.loads(orig_p.read_text(encoding="utf-8"))
        for dk, dv in orig.get("inference_diagnostics", {}).items():
            if isinstance(dv, dict) and dv.get("truncated_prompts", 0) != 0:
                raise ValueError(f"Unexpected truncated_prompts on {mk} {dk}: {dv}")

        rows = rv._load_and_reparse(str(mp_p))
        for r in rows:
            if r.get("split") != split:
                raise ValueError(f"Split mismatch in {mp_p}: {r.get('split')} != {split}")
            total_patients_seen.add(r["subject_id"])
        if total_mimic_items is None:
            total_mimic_items = len(rows)
        elif len(rows) != total_mimic_items:
            raise ValueError(f"Row count mismatch on {mk}: {len(rows)} != {total_mimic_items}")

        m_rec = extract_med_item_records(rows)
        assert round(sum(x[2] for x in m_rec) / len(m_rec), 4) == rescore["mimic_medication"]["target_overall_acc"], (
            f"Parity mismatch on {mk} mimic_medication"
        )
        p_rec = extract_panel_item_records(rows)
        assert round(sum(x[2] for x in p_rec) / len(p_rec), 4) == rescore["mimic_lab_panel_state"]["macro_state_f1"], (
            f"Parity mismatch on {mk} panel_state"
        )

        summaries[mk] = rescore
        mimic_preds_map[mk] = rows
        med_records[mk] = [(i, p, float(v)) for i, p, v in m_rec]
        panel_records[mk] = p_rec

        if bb_sum_p.exists() and bb_p_p.exists():
            bb_sum = json.loads(bb_sum_p.read_text(encoding="utf-8"))
            for dk, dv in bb_sum.get("diagnostics", {}).items():
                if isinstance(dv, dict) and dv.get("truncated_prompts", 0) != 0:
                    raise ValueError(f"Unexpected truncated_prompts on {mk} bridge_b {dk}")
            bb_rows = [json.loads(ln) for ln in bb_p_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            bb_med_rows = [dict(r) for r in bb_rows if r.get("domain") == "bridge_b_med_handoff"]
            bbt.score_bridge_b_med_handoff_for_split(bb_med_rows, split, allow_unblind_test=allow_unblind_test)
            bb_med_rec = [(str(r["item_id"]), r["subject_id"], float(int(bool(r["_target_ok"])))) for r in bb_med_rows]
            assert round(sum(x[2] for x in bb_med_rec) / len(bb_med_rec), 4) == bb_sum["bridge_b_med_handoff"]["target_overall_acc"], (
                f"Parity mismatch on {mk} Bridge B med"
            )
            bb_summaries[mk] = bb_sum
            bb_preds_map[mk] = bb_rows
            bb_med_records[mk] = bb_med_rec

    if len(total_patients_seen) != expected_total_patients:
        raise ValueError(f"Expected {expected_total_patients} total patients on {split}, got {len(total_patients_seen)}")

    base_arg = "Base" if has_base else None
    med_boot = run_paired_patient_bootstrap_scalar(
        med_records, model_keys, n_boot=n_boot, seed=seed, include_base=base_arg, higher_is_better=True
    )

    indices_payload = {
        "endpoint": "JSON mimic_medication target_overall_acc",
        "split": split,
        "seed": seed,
        "n_boot": n_boot,
        "patients": med_boot.pop("patients"),
        "draws": med_boot.pop("draws"),
    }
    indices_bytes = json.dumps(indices_payload, ensure_ascii=False).encode("utf-8")
    indices_sha256 = hashlib.sha256(indices_bytes).hexdigest()
    med_boot["resampling_matrix_sha256"] = indices_sha256
    if out_indices_path is not None:
        out_indices_path.parent.mkdir(parents=True, exist_ok=True)
        out_indices_path.write_bytes(indices_bytes)

    panel_boot = run_paired_patient_bootstrap_scalar(
        panel_records, model_keys, n_boot=n_boot, seed=seed, include_base=base_arg, higher_is_better=True
    )
    panel_boot.pop("patients", None)
    panel_boot.pop("draws", None)
    panel_boot["exploratory_label"] = "exploratory_not_multiplicity_controlled_across_endpoints"

    lab_boot = run_paired_patient_bootstrap_lab(
        mimic_preds_map, model_keys, n_boot=n_boot, seed=seed, include_base=base_arg
    )

    bb_med_boot = None
    bb_lab_boot = None
    if len(bb_med_records) == len(all_tags):
        bb_med_boot = run_paired_patient_bootstrap_scalar(
            bb_med_records, model_keys, n_boot=n_boot, seed=seed, include_base=base_arg, higher_is_better=True
        )
        bb_med_boot.pop("patients", None)
        bb_med_boot.pop("draws", None)
        bb_med_boot["exploratory_label"] = "exploratory_not_multiplicity_controlled_across_endpoints"
        bb_lab_boot = run_paired_patient_bootstrap_bridge_b_lab(
            bb_preds_map, model_keys, expected_split=split, allow_unblind_test=allow_unblind_test,
            n_boot=n_boot, seed=seed, include_base=base_arg
        )

    def agg(vals: Sequence[Optional[float]]) -> Optional[Dict[str, Any]]:
        if any(v is None for v in vals):
            return None
        nums = [float(v) for v in vals]
        m = sum(nums) / len(nums)
        sd = math.sqrt(sum((x - m) ** 2 for x in nums) / max(1, len(nums) - 1))
        return {"values": [round(x, 4) for x in nums], "mean": round(m, 4), "sd": round(sd, 4), "min": round(min(nums), 4), "max": round(max(nums), 4)}

    arm_agg: Dict[str, Any] = {}
    for _, arm_label in ARMS:
        ks = [f"{arm_label}__s{s}" for s in SEEDS]
        arm_agg[arm_label] = {
            "med_target_overall_acc": agg([summaries[k]["mimic_medication"]["target_overall_acc"] for k in ks]),
            "med_target_dc_acc": agg([summaries[k]["mimic_medication"]["target_dc_acc"] for k in ks]),
            "med_target_open_acc": agg([summaries[k]["mimic_medication"]["target_open_acc"] for k in ks]),
            "med_same_drug_acc": agg([summaries[k]["mimic_medication"]["same_drug_both_old_dc_and_sib_open_acc"] for k in ks]),
            "med_open_f1": agg([summaries[k]["mimic_medication"]["mean_item_open_orders_f1"] for k in ks]),
            "med_dc_f1": agg([summaries[k]["mimic_medication"]["mean_item_dc_orders_f1"] for k in ks]),
            "med_schema_valid_rate": agg([summaries[k]["mimic_medication"]["schema_valid_rate"] for k in ks]),
            "lab_micro_J_paired": agg([summaries[k]["mimic_lab"]["micro_J_paired"] for k in ks]),
            "lab_semantic_J_paired": agg([summaries[k]["mimic_lab"]["semantic_J_paired"] for k in ks]),
            "lab_micro_L_minus": agg([summaries[k]["mimic_lab"]["micro_L_minus_false_claim"] for k in ks]),
            "lab_pre_exact_acc": agg([summaries[k]["mimic_lab"]["micro_pre_exact_acc"] for k in ks]),
            "lab_ctrl_exact_acc": agg([summaries[k]["mimic_lab"]["ctrl_exact_acc"] for k in ks]),
            "panel_schema_valid_rate": agg([summaries[k]["mimic_lab_panel_state"]["schema_valid_rate"] for k in ks]),
            "panel_macro_state_f1": agg([summaries[k]["mimic_lab_panel_state"]["macro_state_f1"] for k in ks]),
            "panel_exact_partition_acc": agg([summaries[k]["mimic_lab_panel_state"]["exact_partition_acc"] for k in ks]),
            "panel_soft_macro_state_f1": agg([summaries[k]["mimic_lab_panel_state"]["soft_macro_state_f1"] for k in ks]),
            "micro_J_paired": agg([summaries[k]["mimic_microbiology"]["micro_J_paired"] for k in ks]),
            "micro_L_minus": agg([summaries[k]["mimic_microbiology"]["micro_L_minus_false_claim"] for k in ks]),
            "micro_ctrl_exact_acc": agg([summaries[k]["mimic_microbiology"]["ctrl_exact_acc"] for k in ks]),
        }
        if len(bb_med_records) == len(all_tags):
            arm_agg[arm_label].update({
                "bb_lab320_J_full": agg([bb_summaries[k]["bridge_b_lab_handoff"]["J_paired_full"] for k in ks]),
                "bb_lab320_J_val": agg([bb_summaries[k]["bridge_b_lab_handoff"]["J_paired_value"] for k in ks]),
                "bb_lab320_L_minus": agg([bb_summaries[k]["bridge_b_lab_handoff"]["L_minus_false_claim_rate"] for k in ks]),
                "bb_med512_target_overall_acc": agg([bb_summaries[k]["bridge_b_med_handoff"]["target_overall_acc"] for k in ks]),
                "bb_med512_same_drug_acc": agg([bb_summaries[k]["bridge_b_med_handoff"]["same_drug_both_old_dc_and_sib_open_acc"] for k in ks]),
            })

    return {
        "split": split,
        "total_patients_seen": len(total_patients_seen),
        "total_mimic_items": total_mimic_items,
        "includes_base": has_base,
        "rescore_summaries": summaries,
        "bridge_b_summaries": bb_summaries,
        "arm_aggregates": arm_agg,
        "primary_bootstrap_medication": med_boot,
        "exploratory_bootstrap_panel_state": panel_boot,
        "exploratory_bootstrap_json_lab": lab_boot,
        "exploratory_bootstrap_bridge_b_med512": bb_med_boot,
        "exploratory_bootstrap_bridge_b_lab320": bb_lab_boot,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--split", default="demo_test")
    ap.add_argument("--prefix-pattern", default="dt_v2_{tag}_demo_test", help="Format with {tag} for Base, Tdir_s42..Mver_s44")
    ap.add_argument("--include-base", action="store_true")
    ap.add_argument("--expected-total-patients", type=int, default=75)
    ap.add_argument("--allow-unblind-test", action="store_true")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-indices", required=True)
    args = ap.parse_args()

    prefix_map = {}
    for code, label in ARMS:
        for s in SEEDS:
            tag = f"{code}_s{s}"
            prefix_map[f"{label}__s{s}"] = args.prefix_pattern.format(tag=tag)
    if args.include_base:
        prefix_map["Base"] = args.prefix_pattern.format(tag="Base")

    res = analyze_directory(
        eval_dir=Path(args.eval_dir),
        split=args.split,
        prefix_map=prefix_map,
        expected_total_patients=args.expected_total_patients,
        allow_unblind_test=args.allow_unblind_test,
        n_boot=args.n_boot,
        seed=args.seed,
        out_indices_path=Path(args.out_indices),
    )
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "verdict": res["primary_bootstrap_medication"]["verdict"],
        "co_primary_contrasts": res["primary_bootstrap_medication"]["co_primary_contrasts"],
        "resampling_matrix_sha256": res["primary_bootstrap_medication"]["resampling_matrix_sha256"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
