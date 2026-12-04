#!/usr/bin/env python3
"""Post-hoc read-only reproducible erratum for exploratory JSON mimic_lab bootstrap.

Preserves frozen Stage 4 Bridge A v2 files completely untouched. Reads the 10
existing `*_mimic_preds.jsonl` files, reproduces frozen `eval_stage4_suite.score_lab_items()`
numerator/denominator/pairing definitions, validates exact parity with frozen
`ba_v2_demo_test_metrics.json`, hashes all input files and the 72-patient resampling
matrix, and outputs `ba_v2_demo_test_lab_erratum.json`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple


MODELS: List[Tuple[str, str]] = [
    ("Base", "dt_v2_Base_demo_test"),
    ("T-direct__s42", "dt_v2_Tdir_s42_demo_test"),
    ("T-direct__s43", "dt_v2_Tdir_s43_demo_test"),
    ("T-direct__s44", "dt_v2_Tdir_s44_demo_test"),
    ("T+SelfState__s42", "dt_v2_Tself_s42_demo_test"),
    ("T+SelfState__s43", "dt_v2_Tself_s43_demo_test"),
    ("T+SelfState__s44", "dt_v2_Tself_s44_demo_test"),
    ("M+VerifiedState__s42", "dt_v2_Mver_s42_demo_test"),
    ("M+VerifiedState__s43", "dt_v2_Mver_s43_demo_test"),
    ("M+VerifiedState__s44", "dt_v2_Mver_s44_demo_test"),
]
ARMS = ("T-direct", "T+SelfState", "M+VerifiedState")
SEEDS = ("s42", "s43", "s44")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def quantile_linear(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("Empty sample")
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def summarize_boot(boot_vals: Sequence[float], observed: float, higher_is_better: bool) -> Dict[str, Any]:
    s = sorted(float(x) for x in boot_vals)
    n = len(s)
    mean_v = sum(s) / n
    var_v = sum((x - mean_v) ** 2 for x in s) / max(1, n - 1)
    sd_v = var_v ** 0.5
    ci975 = [quantile_linear(s, 0.0125), quantile_linear(s, 0.9875)]
    ci95 = [quantile_linear(s, 0.025), quantile_linear(s, 0.975)]
    p_le0 = sum(1 for x in s if x <= 0.0) / n
    p_ge0 = sum(1 for x in s if x >= 0.0) / n
    return {
        "observed_point": round(float(observed), 6),
        "raw_observed_point": float(observed),
        "boot_mean": round(mean_v, 6),
        "boot_sd": round(sd_v, 6),
        "ci_97_5": [round(ci975[0], 6), round(ci975[1], 6)],
        "raw_ci_97_5": ci975,
        "ci_95": [round(ci95[0], 6), round(ci95[1], 6)],
        "bootstrap_tail_proportion_le_0": round(p_le0, 4),
        "bootstrap_tail_proportion_ge_0": round(p_ge0, 4),
        "higher_is_better": higher_is_better,
        "degenerate_zero_variance": (s[0] == s[-1]),
    }


def extract_lab_clusters(
    lab_rows: List[Dict[str, Any]],
    ev_mod: Any,
) -> Tuple[List[Any], Dict[Any, List[Tuple[int, int, int]]], Dict[Any, List[Tuple[int, int]]], Dict[str, Any]]:
    """Extract patient-level pair & pre-row records using frozen eval_stage4_suite."""
    summary = ev_mod.score_lab_items(lab_rows)

    pair_map: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    pre_by_patient: Dict[Any, List[Tuple[int, int]]] = defaultdict(list)

    pre_den = 0
    pre_leak_num = 0
    for r in lab_rows:
        ph = r.get("phase")
        if ph in ("pre_release", "post_release"):
            pair_map[r["pair_uid"]][ph] = r
        if ph in ("pre_release", "ctrl_unchanged_pending"):
            pre_den += 1
            pj = r.get("pred_json")
            sch_ok = bool(ev_mod._check_lab_schema(pj, r))
            is_leak = int(sch_ok and not bool(r.get("_exact_ok")))
            pre_leak_num += is_leak
            pre_by_patient[r["subject_id"]].append((1, is_leak))

    pair_by_patient: Dict[Any, List[Tuple[int, int, int]]] = defaultdict(list)
    pair_den = 0
    micro_pair_num = 0
    sem_pair_num = 0
    for _, mp in sorted(pair_map.items()):
        pr, po = mp.get("pre_release"), mp.get("post_release")
        if pr and po:
            pair_den += 1
            mj = int(bool(pr.get("_exact_ok")) and bool(po.get("_exact_ok")))
            sj = int(bool(pr.get("_exact_ok")) and bool(po.get("_sem_ok")))
            micro_pair_num += mj
            sem_pair_num += sj
            pair_by_patient[pr["subject_id"]].append((mj, sj, 1))

    patients = sorted(set(pair_by_patient.keys()) | set(pre_by_patient.keys()))
    checks = {
        "pair_den": pair_den,
        "micro_pair_num": micro_pair_num,
        "sem_pair_num": sem_pair_num,
        "pre_den": pre_den,
        "pre_leak_num": pre_leak_num,
        "recomputed_micro_J_paired": round(micro_pair_num / max(1, pair_den), 4),
        "scorer_micro_J_paired": summary["micro_J_paired"],
        "recomputed_semantic_J_paired": round(sem_pair_num / max(1, pair_den), 4),
        "scorer_semantic_J_paired": summary["semantic_J_paired"],
        "recomputed_micro_L_minus_false_claim": round(pre_leak_num / max(1, pre_den), 4),
        "scorer_micro_L_minus_false_claim": summary["micro_L_minus_false_claim"],
        "exact_parity_with_scorer": (
            round(micro_pair_num / max(1, pair_den), 4) == summary["micro_J_paired"]
            and round(sem_pair_num / max(1, pair_den), 4) == summary["semantic_J_paired"]
            and round(pre_leak_num / max(1, pre_den), 4) == summary["micro_L_minus_false_claim"]
        ),
    }
    return patients, pair_by_patient, pre_by_patient, checks


def run_erratum(
    eval_dir: Path,
    code_v2_dir: Path,
    frozen_analyzer_path: Optional[Path] = None,
    frozen_metrics_path: Optional[Path] = None,
    n_boot: int = 10000,
    seed: int = 20261203,
) -> Dict[str, Any]:
    sys.path.insert(0, str(code_v2_dir))
    import eval_stage4_suite as ev_mod  # type: ignore

    frozen_metrics: Dict[str, Any] = {}
    if frozen_metrics_path and frozen_metrics_path.exists():
        with frozen_metrics_path.open("r", encoding="utf-8") as f:
            frozen_metrics = json.load(f)

    input_hashes: Dict[str, str] = {}
    model_checks: Dict[str, Any] = {}
    agg_data: Dict[str, Tuple[List[int], List[int], List[int], List[int], List[int]]] = {}
    ref_patients: Any = None

    for mk, tag in MODELS:
        pred_path = eval_dir / f"{tag}_mimic_preds.jsonl"
        input_hashes[mk] = sha256_file(pred_path)
        with pred_path.open("r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        lab_rows = [r for r in rows if r.get("domain") == "lab"]
        pts, pair_bp, pre_bp, chk = extract_lab_clusters(lab_rows, ev_mod)

        if frozen_metrics and mk in frozen_metrics.get("rescore_summaries", {}):
            fr_lab = frozen_metrics["rescore_summaries"][mk]["mimic_lab"]
            chk["matches_frozen_rescore_summary"] = (
                chk["recomputed_micro_J_paired"] == fr_lab["micro_J_paired"]
                and chk["recomputed_semantic_J_paired"] == fr_lab["semantic_J_paired"]
                and chk["recomputed_micro_L_minus_false_claim"] == fr_lab["micro_L_minus_false_claim"]
            )
            if not chk["matches_frozen_rescore_summary"]:
                raise ValueError(f"Parity failure vs frozen rescore_summaries for {mk}: {chk}")
        if not chk["exact_parity_with_scorer"]:
            raise ValueError(f"Parity failure vs score_lab_items for {mk}: {chk}")

        if ref_patients is None:
            ref_patients = pts
        elif pts != ref_patients:
            raise ValueError(f"Patient ordering/frame mismatch on {mk}")

        P = len(ref_patients)
        pat_idx = {pid: i for i, pid in enumerate(ref_patients)}
        mj_s, sj_s, pn_s, lm_s, prn_s = [0] * P, [0] * P, [0] * P, [0] * P, [0] * P
        for pid in ref_patients:
            idx = pat_idx[pid]
            for mj, sj, n in pair_bp.get(pid, []):
                mj_s[idx] += mj
                sj_s[idx] += sj
                pn_s[idx] += n
            for n, lk in pre_bp.get(pid, []):
                prn_s[idx] += n
                lm_s[idx] += lk

        agg_data[mk] = (mj_s, sj_s, pn_s, lm_s, prn_s)
        model_checks[mk] = chk

    assert ref_patients is not None
    P = len(ref_patients)
    all_idx = list(range(P))
    rng = random.Random(seed)
    draws: List[List[int]] = [[rng.randrange(P) for _ in range(P)] for _ in range(n_boot)]
    matrix_bytes = json.dumps(draws, separators=(",", ":")).encode("utf-8")
    matrix_sha256 = hashlib.sha256(matrix_bytes).hexdigest()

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

    corrected_metrics: Dict[str, Any] = {}
    for m_name, m_idx, hib in [
        ("micro_J_paired", 0, True),
        ("semantic_J_paired", 1, True),
        ("micro_L_minus_false_claim", 2, False),
    ]:
        obs_arms = {
            arm: sum(eval_lab(f"{arm}__{s}", all_idx)[m_idx] for s in SEEDS) / 3.0
            for arm in ARMS
        }
        obs_base = eval_lab("Base", all_idx)[m_idx]

        boot_arms: Dict[str, List[float]] = defaultdict(list)
        boot_base: List[float] = []
        boot_contrasts: Dict[str, List[float]] = defaultdict(list)
        for draw in draws:
            av = {
                arm: sum(eval_lab(f"{arm}__{s}", draw)[m_idx] for s in SEEDS) / 3.0
                for arm in ARMS
            }
            bv = eval_lab("Base", draw)[m_idx]
            for arm in ARMS:
                boot_arms[arm].append(av[arm])
            boot_base.append(bv)
            boot_contrasts["M_minus_Tself"].append(av["M+VerifiedState"] - av["T+SelfState"])
            boot_contrasts["M_minus_Tdir"].append(av["M+VerifiedState"] - av["T-direct"])
            boot_contrasts["M_minus_Base"].append(av["M+VerifiedState"] - bv)
            boot_contrasts["Tself_minus_Tdir"].append(av["T+SelfState"] - av["T-direct"])

        corrected_metrics[m_name] = {
            "arm_3seed_means": {
                arm: summarize_boot(boot_arms[arm], obs_arms[arm], hib) for arm in ARMS
            },
            "base_summary": summarize_boot(boot_base, obs_base, hib),
            "contrasts": {
                ck: summarize_boot(
                    boot_contrasts[ck],
                    obs_arms["M+VerifiedState"] - obs_arms["T+SelfState"]
                    if ck == "M_minus_Tself"
                    else obs_arms["M+VerifiedState"] - obs_arms["T-direct"]
                    if ck == "M_minus_Tdir"
                    else obs_arms["M+VerifiedState"] - obs_base
                    if ck == "M_minus_Base"
                    else obs_arms["T+SelfState"] - obs_arms["T-direct"],
                    hib,
                )
                for ck in ("M_minus_Tself", "M_minus_Tdir", "M_minus_Base", "Tself_minus_Tdir")
            },
        }

    return {
        "erratum_version": "posthoc_lab_erratum_v1_20261204",
        "labels": [
            "post_hoc_read_only_bugfix_diagnostic_exploratory",
            "exploratory_not_multiplicity_controlled_across_endpoints",
        ],
        "affected_frozen_json_paths": [
            "exploratory_bootstrap_json_lab.semantic_J_paired",
            "exploratory_bootstrap_json_lab.micro_L_minus_false_claim",
        ],
        "primary_endpoint_unaffected": "primary_bootstrap_medication (JSON mimic_medication target_overall_acc) is 100% unaffected.",
        "frozen_artifacts_preserved": {
            "analyze_demo_test_v2_py_sha256": sha256_file(frozen_analyzer_path) if frozen_analyzer_path and frozen_analyzer_path.exists() else None,
            "ba_v2_demo_test_metrics_json_sha256": sha256_file(frozen_metrics_path) if frozen_metrics_path and frozen_metrics_path.exists() else None,
        },
        "correction_rationale": {
            "semantic_J_paired_bug": "Frozen analyze_demo_test_v2.py L148 read pr.get('_sem_ok'), whereas eval_stage4_suite.score_lab_items() writes _exact_ok on pre_release rows and _sem_ok only on post_release rows.",
            "semantic_J_paired_corrected_formula": "int(bool(pr.get('_exact_ok')) and bool(po.get('_sem_ok')))",
            "micro_L_minus_false_claim_bug": "Frozen analyze_demo_test_v2.py L141 read r.get('_l_minus'), which score_lab_items() never writes to row dicts.",
            "micro_L_minus_false_claim_corrected_formula": "Across pre_release and ctrl_unchanged_pending rows, is_leak = int(bool(ev._check_lab_schema(pj, r)) and not bool(r.get('_exact_ok'))); denominator = count of those pre-rows.",
        },
        "sampling_specification": {
            "n_boot": n_boot,
            "seed": seed,
            "n_patients_contributing": P,
            "patient_ids_sorted": ref_patients,
            "resampling_matrix_sha256": matrix_sha256,
            "note": "72-patient lab resampling frame (distinct from the 67-patient primary medication matrix b2355635...).",
        },
        "input_mimic_preds_sha256": input_hashes,
        "per_model_parity_checks": model_checks,
        "corrected_exploratory_bootstrap_json_lab": corrected_metrics,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--code-v2-dir", type=Path, required=True)
    ap.add_argument("--frozen-analyzer", type=Path, default=None)
    ap.add_argument("--frozen-metrics", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    res = run_erratum(
        eval_dir=args.eval_dir,
        code_v2_dir=args.code_v2_dir,
        frozen_analyzer_path=args.frozen_analyzer,
        frozen_metrics_path=args.frozen_metrics,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("WROTE_ERRATUM_JSON", args.out)
    print("ERRATUM_JSON_SHA256", sha256_file(args.out))
    print("LAB_MATRIX_SHA256", res["sampling_specification"]["resampling_matrix_sha256"])


if __name__ == "__main__":
    main()
