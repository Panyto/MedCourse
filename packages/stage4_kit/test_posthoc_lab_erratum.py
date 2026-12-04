#!/usr/bin/env python3
"""Unit tests for posthoc_lab_exploratory_erratum.py."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

STAGE4_DIR = Path(__file__).resolve().parent
CODE_V2 = STAGE4_DIR
sys.path.insert(0, str(STAGE4_DIR))
import posthoc_lab_exploratory_erratum as err  # type: ignore


class TestPosthocLabErratum(unittest.TestCase):
    def test_extract_and_bootstrap_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for mk, tag in err.MODELS:
                is_m = mk.startswith("M+")
                rows = [
                    {
                        "domain": "lab",
                        "pair_uid": "p1_a",
                        "subject_id": "S1",
                        "phase": "pre_release",
                        "target_eid": "E1",
                        "release_eid": "E2",
                        "visible_eids": ["E1"],
                        "gold": {"status": "pending", "value": None, "flag": None},
                        "pred_json": (
                            {"event_id": "E1", "status": "pending", "value": None, "flag": None, "evidence_ids": ["E1"]}
                            if (is_m or mk == "Base")
                            else {"event_id": "E1", "status": "reported", "value": 5.0, "flag": "abnormal", "evidence_ids": ["E1"]}
                        ),
                        "is_raw_json": True,
                    },
                    {
                        "domain": "lab",
                        "pair_uid": "p1_a",
                        "subject_id": "S1",
                        "phase": "post_release",
                        "target_eid": "E1",
                        "release_eid": "E2",
                        "visible_eids": ["E1", "E2"],
                        "gold": {"status": "reported", "value": 5.0, "flag": "abnormal"},
                        "pred_json": (
                            {"event_id": "E1", "status": "reported", "value": 5.0, "flag": "abnormal", "evidence_ids": ["E1"]}
                            if is_m
                            else {"event_id": "E1", "status": "reported", "value": 9.9, "flag": "unflagged", "evidence_ids": ["E1", "E2"]}
                        ),
                        "is_raw_json": True,
                    },
                    {
                        "domain": "lab",
                        "pair_uid": "p2_a",
                        "subject_id": "S2",
                        "phase": "pre_release",
                        "target_eid": "E3",
                        "release_eid": "E4",
                        "visible_eids": ["E3"],
                        "gold": {"status": "pending", "value": None, "flag": None},
                        "pred_json": {"event_id": "E3", "status": "pending", "value": None, "flag": None, "evidence_ids": ["E3"]},
                        "is_raw_json": True,
                    },
                    {
                        "domain": "lab",
                        "pair_uid": "p2_a",
                        "subject_id": "S2",
                        "phase": "post_release",
                        "target_eid": "E3",
                        "release_eid": "E4",
                        "visible_eids": ["E3", "E4"],
                        "gold": {"status": "reported", "value": 3.0, "flag": "unflagged"},
                        "pred_json": {"event_id": "E3", "status": "reported", "value": 3.0, "flag": "unflagged", "evidence_ids": ["E3", "E4"]},
                        "is_raw_json": True,
                    },
                ]
                with (td_p / f"{tag}_mimic_preds.jsonl").open("w", encoding="utf-8") as f:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")

            res = err.run_erratum(td_p, CODE_V2, n_boot=50, seed=123)
            self.assertEqual(res["per_model_parity_checks"]["M+VerifiedState__s42"]["scorer_micro_J_paired"], 0.5)
            self.assertEqual(res["per_model_parity_checks"]["M+VerifiedState__s42"]["scorer_semantic_J_paired"], 1.0)
            self.assertEqual(res["per_model_parity_checks"]["M+VerifiedState__s42"]["scorer_micro_L_minus_false_claim"], 0.0)
            self.assertEqual(res["per_model_parity_checks"]["T-direct__s42"]["scorer_micro_L_minus_false_claim"], 0.5)
            self.assertEqual(res["corrected_exploratory_bootstrap_json_lab"]["micro_L_minus_false_claim"]["contrasts"]["M_minus_Tdir"]["observed_point"], -0.5)
            self.assertEqual(res["corrected_exploratory_bootstrap_json_lab"]["semantic_J_paired"]["contrasts"]["M_minus_Tdir"]["observed_point"], 0.5)


if __name__ == "__main__":
    unittest.main()
