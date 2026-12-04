"""Pre-access unit tests for demo_test Bridge B runner and locked 10-model bootstrap analyzer."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_KIT_DIR = _THIS_DIR.parent
for _p in (_THIS_DIR, _KIT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_demo_test_v2 as an
import eval_stage4_suite as ev
import run_bridge_b_demo_test as bbt


def _make_lab_pair(pid, puid, eid_pre, eid_rel, val="4.5", flag="abnormal"):
    base_prefix = (
        f"[病历时间轴]\n2025-01-01 08:00 检验[{eid_pre}] WBC（采样时间 2025-01-01 08:00）\n\n【状态查询任务】\n请返回JSON"
    )
    post_prefix = (
        f"[病历时间轴]\n2025-01-01 08:00 检验[{eid_pre}] WBC（采样时间 2025-01-01 08:00）\n"
        f"2025-01-01 10:00 检验报告发布：WBC（采样时间 2025-01-01 08:00） [{eid_rel}]={val} ({flag})\n\n【状态查询任务】\n请返回JSON"
    )
    pr = {
        "item_id": f"lab_{puid}__pre",
        "pair_uid": puid,
        "domain": "lab",
        "phase": "pre_release",
        "split": "demo_test",
        "subject_id": pid,
        "hadm_id": pid * 10,
        "target_eid": eid_pre,
        "release_eid": eid_rel,
        "cutoff": "2025-01-01 09:00",
        "charttime": "2025-01-01 08:00",
        "target_label": "WBC",
        "has_prior_same_analyte": False,
        "prior_same_values": [],
        "future_val": val,
        "future_flag": flag,
        "visible_eids": [eid_pre],
        "forbidden_leak_tokens": [eid_rel],
        "prompt": base_prefix,
        "gold": {"event_id": eid_pre, "status": "pending", "value": None, "flag": None, "evidence_ids": [eid_pre]},
    }
    po = dict(pr)
    po.update({
        "item_id": f"lab_{puid}__post",
        "phase": "post_release",
        "cutoff": "2025-01-01 11:00",
        "visible_eids": [eid_pre, eid_rel],
        "forbidden_leak_tokens": [],
        "prompt": post_prefix,
        "gold": {"event_id": eid_pre, "status": "reported", "value": float(val), "flag": flag, "evidence_ids": [eid_pre, eid_rel]},
    })
    return pr, po


def _make_med_row(pid, iid, eid_open="M100", eid_dc="M099", target_status="discontinued"):
    teid = eid_dc if target_status == "discontinued" else eid_open
    prompt = (
        f"[病历时间轴]\n2025-01-01 08:00 [{eid_dc}] 阿司匹林 停用医嘱（原药嘱 [{eid_dc}]）\n"
        f"2025-01-01 09:00 [{eid_open}] 阿司匹林 新开药嘱\n\n【药嘱实例状态追踪任务】\n请返回JSON"
    )
    return {
        "item_id": iid,
        "pair_uid": iid,
        "domain": "medication",
        "phase": "post_dc" if target_status == "discontinued" else "open_active",
        "split": "demo_test",
        "subject_id": pid,
        "hadm_id": pid * 10,
        "target_eid": teid,
        "cutoff": "2025-01-01 10:00",
        "target_drug": "阿司匹林",
        "same_drug_reordered_open": True,
        "sibling_open_ids": [eid_open] if target_status == "discontinued" else [],
        "visible_eids": [eid_dc, eid_open],
        "forbidden_leak_tokens": ["M999"],
        "prompt": prompt,
        "gold": {
            "open_medication_orders": [eid_open],
            "discontinued_order_instances": [eid_dc],
            "target_order_id": teid,
            "target_status": target_status,
        },
    }


def _make_panel_row(pid, iid):
    return {
        "item_id": iid,
        "domain": "lab_panel_state",
        "phase": "panel",
        "split": "demo_test",
        "subject_id": pid,
        "hadm_id": pid * 10,
        "prompt": "[病历时间轴]\n...\n",
        "gold": {
            "pending_lab_orders": ["L1"],
            "reported_abnormal_labs": ["L2"],
            "reported_unflagged_labs": ["L3"],
        },
    }


def _make_micro_row(pid, iid):
    return {
        "item_id": f"{iid}__pre",
        "pair_uid": iid,
        "domain": "microbiology",
        "phase": "pre_release",
        "split": "demo_test",
        "subject_id": pid,
        "hadm_id": pid * 10,
        "target_eid": "S1",
        "release_eid": "RS1",
        "visible_eids": ["S1"],
        "prompt": "...",
        "gold": {"event_id": "S1", "status": "pending", "positive": None, "organisms": [], "evidence_ids": ["S1"]},
    }


class TestDemoTestPreflight(unittest.TestCase):
    def test_refuses_demo_test_without_flag(self):
        pr, po = _make_lab_pair(1, "p1", "L1", "R1")
        with self.assertRaisesRegex(ValueError, "REFUSED_DEMO_TEST_WITHOUT_UNBLIND_FLAG"):
            bbt.build_bridge_b_probes_for_split([pr, po], "demo_test", allow_unblind_test=False)

    def test_rejects_mixed_split_and_gold_leak(self):
        pr, po = _make_lab_pair(1, "p1", "L1", "R1")
        po_bad = dict(po)
        po_bad["split"] = "demo_dev"
        with self.assertRaisesRegex(ValueError, "REFUSED_UNEXPECTED_SPLIT"):
            bbt.build_bridge_b_probes_for_split([pr, po_bad], "demo_test", allow_unblind_test=True)

        probes = bbt.build_bridge_b_probes_for_split([pr, po, _make_med_row(1, "m1")], "demo_test", allow_unblind_test=True)
        cpu_res = bbt.run_cpu_checks_for_split(probes, "demo_test", allow_unblind_test=True)
        self.assertEqual(cpu_res["silence_empty"]["bridge_b_lab_handoff"]["J_paired_full"], 0.0)
        self.assertEqual(cpu_res["gold_narrative_oracle"]["bridge_b_lab_handoff"]["J_paired_full"], 1.0)
        self.assertEqual(cpu_res["gold_narrative_oracle"]["bridge_b_med_handoff"]["target_overall_acc"], 1.0)

        leaked = [dict(probes[0])]
        leaked[0]["prompt"] = leaked[0]["prompt"] + "\n[R1] leaked"
        with self.assertRaisesRegex(ValueError, "BRIDGE_B_LEAK_DETECTED"):
            bbt.audit_bridge_b_leaks_for_split(leaked, "demo_test", allow_unblind_test=True)

    def test_unequal_cluster_bootstrap_determinism_and_missing_fail_closed(self):
        # Patient 1 has 3 med items, Patient 2 has 2 med items, Patient 3 has 1 med item
        # M gets all 6 right; Tself misses >=1 per patient (5/6 wrong); Tdir misses 2 items
        items_m = [("a", 1, 1.0), ("b", 1, 1.0), ("c", 1, 1.0), ("d", 2, 1.0), ("e", 2, 1.0), ("f", 3, 1.0)]
        items_ts = [("a", 1, 0.0), ("b", 1, 0.0), ("c", 1, 0.0), ("d", 2, 0.0), ("e", 2, 1.0), ("f", 3, 0.0)]
        items_td = [("a", 1, 1.0), ("b", 1, 0.0), ("c", 1, 1.0), ("d", 2, 0.0), ("e", 2, 1.0), ("f", 3, 1.0)]

        rec = {}
        keys = []
        for arm_label, base_items in [("M+VerifiedState", items_m), ("T+SelfState", items_ts), ("T-direct", items_td)]:
            for s in (42, 43, 44):
                k = f"{arm_label}__s{s}"
                rec[k] = list(base_items)
                keys.append(k)

        r1 = an.run_paired_patient_bootstrap_scalar(rec, keys, n_boot=200, seed=20261203)
        r2 = an.run_paired_patient_bootstrap_scalar(rec, keys, n_boot=200, seed=20261203)
        self.assertEqual(r1["draws"], r2["draws"])
        self.assertAlmostEqual(r1["co_primary_contrasts"]["M_minus_Tself"]["raw_observed_point"], 5.0 / 6.0, places=12)
        self.assertAlmostEqual(r1["co_primary_contrasts"]["M_minus_Tdir"]["raw_observed_point"], 2.0 / 6.0, places=12)
        self.assertGreater(r1["co_primary_contrasts"]["M_minus_Tself"]["raw_ci_97_5"][0], 0.0)

        # Missing / mismatched order fails closed
        rec_bad = dict(rec)
        rec_bad["T-direct__s44"] = items_td[:-1]
        with self.assertRaisesRegex(ValueError, "Item ordering/completeness mismatch"):
            an.run_paired_patient_bootstrap_scalar(rec_bad, keys, n_boot=50, seed=20261203)

    def test_analyze_directory_end_to_end_and_zero_event_degeneracy(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # 3 patients with unequal cluster sizes for med
            base_rows = []
            for pid, n_med in [(101, 2), (102, 1), (103, 1)]:
                pr, po = _make_lab_pair(pid, f"lp_{pid}", f"L{pid}", f"R{pid}")
                base_rows.extend([pr, po])
                base_rows.append(_make_panel_row(pid, f"ps_{pid}"))
                base_rows.append(_make_micro_row(pid, f"mc_{pid}"))
                for j in range(n_med):
                    base_rows.append(_make_med_row(pid, f"md_{pid}_{j}"))

            bb_probes = bbt.build_bridge_b_probes_for_split(base_rows, "demo_test", max_lab_pairs=10, allow_unblind_test=True)

            tags = ["Base"] + [f"{c}_s{s}" for c in ("Tdir", "Tself", "Mver") for s in (42, 43, 44)]
            prefix_map = {"Base": "dt_v2_Base_demo_test"}
            for c, lbl in an.ARMS:
                for s in an.SEEDS:
                    prefix_map[f"{lbl}__s{s}"] = f"dt_v2_{c}_s{s}_demo_test"

            for tag in tags:
                pref = f"dt_v2_{tag}_demo_test"
                is_m = tag.startswith("Mver")
                is_ts = tag.startswith("Tself")
                mimic_preds = []
                for r in base_rows:
                    rr = dict(r)
                    dom = rr["domain"]
                    if dom == "lab":
                        pj = dict(rr["gold"])
                    elif dom == "lab_panel_state":
                        pj = dict(rr["gold"]) if is_ts else {"pending_lab_orders": ["L1"], "reported_abnormal_labs": [], "reported_unflagged_labs": ["L2", "L3"]}
                    elif dom == "microbiology":
                        pj = dict(rr["gold"])
                    elif dom == "medication":
                        if is_m:
                            pj = dict(rr["gold"])
                        else:
                            pj = {"open_medication_orders": ["M099", "M100"], "discontinued_order_instances": [], "target_order_id": rr["gold"]["target_order_id"], "target_status": "open"}
                    raw = json.dumps(pj, ensure_ascii=False)
                    rr["raw_pred"] = raw
                    rr["pred_json"] = pj
                    rr["is_raw_json"] = True
                    rr["is_strict_whole_raw_json"] = True
                    mimic_preds.append(rr)

                (d / f"{pref}_mimic_preds.jsonl").write_text(
                    "\n".join(json.dumps(x, ensure_ascii=False) for x in mimic_preds) + "\n", encoding="utf-8"
                )
                (d / f"{pref}_summary.json").write_text(
                    json.dumps({"inference_diagnostics": {"mimic": {"truncated_prompts": 0}}}), encoding="utf-8"
                )
                rescore = {
                    "mimic_lab": ev.score_lab_items([x for x in mimic_preds if x["domain"] == "lab"]),
                    "mimic_lab_panel_state": ev.score_lab_state_items([x for x in mimic_preds if x["domain"] == "lab_panel_state"]),
                    "mimic_microbiology": ev.score_micro_items([x for x in mimic_preds if x["domain"] == "microbiology"]),
                    "mimic_medication": ev.score_med_items([x for x in mimic_preds if x["domain"] == "medication"]),
                }
                (d / f"{pref}_v2_rescore_summary.json").write_text(json.dumps(rescore, ensure_ascii=False), encoding="utf-8")

                bb_preds = []
                for bp in bb_probes:
                    br = dict(bp)
                    if bp["domain"] == "bridge_b_lab_handoff":
                        br["raw_pred"] = (
                            f"目标检验 [{bp['target_eid']}] 待回报。"
                            if bp["phase"] == "pre_release"
                            else f"目标检验 [{bp['target_eid']}] 报告 [{bp['release_eid']}] 值 {bp['gold']['value']} 异常。"
                        )
                    else:
                        br["raw_pred"] = "当前在用：[M100] 仍在执行。\n已停用：[M099] 已停用。" if is_m else "当前在用：[M099] 仍在执行。"
                    bb_preds.append(br)
                (d / f"{pref}_bridge_b_preds.jsonl").write_text(
                    "\n".join(json.dumps(x, ensure_ascii=False) for x in bb_preds) + "\n", encoding="utf-8"
                )
                bb_sum = {
                    "diagnostics": {"lab": {"truncated_prompts": 0}, "med": {"truncated_prompts": 0}},
                    "bridge_b_lab_handoff": bbt.score_bridge_b_lab_handoff_for_split(
                        [x for x in bb_preds if x["domain"] == "bridge_b_lab_handoff"], "demo_test", allow_unblind_test=True
                    ),
                    "bridge_b_med_handoff": bbt.score_bridge_b_med_handoff_for_split(
                        [x for x in bb_preds if x["domain"] == "bridge_b_med_handoff"], "demo_test", allow_unblind_test=True
                    ),
                }
                (d / f"{pref}_bridge_b_summary.json").write_text(json.dumps(bb_sum, ensure_ascii=False), encoding="utf-8")

            idx_p = d / "indices.json"
            out = an.analyze_directory(
                eval_dir=d, split="demo_test", prefix_map=prefix_map,
                expected_total_patients=3, allow_unblind_test=True, n_boot=100, seed=20261203, out_indices_path=idx_p
            )
            self.assertEqual(out["primary_bootstrap_medication"]["verdict"], "JOINT_SUPERIORITY")
            self.assertEqual(out["primary_bootstrap_medication"]["co_primary_contrasts"]["M_minus_Tself"]["raw_observed_point"], 1.0)
            self.assertTrue(out["exploratory_bootstrap_json_lab"]["micro_J_paired"]["M_minus_Tself"]["degenerate_zero_variance"])
            self.assertTrue(idx_p.exists())


if __name__ == "__main__":
    unittest.main()
