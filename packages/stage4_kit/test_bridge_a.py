#!/usr/bin/env python3
"""Unit tests for controlled Bridge A builder and dual-task LoRA trainer."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bridge_a_builder as ba
import generate_bridge_a_self_state as gbss
import train_bridge_a_lora as tba


class DummyLoss:
    def __init__(self, val: float):
        self.val = float(val)
        self.backward_val = 0.0

    def __truediv__(self, other: float):
        out = DummyLoss(self.val / float(other))
        out._root = self
        out._scale = 1.0 / float(other)
        return out

    def __rmul__(self, other: float):
        out = DummyLoss(float(other) * self.val)
        out._root = self
        out._scale = float(other)
        return out

    def __mul__(self, other: float):
        return self.__rmul__(other)

    def detach(self):
        return self.val

    def backward(self):
        cur = self
        scale = 1.0
        while hasattr(cur, "_root"):
            scale *= cur._scale
            cur = cur._root
        cur.backward_val = scale


class TestBridgeA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = ba.build_bridge_a_dataset()

    def test_01_counts_and_five_snapshots(self):
        audit = ba.audit_bridge_a(self.ds)
        self.assertEqual(audit["train_trajectories"], 240)
        self.assertEqual(audit["val_trajectories"], 80)
        self.assertEqual(audit["final_train"], 880)
        self.assertEqual(audit["final_val"], 296)
        self.assertEqual(audit["state_train"], 1200)
        self.assertEqual(audit["state_val"], 400)
        for sp, dom_exp in [("train", {"lab": 120, "med": 60, "micro": 30, "panel": 30}), ("val", {"lab": 40, "med": 20, "micro": 10, "panel": 10})]:
            by_dom = {}
            for x in self.ds[f"state_{sp}"]:
                d = {"lab_panel_state": "panel", "medication": "med", "microbiology": "micro"}.get(x["domain"], x["domain"])
                by_dom.setdefault(d, set()).add(x["trajectory_id"])
            self.assertEqual({k: len(v) for k, v in by_dom.items()}, dom_exp)

    def test_02_disjoint_entities_and_templates(self):
        tr_prompts = {x["user"] for x in self.ds["final_train"] + self.ds["state_train"]}
        va_prompts = {x["user"] for x in self.ds["final_val"] + self.ds["state_val"]}
        self.assertEqual(len(tr_prompts & va_prompts), 0)
        tr_drugs = {x.get("target_drug") for x in self.ds["final_train"] if x.get("target_drug")}
        va_drugs = {x.get("target_drug") for x in self.ds["final_val"] if x.get("target_drug")}
        self.assertEqual(len(tr_drugs & va_drugs), 0)
        tr_lbls = {x.get("target_label") for x in self.ds["final_train"] if x.get("target_label")}
        va_lbls = {x.get("target_label") for x in self.ds["final_val"] if x.get("target_label")}
        self.assertEqual(len(tr_lbls & va_lbls), 0)

    def test_03_zero_pointer_crutches_and_zero_future_leaks(self):
        for r in self.ds["final_train"] + self.ds["final_val"] + self.ds["state_train"] + self.ds["state_val"]:
            self.assertNotIn("对应 [", r["user"])
            self.assertNotIn("releases=", r["user"])
            if r["domain"] in ("lab", "microbiology") and r.get("phase") == "post_release":
                self.assertTrue("采样时间" in r["user"] or "送检时间" in r["user"])
        bad_ds = {"final_train": [dict(self.ds["final_train"][0])], "final_val": list(self.ds["final_val"]), "state_train": list(self.ds["state_train"]), "state_val": list(self.ds["state_val"])}
        bad_ds["final_train"][0]["user"] += "\n对应 [L800001]"
        with self.assertRaises(ValueError):
            ba.audit_bridge_a(bad_ds)

    def test_04_unflagged_not_normal_and_all_transitions(self):
        audit = ba.audit_bridge_a(self.ds)
        self.assertGreater(audit["unflagged_supervision_count"], 50)
        for r in self.ds["final_train"] + self.ds["final_val"] + self.ds["state_train"] + self.ds["state_val"]:
            self.assertNotIn('"flag": "normal"', r["assistant"])
        bad_ds = {"final_train": [dict(self.ds["final_train"][0])], "final_val": list(self.ds["final_val"]), "state_train": list(self.ds["state_train"]), "state_val": list(self.ds["state_val"])}
        bad_ds["final_train"][0]["assistant"] = '{"flag": "normal"}'
        with self.assertRaises(ValueError):
            ba.audit_bridge_a(bad_ds)

    def test_05_gold_json_schema_and_self_state_unlabeled(self):
        for r in self.ds["final_train"] + self.ds["final_val"]:
            obj = json.loads(r["assistant"])
            self.assertEqual(obj, r["gold"])
            if r["domain"] == "lab_panel_state":
                p, a, u = set(obj["pending_lab_orders"]), set(obj["reported_abnormal_labs"]), set(obj["reported_unflagged_labs"])
                self.assertEqual(len(p & a) + len(p & u) + len(a & u), 0)
                self.assertEqual(p | a | u, set(r["visible_lab_eids"]))
            elif r["domain"] == "medication":
                op, dc = set(obj["open_medications"] if "open_medications" in obj else obj["open_medication_orders"]), set(obj["discontinued_order_instances"])
                self.assertEqual(len(op & dc), 0)
                self.assertIn(obj["target_order_id"], op | dc)
        for r in self.ds["state_train"] + self.ds["state_val"]:
            self.assertLess(len(r["assistant"]), 3200)
            st_obj = json.loads(r["assistant"])
            for lst_k in ("pending_orders", "open_medications", "discontinued_medications"):
                self.assertTrue(all(isinstance(x, str) for x in st_obj[lst_k]))
            for rr in st_obj["reported_results"]:
                self.assertIn("event_id", rr)
                self.assertIn("release_id", rr)
                self.assertNotIn("label", rr)
        for sp in ("train", "val"):
            for r in self.ds[f"self_prompts_{sp}"]:
                self.assertNotIn("assistant", r)
                self.assertNotIn("gold", r)
                self.assertIn("user", r)

    def test_06_dual_task_loss_and_equal_primary_schedule(self):
        f_items = [{"resp_len": 10, "val": 20.0}, {"resp_len": 30, "val": 60.0}]
        s_items = [{"resp_len": 20, "val": 80.0}, {"resp_len": 20, "val": 40.0}]
        losses = []

        def fwd(it):
            dl = DummyLoss(it["val"])
            losses.append(dl)
            return dl

        tot_m, lf_m, ls_m = tba.compute_dual_task_loss(f_items, s_items, fwd, aux_weight=0.25, backward_fn=True)
        # L_final = (20+60)/(10+30) = 2.0; L_state = (80+40)/(20+20) = 3.0; L_tot = 2.0 + 0.25*3.0 = 2.75
        self.assertAlmostEqual(lf_m, 2.0, places=6)
        self.assertAlmostEqual(ls_m, 3.0, places=6)
        self.assertAlmostEqual(tot_m, 2.75, places=6)
        self.assertAlmostEqual(losses[0].backward_val, 1.0 / 40.0, places=6)
        self.assertAlmostEqual(losses[2].backward_val, 0.25 / 40.0, places=6)

        tot_t, lf_t, ls_t = tba.compute_dual_task_loss(f_items, s_items, fwd, aux_weight=0.0, backward_fn=False)
        self.assertAlmostEqual(lf_t, 2.0, places=6)
        self.assertAlmostEqual(ls_t, 0.0, places=6)
        self.assertAlmostEqual(tot_t, 2.0, places=6)

        b1 = tba.plan_primary_batches(715, 8, 3, seed=42)
        b2 = tba.plan_primary_batches(715, 8, 3, seed=42)
        self.assertEqual(b1, b2)

    def test_07_transitions_hold_resume_and_variable_lengths(self):
        for sp in ("train", "val"):
            f_rows = self.ds[f"final_{sp}"]
            trans = {r["transition_type"] for r in f_rows}
            self.assertEqual(
                trans,
                {
                    "pre_release",
                    "distractor_unrelated_release",
                    "post_release",
                    "unchanged_reported",
                    "pre_dc_open",
                    "same_drug_sibling",
                    "panel_3way_partition",
                    "format_preservation_pending",
                    "format_preservation_reported",
                },
            )
            phases = {r["phase"] for r in f_rows}
            self.assertIn("ctrl_unchanged_pending", phases)
            self.assertIn("ctrl_unchanged_reported", phases)
            med_rows = [r for r in f_rows if r["domain"] == "medication"]
            self.assertTrue(any("暂停医嘱 (Hold)" in r["user"] and "恢复医嘱 (Resume)" in r["user"] for r in med_rows))
            # Check resumed Hold/Resume order stays open when queried after Resume
            resumed_open = [
                r for r in med_rows
                if r["phase"] == "pre_dc_open" and r["gold"]["target_status"] == "open"
                and f"[{r['target_eid']}]" in r["user"]
            ]
            self.assertGreater(len(resumed_open), 0)
            for dom in ("lab", "medication", "lab_panel_state"):
                lcs = [r["n_timeline_lines"] for r in f_rows if r["domain"] == dom]
                self.assertLess(min(lcs), max(lcs))

    def test_08_self_state_filter_syntactic_only(self):
        prompts = self.ds["self_prompts_train"][:5]
        raw_preds = [
            # Valid compact 5-key syntax with deliberately WRONG/HALLUCINATED content -> MUST be kept unedited!
            json.dumps({
                "cutoff": "1999-01-01 00:00",
                "pending_orders": ["L999999"],
                "reported_results": [{"event_id": "L888888", "release_id": "R888888", "value": 999.0, "flag": "wrong_flag"}],
                "open_medications": ["M000001"],
                "discontinued_medications": [],
            }, ensure_ascii=False),
            # Invalid JSON -> rejected parse
            "{not valid json",
            # Missing required key -> rejected schema
            json.dumps({"cutoff": "2191-01-01 10:00", "pending_orders": []}),
            # Wrong container type -> rejected schema
            json.dumps({
                "cutoff": "2191-01-01 10:00",
                "pending_orders": "should_be_list",
                "reported_results": [],
                "open_medications": [],
                "discontinued_medications": [],
            }),
            # Nested dict inside pending_orders (must be pure str IDs) -> rejected schema
            json.dumps({
                "cutoff": "2191-01-01 10:00",
                "pending_orders": [{"event_id": "L800001"}],
                "reported_results": [],
                "open_medications": [],
                "discontinued_medications": [],
            }),
        ]
        kept, stats = gbss.filter_self_state_predictions(prompts, raw_preds)
        self.assertEqual(stats["n_prompts"], 5)
        self.assertEqual(stats["n_kept"], 1)
        self.assertEqual(stats["n_rejected_parse"], 1)
        self.assertEqual(stats["n_rejected_schema"], 3)
        self.assertFalse(kept[0]["verified_against_oracle"])
        self.assertIn("1999-01-01 00:00", kept[0]["assistant"])
        self.assertIn("system", kept[0])
        self.assertIn("user", kept[0])
        self.assertEqual(kept[0]["is_replay"], False)

    def test_09_unique_label_timestamp_and_matched_alignment(self):
        # Inject duplicate (label, timestamp) into a lab final item -> audit MUST raise ValueError
        dup_line = "[L999111] 2191-01-01 08:15 采集检验标本：血清前白蛋白（血清标本）"
        bad_ds = {
            "final_train": [dict(self.ds["final_train"][0])],
            "final_val": list(self.ds["final_val"]),
            "state_train": list(self.ds["state_train"]),
            "state_val": list(self.ds["state_val"]),
        }
        bad_ds["final_train"][0]["user"] += f"\n{dup_line}\n{dup_line}"
        with self.assertRaises(ValueError):
            ba.audit_bridge_a(bad_ds)

        # Verify align_verified_state_to_self_state keeps exact (trajectory_id, snapshot_idx) subset & order
        ver_sub = self.ds["state_train"][:5]
        self_sub = [ver_sub[3], ver_sub[1]]
        matched = gbss.align_verified_state_to_self_state(ver_sub, self_sub)
        self.assertEqual([(m["trajectory_id"], m["snapshot_idx"]) for m in matched], [(ver_sub[3]["trajectory_id"], ver_sub[3]["snapshot_idx"]), (ver_sub[1]["trajectory_id"], ver_sub[1]["snapshot_idx"])])

    def test_10_state_prompt_no_dummy_placeholders(self):
        forbidden = ['"value": 1.2', "M123456", "M654321", '"open_medications": ["M..."]', '"pending_orders": ["L..."]']
        for r in self.ds["self_prompts_train"] + self.ds["self_prompts_val"] + self.ds["state_train"] + self.ds["state_val"]:
            u = r["user"]
            for bad in forbidden:
                self.assertNotIn(bad, u)
            self.assertIn('"open_medications": []', u)
            self.assertIn("严禁凭空编造", u)

    def test_11_v2_lab_prior_burst_counterfactuals_and_pools(self):
        self.assertEqual(len(ba.TRAIN_LABS), 24)
        self.assertEqual(len(ba.VAL_LABS), 18)
        tr_names = {x[0] for x in ba.TRAIN_LABS}
        va_names = {x[0] for x in ba.VAL_LABS}
        self.assertEqual(len(tr_names), 24)
        self.assertEqual(len(va_names), 18)
        self.assertEqual(len(tr_names & va_names), 0)

        for sp, exp_priors in [("train", {0: 6, 1: 24, 2: 72, 3: 18}), ("val", {0: 2, 1: 8, 2: 24, 3: 6})]:
            lab_rows = [r for r in self.ds[f"final_{sp}"] if r["domain"] == "lab"]
            by_traj = {}
            for r in lab_rows:
                by_traj.setdefault(r["trajectory_id"], []).append(r)
            prior_hist = {0: 0, 1: 0, 2: 0, 3: 0}
            strata_phases = {}
            for tid, rows in by_traj.items():
                pr = rows[0]["n_prior_same"]
                bb = rows[0]["burst_bin"]
                prior_hist[pr] += 1
                s = strata_phases.setdefault((pr, bb), set())
                for x in rows:
                    s.add(x["gold"]["status"])
            self.assertEqual(prior_hist, exp_priors)
            for key, sts in strata_phases.items():
                self.assertEqual(sts, {"pending", "reported"}, msg=f"Missing counterfactuals in {sp}:{key}")
            # Both short multi-prior and long low/0-prior timelines exist
            self.assertTrue(any(r["n_prior_same"] >= 2 and r["n_timeline_lines"] <= 20 for r in lab_rows))
            self.assertTrue(any(r["n_prior_same"] <= 1 and r["n_timeline_lines"] >= 22 for r in lab_rows))
            self.assertGreaterEqual(max(r["burst_size"] for r in lab_rows), 10)

    def test_12_v2_panel_8_to_18_and_state_consistency(self):
        for sp in ("train", "val"):
            panel_rows = [r for r in self.ds[f"final_{sp}"] if r["domain"] == "lab_panel_state"]
            sizes = {len(r["visible_lab_eids"]) for r in panel_rows}
            self.assertGreaterEqual(min(sizes), 8)
            self.assertLessEqual(max(sizes), 18)
            self.assertIn(18, sizes)
            self.assertIn(8, sizes)
            state_map = {(s["trajectory_id"], s["snapshot_idx"]): s["gold"] for s in self.ds[f"state_{sp}"]}
            for r in panel_rows:
                g = r["gold"]
                st = state_map[(r["trajectory_id"], r["snapshot_idx"])]
                self.assertEqual(g["pending_lab_orders"], sorted(st["pending_orders"]))
                self.assertEqual(g["reported_abnormal_labs"], sorted(x["event_id"] for x in st["reported_results"] if x["flag"] == "abnormal"))
                self.assertEqual(g["reported_unflagged_labs"], sorted(x["event_id"] for x in st["reported_results"] if x["flag"] == "unflagged"))

    def test_13_v2_format_preservation_non_k_and_scheduler_horizon(self):
        for sp, exp_n in [("train", 40), ("val", 16)]:
            fmt_rows = [r for r in self.ds[f"final_{sp}"] if r["domain"] == "format_preservation"]
            self.assertEqual(len(fmt_rows), exp_n)
            for r in fmt_rows:
                g = r["gold"]
                self.assertFalse(g["event_id"].startswith("K"))
                self.assertGreaterEqual(len(g["evidence_ids"]), 1)
                self.assertIn(g["event_id"], g["evidence_ids"])
                self.assertFalse(any(eid.startswith("K") for eid in g["evidence_ids"]))

        # Verify decoupled scheduler horizon: epochs=1 & scheduler_epochs=3 matches epochs=3 LR sequence exactly for step 0..steps_ep1-1
        lrs_ep3 = tba.compute_step_lrs(n_primary=1115, grad_accum=8, epochs=3, scheduler_epochs=3, lr=1.5e-4)
        lrs_ep1_h3 = tba.compute_step_lrs(n_primary=1115, grad_accum=8, epochs=1, scheduler_epochs=3, lr=1.5e-4)
        self.assertEqual(len(lrs_ep3), 420)
        self.assertEqual(len(lrs_ep1_h3), 140)
        self.assertEqual(lrs_ep1_h3, lrs_ep3[:140])

        # Verify filter_self_state_predictions reports per_domain stats
        prompts = self.ds["self_prompts_train"][:2]
        preds = [json.dumps({"cutoff": "x", "pending_orders": [], "reported_results": [], "open_medications": [], "discontinued_medications": []}), "bad"]
        kept, stats = gbss.filter_self_state_predictions(prompts, preds)
        self.assertEqual(len(kept), 1)
        self.assertEqual(stats["per_domain"]["lab"]["n_prompts"], 2)
        self.assertEqual(stats["per_domain"]["lab"]["n_kept"], 1)
        self.assertAlmostEqual(stats["per_domain"]["lab"]["kept_rate"], 0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
