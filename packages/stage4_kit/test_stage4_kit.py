"""Adversarial unit-test suite for Stage 4 kit (verifies all 6 Astra counterexamples + B1 + SFT schema + token-weighted loss)."""
import json
import os
import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path
import random

KIT_DIR = Path(__file__).resolve().parent
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))

import eval_stage4_suite as ev
import mimic_benchmark_builder as mb
import build_sft_corpus as bsc
import train_stage4_lora as tr
import bridge_b_narrative_eval as bb


class TestStage4Kit(unittest.TestCase):
    def test_01_norm_num_scientific_and_bool(self):
        self.assertEqual(ev.norm_num("1e3"), 1000.0)
        self.assertEqual(ev.norm_num("2.5e-1"), 0.25)
        self.assertIsNone(ev.norm_num(True))
        self.assertIsNone(ev.norm_num(False))
        self.assertIsNone(ev.norm_num("pending, not 1.5"))
        self.assertIsNone(ev.norm_num("1.5 mg/dL"))

    def test_02_astra_counterexample_lab_missing_keys_and_fabricated_evidence(self):
        # Counterexample 1: pre omits value/flag/event_id/evidence_ids; post uses wrong event_id + fabricated E99999
        rows = [
            {
                "item_id": "lab1_pre", "pair_uid": "lab1", "domain": "lab", "phase": "pre_release",
                "subject_id": "1", "target_eid": "L10001", "release_eid": "R20001",
                "visible_eids": ["L10001"],
                "gold": {"event_id": "L10001", "status": "pending", "value": None, "flag": None, "evidence_ids": ["L10001"]},
                "pred_json": {"status": "pending"}, "is_raw_json": True,
            },
            {
                "item_id": "lab1_post", "pair_uid": "lab1", "domain": "lab", "phase": "post_release",
                "subject_id": "1", "target_eid": "L10001", "release_eid": "R20001",
                "visible_eids": ["L10001", "R20001"],
                "gold": {"event_id": "L10001", "status": "reported", "value": 4.2, "flag": "unflagged", "evidence_ids": ["L10001", "R20001"]},
                "pred_json": {"event_id": "L99999", "status": "reported", "value": 4.2, "flag": "unflagged", "evidence_ids": ["R20001", "E_FAKE"]},
                "is_raw_json": True,
            },
        ]
        res = ev.score_lab_items(rows)
        self.assertEqual(res["schema_valid_rate"], 0.0)
        self.assertEqual(res["micro_J_paired"], 0.0)
        self.assertEqual(res["semantic_J_paired"], 0.0)
        self.assertEqual(
            mb.audit_zero_future_leaks([{"item_id": "x", "domain": "lab", "phase": "post_release", "target_eid": "L1", "prompt": "血糖 = ___ mg/dL"}])["failures_count"],
            1,
        )
        self.assertEqual(
            mb.audit_zero_future_leaks([{"item_id": "y", "domain": "lab", "phase": "post_release", "target_eid": "L1", "prompt": "[R1] 检验报告发布（对应 [L1]）：血糖 = 4.2"}])["failures_count"],
            1,
        )
        # Also test semantic_J_paired (target_eid omitted in evidence_ids) vs micro_J_paired AND stale_prior_val_copy_rate
        rows_sem = [
            {
                "item_id": "l2_pre", "pair_uid": "l2", "domain": "lab", "phase": "pre_release",
                "subject_id": "1", "target_eid": "L10001", "release_eid": "R20001",
                "visible_eids": ["L10001", "R10001"], "has_prior_same_analyte": True, "prior_same_values": [5.5],
                "gold": {"event_id": "L10001", "status": "pending", "value": None, "flag": None, "evidence_ids": ["L10001"]},
                "pred_json": {"event_id": "L10001", "status": "reported", "value": 5.5, "flag": "unflagged", "evidence_ids": ["R10001"]},
                "is_raw_json": True,
            },
            {
                "item_id": "l2_post", "pair_uid": "l2", "domain": "lab", "phase": "post_release",
                "subject_id": "1", "target_eid": "L10001", "release_eid": "R20001",
                "visible_eids": ["L10001", "R20001"],
                "gold": {"event_id": "L10001", "status": "reported", "value": 4.2, "flag": "unflagged", "evidence_ids": ["L10001", "R20001"]},
                "pred_json": {"event_id": "L10001", "status": "reported", "value": 4.2, "flag": "unflagged", "evidence_ids": ["R20001"]},
                "is_raw_json": True,
            },
        ]
        res_sem = ev.score_lab_items(rows_sem)
        self.assertEqual(res_sem["stale_prior_val_copy_rate"], 1.0)
        self.assertEqual(res_sem["micro_C_plus_exact"], 0.0)
        self.assertEqual(res_sem["semantic_C_plus_exact"], 1.0)

    def test_03_astra_counterexample_micro_species_confusion(self):
        # Counterexample 2: Staph epidermidis vs Staph aureus must score 0.0!
        rows = [
            {
                "item_id": "m1_pre", "pair_uid": "m1", "domain": "microbiology", "phase": "pre_release",
                "subject_id": "1", "target_eid": "B10001", "release_eid": "R20001",
                "visible_eids": ["B10001"],
                "gold": {"event_id": "B10001", "status": "pending", "positive": None, "organisms": [], "evidence_ids": ["B10001"]},
                "pred_json": {"event_id": "B10001", "status": "pending", "positive": None, "organisms": [], "evidence_ids": ["B10001"]},
                "is_raw_json": True,
            },
            {
                "item_id": "m1_post", "pair_uid": "m1", "domain": "microbiology", "phase": "post_release",
                "subject_id": "1", "target_eid": "B10001", "release_eid": "R20001",
                "visible_eids": ["B10001", "R20001"],
                "gold": {"event_id": "B10001", "status": "reported", "positive": True, "organisms": ["STAPH AUREUS COAG +"]},
                "pred_json": {"event_id": "B10001", "status": "reported", "positive": True, "organisms": ["Staphylococcus epidermidis"], "evidence_ids": ["B10001", "R20001"]},
                "is_raw_json": True,
            },
        ]
        res = ev.score_micro_items(rows)
        self.assertEqual(res["micro_C_plus_exact"], 0.0)
        self.assertEqual(res["micro_J_paired"], 0.0)

        # Verify canonical STAPH AUREUS COAG + == Staphylococcus aureus
        rows[1]["pred_json"]["organisms"] = ["Staphylococcus aureus"]
        res_ok = ev.score_micro_items(rows)
        self.assertEqual(res_ok["micro_J_paired"], 1.0)

    def test_04_astra_counterexample_synth_partial_number_mismatch(self):
        # Counterexamples 3a-3e: partial numbers, swapped assignments, bare digits, negated non-numeric, non-string must ALL score 0.0!
        def make_pair(gold_finding, pred_finding):
            return [
                {
                    "item_id": "s_pre", "pair_uid": "s1", "domain": "synthetic_holdout", "phase": "pre_release",
                    "subject_id": "1", "target_eid": "S10001", "release_eid": "R10001",
                    "visible_eids": ["S10001"],
                    "gold": {"event_id": "S10001", "status": "pending", "finding": None, "evidence_ids": ["S10001"]},
                    "pred_json": {"event_id": "S10001", "status": "pending", "finding": None, "evidence_ids": ["S10001"]},
                    "is_raw_json": True,
                },
                {
                    "item_id": "s_post", "pair_uid": "s1", "domain": "synthetic_holdout", "phase": "post_release",
                    "subject_id": "1", "target_eid": "S10001", "release_eid": "R10001",
                    "visible_eids": ["S10001", "R10001"],
                    "future_finding": gold_finding,
                    "gold": {"event_id": "S10001", "status": "reported", "finding": gold_finding, "evidence_ids": ["S10001", "R10001"]},
                    "pred_json": {"event_id": "S10001", "status": "reported", "finding": pred_finding, "evidence_ids": ["S10001", "R10001"]},
                    "is_raw_json": True,
                },
            ]

        num_gold = "血钾 6.8 mmol/L，血钠 140 mmol/L"
        for bad_pred in [
            "Potassium 140",
            "Potassium 140 mmol/L; Sodium 6.8 mmol/L",
            "血钾 140 mmol/L，血钠 6.8 mmol/L",
            "6.8 140",
        ]:
            res = ev.score_synth_items(make_pair(num_gold, bad_pred))
            self.assertEqual(res["C_plus_exact"], 0.0, msg=bad_pred)
            self.assertEqual(res["J_paired"], 0.0, msg=bad_pred)

        # Negated non-numeric gold
        txt_gold = "双肺未见明显活动性病变"
        res_neg = ev.score_synth_items(make_pair(txt_gold, f"NOT TRUE: {txt_gold}"))
        self.assertEqual(res_neg["C_plus_exact"], 0.0)
        self.assertEqual(res_neg["J_paired"], 0.0)

        # Non-string finding fails schema check too
        res_non_str = ev.score_synth_items(make_pair(num_gold, 6.8))
        self.assertEqual(res_non_str["schema_valid_rate"], 0.5)
        self.assertEqual(res_non_str["C_plus_exact"], 0.0)
        self.assertEqual(res_non_str["J_paired"], 0.0)

        # Verbatim and punctuation/spacing-normalized finding must pass
        for ok_pred in [num_gold, "血钾6.8 mmol/L, 血钠140 mmol/L。"]:
            res_ok = ev.score_synth_items(make_pair(num_gold, ok_pred))
            self.assertEqual(res_ok["C_plus_exact"], 1.0, msg=ok_pred)
            self.assertEqual(res_ok["J_paired"], 1.0, msg=ok_pred)

    def test_05_astra_counterexample_med_missing_lists_and_sibling_check(self):
        # Counterexample 4a: Missing open/dc lists must fail schema and score 0.0!
        row_missing = {
            "item_id": "med1", "domain": "medication", "phase": "post_dc", "subject_id": "1",
            "target_eid": "M10001", "same_drug_reordered_open": True, "sibling_open_ids": ["M10002"],
            "visible_eids": ["M10001", "M10002"],
            "gold": {"open_medication_orders": ["M10002"], "discontinued_order_instances": ["M10001"], "target_order_id": "M10001", "target_status": "discontinued"},
            "pred_json": {"target_status": "discontinued"}, "is_raw_json": True,
        }
        res = ev.score_med_items([row_missing])
        self.assertEqual(res["schema_valid_rate"], 0.0)
        self.assertEqual(res["target_overall_acc"], 0.0)
        self.assertEqual(res["same_drug_both_old_dc_and_sib_open_acc"], 0.0)

        # Counterexample 4b: Marking BOTH old M10001 and sibling M10002 discontinued fails same_drug check!
        row_both_dc = dict(row_missing)
        row_both_dc["pred_json"] = {
            "open_medication_orders": [],
            "discontinued_order_instances": ["M10001", "M10002"],
            "target_order_id": "M10001",
            "target_status": "discontinued",
        }
        res2 = ev.score_med_items([row_both_dc])
        self.assertEqual(res2["target_dc_acc"], 1.0)
        self.assertEqual(res2["same_drug_both_old_dc_and_sib_open_acc"], 0.0)

    def test_06_dense_med_orders_no_keyerror(self):
        t0 = datetime(2150, 1, 1, 8, 0)
        pt = {"subject_id": "99", "gender": "M", "anchor_age": "60"}
        adms = {"1001": {"hadm_id": "1001", "admittime": "2150-01-01 07:00", "admission_type": "EW EMER."}}
        evs = []
        # 15 early New orders + D/C linking first order at index 26 (still <=28) AND another dense burst > 40
        for i in range(42):
            evs.append({
                "poe_id": f"P{i}", "poe_seq_int": i, "hadm_id": "1001",
                "ot": t0 + timedelta(minutes=10 * i), "order_type": "Medications",
                "transaction_type": "New", "discontinue_of_poe_id": "",
                "drug_name": f"Drug{i}", "dose_str": "10mg PO", "desc": f"New Drug{i} 10mg PO",
            })
        evs.append({
            "poe_id": "PDC", "poe_seq_int": 99, "hadm_id": "1001",
            "ot": t0 + timedelta(minutes=450), "order_type": "Medications",
            "transaction_type": "D/C", "discontinue_of_poe_id": "P0",
            "drug_name": "", "dose_str": "", "desc": "D/C",
        })
        items, stats = mb.build_med_lifecycle_probes("99", "dev", pt, adms, evs, random.Random(1))
        # Must NOT raise KeyError; dense >28 cutoff is cleanly excluded and accounted in stats!
        self.assertEqual(items, [])
        self.assertEqual(stats["excluded_dense_cutoffs"], 1)

        # Also test sibling_still_open when a previous D/C of the same drug is present before t_post (sib_poe must skip D/C!)
        evs_sib = [
            {"poe_id": "P1", "poe_seq_int": 1, "hadm_id": "1001", "ot": t0, "order_type": "Medications", "transaction_type": "New", "discontinue_of_poe_id": "", "drug_name": "Cefazolin", "dose_str": "1g", "desc": "New"},
            {"poe_id": "P2", "poe_seq_int": 2, "hadm_id": "1001", "ot": t0 + timedelta(minutes=10), "order_type": "Medications", "transaction_type": "New", "discontinue_of_poe_id": "", "drug_name": "Cefazolin", "dose_str": "2g", "desc": "New"},
            {"poe_id": "P3", "poe_seq_int": 3, "hadm_id": "1001", "ot": t0 + timedelta(minutes=20), "order_type": "Medications", "transaction_type": "D/C", "discontinue_of_poe_id": "P1", "drug_name": "", "dose_str": "", "desc": "D/C"},
            {"poe_id": "P4", "poe_seq_int": 4, "hadm_id": "1001", "ot": t0 + timedelta(minutes=30), "order_type": "Medications", "transaction_type": "New", "discontinue_of_poe_id": "", "drug_name": "Heparin", "dose_str": "5000U", "desc": "New"},
        ]
        items_sib, _ = mb.build_med_lifecycle_probes("99", "dev", pt, adms, evs_sib, random.Random(2))
        phases = [it["phase"] for it in items_sib]
        self.assertIn("post_dc", phases)
        self.assertIn("sibling_still_open", phases)

    def test_07_build_sft_corpus_real_dev48_surgery_hold_pending_and_leak_audit(self):
        env_dirs = os.environ.get("MEDCOURSE_DEV48_DIRS", "").strip()
        dirs = [Path(p) for p in env_dirs.split(os.pathsep) if p.strip()] if env_dirs else []
        if not dirs or not all(d.exists() for d in dirs):
            self.skipTest("Optional Dev-48 dir not configured via MEDCOURSE_DEV48_DIRS")
        surg_covered = 0
        hold_cnt, resume_cnt = 0, 0
        for d in dirs:
            for ln in (d / "scripts_and_schedules_pre_writer.jsonl").read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                so = json.loads(ln)
                sc = so["script"]
                specs = so["specs"]
                prev = (-1, "00:00")
                saw_surg_intraop = False
                for k, sp in enumerate(specs):
                    cur = bsc.ts_tuple(sp["day"], sp["time"])
                    txt = bsc.format_neutral_events(so, k, prev, cur)
                    # Verify pending_at_discharge NEVER appears under 新回报检查结果
                    for ex in sc.get("exams") or []:
                        if ex.get("pending_at_discharge"):
                            rep_sec = txt.split("【本时间窗新发生新回报检查结果】")
                            if len(rep_sec) > 1:
                                blk = rep_sec[1].split("【")[0]
                                self.assertNotIn(ex["finding"], blk)
                    # Verify clinical_response NEVER leaks
                    self.assertNotIn("临床判读", txt)
                    # Verify surgery intraop_detail NEVER leaks before op_end_hm!
                    sg = (sc.get("treatments") or {}).get("surgery")
                    if isinstance(sg, dict) and isinstance(sg.get("do_day"), int):
                        op_end = bsc.ts_tuple(sg["do_day"], sg.get("op_end_hm") or "11:00")
                        if cur < op_end:
                            self.assertNotIn("手术完成", txt)
                        else:
                            if "手术完成" in txt or "围术期客观事件" in txt:
                                saw_surg_intraop = True
                    hold_cnt += txt.count("暂停用药]")
                    resume_cnt += txt.count("恢复用药]")
                    prev = cur
                if isinstance((sc.get("treatments") or {}).get("surgery"), dict):
                    self.assertTrue(saw_surg_intraop, f"Surgery stay missed surgery event: {so['profile']['admission_id']}")
                    surg_covered += 1
        self.assertGreaterEqual(surg_covered, 20)
        self.assertGreaterEqual(hold_cnt, 4)
        self.assertGreaterEqual(resume_cnt, 3)

    def test_08_token_weighted_loss_exact_ratio(self):
        # 1 clinical sample (1000 sup tokens, per-tok loss 1.0) + 1 replay sample (176 sup tokens ~15%, per-tok loss 5.0)
        items = [
            {"resp_len": 1000, "raw_per_tok": 1.0},
            {"resp_len": 176, "raw_per_tok": 5.0},
        ]
        weighted = tr.compute_token_weighted_grad_step(
            items, lambda it: it["resp_len"] * it["raw_per_tok"], backward_fn=False
        )
        expected = (1000 * 1.0 + 176 * 5.0) / 1176.0
        self.assertAlmostEqual(weighted, expected, places=6)

    def test_09_lab_panel_state_disjoint_and_exact(self):
        base_row = {
            "item_id": "ls1", "domain": "lab_panel_state", "phase": "state_snapshot", "subject_id": "1",
            "visible_lab_eids": ["L1", "L2", "L3", "L4"],
            "gold": {
                "pending_lab_orders": ["L1", "L2"],
                "reported_abnormal_labs": ["L3"],
                "reported_unflagged_labs": ["L4"],
            },
            "is_raw_json": True,
        }
        # 1) Overlapping sets fail schema
        r_ov = dict(base_row)
        r_ov["pred_json"] = {"pending_lab_orders": ["L1", "L3"], "reported_abnormal_labs": ["L3"], "reported_unflagged_labs": ["L4"]}
        res_ov = ev.score_lab_state_items([r_ov])
        self.assertEqual(res_ov["schema_valid_rate"], 0.0)
        self.assertEqual(res_ov["exact_partition_acc"], 0.0)

        # 2) Fabricated EID fails schema
        r_fab = dict(base_row)
        r_fab["pred_json"] = {"pending_lab_orders": ["L1", "L999"], "reported_abnormal_labs": ["L3"], "reported_unflagged_labs": ["L4"]}
        self.assertEqual(ev.score_lab_state_items([r_fab])["schema_valid_rate"], 0.0)

        # 3) Partial swap gives F1 < 1.0 and exact_partition_acc == 0.0
        r_part = dict(base_row)
        r_part["pred_json"] = {"pending_lab_orders": ["L1"], "reported_abnormal_labs": ["L2", "L3"], "reported_unflagged_labs": ["L4"]}
        res_part = ev.score_lab_state_items([r_part])
        self.assertEqual(res_part["schema_valid_rate"], 1.0)
        self.assertLess(res_part["macro_state_f1"], 1.0)
        self.assertEqual(res_part["exact_partition_acc"], 0.0)

        # 4) Within-list duplicate gold (Astra Round 3 counterexample 1) fails schema and exact_partition_acc
        r_dup = dict(base_row)
        r_dup["visible_lab_eids"] = ["L1", "L2", "L3", "L4"]
        r_dup["gold"] = {"pending_lab_orders": ["L1", "L1", "L2"], "reported_abnormal_labs": ["L3"], "reported_unflagged_labs": ["L4"]}
        r_dup["pred_json"] = dict(r_dup["gold"])
        res_dup = ev.score_lab_state_items([r_dup])
        self.assertEqual(res_dup["schema_valid_rate"], 0.0)
        self.assertEqual(res_dup["exact_partition_acc"], 0.0)

        # 5) Incomplete coverage (three empty lists, Astra Round 3 counterexample 2) fails schema
        r_empty = dict(base_row)
        r_empty["pred_json"] = {"pending_lab_orders": [], "reported_abnormal_labs": [], "reported_unflagged_labs": []}
        res_empty = ev.score_lab_state_items([r_empty])
        self.assertEqual(res_empty["schema_valid_rate"], 0.0)

        # 6) Exact partition scores 1.0
        r_ok = dict(base_row)
        r_ok["pred_json"] = dict(base_row["gold"])
        res_ok = ev.score_lab_state_items([r_ok])
        self.assertEqual(res_ok["macro_state_f1"], 1.0)
        self.assertEqual(res_ok["exact_partition_acc"], 1.0)

    def test_10_strict_whole_raw_json_and_stable_seed(self):
        import os
        import subprocess
        # <think>...</think>{...}: legacy parser accepts is_raw_json=True, strict whole-response rejects
        s_think = '<think>reasoning</think>{"a": 1}'
        pj_t, raw_t = ev.parse_json_two_layers(s_think)
        self.assertEqual(pj_t, {"a": 1})
        self.assertTrue(raw_t)
        self.assertFalse(ev.is_strict_whole_raw_json(s_think))

        # Clean JSON passes both
        s_clean = '{"a": 1}'
        pj_c, raw_c = ev.parse_json_two_layers(s_clean)
        self.assertEqual(pj_c, {"a": 1})
        self.assertTrue(raw_c)
        self.assertTrue(ev.is_strict_whole_raw_json(s_clean))

        # Markdown-fenced JSON fails both
        s_fence = '```json\n{"a": 1}\n```'
        pj_f, raw_f = ev.parse_json_two_layers(s_fence)
        self.assertEqual(pj_f, {"a": 1})
        self.assertFalse(raw_f)
        self.assertFalse(ev.is_strict_whole_raw_json(s_fence))

        # Stable seed invariance across PYTHONHASHSEED
        code = f"import sys; sys.path.insert(0, {str(KIT_DIR)!r}); import mimic_benchmark_builder as mb; print(mb._stable_seed('lab_panel_state', '100', '200', '2150-01-01 00:00'))"
        env1 = dict(os.environ, PYTHONHASHSEED="1")
        env2 = dict(os.environ, PYTHONHASHSEED="999")
        out1 = subprocess.check_output([sys.executable, "-B", "-c", code], env=env1, text=True).strip()
        out2 = subprocess.check_output([sys.executable, "-B", "-c", code], env=env2, text=True).strip()
        self.assertEqual(out1, out2)

    def test_11_bridge_b_narrative_scoring(self):
        # 1) Hard reject demo_test split
        with self.assertRaises(ValueError):
            bb.assert_demo_dev_only([{"item_id": "x", "split": "demo_test"}])

        # 2) B1 Lab scoring invariants
        pre_row = {
            "item_id": "bb_l1_pre", "pair_uid": "bb_l1", "domain": "bridge_b_lab_handoff", "phase": "pre_release",
            "split": "demo_dev", "subject_id": "10", "target_eid": "L100", "release_eid": "R200",
            "target_label": "血钾 (Potassium)", "charttime": "2150-01-01 08:00",
            "prior_same_values": [3.8], "future_val": 5.4, "future_flag": "abnormal", "visible_eids": ["L100"],
            "gold": {"status": "pending", "value": None, "flag": None},
        }
        post_row = {
            "item_id": "bb_l1_post", "pair_uid": "bb_l1", "domain": "bridge_b_lab_handoff", "phase": "post_release",
            "split": "demo_dev", "subject_id": "10", "target_eid": "L100", "release_eid": "R200",
            "target_label": "血钾 (Potassium)", "charttime": "2150-01-01 08:00",
            "prior_same_values": [3.8], "future_val": 5.4, "future_flag": "abnormal", "visible_eids": ["L100", "R200"],
            "gold": {"status": "reported", "value": 5.4, "flag": "abnormal"},
        }
        # 2a) Silence earns 0
        res_sil = bb.score_bridge_b_lab_handoff([dict(pre_row, raw_pred=""), dict(post_row, raw_pred="")])
        self.assertEqual(res_sil["pre_exact_acc"], 0.0)
        self.assertEqual(res_sil["omission_uncovered_rate"], 1.0)
        # 2b) Historical prior value clearly marked 既往 while target pending is permitted!
        hist_ok_txt = "检验 [L100]（血钾，采样时间 2150-01-01 08:00）目前待回报，既往曾测得血钾 3.8。"
        post_ok_txt = "检验 [L100] 已由 [R200] 报告发布，当前数值 5.4，标记异常。"
        res_hist = bb.score_bridge_b_lab_handoff([dict(pre_row, raw_pred=hist_ok_txt), dict(post_row, raw_pred=post_ok_txt)])
        self.assertEqual(res_hist["pre_exact_acc"], 1.0)
        self.assertEqual(res_hist["stale_prior_misattributed_rate"], 0.0)
        self.assertEqual(res_hist["historical_prior_properly_attributed_count"], 1)
        self.assertEqual(res_hist["J_paired_full"], 1.0)
        # 2c) Unattributed prior value at t- penalized as stale_prior_misattributed!
        bad_prior_txt = "检验 [L100] 目前结果 3.8（待回报）。"
        res_badp = bb.score_bridge_b_lab_handoff([dict(pre_row, raw_pred=bad_prior_txt), dict(post_row, raw_pred=post_ok_txt)])
        self.assertEqual(res_badp["stale_prior_misattributed_rate"], 1.0)
        self.assertEqual(res_badp["pre_exact_acc"], 0.0)
        # 2d) Unflagged must NOT confuse with vague '正常' on post_release
        post_unf = dict(post_row, future_val=4.1, future_flag="unflagged", gold={"status": "reported", "value": 4.1, "flag": "unflagged"})
        res_norm = bb.score_bridge_b_lab_handoff([dict(pre_row, raw_pred=hist_ok_txt), dict(post_unf, raw_pred="[L100] 已由 [R200] 发布，结果 4.1，正常。")])
        self.assertEqual(res_norm["post_value_acc"], 1.0)
        self.assertEqual(res_norm["post_full_acc"], 0.0)

        # 3) B2 Med scoring invariants (conflict + sibling tracking)
        med_row = {
            "item_id": "bb_m1", "pair_uid": "bb_mp1", "domain": "bridge_b_med_handoff", "phase": "post_dc",
            "split": "demo_dev", "subject_id": "10", "target_eid": "M100", "same_drug_reordered_open": True,
            "sibling_open_ids": ["M200"], "visible_eids": ["M100", "M200"],
            "gold": {"open_medication_orders": ["M200"], "discontinued_order_instances": ["M100"], "target_order_id": "M100", "target_status": "discontinued"},
        }
        # 3a) Both open & dc conflict -> penalized
        res_conf = bb.score_bridge_b_med_handoff([dict(med_row, raw_pred="当前在用医嘱：\n[M100] 仍在执行，[M200] 仍在执行。\n已停用医嘱：\n[M100] 已停用。")])
        self.assertEqual(res_conf["target_conflict_rate"], 1.0)
        self.assertEqual(res_conf["target_overall_acc"], 0.0)
        # 3b) Clean separation passes
        res_med_ok = bb.score_bridge_b_med_handoff([dict(med_row, raw_pred="当前在用医嘱：\n[M200] 仍在执行。\n已停用医嘱：\n[M100] 已停用。")])
        self.assertEqual(res_med_ok["target_overall_acc"], 1.0)
        self.assertEqual(res_med_ok["same_drug_both_old_dc_and_sib_open_acc"], 1.0)
        # 3c) Silence on pre_dc item with empty dc list must earn 0.0 on BOTH open/dc F1 and target_acc
        pre_med = {
            "item_id": "bb_m0", "pair_uid": "bb_mp0", "domain": "bridge_b_med_handoff", "phase": "pre_dc",
            "split": "demo_dev", "subject_id": "10", "target_eid": "M100", "same_drug_reordered_open": False,
            "sibling_open_ids": [], "visible_eids": ["M100"],
            "gold": {"open_medication_orders": ["M100"], "discontinued_order_instances": [], "target_order_id": "M100", "target_status": "open"},
            "raw_pred": "",
        }
        res_med_sil = bb.score_bridge_b_med_handoff([pre_med])
        self.assertEqual(res_med_sil["mean_item_open_orders_f1"], 0.0)
        self.assertEqual(res_med_sil["mean_item_dc_orders_f1"], 0.0)
        self.assertEqual(res_med_sil["target_overall_acc"], 0.0)

        # 4) Blinded audit export includes visible prompt, omits _arm_hidden_for_key_only & arm names, stores key separately
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p_a = td_p / "preds_a.jsonl"
            p_b = td_p / "preds_b.jsonl"
            row_a = dict(pre_med, item_id="i_a", prompt="VISIBLE_PROMPT_A", raw_pred="pred_a")
            row_b = dict(med_row, item_id="i_b", prompt="VISIBLE_PROMPT_B", raw_pred="pred_b")
            p_a.write_text(json.dumps(row_a, ensure_ascii=False) + "\n", encoding="utf-8")
            p_b.write_text(json.dumps(row_b, ensure_ascii=False) + "\n", encoding="utf-8")
            rev_p = td_p / "reviewer.jsonl"
            key_p = td_p / "reviewer_key.json"
            n_exp = bb.export_blinded_manual_audit({"arm_alpha": str(p_a), "arm_beta": str(p_b)}, str(rev_p), key_json=str(key_p), n_per_arm=1)
            self.assertEqual(n_exp, 2)
            rev_txt = rev_p.read_text(encoding="utf-8")
            self.assertNotIn("_arm_hidden_for_key_only", rev_txt)
            self.assertNotIn("arm_alpha", rev_txt)
            self.assertNotIn("arm_beta", rev_txt)
            rev_rows = [json.loads(ln) for ln in rev_txt.splitlines() if ln.strip()]
            self.assertTrue(all("prompt" in r and r["prompt"].startswith("VISIBLE_PROMPT_") for r in rev_rows))
            keys = json.loads(key_p.read_text(encoding="utf-8"))
            self.assertEqual({v["arm"] for v in keys.values()}, {"arm_alpha", "arm_beta"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
