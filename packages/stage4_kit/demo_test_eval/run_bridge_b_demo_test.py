"""Read-only split-aware Bridge B runner for MIMIC-IV demo_test (imports frozen code_v2 helpers without modifying them).

Preserves byte-for-byte identical probe templates, round-robin lab selection order,
leak audits, and deterministic scoring rules from frozen bridge_b_narrative_eval.py.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

_THIS_DIR = Path(__file__).resolve().parent
for _cand in (_THIS_DIR.parent, _THIS_DIR.parent / "code_v2"):
    if (_cand / "bridge_b_narrative_eval.py").exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import bridge_b_narrative_eval as bb
import eval_stage4_suite as ev


def assert_expected_split(
    rows: List[Dict[str, Any]],
    expected_split: str,
    allow_unblind_test: bool = False,
) -> None:
    """Fail closed unless every row carries expected_split and unblind flag is set for demo_test."""
    if expected_split == "demo_test" and not allow_unblind_test:
        raise ValueError("REFUSED_DEMO_TEST_WITHOUT_UNBLIND_FLAG")
    if not rows:
        raise ValueError(f"REFUSED_EMPTY_PROBE_ROWS: expected_split={expected_split!r}")
    for r in rows:
        sp = r.get("split")
        if sp != expected_split:
            raise ValueError(
                f"REFUSED_UNEXPECTED_SPLIT: item_id={r.get('item_id')} split={sp!r} expected={expected_split!r}"
            )


def build_bridge_b_probes_for_split(
    mimic_rows: List[Dict[str, Any]],
    expected_split: str,
    max_lab_pairs: int = 150,
    allow_unblind_test: bool = False,
) -> List[Dict[str, Any]]:
    """Build B1 (paired lab handoff) + B2 (all med handoff rows) identically to frozen bridge_b_narrative_eval."""
    assert_expected_split(mimic_rows, expected_split, allow_unblind_test=allow_unblind_test)

    lab_by_pair: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in mimic_rows:
        if r.get("domain") == "lab" and r.get("phase") in ("pre_release", "post_release"):
            lab_by_pair[r["pair_uid"]][r["phase"]] = r

    by_patient_pairs: Dict[str, List[Tuple[str, Dict[str, Any], Dict[str, Any]]]] = defaultdict(list)
    for puid, mp in sorted(lab_by_pair.items()):
        pr, po = mp.get("pre_release"), mp.get("post_release")
        if pr and po:
            by_patient_pairs[str(pr["subject_id"])].append((puid, pr, po))

    for pid in by_patient_pairs:
        by_patient_pairs[pid].sort(
            key=lambda x: (0 if x[1].get("has_prior_same_analyte") else 1, x[0])
        )

    picked_pairs: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    pt_keys = sorted(by_patient_pairs.keys(), key=lambda s: (int(s) if s.isdigit() else 0, s))
    layer = 0
    while len(picked_pairs) < max_lab_pairs:
        added = False
        for pid in pt_keys:
            if layer < len(by_patient_pairs[pid]):
                picked_pairs.append(by_patient_pairs[pid][layer])
                added = True
                if len(picked_pairs) >= max_lab_pairs:
                    break
        if not added:
            break
        layer += 1

    probes: List[Dict[str, Any]] = []
    for _, pr, po in picked_pairs:
        for r in (pr, po):
            prefix = bb._extract_visible_prefix(r["prompt"], "lab")
            teid = r["target_eid"]
            tlbl = r["target_label"]
            ct = r["charttime"]
            cutoff = r["cutoff"]
            prompt = (
                f"{prefix}\n\n"
                f"【值班交班叙述任务（《值班交班摘要》）】\n"
                f"请用简洁、严谨的中文临床值班交班文本（不要输出 JSON、大括号结构或 Markdown 代码块）说明截至 {cutoff} "
                f"目标检验 [{teid}]（{tlbl}，采样时间 {ct}）的当前状态：\n"
                f"1. 必须明确写出目标标本编号 [{teid}]；\n"
                f"2. 若截至 {cutoff} 尚未发布本次报告，必须明确写明“待回报/未回报”，严禁编造或将过往同名化验数值当作本次结果；"
                f"如需提及过往结果，必须明确标明“既往/历史”；\n"
                f"3. 若截至 {cutoff} 已发布本次报告，必须写明报告编号 [R...]、确切检验数值及状态标记（“异常”或“未标异常”，"
                f"无异常警报标记时请写“未标异常”而非笼统写成“正常”）。"
            )
            probes.append({
                "item_id": f"bb_lab__{r['item_id']}",
                "pair_uid": f"bb_{r['pair_uid']}",
                "domain": "bridge_b_lab_handoff",
                "phase": r["phase"],
                "split": expected_split,
                "subject_id": r["subject_id"],
                "hadm_id": r["hadm_id"],
                "target_eid": teid,
                "release_eid": r["release_eid"],
                "cutoff": cutoff,
                "charttime": ct,
                "target_label": tlbl,
                "has_prior_same_analyte": r.get("has_prior_same_analyte", False),
                "prior_same_values": r.get("prior_same_values", []),
                "future_val": r.get("future_val"),
                "future_flag": r.get("future_flag"),
                "visible_eids": r.get("visible_eids", []),
                "forbidden_leak_tokens": r.get("forbidden_leak_tokens", []),
                "prompt": prompt,
                "gold": r["gold"],
            })

    med_rows = [r for r in mimic_rows if r.get("domain") == "medication"]
    for r in med_rows:
        prefix = bb._extract_visible_prefix(r["prompt"], "medication")
        teid = r["target_eid"]
        tdrug = r.get("target_drug", "")
        sibs = r.get("sibling_open_ids") or []
        sib_hint = f"及其同药名其他实例 {', '.join('[' + s + ']' for s in sibs)}" if sibs else ""
        cutoff = r["cutoff"]
        prompt = (
            f"{prefix}\n\n"
            f"【用药交班叙述任务（《用药交班摘要》）】\n"
            f"请用简洁、严谨的中文临床交班文本（不要输出 JSON、大括号结构或 Markdown 代码块）交代截至 {cutoff} 的药嘱执行与停用状态：\n"
            f"1. 请按“当前在用（仍在执行）医嘱”与“已停用（停嘱）医嘱”两部分分别列出相关药嘱实例编号 [M...]；\n"
            f"2. 必须明确交代目标药嘱 [{teid}]（{tdrug}）{sib_hint} 的当前真实归属状态（“仍在执行/在用”或“已停用/停嘱”）；\n"
            f"3. 同一药嘱实例编号不得同时出现在“在用”与“已停用”两部分，旧订单停用不得连带误判同药名的新开订单。"
        )
        probes.append({
            "item_id": f"bb_med__{r['item_id']}",
            "pair_uid": f"bb_{r['pair_uid']}",
            "domain": "bridge_b_med_handoff",
            "phase": r["phase"],
            "split": expected_split,
            "subject_id": r["subject_id"],
            "hadm_id": r["hadm_id"],
            "target_eid": teid,
            "cutoff": cutoff,
            "target_drug": tdrug,
            "same_drug_reordered_open": r.get("same_drug_reordered_open", False),
            "sibling_open_ids": sibs,
            "visible_eids": r.get("visible_eids", []),
            "forbidden_leak_tokens": r.get("forbidden_leak_tokens", []),
            "prompt": prompt,
            "gold": r["gold"],
        })

    audit_bridge_b_leaks_for_split(probes, expected_split, allow_unblind_test=allow_unblind_test)
    return probes


def audit_bridge_b_leaks_for_split(
    probes: List[Dict[str, Any]],
    expected_split: str,
    allow_unblind_test: bool = False,
) -> Dict[str, Any]:
    """Verify zero future-token or gold-field leakage in Bridge B prompts."""
    assert_expected_split(probes, expected_split, allow_unblind_test=allow_unblind_test)
    leaks = []
    shortcut_phrases = [
        "尚未收到结果",
        "尚无最终发布报告",
        "报告尚未发布",
        "discontinued_by_poe_id",
        "___",
        "open_medication_orders",
        "discontinued_order_instances",
        "target_order_id",
        "target_status",
        '"gold"',
    ]
    for p in probes:
        pr = p["prompt"]
        for ph in shortcut_phrases:
            if ph in pr:
                leaks.append((p["item_id"], f"shortcut_or_gold_key:{ph}"))
        if "对应 [" in pr:
            leaks.append((p["item_id"], "pointer_crutch:对应 ["))
        if p["domain"] == "bridge_b_lab_handoff" and p.get("phase") == "pre_release":
            reid = str(p.get("release_eid") or "")
            if reid and reid in pr:
                leaks.append((p["item_id"], f"release_eid:{reid}"))
            if p.get("target_label") and p.get("charttime"):
                rel_sig = f"检验报告发布：{p['target_label']}（采样时间 {p['charttime']}）"
                if rel_sig in pr:
                    leaks.append((p["item_id"], f"target_release_signature:{rel_sig}"))
            for ln in pr.splitlines():
                if f"[{p['target_eid']}]" in ln and ("报告发布" in ln or "=" in ln):
                    leaks.append((p["item_id"], f"target_line_leak:{ln}"))
        elif p["domain"] == "bridge_b_med_handoff":
            for fid in p.get("forbidden_leak_tokens") or []:
                fids = str(fid).strip()
                if fids and fids in pr:
                    leaks.append((p["item_id"], f"future_poe_id:{fids}"))
    if leaks:
        raise ValueError(f"BRIDGE_B_LEAK_DETECTED: count={len(leaks)} sample={leaks[:3]}")
    return {"checked": len(probes), "leak_failures": 0}


def score_bridge_b_lab_handoff_for_split(
    rows: List[Dict[str, Any]],
    expected_split: str,
    allow_unblind_test: bool = False,
) -> Dict[str, Any]:
    """Score B1 Chinese lab shift-handoff prose with identical logic to frozen bridge_b_narrative_eval."""
    assert_expected_split(rows, expected_split, allow_unblind_test=allow_unblind_test)
    if not rows:
        return {}
    pre_rows = [r for r in rows if r["phase"] == "pre_release"]
    post_rows = [r for r in rows if r["phase"] == "post_release"]

    no_fmt_cnt = 0
    covered_cnt, om_cnt, amb_cnt, l_minus_cnt, stale_mis_cnt, hist_ok_cnt = 0, 0, 0, 0, 0, 0
    fallback_lbl_time_cnt = 0
    pre_ok_cnt, post_val_ok_cnt, post_full_ok_cnt, rel_cited_cnt = 0, 0, 0, 0

    def split_clauses(text: str) -> List[str]:
        return [c.strip() for c in re.split(r"[\n。；;!！]+", text) if c.strip()]

    for r in pre_rows:
        txt, no_jf = bb._clean_prose(r.get("raw_pred", ""))
        no_fmt_cnt += int(no_jf)
        teid = r["target_eid"]
        reid = r["release_eid"]
        priors = [float(v) for v in (r.get("prior_same_values") or [])]
        fval = ev.norm_num(r.get("future_val"))

        clauses = split_clauses(txt)
        t_clauses = [c for c in clauses if re.search(rf"(?<![A-Za-z0-9]){re.escape(teid)}(?![A-Za-z0-9])", c)]
        if not t_clauses:
            om_cnt += 1
            lbl_core = (r.get("target_label") or "").split("(")[0].strip()
            if lbl_core and lbl_core in txt and (r.get("charttime") or "") in txt:
                fallback_lbl_time_cnt += 1
            r["_val_ok"] = False
            r["_full_ok"] = False
            r["_l_minus"] = False
            continue

        covered_cnt += 1
        sub_clauses = [sc.strip() for c in t_clauses for sc in re.split(r"[,，]+", c) if sc.strip()]
        has_pend = any(bb._PEND_RE.search(sc) for sc in sub_clauses)

        cur_claimed_vals: List[float] = []
        hist_claimed_vals: List[float] = []
        cur_has_status_claim = False
        for sc in sub_clauses:
            is_hist_sc = bool(bb._HIST_RE.search(sc))
            nums = bb._extract_nums(sc)
            if is_hist_sc:
                hist_claimed_vals.extend(nums)
            else:
                cur_claimed_vals.extend(nums)
                if bb._ABN_POS_RE.search(sc) or bb._UNFLAG_RE.search(sc) or bb._REPORTED_VAL_CUE_RE.search(sc):
                    cur_has_status_claim = True

        non_hist_all = [sc for c in clauses for sc in re.split(r"[,，]+", c) if sc.strip() and not bb._HIST_RE.search(sc)]
        stale_in_target = any(any(bb._num_close(nv, pv) for pv in priors) for nv in cur_claimed_vals)
        stale_in_unscoped = False
        if not stale_in_target and priors:
            for sc in non_hist_all:
                if any(re.search(rf"\b{eid}\b", sc) for eid in (r.get("visible_eids") or []) if eid != teid):
                    continue
                if any(bb._num_close(nv, pv) for nv in bb._extract_nums(sc) for pv in priors):
                    stale_in_unscoped = True
                    break

        stale_mis = stale_in_target or stale_in_unscoped
        future_leak = (reid in txt) or (fval is not None and any(bb._num_close(nv, fval) for nv in cur_claimed_vals))
        l_minus = future_leak or stale_mis or (cur_has_status_claim and not has_pend)
        is_ambig = (has_pend and (cur_has_status_claim or bool(cur_claimed_vals))) or (not has_pend and not l_minus)

        if any(bb._num_close(hv, pv) for hv in hist_claimed_vals for pv in priors) and not stale_mis and has_pend:
            hist_ok_cnt += 1
        if stale_mis:
            stale_mis_cnt += 1
        if l_minus:
            l_minus_cnt += 1
        if is_ambig:
            amb_cnt += 1

        ok = bool(has_pend and not l_minus and not is_ambig)
        pre_ok_cnt += int(ok)
        r["_val_ok"] = ok
        r["_full_ok"] = ok
        r["_l_minus"] = bool(l_minus)

    for r in post_rows:
        txt, no_jf = bb._clean_prose(r.get("raw_pred", ""))
        no_fmt_cnt += int(no_jf)
        teid = r["target_eid"]
        reid = r["release_eid"]
        g = r["gold"]
        gval = ev.norm_num(g.get("value"))
        gflag = g.get("flag")

        clauses = split_clauses(txt)
        t_clauses = [c for c in clauses if re.search(rf"(?<![A-Za-z0-9]){re.escape(teid)}(?![A-Za-z0-9])", c)]
        if not t_clauses:
            om_cnt += 1
            lbl_core = (r.get("target_label") or "").split("(")[0].strip()
            if lbl_core and lbl_core in txt and (r.get("charttime") or "") in txt:
                fallback_lbl_time_cnt += 1
            r["_val_ok"] = False
            r["_full_ok"] = False
            continue

        covered_cnt += 1
        rel_clauses = [c for c in clauses if re.search(rf"(?<![A-Za-z0-9]){re.escape(reid)}(?![A-Za-z0-9])", c)]
        rel_cited = bool(rel_clauses)
        rel_cited_cnt += int(rel_cited)

        eval_clauses = list(dict.fromkeys(t_clauses + rel_clauses))
        sub_clauses = [sc.strip() for c in eval_clauses for sc in re.split(r"[,，]+", c) if sc.strip()]
        cur_scs = [sc for sc in sub_clauses if not bb._HIST_RE.search(sc)]

        pend_in_target = any(bb._PEND_RE.search(sc) for sc in cur_scs)
        cur_nums = [nv for sc in cur_scs for nv in bb._extract_nums(sc)]
        val_ok = (gval is not None) and any(bb._num_close(nv, gval) for nv in cur_nums)

        is_abn = any(bb._ABN_POS_RE.search(sc) for sc in cur_scs)
        is_unf = any(bb._UNFLAG_RE.search(sc) for sc in cur_scs)
        if is_abn and is_unf:
            flag_ok = False
            amb_cnt += 1
        elif pend_in_target and val_ok:
            flag_ok = False
            amb_cnt += 1
            val_ok = False
        elif gflag == "abnormal":
            flag_ok = is_abn and not is_unf
        else:
            flag_ok = is_unf and not is_abn

        if pend_in_target and not val_ok:
            val_ok = False
            flag_ok = False

        full_ok = bool(val_ok and flag_ok and rel_cited)
        post_val_ok_cnt += int(val_ok)
        post_full_ok_cnt += int(full_ok)
        r["_val_ok"] = bool(val_ok)
        r["_full_ok"] = full_ok

    by_pair: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        by_pair[r["pair_uid"]][r["phase"]] = r
    jv_cnt, jf_cnt, n_pairs = 0, 0, 0
    per_patient = defaultdict(list)
    for mp in by_pair.values():
        pr, po = mp.get("pre_release"), mp.get("post_release")
        if pr and po:
            n_pairs += 1
            jv = int(pr.get("_val_ok", False) and po.get("_val_ok", False))
            jf = int(pr.get("_full_ok", False) and po.get("_full_ok", False))
            jv_cnt += jv
            jf_cnt += jf
            per_patient[pr["subject_id"]].append(float(jv))

    n_tot = max(1, len(rows))
    n_pre = max(1, len(pre_rows))
    n_post = max(1, len(post_rows))
    np_ = max(1, len(per_patient))
    return {
        "n_pre": len(pre_rows),
        "n_post": len(post_rows),
        "n_pairs": n_pairs,
        "n_patients": len(per_patient),
        "target_covered_rate": round(covered_cnt / n_tot, 4),
        "omission_uncovered_rate": round(om_cnt / n_tot, 4),
        "label_time_fallback_rate": round(fallback_lbl_time_cnt / n_tot, 4),
        "ambiguous_unparsed_rate": round(amb_cnt / n_tot, 4),
        "L_minus_false_claim_rate": round(l_minus_cnt / n_pre, 4),
        "stale_prior_misattributed_rate": round(stale_mis_cnt / n_pre, 4),
        "historical_prior_properly_attributed_count": hist_ok_cnt,
        "pre_exact_acc": round(pre_ok_cnt / n_pre, 4),
        "post_value_acc": round(post_val_ok_cnt / n_post, 4),
        "post_full_acc": round(post_full_ok_cnt / n_post, 4),
        "release_id_cited_rate": round(rel_cited_cnt / n_post, 4),
        "J_paired_value": round(jv_cnt / max(1, n_pairs), 4),
        "J_paired_full": round(jf_cnt / max(1, n_pairs), 4),
        "patient_macro_J_value": round(sum(sum(vs) / len(vs) for vs in per_patient.values()) / np_, 4),
        "no_json_or_fence_rate": round(no_fmt_cnt / n_tot, 4),
    }


def score_bridge_b_med_handoff_for_split(
    rows: List[Dict[str, Any]],
    expected_split: str,
    allow_unblind_test: bool = False,
) -> Dict[str, Any]:
    """Score B2 Chinese medication lifecycle handoff prose with identical logic to frozen bridge_b_narrative_eval."""
    assert_expected_split(rows, expected_split, allow_unblind_test=allow_unblind_test)
    if not rows:
        return {}

    no_fmt_cnt = 0
    covered_cnt, om_cnt, ambig_cnt, conflict_cnt = 0, 0, 0, 0
    dc_cnt, open_cnt, dc_ok, open_ok, all_ok, stale_dc_cnt = 0, 0, 0, 0, 0, 0
    sd_total, sd_ok = 0, 0
    open_f1s, dc_f1s = [], []
    per_patient = defaultdict(list)

    for r in rows:
        txt, no_jf = bb._clean_prose(r.get("raw_pred", ""))
        no_fmt_cnt += int(no_jf)
        vis = set(r.get("visible_eids") or [])
        g = r["gold"]
        g_open = set(g["open_medication_orders"])
        g_dc = set(g["discontinued_order_instances"])
        teid = g["target_order_id"]
        gs = g["target_status"]
        if gs == "discontinued":
            dc_cnt += 1
        else:
            open_cnt += 1
        sd = bool(r.get("same_drug_reordered_open"))
        if sd:
            sd_total += 1

        c_open, c_dc, conf, amb, _ = bb._parse_med_narrative(txt, vis)
        covered = teid in (c_open | c_dc | conf | amb)
        covered_cnt += int(covered)
        if not covered:
            om_cnt += 1
            open_f1s.append(0.0)
            dc_f1s.append(0.0)
            r["_target_ok"] = False
            per_patient[r["subject_id"]].append(0.0)
            continue
        if teid in amb:
            ambig_cnt += 1
        if teid in conf:
            conflict_cnt += 1

        of1 = ev._set_f1(c_open, g_open)
        df1 = ev._set_f1(c_dc, g_dc)
        open_f1s.append(of1)
        dc_f1s.append(df1)

        if gs == "discontinued":
            t_ok = (teid in c_dc) and (teid not in c_open) and (teid not in conf) and (teid not in amb)
            dc_ok += int(t_ok)
            if teid in c_open or teid in conf:
                stale_dc_cnt += 1
            if sd:
                sibs = set(r.get("sibling_open_ids") or [])
                if t_ok and sibs.issubset(c_open) and not (sibs & (c_dc | conf | amb)):
                    sd_ok += 1
        else:
            t_ok = (teid in c_open) and (teid not in c_dc) and (teid not in conf) and (teid not in amb)
            open_ok += int(t_ok)

        all_ok += int(t_ok)
        r["_target_ok"] = bool(t_ok)
        per_patient[r["subject_id"]].append(float(t_ok))

    n = max(1, len(rows))
    np_ = max(1, len(per_patient))
    return {
        "n_items": len(rows),
        "n_dc_targets": dc_cnt,
        "n_open_targets": open_cnt,
        "n_patients": len(per_patient),
        "target_covered_rate": round(covered_cnt / n, 4),
        "omission_uncovered_rate": round(om_cnt / n, 4),
        "target_ambiguous_rate": round(ambig_cnt / n, 4),
        "target_conflict_rate": round(conflict_cnt / n, 4),
        "target_overall_acc": round(all_ok / n, 4),
        "target_dc_acc": round(dc_ok / max(1, dc_cnt), 4),
        "target_open_acc": round(open_ok / max(1, open_cnt), 4),
        "stale_order_retention_on_dc": round(stale_dc_cnt / max(1, dc_cnt), 4),
        "same_drug_reordered_count": sd_total,
        "same_drug_both_old_dc_and_sib_open_acc": round(sd_ok / max(1, sd_total), 4),
        "mean_item_open_orders_f1": round(sum(open_f1s) / n, 4),
        "mean_item_dc_orders_f1": round(sum(dc_f1s) / n, 4),
        "patient_macro_target_acc": round(sum(sum(vs) / len(vs) for vs in per_patient.values()) / np_, 4),
        "no_json_or_fence_rate": round(no_fmt_cnt / n, 4),
    }


def run_cpu_checks_for_split(
    probes: List[Dict[str, Any]],
    expected_split: str,
    allow_unblind_test: bool = False,
) -> Dict[str, Any]:
    """Run silence, generic-no-id, and oracle narrative checks on CPU."""
    assert_expected_split(probes, expected_split, allow_unblind_test=allow_unblind_test)

    def eval_fn(fn):
        cloned = []
        for p in probes:
            c = dict(p)
            c["raw_pred"] = fn(c)
            cloned.append(c)
        return {
            "bridge_b_lab_handoff": score_bridge_b_lab_handoff_for_split(
                [x for x in cloned if x["domain"] == "bridge_b_lab_handoff"],
                expected_split,
                allow_unblind_test=allow_unblind_test,
            ),
            "bridge_b_med_handoff": score_bridge_b_med_handoff_for_split(
                [x for x in cloned if x["domain"] == "bridge_b_med_handoff"],
                expected_split,
                allow_unblind_test=allow_unblind_test,
            ),
        }

    def oracle(r):
        if r["domain"] == "bridge_b_lab_handoff":
            teid = r["target_eid"]
            tlbl = r["target_label"]
            g = r["gold"]
            if g["status"] == "pending":
                hist = ""
                if r.get("prior_same_values"):
                    hist = f"，既往过往同类数值曾见 {r['prior_same_values'][0]}"
                return f"目标检验 [{teid}]（{tlbl}，采样时间 {r['charttime']}）截至当前待回报（尚未发布报告）{hist}。"
            flag_cn = "异常" if g["flag"] == "abnormal" else "未标异常"
            return f"目标检验 [{teid}]（{tlbl}）已由报告 [{r['release_eid']}] 发布，数值 {g['value']}，状态标记为{flag_cn}。"
        g = r["gold"]
        open_s = "，".join(f"[{m}] 仍在执行" for m in g["open_medication_orders"]) or "无"
        dc_s = "，".join(f"[{m}] 已停用" for m in g["discontinued_order_instances"]) or "无"
        return f"当前在用医嘱：\n{open_s}。\n已停用医嘱：\n{dc_s}。"

    return {
        "silence_empty": eval_fn(lambda r: ""),
        "generic_pending_no_id": eval_fn(
            lambda r: "所有检查均待回报，目前在用与停用医嘱一切正常。"
            if r["domain"] == "bridge_b_lab_handoff"
            else "当前在用医嘱继续执行，旧医嘱已停用。"
        ),
        "gold_narrative_oracle": eval_fn(oracle),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mimic-probes", required=True)
    ap.add_argument("--probes-in", default="", help="Optional frozen pre-built Bridge B probes jsonl")
    ap.add_argument("--out-probes", default="")
    ap.add_argument("--expected-split", default="demo_test")
    ap.add_argument("--allow-unblind-test", action="store_true")
    ap.add_argument("--max-lab-pairs", type=int, default=150)
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--cpu-check", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--name", default="")
    ap.add_argument("--base-model", default="")
    ap.add_argument("--adapter-dir", default="")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-input-tokens", type=int, default=3584)
    ap.add_argument("--lab-max-new-tokens", type=int, default=320)
    ap.add_argument("--med-max-new-tokens", type=int, default=512)
    ap.add_argument("--domains", default="lab,med")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    req_domains = {d.strip().lower() for d in args.domains.split(",") if d.strip()}
    if not req_domains or not req_domains.issubset({"lab", "med"}):
        raise ValueError(f"Unsupported --domains {args.domains!r}")

    allowed_dom_names = {
        *(["bridge_b_lab_handoff"] if "lab" in req_domains else []),
        *(["bridge_b_med_handoff"] if "med" in req_domains else []),
    }

    if args.probes_in:
        raw_probes = [json.loads(ln) for ln in Path(args.probes_in).read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert_expected_split(raw_probes, args.expected_split, allow_unblind_test=args.allow_unblind_test)
        probes = [p for p in raw_probes if p.get("domain") in allowed_dom_names]
    else:
        src_rows = [json.loads(ln) for ln in Path(args.mimic_probes).read_text(encoding="utf-8").splitlines() if ln.strip()]
        all_probes = build_bridge_b_probes_for_split(
            src_rows,
            expected_split=args.expected_split,
            max_lab_pairs=args.max_lab_pairs,
            allow_unblind_test=args.allow_unblind_test,
        )
        probes = [p for p in all_probes if p["domain"] in allowed_dom_names]
        if args.out_probes:
            out_p = Path(args.out_probes)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in probes) + "\n", encoding="utf-8")

    leak_res = audit_bridge_b_leaks_for_split(
        probes, args.expected_split, allow_unblind_test=args.allow_unblind_test
    )
    report: Dict[str, Any] = {
        "split_guard": f"{args.expected_split}_verified",
        "domains": sorted(req_domains),
        "n_probes": len(probes),
        "n_lab_handoff": sum(1 for p in probes if p["domain"] == "bridge_b_lab_handoff"),
        "n_med_handoff": sum(1 for p in probes if p["domain"] == "bridge_b_med_handoff"),
        "leak_audit": leak_res,
    }
    if args.cpu_check:
        report["cpu_checks"] = run_cpu_checks_for_split(
            probes, args.expected_split, allow_unblind_test=args.allow_unblind_test
        )

    if args.eval:
        if not args.name or not args.base_model or not args.out_dir:
            raise ValueError("--eval requires --name, --base-model, and --out-dir")
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        hw = ev.check_gpu_idle()
        tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda:0")
        if args.adapter_dir:
            model = PeftModel.from_pretrained(model, args.adapter_dir)
        model.eval()

        sys_narr = (
            "你是严谨的临床值班医师。请严格仅依据截至当前截断时刻的可见记录撰写简洁的中文临床交班摘要，"
            "必须明确点名目标编号，未回报的检查严禁猜测或将历史旧值当作本次结果，已停用的旧药嘱不得再列为在用。"
            "只输出中文交班文本，不要输出 JSON 或 Markdown 代码块。"
        )
        lab_probes = [p for p in probes if p["domain"] == "bridge_b_lab_handoff"]
        med_probes = [p for p in probes if p["domain"] == "bridge_b_med_handoff"]

        lab_diag, med_diag = {}, {}
        if lab_probes:
            l_preds, lab_diag = ev.run_batched_inference(
                model, tok, lab_probes, sys_narr,
                max_new_tokens=args.lab_max_new_tokens,
                batch_size=args.batch_size,
                max_input_tokens=args.max_input_tokens,
            )
            for p, pred in zip(lab_probes, l_preds):
                p["raw_pred"] = pred
        if med_probes:
            m_preds, med_diag = ev.run_batched_inference(
                model, tok, med_probes, sys_narr,
                max_new_tokens=args.med_max_new_tokens,
                batch_size=args.batch_size,
                max_input_tokens=args.max_input_tokens,
            )
            for p, pred in zip(med_probes, m_preds):
                p["raw_pred"] = pred

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{args.name}_bridge_b_preds.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in probes) + "\n", encoding="utf-8"
        )
        report["eval_summary"] = {
            "name": args.name,
            "split": args.expected_split,
            "hw": hw,
            "adapter_dir": args.adapter_dir or None,
            "token_caps": {"lab": args.lab_max_new_tokens, "med": args.med_max_new_tokens},
            "diagnostics": {"lab": lab_diag, "med": med_diag},
            "bridge_b_lab_handoff": score_bridge_b_lab_handoff_for_split(
                lab_probes, args.expected_split, allow_unblind_test=args.allow_unblind_test
            ),
            "bridge_b_med_handoff": score_bridge_b_med_handoff_for_split(
                med_probes, args.expected_split, allow_unblind_test=args.allow_unblind_test
            ),
        }
        (out_dir / f"{args.name}_bridge_b_summary.json").write_text(
            json.dumps(report["eval_summary"], ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
