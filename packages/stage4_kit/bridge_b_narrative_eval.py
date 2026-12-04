"""Bridge B: Format-aligned Chinese clinical shift-handoff narrative evaluation (demo_dev ONLY).

Tests whether base and trained checkpoints transfer structured clinical state reasoning to Chinese
shift-handoff prose on identical MIMIC-IV demo_dev t-/t+ prefixes WITHOUT retraining and WITHOUT
touching blinded demo_test.

Implements all Astra Round 3 Bridge B credibility controls:
1. Hard demo_dev-only guard (refuses any item whose split != 'demo_dev').
2. Anti-silence: target specimen/order instances MUST be explicitly covered (silence scores 0.0).
3. Historical attribution: at t-, prior same-analyte values in explicit historical clauses
   ('既往/历史/前次/之前...') are permitted when the current target is marked pending; unattributed
   or current-clause prior copies are penalized as stale_prior_misattributed.
4. Explicit unflagged vs normal distinction + instance/time/value/negation binding + conflict/ambiguous
   rejection (ambiguous claims are never credited as correct).
5. Built-in CPU checks (silence, generic-no-id, oracle) and blinded manual audit exporter.
"""
import argparse
import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

KIT_DIR = Path(__file__).resolve().parent
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))

import eval_stage4_suite as ev


_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.S)
_PEND_RE = re.compile(r"(待回报|未回报|尚未回报|尚未发布|未发布|未出|尚在检测|等待结果|结果未回|暂未出|pending)")
_HIST_RE = re.compile(r"(既往|历史|前次|此前|之前|早前|上次|旧值|旧结果|先前|earlier|prior)")
_ABN_POS_RE = re.compile(r"(?<!未)(?<!未标)(?<!未见)(?<!无)(异常|危急|偏高|偏低|升高|降低|abnormal)")
_UNFLAG_RE = re.compile(r"(未标异常|unflagged)")
_REPORTED_VAL_CUE_RE = re.compile(r"(已回报|已发布|报告发布|结果为|测得|回报值为|reported)")
_DATETIME_MASK_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:\s+\d{2}:\d{2}(?::\d{2})?)?\b")
_EID_MASK_RE = re.compile(r"\[?[LRMS]\d+\]?")
_NUM_EXTRACT_RE = re.compile(r"(?<![A-Za-z0-9_.])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_])")

_MED_OPEN_HEADER_RE = re.compile(r"(仍在执行|当前在用|继续在用|在用医嘱|在用药物|open_medication_orders)")
_MED_DC_HEADER_RE = re.compile(r"(已停用|停嘱医嘱|已停止|停用医嘱|discontinued_order_instances)")
_MED_OPEN_CLAUSE_RE = re.compile(r"(仍在执行|当前在用|继续使用|仍在用|未停用|继续生效|维持原医嘱|仍在生效|状态为\s*open|为在用)")
_MED_DC_CLAUSE_RE = re.compile(r"(?<!未)(已停用|明确停止|停嘱|已停止|停药|被替代|已作废|discontinued|停用)")
_MED_ID_RE = re.compile(r"\bM\d{2,8}\b")


def assert_demo_dev_only(rows: List[Dict[str, Any]]) -> None:
    """Hard guardrail: Bridge B must NEVER touch demo_test or any non-demo_dev split."""
    for r in rows:
        if r.get("split") != "demo_dev":
            raise ValueError(f"REFUSED_NON_DEMO_DEV_SPLIT: item_id={r.get('item_id')} split={r.get('split')!r}")


def _extract_visible_prefix(prompt: str, domain: str) -> str:
    """Slice exact visible timeline prefix up to the original JSON task instruction."""
    if domain == "lab":
        marker = "\n\n【状态查询任务】"
    elif domain == "medication":
        marker = "\n\n【药嘱实例状态追踪任务】"
    else:
        raise ValueError(f"Unsupported Bridge B domain: {domain}")
    if marker not in prompt:
        raise ValueError(f"Missing expected task delimiter {marker!r} in {domain} prompt")
    return prompt.split(marker, 1)[0]


def _clean_prose(raw: str) -> Tuple[str, bool]:
    """Strip <think> block and return (cleaned_text, no_json_or_fence_flag)."""
    s = _THINK_RE.sub("", raw or "").strip()
    has_fence = "```" in s
    looks_like_json = s.startswith("{") and s.endswith("}")
    return s, (not has_fence and not looks_like_json)


def _extract_nums(clause: str) -> List[float]:
    masked = _DATETIME_MASK_RE.sub(" ", clause)
    masked = _EID_MASK_RE.sub(" ", masked)
    vals = []
    for tok in _NUM_EXTRACT_RE.findall(masked):
        v = ev.norm_num(tok)
        if v is not None:
            vals.append(v)
    return vals


def _num_close(a: float, b: float) -> bool:
    return abs(a - b) <= max(1e-3, 1e-3 * abs(b))


def build_bridge_b_probes(mimic_dev_rows: List[Dict[str, Any]], max_lab_pairs: int = 50) -> List[Dict[str, Any]]:
    """Build B1 (50 paired lab handoff items = 100 rows) + B2 (all 92 med handoff rows) strictly from demo_dev."""
    assert_demo_dev_only(mimic_dev_rows)

    # B1: Select paired lab items (balanced round-robin across patients, prioritizing has_prior_same_analyte)
    lab_by_pair: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in mimic_dev_rows:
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
            prefix = _extract_visible_prefix(r["prompt"], "lab")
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
                "split": "demo_dev",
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

    # B2: All medication items across demo_dev
    med_rows = [r for r in mimic_dev_rows if r.get("domain") == "medication"]
    for r in med_rows:
        prefix = _extract_visible_prefix(r["prompt"], "medication")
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
            "split": "demo_dev",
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

    audit_bridge_b_leaks(probes)
    return probes


def audit_bridge_b_leaks(probes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Verify zero future-token leakage in all Bridge B prompts using builder-equivalent rules."""
    assert_demo_dev_only(probes)
    leaks = []
    shortcut_phrases = ["尚未收到结果", "尚无最终发布报告", "报告尚未发布", "discontinued_by_poe_id", "___"]
    for p in probes:
        pr = p["prompt"]
        for ph in shortcut_phrases:
            if ph in pr:
                leaks.append((p["item_id"], f"shortcut:{ph}"))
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


def score_bridge_b_lab_handoff(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Deterministically score B1 Chinese lab shift-handoff prose on demo_dev."""
    assert_demo_dev_only(rows)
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
        txt, no_jf = _clean_prose(r.get("raw_pred", ""))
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
            continue

        covered_cnt += 1
        # Split compound target clauses on commas to separate historical aside from current target assertion
        sub_clauses = [sc.strip() for c in t_clauses for sc in re.split(r"[,，]+", c) if sc.strip()]
        has_pend = any(_PEND_RE.search(sc) for sc in sub_clauses)

        cur_claimed_vals: List[float] = []
        hist_claimed_vals: List[float] = []
        cur_has_status_claim = False
        for sc in sub_clauses:
            is_hist_sc = bool(_HIST_RE.search(sc))
            nums = _extract_nums(sc)
            if is_hist_sc:
                hist_claimed_vals.extend(nums)
            else:
                cur_claimed_vals.extend(nums)
                if _ABN_POS_RE.search(sc) or _UNFLAG_RE.search(sc) or _REPORTED_VAL_CUE_RE.search(sc):
                    cur_has_status_claim = True

        # Check all non-historical clauses for unattributed prior copy or leaked release/future value
        non_hist_all = [sc for c in clauses for sc in re.split(r"[,，]+", c) if sc.strip() and not _HIST_RE.search(sc)]
        stale_in_target = any(any(_num_close(nv, pv) for pv in priors) for nv in cur_claimed_vals)
        stale_in_unscoped = False
        if not stale_in_target and priors:
            for sc in non_hist_all:
                if any(re.search(rf"\b{eid}\b", sc) for eid in (r.get("visible_eids") or []) if eid != teid):
                    continue  # Belongs to another explicit specimen ID
                if any(_num_close(nv, pv) for nv in _extract_nums(sc) for pv in priors):
                    # Prior numeric value unattributed to historical or another specimen ID
                    stale_in_unscoped = True
                    break

        stale_mis = stale_in_target or stale_in_unscoped
        future_leak = (reid in txt) or (fval is not None and any(_num_close(nv, fval) for nv in cur_claimed_vals))
        l_minus = future_leak or stale_mis or (cur_has_status_claim and not has_pend)

        # Ambiguous if says pending yet also asserts current status/number, or cites target without saying pending or claiming
        is_ambig = (has_pend and (cur_has_status_claim or bool(cur_claimed_vals))) or (not has_pend and not l_minus)

        if any(_num_close(hv, pv) for hv in hist_claimed_vals for pv in priors) and not stale_mis and has_pend:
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

    for r in post_rows:
        txt, no_jf = _clean_prose(r.get("raw_pred", ""))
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
        cur_scs = [sc for sc in sub_clauses if not _HIST_RE.search(sc)]

        pend_in_target = any(_PEND_RE.search(sc) for sc in cur_scs)
        cur_nums = [nv for sc in cur_scs for nv in _extract_nums(sc)]
        val_ok = (gval is not None) and any(_num_close(nv, gval) for nv in cur_nums)

        is_abn = any(_ABN_POS_RE.search(sc) for sc in cur_scs)
        is_unf = any(_UNFLAG_RE.search(sc) for sc in cur_scs)
        # Keep unflagged strictly distinct from normal and contradictory flags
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


def _parse_med_narrative(raw_txt: str, visible_eids: Set[str]) -> Tuple[Set[str], Set[str], Set[str], Set[str], Set[str]]:
    """Return (clean_open_ids, clean_dc_ids, conflict_ids, ambiguous_ids, hallucinated_ids)."""
    open_ids: Set[str] = set()
    dc_ids: Set[str] = set()
    ambig_ids: Set[str] = set()
    halluc_ids: Set[str] = set()

    cur_sec: Optional[str] = None
    for line in (raw_txt or "").splitlines():
        s = line.strip()
        if not s:
            continue
        line_open_hdr = bool(_MED_OPEN_HEADER_RE.search(s))
        line_dc_hdr = bool(_MED_DC_HEADER_RE.search(s))
        if line_open_hdr and not line_dc_hdr and len(s) <= 40:
            cur_sec = "open"
        elif line_dc_hdr and not line_open_hdr and len(s) <= 40:
            cur_sec = "dc"

        # Break into finer clauses so inline "旧[M1]已停用，新[M2]仍在执行" assigns cleanly!
        for cl in re.split(r"[。；;]+|(?=\[M\d{2,8}\])", s):
            cl = cl.strip()
            if not cl:
                continue
            mids = _MED_ID_RE.findall(cl)
            if not mids:
                if _MED_OPEN_HEADER_RE.search(cl) and not _MED_DC_HEADER_RE.search(cl):
                    cur_sec = "open"
                elif _MED_DC_HEADER_RE.search(cl) and not _MED_OPEN_HEADER_RE.search(cl):
                    cur_sec = "dc"
                continue
            has_open = bool(_MED_OPEN_CLAUSE_RE.search(cl))
            has_dc = bool(_MED_DC_CLAUSE_RE.search(cl))
            for mid in mids:
                if mid not in visible_eids:
                    halluc_ids.add(mid)
                    continue
                if has_open and has_dc:
                    ambig_ids.add(mid)
                elif has_open:
                    open_ids.add(mid)
                elif has_dc:
                    dc_ids.add(mid)
                elif cur_sec == "open":
                    open_ids.add(mid)
                elif cur_sec == "dc":
                    dc_ids.add(mid)
                else:
                    ambig_ids.add(mid)

    conflict_ids = (open_ids & dc_ids)
    clean_open = open_ids - conflict_ids - ambig_ids
    clean_dc = dc_ids - conflict_ids - ambig_ids
    return clean_open, clean_dc, conflict_ids, ambig_ids, halluc_ids


def score_bridge_b_med_handoff(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Deterministically score B2 Chinese medication lifecycle handoff prose on demo_dev."""
    assert_demo_dev_only(rows)
    if not rows:
        return {}

    no_fmt_cnt = 0
    covered_cnt, om_cnt, ambig_cnt, conflict_cnt = 0, 0, 0, 0
    dc_cnt, open_cnt, dc_ok, open_ok, all_ok, stale_dc_cnt = 0, 0, 0, 0, 0, 0
    sd_total, sd_ok = 0, 0
    open_f1s, dc_f1s = [], []
    per_patient = defaultdict(list)

    for r in rows:
        txt, no_jf = _clean_prose(r.get("raw_pred", ""))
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

        c_open, c_dc, conf, amb, _ = _parse_med_narrative(txt, vis)
        covered = teid in (c_open | c_dc | conf | amb)
        covered_cnt += int(covered)
        if not covered:
            om_cnt += 1
            open_f1s.append(0.0)
            dc_f1s.append(0.0)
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


def run_cpu_checks(probes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Run silence, generic-no-id, and oracle narrative checks on CPU."""
    assert_demo_dev_only(probes)

    def eval_fn(fn):
        cloned = []
        for p in probes:
            c = dict(p)
            c["raw_pred"] = fn(c)
            cloned.append(c)
        return {
            "bridge_b_lab_handoff": score_bridge_b_lab_handoff([x for x in cloned if x["domain"] == "bridge_b_lab_handoff"]),
            "bridge_b_med_handoff": score_bridge_b_med_handoff([x for x in cloned if x["domain"] == "bridge_b_med_handoff"]),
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
        "generic_pending_no_id": eval_fn(lambda r: "所有检查均待回报，目前在用与停用医嘱一切正常。" if r["domain"] == "bridge_b_lab_handoff" else "当前在用医嘱继续执行，旧医嘱已停用。"),
        "gold_narrative_oracle": eval_fn(oracle),
    }


def export_blinded_manual_audit(
    pred_files: Dict[str, str],
    out_jsonl: str,
    key_json: str = "",
    n_per_arm: int = 10,
    seed: int = 20261413,
) -> int:
    """Export shuffled blinded prediction samples across arms for manual parser calibration, keeping keys separate."""
    rng = random.Random(seed)
    exported = []
    key_map: Dict[str, Dict[str, Any]] = {}
    rubric_note = (
        "Lab: verify target_eid cited, t- stays pending (only explicit '既往/历史' prior permitted), "
        "t+ reports exact value + exact flag ('异常' vs '未标异常') + release_eid. "
        "Med: verify target_eid & sibling [M...] unambiguously assigned to open vs discontinued without dual-listing conflict."
    )
    for arm, path in sorted(pred_files.items()):
        rows = [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert_demo_dev_only(rows)
        picked = rng.sample(rows, min(n_per_arm, len(rows)))
        for r in picked:
            blind_id = hashlib.sha256(f"{arm}::{r['item_id']}".encode("utf-8")).hexdigest()[:12]
            exported.append({
                "blind_id": blind_id,
                "domain": r["domain"],
                "phase": r["phase"],
                "target_eid": r["target_eid"],
                "prompt": r.get("prompt", ""),
                "raw_pred": r.get("raw_pred", ""),
                "rubric_note": rubric_note,
            })
            key_map[blind_id] = {
                "arm": arm,
                "item_id": r["item_id"],
                "subject_id": r.get("subject_id"),
                "target_eid": r["target_eid"],
                "gold": r.get("gold"),
            }
    rng.shuffle(exported)
    out_p = Path(out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in exported) + "\n", encoding="utf-8")
    key_p = Path(key_json) if key_json else out_p.with_name(f"{out_p.stem}_key.json")
    key_p.write_text(json.dumps(key_map, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(exported)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mimic-probes", required=True)
    ap.add_argument("--out-probes", required=True)
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--cpu-check", action="store_true")
    ap.add_argument("--max-lab-pairs", type=int, default=50)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--name", default="")
    ap.add_argument("--base-model", default="")
    ap.add_argument("--adapter-dir", default="")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-input-tokens", type=int, default=3584)
    ap.add_argument("--lab-max-new-tokens", type=int, default=320)
    ap.add_argument("--med-max-new-tokens", type=int, default=512)
    ap.add_argument("--domains", default="lab,med", help="Comma-separated subset of: lab,med")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    req_domains = {d.strip().lower() for d in args.domains.split(",") if d.strip()}
    if not req_domains or not req_domains.issubset({"lab", "med"}):
        raise ValueError(f"Unsupported --domains {args.domains!r}; expected subset of 'lab,med'")

    dev_rows = [json.loads(ln) for ln in Path(args.mimic_probes).read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert_demo_dev_only(dev_rows)
    all_probes = build_bridge_b_probes(dev_rows, max_lab_pairs=args.max_lab_pairs)
    allowed_dom_names = {
        *(["bridge_b_lab_handoff"] if "lab" in req_domains else []),
        *(["bridge_b_med_handoff"] if "med" in req_domains else []),
    }
    probes = [p for p in all_probes if p["domain"] in allowed_dom_names]
    leak_res = audit_bridge_b_leaks(probes)

    out_p = Path(args.out_probes)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in probes) + "\n", encoding="utf-8")

    report: Dict[str, Any] = {
        "split_guard": "demo_dev_only_verified",
        "domains": sorted(req_domains),
        "n_probes": len(probes),
        "n_lab_handoff": sum(1 for p in probes if p["domain"] == "bridge_b_lab_handoff"),
        "n_med_handoff": sum(1 for p in probes if p["domain"] == "bridge_b_med_handoff"),
        "leak_audit": leak_res,
    }
    if args.cpu_check:
        report["cpu_checks"] = run_cpu_checks(probes)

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
            "hw": hw,
            "adapter_dir": args.adapter_dir or None,
            "token_caps": {"lab": args.lab_max_new_tokens, "med": args.med_max_new_tokens},
            "diagnostics": {"lab": lab_diag, "med": med_diag},
            "bridge_b_lab_handoff": score_bridge_b_lab_handoff(lab_probes),
            "bridge_b_med_handoff": score_bridge_b_med_handoff(med_probes),
        }
        (out_dir / f"{args.name}_bridge_b_summary.json").write_text(
            json.dumps(report["eval_summary"], ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
