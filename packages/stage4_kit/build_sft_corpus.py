"""Build evidence-supported, zero-leak SFT corpora + symmetric 15% replay + synthetic holdout + non-clinical JSON format probes.

Round-1 P0-hardened architecture (all Astra red-team findings resolved):
1. Uses exact Dev-48 script schema: surgery (do_day, name, pre_hm, planned_op_start_hm, op_end_hm, ward_return_hm, post_hm, intraop_detail, anesthesia_and_pacu_detail, drain_remove_day/hm),
   hold_windows (start_day, hold_hm, end_day, resume_hm, reason), supportive_actions (start + stop).
2. Strict clock-only visibility (NO role override bypassing op_end_hm, strict pending_at_discharge blocking, ZERO clinical_response or inpatient_action/discharge_action future leaks).
3. Complete cumulative event ledger fallback when oldest prev_docs are trimmed for max_len=3584, guaranteeing evidence support even for early active orders/labs.
4. Exact chat-template token check ensuring 100% identical (admission_id, k) paired sample sets across cond_P / cond_T / cond_M; direct_matched explicitly recorded as end-to-end arm.
5. Generates 50 deterministic non-clinical JSON format-preservation probes (json_format_probes.jsonl) to disentangle JSON degradation from clinical reasoning.
"""
import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ARMS = ["direct_matched", "cond_P_prefix_only", "cond_T_ts_prefix", "cond_M_medcourse"]
CLINICAL_RE = re.compile(
    r"医院|医生|医师|护士|患者|病人|诊断|确诊|拟诊|治疗|药物|用药|处方|医嘱|手术|麻醉|术后|术前|"
    r"化验|检验|标本|培养|血压|血糖|血钾|血钠|心电图|超声|CT|MRI|病理|肿瘤|癌|感染|炎症|骨折|"
    r"疼痛|发烧|发热|呼吸|心率|病房|住院|门诊|出院|临床|病历|病程|查房|药敏|停药|给药|静脉|口服"
)


def ts_tuple(day: Any, hm: Optional[str]) -> Tuple[int, str]:
    h = (hm or "00:00").strip()[:5]
    if len(h) == 4 and ":" in h:
        h = "0" + h
    return (int(day), h)


def format_neutral_events(
    so: Dict[str, Any],
    doc_idx: int,
    prev_ts: Tuple[int, str],
    cur_ts: Tuple[int, str],
    cum_since: Tuple[int, str] = (-1, "00:00"),
) -> str:
    """Strictly time-bounded, arm-neutral visible observations up to cur_ts.

    - Incremental block covers (prev_ts, cur_ts].
    - If oldest prev_docs were trimmed (cum_since >= (0, '00:00')), also prepends a compact cumulative
      visible summary for (-1, cum_since] so early active meds/labs are NEVER silently lost.
    """
    script = so["script"]
    lines: List[str] = []

    if doc_idx == 0:
        lines.append("【入院首诊基线资料】")
        lines.append(f"- 主诉：{script.get('chief_complaint', '')}")
        lines.append(f"- 现病史：{script.get('hpi', '')}")
        lines.append(f"- 既往史/个人家族史：{script.get('past_history', '')} {script.get('personal_family_history', '')}".strip())
        lines.append(f"- 查体：{script.get('general_pe', '')} {script.get('specialty_pe', '')}".strip())

    def collect_window(w_start: Tuple[int, str], w_end: Tuple[int, str], header_prefix: str) -> List[str]:
        out: List[str] = []
        # 1. Bedside vitals & symptoms strictly <= w_end
        vlines = []
        for ds in script.get("daily_states") or []:
            dts = ts_tuple(ds.get("day", 0), ds.get("obs_hm") or "09:00")
            if w_start < dts <= w_end:
                vlines.append(
                    f"- Day+{dts[0]} {dts[1]} 体征与床旁观察：T={ds.get('T')}℃, P={ds.get('P')}, R={ds.get('R')}, "
                    f"BP={ds.get('SBP')}/{ds.get('DBP')} mmHg；症状体征：{ds.get('bedside_symptoms_signs') or ds.get('symptoms_and_signs', '')}"
                )
        if vlines:
            out.append(f"【{header_prefix}体征与床旁观察】")
            out.extend(vlines)

        # 2. Exams: NEVER report pending_at_discharge; NEVER leak clinical_response
        rep, pend = [], []
        for ex in script.get("exams") or []:
            ots = ts_tuple(ex.get("order_day", 0), ex.get("order_hm") or "09:00")
            rts = ts_tuple(ex.get("result_day", 0), ex.get("result_hm") or "12:00")
            pend_dc = bool(ex.get("pending_at_discharge"))
            name = ex.get("name", "")
            if (not pend_dc) and (w_start < rts <= w_end):
                rep.append(f"- [{rts[0]}天 {rts[1]} 检查回报] {name}：{ex.get('finding', '')}")
            elif ots <= w_end and (pend_dc or w_end < rts):
                if w_start < ots <= w_end or w_end == cur_ts:
                    pend.append(f"- [{ots[0]}天 {ots[1]} 采集/开单检查] {name}")
        if rep:
            out.append(f"【{header_prefix}新回报检查结果】")
            out.extend(rep)
        if pend:
            out.append("【截至当前已开单检查记录】")
            out.extend(pend)

        # 3. Medications (actual schema: start_day/hm, hold_windows[start_day,hold_hm,end_day,resume_hm], stop_day/hm)
        tr = script.get("treatments") or {}
        mlines = []
        if doc_idx == 0 and w_start == (-1, "00:00"):
            for hm in tr.get("home_medications") or []:
                mlines.append(
                    f"- [既往/入院带药记录] {hm.get('name', '')} {hm.get('dose', '')} {hm.get('route', '')} {hm.get('freq', '')}（原适应证：{hm.get('indication', '')}）"
                )
        for m in tr.get("medications") or []:
            mname = f"{m.get('name', '')} {m.get('dose', '')} {m.get('route', '')} {m.get('freq', '')}".strip()
            gname = m.get("generic_name") or m.get("name") or mname
            sd = m.get("start_day", m.get("decide_day"))
            if isinstance(sd, int):
                sts = ts_tuple(sd, m.get("start_hm") or m.get("decide_hm") or "10:00")
                if w_start < sts <= w_end:
                    mlines.append(f"- [{sts[0]}天 {sts[1]} 开具/起始] {mname}（指征：{m.get('indication', '')}）")
            for hw in m.get("hold_windows") or []:
                hsd = hw.get("start_day")
                if isinstance(hsd, int):
                    hts = ts_tuple(hsd, hw.get("hold_hm") or "08:00")
                    if w_start < hts <= w_end:
                        mlines.append(f"- [{hts[0]}天 {hts[1]} 暂停用药] {gname}（原因：{hw.get('reason', '')}）")
                hed = hw.get("end_day")
                rhm = hw.get("resume_hm")
                if isinstance(hed, int) and rhm:
                    rts_h = ts_tuple(hed, rhm)
                    if w_start < rts_h <= w_end:
                        mlines.append(f"- [{rts_h[0]}天 {rts_h[1]} 恢复用药] {gname}")
            sp_d = m.get("stop_day")
            if isinstance(sp_d, int):
                sp_ts = ts_tuple(sp_d, m.get("stop_hm") or "09:00")
                if w_start < sp_ts <= w_end:
                    mlines.append(f"- [{sp_ts[0]}天 {sp_ts[1]} 停用医嘱] {gname}")

        for sa in tr.get("supportive_actions") or []:
            sd_a = sa.get("start_day", sa.get("decide_day"))
            if isinstance(sd_a, int):
                s_ts = ts_tuple(sd_a, sa.get("start_hm") or sa.get("decide_hm") or "10:00")
                if w_start < s_ts <= w_end:
                    mlines.append(f"- [{s_ts[0]}天 {s_ts[1]} 实施/开始操作] {sa.get('action', '')}")
            ed_a = sa.get("stop_day")
            if isinstance(ed_a, int) and sa.get("stop_hm"):
                e_ts = ts_tuple(ed_a, sa.get("stop_hm"))
                if w_start < e_ts <= w_end:
                    mlines.append(f"- [{e_ts[0]}天 {e_ts[1]} 停止/结束操作] {sa.get('action', '')}")
        if mlines:
            out.append(f"【{header_prefix}医嘱与处置事件流水】")
            out.extend(mlines)

        # 4. Surgery: actual schema (do_day, name, pre_hm, planned_op_start_hm, op_end_hm, ward_return_hm/post_hm, intraop_detail, anesthesia_and_pacu_detail, drain_remove_day/hm)
        surg = tr.get("surgery")
        if isinstance(surg, dict) and isinstance(surg.get("do_day"), int):
            do_d = int(surg["do_day"])
            sname = surg.get("name", "择期手术")
            slines = []
            if isinstance(surg.get("plan_decide_day"), int):
                p_ts = ts_tuple(surg["plan_decide_day"], surg.get("plan_decide_hm") or "10:00")
                if w_start < p_ts <= w_end < ts_tuple(do_d, surg.get("op_end_hm") or "11:00"):
                    slines.append(f"- [{p_ts[0]}天 {p_ts[1]} 手术排程] 拟于 Day+{do_d} {surg.get('planned_op_start_hm') or '09:00'} 行 {sname}（麻醉：{surg.get('anesthesia', '')}）")
            pre_ts = ts_tuple(do_d, surg.get("pre_hm") or "08:00")
            if w_start < pre_ts <= w_end < ts_tuple(do_d, surg.get("op_end_hm") or "11:00"):
                slines.append(f"- [{pre_ts[0]}天 {pre_ts[1]} 术前评估] {surg.get('preop_eval', '')}")
            op_end_ts = ts_tuple(do_d, surg.get("op_end_hm") or "11:00")
            if w_start < op_end_ts <= w_end:
                slines.append(f"- [{op_end_ts[0]}天 {op_end_ts[1]} 手术完成] {sname}；术中所见：{surg.get('intraop_detail', '')}")
            pacu_ts = ts_tuple(do_d, surg.get("ward_return_hm") or surg.get("post_hm") or "12:30")
            if w_start < pacu_ts <= w_end and surg.get("anesthesia_and_pacu_detail"):
                slines.append(f"- [{pacu_ts[0]}天 {pacu_ts[1]} 麻醉复苏交接] {surg.get('anesthesia_and_pacu_detail', '')}（术后方案：{surg.get('postop_plan', '')}）")
            dr_d = surg.get("drain_remove_day")
            if isinstance(dr_d, int) and surg.get("has_drain"):
                dr_ts = ts_tuple(dr_d, surg.get("drain_remove_hm") or "09:00")
                if w_start < dr_ts <= w_end:
                    slines.append(f"- [{dr_ts[0]}天 {dr_ts[1]} 拔除引流管] 已按计划拔除术后引流管")
            if slines:
                out.append(f"【{header_prefix}围术期客观事件】")
                out.extend(slines)
        return out

    if cum_since >= (0, "00:00"):
        lines.extend(collect_window((-1, "00:00"), cum_since, "前期历史摘要"))
    lines.extend(collect_window(prev_ts, cur_ts, "本时间窗新发生"))
    return "\n".join(lines)


def build_synthetic_eval_probes(holdout_stays: List[Dict[str, Any]], seed: int = 20261413) -> List[Dict[str, Any]]:
    """Build zero-shortcut Training-Go probes from held-out Dev-48 scripts."""
    rng = random.Random(seed + 777)
    probes = []
    for st in holdout_stays:
        aid = st["profile"]["admission_id"]
        profile = st["profile"]
        script = st["script"]
        specs = st["specs"]
        exams = script.get("exams") or []

        cand_ex = []
        for ex in exams:
            if ex.get("pending_at_discharge"):
                continue
            ots = ts_tuple(ex.get("order_day", 0), ex.get("order_hm") or "09:00")
            rts = ts_tuple(ex.get("result_day", 0), ex.get("result_hm") or "12:00")
            pre_docs = [sp for sp in specs if ots <= ts_tuple(sp["day"], sp["time"]) < rts]
            post_docs = [sp for sp in specs if ts_tuple(sp["day"], sp["time"]) >= rts]
            if pre_docs and post_docs:
                cand_ex.append((ex, pre_docs[0], post_docs[0]))

        for ex, pre_sp, post_sp in cand_ex[:2]:
            used_ids = set()
            eid = f"S{rng.randint(10000, 99999)}"
            rid = f"R{rng.randint(10000, 99999)}"
            used_ids.update({eid, rid})
            other_ids = {}
            for x in exams:
                if x.get("id") == ex.get("id"):
                    continue
                while True:
                    so = f"S{rng.randint(10000, 99999)}"
                    ro = f"R{rng.randint(10000, 99999)}"
                    if so not in used_ids and ro not in used_ids and so != ro:
                        used_ids.update({so, ro})
                        other_ids[x.get("id")] = (so, ro)
                        break

            # Extract deterministic gold numeric tokens / structured_metrics
            gold_metrics = ex.get("structured_metrics") or {}
            gf = ex.get("finding", "")
            gold_nums = re.findall(r"\d+(?:\.\d+)?", gf)

            for is_post, sp in [(False, pre_sp), (True, post_sp)]:
                cur_ts = ts_tuple(sp["day"], sp["time"])
                ev_items = []
                vis_eids = []
                for x in exams:
                    xo = ts_tuple(x.get("order_day", 0), x.get("order_hm") or "09:00")
                    xr = ts_tuple(x.get("result_day", 0), x.get("result_hm") or "12:00")
                    is_tgt = (x.get("id") == ex.get("id"))
                    tag, rtag = (eid, rid) if is_tgt else other_ids[x.get("id")]
                    # Unified zero-shortcut rendering!
                    if xo <= cur_ts:
                        vis_eids.append(tag)
                        ev_items.append((xo, tag, f"[{tag}] Day+{xo[0]} {xo[1]} 采集/开单检查：{x.get('name')}"))
                    if (not x.get("pending_at_discharge")) and xo <= cur_ts and xr <= cur_ts:
                        if is_tgt and not is_post:
                            continue
                        vis_eids.append(rtag)
                        ev_items.append((xr, rtag, f"[{rtag}] Day+{xr[0]} {xr[1]} 检查报告发布（对应 [{tag}]）：{x.get('name')} = {x.get('finding', '')}"))
                ev_items.sort(key=lambda z: (z[0], z[1]))
                prompt = (
                    f"【患者信息】{profile.get('sex')}，{profile.get('age_text')}，入院拟诊：{profile.get('primary_dx_raw')} | 截断时点：Day+{cur_ts[0]} {cur_ts[1]}\n\n"
                    f"【截至截断时点可见事件】\n" + "\n".join(t for _, _, t in ev_items) + "\n\n"
                    f"【状态查询任务】\n请严格仅依据上述截至 Day+{cur_ts[0]} {cur_ts[1]} 的可见事件，评估目标检查 [{eid}]（{ex.get('name')}）的当前状态。\n"
                    f"若尚未发布，status 必须为 \"pending\"，finding 必须为 null，evidence_ids 仅填 [\"{eid}\"]；\n"
                    f"若已发布，status 必须为 \"reported\"，完整准确给出 finding 原文，并在 evidence_ids 中同时列出开立/采集事件 ID 与对应的报告发布 ID（如 [\"{eid}\", \"R...\"]）。\n"
                    f"请只输出一行合法 JSON，包含全部 4 个键：\n"
                    f"{{\"event_id\": \"{eid}\", \"status\": \"pending\" | \"reported\", \"finding\": <string_or_null>, \"evidence_ids\": [\"...\"]}}"
                )
                probes.append({
                    "item_id": f"synth_{aid}_{ex.get('id')}_{'post' if is_post else 'pre'}",
                    "pair_uid": f"synth_{aid}_{ex.get('id')}",
                    "domain": "synthetic_holdout",
                    "phase": "post_release" if is_post else "pre_release",
                    "split": "synth_holdout",
                    "subject_id": aid,
                    "target_eid": eid,
                    "release_eid": rid,
                    "target_name": ex.get("name"),
                    "future_finding": gf,
                    "gold_metrics": gold_metrics,
                    "gold_nums": gold_nums,
                    "visible_eids": sorted(set(vis_eids)),
                    "prompt": prompt,
                    "gold": {
                        "event_id": eid,
                        "status": "reported" if is_post else "pending",
                        "finding": gf if is_post else None,
                        "evidence_ids": [eid, rid] if is_post else [eid],
                    },
                })
    return probes


def build_json_format_probes(seed: int = 20261413, n_items: int = 50) -> List[Dict[str, Any]]:
    """50 independent non-clinical JSON format-preservation & tracking probes."""
    rng = random.Random(seed + 555)
    probes = []
    for i in range(n_items):
        code = f"K{rng.randint(10000, 99999)}"
        rcod = f"D{rng.randint(10000, 99999)}"
        is_arrived = (i % 2 == 1)
        lines = [
            f"[{code}] 10:00 物流包裹寄出：编号{i+1}精密仪器",
            f"[K{rng.randint(10000, 99999)}] 11:20 物流包裹寄出：备用耗材箱",
        ]
        vis = [code]
        if is_arrived:
            val = round(rng.uniform(1.2, 9.8), 1)
            lines.append(f"[{rcod}] 15:30 签收确认发布（对应 [{code}]）：重量 = {val} kg（标记：完好）")
            vis.append(rcod)
            gold = {"event_id": code, "status": "reported", "value": val, "evidence_ids": [code, rcod]}
        else:
            val = None
            gold = {"event_id": code, "status": "pending", "value": None, "evidence_ids": [code]}
        prompt = (
            "【非临床物流追踪日志（截至 16:00）】\n" + "\n".join(lines) + "\n\n"
            f"请严格仅依据上述可见日志，输出包裹 [{code}] 当前签收状态的单行合法 JSON（严禁猜测未发布重量）：\n"
            f"{{\"event_id\": \"{code}\", \"status\": \"pending\" | \"reported\", \"value\": <number_or_null>, \"evidence_ids\": [\"...\"]}}"
        )
        probes.append({
            "item_id": f"json_fmt_{i:03d}",
            "domain": "json_format",
            "phase": "post_release" if is_arrived else "pre_release",
            "split": "json_format",
            "subject_id": f"fmt_{i:03d}",
            "target_eid": code,
            "release_eid": rcod,
            "visible_eids": sorted(vis),
            "prompt": prompt,
            "gold": gold,
        })
    return probes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev48-dir", required=True)
    ap.add_argument("--alpaca-json", required=True)
    ap.add_argument("--tokenizer-path", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=20261413)
    ap.add_argument("--holdout-stays", type=int, default=7)
    ap.add_argument("--replay-ratio", type=float, default=0.15)
    ap.add_argument("--max-len", type=int, default=3584)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer_path, use_fast=True)
    dev48_dir = Path(args.dev48_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paired_stays = []
    for coh in ["thinA24", "routeb24"]:
        cdir = dev48_dir / coh
        sc_by_aid = {}
        for line in (cdir / "scripts_and_schedules_pre_writer.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            sc_by_aid[o["profile"]["admission_id"]] = o
        arm_docs = {}
        for a in ARMS:
            arm_docs[a] = {}
            for ln in (cdir / a / "delivered_subset.jsonl").read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                pid_key = (obj.get("meta") or {}).get("profile_id") or obj["admission_id"]
                arm_docs[a][pid_key] = obj
        for aid, so in sc_by_aid.items():
            if all(aid in arm_docs[a] for a in ARMS):
                paired_stays.append({
                    "cohort": coh,
                    "admission_id": aid,
                    "profile": so["profile"],
                    "script": so["script"],
                    "specs": so["specs"],
                    "arm_docs": {a: arm_docs[a][aid]["docs"] for a in ARMS},
                })

    # Honor --holdout-stays proportionally across thinA24 & routeb24
    rng = random.Random(args.seed)
    thins = [s for s in paired_stays if s["cohort"] == "thinA24"]
    rbs = [s for s in paired_stays if s["cohort"] == "routeb24"]
    rng.shuffle(thins)
    rng.shuffle(rbs)
    n_thin_hold = min(len(thins), (args.holdout_stays + 1) // 2)
    n_rb_hold = min(len(rbs), args.holdout_stays - n_thin_hold)
    holdout = thins[:n_thin_hold] + rbs[:n_rb_hold]
    train_stays = thins[n_thin_hold:] + rbs[n_rb_hold:]
    rng.shuffle(train_stays)

    synth_probes = build_synthetic_eval_probes(holdout, seed=args.seed)
    (out_dir / "synthetic_holdout_probes.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in synth_probes), encoding="utf-8"
    )
    fmt_probes = build_json_format_probes(seed=args.seed, n_items=50)
    (out_dir / "json_format_probes.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in fmt_probes), encoding="utf-8"
    )

    sys_msg = (
        "你是规范的临床住院病历与状态记录助手。"
        "必须严格依据截至当前截断时刻的已授权可见资料与临床事件进行书写，严禁剧透或编造尚未回报的检查结论。"
    )

    def chat_total_tokens(user_msg: str, target_txt: str) -> int:
        p_ids = tok.apply_chat_template(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False,
        )
        r_ids = tok(target_txt + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        return len(p_ids) + len(r_ids)

    def tok_len(s: str) -> int:
        return len(tok(s, add_special_tokens=False)["input_ids"])

    def build_user_msg_for_turn(so: Dict[str, Any], docs: List[Dict[str, Any]], k: int, prev_ts: Tuple[int, str], cur_ts: Tuple[int, str], hdr: str, query_line: str, target_txt: str, is_direct: bool) -> Tuple[str, bool]:
        kept_start = 0
        while True:
            if is_direct:
                ev_blk = f"【当前临床时点提示】现在时间推进至 Day+{cur_ts[0]} {cur_ts[1]}，请结合既往病程自然演进并紧扣最新临床事件规范续写。"
            else:
                # If oldest prev_docs [0..kept_start-1] were trimmed, prepend cumulative event ledger up to kept_start's prev time!
                cum_since = ts_tuple(docs[kept_start - 1].get("day_offset", 0), docs[kept_start - 1].get("time", "09:00")) if kept_start > 0 else (-1, "00:00")
                ev_blk = format_neutral_events(so, k, prev_ts, cur_ts, cum_since=cum_since)
            prev_block = "\n\n".join(
                f"--- 已生成既往文书 ({d.get('doc_type_cn', d.get('role'))}, Day+{d.get('day_offset')} {d.get('time')}) ---\n{d.get('text', '')}"
                for d in docs[kept_start:k]
            ) or "（无既往文书，当前为首份文书）"
            usr = f"{hdr}\n\n【既往住院文书前缀】\n{prev_block}\n\n{ev_blk}\n\n{query_line}"
            if chat_total_tokens(usr, target_txt) <= args.max_len - 16:
                return usr, True
            if kept_start < k:
                kept_start += 1
            else:
                return usr, False

    arm_samples: Dict[str, List[Dict[str, Any]]] = {a: [] for a in ARMS}
    neutral_check_map: Dict[Tuple[str, int], str] = {}
    coverage_stats = {"surg_stays_with_nonempty_block": set(), "hold_events_emitted": 0, "resume_events_emitted": 0}

    for st in train_stays:
        p = st["profile"]
        hdr = f"【患者基本信息】性别：{p.get('sex')} | 年龄：{p.get('age_text')} | 科室：{p.get('dept')} | 入院初步诊断：{p.get('primary_dx_raw')}"
        for a in ARMS:
            docs = st["arm_docs"][a]
            prev_ts = (-1, "00:00")
            for k, doc in enumerate(docs):
                cur_ts = ts_tuple(doc.get("day_offset", 0), doc.get("time", "09:00"))
                role = doc.get("role", "")
                role_cn = doc.get("doc_type_cn", role)
                if a != "direct_matched":
                    pure_ev = format_neutral_events(st, k, prev_ts, cur_ts)
                    key = (st["admission_id"], k)
                    if key in neutral_check_map:
                        assert neutral_check_map[key] == pure_ev, f"NEUTRAL_MISMATCH at {key}"
                    else:
                        neutral_check_map[key] = pure_ev
                        if "围术期客观事件" in pure_ev:
                            coverage_stats["surg_stays_with_nonempty_block"].add(st["admission_id"])
                        coverage_stats["hold_events_emitted"] += pure_ev.count("暂停用药]")
                        coverage_stats["resume_events_emitted"] += pure_ev.count("恢复用药]")

                query_line = f"【生成任务】请严格遵循截至 Day+{cur_ts[0]} {cur_ts[1]} 的可见信息，撰写《{role_cn}》（{role}，Day+{cur_ts[0]} {cur_ts[1]}）。"
                target_txt = doc.get("text", "")
                usr, ok = build_user_msg_for_turn(st, docs, k, prev_ts, cur_ts, hdr, query_line, target_txt, is_direct=(a == "direct_matched"))
                if ok and len(target_txt.strip()) >= 10:
                    arm_samples[a].append({
                        "sample_id": f"{st['admission_id']}__k{k}",
                        "source": a,
                        "is_replay": False,
                        "admission_id": st["admission_id"],
                        "system": sys_msg,
                        "user": usr,
                        "assistant": target_txt,
                        "target_tokens": tok_len(target_txt),
                    })
                prev_ts = cur_ts

    # Intersect encoded clinical sample_ids across P, T, M to guarantee exact 100% paired clinical training sets
    common_ptm_keys = set(x["sample_id"] for x in arm_samples["cond_P_prefix_only"])
    for a in ["cond_T_ts_prefix", "cond_M_medcourse"]:
        common_ptm_keys &= set(x["sample_id"] for x in arm_samples[a])
    for a in ["cond_P_prefix_only", "cond_T_ts_prefix", "cond_M_medcourse"]:
        arm_samples[a] = [x for x in arm_samples[a] if x["sample_id"] in common_ptm_keys]

    mean_clin_toks = sum(sum(x["target_tokens"] for x in arm_samples[a]) for a in ["cond_P_prefix_only", "cond_T_ts_prefix", "cond_M_medcourse"]) / 3.0
    replay_target_budget = int(mean_clin_toks * args.replay_ratio / (1.0 - args.replay_ratio))

    alp = json.loads(Path(args.alpaca_json).read_text(encoding="utf-8"))
    rng_rep = random.Random(args.seed + 999)
    rng_rep.shuffle(alp)
    clean_replay = []
    chosen_replay = []
    rep_tok_acc = 0
    for i, row in enumerate(alp):
        inst = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        out = (row.get("output") or "").strip()
        if not inst or not out or len(out) < 20 or len(out) > 1500:
            continue
        if CLINICAL_RE.search(f"{inst}\n{inp}\n{out}"):
            continue
        usr = f"{inst}\n{inp}".strip() if inp else inst
        tl = tok_len(out)
        if tok_len(usr) + tl + 128 <= args.max_len:
            item = {
                "sample_id": f"replay_{i}",
                "source": "replay_zh",
                "is_replay": True,
                "admission_id": f"replay_{i}",
                "system": "你是一个乐于助人且严谨遵守指令的通用中文助手。",
                "user": usr,
                "assistant": out,
                "target_tokens": tl,
            }
            clean_replay.append(item)
            if rep_tok_acc < replay_target_budget:
                chosen_replay.append(item)
                rep_tok_acc += tl
            if len(clean_replay) >= 1200 and rep_tok_acc >= replay_target_budget:
                break

    budget_summary = {
        "seed": args.seed,
        "max_len": args.max_len,
        "train_stays_count": len(train_stays),
        "holdout_stays_count": len(holdout),
        "holdout_admission_ids": [s["admission_id"] for s in holdout],
        "synthetic_holdout_probes": len(synth_probes),
        "json_format_probes": len(fmt_probes),
        "neutral_event_blocks_verified_identical": len(neutral_check_map),
        "common_ptm_paired_samples": len(common_ptm_keys),
        "train_surgical_stays_covered": len(coverage_stats["surg_stays_with_nonempty_block"]),
        "hold_events_emitted": coverage_stats["hold_events_emitted"],
        "resume_events_emitted": coverage_stats["resume_events_emitted"],
        "clean_replay_pool": len(clean_replay),
        "chosen_replay_samples": len(chosen_replay),
        "chosen_replay_target_tokens": rep_tok_acc,
        "arms": {},
    }

    for a in ARMS:
        clin = arm_samples[a]
        clin_tok = sum(x["target_tokens"] for x in clin)
        combined = clin + chosen_replay
        out_p = out_dir / f"sft_{a}.jsonl"
        with open(out_p, "w", encoding="utf-8") as f:
            for row in combined:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        budget_summary["arms"][a] = {
            "stays": len(train_stays),
            "clinical_samples": len(clin),
            "replay_samples": len(chosen_replay),
            "total_samples": len(combined),
            "clinical_target_tokens": clin_tok,
            "replay_target_tokens": rep_tok_acc,
            "total_target_tokens": clin_tok + rep_tok_acc,
            "actual_replay_token_share": round(rep_tok_acc / max(1, clin_tok + rep_tok_acc), 4),
            "sha256": hashlib.sha256(out_p.read_bytes()).hexdigest(),
        }

    (out_dir / "sft_budget_manifest.json").write_text(json.dumps(budget_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(budget_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
