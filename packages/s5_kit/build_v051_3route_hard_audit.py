# -*- coding: utf-8 -*-
"""Build separate multi-dimensional hard audit report for Route A, Route B, and Route A+B (v0.5.1-ab)."""
import argparse
import collections
import json
import os


ARMS_4 = ["direct_32b", "cond_A_unmasked", "cond_B_visible_only", "cond_C_gated"]
FORBIDDEN_TEXT = ("\u00b7", "\u8131\u76f2", "\u8ba4\u8bc6\u8bba")


def _load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _clean_text(s):
    out = str(s)
    for bad in FORBIDDEN_TEXT:
        out = out.replace(bad, "-")
    return out


def _summarize_cohort(route_label, route_key, cohort_dir):
    rep = _load_json(os.path.join(cohort_dir, "v050_audit_report.json"))
    cfg = _load_json(os.path.join(cohort_dir, "run_config.json"))
    profs = _load_jsonl(os.path.join(cohort_dir, "sampled_profiles.jsonl"))
    prof_by_idx = {i: p for i, p in enumerate(profs)}
    l2 = rep["layer2_summary"]
    u4 = rep["uniform_4arm_comparison"]
    sg = rep["script_grounded_abc_comparison"]

    delivered_by_arm = {}
    all_by_arm = {}
    for arm in ARMS_4:
        deliv = _load_jsonl(os.path.join(cohort_dir, arm, "delivered_subset.jsonl"))
        all_c = _load_jsonl(os.path.join(cohort_dir, arm, "all_candidates.jsonl"))
        delivered_by_arm[arm] = {int(r["meta"]["pair_idx"]): r for r in deliv}
        all_by_arm[arm] = {int(r["meta"]["pair_idx"]): r for r in all_c}

    common_deliv = sorted(set.intersection(*(set(delivered_by_arm[a].keys()) for a in ARMS_4)))
    rare30_clean = [
        idx for idx in common_deliv
        if all(((delivered_by_arm[a][idx].get("meta") or {}).get("pattern_hits") or {}).get("rare30", 0) == 0 for a in ARMS_4)
    ]

    arm_rows = {}
    for arm in ARMS_4:
        d_u = u4[arm]["delivered"]
        f_u = u4[arm]["first_try_or_all"]
        row = {
            "n_candidates": f_u["n_stays"],
            "n_delivered": d_u["n_stays"],
            "mean_docs": d_u["mean_docs"],
            "mean_chars": d_u["mean_chars"],
            "schedule_len_exact": d_u["schedule_len_exact_count"],
            "schedule_gap_gt_3d": d_u["stays_with_schedule_gap_gt_3d"],
            "cloned_366_80": d_u["cloned_366_80_19_128_78_count"],
            "unique_vital_tuples": f"{d_u['unique_admit_vital_tuples']}/{d_u['total_admit_vital_tuples']}",
            "hr_ds_bp": d_u["hr_ds_bp_consistency"],
            "hr_ds_temp": d_u["hr_ds_temp_consistency"],
            "uniform_defects_delivered": d_u["stays_with_any_uniform_defect"],
            "uniform_defect_counts_delivered": d_u["uniform_defect_counts"],
            "uniform_defects_first_or_all": f_u["stays_with_any_uniform_defect"],
        }
        if arm in sg:
            ls = sg[arm]["ledger_summary"]
            row.update({
                "first_try_clean": ls["n_first_try_clean"],
                "retry_recovered": ls["n_retry_recovered"],
                "gate_rejected": ls["n_gate_rejected"],
                "oracle_all": ls["oracle_all_candidates"],
                "oracle_delivered": ls["oracle_delivered"],
                "residual_defect_delivered": ls["n_delivered_with_residual_defect"],
            })
        arm_rows[arm] = row

    pair_catalog = []
    for idx in common_deliv:
        m = delivered_by_arm["cond_C_gated"][idx]["meta"]
        kb_tag = m.get("matched_kb_pathway") or (prof_by_idx.get(idx) or {}).get("matched_kb_pathway")
        pair_catalog.append({
            "pair_idx": idx,
            "stratum": m.get("stratum"),
            "primary_dx_raw": m.get("primary_dx_raw"),
            "surgical": bool(m.get("surgical")),
            "matched_kb_pathway": kb_tag,
            "rare30_all4_clean": idx in rare30_clean,
            "chars_by_arm": {
                a: sum(len(d.get("text") or "") for d in (delivered_by_arm[a][idx].get("docs") or []))
                for a in ARMS_4
            },
        })

    return {
        "route_label": route_label,
        "route_key": route_key,
        "cohort_dir": cohort_dir,
        "engine_version": rep.get("engine_version") or cfg.get("engine_version"),
        "stats_mode": rep.get("stats_mode"),
        "zero_hospital_data": bool(cfg.get("zero_hospital_data", rep.get("zero_hospital_data", False))),
        "kb_matched_profiles": int(cfg.get("kb_matched_profiles", 0)),
        "layer2_passed": l2["n_scripts_passed"],
        "layer2_sampled": l2["n_profiles_sampled"],
        "layer2_first_try": l2["n_passed_first_try"],
        "layer2_after_retry": l2["n_passed_after_retry"],
        "layer2_final_errors": l2.get("final_error_code_counts") or {},
        "common_4arm_pair_indices": common_deliv,
        "rare30_clean_pair_indices": rare30_clean,
        "stratum_clean_counts": dict(collections.Counter(x["stratum"] for x in pair_catalog)),
        "arms": arm_rows,
        "pair_catalog": pair_catalog,
        "delivered_by_arm": delivered_by_arm,
    }


def _fmt_ratio_bp(d):
    m = d.get("match", 0)
    mm = d.get("mismatch", 0)
    om = d.get("omitted", 0)
    return f"一致 {m} / 冲突 {mm} / 缺项 {om}"


def _format_route_section(s):
    lines = [
        f"## {s['route_label']}（`{s['route_key']}`，引擎 `{s['engine_version']}`）",
        "",
        f"- **队列目录**：`{os.path.basename(s['cohort_dir'])}`",
        f"- **隐私与知识先验口径**：`zero_hospital_data={s['zero_hospital_data']}`，KB 路径锚点命中 `{s['kb_matched_profiles']}/{s['layer2_sampled']}`",
        f"- **Layer-2 剧本通过**：`{s['layer2_passed']}/{s['layer2_sampled']}`（首试 `{s['layer2_first_try']}`，重试后 `{s['layer2_after_retry']}`），未过错误分布：`{json.dumps(s['layer2_final_errors'], ensure_ascii=False)}`",
        f"- **四臂同全交付且 `rare30==0` 干净配对组**：**`{len(s['rare30_clean_pair_indices'])}`** 组（`pair_idx={s['rare30_clean_pair_indices']}`，分层={json.dumps(s['stratum_clean_counts'], ensure_ascii=False)}）",
        "",
        "| 实验臂 | 交付/候选 | 篇均字数 | `>3`天断档 | `36.6/80`克隆 | 血压前后一致性 (`HR<->DS`) | 统一规则缺陷例数 | `First-Try`全净 | `Oracle Any`（全量->交付） | 交付净残余缺陷 |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for arm in ARMS_4:
        r = s["arms"][arm]
        if arm == "direct_32b":
            ft = "-"
            ora = "-"
            res = "-"
        else:
            ft = f"{r['first_try_clean']}/{r['n_candidates']}"
            ora = f"{r['oracle_all']['any']} -> {r['oracle_delivered']['any']}"
            res = f"{r['residual_defect_delivered']}/{r['n_delivered']}"
        lines.append(
            f"| `{arm}` | {r['n_delivered']}/{r['n_candidates']} | {r['mean_chars']:.1f} | "
            f"{r['schedule_gap_gt_3d']} | {r['cloned_366_80']} | {_fmt_ratio_bp(r['hr_ds_bp'])} | "
            f"{r['uniform_defects_delivered']}/{r['n_delivered']} ({json.dumps(r['uniform_defect_counts_delivered'], ensure_ascii=False)}) | "
            f"{ft} | {ora} | {res} |"
        )
    lines.extend([
        "",
        "### 四臂全交付病历目录",
        "",
        "| `pair_idx` | 分层 | 主诊断 | 手术 | KB锚点 | `rare30==0` | `direct`字数 | `cond_A`字数 | `cond_B`字数 | `cond_C`字数 |",
        "|---:|---|---|---:|---|---|---:|---:|---:|---:|",
    ])
    for p in s["pair_catalog"]:
        cb = p["chars_by_arm"]
        lines.append(
            f"| {p['pair_idx']} | {p['stratum']} | {p['primary_dx_raw']} | {'Y' if p['surgical'] else 'N'} | "
            f"{p.get('matched_kb_pathway') or '-'} | {'Y' if p['rare30_all4_clean'] else 'N'} | "
            f"{cb['direct_32b']} | {cb['cond_A_unmasked']} | {cb['cond_B_visible_only']} | {cb['cond_C_gated']} |"
        )
    lines.append("")
    return lines


def main():
    ap = argparse.ArgumentParser(description="Build separate 3-route 4-arm hard audit summary.")
    ap.add_argument("--route-a-dir", required=True)
    ap.add_argument("--route-b-dir", required=True)
    ap.add_argument("--route-ab-dir", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    sec_a = _summarize_cohort("一、路线 A 独立硬审计（纯受控医院统计先验）", "route_a_only", os.path.abspath(args.route_a_dir))
    sec_b = _summarize_cohort("二、路线 B 独立硬审计（纯公开 `kb_v22` + NHC 路径锚点）", "route_b", os.path.abspath(args.route_b_dir))
    sec_ab = _summarize_cohort("三、路线 A+B 独立硬审计（受控统计底座 + `kb_v22` 路径融合）", "route_ab", os.path.abspath(args.route_ab_dir))

    # Direct same-patient comparison on cond_C_gated between Route A and Route A+B
    a_c = sec_a["delivered_by_arm"]["cond_C_gated"]
    ab_c = sec_ab["delivered_by_arm"]["cond_C_gated"]
    shared_c = sorted(set(a_c.keys()) & set(ab_c.keys()))
    ab_profs = _load_jsonl(os.path.join(os.path.abspath(args.route_ab_dir), "sampled_profiles.jsonl"))
    paired_c_rows = []
    for idx in shared_c:
        ra, rab = a_c[idx], ab_c[idx]
        ca = sum(len(d.get("text") or "") for d in (ra.get("docs") or []))
        cab = sum(len(d.get("text") or "") for d in (rab.get("docs") or []))
        kb_tag = rab["meta"].get("matched_kb_pathway") or (ab_profs[idx].get("matched_kb_pathway") if idx < len(ab_profs) else None)
        paired_c_rows.append({
            "pair_idx": idx,
            "stratum": ra["meta"].get("stratum"),
            "primary_dx_raw": ra["meta"].get("primary_dx_raw"),
            "matched_kb_pathway": kb_tag,
            "route_a_chars": ca,
            "route_ab_chars": cab,
            "delta_chars": cab - ca,
            "route_a_first_try_pass": bool(ra["meta"].get("first_try_pass")),
            "route_ab_first_try_pass": bool(rab["meta"].get("first_try_pass")),
        })

    only_ab = sorted(set(ab_c.keys()) - set(a_c.keys()))
    only_a = sorted(set(a_c.keys()) - set(ab_c.keys()))
    extra_ab_desc = "、".join(f"idx={i} {ab_c[i]['meta'].get('primary_dx_raw')}" for i in only_ab) or "无"
    extra_a_desc = "、".join(f"idx={i} {a_c[i]['meta'].get('primary_dx_raw')}" for i in only_a) or "无"

    md_lines = [
        f"# `{sec_a['engine_version']}` 三路线（路线 A / 路线 B / 路线 A+B）确定性多维硬审计总表",
        "",
        "> 说明：三条技术路线分别独立生成、独立审计、独立建账；其中 `路线 A` 与 `路线 A+B` 共享完全相同的 16 例医院留出画像 (`sampled_profiles.jsonl`)，可直接作同患者精确配对对照，`路线 B` 使用 100% 零医院隐私数据的公开卫健委路径 `kb_v22.json` 冷启动。",
        "",
    ]
    for s in (sec_a, sec_b, sec_ab):
        md_lines.extend(_format_route_section(s))

    md_lines.extend([
        "## 四、`路线 A` vs `路线 A+B` 同画像配对对照（`cond_C_gated` 均 0 缺陷通过集）",
        "",
        f"- 同患者双路线皆交付 `cond_C_gated`：`{len(paired_c_rows)}` 例（`pair_idx={shared_c}`）；仅 `路线 A+B` 交付：`{extra_ab_desc}`；仅 `路线 A` 交付：`{extra_a_desc}`。",
        "",
        "| `pair_idx` | 主诊断 | KB锚点 | `路线 A` 字数 | `路线 A+B` 字数 | 字数差 (`AB - A`) | `A First-Try` | `AB First-Try` |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ])
    for r in paired_c_rows:
        md_lines.append(
            f"| {r['pair_idx']} | {r['primary_dx_raw']} | {r.get('matched_kb_pathway') or '-'} | "
            f"{r['route_a_chars']} | {r['route_ab_chars']} | {r['delta_chars']:+d} | "
            f"{'Y' if r['route_a_first_try_pass'] else 'N'} | {'Y' if r['route_ab_first_try_pass'] else 'N'} |"
        )
    md_lines.append("")

    md_text = _clean_text("\n".join(md_lines))
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write(md_text)

    json_obj = {
        "routes": {
            "route_a_only": {k: v for k, v in sec_a.items() if k != "delivered_by_arm"},
            "route_b": {k: v for k, v in sec_b.items() if k != "delivered_by_arm"},
            "route_ab": {k: v for k, v in sec_ab.items() if k != "delivered_by_arm"},
        },
        "paired_a_vs_ab_cond_c": paired_c_rows,
    }
    json_str = _clean_text(json.dumps(json_obj, ensure_ascii=False, indent=2))
    with open(args.out_json, "w", encoding="utf-8") as f:
        f.write(json_str)

    print("V051_3ROUTE_HARD_AUDIT_OK", json.dumps({
        r: {
            "clean_4arm": len(json_obj["routes"][r]["rare30_clean_pair_indices"]),
            "cond_C_del": json_obj["routes"][r]["arms"]["cond_C_gated"]["n_delivered"],
            "cond_C_oracle_any": json_obj["routes"][r]["arms"]["cond_C_gated"]["oracle_delivered"]["any"],
            "cond_C_unif_def": json_obj["routes"][r]["arms"]["cond_C_gated"]["uniform_defects_delivered"],
        }
        for r in ("route_a_only", "route_b", "route_ab")
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
