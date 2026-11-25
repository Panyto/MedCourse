# -*- coding: utf-8 -*-
"""3-Route (Route A / Route B / Route A+B) 4-arm paired 72-case blind packager & exact scorer (K=18)."""
import argparse
import collections
import datetime as dt
import json
import os
import random
import shutil
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from s5_common import setup_paths  # noqa: E402

setup_paths()

from medcourse.synth_export import pattern_hits  # noqa: E402
import ai_blind75_pack_and_score as bps  # noqa: E402
import v045_blind80_pack_and_score as b80  # noqa: E402


ARMS_4 = b80.ARMS_4
ROUTE_KEYS = ("route_a_only", "route_b", "route_ab")
ROUTE_LABELS = {
    "route_a_only": "路线 A（纯医院统计先验）",
    "route_b": "路线 B（纯公开卫健委路径先验）",
    "route_ab": "路线 A+B（统计底座 + KB 路径融合）",
}

V051_LEAK_TOKENS = tuple(dict.fromkeys(
    list(b80.EXTENDED_LEAK_TOKENS)
    + ["V050H", "V051B", "V051AB", "V060", "v0.5", "v050", "v051", "v0.6", "v060", "route_a", "route_b", "route_ab", "kb_v22"]
))

# Preferred balanced 6-pair selections per route (shared profile idx=[4,5,7,9] between Route A & A+B)
PREF_A_IDXS = (0, 4, 5, 6, 7, 9)
PREF_AB_IDXS = (1, 4, 5, 7, 9, 10)
PREF_B_IDXS = (0, 1, 3, 7, 9, 13)


def _audit_blind_texts_v051(texts_map):
    leaks = []
    for fname, txt in texts_map.items():
        if "\u00b7" in txt or "\u8131\u76f2" in txt or "\u8ba4\u8bc6\u8bba" in txt:
            leaks.append((fname, "FORBIDDEN_CHAR_OR_TERM"))
        for tok in V051_LEAK_TOKENS:
            if tok in txt:
                leaks.append((fname, tok))
    if leaks:
        raise RuntimeError(f"SURFACE_LEAK_DETECTED: {leaks[:10]}")


def _load_clean_and_profiles(cohort_dir):
    by_arm, common = b80._load_clean_by_arm(cohort_dir)
    profs_path = os.path.join(cohort_dir, "sampled_profiles.jsonl")
    profs = bps._read_jsonl(profs_path) if os.path.exists(profs_path) else []
    prof_by_idx = {i: p for i, p in enumerate(profs)}
    return by_arm, common, prof_by_idx


def _pick_6_for_route(route_key, cohort_dir, pref_idxs):
    by_arm, common, prof_by_idx = _load_clean_and_profiles(cohort_dir)
    picked = [idx for idx in pref_idxs if idx in common]
    if len(picked) < 6:
        seen_dx = {str((by_arm["cond_C_gated"][i].get("meta") or {}).get("primary_dx_raw") or "") for i in picked}
        for idx in sorted(common):
            if idx in picked:
                continue
            dx = str((by_arm["cond_C_gated"][idx].get("meta") or {}).get("primary_dx_raw") or "")
            if dx not in seen_dx:
                picked.append(idx)
                seen_dx.add(dx)
            if len(picked) == 6:
                break
    if len(picked) < 6:
        for idx in sorted(common):
            if idx not in picked:
                picked.append(idx)
            if len(picked) == 6:
                break
    if len(picked) != 6:
        raise RuntimeError(f"Route {route_key} has only {len(picked)} clean 4-arm pairs (<6): {sorted(common)}")

    quads = []
    for pidx in picked:
        ref = by_arm["cond_C_gated"][pidx]
        rmeta = ref.get("meta") or {}
        kb_tag = rmeta.get("matched_kb_pathway") or (prof_by_idx.get(pidx) or {}).get("matched_kb_pathway")
        # Profile key detects same underlying hospital profile shared between Route A and Route A+B
        prof_sig = f"hosp:{pidx}" if route_key in ("route_a_only", "route_ab") else f"pub_b:{pidx}"
        quads.append({
            "route_key": route_key,
            "source_pair_idx": int(pidx),
            "profile_signature": prof_sig,
            "matched_kb_pathway": kb_tag,
            "rare30_all4_clean": True,
            "stratum": str(rmeta.get("stratum") or bps._classify_stratum(ref)),
            "primary_dx_raw": str(rmeta.get("primary_dx_raw") or ""),
            "surgical": bool(rmeta.get("surgical")),
            "docs_by_arm": {a: by_arm[a][pidx] for a in ARMS_4},
        })
    return quads


def _schedule_18x4_zero_collision(labeled_quads, seed=20261125):
    """Schedule 18 quadruplets into 9 batches x 8 cases (2 per arm, zero pair/profile collision)."""
    rng = random.Random(seed)
    n_batches = 9
    for attempt in range(500):
        batch_arms = [{a: [] for a in ARMS_4} for _ in range(n_batches)]
        batch_pairs = [set() for _ in range(n_batches)]
        batch_sigs = [set() for _ in range(n_batches)]
        ok = True
        order = list(labeled_quads)
        rng.shuffle(order)
        # Schedule shared signatures first so constraints propagate easily
        sig_cnt = collections.Counter(q["profile_signature"] for q in order)
        order.sort(key=lambda q: (-sig_cnt[q["profile_signature"]], rng.random()))
        for q in order:
            pid = q["pair_id"]
            sig = q["profile_signature"]
            arms = list(ARMS_4)
            rng.shuffle(arms)
            # Backtrack over the 4 arms for this single quadruplet
            avail_by_arm = {
                a: [b for b in range(n_batches) if len(batch_arms[b][a]) < 2]
                for a in arms
            }
            for a in arms:
                rng.shuffle(avail_by_arm[a])

            def _assign_arm(i, chosen):
                if i == 4:
                    return chosen
                a = arms[i]
                for b in avail_by_arm[a]:
                    if b in chosen.values():
                        continue
                    if pid in batch_pairs[b] or sig in batch_sigs[b]:
                        continue
                    chosen[a] = b
                    res = _assign_arm(i + 1, chosen)
                    if res is not None:
                        return res
                    del chosen[a]
                return None

            placed = _assign_arm(0, {})
            if placed is None:
                ok = False
                break
            for a, b in placed.items():
                batch_arms[b][a].append((pid, q, a, q["docs_by_arm"][a]))
                batch_pairs[b].add(pid)
                batch_sigs[b].add(sig)
        if ok:
            slots = []
            for b in range(n_batches):
                blk = []
                for a in ARMS_4:
                    blk.extend(batch_arms[b][a])
                assert len(blk) == 8
                assert len({x[0] for x in blk}) == 8
                assert len({x[1]["profile_signature"] for x in blk}) == 8
                rng.shuffle(blk)
                slots.append(blk)
            return slots
    raise RuntimeError("Failed to find zero-collision 9x8 blind schedule")


def _write_rubric_md_v051(out_dir, batch_files):
    b0 = batch_files[0]["file"] if batch_files else "BATCH_01_CASE_501_508.txt"
    pb0 = f"PROMPT_{b0}"
    prompt_body = """你现在是一名拥有十年以上临床与病案质控经验的三甲医院高年资主治医师兼病历质量评审专家。
下面你将收到若干份已经过匿名化和统一排版处理的完整住院电子病历系列文书（以 CASE_501、CASE_502 等编号标识，每份病例包含从入院到出院的多篇纵向文书；文中日期已转换为相对住院天数，如 [入院第+1天]）。

请你以真实三级医院住院病历归档质控的严格、客观标准，逐份独立审阅并按 100 分制打分。

【评分总则】
1. 采用五项等权重指标，每项满分 20 分，总分 100 分（总分必须等于五项分值之和，使用整数评分）。
2. 请先通读该病例的全部文书，先客观列出发现的具体问题或优点证据（issues_found，务必尽量注明出处，如“文书2 首次病程记录”），再给出各维度分值，避免未看证据先给印象分。
3. 严格避免“居中打分惯性”和“礼貌性高分”：如果存在明确医学硬伤或时间线矛盾，必须相应扣分；如果整体规范连贯、符合临床实际，也应客观给出高分。
4. 对每一份病例独立打分，不要让上一份病例的高分或低分影响下一份病例。

【五项客观评分维度与扣分参考（总计 100 分）】

维度一：文书体系完整性与书写规范（0-20 分）
- 考察内容：入院记录、首次病程记录、上级医师查房记录、日常病程记录、出院记录等核心文书是否齐全；若病程中涉及手术或有创操作，是否具备相应的术前评估/小结与术后首次病程记录；每篇文书的核心医学栏目与基本要素是否完整、格式是否规范。
- 扣分参考：无明显缺项且栏目齐整给 17-20 分；次要栏目略简或偶见表达生硬给 14-16 分；缺少关键文书或文书职责混杂明显给 8-13 分；文书严重残缺给 0-7 分。

维度二：纵向时间逻辑与前后自洽性（0-20 分）
- 考察内容：从入院、诊治演变到出院的时间推进（含同一天内的先后顺序）是否顺畅自洽；早期文书（如入院记录、首次病程、术前记录）是否提前写入尚未回报的检查结果、未实施的手术情况或出院转归；跨文书之间的日期天序、患者基本信息、生命体征、检验项目具体数值与单位、用药及既往史描述是否前后一致。
- 扣分参考：全病程时序严密、数据前后一致无剧透或矛盾给 17-20 分；存在极轻微日期表述瑕疵或个别细节衔接略生硬但无事实冲突给 13-16 分；出现明确“先写结果后出检查”、同日操作与记录时序倒置、或检验数值/病史前后自相矛盾给 7-12 分；存在多处严重时间错乱或大量前后矛盾给 0-6 分。

维度三：诊断证据链与鉴别演进逻辑（0-20 分）
- 考察内容：主要诊断、合并症/伴随诊断，以及住院期间的诊断确立、修正或鉴别排除，是否均有相匹配的病史、查体体征、实验室检查、影像学或病理证据支撑；检查手段的解剖范围/检测能力与其所支持的诊断在医学常识上是否相容；是否存在毫无依据凭空增删诊断，或诊断状态前后脱节的情况。
- 扣分参考：诊断明确或演变有理有据、鉴别与排除逻辑严密、无凭空出现的诊断给 17-20 分；主诊断依据基本充分但部分次要诊断或鉴别说明略简给 13-16 分；出现检查手段与诊断明显不匹配、凭空出现无依据诊断、或已完成诊治仍停留在待查/已排除状态未更新给 7-12 分；核心诊断依据严重荒谬给 0-6 分。

维度四：专科诊疗方案合理性与个体契合度（0-20 分）
- 考察内容：患者的年龄、性别、收治科室、主诉症状、专科体征、所开具的辅助检查组合、药物治疗（适应证、给药途径、剂量与频次、联合用药、使用时机与停药指征）以及手术/操作处置，是否与该疾病及该患者的具体临床情形相协调，贴近真实临床决策逻辑。
- 扣分参考：各诊疗要素高度协调、用药规范且符合年龄与专科特征给 17-20 分；主线治疗合理但个别非核心检查或辅助用药略泛化给 13-16 分；出现明显不合理的科室归属、年龄/性别禁忌、违背常规的大段联合用药或检查严重脱离专科需求给 7-12 分；整体诊疗方案明显脱离医学常规给 0-6 分。

维度五：临床叙事质量与病例信息丰满度（0-20 分）
- 考察内容：病程演变描写、查体与病情转归描述是否具体自然、符合临床思维；基础疾病与合并症层次是否真实合理；是否存在大篇幅空洞套话、连续多天机械照抄前文，或临床细节过于单薄、干瘪失真的问题。
- 扣分参考：语言地道自然、病程递进有重点、基础病层次丰富且少套话给 17-20 分；行文顺畅但偶有常规查房客套句或部分记录偏简略给 13-16 分；套话/模板感较重、连续多篇近乎复读，或病历信息过于干瘪简陋给 7-12 分；高度流水账、空泛失真或文本断裂给 0-6 分。

【整体总分校准锚点】
- 90-100 分：优秀归档级，全流程时序与证据链严谨，诊疗贴切自然，无医学硬伤。
- 80-89 分：良好合格级，无原则性医学常识或前后逻辑错误，仅存轻微套话或次要瑕疵。
- 70-79 分：基本可用但有明显提升空间，存在 1-2 处较明显的不协调、证据链薄弱、拼凑感或信息偏单薄。
- 60-69 分：不合格边缘，存在明确的医学常识错误、时间线错乱/剧透、数值矛盾或关键文书缺漏。
- 60 分以下：存在严重医学逻辑荒谬、严重前后断裂或整体不可用。

【输出格式要求】
请严格按顺序对本批每一份病例输出 1 行合法 JSON（JSON Lines 格式），不要遗漏任何病例，不要添加多余 Markdown 解释框之外的汇总表；如使用代码块，请将所有病例的 JSON 行放在同一个代码块内，每行对应 1 份病例，字段名必须完全一致：
{"case_id": "CASE_501", "issues_found": ["问题或核查发现1（注明文书序号）", "问题或核查发现2"], "dim1_structure": 18, "dim2_temporal_consistency": 18, "dim3_diagnosis_evidence": 17, "dim4_clinical_appropriateness": 16, "dim5_narrative_richness": 15, "total_score": 84, "summary": "一句话客观总评"}

若某病例未发现明显问题，issues_found 可填写 ["未发现明显硬伤"]，summary 请给出客观概括。现在开始评审以下病历："""

    header = f"""# 住院病历质量客观盲评规则与提示词（v0.5.1-ab 三路线四臂配对 72 例）

## 使用说明

1. **盲评包构成**：
   - 覆盖三条技术路线各 6 组四臂对照（`路线 A` 6 组 + `路线 B` 6 组 + `路线 A+B` 6 组，共 `18` 组 72 份，编号 `CASE_501`–`CASE_572`）。
   - `batches/` 与 `prompted_batches/`：共 9 批（每批 8 例，`2` 例/臂），且同画像（含跨路线 `A` 与 `A+B` 共用画像）绝不同批。
   - 使用与 `v0.4.5` 盲评完全一致的 5 项 20 分制客观标准（`{pb0}` 为第 1 批）。
2. **汇总核分**：将 9 批 AI 输出保存后运行 `v051_blind72_3route_pack_and_score.py score` 自动拆封出总表及三条路线独立分表。

````text
{prompt_body}
````
"""
    with open(os.path.join(out_dir, "评分规则与盲评提示词.md"), "w", encoding="utf-8") as f:
        f.write(header)
    return prompt_body


def cmd_build(args):
    quads = []
    quads.extend(_pick_6_for_route("route_a_only", args.route_a_dir, PREF_A_IDXS))
    quads.extend(_pick_6_for_route("route_b", args.route_b_dir, PREF_B_IDXS))
    quads.extend(_pick_6_for_route("route_ab", args.route_ab_dir, PREF_AB_IDXS))

    labeled_quads = []
    for idx, q in enumerate(quads):
        q_rec = dict(q)
        q_rec["pair_id"] = f"PAIR_{idx + 1:02d}"
        labeled_quads.append(q_rec)

    batch_slots = _schedule_18x4_zero_collision(labeled_quads, seed=args.seed)

    sealed_in_ws = os.path.join(args.out_dir, "sealed_do_not_send_to_ai")
    if os.path.exists(sealed_in_ws):
        raise RuntimeError(f"REFUSE_SEALED_DIR_IN_WORKSPACE_DURING_BUILD: {sealed_in_ws}")

    cases_dir = os.path.join(args.out_dir, "cases")
    batches_dir = os.path.join(args.out_dir, "batches")
    os.makedirs(cases_dir, exist_ok=True)
    os.makedirs(batches_dir, exist_ok=True)

    rendered = []
    key_rows = []
    texts_audit = {}
    run_idx = 0
    for b_idx, blk in enumerate(batch_slots):
        for pid, q_rec, arm, adm in blk:
            cid = f"CASE_{args.start_index + run_idx:03d}"
            run_idx += 1
            txt = b80.render_blind_stay_v045(adm, cid)
            texts_audit[f"cases/{cid}.txt"] = txt
            cpath = os.path.join(cases_dir, f"{cid}.txt")
            with open(cpath, "w", encoding="utf-8") as f:
                f.write(txt)
            rendered.append((cid, b_idx + 1, txt))
            key_rows.append({
                "case_id": cid,
                "pair_id": pid,
                "route_key": q_rec["route_key"],
                "source_pair_idx": int(q_rec["source_pair_idx"]),
                "profile_signature": q_rec["profile_signature"],
                "matched_kb_pathway": q_rec.get("matched_kb_pathway"),
                "rare30_all4_clean": True,
                "batch_idx": b_idx + 1,
                "arm": arm,
                "orig_admission_id": str(adm.get("admission_id") or ""),
                "stratum": q_rec["stratum"],
                "primary_dx_raw": q_rec["primary_dx_raw"],
                "surgical": bool(q_rec["surgical"]),
                "n_docs": len(adm.get("docs") or []),
                "rendered_chars": len(txt),
            })

    _audit_blind_texts_v051(texts_audit)

    batch_files = []
    offset_i = 0
    for b_idx, blk in enumerate(batch_slots):
        subset = rendered[offset_i : offset_i + len(blk)]
        offset_i += len(blk)
        s_id, e_id = subset[0][0], subset[-1][0]
        bname = f"BATCH_{b_idx + 1:02d}_{s_id}_{e_id.replace('CASE_', '')}.txt"
        bpath = os.path.join(batches_dir, bname)
        with open(bpath, "w", encoding="utf-8") as f:
            f.write("\n".join(r[2].rstrip() for r in subset) + "\n")
        batch_files.append({"file": bname, "cases": [r[0] for r in subset], "sha256": bps._sha256_file(bpath)})

    all_path = os.path.join(args.out_dir, "ALL_72_BLIND_CASES.txt")
    with open(all_path, "w", encoding="utf-8") as f:
        f.write("\n".join(r[2].rstrip() for r in rendered) + "\n")

    manifest_obj = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_cases": len(rendered),
        "n_pairs": len(labeled_quads),
        "n_arms": len(ARMS_4),
        "cases_per_batch": 8,
        "case_id_range": [rendered[0][0], rendered[-1][0]],
        "batches": batch_files,
        "all_cases_file": {"file": "ALL_72_BLIND_CASES.txt", "sha256": bps._sha256_file(all_path)},
    }
    with open(os.path.join(args.out_dir, "BLIND72_MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(manifest_obj, f, ensure_ascii=False, indent=2)

    prompt_body = _write_rubric_md_v051(args.out_dir, batch_files)
    b80.write_prompted_batches(args.out_dir, prompt_body)

    arm_balance = {}
    for arm in ARMS_4:
        arows = [r for r in key_rows if r["arm"] == arm]
        arm_balance[arm] = {
            "n": len(arows),
            "mean_docs": round(sum(r["n_docs"] for r in arows) / len(arows), 2),
            "mean_rendered_chars": round(sum(r["rendered_chars"] for r in arows) / len(arows), 1),
        }

    key_obj = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "seed": int(args.seed),
        "n_pairs": len(labeled_quads),
        "start_index": int(args.start_index),
        "arms": list(ARMS_4),
        "routes": dict(collections.Counter(q["route_key"] for q in labeled_quads)),
        "strata_counts": dict(collections.Counter(q["stratum"] for q in labeled_quads)),
        "arm_length_balance": arm_balance,
        "mapping": key_rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.temp_key_path)), exist_ok=True)
    with open(args.temp_key_path, "w", encoding="utf-8") as f:
        json.dump(key_obj, f, ensure_ascii=False, indent=2)
    key_sha = bps._sha256_file(args.temp_key_path)
    with open(args.temp_key_path + ".sha256", "w", encoding="utf-8") as f:
        f.write(f"{key_sha}  {os.path.basename(args.temp_key_path)}\n")

    print("BLIND72_BUILD_OK", json.dumps({
        "total_cases": len(rendered),
        "routes": key_obj["routes"],
        "strata_counts": key_obj["strata_counts"],
        "arm_length_balance": arm_balance,
        "temp_key_sha256": key_sha,
    }, ensure_ascii=False))


def _san_text(txt):
    out = str(txt)
    for bad in ("\u00b7", "\u8131\u76f2", "\u8ba4\u8bc6\u8bba"):
        out = out.replace(bad, "-")
    return out


def cmd_score(args):
    with open(args.key, encoding="utf-8") as f:
        key_obj = json.load(f)
    key_map = {r["case_id"]: r for r in key_obj["mapping"]}

    parsed_by_id = {}
    dup_ids = []
    for p in args.inputs:
        with open(p, encoding="utf-8") as f:
            txt = f.read()
        for obj in bps._extract_json_records_from_text(txt):
            cid = str(obj.get("case_id") or obj.get("blind_id") or "").strip().upper()
            if cid not in key_map:
                continue
            dims = {d: float(obj[d]) for d in bps.DIM_COLS if d in obj and obj[d] is not None}
            tot = obj.get("total_score")
            if tot is None and len(dims) == len(bps.DIM_COLS):
                tot = sum(dims.values())
            if tot is None:
                continue
            rec = {
                "case_id": cid,
                "total_score": float(tot),
                "dims": dims,
                "dim_sum": round(sum(dims.values()), 2) if len(dims) == len(bps.DIM_COLS) else None,
                "issues_found": obj.get("issues_found") or [],
                "summary": str(obj.get("summary") or ""),
            }
            if cid in parsed_by_id:
                dup_ids.append(cid)
            parsed_by_id[cid] = rec

    missing_ids = [cid for cid in sorted(key_map) if cid not in parsed_by_id]
    sum_mismatches = [
        cid for cid, r in parsed_by_id.items()
        if r["dim_sum"] is not None and abs(r["dim_sum"] - r["total_score"]) > 1e-6
    ]
    if missing_ids or dup_ids or sum_mismatches:
        raise RuntimeError(
            f"SCORE_INTEGRITY_ERROR: missing={missing_ids} dups={dup_ids} sum_mismatch={sum_mismatches}"
        )

    sealed_dir = os.path.join(args.out_dir, "sealed_do_not_send_to_ai")
    os.makedirs(sealed_dir, exist_ok=True)
    sealed_key_dst = os.path.join(sealed_dir, "SEALED_V051_3ROUTE72_KEY.json")
    if os.path.abspath(args.key) != os.path.abspath(sealed_key_dst):
        shutil.copy2(args.key, sealed_key_dst)
    key_sha = bps._sha256_file(sealed_key_dst)
    with open(sealed_key_dst + ".sha256", "w", encoding="utf-8") as f:
        f.write(f"{key_sha}  SEALED_V051_3ROUTE72_KEY.json\n")

    all_rows = sorted(parsed_by_id.items(), key=lambda x: x[0])
    ra_rows = [(cid, r) for cid, r in all_rows if key_map[cid]["route_key"] == "route_a_only"]
    rb_rows = [(cid, r) for cid, r in all_rows if key_map[cid]["route_key"] == "route_b"]
    rab_rows = [(cid, r) for cid, r in all_rows if key_map[cid]["route_key"] == "route_ab"]

    subgroups = {
        "pooled_k18": b80._evaluate_subset("pooled_k18", all_rows, key_map),
        "route_a_only_k6": b80._evaluate_subset("route_a_only_k6", ra_rows, key_map),
        "route_b_k6": b80._evaluate_subset("route_b_k6", rb_rows, key_map),
        "route_ab_k6": b80._evaluate_subset("route_ab_k6", rab_rows, key_map),
    }

    by_pair = collections.defaultdict(dict)
    by_route_src = collections.defaultdict(lambda: collections.defaultdict(dict))
    for cid, rec in all_rows:
        m = key_map[cid]
        by_pair[m["pair_id"]][m["arm"]] = {**m, **rec}
        by_route_src[m["route_key"]][int(m["source_pair_idx"])][m["arm"]] = {**m, **rec}

    shared_src = sorted(set(by_route_src["route_a_only"].keys()) & set(by_route_src["route_ab"].keys()))
    shared_a_vs_ab = []
    for sidx in shared_src:
        a_pm = by_route_src["route_a_only"][sidx]
        ab_pm = by_route_src["route_ab"][sidx]
        ref_a = a_pm["cond_C_gated"]
        ref_ab = ab_pm["cond_C_gated"]
        shared_a_vs_ab.append({
            "source_pair_idx": sidx,
            "primary_dx_raw": ref_ab["primary_dx_raw"],
            "matched_kb_pathway": ref_ab.get("matched_kb_pathway"),
            "arm_scores_route_a": {a: a_pm[a]["total_score"] for a in ARMS_4},
            "arm_scores_route_ab": {a: ab_pm[a]["total_score"] for a in ARMS_4},
            "cond_C_diff_ab_minus_a": round(ref_ab["total_score"] - ref_a["total_score"], 2),
            "cond_C_dim_diff_ab_minus_a": {
                d: round(ref_ab["dims"].get(d, 0) - ref_a["dims"].get(d, 0), 2)
                for d in bps.DIM_COLS
            },
        })

    per_pair_rows = []
    for pid in sorted(by_pair):
        pm = by_pair[pid]
        ref = pm["cond_C_gated"]
        dm = pm["direct_32b"]
        a_r = pm["cond_A_unmasked"]
        b_r = pm["cond_B_visible_only"]
        per_pair_rows.append({
            "pair_id": pid,
            "route_key": ref["route_key"],
            "source_pair_idx": ref["source_pair_idx"],
            "matched_kb_pathway": ref.get("matched_kb_pathway"),
            "stratum": ref["stratum"],
            "primary_dx_raw": ref["primary_dx_raw"],
            "surgical": ref["surgical"],
            "scores": {a: pm[a]["total_score"] for a in ARMS_4},
            "dims": {a: pm[a]["dims"] for a in ARMS_4},
            "diff_C_minus_direct": round(ref["total_score"] - dm["total_score"], 2),
            "diff_C_minus_B": round(ref["total_score"] - b_r["total_score"], 2),
            "diff_B_minus_A": round(b_r["total_score"] - a_r["total_score"], 2),
            "issues_by_arm": {a: pm[a]["issues_found"] for a in ARMS_4},
            "summary_by_arm": {a: pm[a]["summary"] for a in ARMS_4},
        })

    md_lines = [
        f"# `{args.version_label}` 三路线四臂独立 AI 盲评拆封统计结果（`gpt-6.1-sol high`，共 72 例）",
        "",
        f"- **有效核分病例数**：`{len(parsed_by_id)} / {len(key_map)}`（缺漏 `{len(missing_ids)}` 例，五维加和不一致 `{len(sum_mismatches)}` 例）",
        f"- **解封密钥 SHA-256**：`{key_sha}`",
        "",
    ]
    md_lines.extend(b80._format_subset_md(subgroups["pooled_k18"], "一、三路线合并主汇总"))
    md_lines.extend(b80._format_subset_md(subgroups["route_a_only_k6"], "二、路线 A 独立盲评结果（纯受控医院统计先验）"))
    md_lines.extend(b80._format_subset_md(subgroups["route_b_k6"], "三、路线 B 独立盲评结果（纯公开 `kb_v22` 先验）"))
    md_lines.extend(b80._format_subset_md(subgroups["route_ab_k6"], "四、路线 A+B 独立盲评结果（统计底座 + `kb_v22` 路径融合）"))

    md_lines.extend([
        "## 五、同画像直接配对：`路线 A` vs `路线 A+B`（共用留出患者画像）",
        "",
        "| `pair_idx` | 主诊断 | KB锚点 | `A_cond_C` | `AB_cond_C` | `AB - A` | `Δd1` | `Δd2` | `Δd3` | `Δd4` | `Δd5` |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in shared_a_vs_ab:
        dd = r["cond_C_dim_diff_ab_minus_a"]
        md_lines.append(
            f"| {r['source_pair_idx']} | {r['primary_dx_raw']} | {r.get('matched_kb_pathway') or '-'} | "
            f"{r['arm_scores_route_a']['cond_C_gated']} | {r['arm_scores_route_ab']['cond_C_gated']} | "
            f"{r['cond_C_diff_ab_minus_a']:+g} | {dd['dim1_structure']:+g} | {dd['dim2_temporal_consistency']:+g} | "
            f"{dd['dim3_diagnosis_evidence']:+g} | {dd['dim4_clinical_appropriateness']:+g} | {dd['dim5_narrative_richness']:+g} |"
        )
    md_lines.extend([
        "",
        "## 六、逐对四臂得分总览（`PAIR_01`–`PAIR_18`）",
        "",
        "| Pair | 路线 | 分层 | KB锚点 | 主诊断 | `direct_32b` | `cond_A` | `cond_B` | `cond_C` | `C - direct` | `C - B` | `B - A` |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in per_pair_rows:
        sc = r["scores"]
        md_lines.append(
            f"| {r['pair_id']} | `{r['route_key']}` | {r['stratum']} | {r.get('matched_kb_pathway') or '-'} | {r['primary_dx_raw']} | "
            f"{sc['direct_32b']} | {sc['cond_A_unmasked']} | {sc['cond_B_visible_only']} | {sc['cond_C_gated']} | "
            f"{r['diff_C_minus_direct']:+g} | {r['diff_C_minus_B']:+g} | {r['diff_B_minus_A']:+g} |"
        )
    md_lines.append("")

    md_text = _san_text("\n".join(md_lines))
    md_path = os.path.join(args.out_dir, "盲评拆封统计结果.md")
    json_path = os.path.join(args.out_dir, "盲评拆封统计结果.json")
    bd_path = os.path.join(args.out_dir, "三路线18组四臂逐对归因与扣分拆解.json")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    report_obj = {
        "scored_total": len(parsed_by_id),
        "expected_total": len(key_map),
        "missing_case_ids": missing_ids,
        "duplicate_overwrites": dup_ids,
        "dim_sum_mismatches": sum_mismatches,
        "sealed_key_sha256": key_sha,
        "subgroups": subgroups,
        "shared_profile_a_vs_ab": shared_a_vs_ab,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        f.write(_san_text(json.dumps(report_obj, ensure_ascii=False, indent=2)))

    bd_obj = {
        "scored_total": len(parsed_by_id),
        "expected_total": len(key_map),
        "sealed_key_sha256": key_sha,
        "shared_profile_a_vs_ab": shared_a_vs_ab,
        "per_pair_breakdown": per_pair_rows,
    }
    with open(bd_path, "w", encoding="utf-8") as f:
        f.write(_san_text(json.dumps(bd_obj, ensure_ascii=False, indent=2)))

    print("BLIND72_SCORE_OK", json.dumps({
        "scored_total": len(parsed_by_id),
        "pooled_means": {a: subgroups["pooled_k18"]["arm_stats"][a]["mean"] for a in ARMS_4},
        "route_a_means": {a: subgroups["route_a_only_k6"]["arm_stats"][a]["mean"] for a in ARMS_4},
        "route_b_means": {a: subgroups["route_b_k6"]["arm_stats"][a]["mean"] for a in ARMS_4},
        "route_ab_means": {a: subgroups["route_ab_k6"]["arm_stats"][a]["mean"] for a in ARMS_4},
        "md_path": md_path,
    }, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description="Build & score v0.5.1-ab 3-route 4-arm 72-case blind evaluation.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build")
    pb.add_argument("--route-a-dir", required=True)
    pb.add_argument("--route-b-dir", required=True)
    pb.add_argument("--route-ab-dir", required=True)
    pb.add_argument("--out-dir", required=True)
    pb.add_argument("--temp-key-path", required=True)
    pb.add_argument("--start-index", type=int, default=501)
    pb.add_argument("--seed", type=int, default=20261125)

    ps = sub.add_parser("score")
    ps.add_argument("--key", required=True)
    ps.add_argument("--inputs", nargs="+", required=True)
    ps.add_argument("--out-dir", required=True)
    ps.add_argument("--version-label", default="v0.6.0")

    args = ap.parse_args()
    if args.cmd == "build":
        cmd_build(args)
    else:
        cmd_score(args)


if __name__ == "__main__":
    main()
