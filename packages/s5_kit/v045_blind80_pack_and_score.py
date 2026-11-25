# -*- coding: utf-8 -*-
"""Dual-prior 4-arm paired blind clinical evaluation packager & exact scorer (K=20, 80 cases).

Supports `build` (with physical key isolation outside the workspace during AI rating)
and `score` (unsealing after all 80 ratings arrive, running exact permutation tests
across pooled K=20, strict rare30==0 K=13, V045H K=9, and V045B K=11 subgroups).
"""
import argparse
import collections
import datetime as dt
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from s5_common import setup_paths  # noqa: E402

setup_paths()

from medcourse.synth_export import pattern_hits  # noqa: E402
import ai_blind75_pack_and_score as bps  # noqa: E402

ARMS_4 = ("direct_32b", "cond_A_unmasked", "cond_B_visible_only", "cond_C_gated")
CONTRASTS_6 = (
    ("cond_C_gated", "direct_32b"),
    ("cond_C_gated", "cond_B_visible_only"),
    ("cond_C_gated", "cond_A_unmasked"),
    ("cond_B_visible_only", "cond_A_unmasked"),
    ("cond_B_visible_only", "direct_32b"),
    ("cond_A_unmasked", "direct_32b"),
)
V045H_RARE30_IDXS = (2, 3, 5, 9, 11, 16, 18, 22, 27)
V045B_RARE30_IDXS = (1, 13, 19, 24)
V045B_TARGET_EXTRA_STRATA = {
    "surgery": 3,
    "special_pop": 2,
    "internal_med": 1,
    "acute_critical": 1,
}
SEP_LINE_RE = re.compile(r"^[-—=]{3,}$")
EXTRA_LEAK_TOKENS = (
    "V045H",
    "V045B",
    "v0.4.5",
    "v045",
    "cond_A",
    "cond_B",
    "cond_C",
    "direct_32b",
    "unmasked",
    "visible_only",
    "gated",
)
EXTENDED_LEAK_TOKENS = tuple(dict.fromkeys(list(bps.FORBIDDEN_SURFACE_LEAK_TOKENS) + list(EXTRA_LEAK_TOKENS)))


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def render_blind_stay_v045(adm, blind_id):
    """Render an admission uniformly and strip standalone separator lines."""
    orig_docs = list(adm.get("docs") or [])
    last_known_day = -1
    order_pairs = []
    for orig_idx, d in enumerate(orig_docs):
        raw_dy = d.get("day_offset")
        if raw_dy is not None:
            last_known_day = int(raw_dy)
            sort_dy = int(raw_dy)
        else:
            sort_dy = max(0, last_known_day)
        order_pairs.append((sort_dy, orig_idx, d))
    order_pairs.sort(key=lambda x: (x[0], int(x[2].get("k") if x[2].get("k") is not None else x[1])))

    base_date = bps._parse_base_date(adm)
    lines = [
        "=" * 68,
        f"病历编号：{blind_id}（共 {len(order_pairs)} 篇文书）",
        "=" * 68,
    ]
    for idx, (_, _, d) in enumerate(order_pairs):
        raw_dy = d.get("day_offset")
        day_lbl = f"住院第 {int(raw_dy)} 天" if raw_dy is not None else "住院日：未标注"
        label = bps._doc_label(d)
        lines.append(f"--- 文书 {idx + 1}（{day_lbl} | {label}）---")
        body = bps._clean_doc_text(d.get("text") or "", label, base_date)
        kept_lines = [ln for ln in body.splitlines() if not SEP_LINE_RE.match(ln.strip())]
        cleaned_body = "\n".join(kept_lines).strip()
        if cleaned_body:
            lines.append(cleaned_body)
    return "\n\n".join(lines) + "\n"


def _audit_blind_texts_v045(texts_map):
    leaks = []
    for fname, txt in texts_map.items():
        if "\u00b7" in txt or "\u8131\u76f2" in txt or "\u8ba4\u8bc6\u8bba" in txt:
            leaks.append((fname, "FORBIDDEN_CHAR_OR_TERM"))
        for tok in EXTENDED_LEAK_TOKENS:
            if tok in txt:
                leaks.append((fname, tok))
    if leaks:
        raise RuntimeError(f"SURFACE_LEAK_DETECTED: {leaks[:10]}")


def _load_clean_by_arm(cohort_dir):
    by_arm = {}
    for arm in ARMS_4:
        path = os.path.join(cohort_dir, arm, "delivered_subset.jsonl")
        rows = bps._read_jsonl(path)
        clean_map = {}
        dropped = 0
        for r in rows:
            if any(pattern_hits(r).values()):
                dropped += 1
                continue
            pidx = int((r.get("meta") or {})["pair_idx"])
            clean_map[pidx] = r
        by_arm[arm] = clean_map
    common = sorted(set.intersection(*(set(by_arm[a].keys()) for a in ARMS_4)))
    return by_arm, set(common)


def _select_quadruplets(v045h_dir, v045b_dir, seed=20261125):
    h_by_arm, h_common = _load_clean_by_arm(v045h_dir)
    b_by_arm, b_common = _load_clean_by_arm(v045b_dir)

    missing_h = [idx for idx in V045H_RARE30_IDXS if idx not in h_common]
    if missing_h:
        raise RuntimeError(f"Missing clean V045H rare30 pairs: {missing_h}")
    missing_b = [idx for idx in V045B_RARE30_IDXS if idx not in b_common]
    if missing_b:
        raise RuntimeError(f"Missing clean V045B rare30 pairs: {missing_b}")

    quads = []
    for pidx in V045H_RARE30_IDXS:
        ref_meta = h_by_arm["cond_C_gated"][pidx].get("meta") or {}
        quads.append({
            "cohort": "V045H",
            "source_pair_idx": pidx,
            "rare30_all4_clean": True,
            "stratum": str(ref_meta.get("stratum") or bps._classify_stratum(h_by_arm["cond_C_gated"][pidx])),
            "primary_dx_raw": str(ref_meta.get("primary_dx_raw") or ""),
            "docs_by_arm": {a: h_by_arm[a][pidx] for a in ARMS_4},
        })

    for pidx in V045B_RARE30_IDXS:
        ref_meta = b_by_arm["cond_C_gated"][pidx].get("meta") or {}
        quads.append({
            "cohort": "V045B",
            "source_pair_idx": pidx,
            "rare30_all4_clean": True,
            "stratum": str(ref_meta.get("stratum") or bps._classify_stratum(b_by_arm["cond_C_gated"][pidx])),
            "primary_dx_raw": str(ref_meta.get("primary_dx_raw") or ""),
            "docs_by_arm": {a: b_by_arm[a][pidx] for a in ARMS_4},
        })

    rng = random.Random(seed)
    rem_pool = sorted(b_common - set(V045B_RARE30_IDXS))
    by_stratum = collections.defaultdict(list)
    for pidx in rem_pool:
        adm_c = b_by_arm["cond_C_gated"][pidx]
        st = str((adm_c.get("meta") or {}).get("stratum") or bps._classify_stratum(adm_c))
        by_stratum[st].append(pidx)
    for st in by_stratum:
        rng.shuffle(by_stratum[st])

    picked_extra = []
    used_b = set(V045B_RARE30_IDXS)
    for st, quota in V045B_TARGET_EXTRA_STRATA.items():
        for pidx in by_stratum.get(st, []):
            if len([x for x in picked_extra if x[0] == st]) >= quota:
                break
            if pidx not in used_b:
                picked_extra.append((st, pidx))
                used_b.add(pidx)

    if len(picked_extra) < 7:
        leftover = []
        for st in sorted(by_stratum):
            for pidx in by_stratum[st]:
                if pidx not in used_b:
                    leftover.append((st, pidx))
        rng.shuffle(leftover)
        for st, pidx in leftover[: 7 - len(picked_extra)]:
            picked_extra.append((st, pidx))
            used_b.add(pidx)

    if len(picked_extra) != 7:
        raise RuntimeError(f"Expected 7 extra V045B quadruplets, got {len(picked_extra)}")

    for st, pidx in sorted(picked_extra, key=lambda x: x[1]):
        ref_meta = b_by_arm["cond_C_gated"][pidx].get("meta") or {}
        quads.append({
            "cohort": "V045B",
            "source_pair_idx": pidx,
            "rare30_all4_clean": False,
            "stratum": st,
            "primary_dx_raw": str(ref_meta.get("primary_dx_raw") or ""),
            "docs_by_arm": {a: b_by_arm[a][pidx] for a in ARMS_4},
        })

    if len(quads) != 20:
        raise RuntimeError(f"Expected 20 quadruplets total, got {len(quads)}")
    return quads


def _write_rubric_md(out_dir, batch_files):
    b0 = batch_files[0]["file"] if batch_files else "BATCH_01_CASE_301_308.txt"
    pb0 = f"PROMPT_{b0}"
    prompt_body = """你现在是一名拥有十年以上临床与病案质控经验的三甲医院高年资主治医师兼病历质量评审专家。
下面你将收到若干份已经过匿名化和统一排版处理的完整住院电子病历系列文书（以 CASE_301、CASE_302 等编号标识，每份病例包含从入院到出院的多篇纵向文书；文中日期已转换为相对住院天数，如 [入院第+1天]）。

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
{"case_id": "CASE_301", "issues_found": ["问题或核查发现1（注明文书序号）", "问题或核查发现2"], "dim1_structure": 18, "dim2_temporal_consistency": 18, "dim3_diagnosis_evidence": 17, "dim4_clinical_appropriateness": 16, "dim5_narrative_richness": 15, "total_score": 84, "summary": "一句话客观总评"}

若某病例未发现明显问题，issues_found 可填写 ["未发现明显硬伤"]，summary 请给出客观概括。现在开始评审以下病历："""

    header = f"""# 住院病历质量客观盲评规则与提示词（v0.4.5-slim 双先验四臂配对 80 例）

## 使用说明

1. **盲评包构成**：
   - `batches/`：纯病例分批文件（每批 8 份，共 10 批：`BATCH_01`–`BATCH_10`，对应 `CASE_301` 至 `CASE_380`），方便手动粘贴正文。
   - `prompted_batches/`：**一键发送分批文件（推荐）**——已将下方完整盲评提示词与对应批次病例合并为一个文件（`{pb0}` 至 `PROMPT_BATCH_10_CASE_373_380.txt`），每个干净对话直接上传/复制单个文件即可开评。
   - `ALL_80_BLIND_CASES.txt`：全部 80 份匿名病历合并总文件；`cases/`：单病例文件（`CASE_301.txt`–`CASE_380.txt`）。
   - 本批包含 `20` 组同患者画像（`V045H` `9` 组 + `V045B` `11` 组，每组 4 臂共 `80` 份），采用区组零碰撞调度：**同一患者画像的四份对照病例绝不同时出现在同一批中**，且每批 8 例均等量均衡覆盖四个对比臂。
   - **严禁泄密提醒**：切勿向负责打分的外部 AI 发送 `sealed_do_not_send_to_ai/` 目录下的任何文件（含盲评密钥），也不要透露病例来源、版本或配对关系。
2. **汇总核分与精确统计**：将外部 AI 返回的全部 80 条 JSON 结果保存到一个或多个 `.txt` / `.jsonl` 文件中，随后运行：
   ```powershell
   python -B "d:\\Panyto\\Project\\关卡测试归档\\产品开发\\S5\\s5_kit\\v045_blind80_pack_and_score.py" score `
     --key "d:\\Panyto\\Project\\关卡测试归档\\产品开发\\S5\\盲评抽样_v045双先验四臂配对80例_20261124\\sealed_do_not_send_to_ai\\SEALED_V045_PAIRED80_KEY.json" `
     --inputs "<你的AI打分结果.txt>" `
     --out-dir "d:\\Panyto\\Project\\关卡测试归档\\产品开发\\S5\\盲评抽样_v045双先验四臂配对80例_20261124"
   ```

---

## 直接复制给外部 AI 的盲评提示词（与 75 例、20 例及 36 例完全同尺度的客观无引导版）

> 使用时：新建一个干净外部 AI 对话，直接发送 `prompted_batches/{pb0}`；或者复制下方虚线框内全部文字并粘贴 `batches/{b0}`。全部 10 批使用同一段提示词，保证评分尺度一致。

````text
{prompt_body}
````
"""
    with open(os.path.join(out_dir, "评分规则与盲评提示词.md"), "w", encoding="utf-8") as f:
        f.write(header)
    return prompt_body


def write_prompted_batches(out_dir, prompt_body):
    batches_dir = os.path.join(out_dir, "batches")
    prompted_dir = os.path.join(out_dir, "prompted_batches")
    os.makedirs(prompted_dir, exist_ok=True)
    written = []
    for name in sorted(os.listdir(batches_dir)):
        if not name.startswith("BATCH_") or not name.endswith(".txt"):
            continue
        bpath = os.path.join(batches_dir, name)
        with open(bpath, encoding="utf-8") as f:
            batch_txt = f.read().lstrip("\n")
        pname = f"PROMPT_{name}"
        ppath = os.path.join(prompted_dir, pname)
        with open(ppath, "w", encoding="utf-8") as f:
            f.write(prompt_body.rstrip() + "\n\n" + batch_txt)
        written.append(ppath)
    return written


def cmd_build(args):
    quads = _select_quadruplets(args.v045h_dir, args.v045b_dir, seed=args.seed)
    rng = random.Random(args.seed)
    rng.shuffle(quads)

    n_batches = 10
    batch_slots = [[] for _ in range(n_batches)]
    labeled_quads = []
    for idx, q in enumerate(quads):
        pid = f"PAIR_{idx + 1:02d}"
        q_rec = dict(q)
        q_rec["pair_id"] = pid
        labeled_quads.append(q_rec)
        if idx < 10:
            r = idx
            offsets = {"direct_32b": 0, "cond_A_unmasked": 1, "cond_B_visible_only": 2, "cond_C_gated": 3}
        else:
            r = idx - 10
            offsets = {"direct_32b": 0, "cond_A_unmasked": 2, "cond_B_visible_only": 5, "cond_C_gated": 7}
        for arm in ARMS_4:
            b_idx = (r + offsets[arm]) % n_batches
            batch_slots[b_idx].append((pid, q_rec, arm, q_rec["docs_by_arm"][arm]))

    for b_idx, blk in enumerate(batch_slots):
        assert len(blk) == 8, f"Batch {b_idx + 1} len={len(blk)}"
        assert len({x[0] for x in blk}) == 8, f"Pair collision in batch {b_idx + 1}"
        arm_cnt = collections.Counter(x[2] for x in blk)
        assert all(arm_cnt[a] == 2 for a in ARMS_4), f"Unbalanced arms in batch {b_idx + 1}: {arm_cnt}"
        rng.shuffle(blk)

    cases_dir = os.path.join(args.out_dir, "cases")
    batches_dir = os.path.join(args.out_dir, "batches")
    os.makedirs(cases_dir, exist_ok=True)
    os.makedirs(batches_dir, exist_ok=True)

    sealed_in_ws = os.path.join(args.out_dir, "sealed_do_not_send_to_ai")
    if os.path.exists(sealed_in_ws):
        raise RuntimeError(f"REFUSE_SEALED_DIR_IN_WORKSPACE_DURING_BUILD: {sealed_in_ws}")

    rendered = []
    key_rows = []
    texts_audit = {}
    run_idx = 0
    for b_idx, blk in enumerate(batch_slots):
        for pid, q_rec, arm, adm in blk:
            cid = f"CASE_{args.start_index + run_idx:03d}"
            run_idx += 1
            txt = render_blind_stay_v045(adm, cid)
            texts_audit[f"cases/{cid}.txt"] = txt
            cpath = os.path.join(cases_dir, f"{cid}.txt")
            with open(cpath, "w", encoding="utf-8") as f:
                f.write(txt)
            rendered.append((cid, b_idx + 1, txt))
            key_rows.append({
                "case_id": cid,
                "pair_id": pid,
                "cohort": q_rec["cohort"],
                "rare30_all4_clean": bool(q_rec["rare30_all4_clean"]),
                "source_pair_idx": int(q_rec["source_pair_idx"]),
                "batch_idx": b_idx + 1,
                "arm": arm,
                "orig_admission_id": str(adm.get("admission_id") or ""),
                "stratum": q_rec["stratum"],
                "primary_dx_raw": q_rec["primary_dx_raw"],
                "n_docs": len(adm.get("docs") or []),
                "rendered_chars": len(txt),
            })

    _audit_blind_texts_v045(texts_audit)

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

    all_path = os.path.join(args.out_dir, "ALL_80_BLIND_CASES.txt")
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
        "all_cases_file": {"file": "ALL_80_BLIND_CASES.txt", "sha256": bps._sha256_file(all_path)},
    }
    with open(os.path.join(args.out_dir, "BLIND80_MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(manifest_obj, f, ensure_ascii=False, indent=2)

    prompt_body = _write_rubric_md(args.out_dir, batch_files)
    write_prompted_batches(args.out_dir, prompt_body)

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
        "cohorts": dict(collections.Counter(q["cohort"] for q in labeled_quads)),
        "rare30_all4_clean_pairs": sum(1 for q in labeled_quads if q["rare30_all4_clean"]),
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

    print(
        "BLIND80_BUILD_OK",
        json.dumps(
            {
                "total_cases": len(rendered),
                "cohorts": key_obj["cohorts"],
                "rare30_all4_clean_pairs": key_obj["rare30_all4_clean_pairs"],
                "strata_counts": key_obj["strata_counts"],
                "arm_length_balance": arm_balance,
                "temp_key_sha256": key_sha,
            },
            ensure_ascii=False,
        ),
    )


def _exact_perm_p_k20(diffs):
    """Exact two-sided sign-flip permutation p-value (exact up to K=20 = 1,048,576 states)."""
    vals = [float(x) for x in diffs]
    k = len(vals)
    if k == 0 or all(abs(x) <= 1e-12 for x in vals):
        return 1.0
    if k <= 16:
        return bps._exact_paired_perm_p(vals, max_exact_n=16)
    if k <= 20:
        # Iterative gray-free half-split / recursion in pure python finishes 2^20 in <0.25s
        obs = abs(sum(vals))
        half = k // 2
        left_vals = vals[:half]
        right_vals = vals[half:]

        def _all_sums(arr):
            res = [0.0]
            for v in arr:
                res = [s + v for s in res] + [s - v for s in res]
            return res

        l_sums = _all_sums(left_vals)
        r_sums = sorted(_all_sums(right_vals))
        import bisect
        rn = len(r_sums)
        ge = 0
        eps = 1e-12
        for ls in l_sums:
            # Count rs such that ls + rs >= obs - eps or ls + rs <= -obs + eps
            ge_hi = rn - bisect.bisect_left(r_sums, (obs - eps) - ls)
            le_lo = bisect.bisect_right(r_sums, (-obs + eps) - ls)
            ge += ge_hi + le_lo
        tot = float(1 << k)
        return max(0.0, min(1.0, ge / tot))
    return bps._exact_paired_perm_p(vals, max_exact_n=16)


def _evaluate_subset(name, subset_rows, key_map):
    arms = ARMS_4
    by_arm = collections.defaultdict(list)
    by_pid_arm = collections.defaultdict(dict)
    for cid, rec in subset_rows:
        meta = key_map[cid]
        by_arm[meta["arm"]].append((meta, rec))
        by_pid_arm[meta["pair_id"]][meta["arm"]] = rec

    arm_stats = {arm: bps._summarize_arm_rows(by_arm.get(arm, [])) for arm in arms}
    mw_raw = []
    perm_raw = []
    paired_rows = []
    mw_rows = []

    for arm_a, arm_b in CONTRASTS_6:
        sa = [r["total_score"] for _, r in by_arm.get(arm_a, [])]
        sb = [r["total_score"] for _, r in by_arm.get(arm_b, [])]
        p_mw = bps._mann_whitney_u_p(sa, sb)
        mw_raw.append(p_mw)
        mw_diff = (
            round(arm_stats[arm_a]["mean"] - arm_stats[arm_b]["mean"], 2)
            if arm_stats[arm_a]["mean"] is not None and arm_stats[arm_b]["mean"] is not None
            else None
        )
        mw_rows.append({"arm_a": arm_a, "arm_b": arm_b, "mean_diff": mw_diff, "raw_p": round(p_mw, 6)})

        complete = [
            (pid, by_pid_arm[pid][arm_a], by_pid_arm[pid][arm_b])
            for pid in sorted(by_pid_arm)
            if arm_a in by_pid_arm[pid] and arm_b in by_pid_arm[pid]
        ]
        diffs = [ra["total_score"] - rb["total_score"] for _, ra, rb in complete]
        k_n = len(diffs)
        if k_n:
            m_diff, ci_lo, ci_hi = bps._boot_mean_ci(diffs, seed=20261125)
            sd_diff = round(math.sqrt(sum((x - (sum(diffs) / k_n)) ** 2 for x in diffs) / (k_n - 1)), 2) if k_n > 1 else None
            wins = sum(1 for x in diffs if x > 1e-12)
            ties = sum(1 for x in diffs if abs(x) <= 1e-12)
            losses = sum(1 for x in diffs if x < -1e-12)
            perm_p = _exact_perm_p_k20(diffs)
            wilc_p = bps._wilcoxon_signed_rank_p(diffs)
            dim_diffs = {}
            for d in bps.DIM_COLS:
                dd = [ra["dims"][d] - rb["dims"][d] for _, ra, rb in complete if d in ra["dims"] and d in rb["dims"]]
                dim_diffs[d] = round(sum(dd) / len(dd), 2) if dd else None
        else:
            m_diff = ci_lo = ci_hi = sd_diff = None
            wins = ties = losses = 0
            perm_p = wilc_p = 1.0
            dim_diffs = {d: None for d in bps.DIM_COLS}
        perm_raw.append(perm_p)
        paired_rows.append({
            "arm_a": arm_a,
            "arm_b": arm_b,
            "n_pairs": k_n,
            "mean_paired_diff": m_diff,
            "sd_diff": sd_diff,
            "ci95": [ci_lo, ci_hi],
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "perm_p": round(perm_p, 6),
            "wilcoxon_p": round(wilc_p, 6),
            "dim_paired_diffs": dim_diffs,
        })

    for row, hp in zip(mw_rows, bps._holm_bonferroni(mw_raw)):
        row["holm_p"] = round(hp, 6)
    for row, hp in zip(paired_rows, bps._holm_bonferroni(perm_raw)):
        row["holm_perm_p"] = round(hp, 6)

    return {
        "subset": name,
        "n_cases": len(subset_rows),
        "n_pairs": len(by_pid_arm),
        "arm_stats": arm_stats,
        "pairwise_mw": mw_rows,
        "paired_comparisons": paired_rows,
    }


def _format_subset_md(sub_res, title):
    lines = [
        f"## {title}（`K = {sub_res['n_pairs']}` 组，共 `{sub_res['n_cases']}` 例）",
        "",
        "| 分组 | N | 均分 ± 标准差 | 95% CI | 中位数 (IQR) | 最低–最高 | `dim1`结构 | `dim2`时序 | `dim3`诊断 | `dim4`诊疗 | `dim5`叙事 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS_4:
        st = sub_res["arm_stats"][arm]
        dm = st["dim_means"]
        ms = f"{st['mean']} ± {st['sd']}" if st["mean"] is not None else "—"
        ci = f"[{st['ci95'][0]}, {st['ci95'][1]}]" if st["ci95"][0] is not None else "—"
        iqr = f"{st['median']} ({st['iqr'][0]}–{st['iqr'][1]})" if st["median"] is not None else "—"
        mm = f"{st['min']}–{st['max']}" if st["min"] is not None else "—"
        dvals = [str(dm[d]) if dm[d] is not None else "—" for d in bps.DIM_COLS]
        lines.append(f"| **{arm}** | {st['n']} | {ms} | {ci} | {iqr} | {mm} | " + " | ".join(dvals) + " |")

    lines.extend([
        "",
        "| 同画像配对差 (A - B) | K | 配对均差 ± SD | 95% CI | 胜/平/负 | 精确置换 p | Holm p | Wilcoxon p | Δd1 | Δd2 | Δd3 | Δd4 | Δd5 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for pr in sub_res["paired_comparisons"]:
        ms_d = f"{pr['mean_paired_diff']} ± {pr['sd_diff']}" if pr["mean_paired_diff"] is not None else "—"
        ci_s = f"[{pr['ci95'][0]}, {pr['ci95'][1]}]" if pr["ci95"][0] is not None else "—"
        wtl = f"{pr['wins']}/{pr['ties']}/{pr['losses']}"
        dd = pr["dim_paired_diffs"]
        dvs = [str(dd[d]) if dd[d] is not None else "—" for d in bps.DIM_COLS]
        lines.append(
            f"| `{pr['arm_a']}` - `{pr['arm_b']}` | {pr['n_pairs']} | {ms_d} | {ci_s} | {wtl} | {pr['perm_p']} | {pr['holm_perm_p']} | {pr['wilcoxon_p']} | " + " | ".join(dvs) + " |"
        )
    lines.append("")
    return lines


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

    # Unseal key into out_dir only after validating complete 80/80 ratings
    sealed_dir = os.path.join(args.out_dir, "sealed_do_not_send_to_ai")
    os.makedirs(sealed_dir, exist_ok=True)
    sealed_key_dst = os.path.join(sealed_dir, "SEALED_V045_PAIRED80_KEY.json")
    if os.path.abspath(args.key) != os.path.abspath(sealed_key_dst):
        shutil.copy2(args.key, sealed_key_dst)
    key_sha = bps._sha256_file(sealed_key_dst)
    with open(sealed_key_dst + ".sha256", "w", encoding="utf-8") as f:
        f.write(f"{key_sha}  SEALED_V045_PAIRED80_KEY.json\n")

    all_rows = sorted(parsed_by_id.items(), key=lambda x: x[0])
    strict_rows = [(cid, r) for cid, r in all_rows if key_map[cid].get("rare30_all4_clean")]
    v045h_rows = [(cid, r) for cid, r in all_rows if key_map[cid].get("cohort") == "V045H"]
    v045b_rows = [(cid, r) for cid, r in all_rows if key_map[cid].get("cohort") == "V045B"]

    subgroups = {
        "pooled_k20": _evaluate_subset("pooled_k20", all_rows, key_map),
        "strict_rare30_k13": _evaluate_subset("strict_rare30_k13", strict_rows, key_map),
        "cohort_V045H_k9": _evaluate_subset("cohort_V045H_k9", v045h_rows, key_map),
        "cohort_V045B_k11": _evaluate_subset("cohort_V045B_k11", v045b_rows, key_map),
    }

    by_pair = collections.defaultdict(dict)
    for cid, rec in all_rows:
        m = key_map[cid]
        by_pair[m["pair_id"]][m["arm"]] = {**m, **rec}

    per_pair_rows = []
    c_issues_counter = collections.Counter()
    c_deducted_cases = []
    dm_deducted_cases = []
    for pid in sorted(by_pair):
        pm = by_pair[pid]
        ref = pm["cond_C_gated"]
        dm = pm["direct_32b"]
        a_r = pm["cond_A_unmasked"]
        b_r = pm["cond_B_visible_only"]
        diff_cd = round(ref["total_score"] - dm["total_score"], 2)
        per_pair_rows.append({
            "pair_id": pid,
            "cohort": ref["cohort"],
            "source_pair_idx": ref["source_pair_idx"],
            "rare30_all4_clean": ref["rare30_all4_clean"],
            "stratum": ref["stratum"],
            "primary_dx_raw": ref["primary_dx_raw"],
            "scores": {a: pm[a]["total_score"] for a in ARMS_4},
            "dims": {a: pm[a]["dims"] for a in ARMS_4},
            "diff_C_minus_direct": diff_cd,
            "diff_C_minus_B": round(ref["total_score"] - b_r["total_score"], 2),
            "diff_B_minus_A": round(b_r["total_score"] - a_r["total_score"], 2),
            "issues_by_arm": {a: pm[a]["issues_found"] for a in ARMS_4},
            "summary_by_arm": {a: pm[a]["summary"] for a in ARMS_4},
        })
        for iss in ref["issues_found"]:
            if "未发现明显硬伤" not in iss:
                c_issues_counter[iss] += 1
        c_deducted_cases.append({
            "pair_id": pid,
            "case_id": ref["case_id"],
            "cohort": ref["cohort"],
            "dx": ref["primary_dx_raw"],
            "total_score": ref["total_score"],
            "dims": ref["dims"],
            "issues_found": ref["issues_found"],
            "summary": ref["summary"],
        })
        dm_deducted_cases.append({
            "pair_id": pid,
            "case_id": dm["case_id"],
            "cohort": dm["cohort"],
            "dx": dm["primary_dx_raw"],
            "total_score": dm["total_score"],
            "dims": dm["dims"],
            "issues_found": dm["issues_found"],
            "summary": dm["summary"],
        })

    breakdown_obj = {
        "scored_total": len(parsed_by_id),
        "expected_total": len(key_map),
        "sealed_key_sha256": key_sha,
        "per_pair_breakdown": per_pair_rows,
        "cond_C_gated_details": c_deducted_cases,
        "direct_32b_details": dm_deducted_cases,
    }
    report_obj = {
        "scored_total": len(parsed_by_id),
        "expected_total": len(key_map),
        "missing_case_ids": missing_ids,
        "duplicate_overwrites": dup_ids,
        "dim_sum_mismatches": sum_mismatches,
        "sealed_key_sha256": key_sha,
        "subgroups": subgroups,
    }

    md_lines = [
        "# `v0.4.5-slim` 双先验四臂独立 AI 盲评拆封统计结果",
        "",
        f"- **有效核分病例数**：`{len(parsed_by_id)} / {len(key_map)}`（缺漏 `{len(missing_ids)}` 例，五维加和不一致 `{len(sum_mismatches)}` 例）",
        f"- **解封密钥 SHA-256**：`{key_sha}`",
        "",
    ]
    md_lines.extend(_format_subset_md(subgroups["pooled_k20"], "一、主汇总口径（合并双先验）"))
    md_lines.extend(_format_subset_md(subgroups["strict_rare30_k13"], "二、严格 `rare30 == 0` 隐私子集"))
    md_lines.extend(_format_subset_md(subgroups["cohort_V045H_k9"], "三、`V045H` 医院先验留出子集"))
    md_lines.extend(_format_subset_md(subgroups["cohort_V045B_k11"], "四、`V045B` 纯公开路线 B 子集"))
    md_lines.extend([
        "## 五、逐对得分总览（`PAIR_01`–`PAIR_20`）",
        "",
        "| Pair | 队列 | 分层 | rare30清零 | 主诊断 | `direct_32b` | `cond_A` | `cond_B` | `cond_C` | `C - direct` | `C - B` | `B - A` |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in per_pair_rows:
        sc = r["scores"]
        r30_lbl = "Y" if r["rare30_all4_clean"] else "N"
        md_lines.append(
            f"| {r['pair_id']} | {r['cohort']} | {r['stratum']} | {r30_lbl} | {r['primary_dx_raw']} | "
            f"{sc['direct_32b']} | {sc['cond_A_unmasked']} | {sc['cond_B_visible_only']} | {sc['cond_C_gated']} | "
            f"{r['diff_C_minus_direct']:+g} | {r['diff_C_minus_B']:+g} | {r['diff_B_minus_A']:+g} |"
        )

    md_text = "\n".join(md_lines) + "\n"
    for bad in ("\u00b7", "\u8131\u76f2", "\u8ba4\u8bc6\u8bba"):
        md_text = md_text.replace(bad, "-")

    md_path = os.path.join(args.out_dir, "盲评拆封统计结果.md")
    json_path = os.path.join(args.out_dir, "盲评拆封统计结果.json")
    bd_path = os.path.join(args.out_dir, "同画像20对四臂逐对归因与扣分拆解.json")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report_obj, f, ensure_ascii=False, indent=2)
    with open(bd_path, "w", encoding="utf-8") as f:
        json.dump(breakdown_obj, f, ensure_ascii=False, indent=2)

    print(
        "BLIND80_SCORE_OK",
        json.dumps(
            {
                "scored_total": len(parsed_by_id),
                "pooled_means": {a: subgroups["pooled_k20"]["arm_stats"][a]["mean"] for a in ARMS_4},
                "md_path": md_path,
            },
            ensure_ascii=False,
        ),
    )


def main():
    ap = argparse.ArgumentParser(description="Build & score v0.4.5-slim dual-prior 4-arm 80-case blind evaluation.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build")
    pb.add_argument("--v045h-dir", required=True)
    pb.add_argument("--v045b-dir", required=True)
    pb.add_argument("--out-dir", required=True)
    pb.add_argument("--temp-key-path", required=True)
    pb.add_argument("--start-index", type=int, default=301)
    pb.add_argument("--seed", type=int, default=20261125)

    ps = sub.add_parser("score")
    ps.add_argument("--key", required=True)
    ps.add_argument("--inputs", nargs="+", required=True)
    ps.add_argument("--out-dir", required=True)

    args = ap.parse_args()
    if args.cmd == "build":
        cmd_build(args)
    else:
        cmd_score(args)


if __name__ == "__main__":
    main()
