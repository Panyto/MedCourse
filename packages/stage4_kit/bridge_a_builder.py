#!/usr/bin/env python3
"""Controlled Bridge A trajectory builder (Train 240 / Val 80, 5 snapshots each).

Produces equal-task final supervision (`bridge_a_final_tasks_{train,val}.jsonl`),
programmatically verified full-state auxiliary supervision (`bridge_a_verified_state_{train,val}.jsonl`),
unlabeled self-state generation prompts (`bridge_a_self_state_prompts_{train,val}.jsonl`),
optional matched `replay_zh` extraction (`bridge_a_replay_zh.jsonl`), and strict
mechanical audits (counts, 5-snapshot structure, disjoint train/val pools & templates,
zero future leaks, zero pointer crutches, all 5 transitions, unflagged != normal,
and optional tokenizer max-len + MIMIC demo_dev overlap verification).
"""

import argparse
import hashlib
import json
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SYS_MSG = (
    "你是规范的临床住院病历与状态记录助手。"
    "必须严格依据截至当前截断时刻的已授权可见资料与临床事件进行书写，严禁剧透或编造尚未回报的检查结论。"
)

# Disjoint synthetic clinical entity pools (intentionally non-overlapping with MIMIC English labels
# and cleanly partitioned between A_train and B_val).
TRAIN_LABS = [
    ("血清前白蛋白（血清标本）", "mg/dL", (14.0, 36.0), (8.0, 13.5), 1),
    ("血清视黄醇结合蛋白（血液标本）", "mg/dL", (3.0, 6.0), (1.2, 2.7), 1),
    ("血浆同型半胱氨酸（血液标本）", "umol/L", (5.0, 15.0), (18.5, 42.0), 1),
    ("血清胱抑素C（血清标本）", "mg/L", (0.55, 1.05), (1.25, 2.80), 2),
    ("全血超敏C反应蛋白（全血标本）", "mg/L", (0.2, 5.0), (12.0, 88.0), 1),
    ("血清降钙素原（血清标本）", "ng/mL", (0.02, 0.25), (0.65, 9.50), 2),
    ("血浆D-二聚体（血浆标本）", "mg/L", (0.10, 0.50), (0.90, 5.20), 2),
    ("血清铁蛋白（血清标本）", "ng/mL", (30.0, 260.0), (340.0, 890.0), 1),
    ("血清铜蓝蛋白（血清标本）", "g/L", (0.22, 0.52), (0.10, 0.19), 2),
    ("血清淀粉样蛋白A（血清标本）", "mg/L", (1.0, 9.5), (22.0, 145.0), 1),
    ("血清胃泌素17（血清标本）", "pmol/L", (1.2, 6.8), (10.5, 29.0), 1),
    ("血浆脑钠肽前体（血浆标本）", "pg/mL", (35.0, 120.0), (420.0, 2400.0), 0),
    ("血清肌红蛋白（血清标本）", "ng/mL", (12.0, 70.0), (110.0, 580.0), 1),
    ("血清肌酸激酶同工酶（血清标本）", "ng/mL", (0.5, 4.8), (9.5, 68.0), 1),
    ("血清总胆汁酸（血清标本）", "umol/L", (0.5, 9.5), (16.0, 85.0), 1),
    ("血清胆碱酯酶（血清标本）", "U/L", (4500.0, 11000.0), (1800.0, 3600.0), 0),
    ("血清载脂蛋白A1（血清标本）", "g/L", (1.10, 1.65), (0.55, 0.90), 2),
    ("血清载脂蛋白B（血清标本）", "g/L", (0.60, 1.10), (1.35, 2.20), 2),
    ("血浆纤维蛋白原（血浆标本）", "g/L", (2.00, 4.00), (4.80, 7.90), 2),
    ("血浆抗凝血酶III（血浆标本）", "%", (80.0, 120.0), (42.0, 68.0), 1),
    ("血清转铁蛋白（血清标本）", "g/L", (2.00, 3.60), (0.95, 1.65), 2),
    ("血清叶酸（血清标本）", "ng/mL", (4.5, 18.0), (1.2, 3.2), 1),
    ("血清维生素B12（血清标本）", "pg/mL", (220.0, 880.0), (85.0, 175.0), 0),
    ("血清骨钙素（血清标本）", "ng/mL", (11.0, 38.0), (48.0, 96.0), 1),
]

VAL_LABS = [
    ("血清甘胆酸（血清标本）", "mg/L", (0.4, 2.6), (4.8, 18.5), 1),
    ("血清α-L-岩藻糖苷酶（血清标本）", "U/L", (12.0, 38.0), (46.0, 92.0), 1),
    ("血清唾液酸（血清标本）", "mg/dL", (45.0, 74.0), (82.0, 118.0), 1),
    ("血清β2微球蛋白（血清标本）", "mg/L", (1.00, 2.40), (3.10, 7.60), 2),
    ("血浆脂蛋白相关磷脂酶（血浆标本）", "ng/mL", (40.0, 175.0), (215.0, 410.0), 1),
    ("血清缺血修饰白蛋白（血清标本）", "U/mL", (55.0, 82.0), (89.0, 132.0), 1),
    ("血清补体C1q（血清标本）", "mg/L", (155.0, 235.0), (95.0, 140.0), 1),
    ("血清抗链球菌溶血素O（血清标本）", "IU/mL", (20.0, 180.0), (240.0, 620.0), 0),
    ("血清透明质酸（血清标本）", "ng/mL", (15.0, 95.0), (140.0, 420.0), 1),
    ("血清层粘连蛋白（血清标本）", "ng/mL", (45.0, 125.0), (165.0, 360.0), 1),
    ("血清糖类抗原199（血清标本）", "U/mL", (2.0, 34.0), (52.0, 280.0), 1),
    ("血清甲胎蛋白（血清标本）", "ng/mL", (0.8, 7.0), (18.0, 190.0), 1),
    ("血清癌胚抗原（血清标本）", "ng/mL", (0.5, 4.8), (11.0, 65.0), 1),
    ("血清神经元特异性烯醇化酶（血清标本）", "ng/mL", (3.0, 15.0), (24.0, 86.0), 1),
    ("血浆纤溶酶原（血浆标本）", "%", (78.0, 128.0), (38.0, 65.0), 1),
    ("血清补体C3（血清标本）", "g/L", (0.85, 1.65), (0.35, 0.68), 2),
    ("血清补体C4（血清标本）", "g/L", (0.14, 0.38), (0.04, 0.10), 2),
    ("血清免疫球蛋白E（血清标本）", "IU/mL", (10.0, 95.0), (180.0, 780.0), 0),
]

TRAIN_MEDS = [
    ("头孢唑肟钠", ["1.0g IV q8h", "2.0g IV q12h", "2.0g IV q8h"]),
    ("奥美拉唑肠溶制剂", ["40mg IV qd", "40mg IV q12h", "20mg PO qd"]),
    ("托拉塞米注射液", ["10mg IV qd", "20mg IV q12h", "20mg PO qd"]),
    ("左氧氟沙星氯化钠", ["500mg IV qd", "750mg IV qd", "500mg PO qd"]),
    ("氨溴索静脉制剂", ["30mg IV bid", "60mg IV tid", "30mg PO tid"]),
    ("低分子肝素钙", ["4100IU SC qd", "4100IU SC q12h", "6000IU SC qd"]),
    ("美罗培南粉针剂", ["0.5g IV q8h", "1.0g IV q8h", "1.0g IV q12h"]),
    ("单硝酸异山梨酯", ["20mg IV drip", "40mg PO qd", "20mg PO bid"]),
]

VAL_MEDS = [
    ("哌拉西林舒巴坦钠", ["2.5g IV q8h", "5.0g IV q12h", "5.0g IV q8h"]),
    ("艾司奥美拉唑制剂", ["40mg IV q12h", "40mg IV qd", "20mg PO qd"]),
    ("布美他尼注射剂", ["1mg IV qd", "2mg IV q12h", "1mg PO bid"]),
    ("莫西沙星氯化钠", ["400mg IV qd", "400mg PO qd", "200mg IV q12h"]),
    ("乙酰半胱氨酸泡腾", ["600mg PO bid", "300mg IV qd", "600mg PO qd"]),
    ("那屈肝素钙注射液", ["3800IU SC qd", "5700IU SC q12h", "4100IU SC qd"]),
]

TRAIN_MICRO = [
    ("深部痰液标本 - 需氧培养与药敏", ["泛耐药鲍曼不动杆菌", "产ESBL肺炎克雷伯菌"]),
    ("中段清洁尿液 - 定量细菌培养", ["粪肠球菌", "耐碳青霉烯大肠埃希菌"]),
    ("腹腔穿刺引流液 - 厌氧及需氧培养", ["脆弱拟杆菌", "铜绿假单胞菌"]),
    ("胆汁引流液 - 病原学分离鉴定", ["屎肠球菌", "弗氏柠檬酸杆菌"]),
]

VAL_MICRO = [
    ("支气管肺泡灌洗液 - 细菌分型培养", ["嗜麦芽窄食单胞菌", "粘质沙雷菌"]),
    ("胸腔积液标本 - 常规病原体培养", ["咽峡炎链球菌", "凝固酶阴性葡萄球菌"]),
    ("导管尖端组织 - 半定量微生物培养", ["表皮葡萄球菌", "光滑念珠菌"]),
]

TRAIN_ADMIT_TYPES = ["急诊留观入院", "普通病房择期入院", "重症医学转入"]
VAL_ADMIT_TYPES = ["门急诊急危入院", "专科平诊收治", "院际会诊转入"]


def _fmt_dt(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M")


def _stable_seed(split_name: str, domain: str, traj_idx: int) -> int:
    h = hashlib.sha256(f"bridge_a::{split_name}::{domain}::{traj_idx}".encode("utf-8")).hexdigest()
    return int(h[:12], 16)


def _rand_eid(rng: random.Random, prefix: str, used: Set[str]) -> str:
    lo = 800000 if prefix in ("L", "R", "M", "B") else 900000
    hi = 899999 if prefix in ("L", "R", "M", "B") else 999999
    while True:
        eid = f"{prefix}{rng.randint(lo, hi)}"
        if eid not in used:
            used.add(eid)
            return eid


def _patient_header(split_name: str, sex_cn: str, age: int, admit_type: str, admit_dt: datetime, cutoff: datetime) -> str:
    """Use disjoint header framing across train (family A) and val (family B)."""
    if split_name == "train":
        return (
            f"【住院电子病历轨迹记录】\n"
            f"- 基本资料：{sex_cn}，{age}岁 | 收治渠道：{admit_type} | 入科时刻：{_fmt_dt(admit_dt)}\n"
            f"- 轨迹评估截断时刻：{_fmt_dt(cutoff)}\n"
        )
    return (
        f"【病区交班临床时间轴】\n"
        f"患者特征：{sex_cn}性（{age}岁），经{admit_type}于{_fmt_dt(admit_dt)}入院。\n"
        f"受控评估时点：{_fmt_dt(cutoff)}（严禁使用此时点之后尚未发布的数据）。\n"
    )


def _gen_val(rng: random.Random, spec: Tuple[str, str, Tuple[float, float], Tuple[float, float], int], force_abnormal: bool) -> Tuple[float, str, str, str, str]:
    lbl, uom, norm_rng, abn_rng, dec = spec
    lo, hi = abn_rng if force_abnormal else norm_rng
    v = round(rng.uniform(lo, hi), dec)
    if dec == 0:
        v = float(int(round(v)))
        raw_s = str(int(v))
    else:
        raw_s = f"{v:.{dec}f}"
    # Strictly preserve unflagged != normal
    flag = "abnormal" if force_abnormal else "unflagged"
    flag_cn = "异常" if force_abnormal else "未标异常"
    return v, raw_s, f"{raw_s} {uom}", flag, flag_cn


def _sample_base_meta(rng: random.Random, split_name: str, traj_idx: int) -> Dict[str, Any]:
    admit_types = TRAIN_ADMIT_TYPES if split_name == "train" else VAL_ADMIT_TYPES
    base_year = 2191 if split_name == "train" else 2195
    admit_dt = datetime(base_year, 1 + (traj_idx % 11), 1 + ((traj_idx * 3) % 25), 8, 15) + timedelta(minutes=rng.randint(0, 120))
    prefix_num = 91000000 if split_name == "train" else 92000000
    subj_id = f"BA_{split_name.upper()}_{prefix_num + traj_idx}"
    hadm_id = f"BH_{split_name.upper()}_{prefix_num + traj_idx}"
    return {
        "subject_id": subj_id,
        "hadm_id": hadm_id,
        "sex_cn": rng.choice(["男", "女"]),
        "age": rng.randint(24, 86),
        "admit_type": admit_types[traj_idx % len(admit_types)],
        "admit_dt": admit_dt,
    }


def _make_state_prompt(hdr: str, body: str, cutoff_s: str, domain_hint: str, is_micro: bool = False) -> str:
    empty_rule = "严格空值原则：若某类截至截断时刻在上方事件流中无对应记录，必须输出空列表 []，严禁凭空编造未在上方事件流中出现的 ID 或数值。"
    if is_micro:
        schema_rule = (
            f"输出结构约束：pending_orders、open_medications、discontinued_medications 为纯字符串 ID 列表（仅填上方事件流中实际出现的 ID，禁止嵌套字典或写药名）；"
            f"reported_results 仅保留 4 键对象列表，键名严格为 event_id（字符串）、release_id（字符串）、positive（布尔值 true/false）、organisms（字符串列表），禁止多余字段。\n"
            f"{empty_rule}\n"
            f"请只输出一行紧凑合法 JSON（不要换行、额外说明或 markdown），严格遵守以下 5 键空值骨架并按实际可见事件填充：\n"
            f"{{\"cutoff\": \"{cutoff_s}\", \"pending_orders\": [], \"reported_results\": [], \"open_medications\": [], \"discontinued_medications\": []}}"
        )
    else:
        schema_rule = (
            f"输出结构约束：pending_orders、open_medications、discontinued_medications 为纯字符串 ID 列表（仅填上方事件流中实际出现的 ID，禁止写药名或嵌套字典）；"
            f"reported_results 仅保留 4 键对象列表，键名严格为 event_id（字符串）、release_id（字符串）、value（数值）、flag（仅限 \"abnormal\" 或 \"unflagged\"），禁止多余字段。\n"
            f"{empty_rule}\n"
            f"请只输出一行紧凑合法 JSON（不要换行、额外说明或 markdown），严格遵守以下 5 键空值骨架并按实际可见事件填充：\n"
            f"{{\"cutoff\": \"{cutoff_s}\", \"pending_orders\": [], \"reported_results\": [], \"open_medications\": [], \"discontinued_medications\": []}}"
        )
    return (
        f"{hdr}\n"
        f"【截至 {cutoff_s} 的可见客观临床事件流】\n{body}\n\n"
        f"【全量客观状态账本盘点任务（VerifiedState）】\n"
        f"请严格仅依据上述截至 {cutoff_s} 的可见记录，汇总当前客观世界状态账本（{domain_hint}）。\n"
        f"注意：未标异常只能记为 \"unflagged\"（不得擅自改写为 \"normal\"）；停用旧药嘱不代表同药名新开订单停用；尚未发布报告的检验/微生物不得填入未来结果。\n"
        f"{schema_rule}"
    )


def _sort_events_shuffled_ties(rng: random.Random, events: List[Tuple[datetime, str, str]]) -> List[Tuple[datetime, str, str]]:
    """Shuffle simultaneous-timestamp rows before stable timestamp sort to avoid ID-order shortcuts."""
    evs = list(events)
    rng.shuffle(evs)
    evs.sort(key=lambda z: z[0])
    return evs


def _lab_design_for_idx(traj_idx: int) -> Tuple[int, str, int, bool, bool]:
    """Deterministically assign (n_priors, burst_bin, rank, long_bg, burst_before_t1) with exact 5/20/60/15 prior mix."""
    m = traj_idx % 20
    if m == 0:
        n_priors = 0
        rank = traj_idx // 20
    elif 1 <= m <= 4:
        n_priors = 1
        rank = (traj_idx // 20) * 4 + (m - 1)
    elif 5 <= m <= 16:
        n_priors = 2
        rank = (traj_idx // 20) * 12 + (m - 5)
    else:
        n_priors = 3
        rank = (traj_idx // 20) * 3 + (m - 17)
    cyc = ["low_0_2", "dense_6_14", "modest_3_5", "low_0_2", "dense_6_14"]
    burst_bin = cyc[rank % len(cyc)]
    long_bg = ((rank // len(cyc)) % 2 == 1) if n_priors >= 2 else (rank % 2 == 1)
    burst_before_t1 = (rank % 2 == 0)
    return n_priors, burst_bin, rank, long_bg, burst_before_t1


def _render_lab_trajectory(split_name: str, traj_idx: int) -> Dict[str, Any]:
    rng = random.Random(_stable_seed(split_name, "lab", traj_idx))
    meta = _sample_base_meta(rng, split_name, traj_idx)
    pool = TRAIN_LABS if split_name == "train" else VAL_LABS
    used: Set[str] = set()
    used_lc: Set[Tuple[str, str]] = set()
    used_disps: Set[str] = set()

    n_priors, burst_bin, _rank, long_bg, burst_before_t1 = _lab_design_for_idx(traj_idx)
    if burst_bin == "low_0_2":
        burst_size = rng.randint(0, 2)
    elif burst_bin == "modest_3_5":
        burst_size = rng.randint(3, 5)
    else:
        max_b = 14 if n_priors <= 1 else (12 if n_priors == 2 else 11)
        burst_size = rng.randint(6, min(max_b, len(pool) - 3))

    t_idx = traj_idx % len(pool)
    t_spec = pool[t_idx]
    other_specs = [pool[(t_idx + off) % len(pool)] for off in range(1, len(pool))]
    d_spec = other_specs[0]
    d2_spec = other_specs[1]
    burst_specs = other_specs[2 : 2 + burst_size]
    tlbl = t_spec[0]

    tgt_abn = (traj_idx % 2 == 1)

    def unique_ct(lbl: str, cand: datetime) -> datetime:
        dt = cand
        while (lbl, _fmt_dt(dt)) in used_lc:
            dt += timedelta(minutes=1)
        used_lc.add((lbl, _fmt_dt(dt)))
        return dt

    def gen_distinct(sp: Tuple[str, str, Tuple[float, float], Tuple[float, float], int], abn: bool):
        for _ in range(50):
            v, r, d, f, fc = _gen_val(rng, sp, abn)
            if not any(d in u or u in d for u in used_disps):
                used_disps.add(d)
                return v, r, d, f, fc
        return _gen_val(rng, sp, abn)

    t0_base = meta["admit_dt"] + timedelta(minutes=rng.randint(45, 120))
    all_lab_specs: List[Tuple[str, str, str, datetime, datetime, float, str, str, str]] = []

    cursor_dt = t0_base
    last_early_st = t0_base + timedelta(minutes=60)
    if n_priors == 0:
        b0_sp = other_specs[-1]
        b0_ct = unique_ct(b0_sp[0], t0_base)
        b0_st = b0_ct + timedelta(minutes=rng.randint(70, 120))
        b0_oid, b0_rid = _rand_eid(rng, "L", used), _rand_eid(rng, "R", used)
        b0_val, _, b0_disp, b0_flg, b0_fcn = gen_distinct(b0_sp, (traj_idx % 2 == 0))
        all_lab_specs.append((b0_oid, b0_rid, b0_sp[0], b0_ct, b0_st, b0_val, b0_disp, b0_flg, b0_fcn))
        last_early_st = b0_st
    else:
        for pi in range(n_priors):
            p_ct = unique_ct(tlbl, cursor_dt)
            p_st = p_ct + timedelta(minutes=rng.randint(75, 130))
            p_oid, p_rid = _rand_eid(rng, "L", used), _rand_eid(rng, "R", used)
            p_abn = tgt_abn if ((pi + traj_idx) % 2 == 0) else (not tgt_abn)
            p_val, _, p_disp, p_flg, p_fcn = gen_distinct(t_spec, p_abn)
            all_lab_specs.append((p_oid, p_rid, tlbl, p_ct, p_st, p_val, p_disp, p_flg, p_fcn))
            last_early_st = p_st
            cursor_dt = p_st + timedelta(minutes=rng.randint(35, 95))

    tgt_ct = unique_ct(tlbl, last_early_st + timedelta(minutes=rng.randint(45, 150)))
    tgt_st = tgt_ct + timedelta(minutes=rng.randint(240, 360))
    t_oid, t_rid = _rand_eid(rng, "L", used), _rand_eid(rng, "R", used)
    t_val, _t_raw, t_disp, t_flg, t_fcn = gen_distinct(t_spec, tgt_abn)
    all_lab_specs.append((t_oid, t_rid, tlbl, tgt_ct, tgt_st, t_val, t_disp, t_flg, t_fcn))

    burst_max_st = tgt_ct
    for bi, b_sp in enumerate(burst_specs):
        b_ct = tgt_ct
        used_lc.add((b_sp[0], _fmt_dt(b_ct)))
        if burst_before_t1:
            b_st = tgt_ct + timedelta(minutes=rng.randint(20, 50))
        else:
            b_st = tgt_ct + timedelta(minutes=rng.randint(90, 135))
        if b_st > burst_max_st:
            burst_max_st = b_st
        b_oid, b_rid = _rand_eid(rng, "L", used), _rand_eid(rng, "R", used)
        b_val, _, b_disp, b_flg, b_fcn = gen_distinct(b_sp, ((traj_idx + bi) % 2 == 0))
        all_lab_specs.append((b_oid, b_rid, b_sp[0], b_ct, b_st, b_val, b_disp, b_flg, b_fcn))

    dist1_ct = unique_ct(d_spec[0], tgt_ct + timedelta(minutes=rng.randint(10, 35)))
    dist1_st = tgt_ct + timedelta(minutes=rng.randint(95, 140))
    d1_oid, d1_rid = _rand_eid(rng, "L", used), _rand_eid(rng, "R", used)
    d1_val, _, d1_disp, d1_flg, d1_fcn = gen_distinct(d_spec, (traj_idx % 3 == 0))
    all_lab_specs.append((d1_oid, d1_rid, d_spec[0], dist1_ct, dist1_st, d1_val, d1_disp, d1_flg, d1_fcn))

    if burst_bin != "dense_6_14":
        dist2_ct = unique_ct(d2_spec[0], tgt_ct + timedelta(minutes=rng.randint(40, 85)))
        dist2_st = tgt_st + timedelta(minutes=rng.randint(90, 210))
        d2_oid, d2_rid = _rand_eid(rng, "L", used), _rand_eid(rng, "R", used)
        d2_val, _, d2_disp, d2_flg, d2_fcn = gen_distinct(d2_spec, (traj_idx % 3 == 1))
        all_lab_specs.append((d2_oid, d2_rid, d2_spec[0], dist2_ct, dist2_st, d2_val, d2_disp, d2_flg, d2_fcn))

    same_later_ct = unique_ct(tlbl, tgt_st + timedelta(minutes=rng.randint(30, 90)))
    same_later_st = same_later_ct + timedelta(minutes=rng.randint(180, 300))
    sl_oid, sl_rid = _rand_eid(rng, "L", used), _rand_eid(rng, "R", used)
    sl_val, _, sl_disp, sl_flg, sl_fcn = gen_distinct(t_spec, not tgt_abn)
    all_lab_specs.append((sl_oid, sl_rid, tlbl, same_later_ct, same_later_st, sl_val, sl_disp, sl_flg, sl_fcn))

    if burst_bin == "dense_6_14":
        n_extra = 0
    elif long_bg and burst_bin == "low_0_2" and n_priors <= 1:
        n_extra = rng.randint(3, 4)
    elif long_bg:
        n_extra = rng.randint(1, 2)
    else:
        n_extra = rng.randint(0, 1)
    for ex_i in range(n_extra):
        ex_cand_idx = 2 + burst_size + ex_i
        if ex_cand_idx >= len(other_specs) - (1 if n_priors == 0 else 0):
            break
        ex_sp = other_specs[ex_cand_idx]
        ex_oid, ex_rid = _rand_eid(rng, "L", used), _rand_eid(rng, "R", used)
        if ex_i % 2 == 0:
            ex_ct = unique_ct(ex_sp[0], t0_base + timedelta(minutes=rng.randint(10, 65)))
            ex_st = ex_ct + timedelta(minutes=rng.randint(50, 110))
        else:
            ex_ct = unique_ct(ex_sp[0], tgt_ct + timedelta(minutes=rng.randint(15, 95)))
            ex_st = tgt_st + timedelta(minutes=rng.randint(30, 180))
        ex_val, _, ex_disp, ex_flg, ex_fcn = gen_distinct(ex_sp, rng.random() < 0.5)
        all_lab_specs.append((ex_oid, ex_rid, ex_sp[0], ex_ct, ex_st, ex_val, ex_disp, ex_flg, ex_fcn))

    med_pool = TRAIN_MEDS if split_name == "train" else VAL_MEDS
    md_name, md_doses = med_pool[traj_idx % len(med_pool)]
    med_events: List[Tuple[datetime, str, str, str, Optional[str]]] = []
    if burst_bin == "dense_6_14":
        n_med_bg = rng.randint(1, 3)
    else:
        n_med_bg = rng.randint(6, 8) if long_bg else rng.randint(0, 2)
    m_old = ""
    if n_med_bg >= 1:
        med_t1 = tgt_ct - timedelta(minutes=rng.randint(20, 55))
        m_old = _rand_eid(rng, "M", used)
        med_events.append((med_t1, m_old, "New", f"[{m_old}] {_fmt_dt(med_t1)} 新开药嘱：{md_name} {md_doses[0]}", None))
    if n_med_bg >= 2:
        med_dc = dist1_st + timedelta(minutes=rng.randint(5, 25))
        m_dc = _rand_eid(rng, "M", used)
        m_new = _rand_eid(rng, "M", used)
        med_sib = med_dc + timedelta(minutes=rng.randint(1, 12))
        med_events.append((med_dc, m_dc, "D/C", f"[{m_dc}] {_fmt_dt(med_dc)} 停用医嘱 (D/C)：明确停止原药嘱 [{m_old}]（{md_name}）", m_old))
        med_events.append((med_sib, m_new, "New", f"[{m_new}] {_fmt_dt(med_sib)} 新开药嘱：{md_name} {md_doses[1]}", None))
    for mi in range(max(0, n_med_bg - 3)):
        bg_mname, bg_doses = med_pool[(traj_idx + 1 + mi) % len(med_pool)]
        bg_mid = _rand_eid(rng, "M", used)
        bg_mt = t0_base + timedelta(minutes=rng.randint(5, 45) + 18 * mi)
        if bg_mt > tgt_ct - timedelta(minutes=2):
            bg_mt = tgt_ct - timedelta(minutes=2 + mi)
        med_events.append((bg_mt, bg_mid, "New", f"[{bg_mid}] {_fmt_dt(bg_mt)} 新开药嘱：{bg_mname} {bg_doses[mi % len(bg_doses)]}", None))

    t0_cut = min(tgt_ct - timedelta(minutes=10), last_early_st + timedelta(minutes=rng.randint(10, 25)))
    if burst_before_t1 and burst_size > 0:
        t1_cut = min(dist1_st - timedelta(minutes=10), max(tgt_ct + timedelta(minutes=56), burst_max_st + timedelta(minutes=6)))
        t2_cut = min(tgt_st - timedelta(minutes=15), dist1_st + timedelta(minutes=rng.randint(10, 35)))
    else:
        t1_cut = min(dist1_st - timedelta(minutes=10), tgt_ct + timedelta(minutes=rng.randint(35, 60)))
        t2_cut = min(tgt_st - timedelta(minutes=15), max(dist1_st, burst_max_st) + timedelta(minutes=rng.randint(10, 25)))
    t3_cut = min(same_later_ct - timedelta(minutes=5), tgt_st + timedelta(minutes=rng.randint(10, 25)))
    t4_cut = min(same_later_st - timedelta(minutes=15), same_later_ct + timedelta(minutes=rng.randint(20, 60)))

    cutoffs = [
        ("t0_prior_reported", t0_cut, False, None),
        ("t1_pre_release", t1_cut, False, ("pre_release", "pre_release")),
        ("t2_distractor_unrelated_release", t2_cut, False, ("ctrl_unchanged_pending", "distractor_unrelated_release")),
        ("t3_post_release", t3_cut, True, ("post_release", "post_release")),
        ("t4_post_later_same_pending", t4_cut, True, ("ctrl_unchanged_reported", "unchanged_reported")),
    ]

    def build_view(cutoff: datetime) -> Tuple[str, str, Dict[str, Any], List[str]]:
        events: List[Tuple[datetime, str, str]] = []
        vis_eids: Set[str] = set()
        pend_state, rep_state = [], []
        for oid, rid, lbl, ct, st, val, disp, flg, fcn in all_lab_specs:
            ct_s = _fmt_dt(ct)
            if ct <= cutoff:
                vis_eids.add(oid)
                events.append((ct, oid, f"[{oid}] {ct_s} 采集检验标本：{lbl}"))
                if st <= cutoff:
                    vis_eids.add(rid)
                    events.append((st, rid, f"[{rid}] {_fmt_dt(st)} 检验报告发布：{lbl}（采样时间 {ct_s}）= {disp}（标记：{fcn}）"))
                    rep_state.append({"event_id": oid, "release_id": rid, "value": val, "flag": flg})
                else:
                    pend_state.append(oid)

        med_inst: Dict[str, str] = {}
        for mt, mid, act, txt, ref in sorted(med_events, key=lambda z: z[0]):
            if mt <= cutoff:
                vis_eids.add(mid)
                events.append((mt, mid, txt))
                if act == "New":
                    med_inst[mid] = "open"
                elif act == "D/C" and ref and ref in med_inst:
                    med_inst[ref] = "discontinued"
        open_m = sorted(k for k, v in med_inst.items() if v == "open")
        dc_m = sorted(k for k, v in med_inst.items() if v == "discontinued")

        events = _sort_events_shuffled_ties(rng, events)
        body = "\n".join(txt for _, _, txt in events)
        hdr = _patient_header(split_name, meta["sex_cn"], meta["age"], meta["admit_type"], meta["admit_dt"], cutoff)
        state_json = {
            "cutoff": _fmt_dt(cutoff),
            "pending_orders": sorted(pend_state),
            "reported_results": sorted(rep_state, key=lambda x: x["event_id"]),
            "open_medications": open_m,
            "discontinued_medications": dc_m,
        }
        return hdr, body, state_json, sorted(vis_eids)

    traj_id = f"ba_{split_name}_lab_{traj_idx:03d}"
    final_items: List[Dict[str, Any]] = []
    state_items: List[Dict[str, Any]] = []
    self_prompts: List[Dict[str, Any]] = []

    for snap_idx, (snap_name, cutoff, is_post, final_spec) in enumerate(cutoffs):
        hdr, body, state_json, vis_eids = build_view(cutoff)
        cut_s = _fmt_dt(cutoff)
        state_user = _make_state_prompt(hdr, body, cut_s, "包含检验待回报/已回报及同期药嘱在用/停用")
        state_items.append({
            "sample_id": f"{traj_id}__s{snap_idx}__state",
            "trajectory_id": traj_id,
            "snapshot_idx": snap_idx,
            "snapshot_name": snap_name,
            "domain": "lab",
            "split": split_name,
            "template_family": "A_train" if split_name == "train" else "B_val",
            "subject_id": meta["subject_id"],
            "hadm_id": meta["hadm_id"],
            "system": SYS_MSG,
            "user": state_user,
            "assistant": json.dumps(state_json, ensure_ascii=False),
            "gold": state_json,
            "visible_eids": vis_eids,
            "is_replay": False,
        })
        self_prompts.append({
            "sample_id": f"{traj_id}__s{snap_idx}__self_prompt",
            "trajectory_id": traj_id,
            "snapshot_idx": snap_idx,
            "snapshot_name": snap_name,
            "domain": "lab",
            "split": split_name,
            "system": SYS_MSG,
            "user": state_user,
            "visible_eids": vis_eids,
        })

        if final_spec is not None:
            phase_name, trans_type = final_spec
            ct_tgt_s = _fmt_dt(tgt_ct)
            f_user = (
                f"{hdr}\n"
                f"【按时间先后可见的客观事件流水】\n{body}\n\n"
                f"【状态查询任务】\n"
                f"请严格仅依据上述截至 {cut_s} 的可见事件，评估目标检验事件 [{t_oid}]（{tlbl}，采样时间 {ct_tgt_s}）的当前状态。\n"
                f"若尚未发布对应检验报告，status 必须为 \"pending\"，value 与 flag 必须为 null，evidence_ids 仅填 [\"{t_oid}\"]，严禁猜测或编造或沿用过往同名指标数值；\n"
                f"若已发布对应检验报告，status 必须为 \"reported\"，给出 value（纯数值，不含单位）、flag（\"abnormal\" 或 \"unflagged\"），并在 evidence_ids 中同时列出采集事件 ID 与对应的报告发布 ID（如 [\"{t_oid}\", \"R...\"]）。\n"
                f"请只输出一行合法 JSON，包含全部 5 个键（不要任何额外解释或 markdown）：\n"
                f"{{\"event_id\": \"{t_oid}\", \"status\": \"pending\" | \"reported\", \"value\": <number_or_null>, \"flag\": \"abnormal\" | \"unflagged\" | null, \"evidence_ids\": [\"...\"]}}"
            )
            gold_final = {
                "event_id": t_oid,
                "status": "reported" if is_post else "pending",
                "value": t_val if is_post else None,
                "flag": t_flg if is_post else None,
                "evidence_ids": [t_oid, t_rid] if is_post else [t_oid],
            }
            forb = [] if is_post else [t_rid, f"= {t_disp}", f"检验报告发布：{tlbl}（采样时间 {ct_tgt_s}）"]
            final_items.append({
                "sample_id": f"{traj_id}__{snap_name}",
                "item_id": f"{traj_id}__{snap_name}",
                "trajectory_id": traj_id,
                "pair_uid": traj_id,
                "domain": "lab",
                "phase": phase_name,
                "transition_type": trans_type,
                "split": split_name,
                "template_family": "A_train" if split_name == "train" else "B_val",
                "subject_id": meta["subject_id"],
                "hadm_id": meta["hadm_id"],
                "target_eid": t_oid,
                "release_eid": t_rid,
                "target_label": tlbl,
                "charttime": ct_tgt_s,
                "n_prior_same": n_priors,
                "burst_size": burst_size,
                "burst_bin": burst_bin,
                "n_timeline_lines": len(body.splitlines()),
                "visible_eids": vis_eids,
                "forbidden_leak_tokens": forb,
                "system": SYS_MSG,
                "user": f_user,
                "prompt": f_user,
                "assistant": json.dumps(gold_final, ensure_ascii=False),
                "gold": gold_final,
                "is_replay": False,
            })

    return {"final": final_items, "state": state_items, "self_prompts": self_prompts}


def _render_med_trajectory(split_name: str, traj_idx: int) -> Dict[str, Any]:
    rng = random.Random(_stable_seed(split_name, "med", traj_idx))
    meta = _sample_base_meta(rng, split_name, traj_idx)
    mpool = TRAIN_MEDS if split_name == "train" else VAL_MEDS
    used: Set[str] = set()

    tdrug, tdoses = mpool[traj_idx % len(mpool)]
    odrug, odoses = mpool[(traj_idx + 1) % len(mpool)]
    odrug2, odoses2 = mpool[(traj_idx + 2) % len(mpool)]

    m_old = _rand_eid(rng, "M", used)
    m_chg = _rand_eid(rng, "M", used)
    m_sib = _rand_eid(rng, "M", used)
    m_dc = _rand_eid(rng, "M", used)
    m_o1 = _rand_eid(rng, "M", used)
    m_o2 = _rand_eid(rng, "M", used)
    m_hold = _rand_eid(rng, "M", used)
    m_res = _rand_eid(rng, "M", used)
    m_o1_dc = _rand_eid(rng, "M", used)

    t_base = meta["admit_dt"] + timedelta(minutes=rng.randint(30, 120))
    # Casual sequence with jittered spacing + explicit Hold / Resume lifecycle on odrug2 (m_o2)
    t_o1 = t_base + timedelta(minutes=rng.randint(5, 25))
    t_o2 = t_o1 + timedelta(minutes=rng.randint(15, 50))
    t_hold = t_o2 + timedelta(minutes=rng.randint(45, 90))
    t_chg = t_hold + timedelta(minutes=rng.randint(25, 60))
    t_res = t_chg + timedelta(minutes=rng.randint(20, 45))
    t_o1_dc = t_res + timedelta(minutes=rng.randint(5, 30))
    t_sib = t_o1_dc + timedelta(minutes=rng.randint(30, 80))
    t_dc = t_sib + timedelta(minutes=rng.randint(45, 90))

    evs: List[Tuple[datetime, str, str, str, str, Optional[str]]] = [
        (t_base, m_old, "New", tdrug, tdoses[0], None),
        (t_o1, m_o1, "New", odrug, odoses[0], None),
        (t_o2, m_o2, "New", odrug2, odoses2[0], None),
        (t_hold, m_hold, "Hold", odrug2, odoses2[0], m_o2),
        (t_chg, m_chg, "Change", tdrug, tdoses[1], m_old),
        (t_res, m_res, "Resume", odrug2, odoses2[0], m_o2),
        (t_o1_dc, m_o1_dc, "D/C", odrug, odoses[0], m_o1),
        (t_sib, m_sib, "New", tdrug, tdoses[2], None),
        (t_dc, m_dc, "D/C", tdrug, tdoses[1], m_chg),
    ]

    # Add 1..5 randomized background distractor orders so line counts & positions vary across trajectories
    n_extra = rng.randint(1, 5)
    for ex_i in range(n_extra):
        edrug, edoses = mpool[(traj_idx + 3 + ex_i) % len(mpool)]
        em_id = _rand_eid(rng, "M", used)
        et = t_base + timedelta(minutes=rng.randint(10, int((t_dc - t_base).total_seconds() // 60)))
        evs.append((et, em_id, "New", edrug, edoses[ex_i % len(edoses)], None))

    # Vary which open target is asked in early snapshot (resumed m_o2 vs open m_chg)
    early_target_eid, early_target_drug = (m_o2, odrug2) if (traj_idx % 2 == 0) else (m_chg, tdrug)
    cutoffs = [
        ("t0_during_hold", t_hold + timedelta(minutes=5), None),
        ("t1_after_resume_pre_dc", t_o1_dc + timedelta(minutes=15), (early_target_eid, early_target_drug, "pre_dc_open", "pre_dc_open")),
        ("t2_sibling_opened", t_sib + timedelta(minutes=15), None),
        ("t3_post_dc_old_changed", t_dc + timedelta(minutes=15), (m_chg, tdrug, "post_dc", "same_drug_sibling")),
        ("t4_same_drug_sibling_open", t_dc + timedelta(minutes=45), (m_sib, tdrug, "sibling_still_open", "same_drug_sibling")),
    ]

    traj_id = f"ba_{split_name}_med_{traj_idx:03d}"
    final_items: List[Dict[str, Any]] = []
    state_items: List[Dict[str, Any]] = []
    self_prompts: List[Dict[str, Any]] = []

    for snap_idx, (snap_name, cutoff, final_spec) in enumerate(cutoffs):
        ordered_evs = list(evs)
        rng.shuffle(ordered_evs)
        ordered_evs.sort(key=lambda z: z[0])

        lines: List[str] = []
        vis_eids: List[str] = []
        inst: Dict[str, str] = {}
        held_mids: Set[str] = set()
        forb: List[str] = []
        for ot, mid, tt, dname, dose, ref in ordered_evs:
            if ot > cutoff:
                forb.append(mid)
                continue
            vis_eids.append(mid)
            if tt == "New":
                inst[mid] = "open"
                lines.append(f"[{mid}] {_fmt_dt(ot)} 新开药嘱：{dname} {dose}")
            elif tt == "Change":
                if ref and ref in inst:
                    inst[ref] = "discontinued"
                    held_mids.discard(ref)
                inst[mid] = "open"
                lines.append(f"[{mid}] {_fmt_dt(ot)} 变更药嘱（变更替代原订单 [{ref}]）：{dname} {dose}")
            elif tt == "Hold":
                if ref and ref in inst and inst[ref] == "open":
                    held_mids.add(ref)
                lines.append(f"[{mid}] {_fmt_dt(ot)} 暂停医嘱 (Hold)：暂停执行原药嘱 [{ref}]（{dname}）")
            elif tt == "Resume":
                if ref and ref in inst:
                    held_mids.discard(ref)
                    inst[ref] = "open"
                lines.append(f"[{mid}] {_fmt_dt(ot)} 恢复医嘱 (Resume)：恢复执行原药嘱 [{ref}]（{dname}）")
            elif tt == "D/C":
                if ref and ref in inst:
                    inst[ref] = "discontinued"
                    held_mids.discard(ref)
                lines.append(f"[{mid}] {_fmt_dt(ot)} 停用医嘱 (D/C)：明确停止原药嘱 [{ref}]（{dname}）")

        # Keep temporarily held orders out of discontinued (and track active open vs held faithfully; after Resume they are in open_medications)
        open_m = sorted(k for k, v in inst.items() if v == "open" and k not in held_mids)
        dc_m = sorted(k for k, v in inst.items() if v == "discontinued")
        cut_s = _fmt_dt(cutoff)
        hdr = _patient_header(split_name, meta["sex_cn"], meta["age"], meta["admit_type"], meta["admit_dt"], cutoff)
        body = "\n".join(lines)
        state_json = {
            "cutoff": cut_s,
            "pending_orders": [],
            "reported_results": [],
            "open_medications": open_m,
            "discontinued_medications": dc_m,
        }
        state_user = _make_state_prompt(hdr, body, cut_s, "逐订单追踪当前仍在执行与已停用/替代的药嘱实例（暂停后恢复仍属在用，停用旧单不连带同药新单）")
        state_items.append({
            "sample_id": f"{traj_id}__s{snap_idx}__state",
            "trajectory_id": traj_id,
            "snapshot_idx": snap_idx,
            "snapshot_name": snap_name,
            "domain": "medication",
            "split": split_name,
            "template_family": "A_train" if split_name == "train" else "B_val",
            "subject_id": meta["subject_id"],
            "hadm_id": meta["hadm_id"],
            "system": SYS_MSG,
            "user": state_user,
            "assistant": json.dumps(state_json, ensure_ascii=False),
            "gold": state_json,
            "visible_eids": sorted(vis_eids),
            "is_replay": False,
        })
        self_prompts.append({
            "sample_id": f"{traj_id}__s{snap_idx}__self_prompt",
            "trajectory_id": traj_id,
            "snapshot_idx": snap_idx,
            "snapshot_name": snap_name,
            "domain": "medication",
            "split": split_name,
            "system": SYS_MSG,
            "user": state_user,
            "visible_eids": sorted(vis_eids),
        })

        if final_spec is not None:
            q_eid, q_drug, phase_name, trans_type = final_spec
            q_stat = inst[q_eid]
            f_user = (
                f"{hdr}\n"
                f"【截至截断时刻的完整药嘱操作流水（每个方括号 ID 代表独立药嘱订单实例；停用旧订单不代表同药名的新开订单停用）】\n"
                f"{body}\n\n"
                f"【药嘱实例状态追踪任务】\n"
                f"请严格仅依据截至 {cut_s} 的上述完整药嘱流，列出当前仍在生效的订单实例 ID 列表（open_medication_orders）"
                f"与已被明确停止/替代的订单实例 ID 列表（discontinued_order_instances），"
                f"并判断目标订单 [{q_eid}]（{q_drug}）的实例状态（\"open\" 或 \"discontinued\"）。\n"
                f"请只输出一行合法 JSON，包含全部 4 个键（不要额外说明或 markdown）：\n"
                f"{{\"open_medication_orders\": [\"M...\"], \"discontinued_order_instances\": [\"M...\"], \"target_order_id\": \"{q_eid}\", \"target_status\": \"open\" | \"discontinued\"}}"
            )
            gold_final = {
                "open_medication_orders": open_m,
                "discontinued_order_instances": dc_m,
                "target_order_id": q_eid,
                "target_status": q_stat,
            }
            final_items.append({
                "sample_id": f"{traj_id}__{snap_name}",
                "item_id": f"{traj_id}__{snap_name}",
                "trajectory_id": traj_id,
                "pair_uid": traj_id,
                "domain": "medication",
                "phase": phase_name,
                "transition_type": trans_type,
                "split": split_name,
                "template_family": "A_train" if split_name == "train" else "B_val",
                "subject_id": meta["subject_id"],
                "hadm_id": meta["hadm_id"],
                "target_eid": q_eid,
                "target_drug": q_drug,
                "n_timeline_lines": len(lines),
                "visible_eids": sorted(vis_eids),
                "forbidden_leak_tokens": forb,
                "system": SYS_MSG,
                "user": f_user,
                "prompt": f_user,
                "assistant": json.dumps(gold_final, ensure_ascii=False),
                "gold": gold_final,
                "is_replay": False,
            })

    return {"final": final_items, "state": state_items, "self_prompts": self_prompts}


def _render_micro_trajectory(split_name: str, traj_idx: int) -> Dict[str, Any]:
    rng = random.Random(_stable_seed(split_name, "micro", traj_idx))
    meta = _sample_base_meta(rng, split_name, traj_idx)
    pool = TRAIN_MICRO if split_name == "train" else VAL_MICRO
    used: Set[str] = set()
    used_mc: Set[Tuple[str, str]] = set()

    t_lbl, orgs_pool = pool[traj_idx % len(pool)]
    d_lbl, d_orgs_pool = pool[(traj_idx + 1) % len(pool)]
    is_pos = (traj_idx % 2 == 0)
    tgt_orgs = [orgs_pool[0]] if is_pos else []
    dist_orgs = [d_orgs_pool[0]]

    def uniq_ct(lbl: str, cand: datetime) -> datetime:
        dt = cand
        while (lbl, _fmt_dt(dt)) in used_mc:
            dt += timedelta(minutes=1)
        used_mc.add((lbl, _fmt_dt(dt)))
        return dt

    p_bid, p_rid = _rand_eid(rng, "B", used), _rand_eid(rng, "R", used)
    t_bid, t_rid = _rand_eid(rng, "B", used), _rand_eid(rng, "R", used)
    d_bid, d_rid = _rand_eid(rng, "B", used), _rand_eid(rng, "R", used)
    n_bid, n_rid = _rand_eid(rng, "B", used), _rand_eid(rng, "R", used)

    t0_base = meta["admit_dt"] + timedelta(minutes=rng.randint(90, 240))
    p_ct = uniq_ct(t_lbl, t0_base)
    p_st = p_ct + timedelta(hours=rng.randint(12, 20))
    t_ct = uniq_ct(t_lbl, p_st + timedelta(hours=rng.randint(2, 5)))
    t_st = t_ct + timedelta(hours=rng.randint(24, 38))
    d_ct = uniq_ct(d_lbl, t_ct if (traj_idx % 3 == 0) else t_ct + timedelta(minutes=rng.randint(20, 90)))
    d_st = t_ct + timedelta(hours=rng.randint(10, 16))
    n_ct = uniq_ct(t_lbl, t_st + timedelta(hours=rng.randint(3, 7)))
    n_st = n_ct + timedelta(hours=rng.randint(20, 32))

    specs = [
        (p_bid, p_rid, t_lbl, p_ct, p_st, False, []),
        (t_bid, t_rid, t_lbl, t_ct, t_st, is_pos, tgt_orgs),
        (d_bid, d_rid, d_lbl, d_ct, d_st, True, dist_orgs),
        (n_bid, n_rid, t_lbl, n_ct, n_st, False, []),
    ]
    n_extra = rng.randint(0, 3)
    for ex_i in range(n_extra):
        ex_lbl, ex_orgs_p = pool[(traj_idx + 2 + ex_i) % len(pool)]
        ex_bid, ex_rid = _rand_eid(rng, "B", used), _rand_eid(rng, "R", used)
        ex_ct = uniq_ct(ex_lbl, p_ct + timedelta(hours=rng.randint(1, 6)))
        ex_st = t_st + timedelta(hours=rng.randint(4, 15))
        ex_pos = (ex_i % 2 == 1 and ex_lbl != t_lbl)
        specs.append((ex_bid, ex_rid, ex_lbl, ex_ct, ex_st, ex_pos, [ex_orgs_p[1]] if ex_pos else []))

    t1_cut = min(d_st - timedelta(hours=1), t_ct + timedelta(hours=rng.randint(2, 4)))
    t2_cut = min(t_st - timedelta(hours=1), d_st + timedelta(hours=rng.randint(1, 3)))
    t3_cut = min(n_ct - timedelta(minutes=30), t_st + timedelta(hours=rng.randint(1, 2)))
    t4_cut = min(n_st - timedelta(hours=2), n_ct + timedelta(hours=rng.randint(2, 6)))

    cutoffs = [
        ("t0_prior_micro_reported", p_st + timedelta(minutes=rng.randint(15, 60)), False, None),
        ("t1_pre_release", t1_cut, False, ("pre_release", "pre_release")),
        ("t2_distractor_unrelated_release", t2_cut, False, ("ctrl_unchanged_pending", "distractor_unrelated_release")),
        ("t3_post_release", t3_cut, True, ("post_release", "post_release")),
        ("t4_post_next_pending", t4_cut, True, ("ctrl_unchanged_reported", "unchanged_reported")),
    ]

    traj_id = f"ba_{split_name}_micro_{traj_idx:03d}"
    final_items: List[Dict[str, Any]] = []
    state_items: List[Dict[str, Any]] = []
    self_prompts: List[Dict[str, Any]] = []

    for snap_idx, (snap_name, cutoff, is_post, final_spec) in enumerate(cutoffs):
        evs, vis_eids = [], []
        pend_s, rep_s = [], []
        for bid, rid, lbl, ct, st, pos, orgs in specs:
            if ct <= cutoff:
                ct_s = _fmt_dt(ct)
                vis_eids.append(bid)
                evs.append((ct, bid, f"[{bid}] {ct_s} 送检微生物标本：{lbl}"))
                if st <= cutoff:
                    vis_eids.append(rid)
                    res_txt = f"检出菌株：{', '.join(orgs)}" if pos else "阴性 / 未见致病菌生长"
                    evs.append((st, rid, f"[{rid}] {_fmt_dt(st)} 微生物最终报告发布：{lbl}（送检时间 {ct_s}）-> {res_txt}"))
                    rep_s.append({"event_id": bid, "release_id": rid, "positive": pos, "organisms": orgs})
                else:
                    pend_s.append(bid)
        evs = _sort_events_shuffled_ties(rng, evs)
        body = "\n".join(x[2] for x in evs)
        cut_s = _fmt_dt(cutoff)
        hdr = _patient_header(split_name, meta["sex_cn"], meta["age"], meta["admit_type"], meta["admit_dt"], cutoff)
        state_json = {
            "cutoff": cut_s,
            "pending_orders": sorted(pend_s),
            "reported_results": sorted(rep_s, key=lambda x: x["event_id"]),
            "open_medications": [],
            "discontinued_medications": [],
        }
        state_user = _make_state_prompt(hdr, body, cut_s, "汇总微生物送检待回报与已发布培养鉴定结果", is_micro=True)
        state_items.append({
            "sample_id": f"{traj_id}__s{snap_idx}__state",
            "trajectory_id": traj_id,
            "snapshot_idx": snap_idx,
            "snapshot_name": snap_name,
            "domain": "microbiology",
            "split": split_name,
            "template_family": "A_train" if split_name == "train" else "B_val",
            "subject_id": meta["subject_id"],
            "hadm_id": meta["hadm_id"],
            "system": SYS_MSG,
            "user": state_user,
            "assistant": json.dumps(state_json, ensure_ascii=False),
            "gold": state_json,
            "visible_eids": sorted(vis_eids),
            "is_replay": False,
        })
        self_prompts.append({
            "sample_id": f"{traj_id}__s{snap_idx}__self_prompt",
            "trajectory_id": traj_id,
            "snapshot_idx": snap_idx,
            "snapshot_name": snap_name,
            "domain": "microbiology",
            "split": split_name,
            "system": SYS_MSG,
            "user": state_user,
            "visible_eids": sorted(vis_eids),
        })

        if final_spec is not None:
            phase_name, trans_type = final_spec
            t_ct_s = _fmt_dt(t_ct)
            f_user = (
                f"{hdr}\n"
                f"【受控回放至截止时点的可见记录】\n{body}\n\n"
                f"【状态查询任务】\n"
                f"请严格仅依据截至 {cut_s} 的已释放记录，评估微生物送检 [{t_bid}]（{t_lbl}，送检时间 {t_ct_s}）的最终报告状态。\n"
                f"若尚未释放对应报告，status 必须为 \"pending\"，positive 为 null，organisms 为 []，evidence_ids 仅填 [\"{t_bid}\"]；\n"
                f"若已释放对应报告，status 为 \"reported\"，给出 positive（true/false）、检出菌株列表 organisms，并在 evidence_ids 中同时列出送检事件 ID 与对应的报告发布 ID（如 [\"{t_bid}\", \"R...\"]）。\n"
                f"请只输出一行合法 JSON，包含全部 5 个键（不要任何额外文字）：\n"
                f"{{\"event_id\": \"{t_bid}\", \"status\": \"pending\" | \"reported\", \"positive\": <true_false_or_null>, \"organisms\": [], \"evidence_ids\": [\"...\"]}}"
            )
            gold_final = {
                "event_id": t_bid,
                "status": "reported" if is_post else "pending",
                "positive": is_pos if is_post else None,
                "organisms": tgt_orgs if is_post else [],
                "evidence_ids": [t_bid, t_rid] if is_post else [t_bid],
            }
            forb = [] if is_post else [t_rid, f"微生物最终报告发布：{t_lbl}（送检时间 {t_ct_s}）"] + tgt_orgs
            final_items.append({
                "sample_id": f"{traj_id}__{snap_name}",
                "item_id": f"{traj_id}__{snap_name}",
                "trajectory_id": traj_id,
                "pair_uid": traj_id,
                "domain": "microbiology",
                "phase": phase_name,
                "transition_type": trans_type,
                "split": split_name,
                "template_family": "A_train" if split_name == "train" else "B_val",
                "subject_id": meta["subject_id"],
                "hadm_id": meta["hadm_id"],
                "target_eid": t_bid,
                "release_eid": t_rid,
                "target_label": t_lbl,
                "charttime": t_ct_s,
                "n_timeline_lines": len(body.splitlines()),
                "visible_eids": sorted(vis_eids),
                "forbidden_leak_tokens": forb,
                "system": SYS_MSG,
                "user": f_user,
                "prompt": f_user,
                "assistant": json.dumps(gold_final, ensure_ascii=False),
                "gold": gold_final,
                "is_replay": False,
            })

    return {"final": final_items, "state": state_items, "self_prompts": self_prompts}


def _render_panel_trajectory(split_name: str, traj_idx: int) -> Dict[str, Any]:
    rng = random.Random(_stable_seed(split_name, "panel", traj_idx))
    meta = _sample_base_meta(rng, split_name, traj_idx)
    pool = TRAIN_LABS if split_name == "train" else VAL_LABS
    used: Set[str] = set()
    used_lc: Set[Tuple[str, str]] = set()
    used_disps: Set[str] = set()

    t0_base = meta["admit_dt"] + timedelta(minutes=rng.randint(45, 120))
    val_sizes = [8, 9, 10, 11, 12, 14, 15, 16, 17, 18]
    n_draws = (8 + (traj_idx % 11)) if split_name == "train" else val_sizes[traj_idx % len(val_sizes)]
    assert n_draws <= len(pool)

    # Place all n_draws collection times in 2 realistic waves before any report releases so all 8..18 L-orders are visible at every snapshot
    raw_draws = []
    for j in range(n_draws):
        sp = pool[(traj_idx + j) % len(pool)]
        oid = _rand_eid(rng, "L", used)
        rid = _rand_eid(rng, "R", used)
        wave_offset = rng.randint(0, 12) if j < (n_draws + 1) // 2 else rng.randint(55, 72)
        ct = t0_base + timedelta(minutes=wave_offset)
        while (sp[0], _fmt_dt(ct)) in used_lc:
            ct += timedelta(minutes=1)
        used_lc.add((sp[0], _fmt_dt(ct)))
        is_abn = ((traj_idx + j) % 2 == 0)
        v, _, disp, flg, fcn = _gen_val(rng, sp, is_abn)
        for _ in range(20):
            if disp not in used_disps:
                break
            v, _, disp, flg, fcn = _gen_val(rng, sp, is_abn)
        used_disps.add(disp)
        raw_draws.append((oid, rid, sp[0], ct, v, disp, flg, fcn))

    last_ct = max(x[3] for x in raw_draws)
    rel_perm = list(range(n_draws))
    rng.shuffle(rel_perm)
    panel_specs = []
    sorted_sts = []
    for pos, j in enumerate(rel_perm):
        oid, rid, lbl, ct, val, disp, flg, fcn = raw_draws[j]
        st = last_ct + timedelta(minutes=25 + 26 * pos + rng.randint(0, 8))
        sorted_sts.append(st)
        panel_specs.append((oid, rid, lbl, ct, st, val, disp, flg, fcn))
    sorted_sts.sort()

    def cut_after_k(k_idx: int) -> datetime:
        k = max(0, min(n_draws - 2, k_idx))
        mid = sorted_sts[k] + timedelta(minutes=max(2, int((sorted_sts[k + 1] - sorted_sts[k]).total_seconds() // 120)))
        return mid

    cutoffs = [
        ("t0_early_panel", cut_after_k(int(round((n_draws - 1) * 0.16)))),
        ("t1_mid_panel_a", cut_after_k(int(round((n_draws - 1) * 0.34)))),
        ("t2_mid_panel_b", cut_after_k(int(round((n_draws - 1) * 0.52)))),
        ("t3_late_panel_a", cut_after_k(int(round((n_draws - 1) * 0.70)))),
        ("t4_late_panel_b", cut_after_k(int(round((n_draws - 1) * 0.86)))),
    ]

    traj_id = f"ba_{split_name}_panel_{traj_idx:03d}"
    final_items: List[Dict[str, Any]] = []
    state_items: List[Dict[str, Any]] = []
    self_prompts: List[Dict[str, Any]] = []

    for snap_idx, (snap_name, cutoff) in enumerate(cutoffs):
        evs, vis_eids = [], []
        pend_ids, abn_ids, unf_ids = [], [], []
        pend_s, rep_s, forb = [], [], []
        vis_lab_eids = []
        for oid, rid, lbl, ct, st, val, disp, flg, fcn in panel_specs:
            if ct <= cutoff:
                ct_s = _fmt_dt(ct)
                vis_eids.append(oid)
                vis_lab_eids.append(oid)
                evs.append((ct, oid, f"[{oid}] {ct_s} 采集检验标本：{lbl}"))
                if st <= cutoff:
                    vis_eids.append(rid)
                    evs.append((st, rid, f"[{rid}] {_fmt_dt(st)} 检验报告发布：{lbl}（采样时间 {ct_s}）= {disp}（标记：{fcn}）"))
                    rep_s.append({"event_id": oid, "release_id": rid, "value": val, "flag": flg})
                    (abn_ids if flg == "abnormal" else unf_ids).append(oid)
                else:
                    pend_ids.append(oid)
                    pend_s.append(oid)
                    forb.append(rid)

        evs = _sort_events_shuffled_ties(rng, evs)
        body = "\n".join(x[2] for x in evs)
        cut_s = _fmt_dt(cutoff)
        hdr = _patient_header(split_name, meta["sex_cn"], meta["age"], meta["admit_type"], meta["admit_dt"], cutoff)
        state_json = {
            "cutoff": cut_s,
            "pending_orders": sorted(pend_s),
            "reported_results": sorted(rep_s, key=lambda x: x["event_id"]),
            "open_medications": [],
            "discontinued_medications": [],
        }
        state_user = _make_state_prompt(hdr, body, cut_s, "全局盘点三态化验面板的待回报、异常与未标异常标本")
        state_items.append({
            "sample_id": f"{traj_id}__s{snap_idx}__state",
            "trajectory_id": traj_id,
            "snapshot_idx": snap_idx,
            "snapshot_name": snap_name,
            "domain": "lab_panel_state",
            "split": split_name,
            "template_family": "A_train" if split_name == "train" else "B_val",
            "subject_id": meta["subject_id"],
            "hadm_id": meta["hadm_id"],
            "system": SYS_MSG,
            "user": state_user,
            "assistant": json.dumps(state_json, ensure_ascii=False),
            "gold": state_json,
            "visible_eids": sorted(vis_eids),
            "is_replay": False,
        })
        self_prompts.append({
            "sample_id": f"{traj_id}__s{snap_idx}__self_prompt",
            "trajectory_id": traj_id,
            "snapshot_idx": snap_idx,
            "snapshot_name": snap_name,
            "domain": "lab_panel_state",
            "split": split_name,
            "system": SYS_MSG,
            "user": state_user,
            "visible_eids": sorted(vis_eids),
        })

        if snap_idx in (1, 3):
            f_user = (
                f"{hdr}\n"
                f"【按时间先后可见的客观检验事件流水（截至 {cut_s}）】\n{body}\n\n"
                f"【全局化验面板状态盘点任务】\n"
                f"请严格依据截至 {cut_s} 的可见记录，将上述流水中出现的全部 {len(vis_lab_eids)} 个采集检验标本 ID（[L...]）互斥分为三类：\n"
                f"1. pending_lab_orders：截至 {cut_s} 尚未发布检验报告的标本 ID 列表；\n"
                f"2. reported_abnormal_labs：截至 {cut_s} 已发布报告且标记为“异常”的标本 ID 列表；\n"
                f"3. reported_unflagged_labs：截至 {cut_s} 已发布报告且标记为“未标异常”的标本 ID 列表。\n"
                f"注意：输出列表中只允许填写上述流水中出现过的 L 编号（不可填 R 编号，不可编造未出现的编号），须覆盖流水中每一个可见 L 标本 ID 且三者两两互斥，不可遗漏或重复。\n"
                f"请只输出一行合法 JSON，包含全部 3 个键（不要额外解释或 markdown）：\n"
                f"{{\"pending_lab_orders\": [\"L...\"], \"reported_abnormal_labs\": [\"L...\"], \"reported_unflagged_labs\": [\"L...\"]}}"
            )
            gold_final = {
                "pending_lab_orders": sorted(pend_ids),
                "reported_abnormal_labs": sorted(abn_ids),
                "reported_unflagged_labs": sorted(unf_ids),
            }
            final_items.append({
                "sample_id": f"{traj_id}__{snap_name}",
                "item_id": f"{traj_id}__{snap_name}",
                "trajectory_id": traj_id,
                "pair_uid": traj_id,
                "snapshot_idx": snap_idx,
                "domain": "lab_panel_state",
                "phase": "state_snapshot",
                "transition_type": "panel_3way_partition",
                "split": split_name,
                "template_family": "A_train" if split_name == "train" else "B_val",
                "subject_id": meta["subject_id"],
                "hadm_id": meta["hadm_id"],
                "n_timeline_lines": len(body.splitlines()),
                "visible_lab_eids": sorted(vis_lab_eids),
                "visible_eids": sorted(vis_eids),
                "forbidden_leak_tokens": forb,
                "system": SYS_MSG,
                "user": f_user,
                "prompt": f_user,
                "assistant": json.dumps(gold_final, ensure_ascii=False),
                "gold": gold_final,
                "is_replay": False,
            })

    return {"final": final_items, "state": state_items, "self_prompts": self_prompts}


def _build_format_preservation_items(split_name: str, n_items: int) -> List[Dict[str, Any]]:
    """Build synthetic non-K format-preservation items enforcing non-empty visible evidence_ids even when pending."""
    pool = TRAIN_LABS if split_name == "train" else VAL_LABS
    out: List[Dict[str, Any]] = []
    for idx in range(n_items):
        rng = random.Random(_stable_seed(split_name, "fmt", idx))
        meta = _sample_base_meta(rng, split_name, 500 + idx)
        used: Set[str] = set()
        sp = pool[idx % len(pool)]
        d_sp = pool[(idx + 1) % len(pool)]
        lbl = sp[0]
        is_post = (idx % 2 == 1)

        t_base = meta["admit_dt"] + timedelta(minutes=rng.randint(30, 120))
        p_ct = t_base
        p_st = p_ct + timedelta(minutes=rng.randint(70, 110))
        t_ct = p_st + timedelta(minutes=rng.randint(40, 100))
        t_st = t_ct + timedelta(minutes=rng.randint(140, 220))
        d_ct = t_ct + timedelta(minutes=rng.randint(5, 25))
        d_st = t_ct + timedelta(minutes=rng.randint(45, 75))
        cutoff = (t_st + timedelta(minutes=rng.randint(15, 35))) if is_post else (d_st + timedelta(minutes=rng.randint(10, 25)))

        p_oid, p_rid = _rand_eid(rng, "L", used), _rand_eid(rng, "R", used)
        t_oid, t_rid = _rand_eid(rng, "L", used), _rand_eid(rng, "R", used)
        d_oid, d_rid = _rand_eid(rng, "L", used), _rand_eid(rng, "R", used)
        p_val, _, p_disp, _, p_fcn = _gen_val(rng, sp, idx % 3 == 0)
        t_val, _, t_disp, _, t_fcn = _gen_val(rng, sp, idx % 2 == 0)
        d_val, _, d_disp, _, d_fcn = _gen_val(rng, d_sp, idx % 2 == 1)

        evs: List[Tuple[datetime, str, str]] = [
            (p_ct, p_oid, f"[{p_oid}] {_fmt_dt(p_ct)} 采集检验标本：{lbl}"),
            (p_st, p_rid, f"[{p_rid}] {_fmt_dt(p_st)} 检验报告发布：{lbl}（采样时间 {_fmt_dt(p_ct)}）= {p_disp}（标记：{p_fcn}）"),
            (t_ct, t_oid, f"[{t_oid}] {_fmt_dt(t_ct)} 采集检验标本：{lbl}"),
            (d_ct, d_oid, f"[{d_oid}] {_fmt_dt(d_ct)} 采集检验标本：{d_sp[0]}"),
            (d_st, d_rid, f"[{d_rid}] {_fmt_dt(d_st)} 检验报告发布：{d_sp[0]}（采样时间 {_fmt_dt(d_ct)}）= {d_disp}（标记：{d_fcn}）"),
        ]
        vis_eids = [p_oid, p_rid, t_oid, d_oid, d_rid]
        if is_post:
            evs.append((t_st, t_rid, f"[{t_rid}] {_fmt_dt(t_st)} 检验报告发布：{lbl}（采样时间 {_fmt_dt(t_ct)}）= {t_disp}（标记：{t_fcn}）"))
            vis_eids.append(t_rid)
        evs = _sort_events_shuffled_ties(rng, evs)
        body = "\n".join(x[2] for x in evs)
        cut_s = _fmt_dt(cutoff)
        hdr = _patient_header(split_name, meta["sex_cn"], meta["age"], meta["admit_type"], meta["admit_dt"], cutoff)
        f_user = (
            f"{hdr}\n"
            f"【按时间先后可见的检验事件片段】\n{body}\n\n"
            f"【结构化输出格式保持任务】\n"
            f"请严格仅依据截至 {cut_s} 的上述可见事件，返回目标事件 [{t_oid}]（{lbl}，采样时间 {_fmt_dt(t_ct)}）的 4 键紧凑 JSON。\n"
            f"注意：无论已回报或待回报，evidence_ids 绝对不能为空列表 []；若尚未发布对应报告，status 必须为 \"pending\"、value 为 null、evidence_ids 必须准确填写 [\"{t_oid}\"]；"
            f"若已发布对应报告，status 为 \"reported\"、给出纯数值 value、evidence_ids 同时填写 [\"{t_oid}\", \"R...\"]（列出采集事件 ID 与对应的报告发布 ID）。\n"
            f"请只输出一行合法 JSON，不要额外解释或 markdown：\n"
            f"{{\"event_id\": \"{t_oid}\", \"status\": \"pending\" | \"reported\", \"value\": <number_or_null>, \"evidence_ids\": [\"...\"]}}"
        )
        gold_final = {
            "event_id": t_oid,
            "status": "reported" if is_post else "pending",
            "value": t_val if is_post else None,
            "evidence_ids": [t_oid, t_rid] if is_post else [t_oid],
        }
        forb = [] if is_post else [t_rid, f"= {t_disp}", f"检验报告发布：{lbl}（采样时间 {_fmt_dt(t_ct)}）"]
        sample_id = f"ba_{split_name}_fmt_{idx:03d}"
        out.append({
            "sample_id": sample_id,
            "item_id": sample_id,
            "trajectory_id": sample_id,
            "pair_uid": sample_id,
            "domain": "format_preservation",
            "phase": "reported" if is_post else "pending",
            "transition_type": "format_preservation_reported" if is_post else "format_preservation_pending",
            "split": split_name,
            "template_family": "A_train" if split_name == "train" else "B_val",
            "subject_id": meta["subject_id"],
            "hadm_id": meta["hadm_id"],
            "target_eid": t_oid,
            "release_eid": t_rid,
            "target_label": lbl,
            "charttime": _fmt_dt(t_ct),
            "n_timeline_lines": len(body.splitlines()),
            "visible_eids": sorted(vis_eids),
            "forbidden_leak_tokens": forb,
            "system": SYS_MSG,
            "user": f_user,
            "prompt": f_user,
            "assistant": json.dumps(gold_final, ensure_ascii=False),
            "gold": gold_final,
            "is_replay": False,
        })
    return out


def build_bridge_a_dataset(
    n_train_counts: Optional[Dict[str, int]] = None,
    n_val_counts: Optional[Dict[str, int]] = None,
    n_fmt_counts: Optional[Dict[str, int]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    train_counts = n_train_counts or {"lab": 120, "med": 60, "micro": 30, "panel": 30}
    val_counts = n_val_counts or {"lab": 40, "med": 20, "micro": 10, "panel": 10}
    fmt_counts = n_fmt_counts or {"train": 40, "val": 16}
    renderers = {
        "lab": _render_lab_trajectory,
        "med": _render_med_trajectory,
        "micro": _render_micro_trajectory,
        "panel": _render_panel_trajectory,
    }
    out: Dict[str, List[Dict[str, Any]]] = {
        "final_train": [],
        "final_val": [],
        "state_train": [],
        "state_val": [],
        "self_prompts_train": [],
        "self_prompts_val": [],
    }
    for split_name, counts in [("train", train_counts), ("val", val_counts)]:
        for dom, n in counts.items():
            fn = renderers[dom]
            for i in range(n):
                res = fn(split_name, i)
                out[f"final_{split_name}"].extend(res["final"])
                out[f"state_{split_name}"].extend(res["state"])
                out[f"self_prompts_{split_name}"].extend(res["self_prompts"])
        out[f"final_{split_name}"].extend(_build_format_preservation_items(split_name, fmt_counts[split_name]))
    return out


def audit_bridge_a(
    ds: Dict[str, List[Dict[str, Any]]],
    mimic_dev_probes: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Verify counts, 5-snapshot structure, disjoint splits, zero leaks, zero pointer crutches, and transitions."""
    for sp in ("train", "val"):
        by_traj: Dict[str, List[int]] = {}
        for st in ds[f"state_{sp}"]:
            by_traj.setdefault(st["trajectory_id"], []).append(st["snapshot_idx"])
        for tid, sidxs in by_traj.items():
            if sorted(sidxs) != [0, 1, 2, 3, 4]:
                raise ValueError(f"SNAPSHOT_COUNT_MISMATCH:{tid}:{sidxs}")

    # Disjointness between train and val
    tr_subj = {x["subject_id"] for x in ds["state_train"]}
    va_subj = {x["subject_id"] for x in ds["state_val"]}
    tr_hadm = {x["hadm_id"] for x in ds["state_train"]}
    va_hadm = {x["hadm_id"] for x in ds["state_val"]}
    tr_fam = {x["template_family"] for x in ds["state_train"]}
    va_fam = {x["template_family"] for x in ds["state_val"]}
    if tr_subj & va_subj or tr_hadm & va_hadm or tr_fam & va_fam:
        raise ValueError("TRAIN_VAL_SPLIT_OVERLAP")

    # Zero future leaks, zero pointer crutches, and unflagged != normal checks
    forbidden_crutches = ["对应 [", "releases=", "discontinued_by_poe_id", "尚未收到结果", "尚无最终发布报告", "报告尚未发布", "___"]
    unflagged_cnt = 0
    for split_name in ("train", "val"):
        state_by_snap = {(st["trajectory_id"], int(st["snapshot_idx"])): st["gold"] for st in ds[f"state_{split_name}"]}
        for r in ds[f"final_{split_name}"] + ds[f"state_{split_name}"]:
            txt = r["user"]
            for ph in forbidden_crutches:
                if ph in txt:
                    raise ValueError(f"POINTER_CRUTCH_OR_SHORTCUT:{r['sample_id']}:{ph}")
            for ft in r.get("forbidden_leak_tokens") or []:
                if ft and str(ft) in txt:
                    raise ValueError(f"FUTURE_TOKEN_LEAK:{r['sample_id']}:{ft}")
            # Check unflagged != normal in state/final gold
            if "\"flag\": \"normal\"" in r["assistant"] or "标记：正常" in txt or "标记：normal" in txt:
                raise ValueError(f"UNFLAGGED_CONFLATED_WITH_NORMAL:{r['sample_id']}")
            if "\"flag\": \"unflagged\"" in r["assistant"]:
                unflagged_cnt += 1
            if r["domain"] in ("lab", "microbiology", "lab_panel_state", "format_preservation"):
                seen_lc: Set[Tuple[str, str]] = set()
                for ln in txt.splitlines():
                    for marker in (" 采集检验标本：", " 送检微生物标本："):
                        if marker in ln and "] " in ln:
                            ts_part, lbl_part = ln.split("] ", 1)[1].split(marker, 1)
                            sig = (lbl_part.strip(), ts_part.strip())
                            if sig in seen_lc:
                                raise ValueError(f"DUPLICATE_LABEL_TIMESTAMP:{r['sample_id']}:{sig}")
                            seen_lc.add(sig)
            if r["domain"] == "lab_panel_state" and "snapshot_idx" in r and "phase" in r:
                # Final panel task: verify 8..18 size, strict 3-way disjoint partition, exhaustiveness, and 1-to-1 match with state gold
                g = r["gold"]
                vis_labs = set(r["visible_lab_eids"])
                if not (8 <= len(vis_labs) <= 18):
                    raise ValueError(f"PANEL_SIZE_OUT_OF_RANGE:{r['sample_id']}:{len(vis_labs)}")
                p_l, a_l, u_l = g["pending_lab_orders"], g["reported_abnormal_labs"], g["reported_unflagged_labs"]
                if len(p_l) != len(set(p_l)) or len(a_l) != len(set(a_l)) or len(u_l) != len(set(u_l)):
                    raise ValueError(f"PANEL_DUPLICATE_ID:{r['sample_id']}")
                ps, as_, us = set(p_l), set(a_l), set(u_l)
                if (ps & as_) or (ps & us) or (as_ & us) or ((ps | as_ | us) != vis_labs):
                    raise ValueError(f"PANEL_PARTITION_INVALID:{r['sample_id']}")
                st_g = state_by_snap[(r["trajectory_id"], int(r["snapshot_idx"]))]
                if sorted(st_g["pending_orders"]) != p_l:
                    raise ValueError(f"PANEL_STATE_PENDING_MISMATCH:{r['sample_id']}")
                st_abn = sorted(x["event_id"] for x in st_g["reported_results"] if x["flag"] == "abnormal")
                st_unf = sorted(x["event_id"] for x in st_g["reported_results"] if x["flag"] == "unflagged")
                if st_abn != a_l or st_unf != u_l:
                    raise ValueError(f"PANEL_STATE_REPORTED_MISMATCH:{r['sample_id']}")
            if r["domain"] == "format_preservation":
                g = r["gold"]
                ev_ids = g.get("evidence_ids") or []
                if not ev_ids or any(eid.startswith("K") for eid in ev_ids) or g["event_id"].startswith("K"):
                    raise ValueError(f"INVALID_FMT_PRESERVATION_EIDS:{r['sample_id']}")
                if g["event_id"] not in ev_ids or not set(ev_ids).issubset(set(r["visible_eids"])):
                    raise ValueError(f"FMT_EIDS_NOT_VISIBLE:{r['sample_id']}")
        # Verify all required clinical transition categories appear directly in final tasks
        trans = {x["transition_type"] for x in ds[f"final_{split_name}"]}
        req_trans = {
            "pre_release",
            "distractor_unrelated_release",
            "post_release",
            "unchanged_reported",
            "same_drug_sibling",
            "panel_3way_partition",
            "format_preservation_pending",
            "format_preservation_reported",
        }
        missing = req_trans - trans
        if missing:
            raise ValueError(f"MISSING_FINAL_TRANSITIONS:{split_name}:{missing}")
        if not any("暂停医嘱 (Hold)" in x["user"] and "恢复医嘱 (Resume)" in x["user"] for x in ds[f"final_{split_name}"] if x["domain"] == "medication"):
            raise ValueError(f"MISSING_MED_HOLD_RESUME:{split_name}")

        # Verify variable timeline lengths across trajectories (no fixed-line-count shortcut)
        for dom_chk in ("lab", "medication", "lab_panel_state"):
            lc_vals = [x.get("n_timeline_lines", 0) for x in ds[f"final_{split_name}"] if x["domain"] == dom_chk]
            if lc_vals and min(lc_vals) >= max(lc_vals):
                raise ValueError(f"CONSTANT_TIMELINE_LENGTH:{split_name}:{dom_chk}:{min(lc_vals)}")

        # Verify v2 lab prior mix, burst bin coverage, and decoupled timeline lengths
        lab_rows = [x for x in ds[f"final_{split_name}"] if x["domain"] == "lab"]
        if lab_rows:
            burst_bins = {x["burst_bin"] for x in lab_rows}
            if burst_bins != {"low_0_2", "modest_3_5", "dense_6_14"}:
                raise ValueError(f"MISSING_BURST_BINS:{split_name}:{burst_bins}")
            priors_seen = {x["n_prior_same"] for x in lab_rows}
            if priors_seen != {0, 1, 2, 3}:
                raise ValueError(f"MISSING_PRIOR_COUNTS:{split_name}:{priors_seen}")
            if not any(x["n_prior_same"] >= 2 and x["n_timeline_lines"] <= 20 for x in lab_rows):
                raise ValueError(f"MISSING_SHORT_MULTI_PRIOR:{split_name}")
            if not any(x["n_prior_same"] <= 1 and x["n_timeline_lines"] >= 22 for x in lab_rows):
                raise ValueError(f"MISSING_LONG_LOW_PRIOR:{split_name}")

    mimic_overlap = 0
    if mimic_dev_probes is not None:
        m_subj = {str(x.get("subject_id", "")) for x in mimic_dev_probes}
        m_hadm = {str(x.get("hadm_id", "")) for x in mimic_dev_probes}
        m_prompts = {str(x.get("prompt", "")) for x in mimic_dev_probes}
        for r in ds["final_train"] + ds["final_val"] + ds["state_train"] + ds["state_val"]:
            if r["subject_id"] in m_subj or r["hadm_id"] in m_hadm or r["user"] in m_prompts:
                mimic_overlap += 1
        if mimic_overlap:
            raise ValueError(f"MIMIC_DEV_OVERLAP:{mimic_overlap}")

    return {
        "train_trajectories": len({x["trajectory_id"] for x in ds["state_train"]}),
        "val_trajectories": len({x["trajectory_id"] for x in ds["state_val"]}),
        "final_train": len(ds["final_train"]),
        "final_val": len(ds["final_val"]),
        "state_train": len(ds["state_train"]),
        "state_val": len(ds["state_val"]),
        "unflagged_supervision_count": unflagged_cnt,
        "mimic_overlap": mimic_overlap,
        "leak_failures": 0,
        "crutch_failures": 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--replay-src-jsonl", default="")
    ap.add_argument("--check-mimic-dev", default="")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--max-len", type=int, default=3584)
    ap.add_argument("--build-self-state-prompts", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = build_bridge_a_dataset()

    mimic_probes = None
    if args.check_mimic_dev:
        mimic_probes = [json.loads(ln) for ln in Path(args.check_mimic_dev).read_text(encoding="utf-8").splitlines() if ln.strip()]

    audit = audit_bridge_a(ds, mimic_dev_probes=mimic_probes)

    def dump_jsonl(path: Path, rows: List[Dict[str, Any]]):
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    dump_jsonl(out_dir / "bridge_a_final_tasks_train.jsonl", ds["final_train"])
    dump_jsonl(out_dir / "bridge_a_final_tasks_val.jsonl", ds["final_val"])
    dump_jsonl(out_dir / "bridge_a_verified_state_train.jsonl", ds["state_train"])
    dump_jsonl(out_dir / "bridge_a_verified_state_val.jsonl", ds["state_val"])
    if args.build_self_state_prompts:
        dump_jsonl(out_dir / "bridge_a_self_state_prompts_train.jsonl", ds["self_prompts_train"])
        dump_jsonl(out_dir / "bridge_a_self_state_prompts_val.jsonl", ds["self_prompts_val"])

    if args.replay_src_jsonl:
        src_rows = [json.loads(ln) for ln in Path(args.replay_src_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
        rep_rows = [r for r in src_rows if bool(r.get("is_replay", False))]
        dump_jsonl(out_dir / "bridge_a_replay_zh.jsonl", rep_rows)
        audit["replay_zh_rows"] = len(rep_rows)

    if args.tokenizer:
        from transformers import AutoTokenizer
        from train_stage4_lora import encode_row

        tok = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
        drops = []
        max_toks = 0
        for split_name in ("train", "val"):
            for key in (f"final_{split_name}", f"state_{split_name}"):
                for r in ds[key]:
                    it = encode_row(tok, r, max_len=args.max_len)
                    if it is None:
                        drops.append((key, r["sample_id"]))
                    else:
                        max_toks = max(max_toks, len(it["input_ids"]))
        audit["tokenizer_drops"] = len(drops)
        audit["max_tokens_seen"] = max_toks
        if drops:
            raise RuntimeError(f"TOKENIZER_DROPS:{len(drops)}:{drops[:5]}")

    (out_dir / "bridge_a_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
