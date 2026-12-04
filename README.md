# MedCourse (`v1.4.13 + Stage 4 Bridge A v2`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Panyto/MedCourse/blob/main/colab/MedCourse_Colab_Ultra.ipynb)

**MedCourse** 是一个面向**整次住院多角色纵贯病历合成**与**时间忠实外部下游迁移评测**的开源工程与研究框架，覆盖入院记录（`HR`）、首次病程（`FP`）、上级查房（`SUP`）、日常病程（`DAILY`）、术前小结（`PRE`）、手术记录（`OP`）、麻醉记录（`ANES`）、术后首程（`POST`）、独立有创操作（`PROC`）与出院记录（`DS`）全周期编译，以及面向公开真实病房数据（`MIMIC-IV` / `CMB-Clin`）的状态监督迁移套件 [`stage4_kit`](packages/stage4_kit/)。

> **2026-12-04 仓内口径同步**：主线核心生成引擎已永久冻结为 **`MedCourse v1.4.13`**，并与 Stage 4 下游状态监督迁移套件 **`Bridge A v2`** 一并同步至本仓库；详细方法论证见 [`MedCourse_v1413_详细方法架构与核心创新点说明_20261204.md`](reports/MedCourse_v1413_详细方法架构与核心创新点说明_20261204.md)。

---

## 一、Option I 双耦合主线与核心方法概览

1. **创新点 1：形式化时间可见性编译与编译期非干扰（`v1.4.13`，`Property B1`）**
   - 核心编译器 [`v14_core_engine.py`](packages/s5_kit/v14_core_engine.py)、[`v10_event_projector.py`](packages/s5_kit/v10_event_projector.py) 与 [`v10_prompts.py`](packages/s5_kit/v10_prompts.py) 显式区分**事件发生时刻（`order_ts`）**、**报告可用时刻（`result_ts`）**与**文书截断时刻（`t`）**，将强类型临床剧本 $S$ 投影为互斥四态异步证据、离散诊断认知状态机（`疑似 -> 悬置 -> 确诊/排除` 及未回分期遮蔽）与药物/抗栓/围术期/算术归约账本。
   - 经 `15` 项属性测试与 `20` 项核心合同测试验证字节级编译期非干扰 **`B1`**（[`test_v14_core_suite.py`](packages/s5_kit/test_v14_core_suite.py) + [`test_v14_noninterference_suite.py`](packages/s5_kit/test_v14_noninterference_suite.py)共 **`35/35 OK`**），活跃 `re.compile` 自 `v1.4.6` 起永久冻结为 **`84`**、遗留生产导入为 `0`。
   - **双轨零真实住院病历先验**：`Thin-A` 宏观脱敏画像（含库外长尾 `OOKB`）+ `Route-B-100` 公开临床路径知识库 [`kb_v30_nhc100.json`](packages/s5_kit/kb_v30_nhc100.json)（经 [`build_nhc100_public_kb.py`](packages/s5_kit/build_nhc100_public_kb.py) 构建，覆盖 `126` 个卫健委 2019 版路径，句级溯源 `2,633/2,651 = 99.32%`）。

2. **创新点 2：`Compile-Before-Write` 与两代负向消融证伪重型事后语义重写**
   - **`v1.2 C1/C2` 负向消融**：启用全档案事后审计与局部改写额外消耗 `47+` 次调用仅交付 `35/48 (72.9%)`，盲评以 `6:12 (-1.72)` 败于无重写纯编译基线。
   - **`v1.4.8 B2` 受控机制归因消融**（[`v148_阶段2_B2机制归因消融与校园DeepSeek上限评估报告_20261201.md`](reports/v148_阶段2_B2机制归因消融与校园DeepSeek上限评估报告_20261201.md)）：在固定剧本 `K=17` 配对盲评中，零重试纯编译 `cond_C_compile_only`（`83.82±7.68`, `Top-1 13/17`）显著优于叠加 6 项事后语义正则重试的 `cond_M`（`81.94`, `0:8:9, p = 0.007812`）。自 `v1.4.9` 起正式锁定 `failsafe_mode="structural"`，写手首过率稳定在 **`100%`**。

3. **`Dev-48`（`v1.4.12` / `v1.4.13`）生成端双盲实证**（[`v1412_报告`](reports/v1412_阶段3主实验48例官方双轨盲评与资源账单报告_20261201.md)、[`v1413_冻结报告`](reports/v1413_最小契约冻结与Astra阶段4前置共识报告_20261202.md)）
   - **Track A 端到端（`K=47`，无时间表）**：`cond_M_medcourse` **`83.94±6.36`** vs `direct_matched` **`76.96±11.61`**（`+6.98`, `33/47 = 70.2%`, `p = 0.007943`），`Safety` 红线由 `19.1% (9/47)` 降至 `4.3% (2/47)`，`Temporal` 由 `63.8%` 降至 `34.0%`，`OOKB 4/4` 全胜（`87.00` vs `71.25`）。
   - **Track B 固定剧本（`K=47`，附时间表）**：`cond_M` **`85.79±6.17`** vs `cond_T_ts_prefix` **`84.87±6.34`** vs `cond_P_prefix_only` **`67.28±7.31`**（对 `cond_P` `47:0:0, +18.51, p < 1e-6`；全上下文微观泄露率 $L_e$ 由 `cond_P 75.5%` 降至 `cond_T / cond_M 5.9%`）。我们如实报告：`cond_M` 相对强时间戳基线 `cond_T` 在当前开发集均分增量温和（`+0.91`, `p = 0.2682`），且 `v1.4.13` 定向回归对 `5/5` 契约目标 Bug 实现清零。

4. **Stage 4 下游状态监督迁移（`stage4_kit`，`Bridge A v2 Path A` 诚实边界）**
   - **正式撤回纯文本迁移旧主张**：复现 `N=47` 纯合成文本 LoRA SFT 在 `MIMIC-IV demo_dev` 与自由文本交班 `Bridge B lab@320` 的表现后（`J_paired_value`: `M 0.7267` vs `T 0.9267` vs `Base Qwen3-8B 0.9800`），坦诚撤回“仅靠少量纯文本直接微调迁移状态跟踪”的旧主张。
   - **受控三臂 `Bridge A v2`（[`bridge_a_builder.py`](packages/stage4_kit/bridge_a_builder.py) + [`train_bridge_a_lora.py`](packages/stage4_kit/train_bridge_a_lora.py)）**：在对齐同一 `Base Qwen3-8B`、`880` 主任务、`235` 中文回放与 `1,194/1,200` 对齐状态索引（`--epochs 1 --scheduler-epochs 3 --max-len 4096`，`140` 有限步、`0` 丢弃）的设置下对比 `T-direct`、`T+SelfState` 与 `M+VerifiedState`。
   - **开发集 `demo_dev` 固定三种子（`s42/s43/s44`）全量事实与边界声明**：
     - 原 `v2` 4.2 门控上 `M+VerifiedState` 三个种子均 **`STOPPED (4/6)`**（`s44` `Bridge B lab@320 = 0.9000`）；当前 `Path A` 为**先见开发结果、后在终测前锁定的事后扩展方案**；
     - 扩展主终点 `JSON mimic_medication target_overall_acc`（`n=92`）：`Base Qwen3-8B 0.5870`、`T-direct 0.7391`、`T+SelfState 0.7355`、`M+VerifiedState 0.7681`（患者聚类 Bootstrap `97.5%` 置信区间 `+0.0326 [-0.0435, +0.1087]` 与 `+0.0290 [-0.0278, +0.0922]` 均跨零，开发集结论 **`INCONCLUSIVE`**）；
     - 同步披露混合与负向指标：`M+VerifiedState` 在 `JSON mimic_microbiology`（`1.0000`）与 `Bridge B med@512`（`0.8768`）领先，但在 `mimic_lab_panel_state` 严格 `macro_state_f1` 落后 `T+SelfState`（`0.3930 vs 0.4973, -0.1043 [-0.2012, -0.0032]`）；
     - 算力与局限披露：`M+VerifiedState` 使用 `406,617` 监督 tokens（`T-direct 93,081` 的 `4.37x`）与 `5,595.6s` 训练墙钟时长（`2.41x`），不做算力对等效率宣称；`CMB-Clin`（`0.1733 vs Base 0.1369`）限于“在该评测终点上未观察到退化”；冻结 [`eval_stage4_suite.py`](packages/stage4_kit/eval_stage4_suite.py) `norm_org_exact()` 存在剥离中文菌名的已知缺陷（不影响英文 `MIMIC-IV`）；目前受独立外置包 [`demo_test_eval/`](packages/stage4_kit/demo_test_eval/) 规范的 `MIMIC-IV demo_test` 一次性只读终测正在运行（完成后 `100%` 如实公开）。

---

## 二、隐私、DUA 合规与封存声明

> **公开仓库零涉敏边界**：本仓库仅包含**纯代码模块、确定性临床规则表、虚构单测夹具、公开卫健委/指南纯文本以及脱敏公开方法报告**；**不包含**任何医院原始或去标识住院病历（`deid_run9`）、统计参数表（`stats_v*.json`）、留出折（`fold 8 / fold 9`），亦**不包含**任何 `MIMIC-IV` 数据行或探针（`.jsonl` 受 [`sync_from_workspace.py`](scripts/sync_from_workspace.py) 白名单强门禁拦截以严格遵守 PhysioNet DUA），且不含任何 API 密钥、服务器 IP 或个人本地路径。

---

## 三、仓库目录结构

```text
MedCourse/
├── packages/
│   ├── s5_kit/                 # 现行永久冻结 `v1.4.13` 核心引擎 (v14_core_engine / v10_event_projector / v10_prompts / B1 35 项单测 / kb_v30_nhc100.json) 与 MANIFEST.sha256 归档组件
│   ├── stage4_kit/             # Stage 4 `Bridge A v2` 构建、训练、评测套件 (24 项单测) + 只读外置 `demo_test_eval/` (4 项预检单测)
│   ├── medcourse_core/         # 历史冻结引擎 (v0.3.7 / mc-contract-0.2.1，230 项单测，与 v1.4.13 公开基准严格隔离)
│   ├── route_b_kit/            # 路线 B 临床路径多轮检索与引文核验套件 (43 项单测)
│   ├── bench_core/             # 独立规则与多维评测台 (62 项单测)
│   ├── gm_tools/               # 基线对比工具与对照实验脚本 (14 项单测)
│   ├── gold_kit/               # 事件抽取金标分层抽样与评分工具 (11 项单测)
│   └── rules/                  # 各关卡冻结确定性临床规则包 (ruler_g1_core, b7_rules, g2_core, g3_core, g3_core_v02, g45_core, g6_core)
├── public_data/
│   └── route_b_sources/        # 公开卫健委 2019 临床路径、县级规范与《抗菌药物临床应用指导原则》纯文本
├── reports/                    # 脱敏公开文档：v1.4.13 方法架构总览、v1.4.8 B2、v1.4.9、v1.4.12 Dev-48、v1.4.13 冻结与 v1.3.0 Test-48 报告
├── colab/
│   ├── MedCourse_Colab_Ultra.ipynb
│   ├── colab_bootstrap.py
│   └── README_Colab.md
└── scripts/
    ├── run_all_tests.py        # 全仓 13 组 MANIFEST 校验 + 公开安全门禁 + 8 套全量单元测试一键运行脚本
    └── sync_from_workspace.py  # 工作区同步、公开报告脱敏与安全扫描脚本
```

---

## 四、快速验证与本地测试

在仓库根目录执行以下命令，可一键完成 **13 个代码包 `MANIFEST.sha256` 校验**、**公开安全门禁全量扫描**与 **8 套核心单元测试**（全部使用内置虚构夹具，不依赖真实病历、MIMIC-IV 数据或外部 GPU）：

```bash
python scripts/run_all_tests.py
```

校验清单包含：
- `0. MANIFEST & Public Safety Gate`（13 份 `MANIFEST.sha256` + 禁用后缀/私密文本/本地路径/中点字符扫描）
- `1. medcourse_core`（`230` tests）
- `2. route_b_kit`（`43` tests）
- `3. gold_kit`（`11` tests）
- `4. gm_tools`（`14` tests）
- `5. bench_core`（`62` tests，无 `sklearn` 时自动跳过需其支持的端到端测试）
- `6. s5_kit`（`test_v14_core_suite.py` + `test_v14_noninterference_suite.py` `35` tests + `test_s5_kit.py` `18` tests，含 `B1` 编译期非干扰验证）
- `7. stage4_kit`（`test_bridge_a.py` + `test_stage4_kit.py` `24` tests）
- `8. stage4_kit/demo_test_eval`（`test_demo_test_preflight.py` `4` tests）

---

## 五、Google Colab Ultra 备用入口与历史口径隔离

- **Colab Ultra 演示**：需在无本地 GPU 时跑通公开路径检索或虚构演示，可点击顶部 **`Open in Colab`** 徽章或查阅 [`colab/README_Colab.md`](colab/README_Colab.md)。
- **历史版本严格隔离声明**：`medcourse_core v0.3.x`（如早期院内 2,000 例 `T1/T2` 消融）与 `v1.3.0`（`Test-48` [`v130 盲评报告`](reports/v130_去C2轻量架构与未见测试集72例考卷B盲评报告_20261129.md)）仅作为演进档案留存，绝不与现行 `MedCourse v1.4.13` 及 `Stage 4 Bridge A v2` 公开基准混并统计。
