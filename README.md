# MedCourse (`v1.4.13` + `stage4_kit`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Panyto/MedCourse/blob/main/colab/MedCourse_Colab_Ultra.ipynb)

**MedCourse** 是一个面向**整次住院多角色纵贯病历合成**与**时间忠实下游迁移评测**的开源研究与工程框架。主线生成引擎已冻结为 **`v1.4.13`**，覆盖从入院记录（`HR`）、首次病程（`FP`）、上级查房（`SUP`）、日常病程（`DAILY`）、围术期文书（`PRE / OP / ANES / POST / PROC`）到出院记录（`DS`）的全周期编译；下游迁移套件 [`stage4_kit`](packages/stage4_kit/) 则基于同源状态表示探索向公开临床数据（`MIMIC-IV` / `CMB-Clin`）的迁移能力。

> 详细技术原理与架构设计请阅读 [`reports/MedCourse_v1413_详细方法架构与核心创新点说明_20261204.md`](reports/MedCourse_v1413_详细方法架构与核心创新点说明_20261204.md)。

---

## 一、为什么需要 MedCourse：核心动机与组件设计

真实临床住院过程中，**开立检查的时刻（`order_ts`）**、**报告回传的时刻（`result_ts`）**与**医生书写文书的时刻（`t`）**经常相互错开。直接把完整住院剧本喂给大模型会提前剧透尚未出结果的检查与终末诊断；而按时间粗暴截断文本，又会让模型分不清“尚未开立”“已开在途”和“明确排除”。

为此，MedCourse 围绕以下三个核心设计展开：

1. **形式化时间可见性编译与编译期非干扰（[`packages/s5_kit/`](packages/s5_kit/)）**
   - [`v14_core_engine.py`](packages/s5_kit/v14_core_engine.py)、[`v10_event_projector.py`](packages/s5_kit/v10_event_projector.py) 与 [`v10_prompts.py`](packages/s5_kit/v10_prompts.py) 将结构化临床时间线显式投影为四态异步证据、离散诊断状态机（疑似、悬置、确诊或排除）以及药物、围术期与数值归约账本，确保文书时刻 `t` 看不到任何 `t` 之后才发生的诊断或结果。
   - 字节级编译期非干扰特性 `B1` 已通过 `35` 项属性与合同测试验证（[`test_v14_core_suite.py`](packages/s5_kit/test_v14_core_suite.py) + [`test_v14_noninterference_suite.py`](packages/s5_kit/test_v14_noninterference_suite.py)）。
   - 配合由 [`build_nhc100_public_kb.py`](packages/s5_kit/build_nhc100_public_kb.py) 构建的公开临床路径知识库 [`kb_v30_nhc100.json`](packages/s5_kit/kb_v30_nhc100.json)（覆盖 `126` 份卫健委 2019 版临床路径），整套生成链路**不依赖任何真实住院病历先验**。

2. **`Compile-Before-Write` 与极简结构兜底**
   - 早期版本曾尝试在模型写完文书后叠加多轮事后语义审计与局部重写，但两代消融实验（`v1.2 C1/C2` 与 [`v148` 报告](reports/v148_阶段2_B2机制归因消融与校园DeepSeek上限评估报告_20261201.md)中的 `B2` 归因实验）一致表明：重型事后语义重写不仅拉高开销，还会降低盲评得分与交付稳定性。因此 `v1.4.13` 坚持**写前完成时间与状态编译**，仅保留极简结构兜底（`failsafe_mode="structural"`）。

3. **同源下游状态迁移套件（[`packages/stage4_kit/`](packages/stage4_kit/)）**
   - 在验证仅靠少量纯文本合成病历无法迁移真实重症状态跟踪后，我们构建了 `Bridge A` 数据构造与微调评测管线（[`bridge_a_builder.py`](packages/stage4_kit/bridge_a_builder.py)、[`train_bridge_a_lora.py`](packages/stage4_kit/train_bridge_a_lora.py)、[`eval_stage4_suite.py`](packages/stage4_kit/eval_stage4_suite.py)），尝试将同一状态编译器导出的结构化 `VerifiedState` 迁移至 `MIMIC-IV` 与 `CMB-Clin`，并由独立只读评测包 [`demo_test_eval/`](packages/stage4_kit/demo_test_eval/) 负责留出终测。

---

## 二、核心实验结果与已知边界

### 1. 纵贯病历生成基准（`Dev-48`，见 [`v1412`](reports/v1412_阶段3主实验48例官方双轨盲评与资源账单报告_20261201.md) / [`v1413`](reports/v1413_最小契约冻结与Astra阶段4前置共识报告_20261202.md) 报告）

- **端到端盲评（无时间表）**：完整系统 `cond_M` 综合质量 **`83.9 vs 77.0`** 显著领先直接生成基线，`Safety` 红线违例率由 **`19.1%` 降至 `4.3%`**（风险显著下降）。
- **固定剧本对照（附时间表）**：`cond_M`（**`85.8`**）与强时间戳前缀基线 `cond_T`（**`84.9`**）大幅领先无时间提示基线 `cond_P`（**`67.3`**），全上下文微观泄露率由 **`75.5%` 降至 `5.9%`**。我们如实说明，在当前开发集上 `cond_M` 相对 `cond_T` 的均分优势较为温和。

### 2. 下游真实病历迁移探索（`Stage 4 / Bridge A`）

- **纯文本迁移撤回**：我们在 `MIMIC-IV` 上复现了 `N=47` 纯合成叙述文本 LoRA SFT 实验，确认其状态跟踪表现显著弱于基础模型与对照组，已正式**撤回“仅靠少量纯合成纯文本微调即可迁移状态跟踪”的旧主张**。
- **`Bridge A` 开发集趋势与权衡**：在控制基座模型与主任务规模一致的前提下，引入结构化 `VerifiedState` 监督在 `MIMIC-IV demo_dev` 用药轨迹指标上呈现正向开发趋势（尚未达到统计显著），并在微生物与部分交班指标表现较好；但同时存在明确局限：
  - **训练开销代价**：监督 token 量约为直接监督基线的 **`4` 倍**，训练耗时约为 **`2.4` 倍**；
  - **`panel_state` 短板**：在 `mimic_lab_panel_state` 严格状态指标上落后于 `T+SelfState` 对照组；
  - **评测脚本已知局限**：已冻结的 [`eval_stage4_suite.py`](packages/stage4_kit/eval_stage4_suite.py) 在处理中文微生物名称时存在字符清洗瑕疵（不影响英文 `MIMIC-IV` 评测）。
- **终测闭环结果（`MIMIC-IV demo_test`）**：由 [`demo_test_eval/`](packages/stage4_kit/demo_test_eval/) 执行的 `75` 例独立留出终测已完成一次只读运行（`10/10` 全数完成、零截断、零重跑）：
  - **锁定主终点（`JSON mimic_medication`，`n=252`）**：`M+VerifiedState` 3 种子均值 **`76.3%`** 高于 `T-direct`（`71.0%`）与 `T+SelfState`（`68.4%`）以及 `Base`（`53.2%`），两侧患者簇配对 Bonferroni `97.5%` 置信区间下界均大于 `0`（判定 **`JOINT_SUPERIORITY`**），同药停用同步重开子集为 `64.4% vs 47.8% / 44.5%`；
  - **透明局限披露**：对 `T-direct` 的平均优势主要由其单个种子（`s44: 57.9%`）拉低所致，`M` 自身三种子表现更稳但未在每个单一种子上均优于 `T-direct`；此外在 `panel_state`、`JSON lab` 与 `Bridge B lab@320` 上组间对比置信区间均跨零，`Bridge B med@512` 仅单边高于 `T+SelfState`；冻结脚本在 2 个探索性 `JSON lab` 次要指标上存在误读未写字段的缺陷（主检验完全不受影响，已另立独立事后勘误脚本修正披露）。

---

## 三、仓库目录结构

```text
MedCourse/
├── packages/
│   ├── s5_kit/                 # 现行冻结 v1.4.13 生成引擎、B1 非干扰测试与 NHC-100 公开知识库
│   ├── stage4_kit/             # Stage 4 Bridge A 构建/训练/评测套件与只读 demo_test_eval/ 终测包
│   ├── medcourse_core/         # 历史冻结核心 (v0.3.x)，仅作基线档案留存
│   ├── route_b_kit/            # 公开临床路径多轮检索与引文核验套件
│   ├── bench_core/             # 独立规则检查与多维评测台
│   ├── gold_kit/               # 事件抽取金标抽样与评分工具
│   ├── gm_tools/               # 基线对照实验与辅助脚本
│   └── rules/                  # 各质量关卡确定性临床规则包 (ruler_g1_core, b7_rules, g2_core, g3_core, g3_core_v02, g45_core, g6_core)
├── public_data/
│   └── route_b_sources/        # 公开卫健委 2019 临床路径、县级规范与抗菌药物指导原则纯文本
├── reports/                    # 脱敏公开技术文档与各阶段实验报告
├── colab/
│   ├── MedCourse_Colab_Ultra.ipynb
│   ├── colab_bootstrap.py
│   └── README_Colab.md
└── scripts/
    ├── run_all_tests.py        # 全仓 MANIFEST 校验 + 公开安全门禁 + 8 步单元测试一键入口
    └── sync_from_workspace.py  # 仓库同步、脱敏与公开安全门禁脚本
```

---

## 四、快速上手：本地校验与单元测试

在仓库根目录运行以下命令，即可完成全仓文件完整性校验、公开安全扫描以及全部 **8 步单元测试**（全部使用内置虚构夹具，不依赖真实病历、`MIMIC-IV` 数据或外部 GPU）：

```bash
python scripts/run_all_tests.py
```

脚本依次执行以下校验：
- `0. MANIFEST & Public Safety Gate`：校验 13 份 `MANIFEST.sha256` 并扫描禁用文件后缀、私密字段、本地路径与文本合规规则
- `1. medcourse_core`：历史核心引擎单元测试
- `2. route_b_kit`：临床路径检索与引文核验测试
- `3. gold_kit`：金标分层抽样与评分测试
- `4. gm_tools`：基线对照工具测试
- `5. bench_core`：独立规则评测台测试（缺少 `scikit-learn` 时会自动跳过依赖它的端到端用例）
- `6. s5_kit`：`v1.4.13` 核心引擎、`B1` 编译期非干扰与套件测试
- `7. stage4_kit`：`Bridge A` 数据构造与评测测试
- `8. stage4_kit/demo_test_eval`：只读终测预检测试

---

## 五、Colab、隐私合规与版本隔离

- **Google Colab 入口**：无本地 GPU 时可点击页面顶部 **`Open in Colab`** 徽章运行 [`colab/MedCourse_Colab_Ultra.ipynb`](colab/MedCourse_Colab_Ultra.ipynb)，或参阅 [`colab/README_Colab.md`](colab/README_Colab.md)。
- **隐私与 PhysioNet DUA 零涉敏边界**：本公开仓库仅包含纯代码、确定性临床规则表、虚构测试夹具、公开卫健委/指南纯文本及脱敏方法报告；**绝不包含**任何医院原始或去标识病历（`deid_run9`）、统计参数表（`stats_v*.json`）、留出数据折，亦**不包含**任何 `MIMIC-IV` 数据行（`.jsonl` 受 [`sync_from_workspace.py`](scripts/sync_from_workspace.py) 白名单严格拦截以遵守 PhysioNet DUA），且无任何密钥、服务器 IP 或本地路径。
- **历史版本严格隔离**：`medcourse_core`（`v0.3.x`）与 `v1.3.0`（参见 [`Test-48 盲评报告`](reports/v130_去C2轻量架构与未见测试集72例考卷B盲评报告_20261129.md) 与 [`硬审计总表`](reports/v130_全新未见48例三轨四臂硬审计总表.md)）仅作为早期演进档案保存，不与现行 `MedCourse v1.4.13` 及 `Stage 4` 公开基准混并统计。
