# MedCourse 公开合成数据样例展示（`examples/`）

本目录精选了 **100% 公开、零真实患者/医院涉敏信息** 的两类代表性合成样例，帮助读者在不部署 GPU、不接入真实医院或 `MIMIC-IV` 数据的前提下，直接看清 **MedCourse `v1.4.13`** 的住院病历生成效果以及 **Stage 4 `Bridge A`** 下游状态监督数据的真实面貌。

---

## 一、目录内容导航

### 1. 公开临床路径完整住院病历四方法并排对比（[`inpatient_charts_pathway/`](inpatient_charts_pathway/)）

全部基于国家卫健委公开临床路径知识库（`kb_v30_nhc100.json`，不含任何医院真实病历或医院统计分布先验）合成，并排呈现同病例下 4 种方法的完整住院连续文书：外部基线 `Direct`（强模型直写）与 `Day-Prefix`（按住院天数切分）、内部第一步消融 `Visibility-Only`（`MedCourse w/o State Ledger`，原 `TS-Prefix / cond_T`）以及完整版 `MedCourse`（时间可见性投影 + 状态整理台账）：

| 样例文件 | 病例类型与看点 |
|---|---|
| [`样例01_公开路径外科手术病例_四方法对比.md`](inpatient_charts_pathway/样例01_公开路径外科手术病例_四方法对比.md) | **心房颤动射频消融术（外科/介入围术期路径）**：展示入院、查房、术前、手术、麻醉、术后首次病程与出院记录的分钟级时间边界，直观对比不同方法在术前暂停药与未回检查上的表现（`MedCourse` 零泄露） |
| [`样例02_公开路径内科延迟检查病例_四方法对比.md`](inpatient_charts_pathway/样例02_公开路径内科延迟检查病例_四方法对比.md) | **冠心病（内科延迟检查路径，`v1.4.13` 修复验证终版）**：重点展示检查开单后、报告回传前的窗口期如何严格防剧透，以及报告回报后诊断和诊疗计划的顺滑推进 |

### 2. Stage 4 `Bridge A` 下游状态监督四域合成样例（[`bridge_a_state_supervision/`](bridge_a_state_supervision/)）

遵循与 MedCourse 住院病历相同的时间可见性与状态整理设计原则，由 [`packages/stage4_kit/bridge_a_builder.py`](../packages/stage4_kit/bridge_a_builder.py) 面向临床事件流接口纯本地 CPU、**零大模型 API 费用** 独立构造的结构化临床时间线与标准状态清单（`VerifiedState`），完整覆盖检验异步回报（`lab`）、药嘱停用与同药重开（`medication`）、微生物培养（`microbiology`）与并发检验面板分区（`lab_panel_state`）四大领域：

| 样例文件 | 内容说明 |
|---|---|
| [`BridgeA合成时间线与标准状态清单示例解读.md`](bridge_a_state_supervision/BridgeA合成时间线与标准状态清单示例解读.md) | 面向读者的通俗拆解文档：逐域说明“原始事件流 -> 程序确定的 5 键 `VerifiedState` 标准状态清单 -> 下游主任务题与标准答案”的对应关系 |
| [`bridge_a_4domains_sample.json`](bridge_a_state_supervision/bridge_a_4domains_sample.json) | 机器可读 JSON 样例（4 个领域各 1 条完整 5 切片轨迹，体积 `< 100 KB`），可直接检视字段格式 |

---

## 二、隐私与合规边界声明

- 本目录**仅收录** 100% 公开卫健委路径合成病历与纯程序虚构生成的 `Bridge A` 状态轨迹；
- **绝不包含**任何医院真实或去标识病历（`deid_run9`）、医院派生统计表（`stats_v*`）、基于医院统计分布采样的非公开病例，亦**绝不包含**任何 `MIMIC-IV` 原始数据行（严格遵守 PhysioNet DUA）；
- 所有文件均纳入仓库 [`scripts/sync_from_workspace.py`](../scripts/sync_from_workspace.py) 的公开安全门禁自动审计（零本地路径、零隐私字段、零 `.jsonl`、零超 2 MB 文件）。
