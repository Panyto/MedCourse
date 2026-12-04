# `stage4_kit` — Stage 4 (`Bridge A`) 临床事件流状态监督与留出终测套件

本目录是 **MedCourse Stage 4 (`Bridge A`)** 下游状态追踪延伸研究代码包，遵循与 MedCourse 住院病历相同的“双时间戳可见性切分 + 药嘱生命周期状态整理”设计原则，面向临床事件流接口**独立构造**（代码上与 `packages/s5_kit/v10_event_projector.py` 相互独立、零直接调用），以零大模型 API 费用在本地 CPU 批量生成结构化临床时间线与标准状态清单（`VerifiedState`），在公开真实病历基准（`MIMIC-IV` / `CMB-Clin`）上开展三臂受控微调（`Task-Only` / `+Self-State` / `+Verified-State`，代码代号 `T-direct` / `T+SelfState` / `M+VerifiedState`，测试推理阶段不增加额外上下文或轮次），并提供只读独立留出终测与事后勘误复算工具。

## 目录文件清单

### 1. 主套件（11 个核心脚本）

| 文件 | 作用说明 |
|---|---|
| `bridge_a_builder.py` | `Bridge A` 合成时间线与标准状态清单生成器（覆盖检验异步回报、检验面板分区、微生物药敏、药嘱启用/暂停/恢复/停用/同药重开四大领域，纯本地 CPU 零 API 费用运行） |
| `mimic_benchmark_builder.py` | 面向本地已获 PhysioNet 授权的 `MIMIC-IV` 数据的事件流抽题工具（仓库不含任何 `MIMIC-IV` 原始数据） |
| `build_sft_corpus.py` | Stage 4A 早期小样本纯中文合成病历 SFT 语料构造脚本（保留作负向对照复现记录） |
| `generate_bridge_a_self_state.py` | 生成 `+Self-State`（`T+SelfState`）对照组（由基座模型自行推演中间状态）的辅助脚本 |
| `train_bridge_a_lora.py` | `Bridge A` 三臂受控 QLoRA 微调脚本（`Task-Only` / `+Self-State` / `+Verified-State`） |
| `train_stage4_lora.py` | Stage 4A 纯文本微调脚本（保留作负向对照复现记录） |
| `eval_stage4_suite.py` | 统一多域状态评测脚本（JSON 检验、检验面板状态、微生物、药嘱轨迹与 `CMB-Clin`） |
| `bridge_b_narrative_eval.py` | `Bridge B` 自由文本交班摘要评测脚本（`lab@320` 与 `med@512`） |
| `rescore_stage4_v2.py` | 预测结果离线复评与细粒度指标汇总脚本 |
| `test_bridge_a.py` | `Bridge A` 四域生成器与泄漏审计单元测试 |
| `test_stage4_kit.py` | 数据切分、评分器与基线管线单元测试 |

### 2. 独立只读事后勘误脚本（2 个文件）

| 文件 | 作用说明 |
|---|---|
| `posthoc_lab_exploratory_erratum.py` | 不修改任何冻结评测脚本与原始预测，对 `JSON mimic_lab` 2 个探索性次要指标（`semantic_J_paired` 与 `micro_L_minus_false_claim`）的提取缺陷进行只读独立复算并输出带 SHA-256 校验的勘误报告（主终点 `JSON mimic_medication` 完全不受影响） |
| `test_posthoc_lab_erratum.py` | `posthoc_lab_exploratory_erratum.py` 的虚构夹具单元测试 |

### 3. 留出终测只读包（`demo_test_eval/`，3 个文件）

| 文件 | 作用说明 |
|---|---|
| `demo_test_eval/analyze_demo_test_v2.py` | `MIMIC-IV demo_test` 75 例留出终测的患者簇配对 Bootstrap 与双侧优势判定脚本 |
| `demo_test_eval/run_bridge_b_demo_test.py` | `demo_test` 留出集的 `Bridge B` 自由文本交班评测入口 |
| `demo_test_eval/test_demo_test_preflight.py` | 终测开封前预检与统计口径单元测试 |

## 运行本地单元测试（零 GPU、零真实数据）

```bash
# 1. stage4_kit 主测试（含勘误脚本单测，共 25 项）
python -B -m unittest discover -s packages/stage4_kit -p "test_*.py"

# 2. demo_test_eval 留出终测预检测试（共 4 项）
python -B -m unittest discover -s packages/stage4_kit/demo_test_eval -p "test_*.py"
```

## PhysioNet DUA 与数据合规声明

本目录**不包含**任何 `MIMIC-IV` 原始数据行、模型权重、预测 `.jsonl` 或医院统计数据。复现 `MIMIC-IV` 相关评测时，研究者需自行通过 PhysioNet 资质认证并在本地受控环境读取原始数据。所有代码文件哈希由 `MANIFEST.sha256` 校验。
