# MedCourse (`v1.4.13` + `Stage 4 Bridge A`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Panyto/MedCourse/blob/main/colab/MedCourse_Colab_Ultra.ipynb)

**MedCourse** 是一个用于合成**完整住院周期多篇连续病历**、并将同一套时间编译器复用于**下游临床状态追踪训练**的开源研究与工程仓库。仓库目前仅保留现役冻结主线 **`v1.4.13`（[`packages/s5_kit/`](packages/s5_kit/)）** 与下游状态迁移套件 **`Stage 4 Bridge A`（[`packages/stage4_kit/`](packages/stage4_kit/)）**，附带 100% 公开无涉敏的合成病历与状态账本样例（[`examples/`](examples/)）、公开临床路径原文（[`public_data/route_b_sources/`](public_data/route_b_sources/)）以及零 GPU 即可跑通的离线演示与一键单测。

> 想用 5 分钟先看懂整体故事线？推荐阅读 [`reports/MedCourse_论文核心故事线与方法验证总览_20261204.md`](reports/MedCourse_论文核心故事线与方法验证总览_20261204.md)。
> 想直接看生成出来的住院病历和四组对比效果？请直接打开 [`examples/`](examples/)。

---

## 一、我们在解决什么问题？（大白话版）

在真实医院病房里，一个病人从入院到出院往往要住几天到一两周，期间不同岗位的医生会按时间接力写下 **10 类临床文书**：入院记录、首次病程、上级医师查房、日常病程、术前小结、手术记录、麻醉记录、术后首次病程、有创操作记录和出院记录。

把整套住院病历直接交给大模型写，或者只按“住院第几天”切分提示词，经常会犯三类硬伤：

1. **提前剧透**：上午 9 点开的急诊化验、下午 2 点才出报告，或者两天后才出的病理/培养结果，在上午 10 点的查房记录里就被模型顺手写出来了。
2. **前后打架、算不清跨天台账**：同一种药术前暂停、术后恢复，或者入院时先写“疑似待查”、等影像回报后再升级为“确诊”，模型在长文里容易记错停药天数、写穿手术/麻醉时间边界。
3. **写完再反复事后返工反而越改越差**：两代受控消融实验（`v1.2` 与 [`v148`](reports/v148_阶段2_B2机制归因消融与校园DeepSeek上限评估报告_20261201.md)）都证实，在模型写完病历后再叠多重事后语义审稿或正则拒稿重写，既拉高耗时，还会把原本通顺的上下文改乱、拉低盲评得分。

**MedCourse `v1.4.13` 的核心做法只有一句话：把时间过滤和状态算账全部前置到动笔之前。**

- **第 1 步（先排总时间表并代码校验）**：结合国家卫健委 2019 版 126 个公开临床路径知识库（[`kb_v30_nhc100.json`](packages/s5_kit/kb_v30_nhc100.json)，零医院真病历先验），先排定精确到分钟的结构化住院总时间表并用确定性规则做合法性核验。
- **第 2 步（程序切出“这一分钟医生能看见的视野”）**：写每一篇文书前，确定性编译器 [`v10_event_projector.py`](packages/s5_kit/v10_event_projector.py) 站在“当前这一分钟、当前医生岗位”把事件严格切成四堆（早先已报 / 刚刚新报 / 已开单待回报 / 未来完全抹除），同步算清诊断状态、用药净天数和围术期时间界限。写手模型从头到尾看不到完整剧本，任意改写未来事件对当下上下文保持**字节级不变**（`B1` 编译期非干扰，已通过 35 项属性与核心测试验证）。
- **第 3 步（照单一遍写成 + 极简结构兜底）**：写手模型拿到干净视野后一遍成文，只做空稿/截断级结构兜底，不做破坏连贯性的事后语义重写。
- **同源下游延伸（`Stage 4 Bridge A`）**：同一套时间编译规则不依赖大模型 API，就能在本地 CPU 上批量生成去文风的结构化临床时间线与标准状态清单（`VerifiedState`），用于训练开源 8B 模型在真实英文重症病历（`MIMIC-IV`）上追踪跨时刻检查与用药状态变化。

---

## 二、公开合成样例直览（[`examples/`](examples/)）

为了让读者不用配置 GPU 也能直观感受生成质量与方法差异，我们在 [`examples/`](examples/) 放入了两组 **100% 公开无涉敏** 的合成展示样例：

- **1. 公开临床路径完整住院病历四方法并排对比**（[`examples/inpatient_charts_pathway/`](examples/inpatient_charts_pathway/)）
  - 基于国家卫健委公开临床路径合成的外科手术病例与内科延迟检查病例，并排展示直接生成（`direct_matched`）、按天切分（`cond_P`）、原始时间戳流水（`cond_T`）与完整系统（`cond_M`）四套完整住院病历，可直观看到检查未回报前是否防住剧透、围术期边界是否清晰。
- **2. `Bridge A` 下游四域合成时间线与标准状态清单**（[`examples/bridge_a_state_supervision/`](examples/bridge_a_state_supervision/)）
  - 展示由 [`bridge_a_builder.py`](packages/stage4_kit/bridge_a_builder.py) 纯本地 CPU 生成的检验异步回报、检验面板分区、微生物培养与药嘱停用/同药重开四域 JSON 样例与可读解读文档。

---

## 三、核心实验结果与诚实边界

### 1. 完整住院病历生成（`Dev-48`，有效 47 例，详见 [`v1412`](reports/v1412_阶段3主实验48例官方双轨盲评与资源账单报告_20261201.md) / [`v1413`](reports/v1413_最小契约冻结与Astra阶段4前置共识报告_20261202.md)）

- **端到端对比（不提供统一时间表）**：完整系统 `cond_M` 匿名盲评综合分 **`83.9`** 显著高于同底座强模型直写基线 `direct_matched`（**`77.0`**），严重诊疗与用药安全违例率由 **`19.1%` 降至 `4.3%`**，前后时间矛盾率大幅下降。
- **固定时间表受控对照**：在完全相同的底层剧本上，`cond_M`（**`85.8`**）与分钟级时间戳流水基线 `cond_T`（**`84.9`**）大幅领先按住院天数切分基线 `cond_P`（**`67.3`**），延迟检查提前剧透率由 **`75.5%` 降至 `5.9%`**。我们坦诚披露：在当前开发队列上，`cond_M` 相对强时间戳基线 `cond_T` 的均分领先幅度温和（`+0.9` 分），其更突出价值在于提供确定性状态账本与下游迁移复用能力。
- **事后重写负向消融（`v1.4.8`）**：在 17 组同剧本配对盲评中，叠加 6 条语义正则拒稿重写的版本得分 **`81.9`**，显著落后于零语义重写的一遍成文版本 **`83.8`**（`0` 胜 `8` 负 `9` 平，`p = 0.008`）。

### 2. 下游真实病历状态迁移（`Stage 4 / Bridge A`，详见 [`Stage4 实证总结`](reports/Stage4_BridgeA_下游状态迁移实证总结_20261204.md)）

- **早期纯文本微调证伪与撤回**：我们在 `MIMIC-IV` 上实测了用 `47` 例纯中文合成住院病历长文本直接微调 `Qwen3-8B`（Stage 4A），结果模型出现严重“盲目喊待回”过保守塌缩（已发布检验假待回率升至 `26/100`，自由文本检验交班跌至 `72.7%` vs 基线 `92.7%`）。我们已正式撤回纯文本直接迁移主张，并据此转向去文风的结构化状态账本 `Bridge A`。
- **`MIMIC-IV demo_test` 75 例独立留出终测结果（单次只读、零重跑、零 `MIMIC-IV` 入训）**：
  - **锁定主终点 `JSON mimic_medication`（`n=252`，67 例患者）**：`M+VerifiedState` 3 种子均值 **`76.3% ± 2.2%`** 显著高于同等训练预算的模型自建状态 `T+SelfState`（**`68.4% ± 4.1%`**，`+7.94 pp`，`3/3` 种子全胜）与直接微调 `T-direct`（**`71.0% ± 11.3%`**，`+5.29 pp`），也大幅高于未微调基座 `Base`（`53.2%`），双侧患者簇配对 Bootstrap `97.5%` 置信区间下界均大于 `0`（达成 **`JOINT_SUPERIORITY`**）。在高难“同药旧停新开”子集（`same_drug`，`n=30`）上，`M+VerifiedState` 达到 **`64.4%`**，在全部 3 颗种子上均高于 `T-direct`（`47.8%`）与 `T+SelfState`（`44.5%`）。
  - **透明局限披露**：
    1. **单种子方差贡献**：对 `T-direct` 的均值优势在很大程度上受 `T-direct` 单颗种子 `s44` 塌缩（`57.9%`）拉低所致，`M+VerifiedState` 跨种子更稳但并非每颗单种子都高于 `T-direct`；
    2. **训练预算与推理零开销**：`M+VerifiedState` 因带辅助状态监督，训练 token 约 `4.4x`、训练时长约 `2.4x`，但**推理阶段零额外开销（`1.0x`）**；同预算的 `T+SelfState` 反跌至 `68.4%`，排除了单纯多训 token 带来收益的可能；
    3. **探索性次要指标混合**：简单单项检验（`JSON lab`、`Bridge B lab@320`）各微调组均已逼近 `97%–99%` 天花板、组间差异跨零；严格 `panel_state` 列表格式 F1 上 `M` 略低于 `T+SelfState`（`0.479 vs 0.500`），尽管语义软分 `soft_f1` 最高（`0.878`）；自由文本 `Bridge B med@512` 仅单边优于 `T+SelfState`；
    4. **独立事后勘误**：冻结分析脚本在 2 个探索性 `JSON lab` 次要指标上存在误读未写字段的提取缺陷（主终点完全不受影响）；仓库保留原始冻结脚本不变，并新增只读独立复算脚本 [`posthoc_lab_exploratory_erratum.py`](packages/stage4_kit/posthoc_lab_exploratory_erratum.py) 透明披露修正结果。

---

## 四、仓库精简目录结构

```text
MedCourse/
├── packages/
│   ├── s5_kit/                     # 现役冻结 v1.4.13 核心生成引擎、B1 非干扰测试、公开知识库 kb_v30_nhc100.json 与 MANIFEST
│   └── stage4_kit/                 # Stage 4 Bridge A 构建/训练/评测套件、独立事后勘误脚本、只读 demo_test_eval/ 与 MANIFEST
├── examples/
│   ├── inpatient_charts_pathway/   # 100% 公开卫健委路径合成住院病历四方法并排对比样例 (.md)
│   ├── bridge_a_state_supervision/ # 纯本地合成的 Bridge A 四域时间线与标准状态清单样例 (.json + .md)
│   └── README.md                   # 合成样例阅读指南与合规边界说明
├── public_data/
│   └── route_b_sources/            # 国家卫健委 2019 临床路径、县级规范与 2015 抗菌药指导原则公开原文
├── reports/                        # 脱敏公开技术白皮书、论文故事线总览、v1.4.8–v1.4.13 及 Stage 4 实证报告
├── colab/
│   ├── MedCourse_Colab_Ultra.ipynb # 零 GPU 离线演示 + 可选 GPU vLLM 演示 Notebook
│   ├── colab_bootstrap.py          # 对齐 v1.4.13 + stage4_kit 的安全引导脚本（含隐私路径拦截）
│   └── README_Colab.md             # Colab 使用说明
└── scripts/
    ├── run_all_tests.py            # 一键 5 步全量验证脚本（MANIFEST/安全门禁 + 64 项单测 + Colab 离线演示）
    └── sync_from_workspace.py      # 幂等同步、文本脱敏、MANIFEST 校验与公开安全门禁脚本
```

---

## 五、快速上手：零 GPU 一键校验与体验

在仓库根目录执行（仅需 Python 3.9+ 标准库，无需 GPU、无需大模型 API、无需任何真实医院或 `MIMIC-IV` 数据）：

```bash
python -B scripts/run_all_tests.py
```

脚本依次完成 5 步检查：
1. **`0. MANIFEST & Public Safety Gate`**：核验 `packages/s5_kit`（12 文件）与 `packages/stage4_kit`（17 文件）的 SHA-256 清单，并全仓扫描隐私、路径、文件大小与文本卫生规则；
2. **`1. s5_kit`（35 项测试）**：验证 `v1.4.13` 核心引擎、CDSS 安全规则、公开知识库与 `B1` 字节级编译期非干扰属性；
3. **`2. stage4_kit`（25 项测试）**：验证 `Bridge A` 四域合成数据构造、泄漏审计、评测指标与只读事后勘误脚本；
4. **`3. stage4_kit/demo_test_eval`（4 项测试）**：验证留出终测开封前预检与统计口径；
5. **`4. colab bootstrap & offline demo smoke check`**：验证 Colab 隐私护栏、零 GPU 检查回报前后视野投影演示、`Bridge A` 四域样本生成与公开知识库提示词编译。

如需在云端直接体验，可点击页面顶部的 **Open in Colab** 徽章运行 [`colab/MedCourse_Colab_Ultra.ipynb`](colab/MedCourse_Colab_Ultra.ipynb)。

---

## 六、隐私保护与 PhysioNet DUA 严正声明

本公开仓库严格遵守临床数据隐私规范与 **PhysioNet Data Use Agreement (DUA)**：
- 仓库仅包含开源代码、确定性临床规则、公开国家卫健委/行业指南纯文本、100% 公开路径或纯虚构合成样例及脱敏研究报告；
- **绝不包含**任何医院原始或去标识病历（`deid_run9*`）、医院统计参数表（`stats_v*.json`）、基于医院分布生成的 Thin-A 样例，亦**绝不包含**任何 `MIMIC-IV` 原始数据行、受控评测预测 `.jsonl`、API 密钥、服务器地址或本地个人路径；
- 所有合规规则由 [`scripts/sync_from_workspace.py`](scripts/sync_from_workspace.py) 的公开安全门禁在每次校验时自动强制检查。
