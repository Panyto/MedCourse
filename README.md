# MedCourse (`v1.4.13` + `Stage 4 Bridge A`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Panyto/MedCourse/blob/main/colab/MedCourse_Colab_Ultra.ipynb)

**MedCourse** 是一个用于合成**完整住院周期多篇连续病历**、并围绕同一套时间可见性与状态整理设计原则开展受控时间评测与下游临床状态追踪探索的开源研究与工程仓库。仓库目前仅保留现役冻结主线 **`v1.4.13`（[`packages/s5_kit/`](packages/s5_kit/)）** 与下游状态迁移探索套件 **`Stage 4 Bridge A`（[`packages/stage4_kit/`](packages/stage4_kit/)）**，附带 100% 公开无涉敏的合成病历与状态账本样例（[`examples/`](examples/)）、公开临床路径原文（[`public_data/route_b_sources/`](public_data/route_b_sources/)）以及零 GPU 即可跑通的离线演示与一键单测。

> 想用 5 分钟先看懂整体故事线？推荐阅读 [`reports/MedCourse_论文核心故事线与方法验证总览_20261204.md`](reports/MedCourse_论文核心故事线与方法验证总览_20261204.md)。
> 想查看完整方法设计、全量实验数据与论文蓝图？请见 [`reports/MedCourse_论文写作总纲_背景方法实验与下游设计_v1413_20261204.md`](reports/MedCourse_论文写作总纲_背景方法实验与下游设计_v1413_20261204.md) 与 [`reports/MedCourse_ACL论文逐章写作蓝图与图表规划_20261204.md`](reports/MedCourse_ACL论文逐章写作蓝图与图表规划_20261204.md)。
> 想直接看生成出来的住院病历和四组对比效果？请直接打开 [`examples/`](examples/)。

---

## 一、我们在解决什么问题？

在真实病房里，一位病人从入院到出院往往要住几天到一两周，不同岗位的医生会按时间接力写下 **10 类连续临床文书**：入院记录、首次病程、上级医师查房、日常病程、术前小结、手术记录、麻醉记录、术后首次病程、有创操作记录和出院记录。

直接让大模型一口气写完整套住院病历，或者只按“住院第几天”切分提示词，经常会在三个地方出问题：

1. **看着结局写开头，提前剧透**：上午 9 点开的急诊化验、下午 2 点才出报告，或者两天后才出的病理与培养结果，在上午 10 点的查房记录里就被模型顺手写出来了。
2. **只按天切分挡不住日内时间差，也算不清跨天台账**：同一种药术前暂停、术后恢复，或者入院时先写“疑似待查”、等影像回报后再升级为“确诊”，模型在长上下文里容易记错停药天数、写穿手术与麻醉的时间边界。
3. **写完再反复事后返工反而把上下文改乱**：在我们实测的两代事后重写实现（`v1.2` 与 [`v148`](reports/v148_阶段2_B2机制归因消融与校园DeepSeek上限评估报告_20261201.md)）中，在写完病历后再叠多重事后语义审稿或正则拒稿重写，既拖慢流程，还会误伤正常医学表述并拉低盲评得分。

**MedCourse `v1.4.13` 的核心做法很直接：把时间过滤和状态算账全部前置到动笔之前。**

- **第 1 步（先排总时间表并做源头校验）**：结合国家卫健委 2019 版 126 个公开临床路径知识库（[`kb_v30_nhc100.json`](packages/s5_kit/kb_v30_nhc100.json)，零真实住院病历原文先验），先排定精确到分钟的结构化住院总时间表并用确定性规则检查逻辑与时序合法性，不合格剧本在源头重排，绝不带进写作阶段。
- **第 2 步（写前两步切干净当下视野与状态台账）**：写每一篇文书前，确定性程序 [`v10_event_projector.py`](packages/s5_kit/v10_event_projector.py) 站在“当前这一分钟、当前医生岗位”分两步处理：第一步按双时间戳（开单时刻 `order_ts` 与出结果时刻 `result_ts`）把检查严格分成早先已报 / 刚刚新报 / 已开待回 / 未来隐藏四堆（对应内部第一步消融 `Visibility-Only`）；第二步加上状态整理台账（`State Ledger`），同步算清诊断升级阶段、用药暂停恢复与净天数以及围术期分钟边界。写手模型从头到尾看不到完整剧本，结构化事件通道具备**可见性非干扰性质**（已通过 35 项核心与性质测试验证，对未来检查结果、未确诊分期、未来药嘱和手术字段严格零依赖；上游规划器生成的自由文本日级摘要 `daily_states` 与前序文书属未硬屏蔽的残余通道，正好解释了实测中约 `5.9%` 的残余微泄露）。
- **第 3 步（照单一遍写成 + 极简结构兜底）**：写手模型拿到干净视野后一遍成文，只做空稿、思维链外泄或截断级结构兜底，彻底放弃事后语义重写。
- **原则延伸（`Stage 4 Bridge A`，约占论文 25% 篇幅）**：遵循同一套时间可见性与状态整理设计原则，在 [`packages/stage4_kit/bridge_a_builder.py`](packages/stage4_kit/bridge_a_builder.py) 中面向临床事件流接口**独立构造**辅助状态监督任务（代码上与中文病历投影器 `v10_event_projector.py` 相互独立、零直接调用），纯本地 CPU 零 API 费用运行，在真实英文重症病历（`MIMIC-IV`）上探索开源 8B 模型追踪复杂用药演进的能力。

---

## 二、公开合成样例直览（[`examples/`](examples/)）

为了让读者不用配置 GPU 也能直观看到生成质量与方法差异，我们在 [`examples/`](examples/) 放入了两组 **100% 公开无涉敏** 的合成展示样例：

- **1. 公开临床路径完整住院病历四方法并排对比**（[`examples/inpatient_charts_pathway/`](examples/inpatient_charts_pathway/)）
  - 基于国家卫健委公开临床路径合成的外科/介入手术病例与内科延迟检查病例，并排展示外部基线 `Direct`（`direct_matched`）与 `Day-Prefix`（`cond_P`）、内部第一步消融 `Visibility-Only`（`MedCourse w/o State Ledger`，原 `TS-Prefix / cond_T`）与完整版 `MedCourse`（`cond_M`）四套完整住院病历，可直观看到检查未回报前是否防住剧透、围术期边界是否清晰。
- **2. `Bridge A` 下游四域合成时间线与标准状态清单**（[`examples/bridge_a_state_supervision/`](examples/bridge_a_state_supervision/)）
  - 展示由 [`bridge_a_builder.py`](packages/stage4_kit/bridge_a_builder.py) 纯本地 CPU 独立构造的检验异步回报、检验面板分区、微生物培养与药嘱停用/同药重开四域 JSON 样例与可读解读文档。

---

## 三、核心实验结果与诚实边界

### 1. 完整住院病历生成与机制消融

- **`Dev-48` 开发诊断队列（有效 47 例，详见 [`v1412`](reports/v1412_阶段3主实验48例官方双轨盲评与资源账单报告_20261201.md) / [`v1413`](reports/v1413_最小契约冻结与Astra阶段4前置共识报告_20261202.md)）**：
  - **端到端对比外部直写基线（不给裁判看参考时间表）**：完整版 `MedCourse`（`cond_M`）匿名盲评均分 **`83.9`** 显著高于同底座强模型直写基线 `Direct`（`direct_matched`，**`77.0`**，`33` 胜 `14` 负，`p = 0.008`），严重诊疗与用药安全隐患由 **`19.1%` 降至 `4.3%`**，前后时间矛盾由 **`63.8%` 降至 `34.0%`**。
  - **固定时间表机制消融（外部按天基线 vs 第一步内部消融 vs 完整状态台账）**：在完全相同的底层剧本上，完整版 `MedCourse`（**`85.8`**）与仅开启第一步双时间戳切分的内部消融 `Visibility-Only`（`MedCourse w/o State Ledger`，原 `TS-Prefix / cond_T`，**`84.9`**）均以 `47` 胜 `0` 负显著领先外部按天切分基线 `Day-Prefix`（`cond_P`，**`67.3`**），339 项延迟检查的提前剧透率由 **`75.5%` 压低至 `5.9%`**。我们也坦诚拆分两步功劳：在开发集总均分上，`MedCourse` 相对 `Visibility-Only` 的领先幅度温和（`+0.9` 分，未达统计显著），说明第一步分钟切分拿下了防剧透的绝大部分收益，而第二步状态台账主要解决围术期身份边界、停复药窗口与诊断升级。
  - **两代事后重写负向消融（`v1.2` 与 [`v148`](reports/v148_阶段2_B2机制归因消融与校园DeepSeek上限评估报告_20261201.md)）**：在我们测试的两种事后改写实现中，叠加 6 条语义正则拦截重写的版本（`v1.4.8`）在 17 组同剧本配对盲评中得 **`81.9`**，显著落后于零语义重试的一遍成文版本 **`83.8`**（`0` 胜 `8` 负 `9` 平，`p = 0.008`）。
- **`Confirm-48 v3` 零重叠独立确认集（48/48 全交付，确定性硬审计初筛）**：
  - 使用永久冻结的 `v1.4.13` 完成 `48/48` 四臂全量交付（写手阶段 333 次调用 `0` 次语义重试，官方错峰实扣约 `28.1` 元，Layer-2 剧本规划 141 次调用）。确定性硬审计初筛显示，第二步状态台账在围术期与全项零违规上呈现更清晰的拉开趋势：
    - **17 例外科手术边界干净率**：`MedCourse` **`82.4%`（14/17）** > `Visibility-Only` **`64.7%`（11/17）** > `Day-Prefix` **`41.2%`（7/17）**；
    - **全量 48 例未来检查显式泄露病例率**：`MedCourse` **`20.8%`（10/48）** < `Visibility-Only` **`27.1%`（13/48）** < `Day-Prefix` **`100.0%`（48/48）**；
    - **全项硬审计零告警率**：`MedCourse` **`75.0%`（36/48）** > `Visibility-Only` **`68.8%`（33/48）** > `Day-Prefix` **`0.0%`（0/48）**。
  - 后置匿名自动盲评、Stage 5 v3.1 **96 次四臂受控阅读演示**（`12` 例 x `4` 臂 x `2` 截断时刻，100% 匿名哈希人工裁定）与**双临床医师盲评**（`1-5` 分 x `4` 维 = `4-20` 总分）正在推进中，完成后单独回填主表。

### 2. 下游真实病历状态追踪延伸（`Stage 4 / Bridge A`，详见 [`论文写作总纲`](reports/MedCourse_论文写作总纲_背景方法实验与下游设计_v1413_20261204.md)）

- **Stage 4A 负向对照（严格限定于所测小样本跨语言跨格式方案）**：我们实测了直接拿 `47` 份中文合成住院病历长文本微调 `Qwen3-8B` 去评测英文事件流任务，结果出现严重的过保守误判（已发布化验假待回升至 `26/100`，自由文本化验交班从基座 `98.0%` / `Visibility-Only` `92.7%` 跌至 `72.7%`）。我们据此正式撤回“小样本纯中文长文本直接微调迁移”主张，将其保留为反面诊断证据，转向去文风的结构化事件流状态监督 `Bridge A`。
- **`MIMIC-IV demo_test` 75 例独立留出终测结果（单次只读、零重跑、零 `MIMIC-IV` 入训）**：
  - **锁定主终点 `JSON mimic_medication`（`67` 名患者 / `252` 题，3 个冻结检查点种子 `s42 / s43 / s44`）**：`+Verified-State`（`M+VerifiedState`）均值 **`76.3% ± 2.2%`**，显著高于相近辅助预算的模型自猜状态 `+Self-State`（`T+SelfState`，**`68.4% ± 4.1%`**，`+7.94 pp`，97.5% CI `[+2.99, +13.39]`，`3/3` 种子全胜）与无状态直训 `Task-Only`（`T-direct`，**`71.0% ± 11.3%`**，`+5.29 pp`，97.5% CI `[+1.69, +8.98]`），并大幅高于未微调基座 `Base`（`53.2%`）。在高难“同药旧单停用兼新单重开”探索子集（`same_drug`，`n=30`）上，`+Verified-State` 达 **`64.4%`**，在全部 3 颗种子上均高于 `Task-Only`（`47.8%`）与 `+Self-State`（`44.5%`）。
  - **四条诚实边界披露**：
    1. **训练预算与推理开销边界**：因额外学习辅助状态清单，`+Verified-State` 训练监督 token 约 `4.4x`、训练时长约 `2.4x`（单卡 RTX 3090 约 93 分钟 vs `Task-Only` 约 39 分钟）；**测试推理阶段不输出中间状态、不增加额外上下文或推理轮次**（未专门做生产墙钟压测，不硬写精确倍率）。在相近辅助预算下，`+Verified-State` 显著优于本研究实现的 `+Self-State`（`+7.94 pp`），而 `+Self-State` 相对 `Task-Only` 的差值区间本身跨零（`-2.65 pp`，97.5% CI `[-7.47, +1.79]`），因此相对 `Task-Only` 尚不能完全拆开额外监督量与标签质量的各自贡献；
    2. **单种子方差与条件性口径**：对 `Task-Only` 的均值领先高度受其单颗种子 `s44` 下滑拉动（`Task-Only s44` 原始 JSON 语法合格率仍有 `97.2%`，掉分主要来自 schema 合规率跌至 `61.5%`、最终准确率 `57.9%`），主终点结论严格条件于这 3 组冻结检查点与 JSON 药嘱接口，不将其包装为“防止训练崩溃”；
    3. **探索性次要指标混合**：简单单项化验（`JSON lab`、`Bridge B lab@320`）各微调组均已逼近 `97%–99%` 天花板；长列表 `panel_state` 严格格式 F1 上 `+Verified-State` 略低于 `+Self-State`（`0.479 vs 0.500`，组间无显著差异），尽管其临床语义软分最高（`0.878`）；自由文本 `Bridge B med@512` 仅单边显著优于 `+Self-State`；
    4. **独立只读事后勘误**：冻结分析脚本在 2 个探索性 `JSON lab` 次要指标上存在误读未写字段的提取缺陷（主终点完全不受影响）；仓库保留原始冻结脚本不变，并新增只读复算脚本 [`posthoc_lab_exploratory_erratum.py`](packages/stage4_kit/posthoc_lab_exploratory_erratum.py) 透明披露修正结果。

---

## 四、仓库精简目录结构

```text
MedCourse/
├── packages/
│   ├── s5_kit/                     # 现役冻结 v1.4.13 核心生成引擎、35 项可见性与非干扰测试、公开知识库 kb_v30_nhc100.json 与 MANIFEST
│   └── stage4_kit/                 # Stage 4 Bridge A 构建/训练/评测套件、独立事后勘误脚本、只读 demo_test_eval/ 与 MANIFEST
├── examples/
│   ├── inpatient_charts_pathway/   # 100% 公开卫健委路径合成住院病历四方法并排对比样例 (.md)
│   ├── bridge_a_state_supervision/ # 纯本地 CPU 独立构造的 Bridge A 四域时间线与标准状态清单样例 (.json + .md)
│   └── README.md                   # 合成样例阅读指南与合规边界说明
├── public_data/
│   └── route_b_sources/            # 国家卫健委 2019 临床路径、县级规范与 2015 抗菌药指导原则公开原文
├── reports/                        # 脱敏公开论文写作总纲、核心故事线、逐章蓝图及 v1.4.8–v1.4.13 阶段实验报告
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
2. **`1. s5_kit`（35 项测试）**：验证 `v1.4.13` 核心引擎、CDSS 安全规则、公开知识库与结构化事件通道 `B1` 可见性非干扰性质；
3. **`2. stage4_kit`（25 项测试）**：验证 `Bridge A` 四域合成数据构造、泄漏审计、评测指标与只读事后勘误脚本；
4. **`3. stage4_kit/demo_test_eval`（4 项测试）**：验证留出终测开封前预检与统计口径；
5. **`4. colab bootstrap & offline demo smoke check`**：验证 Colab 隐私护栏、零 GPU 检查回报前后视野投影演示、`Bridge A` 四域样本生成与公开知识库提示词整理。

如需在云端直接体验，可点击页面顶部的 **Open in Colab** 徽章运行 [`colab/MedCourse_Colab_Ultra.ipynb`](colab/MedCourse_Colab_Ultra.ipynb)。

---

## 六、隐私保护与 PhysioNet DUA 严正声明

本公开仓库严格遵守临床数据隐私规范与 **PhysioNet Data Use Agreement (DUA)**：
- 仓库仅包含开源代码、确定性临床规则、公开国家卫健委/行业指南纯文本、100% 公开路径或纯虚构合成样例及脱敏研究报告；
- **绝不包含**任何医院原始或去标识病历（`deid_run9*`）、医院统计参数表（`stats_v*.json`）、基于医院统计分布采样的非公开样例，亦**绝不包含**任何 `MIMIC-IV` 原始数据行、受控评测预测 `.jsonl`、API 密钥、服务器地址或本地个人路径；
- 所有合规规则由 [`scripts/sync_from_workspace.py`](scripts/sync_from_workspace.py) 的公开安全门禁在每次校验时自动强制检查。
