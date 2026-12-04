# ACL 2027 Main 逐章写作蓝图与图表规划（MedCourse）

> **本文用途**：这是一份面向 **ACL 2027 Main**（8 页正文 + 不限页数的 Limitations 与 Appendix，ARR 截稿 `2027-01-04`）的**逐章写作施工图**。本文吸收了 20 篇病历合成与评测顶会代表作的“一气呵成”写法经验，把前期实验记录与审核边界整理成“一看就懂、照着就能动笔”的段落提纲、RQ 设问链、精简 2 图 4 表和英文骨架句，既彻底甩掉晦涩黑话、内部代号和冗余数字，又牢牢守住每一条科学严谨底线。
>
> **参考真值与配套文档**：`00_人话总览与术语翻译表.md`、`04_顶会代表作大白话拆解与一气呵成写作借鉴.md`、`05_防御性AI评审逐条拆解与破局应对方案.md`、`论文写作总纲 v1.4.13`、`Stage 4 写作策略与实证汇报指南`、`Stage 4 终测全量归档`、`Astra 第 15 轮审定记录`、`Stage 5 v3.1 确认集、96 次阅读演示与双医师盲评协议`、`43 篇竞品文献逐篇对照`。

---

## 一、论文整体定调与三条写作铁律

### 1.1 论文主次重定型：约 75% 住院病历生成与受控评测主干 + 约 25% 事件流状态监督延伸

参考 20 篇顶会代表作最核心的共性——**全篇只盯死单一主矛盾，每段结尾递钩子、下一段顺手接棒**——写这篇论文时，从头到尾只讲**一句话主线**：

> **住院期间的临床信息是分批到达的；不能指望大模型靠长文记忆去硬猜每个时间点该知道什么，必须在动笔之前，先用确定性程序按分钟算清每个节点“哪些检查已经出结果、哪些还在等、诊断推进到哪一步、每种药是在用还是已停用”。**

但为了杜绝“上下半场强行拼盘”或“宣称同一段代码直接导出而被查源码抓包”，全篇主次必须清晰收敛为**主干（约 75% 篇幅）+ 延伸扩展（约 25% 篇幅）**：

- **论文主干（约 75% 篇幅）：双时间戳可见性切分与状态台账驱动的纵向住院病历生成及受控时间评测**
  - 核心工具是**时间可见性投影器与状态整理器**（`temporal visibility projector and state ledger`，本文未做临床反事实因果识别，不使用容易引起歧义的因果包装）。它分前后两步：第一步按双时间戳做分钟级可见性切分与待回清单（对应内部消融 `Visibility-Only`），第二步再叠加诊断升级与用药/围术期状态台账（完整 `MedCourse`）。把当下允许看见的事实清单喂给写手模型一遍写成，既大幅减少提前剧透与临床安全隐患，又能直接作为受控阅读考卷，拆开诊断“文本是否漏题 / 阅读器是否忠实 / 最终时间正确性”。
- **延伸扩展（约 25% 篇幅）：将同一套状态整理原则独立延伸到真实英文 `MIMIC-IV` 用药时间线的实证探索**
  - 先用“先试后撤”的负向实验讲实话：直接拿 47 例中文合成病历纯文本微调 8B 小模型会在 `MIMIC-IV` 上引发严重过保守，因此我们正式撤回纯文本迁移主张，也**不再让下游实验承担“证明中文合成病历本身有训练价值”的重担**。
  - 随后如实交代代码关系：**遵循同一套时间可见性与状态整理设计原则，针对临床事件流接口在本地 CPU 上独立构造**辅助状态监督任务（并非调用病历生成脚本直接导出，附录补充两套状态规则的语义映射表），在零真实 `MIMIC-IV` 病例入训的前提下，探索其对真实医院复杂药嘱追踪的增益与边界。

### 1.2 英文行文用语铁律：全面淘汰内部代号，改用顶会自解释命名

项目内部为了开发方便留下的批次号、路线代号与代码变量名（如 `Option I`、`Thin-A`、`Route-B-100`、`Property B1`、`cond_P/T/M`、`Stage 4A Batch B`、`Bridge A/B`、`Path A`、`STOPPED`），**绝对不要直接放进 ACL 英文论文正文或主表列名**。全篇统一采用与 `00_人话总览与术语翻译表.md` 和 `04_顶会代表作大白话拆解与一气呵成写作借鉴.md` 完全一致的国际医疗 NLP 通行自解释命名（尤其注意：**外部对照基线是 `Direct` 和 `Day-Prefix`，而原 `TS-Prefix / cond_T` 必须定性为我们第一步的内部消融 `Visibility-Only` [`MedCourse w/o State Ledger`]！**）：

| 顶会英文论文推荐写法（正文与主表） | 中文自然表达 | 对应内部脚本/实验文件代号（仅附录核对） |
|---|---|---|
| `asynchronous clinical events`, `order vs. release timestamps` | 异步临床事件，开单时间 vs 报告可用时间 | `order_ts` / `result_ts` |
| `temporal visibility projector and state ledger`, `structural visibility non-interference` | 时间可见性投影器与状态整理器，结构化事件通道的可见性非干扰性质 | `Property B1`（仅结构化通道） |
| `evidence-gated diagnostic progression`, `medication state ledger` | 诊断随证据逐步升级，确定性用药状态台账 | 诊断状态机 / 用药账本 |
| `Profile-Driven Track` (with `Out-of-KB` cases) / `Pathway-Driven Track` | 宏观画像轨道（含路径库外长尾病例）/ 公开临床路径轨道（126 条卫健委路径） | `Thin-A`（`OOKB`）/ `Route-B-100` |
| `Direct` / `Day-Prefix`（外部基线）；`Visibility-Only`（`MedCourse w/o State Ledger`，内部第一步消融）/ `MedCourse`（完整方法） | 端到端直写 / NHS 2026 风格按天切分 / 仅双时间戳切分（关闭状态台账）/ MedCourse 完整版 | `direct_matched` / `cond_P` / `cond_T`（原 `TS-Prefix`）/ `cond_M` |
| `Full-Narrative SFT Baseline` | 纯合成长文本直接微调对照（负向诊断实验） | `Stage 4A Batch B` |
| `Verified-State Transfer` (`Task-Only` / `+Self-State` / `+Verified-State`) | 原则对齐的事件流状态监督迁移（仅主任务 / 自建状态辅助 / 标准状态辅助） | `Bridge A` (`T-direct` / `T+SelfState` / `M+VerifiedState`) |
| `Free-Text Handoff Probes` (`lab` / `medication` prose) | 自由文本临床交班评测（检验 / 用药交班探针） | `Bridge B` (`lab@320` / `med@512`) |
| `pre-write visibility projection` (vs. `post-hoc semantic revision`) | 写前算清一遍成文（对照所测两种事后语义重写实现） | `structural` 兜底 vs `C1/C2` / 6-Guard |

**额外行文纪律**：
1. 正文不要出现空洞夸张套话（如“全面碾压”、“构建生态”、“彻底杜绝幻觉”），统一用平实克制的学术动词（`outperforms`, `reduces`, `eliminates post-hoc semantic rewrites`）。
2. 正文表格数字统一克制简洁：百分比保留 1 位小数（置信区间保留 2 位小数），F1 保留 3 位小数；**绝不往正文塞 4 位小数、文件校验哈希、集群任务号或脚本大写状态码**。

### 1.3 三条不可逾越的学术边界红线

1. **绝不夹带第二篇论文的内容**：本文只聚焦“单条住院时间线上的写前状态计算、纵贯病历合成与真实医院状态迁移”。诸如“同起点平行分叉病程”、“反事实双世界对比”、“多日动态交互式病房沙盒”全部属于下一篇独立论文，本文正文与未来工作里**一概不写、绝不提前透支**。
2. **开发诊断队列 `Dev-48` 与独立确认队列 `Confirm-48` 严格分家**：前期生成的 `Dev-48`（有效 47 例）曾被用于逐例排错并据此完成 4 处接口小修正，因此论文里 `Dev-48` 只能作为“开发期误差剖析与附录对照”，主表生成结论全部来自冻结引擎全新采样、零重叠的 `Confirm-48`。**绝不允许把两者拼成所谓“96 例主测试集”**。
3. **彻底隔离已废弃的旧版本数据与撤回主张**：严禁混入已作废的 `v0.3.4`（2000 例早期旧版）、早期 187 格 `86.1%` 或输入 token 节省 `-4.9%` 等过时数字；同时在正文坦诚说明，我们已经撤回“仅靠 47 例纯合成中文病历文本微调就能做好真实医院状态跟踪”的早期想法，全部结论仅以冻结版 `v1.4.13` 与标准状态迁移终测为准。

---

## 二、逐章节段落级写作施工图（8 页正文 + Limitations + Appendix）

### 篇幅预算总览（ACL 2027 Main 8 页正文：约 75% 主干 + 约 25% 延伸）

| 章节 | 建议篇幅 | 核心任务 | 配套图表 |
|---|---:|---|---|
| Title + Abstract | 0.35 页 | 一眼亮出核心问题、主干方法与延伸实证结果 | 无 |
| §1 Introduction | 1.10 页 | 临床异步破题、三类失败模式、居中唯一总问题与三项贡献 | Figure 1 |
| §2 Related Work | 0.85 页 | 精炼定位 3 条研究脉络，得体切开 NHS England 与 LLM-CARe | 无 |
| §3 Method | 1.80 页 | 一例外科住院病例贯通四步流水线（拆清 `Visibility-Only` 与 `State Ledger`）、结构化可见性非干扰边界与事件流原则延伸 | Figure 2 |
| §4 Chart Generation & Reading Eval (RQ1–RQ3，主干核心) | 2.15 页 | 按 RQ1–RQ3 汇报 `Confirm-48 v3` 双轨盲评、四类状态机制专项核验、双医师评审（`4–20` 分制）、96 次四臂人工盲审阅读演示与两种事后重写消融 | Table 1, Table 1b, Table 2, Table 4 |
| §5 Downstream Extension on MIMIC-IV (RQ4，约 25% 延伸) | 1.40 页 | 先用纯文本失败立住边界，再报按同一原则独立构造的 `MIMIC-IV` 75 例终测、3 种子与错误分解 | Table 3（含 3 种子小表） |
| §6 Conclusion | 0.35 页 | 简短收束主干贡献与延伸适用范围 | 无 |
| **Limitations + Ethics** | 不占 8 页 | 集中透明披露结构化非干扰残余通道、单种子依赖与算力限制 | 无 |
| **Appendix** | 不占 8 页 | 放 `Dev-48` 全表、探索性全量指标、五类错误分解、两套实现状态规则语义映射表、勘误说明、医生细则与病历样例 | Table A1–A6 |

---

### Title（标题）

保持简洁、具体、不浮夸，直接点出“异步临床可见性 / 时间可见性投影与状态台账 / 纵贯住院病历与状态迁移”：

- **推荐选项 A（最贴合主干+延伸）**：*Project Before Writing: Deterministic Temporal Visibility and State Ledgers for Longitudinal Inpatient Chart Synthesis and Clinical State Tracking*
- **推荐选项 B（更偏医疗 NLP 视角）**：*Modeling Asynchronous Clinical Visibility: From Time-Faithful Inpatient Chart Generation to Verifiable State Supervision*

---

### Abstract（摘要，约 0.25 页）

**写法结构（清爽 5 句式，约 180–210 词）**：
1. **痛点**：住院诊疗是信息分批到达的过程，现有合成病历要么开局剧透未来结果，要么只按天粗暴截断，或者依赖脆弱的事后改稿。
2. **方法（主干）**：我们提出 `MedCourse`，在不接触真实医院个体病历的前提下，先用确定性**时间可见性投影器与状态整理器**按“开单时间 vs 报告可用时间”与医生角色算清每个节点的结构化可见证据（第一步）、诊断进展与用药/围术期台账（第二步），再由写手模型一遍写成整套多角色住院病历（写手零语义重试）。
3. **主干结果**：在独立确认队列 `Confirm-48 v3`、双医师全本与异步片段盲评以及 96 次四臂全人工盲审受控阅读评测上，它显著优于同底座端到端直写，大幅压低安全与时序隐患，并比按天截断大幅减少延迟检查的提前剧透；内部消融进一步拆分了第一步双时间戳切分与第二步状态台账的各自贡献，而两代对照实验表明在我们测试的两种事后重写实现中反而降分。
4. **延伸结果**：作为向真实英文医院数据 `MIMIC-IV` 的延伸探索，我们先实证直接拿中文合成病历纯文本微调会诱发严重过保守，转而遵循同一套时间可见性与状态整理设计原则，面向临床事件流接口独立构造辅助状态监督：在零真实病历入训、测试推理不增加额外上下文或推理轮次的设定下，在留出 `MIMIC-IV` 药嘱 JSON 接口主终点（67 名患者 252 题）上，3 组冻结检查点的 `+Verified-State` 均值同时领先 `Task-Only` 与 `+Self-State`（在更简单的近天花板化验指标上结果混合）。
5. **收尾**：一句克制总结（显式时间可见性投影与状态台账为时间忠实住院病历生成提供了坚实主干，并将同一原则有效延伸到复杂临床用药状态追踪）。

**最容易踩的避坑点**：
- **千万别往摘要塞 `2.41x` 训练耗时或刺眼的 `s44` 掉分细节**，也**绝不写死未实测墙钟的推理耗时倍率**（改为“不增加测试期额外上下文或推理轮次”）。训练耗时、单种子明细与 `+Self-State` 区间边界在 §5 正文和 Limitations 坦诚交代。
- **别把开发集 `Dev-48` 的数字写进摘要冒充终测**：摘要里的生成数字统一留给 `Confirm-48 v3`。

**可直接参考的 5 句式英文 Abstract 骨架**：

> Inpatient care unfolds asynchronously: diagnostic orders and result releases are separated by hours or days, yet existing synthetic record generators either leak future findings upfront, rely on coarse day-level truncation, or apply fragile post-hoc rewriting. We introduce **MedCourse**, a deterministic pre-write projection and state-ledger framework that synthesizes multi-document inpatient charts without accessing real patient notes by separating two mechanisms before writing: minute-level dual-timestamp visibility filtering (`Visibility-Only`) and explicit diagnostic, medication, and perioperative state consolidation (`MedCourse`). On an independent 48-patient confirmation cohort (`Confirm-48`), MedCourse significantly improves end-to-end clinical quality over matched direct generation (`[Confirm-48 Track A score]`), sharply reduces temporal and safety violations (`[Confirm-48 red-line rates]`), and cuts premature disclosure of pending results compared with day-level truncation (`[Confirm-48 leak rate]`), corroborated by blinded dual-physician review and a 96-call four-arm human-adjudicated reading evaluation; two generations of ablations further show that pre-write projection outperforms both post-hoc rewriting implementations we tested. As an extension to real hospital timelines (`MIMIC-IV`), we first show that fine-tuning directly on synthetic Chinese chart prose induces severe over-conservatism, and instead apply the same temporal visibility and state-consolidation principles to construct an independent event-stream auxiliary state-supervision task at zero LLM API cost: conditioned on three frozen checkpoints over the locked `JSON` medication interface (`252` items across `67` held-out patients), `+Verified-State` reaches `76.3%` target accuracy, outperforming both `Task-Only` (`71.0%`, `+5.29` pp) and `+Self-State` (`68.4%`, `+7.94` pp; both Bonferroni-adjusted `97.5%` patient-cluster CIs above zero) without adding extra context or inference passes at test time, while yielding mixed trade-offs on simpler near-ceiling lab endpoints. Together, these results establish explicit temporal visibility and state-ledger design as a practical foundation for faithful inpatient chart synthesis and a transferable principle for complex clinical state tracking.

---

### §1 Introduction（引言，约 1.1 页）

严格吸收顶会四段式节奏（完整中英双语可直接改写范本见 `04_顶会代表作大白话拆解与一气呵成写作借鉴.md` 第 3.2 节，同步落地下述 5 项防抓包修订）：

- **第 1 段（极简重锤开篇 + 临床现实与数据瓶颈）**：第一句直接钉死住院诊疗的异步本质（借鉴 `MedLoCoMo`：`Inpatient clinical care unfolds asynchronously: tests are ordered hours or days before their results arrive.`）。说明整次住院是 10 类连续多角色文书的接力，背后有双时间轴滞后、诊断随证据升级、用药启停台账与分钟级角色视野四条病房铁律；点明真实病历卡在隐私合规，而直接截真实病历前半段常带事后总结口吻造成隐式漏题。
- **第 2 段（戳破现有三类失败模式 + 段尾单拎唯一总问题）**：用“一刀切三类失败模式”收束现有路线——① 全知直写（把第 3 天病理倒灌进第 1 天入院记录）；② 粗粒度按天切片（忽略开单与回报时间差、同日分钟边界与出院小结，直接呼应 `NHS England` 的公开局限）；③ 事后多轮审校重写（借 `FIND` 与 `MediEval` 说明长文数值漏检，加上在我们实测的两种事后重写实现中反而因误伤与断链导致质量下降）。段尾单拎一句斜体唯一总问题：“**能否在不接触任何真实医院病历原文的前提下，在每篇文书动笔前用确定性时间可见性投影与状态台账算清这一分钟医生能看到什么，既合成时间不穿帮的整套住院病历与受控阅读考卷，又将同一套状态整理原则延伸到真实医院时间线追踪？**”
- **第 3 段（顺理成章推出 MedCourse 方法 + 锚定 Figure 1）**：直接回应总问题，用清晰四步讲透零真实原文双轨先验（宏观脱敏画像 + 126 条卫健委公开临床路径 `99.3%` 溯源）、全局强类型剧本与源头规划核验、**两层写前投影与状态整理机制**（第一步 `Visibility-Only` 双时间戳分钟切分 + 第二步 `State Ledger` 诊断/用药/围术期台账，附 15 项针对结构化事件通道的测试验证）以及写手零语义重试一遍成文；并用一句自然转折带出约 25% 的延伸扩展——直接拿中文长病历微调会过保守翻车，按同一原则面向事件流接口独立构造标准状态账本即可迁移到真实 `MIMIC-IV` 药嘱追踪。
- **第 4 段（亮出核心结果、诚实边界与 3 条干脆贡献）**：简短报出 `Confirm-48 v3`（48/48 已交付、待回填盲评与人工核验）与 `MIMIC-IV` 主终点核心数字，提前点出第一步双时间戳切分拿下防剧透大头、第二步台账聚焦围术期/停复药/诊断升级，以及简单化验天花板，收束为 3 条每条不超过 3 行的贡献标签（`Pre-Write Visibility & State-Ledger Architecture` / `Controlled Mechanism & Reading Disentanglement` / `Honest Failure Diagnosis & Principle-Aligned MIMIC-IV Extension`）。

**最容易踩的避坑点**：
- 不要把“按时间切事件前缀”包装成首创，要给 `NHS England` 留出得体边界。
- 不要一上来同时喊五六个并列口号，始终死咬“异步可见性必须写前算清”这一根主矛盾。

---

### §2 Related Work（相关工作，约 0.85 页）

不把 43 篇文献写成读书笔记流水账，只按 **3 个紧扣本文问题的小节**精准归拢（每小节引 5–8 篇核心顶会/顶刊论文）：

1. **§2.1 临床病历合成：从单篇静态笔记到纵向连续病程**
   - 单篇与静态档案：`LLM-CARe`（ICLR 2026）、`Patient-Zero`（EMNLP 2026）、`RareSyn`（EMNLP 2025）、`Term2Note`（arXiv 2026，差分隐私微调仍被医师盲审检出 `55%` 严重临床硬伤）、`Asclepius`（ACL 2024）。共性缺口是缺乏跨日住院演进与异步检查滞后。
   - 纵向文本与结构化轨迹：`DualAlign`（ACL 2026 Findings，仅单一病种、无全局规划器、纯合成 F1 仅 `0.47`）、`Synthetic Hospital`（每次就诊仅 1 篇静态笔记）、`NHS England Pipeline`（最相近的纵向住院笔记参照）、`EHRWorld`（纯结构化且起始状态直接注入全部出院诊断）、`DOME`（NAACL 2025，开放域全知叙事记忆，无未回报信息隔离）。
2. **§2.2 事后审校局限与临床安全一致性评测**
   - 借 `FIND`（ACL 2026 Findings，长文数值矛盾检测召回率仅 `7%–11%`）、`MediEval`（ACL 2026 Main，`20.5%–46.7%` 幻觉背书率）、`Coogee`（事后过滤后仍有 `35%` 被规则医生否决）与 `PIC-Bench`（NeurIPS 2025，受控长文未授权幻觉率超 `70%`），说明为什么不能指望“先瞎写再靠大模型查错改稿”。
   - 评测借鉴 `CliCARE`（AAAI 2026，医师校准 LLM 评委）与 `CREOLA`（npj Digit. Med. 2025，按临床伤害后果定义重大红线）。
3. **§2.3 合成医疗数据的下游迁移（TSTR）与时间状态跟踪**
   - 结合 14 篇下游验证调研的规律：取得正向迁移的工作要么靠万级以上同格式对齐（`NoteChat`, `MedSynth`, `Coogee`），要么专门派生任务对齐的监督样本（`LLM-CARe`, `Asclepius`, `MedS3`）；百例级别的纵向笔记基准（`NHS England` 70 例、`PatientSim` 170 例）主要定位于受控评测。这自然铺垫了 §5 为何先检验纯文本微调失败，再转向按同一套时间状态原则独立构造的标准状态监督。

**可直接参考的英文边界示范段（得体切割 NHS England 与 LLM-CARe）**：

> Closest to our longitudinal setting is the **NHS England pipeline** (2026), which already introduces a two-stage design that outlines inpatient events and conditions each clinical note on a chronological prefix of prior events. We do not claim chronological prefix slicing itself as our novelty; rather, we target four gaps explicitly left open in that work: (i) separating order and result-release timestamps alongside intra-day role boundaries (e.g., preventing operative notes from absorbing post-anesthesia recovery findings); (ii) modeling evidence-gated diagnostic updates from working impressions to confirmed diagnoses while masking unreleased staging terms; (iii) maintaining a deterministic medication lifecycle and arithmetic ledger through a complete discharge summary (omitted by the NHS pipeline); and (iv) pairing blinded quantitative ablations with an independent event-stream state-tracking extension on real hospital data. Compared with **LLM-CARe** (ICLR 2026), which generates single static four-field records and relies on three-stage post-hoc cyclic refinement (`2.8x` runtime overhead), MedCourse operates over full multi-document hospital stays and replaces post-hoc semantic editing with deterministic pre-write projection—a choice directly supported by both post-hoc rewriting implementations we tested.

---

### §3 Method（方法，约 1.80 页）

借鉴 `Synthetic Hospital` 与 `RareSyn` 的两大杀手锏：**① 用一例带延迟血培养与围术期抗凝暂停的真实感外科住院病例贯通全章（Running Example）；② 每个模块配一句真实病房翻车反例；③ 工程校验规则、JSON 字段名与完整提示词全部下沉附录，正文只留 1 个极简投影公式。**

- **开章过渡钩子**：承接前文，点明既然按天粗切挡不住异步和同日串台、在我们实测的两种事后重写实现里又越改越碎，就必须把时间忠实性前移到动笔之前，把“确定性时间投影与状态整理”和“概率性临床叙事”彻底分开（可直接参考 `04` 过渡 1 英文段）。
- **§3.1 问题定义与结构化事件通道的可见性非干扰性质（`Structural Visibility Non-Interference`）**
  - 一句话交代全局住院剧本 $S$（患者基线、带开单与回报双时间戳的检查流、诊断演变计划、药物启停暂停区间、手术与麻醉复苏分钟链）。
  - 给出全篇唯一的核心投影公式：在写作时刻 $t$ 与医生角色 $r$ 下，确定性**时间可见性投影器与状态整理器** $\Pi_{t,r}(S)$ 将全局剧本映射为当下允许看见的结构化视图——四类互斥异步证据、当前诊断断言状态、当前药物与围术期算术台账。
  - **收准非干扰保证范围（绝不写成全提示词字节级定理）**：明确表述为**结构化事件通道的可见性非干扰性质**——只要两份住院剧本在当前节点 $(t, r)$ 之前允许看见的结构化字段一致，无论未出炉的检查值、后续诊断分期、未来药嘱、未开始手术字段或早中期实际住院天数（不含出院前一日的待闭环提醒触发）怎么改，投影出来的结构化事件视图严格零未来依赖（经 15 项单元测试核验，其中 9 项直测字节级非干扰与精确分钟边界，6 项核验契约对称与围术期绑定）。同时主动说清残余通道：上游规划器生成的自由文本日级床旁观测（`daily_states`）、鉴别诊断依据与前序已写出的历史文书属于未受硬屏蔽的残余通道（主要靠启发式正则清洗兜底），这与实测中约 `5.9%` 的残余提前暴露完全自洽。
- **§3.2 零真实住院原文的四步流水线（沿同一外科病例逐步走完）**
  - **步骤 1（双轨零真病历先验）**：`Profile-Driven Track`（宏观脱敏人口画像，不含医院原文，天然覆盖路径库外长尾病种）+ `Pathway-Driven Track`（从国家卫健委公开文件整理的 **126** 条标准临床路径与抗菌药原则，句级原文可溯源率 **99.3%**）。
  - **步骤 2（全局强类型剧本规划与源头逻辑校验重排）**：用 `deepseek-v4-pro`（低思考模式）规划整次住院剧本，在源头核验手术/麻醉/复苏分钟时刻严格单调、定量指标字典与抗栓停药窗口完整；不合格的剧本由规划器自动重排（如 `Confirm-48 v3` 48 例共耗 `141` 次规划调用、全部通过源头检验），把逻辑硬伤拦在写作之前。
  - **步骤 3（核心两层机制：时间可见性投影器 + 状态整理台账）**：用 3 项具体机制配合病房反例讲透，并清楚拆分出两层以便 §4 消融：
    1. **第一步——双时间戳分钟级可见性切分（对应内部消融 `Visibility-Only`）**：在 `开单时间 <= 当前时间 < 报告可用时间` 内，只露出“已开单待回报”，隐藏数值、结论及出院未回终态标记；
    2. **第二步——状态整理台账（`State Ledger`，在 `Visibility-Only` 之上补齐三块）**：① **诊断随证据逐步升级**（确认检查未回报前只写“疑似/待查”并遮蔽病理分期等超前词，报告回报后立刻触发升级）；② **确定性用药状态台账**（自动记账每种药此刻处于启用、围术期暂停、恢复、停用还是出院带药，算清净用药天数与抗栓停复间隔）；③ **同日分钟角色隔离与出院待回闭环**（按分钟隔离查房、术前、手术、麻醉复苏与术后首程，如手术记录截止于手术结束分钟，绝不混入复苏室拔管）。顺带一句话交代冻结版 `v1.4.13` 基于开发集排错完成了 4 处接口小修正，全部 **35** 项自动化单测通过。
  - **步骤 4（写手单遍成文 + 极简结构兜底，零语义重试）**：用 `deepseek-flash` 单遍生成自然临床文书，只在出现空稿、断章或思维链外泄等格式故障时自动补跑，彻底取消事后语义审校与正则改稿（顺手用病房反例点明原因：例如骨科查体“Neer征阴性”曾被正则误杀成骨折“Neer分型”）。清晰区分成本：规划阶段有源头重试，写手阶段在 `Dev-48` 与 `Confirm-48 v3` 上均实现 **0 次语义重试、全量成文交付**。
- **§3.3 从住院病历到临床事件流的原则延伸（配套 Figure 2，约 0.25 页）**
  - 坦诚且顺畅地铺垫 §5 延伸部分：步骤 3 体现的“双时间戳可见性切分 + 动态状态台账”设计原则，不局限于中文病历写作。针对真实医院结构化事件流接口（`MIMIC-IV`），我们**遵循同一套设计原则在本地 CPU 上独立构造**了事件流辅助状态监督任务（明确说明与病历投影代码零互相调用、各自独立实现，附录 F 给出两套状态规则的语义映射表），零大模型 API 费用探索其对 8B 小模型追踪复杂药嘱的帮助。

---

### §4 Chart Generation & Controlled Reading Evaluation（主干实证：RQ1–RQ3，约 2.15 页）

**告别项目编年史，直接用审稿人脑中的 3 个递进问题（RQ1 -> RQ2 -> RQ3）组织全章**（过渡英文段可直接参考 `04` 过渡 2）：

- **§4.1 评测设置、公平双轨与裁判小规模功能校验**
  - **外部基线 vs 内部消融清晰分层**：
    - **外部对照基线**：`Direct`（端到端同底座强模型直写，无外部剧本，原 `direct_matched`）与 `Day-Prefix`（共享同一剧本、复现英国 NHS 2026 风格的按天切分基线，原 `cond_P`）；
    - **内部第一步消融**：**`Visibility-Only`**（即 `MedCourse w/o State Ledger`，原 `TS-Prefix / cond_T`——开启我们方法第一步的双时间戳分钟级切分 + 待回报清单，仅关闭第二步状态整理台账）；
    - **完整方法**：`MedCourse`（第一步双时间戳切分 + 第二步状态整理台账，原 `cond_M`）。
  - **为什么分两条盲评赛道**：端到端赛道（不给参考时间表，盲比 `Direct` vs `MedCourse`）避免拿外部时间表去冤枉自由生成模型；固定剧本赛道（附客观时间表，并排盲比 `Day-Prefix` vs `Visibility-Only` vs `MedCourse`）精确剥离第一步切分与第二步台账的各自贡献。借鉴 `CREOLA` 的临床风险视角，一句话点明三类严重红线（`O` 遗漏 / `T` 时序冲突 / `S` 治疗安全）对应可能改变诊疗决策的重大临床风险。
  - **队列隔离、最新进度与裁判功能校验**：明确说明前期 `Dev-48`（47 例有效）仅作开发诊断并放附录；独立确认队列 **`Confirm-48 v3` 已于 `2026-12-04` 晚完成 `48/48` 全交付**（L2 规划 141 次调用、L3 写手四臂均 0 语义重试，全套 4 臂错峰总开销不到 **30 元人民币**：`Dev-48` 实付 `29.6` 元，`Confirm-48 v3` 即时实扣 `28.1` 元），待跑完后置自动盲评与人工核验后回填本章主表。独立自动裁判在正式上岗前通过 6 例人工注入缺陷 + 2 例易误判合规病例完成**小规模功能校验（sanity check：`6/6` 检出、`0/2` 误报）**，不夸大为完备统计验证，真正临床效度交由双医师盲评核验。
- **§4.2 RQ1：无外部时间表下，MedCourse 比强模型直写更安全、更自洽吗？（Table 2 Panel A）**
  - 汇报 `Confirm-48 v3` 端到端盲评结果（开发集参考：`83.9 vs 77.0, p = 0.008`，严重安全红线 `4.3% vs 19.1%`，时序红线 `34.0% vs 63.8%`，丙级差病案 `8.5% vs 42.6%`，路径库外长尾 `4/4` 全胜；主表回填 `Confirm-48 v3`）。
  - 紧跟**双医师全本盲评验证（Stage 5 v3.1 Task 1）**：2 名执业医师先用 2 例开发集病例试评定标，再背对背盲评 `Confirm-48 v3` 12 对全本病历（`Direct` vs `MedCourse`，共 24 份），**彻底移除 M 的 Layer-2 剧本参考卡**（仅凭患者宏观画像与病案内部自洽性评判）；评分统一采用 **`1–5` 分 × 4 维 = `4–20` 总分**（绝不换算至 0–100 或其他旧量表），先报裁决前医师间线性加权 $\kappa$、精确/`±1` 一致率与原始列联表，再报整体偏好、四维均分与 `R1/R2/R3` 红线。
- **§4.3 RQ2：第一步切分与第二步状态台账各自贡献了什么？为什么放弃所测事后重写？（Table 1, Table 1b & Table 4）**
  - **固定剧本三臂阶梯（Table 1）**：重点呈现 `Day-Prefix -> Visibility-Only -> MedCourse` 的分层增益——我们第一步的双时间戳分钟级切分（`Visibility-Only`）拿下了防剧透的绝大部分收益（开发集 `339` 个异步事件提前泄露率从外部按天基线 `Day-Prefix` 的 `75.5%` 断崖降至 `5.9%`，总分 `+17.6` 至 `+18.5` 分，`47 胜 0 负, p < 0.001`；主表回填 `Confirm-48 v3` 并附双医师 Task 2 唯一固定 12 例两阶段盲评一致率）。
  - **诚实拆清第二步状态台账的专项增量（增列 Table 1b：`MedCourse` vs `Visibility-Only` 四类状态机制专项核验）**：大方承认在开发集总体均分上 `MedCourse` 只比 `Visibility-Only` 高出温和的 `+0.9` 分（`p = 0.27`），单事件泄露率同为 `5.9%`；真正把第二步状态台账价值亮出来的，是**围术期角色越界、停复药窗口、未确认病理分期/诊断升级与未来检查泄露/出院待回闭环**四类机制专项核验——在 `2026-12-04` 晚刚完成 `48/48` 全交付的 `Confirm-48 v3` 上，规则硬审计初筛已显出清晰信号（外科围术期边界合规率 **`82.4%` vs `64.7%` vs `41.2%`**，未来检查泄露 **`20.8%` vs `27.1%` vs `100.0%`**，药嘱合规 `100.0%` vs `97.9%` vs `95.8%`，全项零告警 **`75.0%` vs `68.8%` vs `0.0%`**），待跑完后置盲评与专项人工核验后正式回填 Table 1b。
  - **双医师 Task 2 异步片段盲评（Stage 5 v3.1）**：使用与 Part B 阅读演示唯一固定的 **12 例**独立患者事件簇（精确 6 院内同日 + 6 跨日，6 宏观画像 + 6 公开路径）× 3 臂（`Day-Prefix / Visibility-Only / MedCourse`，共 36 组 / 72 篇），严格两阶段隔离呈现（Stage 2a $t^-$ 屏隐去真实 `finding` 评越界泄露，锁定后 Stage 2b $t^+$ 屏释放真实 `finding` 评准确吸收与衔接质量），采用硬性 `3,000` 字符截断规则并报告可评率与 `not_assessable` 上下界。
  - **两代事后重写负向消融（Table 4）**：收敛表述为“**在我们测试的两种事后重写实现中反而降分**”（不否定全部迭代修订范式）——① 第一代全档审校改写（`v1.2 C1/C2`）交付率跌至 `72.9%`，盲评 `6 胜 / 12 负`（`-1.7` 分）败给零编辑臂，去掉后在未见集 `100%` 交付并以 `15 胜 / 3 负`（`p = 0.008`）胜出；② 第二代 6 项正则重写（`v1.4.8`，17 对病案）盲评 `81.9 vs 83.8`（`0 胜 / 8 负 / 9 平`, `p = 0.008`）显著败给零语义重试臂。同时在 Table 4 清晰区分 L2 规划源头重试与 L3 写手零语义重试。
- **§4.4 RQ3：合成病历真能当受控阅读评测考卷吗？（Table 2 Panel B，全面同步 Stage 5 v3.1）**
  - 按最新冻结的 **Stage 5 v3.1 协议**写清：从 `Confirm-48 v3` 源元数据中无交付条件盲选 **12 名独立患者**（精确 6 院内同日 + 6 跨日，6 `Profile-Driven` + 6 `Pathway-Driven`，每人 1 项明确延迟检查），让固定本地未微调阅读模型（`Base Qwen3-8B`）在“回报前 $t^-$”与“回报后 $t^+$”2 个切点上阅读同一份剧本的 **全部 4 种渲染文本**：**`Day-Prefix`、`Visibility-Only`、`MedCourse`、以及遵循完全相同可见性规则的确定性忠实参考模板（`Faithful Template`）**（`12 例 × 4 臂 × 2 切点 = 96 次阅读调用`），正文直接呈现全部四臂，并通过 64 位匿名哈希执行 **100% 匿名人工盲审裁定**（自动正则仅留作辅助诊断参考）。
  - **拆分报告三层诊断指标**：① **渲染文本是否漏题**（Text-level leakage / omission）；② **阅读器是否忠实于所见文本**（Reader faithfulness to visible text）；③ **最终时间正确性**（End-to-end temporal accuracy，含 $L^-$、$C^+$ 与双切点配对全对率）。
  - **严守边界（绝不对未纳入人工盲评的忠实模板做自然度外推）**：独立统计单元是 **12 名独立患者**（绝不吹成 96 个独立样本）；`MedCourse` 不必在纯事实分上硬赢确定性忠实模板，而所有关于临床叙述质量的人类盲评结论严格限定于实际接受双医师盲评的方法臂之间，**绝不对未纳入人工盲评的 `Faithful Template` 做任何叙述自然度优劣断言**。

**最容易踩的避坑点**：
- 不要把 `Direct` 塞进 96 次同一剧本阅读对比（它用的是独立生成的随机时间线，跟固定剧本的特定检查对不上号）。
- 不要在 Table 1 并排堆“含并列第一”“平均名次”“胜负平”三套等价排名列。
- 严格对齐 Stage 5 v3.1 协议：96 次四臂全人工盲审 + `4–20` 分量表（无 Layer-2 参考卡），不再使用任何旧版三臂正则或旧量表口径！

---

### §5 Downstream Extension on MIMIC-IV（延伸扩展：RQ4，约 1.40 页 / 25% 实证篇幅）

本节定位非常清爽——**不再承担“证明中文合成病历本身有训练价值”的重担**，而是把前面沉淀下来的“双时间戳可见性切分 + 动态药嘱台账”设计原则，延伸检验到真实英文医院事件流 `MIMIC-IV` 上（RQ4）：

- **§5.1 先试后撤：为什么直接拿合成病历纯文本微调会翻车（Table 3 Panel A）**
  - 一上来直面审稿人最自然的直觉——我们**先实测了**直接用 47 例中文合成住院病历微调 `Qwen3-8B`（3 颗种子）。结果在真实英文 `MIMIC-IV` 上引发严重“盲目喊待回”：结果明明已经正式发布，模型仍有 **`26/100`（`26.0%`）** 错判为待回（`Visibility-Only` 纯文本对照仅 `1.7%`，未微调基座 `0%`），JSON 化验配对跌至 `66.3%`（基座 `98.0%`）；即便彻底去掉 JSON 和引用门槛，在自由文本化验交班 `lab@320` 上依然暴跌至 **`72.7%`**（`Visibility-Only` 对照 `92.7%`，基座 `98.0%`）。
  - 谨慎解读原因：我们观察到合成病历中高频出现的防剧透待回措辞与该过保守现象高度相关（**明确表述为相关性观察，不宣称已排他证实唯一因果**）。无论机制如何，实测已清楚否定了小样本纯中文长文直接微调跨语言迁移的路径，因此我们正式撤回该主张，转而检验按同一设计原则独立构造的结构化事件流状态监督。

**可直接参考的 §5 开头英文过渡段**：

> Rather than claiming direct fine-tuning utility from synthetic Chinese chart prose—which we empirically test first and find induces severe over-conservatism on real `MIMIC-IV` timelines (pushing post-release false-pending errors to `26/100` and dropping free-text lab handoff value accuracy to `72.7%` vs. `92.7%` for the visibility-only prose baseline and `98.0%` for the untuned base model; an over-conservatism pattern correlated with frequent pending-status phrasing in the synthetic notes)—we withdraw full-narrative prose transfer and instead test a narrower extension. Following the **same temporal visibility and state-consolidation principles**, we independently construct a narrative-free event-stream auxiliary state-supervision task on local CPU at zero LLM API cost (with a full rule-mapping table to the chart projector in Appendix F), enabling a controlled three-arm comparison (`Task-Only` vs. `+Self-State` vs. `+Verified-State`) over identical primary tasks.

- **§5.2 实验设置、测前锁定口径与训练算力透明披露**
  - **独立构造与控制变量三臂**：遵循同一时间可见性与药嘱状态归约原则，针对临床事件流接口独立生成 240 条纯合成结构化轨迹、880 道时间敏感主任务与 235 条中文回放（与 `v10_event_projector.py` 代码零互相调用）。三组微调臂共享完全相同的主任务与回放，唯一区别是中间状态监督：`Task-Only`（`T-direct`）不加辅助状态；`+Self-State`（`T+SelfState`）在对齐的 1,194 个位置填入基座模型自己猜的状态；`+Verified-State`（`M+VerifiedState`）在相同位置填入确定性规则算准的标准状态。全程零 `MIMIC-IV` 患者入训，测试推理不增加额外上下文或推理轮次。
  - **开发集到终测的诚实衔接**：交代清楚原开发集 6 项联合零容忍门槛下首个种子通过 `4/6`（原判定永久保留，不靠改门槛硬过），且开发集药嘱均值呈正向趋势但置信区间尚跨零；为防止开发集过拟合，我们在看完开发集后、但接触留出测试集之前，锁定了“JSON 药嘱状态跟踪接口”作为唯一确认主终点（要求 `+Verified-State` 3 颗冻结检查点的等权均值同时显著高于 `Task-Only` 与 `+Self-State`，采用 10,000 次患者聚类重采样与 Bonferroni 校正双侧 `97.5%` 置信区间），并在 75 名零重叠独立 `MIMIC-IV demo_test` 患者（其中 `67` 名患者贡献 `252` 道药嘱题）上一次性只读跑完。
  - **Training Details（收准 `+Self-State` 归因与推理开销表述）**：

**可直接参考的 Training Details 英文示范段**：

> Because `+Verified-State` and `+Self-State` include `1,194` auxiliary state-snapshot targets during 1-epoch QLoRA fine-tuning, they use more supervised tokens and offline wall-clock time on a single RTX 3090 (`~93` min / `407k` tokens for `+Verified-State` and `~94` min / `416k` tokens for `+Self-State`, i.e., `2.41x` wall time and `4.37x` supervised tokens relative to `~39` min / `93k` tokens for `Task-Only`), while **adding no extra context or inference passes at test time** (we do not report a measured production latency ratio). We therefore make no compute-matched efficiency claim against `Task-Only`. Under a comparable auxiliary budget, `+Verified-State` significantly outperforms our implementation of `+Self-State` (`+7.94` pp, `97.5%` CI `[+2.99, +13.39]`); however, because the difference between `+Self-State` and `Task-Only` itself spans zero (`-2.65` pp, `97.5%` CI `[-7.47, +1.79]`), we cannot claim to have completely disentangled extra supervision volume from label quality.

- **§5.3 独立 `MIMIC-IV demo_test`（75 名患者）条件性结果、单种子拆解与事后错误分解（Table 3 Panel B + Table 3b）**
  - **锁定主终点（条件于 3 组冻结检查点与 JSON 药嘱接口）**：在 `252` 道留出药嘱题（`67` 名患者）上，`+Verified-State` 三组冻结检查点均值达到 **`76.3%`（±2.2%）**，高于 `+Self-State`（`68.4% ± 4.1%`，`+7.94` 个百分点，`97.5% CI [+2.99, +13.39]`）和 `Task-Only`（`71.0% ± 11.3%`，`+5.29` 个百分点，`97.5% CI [+1.69, +8.98]`），大幅领先未微调基座（`53.2%`）。在最考验跨时刻状态切换的**同药旧单停用兼新单重开（`same_drug`, 30 题）**探索性子集上，`+Verified-State` 达 **`64.4%`**，在 `3/3` 颗种子上全部领先 `Task-Only`（`47.8%`）与 `+Self-State`（`44.5%`）。
  - **主动摆出 3 颗种子明细并补做五类事后错误分解（不藏 `s44`、不叫“防止训练崩溃”）**：正文紧跟 Table 3b 展示单种子得分及 `raw_valid_json / schema_valid`（`+Verified-State`：`77.4% / 73.8% / 77.8%`，schema 合规 `88.1% / 89.3% / 87.3%`；`Task-Only`：`77.4% / 77.8% / 57.9%`，其中 `s44` 的原始 JSON 语法合格率仍有 **`97.2%`**，掉分主要来自 **schema 合规率跌至 `61.5%`** 与停药判断滑落至 `54.0%`；`+Self-State`：`63.9% / 69.4% / 71.8%`）。坦诚交代均值领先 `Task-Only` 高度受 `s44` 拉动，**不把较低观测离散度说成“防止训练崩溃”**；同时规划对已存 Stage 4 预测文件执行零重训的**五类事后错误分解（JSON 语法 / schema 合规 / 引用 ID / 状态语义 / 截顶）**，精确交代各臂与 `s44` 的真实失败结构。
  - **主动替审稿人拆解其余探索性指标（4 条清晰机理）**：
    1. **简单单项化验撞天花板**：`JSON mimic_lab`（`98.5%–99.0%`）与自由文本 `lab@320`（`96.5%–97.3%`）三组微调都接近满分，且全部 `9/9` 微调模型把发布后假待回清零（`0/285`），无进一步拉距空间；
    2. **自建状态与预算边界**：在相近辅助预算下，`+Verified-State` 显著高于本研究实现的 `+Self-State`（`+7.94 pp`），而 `+Self-State` 相对 `Task-Only` 的 `-2.65 pp` 区间跨零（`[-7.47, +1.79]`），说明噪声自建标签未能把额外预算转化为净收益，但也暂不宣称已完全分离监督量与标签质量；
    3. **自由文本先验与 512 token 截顶**：在自由文本药嘱交班 `med@512` 上（`+Verified-State 89.6%` vs `Task-Only 86.9%` vs `+Self-State 85.7%`），基座本身已有 `86.5%`，且各组在 `512` token 上限截顶 `34–81` 次，稀释了组间差距（仅对 `+Self-State` 的 `97.5%` 区间不跨零，且同药重开子集在自由文本下未复现优势）；
    4. **`panel_state` 输在长列表严苛格式，而非临床语义**：`+Verified-State` 的临床语义软分（`0.878` vs `0.842 / 0.834`）和完全正确划分率（`30.8%`）均居全部组最高，但单轮输出 8–18 项互斥 JSON 列表的格式合规率略低（`51.3%` vs `+Self-State 56.7%`），拉低了严格 F1（`0.479` vs `0.500`）。另附开发阶段中文评测 `CMB-Clin`（74 题）未观察到退化（`0.173 vs Base 0.137`）。

**最容易踩的避坑点**：
- 绝不把自由文本交班（原 `Bridge B`）说成“第二个独立医院验证集”——它复用同一批 75 名患者，只是相关联的另一种输出视角。
- 绝不把“置信区间跨零”说成“证明等价或非劣”。

---

### §6 Conclusion（结论，约 0.35 页）与 Limitations（单列章节）

- **Conclusion**：2 段收尾。第 1 段重申一根主线（动笔前用确定性程序计算时间可见性与临床状态，同时支撑时间忠实的多文书住院病历合成与低成本真实医院药嘱状态迁移）；第 2 段克制点出适用场景（在跨时刻状态维护复杂的任务上收益最清晰，简单单项任务已趋于饱和）。
- **Limitations（单列不占 8 页正文）**：把生成端与下游端全部边界自然流畅地交代清楚，全面守住审核红线而不写成生硬法条。

**可直接参考的英文 Limitations 稳妥示范段**：

> **Chart Generation Limitations.** First, our visibility non-interference tests cover structured event channels (unreleased structured exam findings, future diagnoses/staging, future orders, future surgical fields, and early/mid-stay length-of-stay prior to the pre-discharge closure trigger); upstream free-text fields—such as day-level bedside observations (`daily_states`), differential rationales, and prior generated notes—remain residual channels relying on heuristic filtering rather than formal hard isolation, consistent with the residual premature exposure observed in evaluation. Second, long multi-day stays still face mild compression loss in discharge summaries, where detailed taper schedules or oxygen parameters may be abbreviated, and while our L3 writer runs with zero semantic retries, upstream L2 clinical planning still requires source-level validation retries. Third, our generated cohorts focus on adult internal medicine and elective surgery in Chinese, and our automated judge calibration (`6/6` detection, `0/2` false positives) serves only as a small-scale sanity check rather than exhaustive statistical validation; extending to pediatrics, ICU trajectories, and additional languages requires dedicated pathway curation and physician validation.
>
> **Downstream Transfer Limitations.** On `MIMIC-IV`, the event-stream auxiliary supervision task is constructed independently following the same temporal visibility and state-consolidation principles rather than exported from the Chinese chart projector code. Our primary medication endpoint was finalized as a post-development extension locked prior to held-out test access over the `JSON` medication interface (`252` items across `67` patients); this does not alter the original development status where the initial six-gate conjunctive checklist met `4/6` criteria and the development comparison remained inconclusive. Because our `97.5%` patient-cluster bootstrap intervals condition on three frozen checkpoints per arm, they quantify patient-sampling uncertainty rather than variability across future random training runs. In particular, the mean advantage of `+Verified-State` over `Task-Only` depends materially on a low-performing `Task-Only` checkpoint (`s44`, where raw JSON syntax remained `97.2%` while schema compliance dropped to `61.5%`); we therefore report lower observed dispersion across these three frozen checkpoints without claiming prevention of training collapse. Furthermore, the held-out `MIMIC-IV` demo cohort is modest (`75` patients), free-text handoff views reuse the same patients rather than forming an independent cohort, and exploratory endpoints (`panel_state`, near-ceiling lab tasks, and free-text medication handoffs) yielded mixed trade-offs. Because auxiliary state supervision increases offline training tokens (`4.37x`) and wall time (`2.41x`), and because `+Self-State - Task-Only` spans zero (`-2.65` pp, `97.5%` CI `[-7.47, +1.79]`), we neither claim compute-matched efficiency nor claim to have completely disentangled supervision volume from label quality; we also note that we add no extra context or inference passes at test time without claiming a measured production latency benchmark. Finally, strict patient-disjoint splitting prevents overlap with our training and development data but cannot rule out prior exposure of public `MIMIC-IV` records during base-model pretraining, and our `CMB-Clin` check provides development-phase non-degradation reference rather than held-out clinical safety certification.

---

### Appendix（附录规划，不占正文页数）

正文保持极度清爽，所有工程细节与全量数据下沉至 6 节附录：
- **Appendix A**：`Dev-48`（有效 47 例）开发诊断全量表、双轨拆分表与 `v1.4.13` 针对 5 例错例的 4 处接口修正回归前后对照，以及 `Confirm-48 v3` L2 规划与 L3 写手分层算力账单。
- **Appendix B**：`MIMIC-IV demo_test` 全量次要/探索性指标表、完整 3 种子明细（含 `raw_valid_json` / `schema_valid`）、**对已存预测的五类事后错误分解（JSON 语法 / schema / 引用 ID / 状态语义 / 截顶）**、自由文本交班输出截顶统计、微生物明细与 `CMB-Clin` 开发对照。
- **Appendix C（必含透明勘误披露）**：公开交代已冻结评估脚本的两处非主终点小瑕疵——（1）开发阶段合成中文微生物验证集里，英文字符清洗正则会洗掉中文菌名（核对原始输出 9 个模型均全对，且英文 `MIMIC-IV` 不受影响）；（2）冻结分析脚本在计算 `JSON lab` 两个探索性子指标（语义配对与事前误报率）的区间时误读了未写入字段导致无效零值，我们保留原始冻结代码与输出不变，另附独立可复现的只读复算脚本与结果（修正后两组子指标同样跨零，且已锁定的药嘱主终点完全不受影响）。
- **Appendix D**：**`96` 次四臂受控阅读演示（`12` 例 × `4` 同剧本臂：`Day-Prefix / Visibility-Only / MedCourse / Faithful Template` × `2` 切点 + 100% 匿名哈希人工盲审）** 的选取规则、确定性忠实模板字段对齐说明、三层诊断拆分（渲染文本漏题 / 阅读器忠实度 / 最终时间正确性）与完整结果表。
- **Appendix E**：双医师盲评协议（Stage 5 v3.1）、2 例试评记录、裁决前线性加权 $\kappa$、原始列联表、Task 1 **`1–5` 分 × 4 维 = `4–20` 总分**（无 Layer-2 参考卡）逐维度明细，以及 Task 2 唯一固定 12 例两阶段 3,000 字硬截断与 `not_assessable` 上下界表。
- **Appendix F**：典型完整住院病历脱敏样例（红绿高亮延迟检查汇报前后的叙事切换）、内部代码代号映射表、结构化非干扰通道 vs 自由文本残余通道边界表，以及 **《两套实现（`v10_event_projector.py` vs `bridge_a_builder.py`）状态规则语义映射表》**（清晰对照共同遵守的时间可见性与药嘱归约原则，以及各自独有的诊断/围术期 vs 同药多实例订单链/并发化验面板规则）。

**可直接参考的英文 Appendix 勘误披露示范段**：

> Post-run auditing identified two extraction errors in the frozen exploratory `JSON lab` bootstrap script: it queried an unwritten row-level false-claim key and an incorrect pre-release semantic-correctness key, yielding invalid zero-valued estimates and degenerate intervals. Rather than silently modifying frozen evaluation artifacts, we preserved the original code and outputs unchanged and ran a separately versioned, read-only correction script over the saved prediction files using the original scoring definitions and a lab-specific patient-cluster resampling procedure. Recomputed intervals for both exploratory metrics still span zero across all trained arms (confirming no superiority), and the locked `JSON medication` primary endpoint and its decision were completely unaffected.

---

## 三、精简清爽版图表规划（2 张主图 + 4 张主表 + 附录表）

为彻底响应“**去掉无用冗余数字，让正文干净利落**”的诉求，主文只放 **2 张高信息密度主图** 和 **4 张精简主表**，其余细节一律下沉附录。

### 3.1 两张主图设计

#### Figure 1（放 §1 引言顶部）：30 秒看懂的“左旧右新具体病房错例”与四步架构图
借鉴 `PIC-Bench` 与 `Patient-Zero` 的高命中首页图设计，不先贴枯燥代码框图，而是用真实感病房穿帮开路：
- **左半图（具体病房错例红绿对比，30 秒看懂痛点）**：展示同一位外科住院患者的 4 天时间线——第 1 天 `09:00` 刚开血培养（第 3 天 `14:00` 才出结果）、第 2 天上午术前暂停抗凝药、第 2 天 `16:00` 手术结束 vs `17:15` 复苏室拔管。下方三条轨道红绿高亮对比：
  - *`Direct`（直写模型）*：红色标出第 1 天入院首程就提前剧透“血培养大肠埃希菌阳性”并开错药；
  - *`Day-Prefix`（按天截断）*：红色标出第 2 天手术记录混入术后复苏室拔管，且抗凝药暂停状态算错；
  - *`MedCourse`（本文）*：绿色标出第 1–2 天严格只写“血培养已开单待回报”、清晰标记抗凝药术前暂停、分钟切开手术与复苏室视野，直到第 3 天 `14:00` 报告回报后才在当篇查房顺理成章升级诊断与调整用药。
- **右半图（极简四步架构）**：`零真病历双轨先验（宏观画像 + 126 条公开路径）` -> `全局强类型剧本与源头规划校验` -> `时间可见性投影器与状态整理器（第一步双时间戳切分 / 第二步诊断用药与围术期台账）` -> `写手单遍成文（仅结构兜底，零语义重写）`。

#### Figure 2（放 §3.3 或 §5 开头）：统一时间状态原则的主干（75%）与延伸（25%）架构图
- **中央共享设计原则**：双时间戳分钟级可见性切分（`order_ts/charttime` vs `result_ts/storetime`）+ 动态药嘱状态单调归约（`Hold` 移出在用不入已停、`Resume` 恢复、`Stop/D/C` 永久停用）。
- **上方主干实现（约 75% 篇幅，`v10_event_projector.py`）**：投影住院剧本 -> 喂给写手模型生成中文纵贯多文书住院病历 -> 接受双轨盲评、四类状态机制专项核验、双医师盲审（`4–20` 分制）与 96 次四臂全人工盲审阅读演示。
- **下方延伸实现（约 25% 篇幅，`bridge_a_builder.py`，明确标注“按同一原则独立构造、代码零互调，见附录 F 映射表”）**：面向临床事件流接口本地零 LLM API 费用构造合成轨迹与标准状态账本 -> 三臂对照微调（`Task-Only` vs `+Self-State` vs `+Verified-State`）-> 在留出 `MIMIC-IV`（75 例，药嘱接口 67 患者 252 题）上验证复杂药嘱状态跟踪。
- **视觉点睛**：在上下两栏之间用一行醒目的红色虚线标注反面诊断——“直接拿上方中文病历纯文本微调 -> `26.0%` 发布后假待回、自由文本化验跌至 `72.7%`（已正式撤回纯文本迁移）”，让审稿人一眼看清主干与延伸的诚实边界。

---

### 3.2 四张主表的精简列设计与“删减清单”

#### Table 1（放 §4.3）：`Confirm-48 v3` 固定剧本三臂消融主表（外部基线 `Day-Prefix` vs 内部第一步 `Visibility-Only` vs 完整 `MedCourse`）

| 精简保留列 | 说明 |
|---|---|
| `Method` | 3 行：`Day-Prefix`（外部基线，原 `cond_P`）、`Visibility-Only`（`MedCourse w/o State Ledger`，第一步内部消融，原 `TS-Prefix / cond_T`）、`MedCourse`（完整方法，原 `cond_M`） |
| `Overall Score (Mean±SD)` | 盲评总分（1 位小数） |
| `Temporal` / `Safety` | 最核心的两个临床子维度分（满分各 25） |
| `Premature Leak` | 延迟检查回报前提前泄露率（越低越好） |
| `Joint Transition` | 汇报前不漏且汇报后及时吸收的联合转变率 |
| `Win vs. Day / Vis (p)` | 仅保留 1 列精简胜负比及检验 `p` 值 |
| `Physician Snippet (12×3)` | 双医师 Task 2 唯一固定 12 例 × 3 臂两阶段盲评一致率与可评上下界 |

> **明确删掉 / 挪去附录的冗余列**：删掉同时堆砌的“含并列第一比例”“平均名次”“胜/负/平”三套同源重复排名列；把完整性与证据链细分项、三类红线（遗漏/时序/安全）绝对例数、甲乙丙评级频数、宏观画像与公开路径双轨拆表全部挪去附录；`Dev-48` 整表挪去附录。

#### Table 1b（放 §4.3，新增专项小表）：`MedCourse` vs `Visibility-Only` 四类状态机制专项核验（含 `Confirm-48 v3` 硬审计初筛）

> **`Confirm-48 v3` 交付进度注明**：独立确认集 `Confirm-48 v3` 已于 `2026-12-04` 晚完成 **`48/48` 全交付**（写手四臂均 0 语义重试）。下表先列出已产出的自动硬审计初筛信号，待跑完后置自动盲评与专项人工核验后正式回填最终列：

| 状态机制核验维度 | `Day-Prefix`（外部基线） | `Visibility-Only`（第一步消融） | `MedCourse`（完整状态台账） | 后置专项核验待回填项 |
|---|---:|---:|---:|---|
| **1. 围术期分钟角色边界**（17 例外科硬审计初筛） | `7/17 (41.2%)` | `11/17 (64.7%)` | **`14/17 (82.4%)`** | 人工逐例核对术前/术中/PACU/术后越界例数 |
| **2. 停复药窗口与药嘱对账**（48 例硬审计初筛） | `46/48 (95.8%)` | `47/48 (97.9%)` | **`48/48 (100.0%)`** | 抗栓停复药窗口净天数与出院带药一致性专项核验 |
| **3. 诊断升级与未确认病理分期**（5 例触发硬审计初筛） | `4/5 (80.0%)` | `5/5 (100.0%)` | **`5/5 (100.0%)`** | 未回确诊前分期/病原词超前泄露细粒度核查 |
| **4. 未来检查泄露与出院待回闭环**（48 例硬审计初筛） | 泄露 `48/48 (100.0%)` / 全项零告警 `0/48 (0.0%)` | 泄露 `13/48 (27.1%)` / 全项零告警 `33/48 (68.8%)` | **泄露 `10/48 (20.8%)` / 全项零告警 `36/48 (75.0%)`** | 独立冻结 $J_e$ 与出院待回交接闭环核验 |

#### Table 2（放 §4.2 & §4.4）：`Confirm-48 v3` 端到端对比 + 双医师盲评 + 96 次四臂受控阅读演示（上下两栏合表）

- **Panel A：端到端无时间表对比（`Direct` vs `MedCourse`）**
  - 保留列：`Method` | `Auto Score (Mean±SD)` | `Safety Red-Line` | `Temporal Red-Line` | `Poor-Grade Rate` | `Physician Win / Score (12 Pairs, 4–20 Scale)`。
  - 表注明确注明：双医师全本盲评严格移除 Layer-2 剧本参考卡，采用 `1–5` 分 × 4 维 = `4–20` 总分（绝不换算到 0–100）。
- **Panel B：96 次四臂受控阅读演示（固定 `Base Qwen3-8B`，12 名独立患者 × 4 同剧本臂 × 2 切点 + 100% 匿名哈希人工盲审）**
  - 4 行全部在正文呈现：`Day-Prefix`、`Visibility-Only`、`MedCourse`、`Faithful Template`（确定性忠实参考模板）。
  - 保留列（明确拆分三层诊断指标）：`Renderer (4 Arms)` | **Layer 1：渲染文本是否漏题（Text Leak / Omission）** | **Layer 2：阅读器是否忠实于所见文本（Reader Faithfulness）** | **Layer 3：最终时间正确性（$L^-$ / $C^+$ / 配对全对 `/12`）**。
  - 表注明确注明：全部 96 条阅读输出经 64 位匿名哈希 100% 人工盲审裁定；不针对未纳入双医师盲评的 `Faithful Template` 做自然度外推。

> **明确删掉 / 挪去附录的冗余列**：端到端的 4 个子维度明细、路径库外长尾小样本细分、医师 `1–5` 分四维逐项拆表、自动正则辅助诊断明细与 JSON 合法率细项，全部挪去附录。

#### Table 3（放 §5.3）：纯文本失败诊断 + `MIMIC-IV demo_test`（75 例）终测主表

- **Panel A（2 行极简呈现纯文本微调负向教训，开发集 3 种子）**：
  - 保留列：`Full-Narrative SFT (Visibility-Only vs. MedCourse prose)` | `Post-Release False-Pending (1.7% vs. 26.0%)` | `JSON Lab Paired (89.3% vs. 66.3%)` | `Free-Text Lab Handoff (92.7% vs. 72.7%)`。
- **Panel B（独立留出 `MIMIC-IV demo_test` 4 组终测，3 组冻结检查点均值 ± SD）**：
  - 保留列：`Method (Base / Task-Only / +Self-State / +Verified-State)` | `Train Time (Test Extra Context/Passes: None)` | **主终点 `JSON Med (67 pts / 252 items)`** | `Same-Drug (30)` | `Free-Text Med (252)` | `Panel State Strict F1 (Soft)` | `JSON Lab (285)` | `Free-Text Lab (150)`。
  - 表注紧凑注明：主终点双侧 `97.5%` Bonferroni 患者聚类区间（条件于 3 组冻结检查点）`+Verified-State` vs `+Self-State` `+7.94 pp [+2.99, +13.39]`；vs `Task-Only` `+5.29 pp [+1.69, +8.98]`；`+Self-State` vs `Task-Only` `-2.65 pp [-7.47, +1.79]`（跨零）；测试推理均不增加额外上下文或推理轮次。
- **正文紧随 1 张 4 行紧凑小附表（Table 3b）**：直接给出 `JSON Med` 的 `s42 / s43 / s44` 单种子得分、`Raw JSON` 与 `Schema Valid`（明确标出 `Task-Only s44` 原始 JSON `97.2%` 而 schema 合规 `61.5%`）以及 `Same-Drug` 单种子得分，并附一句说明对已存预测执行的**五类事后错误分解（JSON 语法 / schema / 引用 ID / 状态语义 / 截顶）**见 Appendix B。

> **明确删掉 / 挪去附录的冗余列**：删掉所有 4 位小数、未校正 `95% CI`、重采样尾部比例、集群任务号、`cap hits` 逐种子分布、`JSON microbiology`（正文一句话交代 `97.2%` 与 `Task-Only 97.0%` 接近）以及 `CMB-Clin` 开发参考表，全部统一收进 Appendix B。

#### Table 4（放 §4.3）：两种事后重写负向消融、裁判功能校验与分层工程成本汇总表

| 验证维度 | 对比组 / 规模 | 核心锁定结果 | 论证作用 |
|---|---|---|---|
| 第一代事后重写消融（`v1.2 C1/C2`） | 事后全档改写 vs 零编辑 | 交付率 `72.9%` vs `100%`；盲评 `6胜12负 (-1.7)` | 在所测全档事后重写实现中反而降分 |
| 第二代正则重写消融（`v1.4.8`, 17 对） | 6 项正则拦截重写 vs 零语义重试 | 盲评 `81.9` vs `83.8`（`0胜8负9平`, `p=0.008`） | 在所测正则重写实现中反降分，支持写手零语义重试 |
| 盲评裁判小规模功能校验（sanity check） | 6 例缺陷注入 + 2 例易误判合规 | `6/6 (100%)` 检出、`0/2 (0%)` 误报 | 确认裁判具备基本检出能力（临床效度由双医师验证） |
| 结构化通道单测与公开路径溯源 | 冻结引擎 `v1.4.13` + 公开路径库 | `35/35` 单测通过（含 `15` 项结构化通道非干扰与契约测试）；`126` 路径 `99.3%` 溯源 | 验证结构化通道可靠性与零真实病历依赖 |
| 分层生成交付与成本（规划重试 vs 写手零重试） | `Confirm-48 v3` 48 例 4 臂错峰核算 | L2 规划 `141` 次调用、`48/48` 全通过；L3 写手四臂均 `0` 语义重试（`M/T/P` 各 `333` 次）；总费用不到 `30` 元人民币（`Dev-48` 实付 `29.6` 元，`Confirm-48 v3` 即时实扣 `28.1` 元） | 透明区分规划重试与写手零重试，证明低成本可复现 |

> **明确删掉 / 挪去附录的冗余列**：逐条单测名称、详细 API token 拆分、文件校验哈希表全部放附录或代码仓库文档。

### 3.3 附录表一览（Table A1–A6）

- **Table A1**：`Dev-48`（`K=47`）Track A / Track B 全维度表 + 双轨拆分 + `v1.4.13` 针对 5 例错例的 4 处接口修正前后对比 + `Dev-48` / `Confirm-48 v3` 规划与写手分层算力账单。
- **Table A2**：`Confirm-48 v3` 完整子维度、红线例数、甲乙丙分布、路径库外长尾子集与四类状态机制专项核验明细。
- **Table A3**：`MIMIC-IV demo_test` 全部指标全量表 + **已存预测五类事后错误分解表（JSON 语法 / schema / 引用 ID / 状态语义 / 截顶）** + 微生物、自由文本截顶次数与 `CMB-Clin` 历史开发参考。
- **Table A4**：冻结脚本两处非主终点瑕疵的透明勘误复算表（修正前后对照，展示均跨零）。
- **Table A5**：**`96` 次四臂受控阅读演示（100% 匿名人工盲审）** 完整指标表（三层拆分：文本漏题 / 阅读器忠实 / 最终时间正确性，及 `intra_day (n=6)` / `cross_day (n=6)` 分层与自动正则辅助对照）。
- **Table A6**：双医师盲评裁决前线性加权 $\kappa$、原始列联表、Task 1 **`1–5` 分与 `4–20` 总分**（无 Layer-2 参考卡）逐维明细、Task 2 唯一固定 12 例两阶段 3,000 字截断统计与 `not_assessable` 上下界，以及两套实现（`v10_event_projector.py` vs `bridge_a_builder.py`）状态规则语义映射表（Appendix F）。

---

## 四、已锁定数字 vs 待 Stage 5 回填占位表

### 4.1 当前已锁定、可直接写入论文的数字清单

| 所属模块 | 指标 / 事实 | 已锁定数值 | 论文放置位置与口径边界 |
|---|---|---|---|
| **知识库与工程底座** | 公开卫健委临床路径覆盖与句级溯源 | `126` 条路径，句级原文溯源 `99.3%` | §3.2 / Table 4（零医院原文依赖） |
| **引擎单测** | 冻结版 `v1.4.13` 自动化单测 | `35/35` 全过（含 `15` 项结构化通道非干扰与契约测试） | §3.1–3.2 / Table 4（仅保结构化事件通道，上游自由文本为残余通道） |
| **生成交付与成本** | `Confirm-48 v3` 48 例 4 臂交付与账单 | `2026-12-04` 晚已完成 **`48/48` 全交付**；L2 规划 `141` 次调用（首过 `5/48`），L3 写手四臂均 `0` 语义重试（`M/T/P` 各 `333` 次，总 token `M 2.71M < T 2.80M < P 3.14M`）；错峰总费用不到 `30` 元人民币（`Dev-48` 实付 `29.6` 元，`Confirm-48 v3` 即时实扣 `28.1` 元） | §4.1 / Table 4（明确区分 L2 规划重试与 L3 写手零重试） |
| **`Confirm-48 v3` 硬审计初筛** | `MedCourse` vs `Visibility-Only` vs `Day-Prefix`（48 例，外科 17 例） | 围术期边界 `82.4% (14/17)` vs `64.7% (11/17)` vs `41.2% (7/17)`；未来检查泄露 `20.8% (10/48)` vs `27.1% (13/48)` vs `100.0% (48/48)`；药嘱合规 `100.0%` vs `97.9%` vs `95.8%`；全项零告警 `75.0% (36/48)` vs `68.8% (33/48)` vs `0.0% (0/48)` | §4.3 / Table 1b（规则硬审计初筛，待后置盲评与人工核验回填） |
| **第一代负向消融** | `v1.2 C1/C2` 事后全档重写 vs 零编辑 | 交付 `72.9%`；盲评 `6胜12负 (-1.7)`；去重写后 `100%` 交付、`15胜3负 (p=0.008)` | §4.3 / Table 4（限定于所测实现） |
| **第二代负向消融** | `v1.4.8` 6 项正则重写 vs 零语义重试（17 对） | `81.9` vs `83.8`（`0胜8负9平`, `p=0.008`） | §4.3 / Table 4（限定于所测实现） |
| **裁判功能校验** | 6 例缺陷注入 + 2 例易误判合规病例 | `6/6 (100%)` 检出、`0/2 (0%)` 误报 | §4.1 / Table 4（小规模功能校验 sanity check） |
| **`Dev-48` Track A（诊断用）** | `MedCourse` (`cond_M`) vs `Direct` (`direct_matched`, `K=47`) | 总分 `83.9` vs `77.0` (`p=0.008`)；安全红线 `4.3%` vs `19.1%`；时序红线 `34.0%` vs `63.8%`；丙级差病案 `8.5%` vs `42.6%` | 仅放 Appendix A 或开发诊断分析，不充当 Confirm 主表 |
| **`Dev-48` Track B（诊断用）** | `MedCourse` vs `Visibility-Only` (`cond_T`) vs `Day-Prefix` (`cond_P`, `K=47`) | 总分 `85.8` vs `84.9` vs `67.3`；提前泄露率 `5.9%` vs `5.9%` vs `75.5%`；`MedCourse vs Visibility-Only` `+0.9` 分 (`p=0.27`) | 仅放 Appendix A；清晰区分第一步切分与第二步台账 |
| **纯文本微调负向教训** | 47 例纯中文病历 SFT -> `MIMIC-IV`（3 种子） | 发布后假待回 `26/100 (26.0%)` vs `Visibility-Only` `1.7%` / `Base` `0%`；JSON 化验 `66.3%` vs `89.3%` / `98.0%`；自由文本化验 `lab@320` `72.7%` vs `92.7%` / `98.0%` | §5.1 / Table 3 Panel A（正式撤回纯文本迁移；待回词高频仅作相关性观察） |
| **下游终测主终点（已锁）** | `MIMIC-IV demo_test` JSON 药嘱接口（`67` 患者，`252` 题） | `+Verified-State` **`76.3%`** (`±2.2%`) vs `Task-Only` `71.0%` (`±11.3%`) vs `+Self-State` `68.4%` (`±4.1%`) vs `Base` `53.2%`；97.5% CI: vs `+Self-State` `+7.94 pp [+2.99, +13.39]`，vs `Task-Only` `+5.29 pp [+1.69, +8.98]`；`+Self-State` vs `Task-Only` `-2.65 pp [-7.47, +1.79]`（跨零） | Abstract / §5.3 / Table 3 Panel B（条件于 3 组冻结检查点与 JSON 药嘱接口，须标注 `s44` 影响） |
| **下游单种子与 Schema 明细** | `JSON` 药嘱 `s42 / s43 / s44`（Acc / Raw JSON / Schema Valid） | `+Verified-State`: Acc `77.4% / 73.8% / 77.8%`（Schema `88.1% / 89.3% / 87.3%`）；`Task-Only`: Acc `77.4% / 77.8% / 57.9%`（`s44` Raw JSON **`97.2%`**, Schema **`61.5%`**）；`+Self-State`: Acc `63.9% / 69.4% / 71.8%`（Schema `79.8% / 83.3% / 77.0%`） | §5.3 Table 3b / Appendix B（附计划中的五类事后错误分解） |
| **下游高难子集** | 同药旧停新开 `same_drug`（`30` 题） | `+Verified-State` **`64.4%`** (`70.0/63.3/60.0`) vs `Task-Only` `47.8%` vs `+Self-State` `44.5%` vs `Base` `40.0%` | §5.3 / Table 3（标明探索性子集；自由文本下未复现：`51.1%` vs `52.2%/51.1%`） |
| **下游其余探索性终测** | 自由文本药嘱 / `panel_state` / `JSON lab` / 微生物 / 自由文本化验 | `med@512`: `89.6%` vs `86.9% / 85.7% / 86.5%`（截顶 `34–81` 次）；`panel_state` 严格 F1 `0.479` vs `0.465 / 0.500 / 0.205`（软分 `0.878` 最高）；`JSON lab`: `98.8%` vs `99.0% / 98.5% / 91.6%`（假待回全 `0/285`）；微生物 `97.2%` vs `97.0% / 94.9% / 86.9%`；`lab@320`: `96.7%` vs `97.3% / 96.5% / 84.7%` | §5.3 / Table 3 / Appendix B（标明结果混合、不宣称全胜） |
| **下游算力与中文对照** | 单卡 RTX 3090 训练开销 + 推理开销 + `CMB-Clin` | **测试推理不增加额外上下文或推理轮次**（未实测生产墙钟倍率）；训练 `+Verified-State` 约 `93` 分 / `407k` tokens（约为 `Task-Only` `39` 分 / `93k` tokens 的 `2.41x` 耗时、`4.37x` tokens，多约 `54` 分钟）；`+Self-State` 约 `94` 分 / `416k` tokens；`CMB-Clin`（74 题开发期）`0.173` vs `Base 0.137`（未见退化） | §5.2 / Limitations / Appendix B |

---

### 4.2 待 Stage 5 后置评测与事后分析完成后填空的 `[待回填]` 槽位表

`Confirm-48 v3` 生成已于 `2026-12-04` 晚完成 `48/48` 全交付；以下后置盲评、96 次四臂人工盲审阅读演示、双医师盲评与零重训事后分解待执行完毕后，一次性填入对应正文与表格槽位（绝不提前编造或拿 `Dev-48` 顶替）：

| 占位槽位编号 | 待回填实验项 | 需要填入的具体指标 | 对应论文位置 |
|---|---|---|---|
| **`[S5-01]`** | `Confirm-48 v3` 最终交集可评率与结算核对 | 已交付 `48/48`（L2 141 次、L3 0 语义重试，即时实扣 `28.1` 元），补充后置盲评跨臂完整可评交集率与最终对账确认 | §4.1 / Table 4 脚注 |
| **`[S5-02]`** | `Confirm-48 v3` Track B 固定剧本三臂盲评 | `Day-Prefix / Visibility-Only / MedCourse` 的总分均值 ± SD、时序分、安全分、配对胜负比与全精度 `p` 值（含完整交集条件分与单臂无条件上下界） | Abstract / §4.3 / Table 1 |
| **`[S5-03]`** | `Confirm-48 v3` 异步事件微观指标与四类状态机制专项核验 | 合格异步事件总数、三臂 $L_e$ / $U_e$ / $J_e$（含 50:50 分层 bootstrap 95% CI），以及 `MedCourse` vs `Visibility-Only` 四类状态机制（围术期边界 / 停复药窗口 / 诊断升级 / 出院待回闭环）专项核验终值 | Abstract / §4.3 / Table 1 / Table 1b / Table A2 |
| **`[S5-04]`** | `Confirm-48 v3` Track A 端到端闭环对比 | `Direct` vs `MedCourse` 的盲评总分均值 ± SD、配对胜负比与 `p` 值、安全红线率、时序红线率、丙级差病案率、路径库外长尾子集表现 | Abstract / §4.2 / Table 2 Panel A / Table A2 |
| **`[S5-05]`** | **`96` 次四臂受控阅读演示（100% 匿名哈希人工盲审，Stage 5 v3.1）** | `Day-Prefix / Visibility-Only / MedCourse / Faithful Template` 四臂在 `12` 例（6 同日 + 6 跨日）× `2` 切点上的**三层拆分指标**（渲染文本漏题率 / 阅读器忠实于所见文本率 / 最终时间正确性 $L^-$、$C^+$ 与配对全对 `/12`） | §4.4 / Table 2 Panel B / Table A5 |
| **`[S5-06]`** | 双医师盲评：Task 1（`12` 对全本盲比，Stage 5 v3.1） | 2 名医师裁决前线性加权 $\kappa$、完全/`±1` 一致率与原始列联表；`Direct` vs `MedCourse` 整体偏好胜负比、**`1–5` 分 × 4 维 = `4–20` 总分**（无 Layer-2 参考卡）与 `R1/R2/R3` 红线勾选数 | Abstract / §4.2 / Table 2 Panel A / Table A6 |
| **`[S5-07]`** | 双医师盲评：Task 2（唯一固定 `12` 例 × `3` 臂 = `36` 组两阶段盲评，Stage 5 v3.1） | 裁决前医师间一致性（精确一致率 / $\kappa$ / AC1）、$t^-$ 越界泄露与 $t^+$ 准确吸收及衔接质量（`1–5` 分）、3,000 字截断篇数与 `not_assessable` 上下界及与自动指标一致率 | §4.3 / Table 1 / Table A6 |
| **`[S5-08]`** | Stage 4 已存预测五类事后错误分解（零重训） | 对留出 `MIMIC-IV` JSON 药嘱（252 题）已存预测拆分统计 **JSON 语法 / schema 合规 / 引用 ID / 状态语义 / 截顶** 五类错误（重点厘清 `Task-Only s44` 的 `61.5%` schema 下跌成因） | §5.3 / Table 3b 脚注 / Table A3 |

---

## 五、审稿人最可能追问的 4 个尖锐问题与平实回应思路

写正文时就把下面 4 颗“防弹垫片”提前埋好，既能大幅降低初审扣分风险，也能在 Rebuttal 时直接从正文里亮证据。

### 问题 1：“下游只跑了 3 个种子，赢 `Task-Only`（`T-direct`）是不是全靠 `s44` 掉队拉出来的？”

- **千万别这样答**：不要辩称“`s44` 证明我们能防止训练崩塌”，不要误说 `s44` 是“JSON 语法坏掉了”，也不要把 `s44` 藏到附录最角落。
- **平实有力的回应底牌**：
  1. **先坦诚认账并把错因查透**：正文紧跟 Table 3 摆出 3 颗种子的得分与 `raw_valid_json / schema_valid` 明细，大方承认 `+Verified-State` 在 `s42` 与 `Task-Only` 打平（`77.4% vs 77.4%`）、`s43` 略低 4.0 个百分点（`73.8% vs 77.8%`），均值优势确实受 `Task-Only s44` 低分（`57.9%`，其中原始 JSON 语法合格率仍有 `97.2%`，主要是 schema 合规率掉到 `61.5%` 与停药判断下滑）拉动；在 Limitations 明确说明这是条件于 3 组冻结检查点、JSON 药嘱接口的观测结果，仅报告较低观测离散度而非“防止崩盘”，并附上已存预测的五类事后错误分解（JSON 语法 / schema / 引用 ID / 状态语义 / 截顶）。
  2. **再亮出两张实打实的底牌**：第一，看**相近辅助预算下的对照 `+Self-State`**，`+Verified-State` 在 `s42 / s43 / s44` 三颗种子上是 **`3/3` 全胜**（`+13.5 / +4.4 / +6.0` 个百分点），这部分收益完全不依赖 `Task-Only s44`；第二，看最考验跨时间状态跟踪能力的**同药旧单停用兼新单重开探索子集（`same_drug`, 30 题）**，`+Verified-State` 取得 `70.0% / 63.3% / 60.0%`（均值 `64.4%`），在 **`3/3` 颗种子上全部领先** `Task-Only`（`50.0% / 53.3% / 40.0%`）与 `+Self-State`（`40.0% / 46.7% / 46.7%`）。

### 问题 2：“为什么固定剧本消融里，`MedCourse`（`cond_M`）对 `Visibility-Only`（原 `TS-Prefix / cond_T`）开发集总分只高 0.9 分？”

- **千万别这样答**：不要把 `cond_T` 误称为“外部强基线”，不要把 `+0.9` 分硬吹成“显著领先”，也不要拿“含并列第一”和“平均名次”包装多个大胜，更不要声称“只有 `MedCourse` 代码能直接导出下游 MIMIC-IV 监督”。
- **平实有力的回应底牌**：
  1. **先理顺消融定位**：外部对照基线是 `Direct`（端到端直写）和 `Day-Prefix`（NHS 2026 风格按天切分，开发集仅 `67.3` 分，提前泄露 `75.5%`）；而 **`Visibility-Only`（`MedCourse w/o State Ledger`）正是我们方法的第一步核心设计**（双时间戳分钟级切分 + 待回报清单），它本身就把提前泄露从 `75.5%` 压到 `5.9%`、总分拉高 `+17.6` 分，实打实拿下了防剧透的绝大部分收益。
  2. **再用专项机制核验讲清第二步状态台账的真实增量**：在第一步已经拦住大部分剧透之后，第二步状态整理台账主要瞄准的是**围术期分钟角色越界、停复药窗口、诊断升级与出院待回闭环**。在刚完成 `48/48` 全交付的独立确认集 `Confirm-48 v3` 上，硬审计初筛已呈现清晰分层——外科围术期边界合规率 `MedCourse 82.4% (14/17)` 明显高于 `Visibility-Only 64.7% (11/17)` 和 `Day-Prefix 41.2% (7/17)`，未来检查泄露 `20.8%` vs `27.1%` vs `100.0%`，全项零告警 `75.0%` vs `68.8%` vs `0.0%`（Table 1b 将结合后置盲评与人工核验给出终值）。此外，也正是第二步引入的显式动态状态台账范式，为 §5 延伸到 `MIMIC-IV` 复杂药嘱事件流提供了直接设计蓝本。

### 问题 3：“训练 `+Verified-State` 耗时是 `Task-Only` 的 2.4 倍、监督 token 多 4.4 倍，能不能证明赢在标签质量而不是多花算力？”

- **千万别这样答**：不要回避算力差距，不要宣称“算力持平”，不要未实测墙钟就写死推理耗时倍率，也不要宣称 `+Self-State` 已经把额外监督量与标签质量的贡献完全拆开。
- **平实有力的回应底牌**：
  1. **看绝对离线代价与零测试推理负担**：多出的只是单张 RTX 3090 上一次性离线微调约 **54 分钟**（约 `93` 分钟 vs `39` 分钟），且训练素材由本地程序生成、零大模型 API 费用；训练完成后，**测试推理阶段不增加任何额外上下文或推理轮次**。
  2. **准确收准 `+Self-State` 的对照结论**：在相近辅助预算（约 `94` 分钟、`416k` 监督 tokens）下，`+Verified-State`（`76.3%`）显著优于本研究实现的 `+Self-State`（`68.4%`，`+7.94 pp`，97.5% CI `[+2.99, +13.39]`），说明同样花钱加辅助文本时，程序算准的状态标签明显好于模型自猜的噪声标签。同时我们坦诚披露：`+Self-State` 相对 `Task-Only`（`71.0%`）的 `-2.65 pp` 差值区间本身跨零（97.5% CI `[-7.47, +1.79]`），因此**尚不能宣称已经完全拆开了“额外监督量”与“标签质量”的各自贡献**。

### 问题 4：“为什么简单化验和 `panel_state`（化验分组盘点）没有同步全面领先？”

- **千万别这样答**：不要删掉这些指标，也不要把置信区间跨零硬说成“证明等价”。
- **平实有力的回应底牌**：
  1. **简单单项化验已经撞到天花板**：`JSON mimic_lab` 与自由文本 `lab@320` 本质上只需判断单项化验“在途还是已回报”，直接任务微调 `Task-Only` 就已经冲到 `99.0%` 和 `97.3%` 的接近满分（且全部 9 个微调检查点都把发布后假待回压成了 `0/285`），根本不存在继续拉大优势的空间。恰恰是在需要跨多个时间片追踪“启用 -> 停用 -> 同药重开”的复杂药嘱任务上，状态账本的优势才凸显出来。
  2. **`panel_state` 吃亏在长列表严苛格式，不是临床判断更差**：`panel_state` 要求模型单轮一次性输出 8–18 项互不重叠的严格 JSON 分组列表。拆开看，`+Verified-State` 的临床语义软分（`0.878` vs `Task-Only 0.842` / `+Self-State 0.834`）和完全正确划分率（`30.8%` vs `30.0%` / `28.7%`）反而是全部组最高，严格 F1 略低（`0.479` vs `0.500`）主要是因为单轮长 JSON 列表的格式合规率略低（`51.3%` vs `56.7%`）。如实把这一点讲透，审稿人反而会认可我们做误差分析扎实、不隐瞒方法边界。
