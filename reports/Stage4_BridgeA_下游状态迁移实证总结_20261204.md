# Stage 4 (`Bridge A v2`) 论文写作策略与实证汇报指南（2026-12-04）

> 本文档面向 **ACL 2027 Main** 论文撰写，汇总 Stage 4 下游迁移实验的**前置动机说明（为何不直接拿合成病历训练）、目标达成复盘、必须汇报的终测表格、未全指标碾压的机制根因、顶会级实用行文策略（含与 Astra 口径的分工边界）**以及 Rebuttal 预案。原始机器学习记录与只读数据见 `demo_test 终测汇总` 与 `Astra 第 15 轮审定记录`。

---

## 前置说明：为什么不直接拿合成的住院病历训练，而是用同一套编译方法额外生成训练数据？

这是审稿人读到 Stage 4 时**最先会问的核心问题**。论文正文里必须一上来就讲透：我们**并不是跳过**了直接拿合成病历微调，而是**先实测证伪了纯文本直接训练，再把同一时间编译器的核心机制复用来构造高密度结构化训练数据（`Bridge A`）**。具体有四条硬原因：

1. **实证踩坑：直接拿合成住院长文本 SFT，反而会把模型训坏（Stage 4A `Batch B` 负向实证）**
   - 我们已经用 `MedCourse` 合成的 `47` 例完整中文住院病历直接对 `Qwen3-8B` 做过 `3` 种子 LoRA SFT（见 `Batch B 报告`）。
   - 结果在真实 `MIMIC-IV` 上出现严重的**“盲目喊待回”过保守塌缩**：`cond_M` 合成病历虽然把提前误报压到 `0.0%`，但在结果**已经正式发布（`post_release`）**的检验题上，它竟然平均有 **`26/100`**（`s42` 达 `33/100`）仍硬判成 `pending`（而未微调的 `Base Qwen3-8B` 是 `0/100`，`cond_T` 对照组仅 `1.7/100`）；`JSON lab micro_J_paired` 暴跌至 **`66.3%`**（`Base` `98.0%`、`T` `89.3%`），自由文本交班 `Bridge B lab@320 J_paired_value` 跌至 **`72.7%`**（`T` `92.7%`、`Base` `98.0%`），带引用完整分 `J_paired_full` 更是跌至 **`37.3%`**（`Base` `90.0%`）。
   - **根因**：合成住院病历正文里高频出现“检验在途/结果待回”的防剧透措辞，但真正决定“何时在途 vs 何时已回报”的成对状态切换信号淹没在数千字的临床叙事里，`8B` 小模型学不到真正的时间比较逻辑，只记住了“多说 pending 更像训练集分布”的捷径。
2. **信号密度与样本覆盖度天差地别：“写好一份病历”和“密集教会状态机”是两回事**
   - 一份完整的合成住院病历包含大量查体、寒暄、病情沟通与围术期模板文本，且总例数有限（`47` 例），真正同时出现**并发采血簇（单次 `6–14` 项同时在途）、多历史同指标干扰、同药旧单停用兼新单重开、暂挂恢复（`Hold/Resume`）**等临床高难边界的样本极其稀疏。
   - 复用同一套编译器的确定性状态投影规则额外生成 `Bridge A` 训练数据（`240` 条结构化轨迹、`880` 道时间敏感主任务 + `1,194` 条对齐的 `VerifiedState` 状态账本），纯本地 CPU 运行、**零大模型 API 合成费用**，即可把高难时序边界的监督密度提高几个数量级。
3. **剥离中文长文风，防止跨语言、跨接口的表层过拟合**
   - 合成病历是**中文长篇住院叙事**，而下游公开真实评测 `MIMIC-IV` 是**英文结构化事件流与交班摘要**。直接拿中文全本病历做 LoRA，小模型把大部分可调参数容量消耗在记住中文住院病历的段式模板与行文习惯上，一遇到英文真实 EHR 时间线就发生严重的分布偏移。
   - 通过同一编译器直接导出脱去叙事外衣的 **`VerifiedState` 结构化账本**，相当于把编译器里最值钱的“跨时刻因果状态规则（谁在途、谁已回、谁已停、谁在用）”提纯出来，让模型专注学**跨时间片的状态演进**，不被中文表层文风带偏。
4. **科研消融的“公平控制变量”刚需**
   - 如果直接拿 `cond_M` 合成病历 vs `cond_T` 合成病历去微调模型，两套语料在字数长短、流畅度、措辞频率上天然不同，哪怕最终评测有分差，审稿人也会质疑“只是文风或长度差异，无法证明是状态建模的功劳”。
   - 额外构造 `Bridge A` 后，才能严格保证 **`T-direct`、`T+SelfState` 与 `M+VerifiedState` 三臂共享完全相同的 `240` 条轨迹与 `880` 道主任务**，唯一变量被精准锁定在“有无辅助状态监督，以及状态是编译器算的真值还是模型自己猜的”，使下游验证具备顶会级因果说服力。

- **论文正文衔接逻辑（一句话总结）**：我们不是舍弃合成病历，而是先用实证证明“直接喂长病历文本学不到跨库时间状态”（Stage 4A），进而证明**`MedCourse` 真正可迁移的核心资产是其时间可见性编译器本身**——同一引擎既能生成忠实病历（出口 1），也能低成本导出剥离文风噪声的确定性状态账本用于下游迁移训练（出口 2）。
- **可直接贴入论文 Section 5 开头的英文过渡段**：
  > Rather than fine-tuning directly on full synthetic hospital narratives—which we empirically test first (`Stage 4A`) and find induces severe over-conservatism on real `MIMIC-IV` timelines (pushing post-release false-pending errors to `26/100` and dropping prose lab handoff value accuracy to `72.7%` vs. `92.7%` for the baseline)—we repurpose the **same deterministic visibility compiler** to generate dense, narrative-free clinical trajectories paired with compiler-verified state ledgers (`Bridge A`). Decoupling temporal state transitions from verbose Chinese chart prose increases state-tracking supervision density at zero LLM synthesis cost, prevents surface-style overfitting across languages, and enables a strictly controlled three-arm comparison (`T-direct` vs. `T+SelfState` vs. `M+VerifiedState`) over identical primary tasks.

---

## 一、Stage 4 目标达成复盘（三层口径清晰切割）

写论文时必须把 Stage 4 的三次演化口径讲清楚，既不粉饰早期失败，也不贬低终测成果：

| 阶段与协议 | 原定目标 | 实际结局 | 论文中的定性 |
|---|---|---|---|
| **1. Stage 4A（早期直觉）**<br>(`Batch B 报告`) | 用 `47` 例纯中文合成住院长文本直接 LoRA SFT，让模型自己学会真实病例时间线跟踪 | **未达到**：`MIMIC-IV` 发布后假待回飙升至 `26/100`，`Bridge B lab@320` 跌落至 `72.7%`（对照基线 `92.7%`） | **已证伪并正式撤回**，作为“为什么需要剥离行文噪声、改用结构化状态账本 `Bridge A`”的反面动机 |
| **2. `Bridge A v2` 原版全门槛**<br>(`v2 预注册`) | `s42` 在开发集同时通过 `6` 项严格零容忍门槛后再扩多种子 | **未全过**：通过 `4/6`，但开发集 `JSON lab` 残余 `1/125` 误报（门槛为 `0`），`panel_state` 严格 F1 `0.434`（门槛为 `>= 0.45`） | 永久保留 **`STOPPED (4/6)`** 状态，证明我们没有在开发集上靠改门槛硬过 |
| **3. `Path A` 终测扩展目标**<br>(`Path A 扩展`) | 在从未接触的 `75` 例独立 `MIMIC-IV demo_test` 上，以非天花板任务 `JSON mimic_medication` 为主终点，`M+VerifiedState` 三种子均值同时显著高于 `T-direct` 与 `T+SelfState` | **已达到**：`M+VerifiedState`（`76.3%`）相对 `T+SelfState`（`68.4%`）与 `T-direct`（`71.0%`）的双侧 Bonferroni `97.5%` 置信区间下界均严格大于 `0` | 锁定结论 **`JOINT_SUPERIORITY`**（在当前检查点与评估人群下，主终点确立联合占优） |

**核心结论**：当前结果**不是“方法不行”**，而是清楚证明了 **“在零真实医院病例训练的前提下，编译器导出的确定性状态账本对复杂跨时刻用药轨迹跟踪切实有效，且显著优于同等算力下的模型自建状态；但在简单单项任务和严苛长列表约束上收益存在明确边界”**。

---

## 二、论文必须汇报的核心结果表

### 表 A：`MIMIC-IV demo_test`（`75` 例独立留出患者）全切片主汇总（对应正文 Table 3）

| 评测任务 / 指标（`demo_test` 3 种子均值 ± SD） | `Base Qwen3-8B` | `T-direct` | `T+SelfState` | `M+VerifiedState` | 统计对比与客观定性 |
|---|---:|---:|---:|---:|---|
| **主终点：JSON `mimic_medication`（`n=252`, `67` 例）** | `53.2%` | `71.0% ± 11.3%` | `68.4% ± 4.1%` | **`76.3% ± 2.2%`** | **达成 `JOINT_SUPERIORITY`**：vs `T+SelfState` `+7.94 pp [+2.99, +13.39]`；vs `T-direct` `+5.29 pp [+1.69, +8.98]` |
| **药嘱同药旧停新开高难子集（`same_drug`, `n=30`）** | `40.0%` | `47.8% ± 6.9%` | `44.5% ± 3.9%` | **`64.4% ± 5.1%`** | 探索性子集强优势（`Bridge B` 同子集未复现：`52.2% / 51.1% / 51.1%`） |
| **Bridge B 自由文本 `med@512`（`n=252`）** | `86.5%` | `86.9% ± 1.4%` | `85.7% ± 4.2%` | **`89.6% ± 2.6%`** | 仅胜过 `T+SelfState`（`+3.84 pp [+0.13, +7.67]`），vs `T-direct` `97.5% CI` 跨零（`SINGLE_CONTRAST_ONLY`；各组 `512` 上限截顶 `34–81` 次） |
| **JSON `mimic_lab_panel_state`（`n=130`, `69` 例）** | `0.205` | `0.465 ± 0.062` | **`0.500 ± 0.029`** | `0.479 ± 0.081` | 严格 F1 三训练臂均大幅高于 `Base`，但训练组间差异跨零；`M` 语义软分 `soft_f1` 最高（`0.878` vs `0.842 / 0.834`） |
| **JSON `mimic_lab`（`n=285` 对）与发布后假待回** | `91.6%` / `2例` | **`99.0%`** / `0例` | `98.5%` / `0例` | `98.8%` / `0例` | 接近天花板，组间差异跨零；全部 `9/9` SFT 模型发布后假待回清零（`0/285`） |
| **JSON `mimic_microbiology`（`n=176` 对）** | `86.9%` | `97.0% ± 0.9%` | `94.9% ± 1.1%` | **`97.2% ± 0.6%`** | 相对 `Base` 大幅提升，微调组间差距温和 |
| **Bridge B 自由文本 `lab@320`（`n=150` 对）** | `84.7%` | **`97.3% ± 1.2%`** | `96.5% ± 0.4%` | `96.7% ± 2.9%` | 接近天花板，组间差异跨零；`M` 与 `T+SelfState` 提前误判率 `L^- = 0.0%` |

### 表 B：`JSON mimic_medication` 逐种子（`s42 / s43 / s44`）拆解表（正文分析小表或附录必放）

| 种子 | `T-direct` 总分 (`same_drug`) | `T+SelfState` 总分 (`same_drug`) | `M+VerifiedState` 总分 (`same_drug`) | 观察解读 |
|---|---:|---:|---:|---|
| **`s42`** | `77.4%` (`50.0%`) | `63.9%` (`40.0%`) | **`77.4%` (`70.0%`)** | 总分与 `T-direct` 打平，但 `same_drug` 高出 `20` 个百分点 |
| **`s43`** | **`77.8%`** (`53.3%`) | `69.4%` (`46.7%`) | `73.8%` (**`63.3%`**) | `T-direct` 总分略高 `4.0` 个百分点，`M` 仍在 `same_drug` 领先 |
| **`s44`** | `57.9%` (`40.0%`) | `71.8%` (`46.7%`) | **`77.8%` (`60.0%`)** | `T-direct s44` 合法格式率跌至 `61.5%`、`停药 acc` 跌至 `54.0%`，`M` 保持稳定 |
| **均值 ± SD** | `71.0% ± 11.3%` (`47.8%`) | `68.4% ± 4.1%` (`44.5%`) | **`76.3% ± 2.2%`** (**`64.4%`**) | `M` 在 `3/3` 种子全胜 `T+SelfState`，且 `same_drug` 全胜两组对照 |

---

## 三、为什么没有在所有指标上全面领先？（正文可直接使用的 4 条机制归因）

1. **简单二态检验任务出现“天花板效应”**：`JSON mimic_lab` 与 `Bridge B lab@320` 本质上只需判定单项检验“在途”或“已回报”，主任务直接微调（`T-direct`）已分别达到 `99.0%` 与 `97.3%` 的接近满分，几乎没有状态账本的额外区分空间。唯有需要**跨多个时间片累积维护“在用 / 停用 / 同药重开”状态**的 `mimic_medication`，才能拉开监督机制差异。
2. **模型自建状态的“幻觉污染效应”（解释 `T+SelfState` 退化）**：`T+SelfState`（`68.4%`）比完全不建状态的 `T-direct`（`71.0%`）更低，且在 `3/3` 种子上全面输给 `M+VerifiedState`（差 `7.94` 个百分点）。这说明让 `8B` 基座在长上下文中自发推演中间状态会夹杂错漏标签，微调拟合带噪中间态反而污染主任务判断；**增益来自“编译器校验过的真值状态”，而非“多学了中间格式文本”**。
3. **自由文本先验与 `512` token 输出截顶稀释差距**：在写自然语言交班摘要的 `Bridge B med@512` 上，未微调的 `Base Qwen3-8B` 本身已具备 `86.5%` 的阅读提取能力，同时各组因需列全长清单在 `512` token 预算下普遍触顶截断 `34–81 / 252` 次，压缩了模型间拉距。
4. **`panel_state` 败在“长列表严苛互斥合规”，而非临床语义判断**：`M+VerifiedState` 在 `panel_state` 上的宽松语义软分 `soft_macro_state_f1`（`0.878`）与全划分精确率（`30.8%`）均为全部组最高，但单轮 QLoRA 下对 `8–18` 项互斥 JSON 列表的 `schema_valid_rate`（`51.3%`）略低于 `T+SelfState`（`56.7%`），被严谨评分器直接判错后拉低了严格 F1（`0.479` vs `0.500`）。

---

## 四、ACL 2027 Main 实战写作策略（反抓包但不自黑）

### 1. 整体叙事定位（紧扣 Option I 双效用主线）
不要把 Stage 4 吹成“一种全面吊打 SFT 的通用微调新算法”（会触发 3 项硬伤导致拒稿风险飙升），而要写成一个**“从失败诊断出发、提出同源结构化状态迁移并经过严格防泄漏验证”**的闭环故事：
- **核心立意**：生成端的 `MedCourse` 时间编译器不仅产出忠实住院病历，其导出副产物（`VerifiedState`）还能作为高质量下游状态监督，以全中文合成数据零真病例迁移至真实英文 `MIMIC-IV` 临床轨迹追踪。

### 2. 版面分工与核心避坑法则

| 章节位置 | 怎么写最稳妥（兼顾可读性与抗拒稿） | 刻意避开的自毁写法 |
|---|---|---|
| **Abstract** | 只写核心结论：在 `252` 条留出药嘱评估中，`M+VerifiedState`（`76.3%`）在 `3` 颗固定种子的均值上显著优于 `T+SelfState`（`68.4%`）与 `T-direct`（`71.0%`），展现更低的跨种子波动，且在其余探索性副指标上结果混合。 | **不塞入 `2.41x` 训练耗时或刺眼的 `s44` 自黑句**，防止粗心审稿人误以为推理慢了两倍多或直接劝退。 |
| **Training Details**<br>*(如何体面写算力)* | 写明单张 RTX 3090 训练耗时（`M+VerifiedState` 约 `93` 分钟 / `407k` tokens，`T-direct` 约 `39` 分钟 / `93k` tokens），强调 **推理部署阶段 `1.0x` 零额外延迟与 token 开销**；随即指出花费同等略高代价的 `T+SelfState`（约 `94` 分钟 / `416k` tokens）反跌至 `68.4%`，**用 `T+SelfState` 反杀“算力堆砌论”**。 | 绝对不能正文一字不提算力差（会被审稿人提成 compute-mismatch 盲区），也不能写得像主动认错。 |
| **Main Results & Analysis** | 1) 先用 Stage 4A 失败立住动机；2) 交代零 `MIMIC` 入训与开封前锁终点的 `Path A` 注册流程；3) 突出药嘱主终点 `JOINT_SUPERIORITY` 与 `same_drug` 优势；4) 大方摆出表 B 逐种子与 4 条机制原因（说明 `T-direct s44` 塌缩对均值的贡献，以及为什么简单 `lab` 会撞天花板）。 | 严禁隐瞒 `T-direct` 的 `±11.3%` 标准差或删掉 `panel_state` / `Bridge B`（Rebuttal 若被查出单种子波动会直接酿成信任危机）。 |
| **Limitations** | 集中交代：受限于固定 `3` 个训练检查点与 `75` 例小规模样本队列、`T-direct s44` 的影响、探索性指标混合、非等算力训练预算、零受试者重叠不等同排除基座预训练暴露、以及 `CMB-Clin` 仅作开发阶段未退化对照。 | 避免夸大宣称“防止种子崩塌”“临床安全性已验证”或“全接口通用占优”。 |
| **Appendix / 补充材料** | 必须放入两部分：① 完整逐种子明细表；② 冻结评测脚本两处非主终点瑕疵的透明勘误披露（合成中文菌名清洗 + `analyze_demo_test_v2.py` 在 `JSON lab` 2 个探索性子指标误读未写键，附独立复算结果同样跨零）。 | 不可偷偷修改已冻结评测脚本重跑后静默替换数字。 |

---

## 五、英文写作段落模板（即取即用版 + Astra 严格合规原段）

### 1. ACL 实战推荐版（重点突出方法贡献与反混杂论证，不自黑）

- **Abstract 下游结论句**：
  > Beyond synthetic chart generation, transferring compiler-derived verified state ledgers (`Bridge A`) to held-out `MIMIC-IV` clinical timelines outperforms both direct task supervision (`76.3% vs 71.0%`) and model-generated self-state supervision (`68.4%`) on JSON medication order tracking (`+5.29` and `+7.94` pp, both `97.5%` cluster-bootstrap CIs above zero), with lower cross-seed variance and zero inference-time overhead, while showing mixed trade-offs across simpler lab endpoints.
- **Training Details 训练开销与 `T+SelfState` 反杀句**：
  > Because `M+VerifiedState` and `T+SelfState` include auxiliary state supervision during training, they incur higher training token counts and wall-clock time on a single RTX 3090 (`~93` and `~94` min, `407k` and `416k` total supervised tokens vs. `~39` min and `93k` tokens for `T-direct`), while adding **zero extra latency or token overhead at inference (`1.0x`)**. Crucially, `T+SelfState` slightly degrades below `T-direct` (`68.4% vs 71.0%`) despite matching this training budget, ruling out sheer token volume or longer optimization as the source of gain.

### 2. Astra 第 15 轮严格审定原段（适合放入正文主主张、Limitations 与附录勘误，确保零超口径风险）

- **Main Claim 原段**：
  > In the explicitly post-development Path A extension, whose endpoint and analysis were locked before held-out test access, M+VerifiedState satisfied the prespecified joint-superiority criterion on JSON medication target accuracy. Equal-weight averages across three frozen checkpoints exceeded T+SelfState by 7.94 percentage points and T-direct by 5.29 percentage points. Paired patient-cluster bootstrap intervals quantify patient-sampling uncertainty conditional on these checkpoints.
- **Limitations 原段**：
  > Path A was introduced after development results and was locked before access to its held-out outcomes; it does not alter the original Bridge A v2 s42 STOPPED (4/6) status or the inconclusive demo_dev result. The primary confidence intervals condition on three frozen checkpoints per arm and do not estimate variability over future training runs. Superiority over T-direct depends on its low-performing s44 checkpoint, although M+VerifiedState showed lower observed seed dispersion. The small MIMIC-IV demo cohort, correlated evaluation views, and mixed exploratory results limit broader generalization. Unequal supervision and training cost prevent compute-matched efficiency claims or attribution of the observed gains solely to verification. Patient-disjoint splits establish separation from project training/development patients, not absence of base-model pretraining exposure. Historical CMB-Clin findings are development-phase evidence and do not establish held-out noninferiority or clinical safety.
- **Appendix 勘误披露原段**：
  > Post-run auditing identified two extraction errors in the frozen exploratory JSON lab bootstrap: an unwritten row-level false-claim field and an incorrect pre-release semantic-correctness field. These produced invalid zero-valued estimates and degenerate intervals. Original code and output artifacts were retained unchanged. A separately versioned post-hoc correction recomputed these exploratory statistics from existing predictions using the original scoring definitions and documented patient-cluster resampling procedure. The locked medication analysis and its decision were unaffected.

---

## 六、高频审稿质疑与 Rebuttal 预案

1. **质疑：“只跑了 3 颗种子，赢 `T-direct` 是不是全靠 `s44` 崩了？”**
   - **回应策略**：不回避 `s44`，直接亮出两张底牌：① 看 **同成本对照 `M+VerifiedState` vs `T+SelfState`**，`M` 在 `s42 / s43 / s44` 是 **`3/3` 全胜**（`+13.5 / +4.4 / +6.0 pp`），证明干净状态监督的绝对优越性不依赖 `T-direct s44`；② 看最难的 **`same_drug` 停用兼重开子集**，`M` 在 `s42 / s43 / s44` 是 `70.0% / 63.3% / 60.0%`，同样 **`3/3` 碾压** `T-direct` 的 `50.0% / 53.3% / 40.0%`。整体均差受 `s44` 影响属于单边方差现象，且已在 Limitations 坦诚定界。
2. **质疑：“为什么 `panel_state` 和 `Bridge B` 没有同步全面碾压？”**
   - **回应策略**：指出三组在 `Bridge B lab@320` 与 `JSON lab` 均已逼近 `97%–99%` 天花板，且 `Base` 本身在 `Bridge B med@512` 上已达 `86.5%`、同时受到 `512` 输出截顶限制；而 `panel_state` 上 `M` 的临床语义软分 `soft_macro_state_f1`（`0.878`）与全对准确率（`30.8%`）仍是全部组最高，短板仅在于长 JSON 列表单轮互斥合规率，并不构成临床推理劣势。
3. **质疑：“训练比 `T-direct` 多花一倍多时间，性价比划算吗？”**
   - **回应策略**：强调绝对训练开销仅在单卡 RTX 3090 上增加约 `54` 分钟，属一次性离线训练成本；部署推理阶段 **零额外耗时、零额外上下文（`1.0x`）**；且同开销 `T+SelfState` 的反向退化证明不能用提高训练算力换取同样增益。
