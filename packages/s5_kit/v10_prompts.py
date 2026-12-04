# -*- coding: utf-8 -*-
"""Clean, Disease/Drug-Agnostic Modular Causal Prompt Builders for MedCourse v1.4.0.

Architecture:
  SYSTEM (invariant) + CORE rules + surgical conditional block + causal/prefix facts + schema.

Covers:
  - L2 Planner: SYSTEM_PLANNER_V10, PLANNER_CORE, CONDITIONAL_PLANNER_BLOCKS, build_v10_script_prompt, build_v10_l2_retry_hints
  - L2 Clinical Critic: SYSTEM_CLINICAL_CRITIC_V10, CRITIC_TASK, CRITIC_SURGICAL, build_v10_critic_payload_and_prompt
  - L3 Writer (MedCourse): SYSTEM_WRITER_V10, ROLE_GUIDES, build_v10_role_guide, build_v10_turn_prompt
  - L3 Writer (NHS-style Prefix-Only Baseline): build_prefix_only_turn_prompt
"""
import datetime as dt
import json
import math
import re

import v10_event_projector as _v10_proj


def _add_days_str(admit_date_str, offset):
    d0 = dt.date.fromisoformat(str(admit_date_str))
    return (d0 + dt.timedelta(days=int(offset))).isoformat()


def _ts(day, hm):
    return (int(day), str(hm or "00:00"))


def _dump(value):
    """Serialize structured payloads consistently without losing any field or precision."""
    return json.dumps(value, ensure_ascii=False)


_V10_TIME_POLICY = (
    "结构化时间字段与病历正文展示分开处理；既有JSON时间字段名、类型及空值契约保持不变。\n"
    "文首记录时间、入出院时点（入院第0天09:30、出院第los天10:00）、手术与麻醉关键起止、有创操作与导管关键节点、急诊抢救/静脉溶栓及围术期抗栓安全间隔保留精确HH:MM；适用专篇的专门时间规范仍须遵守。\n"
    "常规检验检查、常规医嘱与日常床旁观察在正文中按日期（YYYY-MM-DD）、住院日或临床阶段自然叙述，不逐项罗列开具、回报、决策与执行时分。\n"
    "同日同阶段的常规检查与常规医嘱，包括显式trigger_exam_id关联，其常规因果关系按跨日顺序、阶段边界及经核验的结果状态判断；不得仅因合成HH:MM相差数分钟至数十分钟而阻断。生成时仍应尽量安排自然合理的先后顺序。\n"
    "上述容差不适用于入院截断、文书事实窗口、待回报状态、手术/麻醉/有创操作边界或安全关键间隔；跨日或跨阶段依赖倒置仍须阻断。\n"
    "正文可用事实以当前经核验投影为准；同日不等于已回报，降低正文时间粒度不得把未回报或窗口外事实写成既得事实。"
)

_V10_OUTPATIENT_ROUTE_POLICY = (
    "本方案中，出院续用医嘱（discharge_med=true）仅适用于院外可居家自主给药或合规随访续用的给药途径（如口服、吸入、外用、居家皮下制剂等），是否合理仍须结合临床指征、制剂特征、患者执行能力与随访条件综合审定；仅凭途径本身不构成自动通过依据。\n"
    "须依托住院静脉或侵入性输注执行的医嘱（包括静脉滴注、静推、静注、泵入、鞘内及动脉给药）及细胞毒注射化疗方案，出院前必须按指征规范停用或序贯转换，严禁设为discharge_med=true。\n"
    "严禁为迎合出院途径限制而省略必需治疗、无指征强行换药或篡改剂量；真实临床冲突由结构化临床审查按其既有协议处理，其他阶段不得擅自新增返回字段或通过文字修订改变临床方案。"
)

_V10_DOCUMENT_FACT_POLICY = (
    "每份文书的事实窗口以document_contract、对应doc_context及经核验投影为准；文首记录时间不自动扩展角色窗口。仅陈述窗口内已发生或已可用的事实，未来事项仅能作为有依据的计划表达。\n"
    "检查开具日期与实际回报日期不得混用；今日回报不得改为昨日回报，待回报不得改为已回报。\n"
    "出院记录（DS）的「入院情况」与「入院诊断」严格保持入院截断快照，入院后取得的分期、分型与转归写入「诊疗经过」与「出院诊断」。\n"
    "医嘱起始时刻等于当前文书时刻（start_ts == doc_ts）即属当时已启用，是否继续执行须结合停止时点与暂停窗口判定。\n"
    "全住院台账仅用于核对前后一致性，不得据此要求早期文书提前补写后来才回报的检查结论或分期分型。"
)

_V10_DOCUMENT_STYLE = (
    "正文使用规范中文医学表述与自然段，严格保留指定文书的中文小节标题与顺序。\n"
    "病历正文不输出Markdown标记、中心圆点、占位符、注记说明或元话语；保留指定中文标题及必要医学标点。\n"
    "已发生事件的日期，在来源明确时使用完整YYYY-MM-DD，或相对于本文书核验截止时刻明确无歧义的「今日」「昨日」「住院第X天」。禁用「前日」及孤立的省略年份日期。住院日按统一口径计算；来源日期不完整或无法确定时，保留其已知精度，不推算补齐。日期格式规范不得改变事件发生时间、回报时间或当时可知状态。\n"
    "不把JSON字段名、证据编号或内部状态标签直接抄入病历正文。"
)

SYSTEM_PLANNER_V10 = (
    "你负责生成纵向住院病例的结构化临床剧本。\n"
    "遵守画像、字段契约、知识卡与适用的CDSS校验结果；合成事实须有临床依据并保持因果与剂量安全自洽，不得虚构工具结论。\n"
    "仅输出合法JSON；自然语言字段不得含占位符、Markdown、中心圆点或元说明，JSON结构所需括号不受此限制。\n"
    + _V10_TIME_POLICY
)

PLANNER_CORE = (
    "以画像 admit_date 为入院第0天基准（院前急诊/门诊日期须与第0天及主诉病程一致）。生成第0天至第los天的完整剧本；入院初诊截断为第0天09:30，出院截断为第los天10:00，出院床旁观测不晚于出院截断。\n\n"
    "诊断：\n"
    "1. 确诊->确诊：入院截断前已有足够依据，写入prior_evidence_source，confirm_exam_id=null；prior_evidence_source限病史、查体或入院截断前已获院前记录（引用院前检查须同步写入hpi或past_history），严禁引用入院后检查结果。\n"
    "2. 疑似->确诊：confirm_exam_id指向入院后已回报、模态匹配的abnormal_diagnostic检查；入院诊断不得包含尚未回报的分型或病原学结论。\n"
    "3. 疑似->疑似：confirm_exam_id=null。\n"
    "4. pre_existing须有既往客观依据，admit_finding须在入院截断前成立；二者at_admission=true、exam_id=null，basis限病史、查体或入院截断前院前资料。inpatient_new须绑定支持它的入院后exam_id，at_admission=false。\n"
    "5. clinical_distinction仅使用入院截断前依据，exclude_exam_id=null；excluded_inpatient须绑定入院后回报且支持排除的检查，不得扩大阴性检查的排除范围。\n"
    "6. 体格检查与分期终诊自洽：general_pe与specialty_pe对关键脏器阳性体征须一致（避免general_pe写阴性而specialty_pe写阳性，可直接写「详见专科情况」）；临床分期/分级须与已回报exams实测值一致；住院期间治疗的明确并发症须计入secondary_diagnoses；若住院病理/病原学或关键检查进一步明确了分型或分级，须填写diagnosis_plan.discharge_dx_full，并在refinement_exam_ids列出支持该终诊细化的exam id列表（否则填[]）。\n\n"
    "检查：\n"
    "按指征安排，不设数量配额。每项id唯一，复查独立编号；开具日不晚于回报日，同日常规项目的合成时分按统一时间政策处理，长时程采集与微生物培养周转须符合跨日与临床真实周期（对确需跨日周转且非待回报的上述项目，结果日应晚于开具日）。\n"
    "出院未回报项标记pending_at_discharge=true，不得作为已获结果或诊断依据，且其预计result时间须晚于出院截断（第los天10:00）。\n"
    "order_hm、result_hm按契约填写符合临床场景的时分，重点保证跨日顺序、临床阶段与结果状态准确；不得统一强制为日间。\n"
    "允许术前预开术后复查医嘱；对于明确在某次手术或有创操作结束后采检的复查，实际采检应在该次操作结束后，result_hm表示结果可用时间且不得早于采检时间，跨日时须同步填写正确日期。\n"
    "严禁把当日入院后才回报的exams（order_day=0且result_hm>09:30）重复写成hpi/prior_evidence_source中的「今日来我院急诊已查示…」；hpi内若引用急诊/院前结果，须为前一日/外院/截断前真实已获结果，且不得与exams中入院后新开检查重叠。\n\n"
    "治疗：\n"
    "仅记录有指征的药物与支持处置，写明target_condition、indication及契约规定的decide/start/stop字段；跨日与跨阶段须满足依据先于决策、决策先于执行，同日同阶段常规事件按统一时间政策处理。\n"
    "依检查决策时绑定trigger_exam_id；该检查须在对应决策阶段已回报，满足order_day<=result_day<=decide_day，且不得跨越入院截断、手术边界或其他明确证据边界。不得仅凭同日常规合成HH:MM微差判定依赖倒置；症状与床旁依据须可在对应日期及临床阶段追溯。\n"
    "剂量、频次、途径、指征、暂停窗口或有效区间不同的医嘱分别记录，仅合并完全重复条目。用药有效区间为[start,stop)，前条stop等于后条start不算重叠；hold_windows沿用既有投影语义。\n"
    "需依器官功能参数（如血肌酐/肌酐清除率）核定剂量的药物，决策前须有已回报化验或在hpi/past_history写明近期基线值（仅写在indication中无效）；急性工况变化时须重新评估。\n"
    "各医嘱的indication、各暂停窗口的reason及手术preop_eval，分别以对应决策、暂停决策或评估截止时刻为知识边界。仅可引用届时已获知的病史、观测及已回报结果；不得引用此后才获知的信息或疗效作为此前依据。hold_windows.reason仅写暂停启动当时已知的临床原因，严禁预写未来累计停药总天数或术后恢复结局。初始医嘱的indication仅写决策当时已知指征，勿预写数日后复查结果或后续降阶梯经过（已由后续病程及stop窗口体现）。后续确立的诊断不得追认为此前已确诊；此前已有证据支持的怀疑或鉴别判断，可按当时证据及确定性表述。事件已发生但结果尚未回报，不等于结果已知。\n"
    "home_medications记录院前长期规律慢病用药基线及交接意图（无院前长期慢病用药时明确填[]）；medications是院内医嘱执行的唯一来源。同一药物同时出现时属于同一药物的不同阶段，不重复计算疗程；inpatient_action不产生院内执行区间，院内启停与暂停以medications为准；discharge_action为adjust或stop时须在note或出院医嘱中写明调整后的具体方案或原因。\n"
    "discharge_med=true时stop_day和stop_hm均为null；已停医嘱discharge_med=false。出院时实际继续/暂停状态由hold_windows与出院截断共同判定。\n"
    "给药途径与制剂须与当前进食/禁食、胃肠功能及器官状态相容；高警示静脉输注、降糖及血管活性制剂须写明配液浓度/滴速或监测目标，且iv_rate_spec中的药物总量、配液容积、推注/泵注速率与持续小时数须严格满足物理乘积恒等，严禁出现倍量/数量级冲突。\n"
    "微生物培养与药敏回报后须按实调整抗菌谱（及时停用无指征冗余覆盖，口服序贯须有药敏或指南依据），阶段性培养报告须保留阶段限定表述，明确菌血症或传染隔离须在出院前形成复查/接续或隔离闭环。\n"
    "腔道机械性梗阻合并发热或活动性感染时，严禁未经先行引流减压与感染控制直接安排一期碎石或高危根治手术；若已确诊梗阻病灶仅行临时引流减压而未同期清除，出院前须有明确取除/排出证据或二期清除随访闭环。\n"
    "对合并高危基础病（如糖尿病、肾功/电解质异常）启用激素或高危治疗并安排安全监测（如全天血糖谱、电解质/肾功复查）时，须在exams或daily_states.bedside_monitoring闭环记录监测结果与临床反馈；有限疗程药物请在planned_course_days标明总疗程整数天数。\n"
    "非手术病例全流程（含检查名、用药指征与病程/出院正文）严禁使用「术后即刻/术后第X天/切口」等外科术后词，介入或穿刺操作改写为「操作后即刻/操作后第1天」；已实施的血管介入、内镜或超声引导穿刺/阻滞治疗请在supportive_actions完整记录起止时间并设is_invasive_procedure=true，并在action中写清所用药物名称/浓度剂量/靶部位或监测措施。\n"
    + _V10_OUTPATIENT_ROUTE_POLICY
    + "\n\n床旁观测：\n"
    "daily_states覆盖0..los每天，第0天至少有一条obs_hm<=09:30的观测。体征符合年龄与病情，general_pe心率与入院P一致。\n"
    "第0天及日常晨间查房（如09:00）观测引用的常规化验须满足result_hm<=obs_hm，不得在09:00观测中引用10:00才回报的结果。\n"
    "仅记录截至对应观测日期与临床阶段已发生的情况（尚未回报检查严禁写入bedside_symptoms_signs或bedside_monitoring）；有监测指征时填写bedside_monitoring，每日聚焦变化与关键监测（约40-80字/日），避免逐日复写。\n\n"
    "体重与输出契约：\n"
    "weight_kg为合成设定体重，weight_source固定为synthetic_profile，不得描述为床旁实测。\n"
    "字段名、枚举与类型严格遵守下方契约；有指征的数组按实填写，无特殊指征的可选数组（包括supportive_actions）可为空数组，不用无依据诊断或治疗凑数。\n"
    "安全必需治疗与画像存在真实冲突时，应由临床校验返回constraint_incompatible，不得靠遗漏必要治疗掩盖。"
)

CONDITIONAL_PLANNER_BLOCKS = {
    "surgical": (
        "本例实施治疗性手术，treatments.surgery必须填写完整对象。\n"
        "do_day位于1..los-1。保留既有手术时间戳字段并满足：\n"
        "(plan_decide_day,plan_decide_hm) <= (do_day,pre_hm) < (do_day,planned_op_start_hm) < (do_day,planned_op_end_hm)；\n"
        "(do_day,pre_hm) < (do_day,op_start_hm) < (do_day,op_end_hm) <= (do_day,post_hm)。\n"
        "计划手术起止与实际起止分别记录，不要求机械相等；preop_trigger_exam_id非空时其结果须在plan_decide时已可用。\n"
        "若术前日先行分期引流、减压或置管操作，须按实际日期记入treatments.supportive_actions，treatments.surgery仅填写do_day当日确定性主手术（勿把跨日分期操作合并写入同一surgery对象）。感染性梗阻经急诊引流/减压后再行二期择期手术时，术前必须安排感染控制复查指标（如血常规/CRP复查并回报于术前），避免术前小结仅沿用入院初值。\n"
        "术前观测不得写成已发生的术中操作或术后状态；手术日术后观测须满足op_end_hm <= obs_hm <= post_hm，并注明实际观测地点，病房观测不得早于实际返房。\n"
        "anesthesia_and_pacu_detail须按实际麻醉方式、处置路径及适用性提供围麻醉核心要素，包括相关用药名称、剂量及单位（静脉诱导单次给药剂量与单位须按weight_kg核对安全合理，微克级药物严禁把持续泵注配液总量写成单次诱导静注），气道或穿刺/导管处置，液体输入量、估算失血量、尿量，以及适用的复苏评估（如Steward/Aldrete评分）和转运节点；进入PACU者，实际出PACU与安返病房时刻均须晚于op_end_hm且不晚于post_hm（二者分别按实际记录，不默认同一时刻，跨午夜须核对完整日期时间），若写PACU观察分钟数须等于pacu_in_hm至出PACU时刻（未单列时至ward_return_hm）之差。\n"
        "has_pathology=true时在exams记录病理检查（开具日order_day>=do_day）；标本取得、实际送检与结果回报按已有真值区分并核对，送检不等于已回报，intraop_detail严禁在石蜡病理回报前提前泄露最终病理分型/亚型名称（若确实施术中冰冻切片，须在exams单列do_day当日冰冻病理条并记录回报时刻，否则仅写大体所见与标本送检）；has_drain=true时如实记录留置及后续拔除（未拔除时拔除字段为null），has_drain=false时不虚构引流。\n"
        "手术、麻醉穿刺/拔管、有创操作及围术期抗栓安全间隔保留精确HH:MM并按适用CDSS核验。术前评估（preop_eval）若提及院前已停用抗血小板或抗凝药，累计停药天数须为院前停药天数与住院至手术日天数之和（避免静态沿用入院当日天数）；非感染性择期手术术前不得存在未排查的高热（T>=38.0℃）；全麻气管插管机械通气病例的intraop_detail严禁写「保留自主呼吸」。"
    ),
}

SYSTEM_CLINICAL_CRITIC_V10 = (
    "你是临床药师与高年资主治医师，负责结构化住院剧本的临床安全审查，只报告阻断级问题。\n\n"
    "允许阻断：\n"
    "明确的剂量、途径、频次、适应证、器官功能适配或禁忌错误；关键跨日/跨阶段因果或明确证据依赖矛盾；安全必需治疗遗漏；画像与安全必需治疗不兼容。\n"
    "仅当某项缺失参数确实使当前方案安全性无法判断时，返回insufficient_info并指明受影响对象与所缺参数。\n\n"
    "不得因随访宣教、可选营养支持、支持处置数组为空、措辞偏好或无关同日常规事件的合成HH:MM微小差异而阻断。\n"
    "不得否定指南允许且与本例参数相容的等效维持方案。\n"
    + _V10_TIME_POLICY
    + "\n"
    + _V10_OUTPATIENT_ROUTE_POLICY
    + "\n\n返回规则：\n"
    "无阻断：pass=true，status=pass，issues=[]。\n"
    "确定违规：pass=false，status=violation。\n"
    "关键安全参数不足：pass=false，status=insufficient_info。\n"
    "安全必需治疗超出画像：pass=false，status=constraint_incompatible。\n"
    "多类问题并存时按constraint_incompatible、violation、insufficient_info顺序选择status。\n"
    "每条issue写清对象、证据与一项可执行修正；先输出checks核查对象、最后输出pass与status，仅输出合法JSON：{\"checks\":{\"laterality_and_anatomy\":\"...\",\"spectrum_and_dosing\":\"...\",\"indication_and_organ_score\":\"...\",\"timeline_and_course\":\"...\"},\"issues\":[],\"status\":\"pass\",\"pass\":true}，或同键名失败对象；自然语言字段不得含占位符、Markdown、中心圆点或元说明，JSON结构所需括号不受此限制。"
)

CRITIC_TASK = (
    "审查下方完整病例事实与顶部的 `safety_audit_summary`；只返回当前仍存在的阻断事项，已修正问题不重复提出。\n"
    "同日同阶段常规检查与常规医嘱不仅凭合成HH:MM微差阻断；但文书因果截断、停药/手术/穿刺安全窗口及药物禁忌不适用此容差。请聚焦四大通用临床安全红线审查（缺关键参数导致无法判安则返回insufficient_info，勿补造）：\n"
    "1. 用药禁忌、器官适配与输注算术：结合患者年龄、性别、体重、肾功能（eGFR/CrCl）及肝功能核查全部在用与出院带药，严禁严重肾损害/器官功能禁忌或配伍禁忌用药；核查高警示静脉输注（含麻醉维持泵注与静脉补液电解质）是否具备稀释液/浓度/泵速且满足总量-容积-泵速-时长物理乘积自洽，无院外禁带静滴/化疗医嘱；\n"
    "2. 围术期、麻醉与有创操作安全闭环：核查抗栓/抗凝药物停用与术后重启安全间隔（兼顾椎管内麻醉与全麻手术），校验 `surgery.postop_plan` 文本所述重启时点/方案与 `medications` 实际起停一致；核查硬膜外导管、引流管与填塞物具备明确拔除/取出闭环，梗阻伴活动性感染安全顺序与病灶清除闭环完整，有创操作/介入具备关键药物或器械监测参数；\n"
    "3. 诊断分期、分级与客观证据自洽：核查主诊断、discharge_dx_full 及伴随诊断的分期/分级与既往史（如既往最高血压）、一般/专科查体及已回报检验/影像/病理严格一致；同诊断内无相互冲突的分级并列；住院新发且已治疗并发症须列入 secondary_diagnoses，严禁提前泄露后日/后阶段证据；\n"
    "4. 急危重症标准处置与安全监测闭环：核查急重症时间窗核心处置（如急症再灌注等）或明确记录的禁忌症/患方拒绝；核查糖皮质激素血糖谱及启用/恢复影响肾功或血钾等药物后的必要复查监测反馈闭环；\n"
    "如安全必需治疗或有创干预确与画像约束冲突且无法安全解决，返回pass=false且status=\"constraint_incompatible\"。"
)

CRITIC_SURGICAL = (
    "本例为手术病例：按实际计划、术前、术中、术后边界及安全间隔核查（计划时间允许合理不同于实际时间）：\n"
    "1. 核对手术、神经轴穿刺/硬膜外导管拔管精确时点与围术期抗栓药物的班次/小时安全间隔（结合药物层级与适用CDSS判断，且preop_eval或indication中所写停药间隔须与真实时刻差一致）；\n"
    "2. 核对手术当日禁食水与口服慢性病维持药的暂停/错峰衔接；\n"
    "3. 核对拆线/引流拔除安排及手术同日术前/术后分界（不对术日无关常规检验做分钟苛责）；\n"
    "4. 核对拟定手术方案、实际实施与术后计划在术式、入路及操作细节上是否可解释地一致（允许有据可查的术中变更，不按术式名称机械推断固定体位或孔道数目；术前日先行实施的分期引流或置管记入supportive_actions、treatments.surgery仅记录do_day主手术属合规契约表达，不得因surgery仅单条主手术阻断）。"
)

SYSTEM_WRITER_V10 = (
    "你是一名三级甲等医院住院医师，依据当前文书类型、事实窗口与临床记录撰写本篇住院病历。\n"
    "1. 仅依据当前事实窗口撰写；计划、待报、已实施和已回报须明确区分，不得把后续结果写成早期事实或决策依据。\n"
    "2. 检查开具与回报时间不得混用；入院情况与入院诊断仅反映入院时已知信息。\n"
    "3. 不补造数值、体征、处置或正常结论；缺失不等于正常。\n"
    "4. 核验参考仅供内部核对；正文只写与本篇记录或决策有关的事实，不复述参考格式、无关阴性项或无临床意义的精确时长。\n"
    "5. 保留指定中文小节及顺序。文首及关键诊疗（入出院、手术/麻醉/PACU、独立有创操作、抗栓/抢救安全间隔）保留已提供的时间精度，常规事项按日期（YYYY-MM-DD）或临床阶段自然叙述，不补造时分，不用「前日」。后续病程聚焦变化与决策，避免重复既往信息；仅输出纯文本正文，不含 Markdown、中心圆点、方括号占位符、内部字段名或元说明。"
)

ROLE_GUIDES = {
    "HR": (
        "请撰写【入院记录】，不含姓名；文首按document_contract标注记录日期时间（含HH:MM）。\n"
        "按以下标题顺序：\n"
        "主诉：\n现病史：\n既往史：\n个人史与家族史：\n体格检查：\n专科情况：\n辅助检查：\n入院诊断：\n"
        "按已提供信息记录病史陈述者（未给出时不编造）与过敏史。体格检查列T/P/R/BP及已知基线体重（kg）；一般查体与专科阳性体征保持一致，必要时写“详见专科情况”。"
        "辅助检查区分院前或急诊已获结果与入院后待报项目，不把后者写成结果。"
        "入院诊断按1、2、3实际条目编号，无伴随诊断只列主诊断，不写空白序号。"
    ),
    "FP": (
        "请撰写【首次病程记录】，文首写当前日期时间（含HH:MM）、年龄及科室。\n"
        "按以下标题顺序：\n"
        "病例特点：\n初步诊断：\n拟诊讨论：\n鉴别诊断：\n诊疗计划：\n"
        "病例特点提炼核心症状、体征及已获关键结果，不复抄入院记录。初步诊断按实际条目编号。"
        "拟诊讨论说明主诊断依据；鉴别诊断结合当前信息说明支持、反对或仍待明确之处，证据不足不写“已排除”。"
        "未回报或尚未开具的检查（含胸片、CT、超声、培养等简称及全称）严禁写成「未见异常/阴性/不支持」。"
        "诊疗计划交代核心治疗指征与评估要点，待报检查和拟行处置保留其未完成状态。"
    ),
    "SUP": (
        "请撰写document_contract指定的上级医师查房记录，文首写当前日期时间（含HH:MM）及文书名称。\n"
        "重点记录病情变化、新证据及其对诊断和治疗的影响，并说明医嘱调整或维持依据。\n"
        "饮食、活动与当前医嘱及床旁状态一致。不编造检查，不把床旁指脉氧写为动脉血气。高年资查房侧重已有事实支持的总体策略、主要风险及后续评估，不机械复述前次查房。"
    ),
    "PRE": (
        "请撰写【术前小结】，文首写当前日期时间（含HH:MM）及术前小结。\n"
        "按以下标题顺序：\n"
        "简要病情：\n术前诊断：\n手术指征：\n拟施手术名称和方式：\n拟施麻醉方式及ASA评估：\n注意事项：\n"
        "已完成评估如实陈述，拟行手术及术后注意事项用自然临床计划语气表述（清楚区分术前现状与术后预案即可，无需逐分句重复计划词），严禁把尚未实施的操作或术后状态写成已发生事实。"
    ),
    "OP": (
        "请撰写【手术记录】，文首写当前日期时间（含HH:MM）及手术记录。\n"
        "按以下标题顺序：\n"
        "手术日期及起止时间：\n术前诊断：\n术中诊断：\n手术名称：\n手术医师及麻醉方式：\n手术经过及术中所见：\n术后去向与送检：\n"
        "保留实际手术起止HH:MM，如实记录术中操作、发现、置管、标本及出入量；内容止于op_end_hm；去向按已明确事实记录，计划去向保留计划语义，不并列备选，不写其后PACU复苏评分、苏醒拔管过程或实际返房情况。"
    ),
    "ANES": (
        "请撰写【麻醉与术后复苏记录】，文首写当前日期时间（含HH:MM）及麻醉与术后复苏记录。\n"
        "按以下标题顺序：\n"
        "手术日期与起止时间：\nASA分级与术前评估：\n麻醉方式与诱导/维持用药：\n术中生命体征与出入量监测：\nPACU复苏评分与出室返房生命体征：\n"
        "按实际麻醉方式记录适用项目，不适用项目不强行补写；仅转写窗口真值中已发生的麻醉起止、适用穿刺/拔管及PACU出室/返房关键HH:MM（不默认出PACU与返房同一时刻，亦不把缺失解释为零或正常）；依据真值写入相关用药（名称、剂量及单位）、气道或导管处置、液体输入/估算出血/尿量及适用的复苏评估，真值缺失细节时不自行补造；严格区分单次静脉诱导负荷量（微克级按体重核对）与持续泵注配液总量，严禁将配液总量写成单次静注。"
    ),
    "POST": (
        "请撰写【术后首次病程记录】，文首写当前日期时间（含HH:MM）及术后首次病程记录。\n"
        "按以下标题顺序：\n"
        "手术时间：\n术中诊断：\n手术方式：\n麻醉方式：\n手术简要经过：\n术后床旁生命体征与意识：\n术后处理措施：\n术后应当特别注意观察的事项：\n"
        "简述已完成操作与手术起止时间，手术入路/孔道数量及器官切除范围须严格忠实于手术记录真值（保留器官术式严禁套写「残端」），使用对应术后床旁观测与体征，不用术前体征替代，不复写完整手术步骤。"
    ),
    "DAILY": (
        "请撰写【日常病程记录】，文首写当前日期时间（含HH:MM）及日常病程记录。\n"
        "围绕本次记录覆盖时段，简述症状体征、监测变化、新结果及治疗调整或维持理由。\n"
        "停调药物仅引用决策前已知依据，不补造复查值。病情平稳时记录已知状态及既定观察重点，不抄完整药单，不写机械时分流水账。\n"
        "若涉及腹腔/腔镜切口孔数或解剖残端，须与手术记录真值完全一致（保留器官严禁套写残端）；非手术病例严禁使用「术后即刻/术后第X天」等外科术后词，介入或穿刺操作改用「操作后即刻/操作后第1天」。"
    ),
    "DS": (
        "请撰写【出院记录】，抬头写性别、年龄、已知体重、科室、入出院时间（含HH:MM）及住院天数。\n"
        "严格按以下六小节：\n"
        "入院情况：\n入院诊断：\n诊疗经过：\n出院诊断：\n出院情况：\n出院医嘱：\n"
        "入院情况与入院诊断保持入院快照（入院情况建议简明写入入院实测T/P/R/BP及关键阳性体征）。\n"
        "诊疗经过择要串联关键日期、证据、治疗性有创操作（含术前分期介入/引流置拔管及主手术）与核心用药变化；停药依据须在停药前已知。诊疗经过写明启停药物时给药途径（皮下/静脉/口服等）须忠实于真值，严禁混淆途径；保留器官术式严禁套写「残端」；有明确培养时长或阶段限定的微生物/病理结果须保留原文阶段表述，不简化为笼统阴性；非手术病例全篇严禁使用「术后即刻/术后第X天」，介入/穿刺操作改用「操作后即刻/操作后第1天」。\n"
        "出院诊断完整列入住院期间成立的诊断，包括已治疗好转者；不将已排除拟诊或单纯阳性检查列为确诊；若住院病理/关键检查进一步明确了分型分级（以当前主诊断/discharge_dx_full为准），出院诊断主诊断须采用更新后终诊而非沿用术前考虑。已明确诊断的慢性器官功能不全（如CKD/eGFR持续降低、慢性心衰等）在诊疗经过或出院情况中严禁概括为「未见明显异常」或「正常」。\n"
        "出院医嘱按真实给药途径分列有效出院带药清单（严禁将皮下或注射剂并入口服列表），逐项写清剂量、途径与频次；暂停中药物按暂停清单交代已有暂停原因及恢复条件，已停医嘱不列继续用药。\n"
        "疗程、复诊及复查按提供计划记录，不补造总疗程或恢复条件，不把院外计划写成住院已完成检查。住院期间已回报的病理、培养及关键影像结果必须在诊疗经过与出院诊断中落实，出院医嘱严禁残留「待病理回报」「等待病理结果」等与已回报事实矛盾的旧表述。"
    ),
}

WRITER_FOOTER_V10 = "提交前核对记录时间、小节及事实状态与当前窗口一致；仅输出病历正文。"


def _compute_synthetic_weight_kg_v10(profile):
    """Deterministic synthetic profile weight for dosing/CrCl modeling (explicitly synthetic, never measured)."""
    if profile and profile.get("synthetic_weight_kg") is not None:
        return round(float(profile["synthetic_weight_kg"]), 1)
    age_val = float((profile or {}).get("age") if (profile or {}).get("age") is not None else 40.0)
    sex = str((profile or {}).get("sex") or "")
    if age_val < 14.0:
        return round(max(3.5, min(55.0, age_val * 3.0 + 4.0)), 1)
    if age_val < 18.0:
        return round(50.0 + (age_val - 14.0) * (2.5 if sex == "男" else 1.5), 1)
    base = 66.0 if sex == "男" else 56.0
    if profile and profile.get("pregnant"):
        base += 8.0
    elif age_val >= 70.0:
        base -= 4.0
    return round(base, 1)


def _planner_shape(profile, weight_kg):
    """Build exact Layer-2 Planner JSON schema conditionally excluding surgery/perioperative enums when surgical=False."""
    basis = [
        "empiric_admission",
        "symptom_or_exam_trigger",
        "chronic_continuation",
        "bedside_status",
    ]
    if profile["surgical"]:
        basis += ["postop_routine", "perioperative_prophylaxis"]

    shape = {
        "dept": profile["dept"],
        "weight_kg": weight_kg,
        "weight_source": "synthetic_profile",
        "chief_complaint": "string：症状及明确持续时长",
        "hpi": "string：与主诉时长一致的现病史",
        "past_history": "string：既往病程、客观依据及明确药物/食物过敏史",
        "personal_family_history": "string：符合画像的个人史与家族史",
        "general_pe": "string：完整一般查体",
        "specialty_pe": "string：专科查体",
        "diagnosis_plan": {
            "trajectory": "确诊->确诊|疑似->确诊|疑似->疑似",
            "admit_dx_name": "string",
            "primary_dx_full": "string",
            "discharge_dx_full": "string|null：若住院病理/病原学或关键检查进一步明确了分型、分级或分期（区别于入院/术前考虑），填更新后的完整出院主诊断，否则null",
            "refinement_exam_ids": ["string：仅当discharge_dx_full非空且区别于primary_dx_full时列出支持终诊细化的exam id，否则[]"],
            "admit_state": "确诊|疑似",
            "discharge_state": "确诊|疑似",
            "prior_evidence_source": "string",
            "confirm_exam_id": "string|null",
            "confirm_basis": "string",
            "secondary_diagnoses": [{
                "name": "string",
                "source": "pre_existing|admit_finding|inpatient_new",
                "at_admission": "boolean",
                "exam_id": "string|null",
                "basis": "string",
            }],
            "differentials": [{
                "name": "string",
                "reason": "string",
                "status": "clinical_distinction|excluded_inpatient",
                "exclude_exam_id": "string|null",
                "exclude_basis": "string",
            }],
        },
        "exams": [{
            "id": "string",
            "name": "string",
            "kind": "检验|影像|功能|内镜|造影|穿刺|培养|病理",
            "exam_status": "abnormal_diagnostic|abnormal_secondary|normal_exclusion",
            "order_day": "int",
            "order_hm": "HH:MM",
            "result_day": "int",
            "result_hm": "HH:MM",
            "pending_at_discharge": "boolean",
            "finding": "string",
            "structured_metrics": "object：关键定量指标填标准数值键如lactate_mmol_L/cr_umol_L/egfr/k_mmol_L/na_mmol_L，其余填{}",
            "clinical_response": "string",
        }],
        "treatments": {
            "home_medications": [{
                "name": "string：院前长期规律使用的慢病药名称（无则外层填[]）",
                "generic_name": "string",
                "dose": "string",
                "route": "string",
                "freq": "string",
                "indication": "string",
                "inpatient_action": "continue|hold|switch|stop",
                "discharge_action": "continue|resume|adjust|stop",
                "note": "string：discharge_action为adjust或stop时写明调整后具体方案或理由",
            }],
            "medications": [{
                "name": "string",
                "generic_name": "string：不含剂型规格或厂家品牌的标准药物通用名",
                "dose": "string：数字及单位",
                "route": "string",
                "freq": "string",
                "iv_rate_spec": "string|null：经静脉输注或微泵维持的电解质/血管活性/降压控律等高警示制剂必填稀释液量、浓度与滴速或泵速，其余null",
                "basis_type": "|".join(basis),
                "trigger_exam_id": "string|null",
                "decide_day": "int",
                "decide_hm": "HH:MM",
                "start_day": "int",
                "start_hm": "HH:MM",
                "stop_day": "int|null",
                "stop_hm": "HH:MM|null",
                "hold_windows": [{
                    "start_day": "int：暂停给药医嘱的生效日（不代表末次给药日）",
                    "end_day": "int",
                    "reason": "string：若写具体时长，须明确起止事件并与对应时间戳及「至少」等限定一致，否则仅写「围术期术前暂停」，安全间隔仍按适用CDSS核验",
                    "hold_hm": "可选HH:MM：暂停给药的生效时刻（不代表末次给药时刻）",
                    "resume_hm": "可选HH:MM",
                }],
                "target_condition": "string",
                "indication": "string",
                "planned_course_days": "int|null：有限疗程方案填明确计划总疗程整数天数，慢性长期或按需维持填null",
                "discharge_med": "boolean",
                "discharge_course": "string|null：discharge_med为true时必填出院后剩余疗程天数或长期维持说明，其余null",
            }],
            "supportive_actions": [{
                "action": "string",
                "is_invasive_procedure": "boolean：须单写有创操作或介入记录的侵入性/穿刺/阻滞/内镜操作填true，常规护理监测填false",
                "basis_type": "string",
                "trigger_exam_id": "string|null",
                "decide_day": "int",
                "decide_hm": "HH:MM",
                "start_day": "int",
                "start_hm": "HH:MM",
                "stop_day": "int|null",
                "stop_hm": "HH:MM|null",
            }],
            "surgery": None,
        },
        "daily_states": [{
            "day": "int：0..los",
            "obs_hm": "HH:MM",
            "T": "float",
            "P": "int",
            "R": "int",
            "SBP": "int",
            "DBP": "int",
            "bedside_symptoms_signs": "string",
            "bedside_monitoring": "string",
        }],
    }

    if profile["surgical"]:
        shape["treatments"]["surgery"] = {
            "name": "string",
            "do_day": "int",
            "plan_decide_day": "int",
            "plan_decide_hm": "HH:MM",
            "preop_trigger_exam_id": "string|null",
            "pre_hm": "HH:MM",
            "planned_op_start_hm": "HH:MM",
            "planned_op_end_hm": "HH:MM",
            "anes_start_hm": "HH:MM",
            "op_start_hm": "HH:MM",
            "op_end_hm": "HH:MM",
            "pacu_in_hm": "HH:MM|null",
            "ward_return_hm": "HH:MM",
            "post_hm": "HH:MM",
            "anesthesia": "string",
            "preop_eval": "string",
            "intraop_detail": "string",
            "anesthesia_and_pacu_detail": "string",
            "has_drain": "boolean",
            "drain_remove_day": "int|null",
            "drain_remove_hm": "HH:MM|null",
            "has_pathology": "boolean",
            "postop_plan": "string",
        }

    return shape


def build_v10_script_prompt(
    profile,
    vitals_hint,
    extra_hints,
    pf_hint,
    comorb_note,
    surg_line="",
    preg_note="",
):
    """Build modular, disease/drug-agnostic Layer-2 Planner prompt with conditional blocks and zero non-surgical surgery bloat."""
    if type(profile.get("surgical")) is not bool:
        raise ValueError("surgical必须为bool")
    if type(profile.get("pregnant", False)) is not bool:
        raise ValueError("pregnant必须为bool")

    age = float(profile["age"]) if profile.get("age") is not None else float("nan")
    if not math.isfinite(age) or age < 0:
        raise ValueError("缺少有效年龄")

    los = int(profile["los"])
    if los < 1 or (profile["surgical"] and los < 2):
        raise ValueError("住院天数与画像不兼容")

    weight = _compute_synthetic_weight_kg_v10(profile)
    patient = {
        "sex": profile["sex"],
        "age": profile["age"],
        "age_text": profile["age_text"],
        "weight_kg": weight,
        "weight_source": "synthetic_profile",
        "dept": profile["dept"],
        "primary_dx_raw": profile["primary_dx_raw"],
        "comorbidities": comorb_note,
        "los": los,
        "surgical": profile["surgical"],
    }
    if profile.get("admit_date"):
        patient["admit_date"] = profile["admit_date"]
    if profile["surgical"]:
        patient["suggested_procedure"] = profile.get("suggested_procedure")
    if profile.get("clinical_phenotype_seed") is not None:
        patient["clinical_phenotype_seed"] = profile.get("clinical_phenotype_seed")

    blocks = [
        f"【画像】年龄：{profile['age_text']}；性别：{profile['sex']}\n" + _dump(patient),
        "【生命体征参考，不得冒充既有实测】\n" + _dump(vitals_hint),
        PLANNER_CORE,
        "个人史与家族史范围：" + pf_hint,
    ]

    if profile["surgical"]:
        blocks.append(CONDITIONAL_PLANNER_BLOCKS["surgical"])
    else:
        blocks.append("treatments.surgery必须为null。")

    if extra_hints:
        blocks.append("【本例知识卡】\n" + "\n".join(extra_hints))

    blocks.append(
        "【字段契约】以下字符串描述类型或约束，不是待照抄的病例内容；数组按实际数量填写（若可用 CDSS 工具请先并行调用核验再定稿）。\n"
        + _dump(_planner_shape(profile, weight))
    )
    return "\n\n".join(blocks)


def build_v10_l2_retry_hints(exc, base_hint="", extra_repair_tips=None):
    """Build v1.0.0 Layer-2 retry hint generically without drug/disease hardcoding or fake diagnosis padding."""
    msg = str(exc)
    tips = []
    if "target_unmatched:" in msg:
        tips.append("target_unmatched 修正指引：仅依据真实症状/体征/检验写清该药的 target_condition 与适应证；确无客观临床依据请直接撤回该药，严禁为凑匹配而强行增补伴随诊断或篡改药名！")
    elif "CONTRACT_MED_UNGROUNDED_INDICATION" in msg:
        tips.append("药物适应证或禁忌时间窗修正指引：请核实真实临床指征及器官功能/急性期/孕产禁忌时间窗，确认不适用时请撤回、按实设 stop_day 或用 hold_windows 完整覆盖受限窗口。")
    if "CONTRACT_CLINICAL_DISTINCTION_WITH_EXCLUDE_EXAM_ID" in msg:
        tips.append("clinical_distinction 鉴别条目禁止绑定 exclude_exam_id（必须设为 null）；若确凭住院检查排除请改状态为 excluded_inpatient 并保证时间晚于 09:30。")
    if "CONTRACT_DISCHARGE_MED_WITH_STOP_DAY" in msg:
        tips.append("discharge_med=true 与 stop_day 互斥：若是慢病长期维持药(chronic_continuation)或出院仍需继续口服带药，应保留 discharge_med=true 并将 stop_day=null、stop_hm=null（严禁错改为 stop_day=los 且 discharge_med=false！）；仅住院期确需停用的短期医嘱才设 discharge_med=false。")
    if "CONTRACT_MED_INVALID_HOLD_WINDOW" in msg:
        tips.append("hold_windows 暂停窗口必须满足 0 <= start_day <= end_day <= los 且 start_day >= 医嘱 start_day，并写明 reason。")
    if "CONTRACT_MED_PREOP_HOLD_AFTER_SURGERY" in msg:
        tips.append("术前暂停窗口时间倒挂：reason 标明「术前」停用/暂停的 hold_windows，其开始时刻 (start_day, hold_hm) 必须严格早于手术开始时刻 (do_day, op_start_hm)（例如术前12小时停用须设为 do_day-1 晚间且不得早于该药 start_day）；若该药仅术后才启动则不应设术前暂停窗。")
    if "CONTRACT_SURGERY_PACU_OUT_AFTER_POST" in msg:
        tips.append("anesthesia_and_pacu_detail 中手术当日入PACU、观察至、出PACU或安返病房时刻(HH:MM)必须严格满足 op_end_hm < 出PACU/返房 <= post_hm（严禁早于 op_end_hm 或晚于 post_hm）。")
    if "CONTRACT_MISSING_POSTOP_BEDSIDE_STATE" in msg:
        tips.append("手术日 do_day 的 daily_states 必须包含一条满足 op_end_hm <= obs_hm <= post_hm 的术后床旁观测（如实写入观测地点与术后体征）。")
    if "indication_cites_future_inpatient_dx" in msg or "CONTRACT_SURGERY_PREOP_EVAL_LEAKS_FUTURE_EXAM" in msg:
        tips.append("med.indication、hold_windows[].reason 与 surgery.preop_eval 仅可引用各自决策/评估时刻之前已知的病史、症状、体征与已回报检查；严禁提前写入后续才确立的新增诊断或未回报检查结论。")
    if "SCRIPT_CDSS_INSUFFICIENT_INFO" in msg or "insufficient_info" in msg:
        tips.append("CDSS 参数不足无法确认临床安全：请补齐对应药物剂量/频次/途径/适应证/关键时间(HH:MM)或基线检验与慢性病程证据。")
    if "SCRIPT_CKD_MISSING_RENAL_CHRONICITY" in msg:
        tips.append("慢性肾脏病(CKD)确诊证据不足：须在 past_history、prior_evidence_source 或慢性影像中写明≥3个月慢性病程/既往肾功异常史或双肾皮质萎缩依据；若仅有本次住院检查，请改记为「蛋白尿待查」或「肾功能不全（待明确慢性病程）」，不得直接确诊慢性肾脏病及分期。")
    if "CONTRACT_META_TALK_IN_SCRIPT" in msg:
        tips.append("剧本字段出现禁用元数据用语（未提及/未提供/未知待查/占位符/【）：请改写为“既往情况不详”或“否认相关病史”等规范临床表述。")
    if "CONTRACT_PACU_DURATION_MISMATCH" in msg or "CONTRACT_SURGERY_PACU_DURATION_MISMATCH" in msg:
        tips.append("anesthesia_and_pacu_detail 中的 PACU 观察分钟数必须与 pacu_in_hm 至出PACU时刻（未单列时至 ward_return_hm）的真实差值严格一致。")
    if "CONTRACT_SURGERY_ANESTHESIA_AIRWAY_CONTRADICTION" in msg:
        tips.append("全麻使用肌松药及气管插管机械通气时，intraop_detail 严禁写成「保留自主呼吸」（仅拔管后复苏期可恢复自主呼吸）。")
    if "CONTRACT_ELECTIVE_SURGERY_PREOP_FEVER" in msg:
        tips.append("非感染性择期手术（stratum=elective_surgery）术前（op_start_hm 之前）严禁存在未排查的 T>=38.0℃ 高热；请保持术前体温正常/已控制。")
    if "CONTRACT_MED_DISCHARGE_COURSE_ARITHMETIC_MISMATCH" in msg:
        tips.append("出院带药 discharge_course 中若写明总疗程天数与出院后剩余天数，须严格满足：住院已用天数 + 出院后剩余天数 = 总疗程天数。")
    if "CONTRACT_EXAM_AFTER_DISCHARGE_WITHOUT_PENDING" in msg:
        tips.append("非待回报检查（pending_at_discharge=false）的回报时刻不得晚于出院截断（第los天 10:00）；若确在出院后回报请设 pending_at_discharge=true，否则将 result_hm 提前至 10:00 之前。")
    if "CONTRACT_PENDING_EXAM_BEFORE_DISCHARGE" in msg:
        tips.append("pending_at_discharge=true 的检查预计 result_day/result_hm 必须晚于出院截断（第los天 10:00）；若在院期间已出报告请改设 pending_at_discharge=false。")
    if "CONTRACT_REFINEMENT_EXAM_UNKNOWN" in msg:
        tips.append("diagnosis_plan.refinement_exam_ids 中的每项检查 ID 必须存在于 exams 列表中；无终诊细化依据请填 []。")
    if "CONTRACT_HOME_MED_INVALID" in msg:
        tips.append("treatments.home_medications 须为合法慢病院前药清单（无则 []），每项须含药名、合法 inpatient_action/discharge_action；discharge_action=adjust 时须在 note 或出院医嘱写明具体调整方案。")
    if "CONTRACT_PRE_ADMIT_HPI_DUPLICATES_DAY0_EXAM" in msg:
        tips.append("hpi 严禁复刻当日入院后（09:30后）才回报的 exams 数值或影像结论；若确为院前/入院截断前急诊结果，须标明外院或早于 09:30 的时刻（如 08:50），否则请删除 hpi 中该检查结论并由 exams 按真实回报时刻演进。")
    if "CONTRACT_PRE_ADMIT_BASIS_CITES_POST_ADMIT_SOURCE" in msg:
        tips.append("入院前依据（prior_evidence_source / pre_existing / admit_finding / clinical_distinction）严禁引用入院后 09:30 才回报的 exams；若凭住院检查排除请改 status 为 excluded_inpatient 并绑定对应 exclude_exam_id，否则删除对该住院检查的引用。")
    if "CONTRACT_PATHOLOGY_BEFORE_SURGERY" in msg:
        tips.append("若 surgery.has_pathology=true，必须至少有一条病理检查的送检时刻（order_day, order_hm）不早于手术开始（op_start_hm），严禁写成术前送检。")
    if "CONTRACT_CULTURE_INCUBATION_DAYS_EXCEED_ELAPSED" in msg:
        tips.append("培养检查回报时刻减去送检时刻必须大于等于 finding 中声明的培养小时数（如“培养24小时”需 result 距 order >=20h）；若为穿刺+培养混合项，请拆分为常规即时检查与独立培养两条 exams（培养次日/第3天回报）。")
    if "CONTRACT_SURGERY_POSTOP_PLAN_MED_CONFLICT" in msg:
        tips.append("surgery.postop_plan 中描述的术后抗凝/药物重启小时数（如术后12小时）必须与 treatments.medications 中对应抗凝药实际 start_hm/resume_hm 时刻一致。")
    if "SCRIPT_PERIOP_LMWH_PREOP_GAP_VIOLATION" in msg:
        tips.append("术前低分子肝素安全间隔违规：预防量 qd 须距术前 op_start_hm >=12 小时，治疗量或 q12h/bid 须 >=24 小时，请提前末次给药或用 hold_windows 完整覆盖术前停药窗。")
    if "CONTRACT_IV_RATE_MATH_MISMATCH" in msg:
        tips.append("iv_rate_spec 中的药物总量(mg)、配液容积(ml)、速率(mg/min 或 ml/h)与持续时长(小时)必须满足物理乘积恒等，请重新核算出一致数值。")
    if "CONTRACT_PREMATURE_PHENOTYPE_BEFORE_ECHO" in msg:
        tips.append("入院时心脏超声/LVEF尚未回报且病史未记录既往明确LVEF分型前，primary_dx_full 严禁抢写 HFrEF/HFmrEF/HFpEF 细化分型，待第1天或后续心超回报后再在病程/出院完善分型。")
    if "CONTRACT_DAILY_STATE_VERBATIM_REPEAT" in msg:
        tips.append("相邻住院日 daily_states[].bedside_symptoms_signs 不得大段照抄复读，须体现每日真实病情演变、治疗微调或体征新变化。")
    if "CONTRACT_DAILY_STATE_PHANTOM_REPEAT_EXAM" in msg:
        tips.append("daily_states 严禁编造无 exams 记录支撑的“复查NT-proBNP/BNP/肌钙蛋白较前下降”等虚构复查结果。")
    if "SCRIPT_CDSS_VIOLATION" in msg:
        tips.append("CDSS 确定性临床安全校验未通过：请严格按报告指出的违规医嘱、时间窗、剂量或病理/慢性化证据缺陷逐项修正。")
    if "LAYER2_CONTEXT_BUDGET_EXHAUSTED" in msg:
        tips.append("上轮提示+草稿超出模型上下文预算：请精简非核心冗余描述并保持完整合法 JSON。")
    if extra_repair_tips:
        err_code = str(getattr(exc, "code", "") or "")
        tips.extend(tip for code, tip in extra_repair_tips.items() if (err_code and code == err_code) or code in msg)
    return base_hint + (("；重要修正指引：" + "；".join(dict.fromkeys(tips))) if tips else "")


def build_v10_critic_payload_and_prompt(
    script, profile, cdss_summary="", cdss_validation_report=None, specs=None, prior_critic_issues=None,
):
    """Build non-duplicated Layer-2 Clinical Critic payload with conditional surgical/pregnant/minor blocks."""
    dp = script.get("diagnosis_plan") or {}
    tr = script.get("treatments") or {}
    surg = tr.get("surgery")
    is_surg = bool(profile.get("surgical")) and isinstance(surg, dict)
    eff_dc = _v10_proj.get_effective_discharge_meds_v10(profile, script, specs=specs)
    dc_day, dc_hm = _v10_proj.get_discharge_cutoff(profile, specs=specs, script=script)

    def _hm_to_min(d_val, hm_val, default_hm="00:00"):
        if d_val is None:
            return None
        s_hm = str(hm_val or default_hm).strip()
        hh, mm = (int(p) for p in s_hm.split(":", 1))
        return int(d_val) * 1440 + hh * 60 + mm

    def _med_timing_vs_surgery(med):
        if not is_surg or surg.get("do_day") is None:
            return None
        sd_val = surg.get("do_day")
        op_s = _hm_to_min(sd_val, surg.get("op_start_hm"), "09:00")
        op_e = _hm_to_min(sd_val, surg.get("op_end_hm"), "11:00")
        m_s = _hm_to_min(med.get("start_day"), med.get("start_hm"), "00:00")
        m_e = _hm_to_min(med.get("stop_day"), med.get("stop_hm"), "23:59") if med.get("stop_day") is not None else None
        if m_s is not None and m_s >= op_e:
            return "postop_after_op_end"
        if m_e is not None and m_e <= op_s:
            return "preop_stopped_before_op"
        if m_s is not None and op_s <= m_s < op_e:
            return "intraop_start"
        for hw in (med.get("hold_windows") or []):
            hs = _hm_to_min(hw.get("start_day"), hw.get("hold_hm"), "00:00")
            he = _hm_to_min(hw.get("end_day"), hw.get("resume_hm"), "23:59")
            if hs is not None and he is not None and hs <= op_s and he >= op_e:
                return "held_covering_op"
        return "active_across_op"

    w_kg = script.get("weight_kg")
    w_source = (
        script.get("weight_source")
        or profile.get("weight_source")
        or ("synthetic_profile" if w_kg is not None else "missing")
    )
    patient = {
        "sex": profile.get("sex"),
        "age": profile.get("age"),
        "age_text": profile.get("age_text"),
        "weight_kg": w_kg,
        "weight_source": w_source,
        "surgical": bool(profile.get("surgical")),
        "los": profile.get("los"),
        "discharge_at": f"第{dc_day}天 {dc_hm}",
    }
    if profile.get("clinical_phenotype_seed") is not None:
        patient["clinical_phenotype_seed"] = profile.get("clinical_phenotype_seed")

    meds_out = []
    med_schedule_table = []
    for m in (tr.get("medications") or []):
        m_entry = {
            "med_order_id": m.get("med_order_id"),
            "name": m.get("name"), "dose": m.get("dose"), "route": m.get("route"), "freq": m.get("freq"),
            "decide_d": m.get("decide_day"), "decide_hm": m.get("decide_hm"),
            "start_d": m.get("start_day"), "start_hm": m.get("start_hm"),
            "stop_d": m.get("stop_day"), "stop_hm": m.get("stop_hm"),
            "discharge_med": bool(m.get("discharge_med")), "hold_windows": m.get("hold_windows") or [],
            "basis_type": m.get("basis_type"), "trigger_exam_id": m.get("trigger_exam_id"),
            "target_condition": m.get("target_condition"), "indication": m.get("indication"),
        }
        if is_surg:
            m_entry["timing_vs_surgery"] = _med_timing_vs_surgery(m)
        meds_out.append(m_entry)
        hold_s = ";".join(f"d{hw.get('start_day')}({hw.get('hold_hm','')})->d{hw.get('end_day')}({hw.get('resume_hm','')})" for hw in (m.get("hold_windows") or []))
        med_schedule_table.append(
            f"{m.get('name')} | {m.get('dose')} | {m.get('route')} | {m.get('freq')} | "
            f"d{m.get('start_day')} {m.get('start_hm','')}->d{m.get('stop_day')} {m.get('stop_hm','') or ''} | "
            f"dc={bool(m.get('discharge_med'))}"
            + (f" | hold={hold_s}" if hold_s else "")
            + (f" | iv={m.get('iv_rate_spec')}" if m.get("iv_rate_spec") else "")
        )

    organ_snippets = []
    blob_organ = " ".join([str(script.get("past_history") or ""), str(script.get("hpi") or "")] + [str(e.get("finding") or "") for e in (script.get("exams") or [])])
    for pat_org in (r"(?:血)?肌酐[^\d\n]{0,8}\d+(?:\.\d+)?\s*[μu]mol/L", r"(?:eGFR|CrCl)[^\d\n]{0,10}\d+(?:\.\d+)?\s*(?:ml/min(?:/1\.73m[²2])?)?", r"(?:ALT|AST|总胆红素)[^\d\n]{0,8}\d+(?:\.\d+)?"):
        organ_snippets.extend(re.findall(pat_org, blob_organ, re.I)[:2])

    safety_audit_summary = {
        "patient_organ_baseline": {
            "age": profile.get("age"), "sex": profile.get("sex"), "weight_kg": w_kg,
            "key_organ_labs": organ_snippets[:6],
        },
        "dx_and_history_summary": {
            "admit_dx": dp.get("admit_dx_name"),
            "primary_dx_full": dp.get("primary_dx_full"),
            "discharge_dx_full": dp.get("discharge_dx_full"),
            "secondary_diagnoses": [s.get("name") for s in (dp.get("secondary_diagnoses") or [])],
            "past_history": str(script.get("past_history") or "")[:360],
        },
        "med_schedule_table": med_schedule_table,
    }
    if isinstance(surg, dict):
        safety_audit_summary["perioperative_and_invasive_summary"] = {
            "surgery_name": surg.get("name"), "anesthesia": surg.get("anesthesia"),
            "do_day": surg.get("do_day"), "op_window": f"{surg.get('op_start_hm')}-{surg.get('op_end_hm')}",
            "pacu_return": f"{surg.get('pacu_in_hm','')}-{surg.get('ward_return_hm','')}",
            "drain_remove_day": surg.get("drain_remove_day"),
            "postop_plan": surg.get("postop_plan"),
            "supportive_actions": [{"action": sa.get("action"), "d": f"d{sa.get('start_day')}_{sa.get('start_hm','')}->d{sa.get('stop_day')}_{sa.get('stop_hm','')}"} for sa in (tr.get("supportive_actions") or []) if isinstance(sa, dict)],
        }

    digest = {
        "safety_audit_summary": safety_audit_summary,
        "patient": patient,
        "history": {
            "chief_complaint": str(script.get("chief_complaint") or ""),
            "hpi": str(script.get("hpi") or ""),
            "past_history": str(script.get("past_history") or ""),
            "personal_family_history": str(script.get("personal_family_history") or ""),
            "general_pe": str(script.get("general_pe") or ""),
            "specialty_pe": str(script.get("specialty_pe") or ""),
        },
        "admit_dx_name": dp.get("admit_dx_name"),
        "diagnosis_plan": dp,
        "exams": [
            {
                "id": e.get("id"), "name": e.get("name"), "kind": e.get("kind"),
                "exam_status": e.get("exam_status"),
                "d_ord": e.get("order_day"), "hm_ord": e.get("order_hm"),
                "d_res": e.get("result_day"), "hm_res": e.get("result_hm"),
                "pending": bool(e.get("pending_at_discharge")),
                "finding": str(e.get("finding") or ""),
            }
            for e in (script.get("exams") or [])
        ],
        "med_interval_convention": "half_open_[start,stop)_stop_ts_eq_next_start_ts_is_clean_non_overlapping",
        "medications": meds_out,
        "effective_discharge_med_ids": [m.get("med_order_id") for m in (eff_dc.get("effective") or [])],
        "held_at_discharge_med_ids": [m.get("med_order_id") for m in (eff_dc.get("held_at_discharge") or [])],
        "supportive_actions": tr.get("supportive_actions") or [],
        "daily_monitoring": [
            {
                "day": r.get("day"), "obs_hm": r.get("obs_hm"), "T": r.get("T"),
                "P": r.get("P"), "R": r.get("R"),
                "BP": f"{r.get('SBP')}/{r.get('DBP')}",
                "obs": str(r.get("bedside_symptoms_signs") or ""),
                "mon": str(r.get("bedside_monitoring") or ""),
            }
            for r in (script.get("daily_states") or [])
        ],
    }
    if isinstance(surg, dict):
        digest["surgery"] = surg
    if str(cdss_summary or "").strip():
        digest["cdss_pathway_summary"] = str(cdss_summary).strip()
    if cdss_validation_report is not None:
        digest["cdss_validation_report"] = cdss_validation_report
    prior = list(dict.fromkeys(str(x).strip() for x in (prior_critic_issues or []) if str(x).strip()))
    if prior:
        digest["prior_critic_feedback"] = prior

    blocks = [CRITIC_TASK]
    if profile.get("surgical"):
        blocks.append(CRITIC_SURGICAL)
    blocks.append("【完整安全事实】\n" + _dump(digest))
    return digest, "\n\n".join(blocks)


def _format_dx_for_prose_v11(dx_name, status):
    """Format diagnosis name naturally for clinical prose without internal （确诊）/（疑似） brackets."""
    nm = str(dx_name or "").strip()
    st = str(status or "").strip()
    if st == "疑似":
        return nm if re.search(r"[？?]|待查|待排|疑似|拟诊", nm) else f"{nm}？"
    return re.sub(r"[（(]\s*确诊\s*[）)]$", "", nm).strip()


def _resolve_baseline_weight_kg_v11(snap, script):
    """Return positive baseline weight_kg from admission snapshot or script, else None."""
    for src in (snap, script):
        if not isinstance(src, dict):
            continue
        val = src.get("weight_kg")
        if val is None or isinstance(val, bool):
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fval) and fval > 0:
            return int(fval) if fval.is_integer() else round(fval, 1)
    return None


def build_v10_role_guide(
    profile, script, spec, cur_dt, ds, primary_dx_name, primary_status, active_diffs_txt, newly_excluded_txt, ad, vis=None, snap=None
):
    """Build v1.0.0 role-specific writing guide with single-role lookup, strict surgical guard, and factual anchors."""
    role = spec["role"]
    if role in {"PRE", "OP", "ANES", "POST"} and not profile["surgical"]:
        raise ValueError("非手术画像不允许调度该角色")

    surg = (script.get("treatments") or {}).get("surgery")
    sv = (vis or {}).get("surg_visible") if vis else None
    snap = snap or script.get("admission_snapshot") or {}
    w_kg = _resolve_baseline_weight_kg_v11(snap, script)
    weight_line = f"；体重：{w_kg}kg" if w_kg is not None else ""
    guide = ROLE_GUIDES[role]

    is_immediate_postop = bool(
        isinstance(surg, dict)
        and int(spec["day"]) == int(surg.get("do_day") or -1)
        and str(ds.get("event_phase") or "") == "postop"
        and str(ds.get("observation_context") or "") == "postop_bedside"
        and str(ds.get("observation_at") or "") >= str(surg.get("op_end_hm") or "")
    )
    if role == "POST" and is_immediate_postop:
        guide = guide.replace("术后床旁生命体征与意识：", "术后即刻返房体征与意识：")

    extra_lines = []
    if role == "HR":
        if (vis or {}).get("visibility_mode") != "unmasked" and (vis or {}).get("secondary_diagnoses") is not None:
            admit_sec_names = "、".join(vis["secondary_diagnoses"])
        elif (vis or {}).get("visibility_mode") != "unmasked" and script:
            admit_sec_names = "、".join(
                _v10_proj.check_unreported_staging_v10(s["name"], script, (0, "09:30"), "HR", "causal", is_primary=False)["masked_name"]
                for s in (snap.get("secondary_diagnoses") or [])
            )
        else:
            admit_sec_names = "、".join(s["name"] for s in snap.get("secondary_diagnoses") or [])
        hr_main_dx = _format_dx_for_prose_v11(primary_dx_name, primary_status)
        extra_lines.append(f"入院诊断参考：1、{hr_main_dx}" + (f"；伴随：{admit_sec_names}" if admit_sec_names else ""))
    elif role == "FP" and active_diffs_txt:
        extra_lines.append(f"当前鉴别范围：{active_diffs_txt}")
    elif role in ("SUP", "DAILY"):
        extra_lines.append(f"诊断状态：{_format_dx_for_prose_v11(primary_dx_name, primary_status)}" + (f"；今日排除：{newly_excluded_txt}" if newly_excluded_txt else ""))
        dt_cn_cur = str(spec.get("doc_type_cn") or "")
        if role == "DAILY" and dt_cn_cur in (
            "介入诊疗及操作后观察记录",
            "有创操作及操作后观察记录",
        ):
            guide = (
                f"请撰写【{dt_cn_cur}】，文首写当前日期时间（含HH:MM）及{dt_cn_cur}。\n"
                "按以下标题顺序：\n"
                "操作时间：\n操作指征与操前状态：\n操作经过与关键参数：\n操作后监测与处置：\n"
                "保留操作起止HH:MM、主要步骤、关键参数及操后即时体征、穿刺点或导管观察，不编造真值外细节。"
            )
            if not profile.get("surgical"):
                extra_lines.append(
                    "【非手术操作词表红线】严禁写入“术后第X天”“切口”“拆线”“引流管”（穿刺置管请写“穿刺引流导管”或“留置导管”）“手术顺利”“手术方式”。"
                )
            sa_evs = [
                ev for ev in ((vis or {}).get("supportive_action_events") or [])
                if ev.get("start_day") is not None
            ]
            sa_proc_evs = [
                ev for ev in sa_evs
                if re.search(r"穿刺|引流|置管|支架|双J管|内镜|ERCP|ENBD|支气管镜|造影|消融|起搏器|介入|活检|碎石|取石|神经阻滞|阻滞", str(ev.get("action") or ""))
            ]
            sa_evs_show = sa_proc_evs or sa_evs
            if sa_evs_show:
                ev_desc = []
                for ev in sa_evs_show[:4]:
                    s_dt = _add_days_str(ad, int(ev["start_day"]))
                    s_hm = ev.get("start_hm") or ""
                    e_part = f"至 {_add_days_str(ad, int(ev['stop_day']))} {ev.get('stop_hm') or ''}".strip() if ev.get("stop_day") is not None else "持续/待续评"
                    tr_part = f"（关联检查：{ev['trigger_exam_id']}）" if ev.get("trigger_exam_id") else ""
                    ev_desc.append(f"{ev['action']}（{s_dt} {s_hm} {e_part}{tr_part}）")
                extra_lines.append("关联操作与处置时间节点：" + "；".join(ev_desc))
            elif vis is not None:
                pt_act = _v10_proj._resolve_proc_target_action_v10(spec, vis)
                if pt_act:
                    extra_lines.append(
                        f"本次有创操作目标项目：{pt_act}（严禁将普通影像检查如CT/超声/X线误写为本次有创操作主体）"
                    )
    elif role == "OP" and sv:
        op_w = f"{sv.get('do_date', _add_days_str(ad, spec['day']))} {sv.get('op_start_hm', '')}-{sv.get('op_end_hm', '')}".strip()
        extra_lines.append(f"手术起止：{op_w}；术中详情：{sv.get('intraop_detail') or ''}；术后去向：{sv.get('op_destination') or '术毕拟送麻醉复苏室（PACU）监护观察'}")
    elif role == "ANES" and sv:
        op_w = f"{sv.get('do_date', _add_days_str(ad, spec['day']))} {sv.get('op_start_hm', '')}-{sv.get('op_end_hm', '')}".strip()
        cat_rm_hm = ((vis or {}).get("anes_parsed_timings") or {}).get("catheter_remove_hm")
        has_epidural_cath = (
            ("硬膜外" in str(sv.get("anesthesia") or ""))
            or ("硬膜外导管" in str(sv.get("anesthesia_and_pacu_detail") or ""))
            or bool(cat_rm_hm)
        )
        cat_part = ""
        if has_epidural_cath:
            cat_line = (
                f"硬膜外拔管时刻：{cat_rm_hm}"
                if cat_rm_hm
                else "硬膜外导管拟于术后评估满足安全间隔后拔除，禁编造HH:MM"
            )
            cat_part = f"；{cat_line}"
        slot_parts = []
        if sv.get("anes_start_hm"):
            slot_parts.append(f"麻醉开始 {sv['anes_start_hm']}")
        if sv.get("pacu_in_hm"):
            slot_parts.append(f"入复苏室 {sv['pacu_in_hm']}")
        if sv.get("ward_return_hm"):
            slot_parts.append(f"返房 {sv['ward_return_hm']}")
        slot_part = ("；" + "，".join(slot_parts)) if slot_parts else ""
        extra_lines.append(f"麻醉时间：{op_w}{slot_part}{cat_part}；麻醉复苏详情：{sv.get('anesthesia_and_pacu_detail') or ''}")
    elif role == "POST":
        op_w = f"{sv['do_date']} {sv['op_start_hm']}-{sv['op_end_hm']}" if (sv and sv.get("phase") == "postop") else (
            f"{_add_days_str(ad, surg['do_day'])} {surg['op_start_hm']}-{surg['op_end_hm']}" if surg else _add_days_str(ad, spec["day"])
        )
        obs_t = f"（观测 {ds['observation_at']}）" if ds.get("observation_at") else ""
        extra_lines.append(
            f"手术时间：{op_w}；术后体征{obs_t}：T {ds['T']}℃、P {ds['P']}次/分、R {ds['R']}次/分、BP {ds['SBP']}/{ds['DBP']}mmHg"
        )
    elif role == "DS":
        if (vis or {}).get("visibility_mode") != "unmasked" and script:
            admit_sec_names = "、".join(
                _v10_proj.check_unreported_staging_v10(s["name"], script, (0, "09:30"), "HR", "causal", is_primary=False)["masked_name"]
                for s in (snap.get("secondary_diagnoses") or [])
            )
        else:
            admit_sec_names = "、".join(s["name"] for s in snap.get("secondary_diagnoses") or [])
        dp_script = (script or {}).get("diagnosis_plan") or {}
        if (vis or {}).get("visibility_mode") == "unmasked" and dp_script.get("trajectory") == "疑似->确诊":
            hr_dx, hr_st = (snap.get("primary_dx_full") or primary_dx_name), "确诊"
        else:
            hr_dx = snap.get("admit_dx_full") or snap.get("primary_dx_full") or primary_dx_name
            hr_st = snap.get("admit_state") or primary_status
        ds_admit_dx = f"1、{_format_dx_for_prose_v11(hr_dx, hr_st)}" + (f"；伴随：{admit_sec_names}" if admit_sec_names else "")
        ds_dc_sec = "、".join((vis or {}).get("secondary_diagnoses") or [])
        ds_dc_dx = f"1、{_format_dx_for_prose_v11(primary_dx_name, primary_status)}" + (f"；伴随：{ds_dc_sec}" if ds_dc_sec else "")
        extra_lines.append(
            f"性别：{profile['sex']}；入院时间：{ad} 09:30；出院时间：{cur_dt}；住院天数：{profile['los']}天\n"
            f"入院诊断：（{ds_admit_dx}）\n出院诊断：（{ds_dc_dx}）"
        )

    prefix = f"当前日期时间：{cur_dt}；年龄：{profile['age_text']}{weight_line}；科室：{script['dept']}；文书名称：{spec['doc_type_cn']}。"
    tail = ("\n" + "\n".join(extra_lines)) if extra_lines else ""
    return prefix + "\n" + guide + tail


def _format_exam_line_prompt(e, admit_date, clinical_cutoff=None, visibility_mode="causal"):
    od = int(e.get("order_day") or 0)
    od_s = _add_days_str(admit_date, od)
    ohm = str(e.get("order_hm") or "")
    r_day = e.get("result_day")
    rhm = str(e.get("result_hm") or "").strip()
    has_rep_ts = (r_day is not None) and bool(_v10_proj._is_valid_hm_v10(rhm))
    is_future_or_pending = (not has_rep_ts) or (
        clinical_cutoff is not None and _ts(int(r_day), rhm) > clinical_cutoff
    )
    if visibility_mode != "unmasked" and is_future_or_pending:
        return f"- {e['name']}（{od_s}开具，待回报）"
    rd = int(r_day) if r_day is not None else od
    rd_s = _add_days_str(admit_date, rd)
    if visibility_mode == "unmasked" and is_future_or_pending:
        return f"- {e['name']} [未来将回报：{rd_s} {rhm}（第{rd}天），{od_s} {ohm}开具]: {e.get('finding') or ''}"
    return f"- {e['name']}（{rd_s}回报，第{rd}天；{od_s}开具）: {e.get('finding') or ''}"


def _format_home_meds_baseline_block(script):
    """Strict Non-Interference whitelist: only pre-admission chronic medication baseline fields (never actions/note)."""
    raw_hms = ((script or {}).get("treatments") or {}).get("home_medications")
    if not isinstance(raw_hms, list) or not raw_hms:
        return ""
    items = [hm for hm in raw_hms if isinstance(hm, dict) and str(hm.get("name") or "").strip()]
    if not items:
        return ""
    items.sort(key=lambda x: (str(x.get("name") or ""), str(x.get("dose") or ""), str(x.get("route") or ""), str(x.get("freq") or "")))
    lines = []
    for hm in items:
        ind_s = f"（适应证：{hm['indication']}）" if str(hm.get("indication") or "").strip() else ""
        parts = [p for p in (str(hm.get("name") or "").strip(), str(hm.get("dose") or "").strip(), str(hm.get("route") or "").strip(), str(hm.get("freq") or "").strip()) if p]
        lines.append("- " + " ".join(parts) + ind_s)
    return "\n【院前长期规律用药基线】\n" + "\n".join(lines)


def _format_home_meds_ds_block(script):
    """Discharge reconciliation list for home_medications (symmetrically exposed on role=='DS' across script arms)."""
    raw_hms = ((script or {}).get("treatments") or {}).get("home_medications")
    if not isinstance(raw_hms, list) or not raw_hms:
        return ""
    items = [hm for hm in raw_hms if isinstance(hm, dict) and str(hm.get("name") or "").strip()]
    if not items:
        return ""
    items.sort(key=lambda x: (str(x.get("name") or ""), str(x.get("dose") or ""), str(x.get("route") or ""), str(x.get("freq") or "")))
    act_cn = {"continue": "继续规律使用", "resume": "出院后恢复原方案", "adjust": "按调整后方案执行", "stop": "出院时停用"}
    lines = []
    for hm in items:
        d_act = str(hm.get("discharge_action") or "").strip()
        d_lbl = act_cn.get(d_act, d_act or "明确交代去向")
        note_s = f"（{str(hm.get('note') or '').strip()}）" if str(hm.get("note") or "").strip() else ""
        parts = [p for p in (str(hm.get("name") or "").strip(), str(hm.get("dose") or "").strip(), str(hm.get("route") or "").strip(), str(hm.get("freq") or "").strip()) if p]
        lines.append(f"- {' '.join(parts)} -> 出院交接：{d_lbl}{note_s}")
    return "\n【院前慢病药出院交接清单】\n" + "\n".join(lines)


def _format_surg_rule_v10(profile, vis, compact_postop=False):
    if not profile["surgical"]:
        return "【非手术红线】本例全程不实施治疗性手术，严禁出现“已行治疗性手术”“术后第X天”“手术切口”等治疗性手术表述。"
    sv = vis.get("surg_visible")
    if sv is None:
        return "【当前未排程手术】截至目前尚未制定择期手术排程，严禁提前写出手术经过、麻醉、切口或术后状态。"
    antithrom_gaps = list(sv.get("verified_antithrombotic_gaps") or [])
    antithrom_txt = ""
    if antithrom_gaps:
        gap_lines = []
        for g_it in antithrom_gaps:
            if not isinstance(g_it, dict):
                continue
            parts_g = []
            if g_it.get("preop_gap_text"):
                parts_g.append(f"末次术前给药({g_it.get('last_preop_ts')})至穿刺/手术开始({g_it.get('ref_ts')})间隔={g_it['preop_gap_text']}")
            if g_it.get("planned_preop_gap_text"):
                parts_g.append(f"末次术前给药({g_it.get('last_preop_ts')})至计划手术开始({g_it.get('ref_ts')})预计间隔={g_it['planned_preop_gap_text']}（以此核验间隔为准，若术前评估摘要中停药小时数与此冲突，严禁照抄冲突小时数）")
            if g_it.get("postop_restart_gap_text"):
                parts_g.append(f"术毕/拔管至术后重启({g_it.get('first_postop_ts')})间隔={g_it['postop_restart_gap_text']}")
            if g_it.get("total_interruption_gap_text"):
                parts_g.append(f"末次术前给药至术后重启总停药间隔={g_it['total_interruption_gap_text']}（注：勿将术毕重启间隔误写为末次术前给药至重启总间隔）")
            if parts_g:
                gap_lines.append(f"{g_it.get('name')}：{'；'.join(parts_g)}")
        if gap_lines:
            antithrom_txt = "\n【围术期抗栓药物精确时间间隔（已核验，严禁自行估算）】" + " | ".join(gap_lines)
    if sv["phase"] == "planned":
        return (
            f"【术前边界】患者拟于 {sv['planned_date']} 计划 {sv['planned_op_start_hm']}-{sv['planned_op_end_hm']}（住院第{sv['planned_day']}天）在{sv['anesthesia']}下行{sv['name']}。"
            f"当前手术尚未实施，严禁写“已完成手术”“术后第X天”“安返病房”“切口敷料干洁/切口良好”！术前评估依据：{sv['preop_eval']}{antithrom_txt}"
        )
    if sv["phase"] == "future_scheduled":
        return (
            f"【未来手术排程（{sv['postop_label']}）】预计术式：{sv['name']}，麻醉：{sv['anesthesia']}。"
            f"术中预期要点：{sv['intraop_detail']}。术后要求：{sv['postop_plan']}。{sv.get('drain_status_line') or ''}{antithrom_txt}"
        )
    postop_lbl = sv.get("postop_label") or f"术后第{sv['postop_days_elapsed']}天"
    drain_line = sv.get("drain_status_line") or (
        "术中按实际放置引流管并如实记录引流液及拔除状态。" if sv["has_drain"] else "术中未放置引流管，严禁虚构引流管或引流液！"
    )
    if compact_postop:
        return f"【术后状态（{postop_lbl}）】已行{sv['name']}（{sv['do_date']}）；{drain_line}"
    anes_txt = str(sv.get("anesthesia_and_pacu_detail") or "").strip()
    anes_det = f"麻醉与复苏记录：{anes_txt}。" if anes_txt else ""
    dest_det = f"术毕去向：{sv['op_destination']}。" if sv.get("op_destination") else ""
    return (
        f"【术后信息（{postop_lbl}）】已于 {sv['do_date']} {sv['op_start_hm']}-{sv['op_end_hm']} 在{sv['anesthesia']}下完成{sv['name']}。"
        f"术中所见与经过：{sv['intraop_detail']}。{anes_det}{dest_det}术后要求：{sv['postop_plan']}。{drain_line}{antithrom_txt}"
    )


def build_v10_turn_prompt(profile, script, spec, vis, rolling_memory, prev_spec=None, is_first_turn=False, snap=None):
    """Build v1.0.0 multi-turn Writer prompt keeping causal/unmasked ablation intact without surgical bloat on non-surgical stays."""
    ad = str(profile["admit_date"])
    ds = vis["daily_state"]
    role = spec["role"]
    cur_dt = f"{vis['date_str']} {spec['time']}"
    snap = snap or script.get("admission_snapshot") or {}
    w_kg = _resolve_baseline_weight_kg_v11(snap, script)
    weight_txt = f"；体重：{w_kg}kg" if w_kg is not None else ""
    sec_txt = "、".join(vis["secondary_diagnoses"]) or "无"
    sec_basis_notes = vis.get("secondary_dx_basis_notes") or []
    sec_basis_line = ("\n【诊断依据参考（供病程分析使用，严禁并入诊断名称栏）】" + "；".join(sec_basis_notes)) if sec_basis_notes else ""
    prim_dx_prose = _format_dx_for_prose_v11(vis["primary_dx_name"], vis["primary_status"])
    sup_lines = list(vis.get("active_supportive") or []) + list(vis.get("decided_pending_supportive") or [])
    sup_txt = "；".join(sup_lines) or "常规住院监测与护理"
    role_guide = build_v10_role_guide(
        profile, script, spec, cur_dt, ds,
        vis["primary_dx_name"], vis["primary_status"],
        "; ".join(vis["active_diffs"]) or "结合病史做简要鉴别",
        "、".join(vis["newly_excluded"]), ad, vis=vis, snap=snap,
    )
    fmt_footer = WRITER_FOOTER_V10
    clinical_cutoff = vis.get("now")
    vis_mode = vis.get("visibility_mode", "causal")
    obs_meta_tag = f"（观测:{ds.get('observation_at') or ''}, {ds.get('observation_context') or ''}）" if ds.get("observation_at") else ""
    mon_txt = f" | 今日床旁实测监测：{ds['bedside_monitoring']}" if str(ds.get("bedside_monitoring") or "").strip() else ""
    status_line = (
        f"【今日临床状态与焦点】{obs_meta_tag}T {ds['T']}℃ P {ds['P']}次/分 R {ds['R']}次/分 BP {ds['SBP']}/{ds['DBP']}mmHg | "
        f"{ds['bedside_symptoms_signs']}{mon_txt} | 重点：{vis['compiled_focus']}"
    )

    if is_first_turn:
        pos_txt = "\n".join(_format_exam_line_prompt(e, ad, clinical_cutoff, vis_mode) for e in vis["reported_positive"]) or "- 暂无已回报阳性/关键异常检查"
        norm_txt = "\n".join(_format_exam_line_prompt(e, ad, clinical_cutoff, vis_mode) for e in vis["reported_normal_exclusion"]) or "- 暂无"
        pending_txt = "\n".join(f"- {e['name']}（已开具，尚未回报，严禁提前写出结果）" for e in vis["ordered_pending"]) or "- 无待回报检查"
        meds_lines = list(vis["active_meds"]) + list(vis.get("decided_pending_meds") or [])
        if vis_mode == "unmasked" and vis.get("future_planned_meds"):
            meds_lines.extend(vis.get("future_planned_meds") or [])
        meds_txt = "\n".join(f"- {m}" for m in meds_lines) if meds_lines else "- 暂以完善检查与床旁支持监测为主"
        held_txt = "；".join(vis.get("held_meds") or []) or "无"
        stopped_txt = "、".join(vis["stopped_meds"]) or "无"
        surg_rule = _format_surg_rule_v10(profile, vis, compact_postop=False) if profile["surgical"] else ""
        surg_blk = f"\n{surg_rule}" if surg_rule else ""
        gen_pe_line = str(script.get("general_pe", ""))
        home_meds_blk = _format_home_meds_baseline_block(script)
        home_ds_blk = _format_home_meds_ds_block(script) if role == "DS" else ""
        arith_items = list(vis.get("verified_arithmetic_ledger") or [])
        arith_blk = ("\n【核验参考：仅用于数值与状态核对，不逐条转写】\n" + "\n".join(f"- {x}" for x in arith_items)) if arith_items else ""
        closure_items = list(vis.get("pending_closure_ledger") or [])
        closure_blk = ("\n【待闭环事项参考（按临床需要交代追踪/恢复条件或处置去向）】\n" + "\n".join(f"- {x}" for x in closure_items)) if closure_items else ""
        return (
            f"【第 1 轮入院基线上下文】科室：{script['dept']}；性别：{profile['sex']}；年龄：{profile['age_text']}{weight_txt}；"
            f"入院时间：{ad} 09:30；当前文书时间：{cur_dt}（住院第{spec['day']}天）\n"
            f"【已核验入院病史与查体基线】\n"
            f"- 主诉：{snap.get('chief_complaint', '')}\n"
            f"- 现病史：{script.get('hpi', '')}\n"
            f"- 既往史：{script.get('past_history', '')}\n"
            f"- 个人史与家族史：{script.get('personal_family_history', '')}\n"
            f"- 生命体征：T {snap.get('T')}℃ P {snap.get('P')}次/分 R {snap.get('R')}次/分 BP {snap.get('SBP')}/{snap.get('DBP')}mmHg\n"
            f"- 一般查体：{gen_pe_line}\n"
            f"- 专科情况：{snap.get('specialty_pe', '')}{home_meds_blk}\n"
            f"【当前诊断状态】主诊断：{prim_dx_prose}；伴随诊断：{sec_txt}{sec_basis_line}\n"
            f"【截至当前已客观回报的异常/支撑检查】\n{pos_txt}\n"
            f"【截至当前已回报的正常/阴性排除检查】\n{norm_txt}\n"
            f"【已开具但尚未回报的检查（严禁剧透结果）】\n{pending_txt}\n"
            f"【当前在用/拟用药物】\n{meds_txt}\n暂停期药物：{held_txt}\n已停用药物：{stopped_txt}{home_ds_blk}\n"
            f"【当前支持护理与非药物处置】{sup_txt}{arith_blk}{closure_blk}\n"
            f"{status_line}{surg_blk}\n\n"
            f"{fmt_footer}\n{role_guide}"
        )

    prev_dt_str = (
        f"{_add_days_str(ad, prev_spec['day'])} {prev_spec['time']} {prev_spec['doc_type_cn']}"
        if prev_spec else "上一篇文书"
    )
    pend_names = "、".join(e["name"] for e in vis["ordered_pending"]) or "无"
    dx_updates = []
    if vis.get("just_confirmed"):
        dx_updates.append(f"【诊断节点更新】依据本时段已回报检查确立主诊断：{vis['primary_dx_name']}")
    if vis.get("newly_excluded"):
        dx_updates.append("【本时段鉴别排除】" + "；".join(vis["newly_excluded"]))
    dx_upd_txt = ("\n" + "\n".join(dx_updates)) if dx_updates else ""

    fp_diff_txt = ""
    if role == "FP":
        diffs_line = "；".join(vis["active_diffs"]) or "结合病史做简要鉴别"
        fp_diff_txt = f"\n【首次病程鉴别清单（严格依据截至当前截断时刻 {cur_dt} 已获客观信息）】{diffs_line}"

    mem_block = ""
    if isinstance(rolling_memory, str) and rolling_memory.strip():
        mem_block = f"\n【早期已核验病程摘要（因对话历史窗口裁剪补入）】\n{rolling_memory.strip()}"

    held_txt = "；".join(vis.get("held_meds") or []) or "无"
    stopped_txt = "、".join(vis["stopped_meds"]) or "无"
    ds_baseline = ""
    if role == "DS":
        ds_baseline = "\n【入院基线】\n" + _dump(snap)
        all_rep_exams = sorted(
            list(vis.get("reported_positive") or []) + list(vis.get("reported_normal_exclusion") or []),
            key=lambda e: (int(e.get("result_day") or 0), str(e.get("result_hm") or ""), str(e.get("id") or "")),
        )
        ds_exam_cal_lines = (
            "\n".join(_format_exam_line_prompt(e, ad, clinical_cutoff, vis_mode) for e in all_rep_exams)
            if all_rep_exams else "- 住院期间无已回报辅助检查"
        )
        exam_section_block = (
            f"【本次住院已回报关键检查日历】\n{ds_exam_cal_lines}\n"
            f"【出院时尚待回报检查（严禁编造已出结果）】{pend_names}"
        )
        med_course = vis.get("inpatient_med_course") or []
        proj_dc = vis.get("discharge_meds")
        if proj_dc is None:
            proj_dc = _v10_proj.get_effective_discharge_meds_v10(profile, script).get("effective") or []
        ds_meds = [
            f"{m['name']} {m['dose']} {m['route']} {m['freq']}"
            + (f"（疗程：{m['discharge_course']}）" if str(m.get("discharge_course") or "").strip() else "")
            + (f" [输注规格：{m['iv_rate_spec']}]" if str(m.get("iv_rate_spec") or "").strip() else "")
            + f"（适应证：{m['indication']}）"
            for m in proj_dc
        ]
        ds_meds_txt = "\n".join(f"- {x}" for x in ds_meds) if ds_meds else "- 剧本未列出有效出院带药条目，请交代饮食生活及门诊随访复查要求"
        held_dc = vis.get("held_at_discharge_meds") or []
        held_dc_note = (
            ("\n【出院时仍处暂停期医嘱（未续开为有效出院带药）】\n" + "\n".join(
                f"- {hm['name']} {hm['dose']} {hm['route']} {hm['freq']}（暂停原因：{hm.get('reason') or '阶段性暂停'}）"
                for hm in held_dc
            ))
            if held_dc else ""
        )
        ev_bounds = vis.get("med_decision_evidence_bounds") or []
        ev_fact_lines = [b["rule"] for b in ev_bounds if b.get("post_stop_exams") and b.get("rule")]
        ev_fact_block = ("\n【停药时间-检查时序对照表（事实约束）】\n" + "\n".join(f"- {w}" for w in ev_fact_lines)) if ev_fact_lines else ""
        med_delta_block = (
            "【本次住院完整用药演进】\n"
            + ("\n".join(f"- {x}" for x in med_course) if med_course else "- 住院期间以支持观察为主")
            + ev_fact_block
            + f"\n【有效出院带药清单】\n{ds_meds_txt}"
            + held_dc_note
            + _format_home_meds_ds_block(script)
        )
        sup_block = f"\n【住院支持护理与非药物处置】{sup_txt}"
    else:
        if vis_mode == "causal":
            new_ex = vis.get("newly_reported_since_prev") or []
        else:
            new_ex = [
                e for e in (vis["reported_positive"] + vis["reported_normal_exclusion"])
                if int(e.get("result_day") or 0) == int(spec["day"])
            ]
        new_ex_block = (
            "【本时段新增回报检验/影像】\n" + "\n".join(_format_exam_line_prompt(e, ad, clinical_cutoff, vis_mode) for e in new_ex)
            if new_ex else "【本时段检查】无新回报；正文围绕已有病情与治疗反应记录，无需复述此提示。"
        )
        pend_rep_names = "、".join(e["name"] for e in (vis.get("pending_repeat_exams") or []))
        pend_rep_line = (
            f"\n【同名复查尚待回报警报（严禁提前写出复查结果）】{pend_rep_names}（此前初查已出结果不代表本次复查已回报，待复查回报后方可描述新复查结果）"
            if pend_rep_names else ""
        )
        post_proc_evs = list(vis.get("post_proc_start_exams") or [])
        post_proc_line = (
            f"\n【操作前指征截断提醒】本操作于 {vis.get('proc_start_hm')} 开始，以下在操作开始后才回报的检查严禁写成操作前决策依据："
            + "、".join(f"{pe.get('name')}({pe.get('result_hm')}回报)" for pe in post_proc_evs)
            if post_proc_evs else ""
        )
        exam_section_block = (
            f"{new_ex_block}\n"
            f"【仍待回报检查（严禁剧透结果）】{pend_names}\n"
            f"待报项目仅以本栏为准；未列项目不沿用旧文，也不推断为已回报。{pend_rep_line}{post_proc_line}"
        )
        new_md = vis.get("med_changes_since_prev") or []
        has_inter_note_med_handoff = any(
            tok in x for x in new_md for tok in ("停用", "前序时段已启用", "阶段性暂停", "恢复使用")
        )
        med_handoff_note = (
            "\n（跨文书衔接要求：以上包含自上篇文书以来已执行的停药/换药/暂停/恢复变更，正文须简明追记变更日期与衔接经过，避免与上篇在用方案脱节）"
            if has_inter_note_med_handoff else ""
        )
        new_sup = vis.get("supportive_changes_since_prev") or []
        all_delta_orders = new_md + (new_sup if role in ("SUP", "DAILY") else [])
        new_md_lines = "\n".join(f"- {x}" for x in all_delta_orders) if all_delta_orders else "- 本时段无新增/暂停/恢复/停用医嘱变更"
        active_items = list(vis["active_meds"]) + list(vis.get("decided_pending_meds") or [])
        if vis_mode == "unmasked" and vis.get("future_planned_meds"):
            active_items.extend(vis.get("future_planned_meds") or [])
        cur_med_brief = "；".join(active_items) if active_items else "当前无在用药物"
        stop_line = (
            f"\n【本时段/近期已停用短程医嘱】{stopped_txt}"
            if (role not in ("SUP", "DAILY") or any("停用" in x for x in new_md))
            else ""
        )
        med_delta_block = (
            f"【本时段医嘱与处置变更】\n{new_md_lines}{med_handoff_note}\n"
            f"【当前在用药物概要（含完整剂量/途径/频次）】{cur_med_brief}\n"
            f"【暂停期药物（当前停服/暂停，勿写成在用）】{held_txt}"
            f"{stop_line}"
        )
        sup_block = "" if role in ("SUP", "DAILY") else f"\n【当前支持护理与非药物处置】{sup_txt}"

    compact_postop = role in ("SUP", "DAILY") and vis.get("surg_visible") and vis["surg_visible"].get("phase") == "postop"
    if compact_postop and (vis["surg_visible"].get("drain_remove_day") == int(spec["day"])):
        compact_postop = False
    surg_rule = _format_surg_rule_v10(profile, vis, compact_postop=bool(compact_postop)) if profile["surgical"] else ""
    surg_blk = f"\n{surg_rule}" if surg_rule else ""
    timeline_card = ""
    if vis_mode == "causal" and (role == "DS" or (role in ("DAILY", "SUP") and int(spec["day"]) >= 2)):
        tl_items = list(vis.get("completed_event_timeline_card") or [])
        if tl_items:
            timeline_card = "\n【已发生事件权威日期速查卡（严格对齐真实日期与住院日，禁止使用「前日」或凭记忆改天）】\n" + "\n".join(f"- {it}" for it in tl_items)
    arith_items = list(vis.get("verified_arithmetic_ledger") or [])
    arith_blk = ("\n【核验参考：仅用于数值与状态核对，不逐条转写】\n" + "\n".join(f"- {x}" for x in arith_items)) if arith_items else ""
    closure_items = list(vis.get("pending_closure_ledger") or [])
    closure_blk = ("\n【待闭环事项参考（按临床需要交代追踪/恢复条件或处置去向）】\n" + "\n".join(f"- {x}" for x in closure_items)) if closure_items else ""
    dc_contract = vis.get("document_contract") or {}
    return (
        f"【第 {int(spec['k']) + 1} 轮续写窗口 Delta】当前文书时间：{cur_dt}（住院第{spec['day']}天）| 文书类型：{spec['doc_type_cn']} | 模式：{dc_contract.get('mode', 'contemporaneous')} | 承接上篇：{prev_dt_str}\n"
        f"【当前诊断状态】主诊断：{prim_dx_prose}；伴随诊断：{sec_txt}{sec_basis_line}{dx_upd_txt}{fp_diff_txt}{mem_block}{ds_baseline}\n"
        f"{exam_section_block}\n"
        f"{med_delta_block}{sup_block}{timeline_card}{arith_blk}{closure_blk}\n"
        f"{status_line}{surg_blk}\n\n"
        f"{fmt_footer}\n{role_guide}"
    )


def _build_raw_prefix_turn_prompt(
    profile, script, spec, prefix_vis, rolling_memory="", prev_spec=None, is_first_turn=False, snap=None, mode="day_prefix",
):
    """Shared raw-event prefix prompt renderer for Day-Prefix (cond_P) and Timestamp-Prefix (cond_T)."""
    ad = str(profile["admit_date"])
    ds = prefix_vis["daily_state"]
    role = spec["role"]
    cur_dt = f"{prefix_vis['date_str']} {spec['time']}"
    snap = snap or script.get("admission_snapshot") or {}
    w_kg = _resolve_baseline_weight_kg_v11(snap, script)
    weight_txt = f"；体重：{w_kg}kg" if w_kg is not None else ""

    admit_dx_raw = str(prefix_vis.get("admit_dx_name") or "").strip()
    admit_state = str(prefix_vis.get("admit_state") or "确诊").strip()
    admit_dx_prose = _format_dx_for_prose_v11(admit_dx_raw, admit_state)
    admit_sec_txt = "、".join(prefix_vis.get("admit_secondary_diagnoses") or []) or "无"
    diffs_txt = "；".join(prefix_vis.get("active_diffs") or []) or "结合病史做简要鉴别"

    guide = ROLE_GUIDES[role]
    dt_cn_cur = str(spec.get("doc_type_cn") or "")
    if role == "DAILY" and dt_cn_cur in ("介入诊疗及操作后观察记录", "有创操作及操作后观察记录"):
        guide = (
            f"请撰写【{dt_cn_cur}】，文首写当前日期时间（含HH:MM）及{dt_cn_cur}。\n"
            "按以下标题顺序：\n"
            "操作时间：\n操作指征与操前状态：\n操作经过与关键参数：\n操作后监测与处置：\n"
            "保留操作起止HH:MM、主要步骤、关键参数及操后即时体征、穿刺点或导管观察，不编造真值外细节。"
        )
    prefix_head = f"当前日期时间：{cur_dt}；年龄：{profile['age_text']}{weight_txt}；科室：{script['dept']}；文书名称：{spec['doc_type_cn']}。"
    role_guide = prefix_head + "\n" + guide

    evs = prefix_vis.get("prefix_events") or []
    ev_block = "\n".join(f"- {ev}" for ev in evs) if evs else "- 暂无新增住院事件记录"
    mon_txt = f" | 今日床旁监测：{ds['bedside_monitoring']}" if str(ds.get("bedside_monitoring") or "").strip() else ""
    vitals_line = (
        f"【当前最新观测体征（第{ds['day']}天 {ds.get('obs_hm') or ''}）】"
        f"T {ds['T']}℃ P {ds['P']}次/分 R {ds['R']}次/分 BP {ds['SBP']}/{ds['DBP']}mmHg | "
        f"{ds.get('bedside_symptoms_signs') or ''}{mon_txt}"
    )

    is_ts_mode = (mode == "timestamp_prefix")
    mode_lbl = "时间戳事件前缀" if is_ts_mode else "日级事件前缀"
    scope_lbl = f"截至当前文书时刻 {cur_dt} 的按时间戳截断原始事件前缀" if is_ts_mode else f"截至住院第 {spec['day']} 天（含当日）的按日事件前缀"
    home_meds_blk = _format_home_meds_baseline_block(script)
    home_ds_blk = _format_home_meds_ds_block(script) if role == "DS" else ""

    if is_first_turn:
        return (
            f"【第 1 轮入院基线与{mode_lbl}上下文】科室：{script['dept']}；性别：{profile['sex']}；年龄：{profile['age_text']}{weight_txt}；"
            f"入院时间：{ad} 09:30；当前文书时间：{cur_dt}（住院第{spec['day']}天）\n"
            f"【入院病史与查体基线】\n"
            f"- 主诉：{snap.get('chief_complaint') or script.get('chief_complaint', '')}\n"
            f"- 现病史：{script.get('hpi', '')}\n"
            f"- 既往史：{script.get('past_history', '')}\n"
            f"- 个人史与家族史：{script.get('personal_family_history', '')}\n"
            f"- 生命体征：T {snap.get('T')}℃ P {snap.get('P')}次/分 R {snap.get('R')}次/分 BP {snap.get('SBP')}/{snap.get('DBP')}mmHg\n"
            f"- 一般查体：{script.get('general_pe', '')}\n"
            f"- 专科情况：{snap.get('specialty_pe') or script.get('specialty_pe', '')}{home_meds_blk}\n"
            f"【入院初始诊断与鉴别】初始主诊断：{admit_dx_prose}；入院伴随诊断：{admit_sec_txt}；鉴别要点：{diffs_txt}\n"
            f"【{scope_lbl}】\n{ev_block}{home_ds_blk}\n"
            f"{vitals_line}\n\n"
            f"{WRITER_FOOTER_V10}\n{role_guide}"
        )

    prev_dt_str = (
        f"{_add_days_str(ad, prev_spec['day'])} {prev_spec['time']} {prev_spec['doc_type_cn']}"
        if prev_spec else "上一篇文书"
    )
    mem_block = ""
    if isinstance(rolling_memory, str) and rolling_memory.strip():
        mem_block = f"\n【早期病程摘要（因对话历史窗口裁剪补入）】\n{rolling_memory.strip()}"
    ds_snap_line = f"\n【入院基线快照】{_dump(snap)}" if role == "DS" else ""

    return (
        f"【第 {int(spec['k']) + 1} 轮{mode_lbl}续写】当前文书时间：{cur_dt}（住院第{spec['day']}天）| 文书类型：{spec['doc_type_cn']} | 承接上篇：{prev_dt_str}\n"
        f"【入院初始诊断基线】初始主诊断：{admit_dx_prose}；入院伴随诊断：{admit_sec_txt}；鉴别要点：{diffs_txt}{mem_block}{ds_snap_line}\n"
        f"【{scope_lbl}（请据此更新诊断、检查与治疗衔接）】\n{ev_block}{home_ds_blk}\n"
        f"{vitals_line}\n\n"
        f"{WRITER_FOOTER_V10}\n{role_guide}"
    )


def build_prefix_only_turn_prompt(
    profile, script, spec, prefix_vis, rolling_memory="", prev_spec=None, is_first_turn=False, snap=None,
):
    """Fair NHS-2026-style day-level event-prefix turn prompt sharing identical SYSTEM_WRITER_V10, WRITER_FOOTER_V10 & ROLE_GUIDES."""
    return _build_raw_prefix_turn_prompt(
        profile, script, spec, prefix_vis, rolling_memory=rolling_memory, prev_spec=prev_spec,
        is_first_turn=is_first_turn, snap=snap, mode="day_prefix",
    )


def build_timestamp_prefix_turn_prompt(
    profile, script, spec, prefix_vis, rolling_memory="", prev_spec=None, is_first_turn=False, snap=None,
):
    """Timestamp-Prefix turn prompt mirroring cond_P with strict timestamp cutoff."""
    return _build_raw_prefix_turn_prompt(
        profile, script, spec, prefix_vis, rolling_memory=rolling_memory, prev_spec=prev_spec,
        is_first_turn=is_first_turn, snap=snap, mode="timestamp_prefix",
    )
