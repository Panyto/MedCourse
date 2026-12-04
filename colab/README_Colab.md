# MedCourse Colab 公开演示与备用运行指南（`v1.4.13` + `stage4_kit`）

本目录提供一套对齐现役 **`v1.4.13` 生成引擎（`packages/s5_kit`）** 与 **Stage 4 `Bridge A` 状态迁移套件（`packages/stage4_kit`）** 的 Colab 引导脚本与 Notebook，支持**零 GPU 离线体验核心机制**，也支持在挂载 GPU 时一键启动本地 `vLLM` 试跑公开临床路径合成演示。

## 一、隐私与合规边界

1. **允许在 Colab 上运行的任务**：
   - 全仓 5 步一键单测与公开安全门禁校验（`python -B scripts/run_all_tests.py`）；
   - 零 GPU 离线机制演示：`run_visibility_projection_demo()`（检验回报前后视野变化 + `B1` 结构化事件通道可见性非干扰校验）与 `run_bridge_a_sample_demo()`（生成四域合成时间线与 `VerifiedState` 标准状态清单）；
   - 基于公开国家卫健委临床路径知识库 `packages/s5_kit/kb_v30_nhc100.json` 与 `public_data/route_b_sources/` 的公开合成演示。
2. **严禁上传或接入 Colab 的数据**：
   - 任何医院去标识或原始病历（`deid_run9*`）、医院派生统计参数表（`stats_v*.json`）、基于医院统计分布采样的非公开样例，以及受 PhysioNet DUA 约束的 `MIMIC-IV` 原始数据。`colab_bootstrap.py` 内置 `PRIVACY_GUARD_PAT` 路径与参数拦截保护。

## 二、主要接口速查（`colab/colab_bootstrap.py`）

| 函数 | 是否需要 GPU | 用途 |
|---|---|---|
| `setup_env()` | 否 | 仅挂载现役 `packages/s5_kit` 与 `packages/stage4_kit` 至 `sys.path` / `PYTHONPATH` |
| `inspect_gpu()` | 否 | 检测当前运行时是否挂载 GPU 及显存余量 |
| `run_visibility_projection_demo(out_dir=None)` | 否 | 调用 `v10_event_projector.project_v14_context`，演示胸部 CT 回报前（在途）与回报后（确诊）的医生视野变化，并实测改写未来结构化结果时当前投影视图的字节级不变性 |
| `run_bridge_a_sample_demo(out_dir=None)` | 否 | 调用 `bridge_a_builder.build_bridge_a_dataset`，本地零 API 费用独立构造检验、面板、微生物、药嘱四域合成时间线与 `VerifiedState` 状态清单 |
| `run_public_kb_vllm_demo(diagnosis="社区获得性肺炎", use_llm=False, ...)` | 可选 | 查询公开知识库 `kb_v30_nhc100.json` 并整理当下医生提示词；设 `use_llm=True` 时可连本地 `vLLM` 生成示例文书 |
| `start_vllm(...)` / `stop_vllm(handle)` | 是 | 在 `127.0.0.1` 启动或关闭兼容 OpenAI 接口的本地 `vLLM` 服务 |

## 三、本地直接体验（无需 Colab）

在仓库根目录直接运行：

```bash
python -B -c "from colab import colab_bootstrap as cb; cb.run_visibility_projection_demo(); cb.run_bridge_a_sample_demo(); cb.run_public_kb_vllm_demo(use_llm=False)"
```
