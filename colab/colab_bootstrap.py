#!/usr/bin/env python3
"""Colab Ultra bootstrap & safe runner for public/synthetic MedCourse v1.4.13 + Stage 4 tasks."""
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PRIVACY_GUARD_PAT = re.compile(
    r"(deid_run9|stats_v0\d|events_norm|slots_real|mimic[-_]?iv|physionet|thin[_-]?a)",
    re.I,
)


class PrivacyGuardError(RuntimeError):
    """Raised when restricted hospital/patient-derived filenames are passed on cloud Colab."""


def _assert_public_or_synthetic(value: str, label: str = "path"):
    if value and PRIVACY_GUARD_PAT.search(str(value)):
        raise PrivacyGuardError(
            f"Blocked {label}={value!r}: patient/hospital-derived or PhysioNet-restricted data must stay on controlled institutional servers, never Google Colab."
        )


def setup_env(repo_root=None) -> dict:
    """Configure environment variables and sys.path for active s5_kit (v1.4.13) and stage4_kit."""
    root = Path(repo_root or REPO_ROOT).resolve()
    pkgs = root / "packages"
    s5_dir = pkgs / "s5_kit"
    s4_dir = pkgs / "stage4_kit"
    os.environ["PYTHONIOENCODING"] = "utf-8"

    py_roots = [s5_dir, s4_dir]
    for p in reversed(py_roots):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)
    os.environ["PYTHONPATH"] = os.pathsep.join(str(p) for p in py_roots)
    return {
        "repo_root": str(root),
        "s5_kit": str(s5_dir),
        "stage4_kit": str(s4_dir),
        "public_kb_json": str(s5_dir / "kb_v30_nhc100.json"),
        "public_sources": str(root / "public_data" / "route_b_sources"),
    }


def inspect_gpu() -> dict:
    """Inspect attached GPU hardware and verify VRAM suitability for Colab Ultra."""
    if not shutil.which("nvidia-smi"):
        print("[GPU] nvidia-smi not found (CPU runtime; offline v1.4.13 & Bridge A demos work without GPU).")
        return {"available": False, "gpus": []}
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    gpus = []
    for line in r.stdout.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 4:
            gpus.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "total_mib": int(parts[2]),
                    "free_mib": int(parts[3]),
                }
            )
    for g in gpus:
        vram_gb = g["total_mib"] / 1024.0
        note = (
            "OK for Qwen/Qwen3-32B-AWQ (A100/L4) & Qwen/Qwen3-8B bf16"
            if vram_gb >= 22.0
            else "NOTE: <22 GiB (sufficient for Qwen/Qwen3-8B or offline CPU demos; use A100/L4 for 32B-AWQ)"
        )
        print(f"[GPU {g['index']}] {g['name']} | Total: {vram_gb:.1f} GiB | Free: {g['free_mib']/1024:.1f} GiB -> {note}")
    return {"available": bool(gpus), "gpus": gpus}


def wait_vllm(port: int = 8101, timeout_s: int = 420, proc=None, log_path: str = "") -> list:
    """Wait until loopback vLLM /v1/models responds HTTP 200."""
    url = f"http://127.0.0.1:{port}/v1/models"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            tail = Path(log_path).read_text(encoding="utf-8", errors="ignore")[-2500:] if log_path and Path(log_path).exists() else ""
            raise RuntimeError(f"vLLM exited early with code {proc.returncode}.\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    models = [m.get("id") for m in data.get("data", [])]
                    print(f"[vLLM] Ready on {url} -> models={models}")
                    return models
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            time.sleep(3)
    raise TimeoutError(f"Timed out after {timeout_s}s waiting for {url}")


def start_vllm(
    model: str = "Qwen/Qwen3-8B",
    port: int = 8101,
    served_name: str = None,
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.88,
    dtype: str = "auto",
    download_dir: str = None,
    log_path: str = "/tmp/medcourse_vllm.log",
    timeout_s: int = 420,
):
    """Launch loopback OpenAI-compatible vLLM server for public synthetic v1.4.13 demos."""
    _assert_public_or_synthetic(model, "model")
    if download_dir:
        _assert_public_or_synthetic(download_dir, "download_dir")
        os.makedirs(download_dir, exist_ok=True)
    if dtype == "bfloat16" and any(k in (model or "").lower() for k in ("awq", "gptq")):
        dtype = "auto"
    try:
        return {"proc": None, "port": port, "models": wait_vllm(port=port, timeout_s=2)}
    except (TimeoutError, urllib.error.URLError):
        pass

    served = served_name or model.split("/")[-1]
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model,
        "--served-model-name",
        served,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        dtype,
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--no-enable-log-requests",
    ]
    if download_dir:
        cmd.extend(["--download-dir", str(download_dir)])

    env = dict(os.environ)
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.makedirs(Path(log_path).parent, exist_ok=True)
    log_f = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    print(f"[vLLM] Starting pid={proc.pid} model={model} as {served!r} on 127.0.0.1:{port} (log={log_path})...")
    models = wait_vllm(port=port, timeout_s=timeout_s, proc=proc, log_path=log_path)
    return {"proc": proc, "port": port, "served_name": served, "models": models, "log_path": log_path}


def stop_vllm(handle=None):
    """Stop vLLM process launched by start_vllm."""
    proc = handle.get("proc") if isinstance(handle, dict) else handle
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
    print("[vLLM] Stopped.")


def _make_demo_profile_and_script():
    """Construct a self-contained 100% fictional synthetic admission fixture for offline demos."""
    profile = {
        "admission_id": "DEMO-PUBLIC-CAP-001",
        "idx": 0,
        "admit_date": "2025-03-10",
        "sex": "男",
        "age": 62.0,
        "age_text": "62岁",
        "dept": "呼吸内科",
        "primary_dx_raw": "社区获得性肺炎",
        "code3": "J15",
        "pregnant": False,
        "gest_weeks": None,
        "los": 5,
        "surgical": False,
        "suggested_procedure": None,
        "clean_comorbidities": ["高血压"],
        "use_kb_pathway": True,
        "weight_source": "synthetic_profile",
        "synthetic_weight_kg": 66.0,
    }
    script = {
        "dept": "呼吸内科",
        "weight_kg": 66.0,
        "weight_source": "synthetic_profile",
        "chief_complaint": "咳嗽、咳黄痰伴发热3天",
        "hpi": "患者3天前受凉后出现咳嗽、咳黄黏痰伴发热，最高体温38.6℃，门诊拟肺部感染收入院。",
        "past_history": "既往高血压病史5年，平时规律口服氨氯地平5mg qd，血压控制尚可。",
        "personal_family_history": "否认吸烟饮酒史，否认家族遗传病史。",
        "general_pe": "神志清楚，心率96次/分，律齐，双肺呼吸音粗。",
        "specialty_pe": "右下肺可闻及少许湿性啰音，未闻及胸膜摩擦音。",
        "diagnosis_plan": {
            "trajectory": "疑似->确诊",
            "primary_dx_full": "社区获得性肺炎（右肺下叶）",
            "admit_dx_name": "肺部感染待查",
            "admit_state": "疑似",
            "discharge_state": "确诊",
            "prior_evidence_source": "",
            "confirm_exam_id": "E2",
            "confirm_basis": "胸部CT平扫示右肺下叶斑片状实变影，确立社区获得性肺炎诊断",
            "secondary_diagnoses": [
                {"name": "高血压", "source": "pre_existing", "at_admission": True, "exam_id": None, "basis": "既往高血压病史5年"},
            ],
            "differentials": [
                {"name": "肺栓塞", "reason": "发热咳嗽需鉴别", "status": "clinical_distinction", "exclude_exam_id": None, "exclude_basis": "无突发胸痛及单侧下肢肿胀"},
            ],
        },
        "exams": [
            {
                "id": "E1",
                "name": "血常规及C反应蛋白",
                "kind": "检验",
                "exam_status": "abnormal_diagnostic",
                "order_day": 0,
                "order_hm": "09:40",
                "result_day": 0,
                "result_hm": "12:30",
                "pending_at_discharge": False,
                "finding": "WBC 13.8x10^9/L，CRP 68.5 mg/L",
                "clinical_response": "支持急性细菌性感染，继续经验性抗感染",
            },
            {
                "id": "E2",
                "name": "胸部CT平扫",
                "kind": "影像",
                "exam_status": "abnormal_diagnostic",
                "order_day": 0,
                "order_hm": "10:00",
                "result_day": 1,
                "result_hm": "08:30",
                "pending_at_discharge": False,
                "finding": "右肺下叶见斑片状渗出及实变影",
                "clinical_response": "确立社区获得性肺炎诊断",
            },
            {
                "id": "E3",
                "name": "痰培养及药敏",
                "kind": "培养",
                "exam_status": "normal_exclusion",
                "order_day": 1,
                "order_hm": "09:00",
                "result_day": 7,
                "result_hm": "14:00",
                "pending_at_discharge": True,
                "finding": "待回报",
                "clinical_response": "出院后门诊随访培养结果",
            },
        ],
        "treatments": {
            "medications": [
                {
                    "name": "左氧氟沙星注射液",
                    "generic_name": "左氧氟沙星",
                    "dose": "0.5g",
                    "route": "静滴",
                    "freq": "qd",
                    "basis_type": "empiric_admission",
                    "trigger_exam_id": None,
                    "decide_day": 0,
                    "decide_hm": "10:00",
                    "start_day": 0,
                    "start_hm": "10:30",
                    "stop_day": 4,
                    "stop_hm": "16:00",
                    "hold_windows": [],
                    "target_condition": "社区获得性肺炎",
                    "indication": "经验性抗感染",
                    "discharge_med": False,
                    "discharge_course": None,
                },
                {
                    "name": "氨氯地平片",
                    "generic_name": "氨氯地平",
                    "dose": "5mg",
                    "route": "口服",
                    "freq": "qd",
                    "basis_type": "chronic_continuation",
                    "trigger_exam_id": None,
                    "decide_day": 0,
                    "decide_hm": "09:40",
                    "start_day": 0,
                    "start_hm": "10:00",
                    "stop_day": None,
                    "stop_hm": None,
                    "hold_windows": [{"start_day": 2, "end_day": 2, "reason": "一过性血压偏低暂停1天"}],
                    "target_condition": "高血压",
                    "indication": "基础高血压维持降压",
                    "discharge_med": True,
                    "discharge_course": "长期维持口服",
                },
            ],
            "supportive_actions": [],
            "surgery": None,
        },
        "daily_states": [
            {"day": 0, "obs_hm": "09:30", "T": 38.4, "P": 96, "R": 21, "SBP": 148, "DBP": 88, "bedside_symptoms_signs": "咳嗽、咳黄痰，右下肺湿啰音", "bedside_monitoring": ""},
            {"day": 1, "obs_hm": "08:30", "T": 37.8, "P": 88, "R": 20, "SBP": 138, "DBP": 82, "bedside_symptoms_signs": "体温下降，仍有咳嗽", "bedside_monitoring": ""},
            {"day": 2, "obs_hm": "08:30", "T": 37.1, "P": 82, "R": 19, "SBP": 106, "DBP": 66, "bedside_symptoms_signs": "精神改善，一过性血压偏低", "bedside_monitoring": ""},
            {"day": 3, "obs_hm": "08:30", "T": 36.8, "P": 78, "R": 18, "SBP": 130, "DBP": 78, "bedside_symptoms_signs": "咳嗽明显减轻", "bedside_monitoring": ""},
            {"day": 4, "obs_hm": "08:30", "T": 36.6, "P": 76, "R": 18, "SBP": 128, "DBP": 78, "bedside_symptoms_signs": "症状基本缓解", "bedside_monitoring": ""},
            {"day": 5, "obs_hm": "09:00", "T": 36.5, "P": 74, "R": 18, "SBP": 126, "DBP": 76, "bedside_symptoms_signs": "病情稳定，拟办理出院", "bedside_monitoring": ""},
        ],
    }
    return profile, script


def run_visibility_projection_demo(out_dir: str = None) -> dict:
    """Zero-GPU offline demo: show v1.4.13 visibility projection before vs after exam release + B1 non-interference."""
    if out_dir:
        _assert_public_or_synthetic(out_dir, "out_dir")
    setup_env()
    import v10_event_projector as proj  # noqa: E402
    import v14_core_engine as eng  # noqa: E402

    profile, script = _make_demo_profile_and_script()
    spec_pre = {"role": "FP", "day": 0, "time": "11:30", "doc_type_cn": "首次病程记录", "k": 1}
    spec_post = {"role": "SUP", "day": 1, "time": "09:00", "doc_type_cn": "上级医师查房记录", "k": 2}

    vis_pre = proj.project_v14_context(
        profile, script, spec_pre, visibility_mode="causal", prior_specs=[], sanitize_fn=eng._sanitize_causal_basis_text
    )
    vis_post = proj.project_v14_context(
        profile, script, spec_post, visibility_mode="causal", prior_specs=[spec_pre], sanitize_fn=eng._sanitize_causal_basis_text
    )

    # Verify B1 non-interference: mutating future E2/E3 results must not alter vis_pre by even 1 byte
    alt_script = copy.deepcopy(script)
    alt_script["exams"][1]["finding"] = "改写后的未来CT结果：双肺多发实变"
    alt_script["exams"][2]["finding"] = "改写后的未来培养：金黄色葡萄球菌"
    vis_pre_alt = proj.project_v14_context(
        profile, alt_script, spec_pre, visibility_mode="causal", prior_specs=[], sanitize_fn=eng._sanitize_causal_basis_text
    )
    b1_byte_identical = json.dumps(vis_pre, ensure_ascii=False, sort_keys=True) == json.dumps(
        vis_pre_alt, ensure_ascii=False, sort_keys=True
    )
    if not b1_byte_identical:
        raise AssertionError("B1 non-interference violation detected in visibility projection demo!")

    pre_pending_ids = [x["id"] for x in vis_pre.get("ordered_pending", [])]
    post_reported_ids = sorted(
        {
            x["id"]
            for k in ("reported_positive", "reported_normal_exclusion", "newly_reported_since_prev")
            for x in vis_post.get(k, [])
            if isinstance(x, dict) and "id" in x
        }
    )
    post_pending_ids = [x["id"] for x in vis_post.get("ordered_pending", [])]

    summary = {
        "demo": "v1.4.13_visibility_projection",
        "pre_cutoff": "Day0 11:30 (FP)",
        "pre_pending_exam_ids": pre_pending_ids,
        "pre_visible_dx": vis_pre.get("primary_dx_name"),
        "pre_dx_status": vis_pre.get("primary_status"),
        "post_cutoff": "Day1 09:00 (SUP)",
        "post_reported_exam_ids": post_reported_ids,
        "post_pending_exam_ids": post_pending_ids,
        "post_visible_dx": vis_post.get("primary_dx_name"),
        "post_dx_status": vis_post.get("primary_status"),
        "post_just_confirmed": bool(vis_post.get("just_confirmed")),
        "b1_future_perturbation_byte_identical": b1_byte_identical,
    }
    if out_dir:
        out_p = Path(out_dir).resolve()
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "visibility_projection_demo.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print("[Visibility Demo]", json.dumps(summary, ensure_ascii=False))
    return summary


def run_bridge_a_sample_demo(out_dir: str = None) -> dict:
    """Zero-GPU offline demo: generate 4-domain synthetic Bridge A timelines and VerifiedState ledgers."""
    if out_dir:
        _assert_public_or_synthetic(out_dir, "out_dir")
    setup_env()
    import bridge_a_builder as ba  # noqa: E402

    ds = ba.build_bridge_a_dataset(
        n_train_counts={"lab": 4, "med": 2, "micro": 2, "panel": 2},
        n_val_counts={"lab": 2, "med": 1, "micro": 1, "panel": 1},
        n_fmt_counts={"train": 2, "val": 1},
    )
    domains_present = sorted({r.get("domain") for r in ds["final_train"]})
    sample_state = ds["state_train"][0]
    summary = {
        "demo": "stage4_bridge_a_offline",
        "final_train_rows": len(ds["final_train"]),
        "state_train_rows": len(ds["state_train"]),
        "final_val_rows": len(ds["final_val"]),
        "state_val_rows": len(ds["state_val"]),
        "domains_present": domains_present,
        "sample_state_domain": sample_state.get("domain"),
        "sample_state_trajectory_id": sample_state.get("trajectory_id"),
        "sample_verified_state_preview": sample_state.get("assistant", "")[:240],
    }
    if out_dir:
        out_p = Path(out_dir).resolve()
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "bridge_a_sample_demo.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print("[Bridge A Demo]", json.dumps(summary, ensure_ascii=False))
    return summary


def run_public_kb_vllm_demo(
    diagnosis: str = "社区获得性肺炎",
    use_llm: bool = False,
    port: int = 8101,
    model: str = "Qwen3-8B",
    out_dir: str = None,
) -> dict:
    """Query public NHC-100 kb_v30_nhc100.json and compile a v1.4.13 prompt; optionally call local vLLM."""
    if out_dir:
        _assert_public_or_synthetic(out_dir, "out_dir")
    paths = setup_env()
    import kb_cdss_tools as kb_tools  # noqa: E402
    import v10_event_projector as proj  # noqa: E402
    import v10_prompts as prompts  # noqa: E402
    import v14_core_engine as eng  # noqa: E402

    kb_db = json.loads(Path(paths["public_kb_json"]).read_text(encoding="utf-8"))
    kb_hits = kb_tools.search_clinical_pathways([diagnosis], age=62, sex="男", pregnant=False, kb_db=kb_db)
    profile, script = _make_demo_profile_and_script()
    spec = {"role": "FP", "day": 0, "time": "11:00", "doc_type_cn": "首次病程记录", "k": 1}
    vis = proj.project_v14_context(
        profile, script, spec, visibility_mode="causal", prior_specs=[], sanitize_fn=eng._sanitize_causal_basis_text
    )
    prompt_text = prompts.build_v10_turn_prompt(profile, script, spec, vis, "", prev_spec=None, is_first_turn=True)

    result = {
        "demo": "v1.4.13_public_kb_demo",
        "diagnosis_query": diagnosis,
        "kb_matched_count": int(kb_hits.get("matched_count", 0)) if isinstance(kb_hits, dict) else 0,
        "matched_pathways": [m.get("pathway") for m in kb_hits.get("matched_pathways", [])] if isinstance(kb_hits, dict) else [],
        "compiled_prompt_chars": len(prompt_text),
        "use_llm": bool(use_llm),
        "generated_preview": "",
    }
    if use_llm:
        payload = json.dumps(
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": "你是严谨的住院医师，请严格依据给定的当下可见临床事实书写首次病程记录，绝不臆测未回报检查结果。"},
                    {"role": "user", "content": prompt_text},
                ],
                "temperature": 0.2,
                "max_tokens": 1024,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = body["choices"][0]["message"]["content"]
        result["generated_preview"] = text[:500]
        if out_dir:
            out_p = Path(out_dir).resolve()
            out_p.mkdir(parents=True, exist_ok=True)
            (out_p / "public_kb_vllm_note.txt").write_text(text, encoding="utf-8")
    if out_dir:
        out_p = Path(out_dir).resolve()
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "public_kb_demo_summary.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print("[Public KB Demo]", json.dumps(result, ensure_ascii=False))
    return result
