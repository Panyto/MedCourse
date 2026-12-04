#!/usr/bin/env python3
"""Cross-platform 5-step test runner for active MedCourse v1.4.13 + Stage 4 packages, Colab demos, and MANIFEST checks."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PKGS = REPO_ROOT / "packages"


def base_env() -> dict:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def run_step(name: str, cmd: list, cwd: Path, extra_py_paths: list = None):
    print(f"\n=== [{name}] ===", flush=True)
    env = base_env()
    if extra_py_paths:
        env["PYTHONPATH"] = os.pathsep.join(str(p) for p in extra_py_paths)
    else:
        env.pop("PYTHONPATH", None)
    r = subprocess.run(cmd, cwd=cwd, env=env)
    if r.returncode != 0:
        raise SystemExit(f"Step failed ({r.returncode}): {name}")


def run_colab_smoke():
    print("\n=== [4. colab bootstrap & offline demo smoke check] ===", flush=True)
    nb_path = REPO_ROOT / "colab" / "MedCourse_Colab_Ultra.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4 and len(nb.get("cells", [])) >= 3, "Invalid Colab notebook structure"

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from colab import colab_bootstrap as cb  # noqa: E402

    # Verify privacy guard blocks restricted identifiers
    blocked = False
    try:
        cb._assert_public_or_synthetic("stats_v09_hospital.json", "smoke_test")
    except cb.PrivacyGuardError:
        blocked = True
    assert blocked, "PrivacyGuardError was not raised on restricted filename"

    paths = cb.setup_env(REPO_ROOT)
    assert Path(paths["s5_kit"]).is_dir() and Path(paths["stage4_kit"]).is_dir()

    with tempfile.TemporaryDirectory() as td:
        vis = cb.run_visibility_projection_demo(out_dir=td)
        assert vis["b1_future_perturbation_byte_identical"] is True
        assert "E2" in vis["pre_pending_exam_ids"]
        assert "E2" in vis["post_reported_exam_ids"]
        assert vis["pre_dx_status"] == "疑似" and vis["post_dx_status"] == "确诊"

        ba = cb.run_bridge_a_sample_demo(out_dir=td)
        assert ba["final_train_rows"] > 0 and ba["state_train_rows"] > 0
        assert {"lab", "lab_panel_state", "medication", "microbiology"}.issubset(set(ba["domains_present"]))

        kb = cb.run_public_kb_vllm_demo(diagnosis="社区获得性肺炎", use_llm=False, out_dir=td)
        assert kb["kb_matched_count"] >= 1
        assert kb["compiled_prompt_chars"] > 100
    print("COLAB BOOTSTRAP & OFFLINE DEMO SMOKE CHECK PASSED!", flush=True)


def main():
    run_step(
        "0. MANIFEST & Public Safety Gate",
        [sys.executable, "-B", str(REPO_ROOT / "scripts/sync_from_workspace.py"), "--verify-only"],
        REPO_ROOT,
    )
    run_step(
        "1. s5_kit (v1.4.13 core + B1 non-interference)",
        [sys.executable, "-B", "-m", "unittest", "discover", "-s", ".", "-p", "test_*.py"],
        PKGS / "s5_kit",
        extra_py_paths=[PKGS / "s5_kit"],
    )
    run_step(
        "2. stage4_kit (Bridge A + Stage 4 + erratum)",
        [sys.executable, "-B", "-m", "unittest", "discover", "-s", ".", "-p", "test_*.py"],
        PKGS / "stage4_kit",
        extra_py_paths=[PKGS / "stage4_kit"],
    )
    run_step(
        "3. stage4_kit/demo_test_eval (held-out preflight)",
        [sys.executable, "-B", "-m", "unittest", "discover", "-s", "demo_test_eval", "-p", "test_*.py"],
        PKGS / "stage4_kit",
        extra_py_paths=[PKGS / "stage4_kit", PKGS / "stage4_kit" / "demo_test_eval"],
    )
    run_colab_smoke()
    print("\nALL 5 REPOSITORY TEST STEPS AND MANIFEST CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
