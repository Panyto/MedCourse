#!/usr/bin/env python3
"""Sync active MedCourse packages (v1.4.13 s5_kit and stage4_kit), public Route B texts, and sanitized reports from workspace, then verify MANIFESTs and public safety."""
import argparse
import hashlib
import os
import re
import shutil
import stat
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WORKSPACE = REPO_ROOT.parent

S5_KIT_SRC = "产品开发/S5/s5_kit"
S5_KIT_DST = "packages/s5_kit"
S5_KIT_V14_ACTIVE_FILES = (
    "v14_core_engine.py",
    "v10_event_projector.py",
    "v10_prompts.py",
    "v14_cohort_filter.py",
    "run_v14_ablation.py",
    "v14_quad_blind_pack_and_score.py",
    "build_nhc100_public_kb.py",
    "kb_v30_nhc100.json",
    "kb_cdss_tools.py",
    "test_v14_core_suite.py",
    "test_v14_noninterference_suite.py",
)

STAGE4_KIT_SRC = "产品开发/S5/stage4_kit"
STAGE4_KIT_DST = "packages/stage4_kit"
STAGE4_REPO_PRESERVED_FILES = (
    "README.md",
    "posthoc_lab_exploratory_erratum.py",
    "test_posthoc_lab_erratum.py",
)

PUBLIC_SOURCE_SUBDIRS = [
    ("产品开发/路线B/原文/nhc2019_text", "public_data/route_b_sources/nhc2019_text"),
    ("产品开发/路线B/原文/cma_county", "public_data/route_b_sources/cma_county"),
    ("产品开发/路线B/原文/abx_guideline_2015", "public_data/route_b_sources/abx_guideline_2015"),
]

PUBLIC_REPORT_ALLOWLIST = [
    ("产品开发/MedCourse_论文写作总纲_背景方法实验与下游设计_v1413_20261204.md", "reports/MedCourse_论文写作总纲_背景方法实验与下游设计_v1413_20261204.md"),
    ("产品开发/论文写作/01_论文核心故事线_数据痛点方法与验证.md", "reports/MedCourse_论文核心故事线与方法验证总览_20261204.md"),
    ("产品开发/论文写作/02_ACL论文逐章写作蓝图与图表规划.md", "reports/MedCourse_ACL论文逐章写作蓝图与图表规划_20261204.md"),
    ("产品开发/S5/v1413_最小契约冻结与Astra阶段4前置共识报告_20261202.md", "reports/v1413_最小契约冻结与Astra阶段4前置共识报告_20261202.md"),
    ("产品开发/S5/v1412_阶段3主实验48例官方双轨盲评与资源账单报告_20261201.md", "reports/v1412_阶段3主实验48例官方双轨盲评与资源账单报告_20261201.md"),
    ("产品开发/S5/v149_前置收口验收与裁判校准报告_20261201.md", "reports/v149_前置收口验收与裁判校准报告_20261201.md"),
    ("产品开发/S5/v148_阶段2_B2机制归因消融与校园DeepSeek上限评估报告_20261201.md", "reports/v148_阶段2_B2机制归因消融与校园DeepSeek上限评估报告_20261201.md"),
]

STRICT_HYGIENE_SUBTREES = (
    "packages/s5_kit",
    "packages/stage4_kit",
    "reports",
    "examples",
    "colab",
    "scripts",
    "README.md",
)
DOC_PATH_HYGIENE_SUBTREES = (
    "packages/s5_kit",
    "packages/stage4_kit",
    "reports",
    "examples",
    "colab",
    "scripts",
    "README.md",
)

SKIP_DIRS = {"__pycache__", ".pytest_cache", ".git", ".ipynb_checkpoints"}
SKIP_SUFFIXES = {".pyc", ".pyo"}

FORBIDDEN_EXTS = {".tar.gz", ".tgz", ".zip", ".pdf", ".pem", ".key", ".env"}
FORBIDDEN_NAME_PATS = [
    re.compile(r"^stats_v", re.I),
    re.compile(r"^events.*\.(jsonl|json|csv|tsv)$", re.I),
    re.compile(r"deid_run9", re.I),
    re.compile(r"^SYNTH_"),
]
ALLOWED_JSONL = set()

# Generic privacy/host/path detectors (no hardcoded personal, campus, HPC, or IP literals).
_NON_LOOPBACK_IPV4_RE = re.compile(
    r"(?<![0-9.])(?!127\.0\.0\.1\b|0\.0\.0\.0\b)"
    r"(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![0-9.])"
)
FORBIDDEN_TEXT_PATS = [
    (_NON_LOOPBACK_IPV4_RE, "non_loopback_ipv4"),
    (re.compile(r"(?:sk-|hf_|ghp_|gho_)[A-Za-z0-9_]{16,}"), "secret_token"),
]
DOC_PATH_HYGIENE_PATS = [
    (re.compile(r"file:[\/]{3}", re.I), "local_file_uri"),
    (re.compile(r"[A-Za-z]:[\\/]Users[\\/][A-Za-z0-9._-]+", re.I), "local_windows_user_path"),
    (re.compile(r"[A-Za-z]:[\\/][A-Za-z0-9._-]+[\\/]Project[\\/]", re.I), "local_windows_project_path"),
    (re.compile(r"/(?:home|groups/[A-Za-z0-9_-]+/home)/[A-Za-z0-9._-]+", re.I), "local_unix_or_hpc_home"),
    (re.compile(r"[A-Za-z0-9._-]+\.edu\.cn\b", re.I), "campus_edu_host"),
]
MAX_SINGLE_FILE_BYTES = 2 * 1024 * 1024  # 2 MB cap


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _remove_readonly(func, path, exc_info):
    os.chmod(path, stat.S_IWRITE)
    func(path)


def write_package_manifest(pkg_dir: Path) -> int:
    lines = []
    for f in sorted(pkg_dir.rglob("*")):
        if not f.is_file() or f.name == "MANIFEST.sha256":
            continue
        if any(part in SKIP_DIRS for part in f.relative_to(pkg_dir).parts) or f.suffix in SKIP_SUFFIXES:
            continue
        rel = f.relative_to(pkg_dir).as_posix()
        lines.append(f"{sha256_file(f)}  {rel}")
    manifest_path = pkg_dir / "MANIFEST.sha256"
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.chmod(manifest_path, stat.S_IWRITE | stat.S_IREAD)
    return len(lines)


def sync_s5_kit_clean(src: Path, dst: Path) -> int:
    if not src.is_dir():
        raise FileNotFoundError(f"Missing s5_kit source directory: {src}")
    preserved_readme = (dst / "README.md").read_text(encoding="utf-8") if (dst / "README.md").is_file() else None
    if dst.exists():
        shutil.rmtree(dst, onerror=_remove_readonly)
    dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    for fn in sorted(S5_KIT_V14_ACTIVE_FILES):
        sfile = src / fn
        if not sfile.is_file():
            raise FileNotFoundError(f"Missing s5_kit file: {sfile}")
        dfile = dst / fn
        shutil.copy2(sfile, dfile)
        os.chmod(dfile, stat.S_IWRITE | stat.S_IREAD)
        copied += 1
    # Sanitize numeric local workstation username token in the repo copy only.
    quad_copy = dst / "v14_quad_blind_pack_and_score.py"
    q_txt = quad_copy.read_text(encoding="utf-8")
    q_txt_clean = re.sub(r', "\d{5}"', "", q_txt)
    if q_txt_clean != q_txt:
        quad_copy.write_text(q_txt_clean, encoding="utf-8")
    if preserved_readme is not None:
        (dst / "README.md").write_text(preserved_readme, encoding="utf-8")
        copied += 1
    write_package_manifest(dst)
    return copied


def _sanitize_stage4_repo_copies(dst: Path) -> None:
    """Replace machine-specific default paths in repo copies of stage4_kit only."""
    for rel in (
        "eval_stage4_suite.py",
        "generate_bridge_a_self_state.py",
        "train_bridge_a_lora.py",
        "train_stage4_lora.py",
    ):
        p = dst / rel
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        new_txt = re.sub(r'default="/(?:home|groups)/[^"]+/qwen3-8b"', 'default="Qwen/Qwen3-8B"', txt)
        new_txt = re.sub(r'(path|disk_root)="/home/[^"]+"', r'\1="."', new_txt)
        if new_txt != txt:
            p.write_text(new_txt, encoding="utf-8")

    ts4 = dst / "test_stage4_kit.py"
    if ts4.is_file():
        txt = ts4.read_text(encoding="utf-8")
        if "\nimport os\n" not in txt and not txt.startswith("import os\n"):
            txt = txt.replace("import json\n", "import json\nimport os\n", 1)
        old_block = re.compile(
            r'    def test_07_build_sft_corpus_real_dev48_surgery_hold_pending_and_leak_audit\(self\):\n'
            r'        dirs = \[\n.*?\n'
            r'        if not dirs\[0\]\.exists\(\):\n'
            r'            self\.skipTest\("Dev-48 dir not present"\)',
            re.S,
        )
        new_block = (
            '    def test_07_build_sft_corpus_real_dev48_surgery_hold_pending_and_leak_audit(self):\n'
            '        env_dirs = os.environ.get("MEDCOURSE_DEV48_DIRS", "").strip()\n'
            '        dirs = [Path(p) for p in env_dirs.split(os.pathsep) if p.strip()] if env_dirs else []\n'
            '        if not dirs or not all(d.exists() for d in dirs):\n'
            '            self.skipTest("Optional Dev-48 dir not configured via MEDCOURSE_DEV48_DIRS")'
        )
        txt = old_block.sub(new_block, txt)
        ts4.write_text(txt, encoding="utf-8")


def sync_stage4_kit_clean(src: Path, dst: Path) -> int:
    if not src.is_dir():
        raise FileNotFoundError(f"Missing stage4_kit source directory: {src}")
    preserved = {}
    for rel in STAGE4_REPO_PRESERVED_FILES:
        p = dst / rel
        if p.is_file():
            preserved[rel] = p.read_bytes()
    if dst.exists():
        shutil.rmtree(dst, onerror=_remove_readonly)
    copied = 0
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        rel_dir = Path(root).relative_to(src)
        target_dir = dst / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        for fn in files:
            sfile = Path(root) / fn
            if sfile.suffix in SKIP_SUFFIXES:
                continue
            dfile = target_dir / fn
            shutil.copy2(sfile, dfile)
            os.chmod(dfile, stat.S_IWRITE | stat.S_IREAD)
            copied += 1
    _sanitize_stage4_repo_copies(dst)
    for rel, raw in preserved.items():
        p = dst / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)
        os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
        copied += 1
    write_package_manifest(dst)
    return copied


def copy_public_texts(src: Path, dst: Path) -> int:
    if not src.is_dir():
        raise FileNotFoundError(f"Missing public source directory: {src}")
    if dst.exists():
        shutil.rmtree(dst, onerror=_remove_readonly)
    dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    for f in sorted(src.iterdir()):
        if f.is_file() and (f.suffix.lower() == ".txt" or f.name == "SOURCES.json"):
            dfile = dst / f.name
            shutil.copy2(f, dfile)
            os.chmod(dfile, stat.S_IWRITE | stat.S_IREAD)
            copied += 1
    return copied


def sanitize_public_markdown(txt: str) -> str:
    txt = re.sub(
        r"\[([^\]]+)\]\(file:[\/]{3}[^\)]+\)",
        lambda m: m.group(1) if "`" in m.group(1) else f"`{m.group(1)}`",
        txt,
    )
    txt = re.sub(r"[A-Za-z]:[/\\]+Users[/\\]+[^\s\)\]`\"',，。；;]*", "<local-scratch-path>", txt, flags=re.I)
    txt = re.sub(r"[A-Za-z]:[/\\]+[^\s\)\]`\"',，。；;/\\]+[/\\]+Project[^\s\)\]`\"',，。；;]*", "<local-workspace-path>", txt, flags=re.I)
    txt = re.sub(r"/(?:home|groups/[A-Za-z0-9_-]+/home)/[A-Za-z0-9._-]+(?:/[^\s\)\]`\"',，。；;]*)?", "<local-server-path>", txt, flags=re.I)
    txt = re.sub(r"[A-Za-z0-9._-]+\.edu\.cn\b", "<campus-api-host>", txt, flags=re.I)
    txt = _NON_LOOPBACK_IPV4_RE.sub("<server-ip>", txt)
    txt = txt.replace("\u00b7", "-")
    txt = txt.replace("\u63ed\u76f2", "拆封").replace("\u8131\u76f2", "拆封").replace("\u8ba4\u8bc6\u8bba", "时序可知性")
    return txt


def copy_allowlisted_reports(ws: Path) -> int:
    reports_root = REPO_ROOT / "reports"
    if reports_root.exists():
        shutil.rmtree(reports_root, onerror=_remove_readonly)
    reports_root.mkdir(parents=True, exist_ok=True)
    copied = 0
    for src_rel, dst_rel in PUBLIC_REPORT_ALLOWLIST:
        src = ws / src_rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing allowlisted public report: {src}")
        dst = REPO_ROOT / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        sanitized = sanitize_public_markdown(src.read_text(encoding="utf-8"))
        dst.write_text(sanitized, encoding="utf-8")
        os.chmod(dst, stat.S_IWRITE | stat.S_IREAD)
        copied += 1
    return copied


def verify_manifests() -> list:
    checked = []
    for manifest_path in sorted((REPO_ROOT / "packages").rglob("MANIFEST.sha256")):
        pkg_dir = manifest_path.parent
        count = 0
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            digest, rel = re.split(r"\s+\*?", line, maxsplit=1)
            target = pkg_dir / rel
            if not target.is_file() and rel.startswith(pkg_dir.name + "/"):
                target = pkg_dir.parent / rel
            if not target.is_file():
                raise AssertionError(f"MANIFEST missing file: {target}")
            actual = sha256_file(target)
            if actual != digest:
                raise AssertionError(f"MANIFEST sha256 mismatch in {pkg_dir.name}/{rel}: {actual} != {digest}")
            count += 1
        checked.append((str(pkg_dir.relative_to(REPO_ROOT)), count))
    return checked


def run_public_safety_gate() -> int:
    total_files = 0
    for f in sorted(REPO_ROOT.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(REPO_ROOT)
        if ".git" in rel.parts:
            continue
        if "__pycache__" in rel.parts or f.suffix in SKIP_SUFFIXES:
            raise AssertionError(f"Bytecode artifact found in public repo: {rel}")
        total_files += 1
        low_name = f.name.lower()
        for ext in FORBIDDEN_EXTS:
            if low_name.endswith(ext):
                raise AssertionError(f"Forbidden extension in public repo: {rel}")
        if f.suffix.lower() == ".jsonl" and rel.as_posix() not in ALLOWED_JSONL:
            raise AssertionError(f"Unallowlisted jsonl in public repo: {rel}")
        for pat in FORBIDDEN_NAME_PATS:
            if pat.search(f.name):
                raise AssertionError(f"Forbidden filename pattern in public repo: {rel}")
        size = f.stat().st_size
        if size > MAX_SINGLE_FILE_BYTES:
            raise AssertionError(f"File exceeds {MAX_SINGLE_FILE_BYTES} bytes ({size}): {rel}")
        if f.suffix.lower() in {".py", ".md", ".json", ".jsonl", ".csv", ".txt", ".sh", ".ipynb", ".toml", ".yml", ".yaml"}:
            txt = f.read_text(encoding="utf-8", errors="ignore")
            for pat, label in FORBIDDEN_TEXT_PATS:
                m = pat.search(txt)
                if m:
                    raise AssertionError(f"Forbidden text ({label}) in {rel}: {m.group(0)}")
            rel_posix = rel.as_posix()
            if any(rel_posix.startswith(sub + "/") or rel_posix == sub for sub in STRICT_HYGIENE_SUBTREES):
                for raw_pat, lbl in [
                    ("\u00b7", "middle_dot"),
                    ("\u8131\u76f2", "forbidden_tuomang"),
                    ("\u63ed\u76f2", "forbidden_jiemang"),
                    ("\u8ba4\u8bc6\u8bba", "forbidden_epistemic"),
                ]:
                    if raw_pat in txt:
                        raise AssertionError(f"Strict hygiene violation ({lbl}) in {rel}")
            if any(rel_posix.startswith(sub + "/") or rel_posix == sub for sub in DOC_PATH_HYGIENE_SUBTREES):
                for pat, lbl in DOC_PATH_HYGIENE_PATS:
                    m = pat.search(txt)
                    if m:
                        raise AssertionError(f"Doc path hygiene violation ({lbl}) in {rel}: {m.group(0)}")
    return total_files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=str(DEFAULT_WORKSPACE), help="Source workspace root directory")
    ap.add_argument("--verify-only", action="store_true", help="Only verify manifests and safety gate without copying")
    args = ap.parse_args()
    ws = Path(args.workspace).resolve()

    if not args.verify_only:
        n_s5 = sync_s5_kit_clean(ws / S5_KIT_SRC, REPO_ROOT / S5_KIT_DST)
        print(f"Synced package {S5_KIT_DST}: {n_s5} files")
        n_s4 = sync_stage4_kit_clean(ws / STAGE4_KIT_SRC, REPO_ROOT / STAGE4_KIT_DST)
        print(f"Synced package {STAGE4_KIT_DST}: {n_s4} files")
        total_pub = 0
        for src_rel, dst_rel in PUBLIC_SOURCE_SUBDIRS:
            n = copy_public_texts(ws / src_rel, REPO_ROOT / dst_rel)
            total_pub += n
            print(f"Synced public texts {dst_rel}: {n} files")
        total_rep = copy_allowlisted_reports(ws)
        print(f"Synced allowlisted reports: {total_rep} files")
        print(f"Total synced: {n_s5 + n_s4} package files, {total_pub} public text files, {total_rep} reports")

    manifests = verify_manifests()
    for pkg_rel, n in manifests:
        print(f"MANIFEST verified OK: {pkg_rel} ({n} entries)")
    total_files = run_public_safety_gate()
    print(f"PUBLIC SAFETY GATE PASSED: {total_files} files audited, 0 violations.")


if __name__ == "__main__":
    main()
