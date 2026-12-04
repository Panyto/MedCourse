#!/usr/bin/env python3
"""Sync active MedCourse packages (including frozen v1.4.13 and stage4_kit), public Route B source texts, and sanitized reports from workspace, then verify MANIFESTs and public safety."""
import argparse
import hashlib
import os
import re
import shutil
import stat
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WORKSPACE = REPO_ROOT.parent

PACKAGE_MAP = [
    ("产品开发/S1/medcourse_core", "packages/medcourse_core"),
    ("产品开发/路线B/route_b_kit", "packages/route_b_kit"),
    ("产品开发/S0/bench_core", "packages/bench_core"),
    ("产品开发/S1/gm_tools", "packages/gm_tools"),
    ("产品开发/S1/gold_kit", "packages/gold_kit"),
    ("产品开发/S5/stage4_kit", "packages/stage4_kit"),
    ("关1_单篇事实一致/2_代码/ruler_g1_core", "packages/rules/ruler_g1_core"),
    ("关1_单篇事实一致/2_代码/b7_rules", "packages/rules/b7_rules"),
    ("关2_跨文书时序一致/2_代码/g2_core", "packages/rules/g2_core"),
    ("产品开发/S0/g3_core", "packages/rules/g3_core"),
    ("关3_临床正确与安全/2_代码/g3_core", "packages/rules/g3_core_v02"),
    ("关4关5_写全不注水与真实感/2_代码/g45_core", "packages/rules/g45_core"),
    ("关6_多样性与长尾/2_代码/g6_core", "packages/rules/g6_core"),
]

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

PUBLIC_SOURCE_SUBDIRS = [
    ("产品开发/路线B/原文/nhc2019_text", "public_data/route_b_sources/nhc2019_text"),
    ("产品开发/路线B/原文/cma_county", "public_data/route_b_sources/cma_county"),
    ("产品开发/路线B/原文/abx_guideline_2015", "public_data/route_b_sources/abx_guideline_2015"),
]

PUBLIC_REPORT_ALLOWLIST = [
    ("产品开发/MedCourse_详细方法架构与核心创新点说明_20261204.md", "reports/MedCourse_v1413_详细方法架构与核心创新点说明_20261204.md"),
    ("产品开发/S5/v1413_最小契约冻结与Astra阶段4前置共识报告_20261202.md", "reports/v1413_最小契约冻结与Astra阶段4前置共识报告_20261202.md"),
    ("产品开发/S5/v1412_阶段3主实验48例官方双轨盲评与资源账单报告_20261201.md", "reports/v1412_阶段3主实验48例官方双轨盲评与资源账单报告_20261201.md"),
    ("产品开发/S5/v149_前置收口验收与裁判校准报告_20261201.md", "reports/v149_前置收口验收与裁判校准报告_20261201.md"),
    ("产品开发/S5/v148_阶段2_B2机制归因消融与校园DeepSeek上限评估报告_20261201.md", "reports/v148_阶段2_B2机制归因消融与校园DeepSeek上限评估报告_20261201.md"),
    ("产品开发/S5/v130_去C2轻量架构与未见测试集72例考卷B盲评报告_20261129.md", "reports/v130_去C2轻量架构与未见测试集72例考卷B盲评报告_20261129.md"),
    ("产品开发/S5/v130_全新未见48例三轨四臂硬审计总表.md", "reports/v130_全新未见48例三轨四臂硬审计总表.md"),
]

STRICT_HYGIENE_SUBTREES = ("packages/s5_kit", "packages/stage4_kit", "reports", "README.md")
DOC_PATH_HYGIENE_SUBTREES = ("reports", "README.md")

SKIP_DIRS = {"__pycache__", ".pytest_cache", ".git", ".ipynb_checkpoints"}
SKIP_SUFFIXES = {".pyc", ".pyo"}

FORBIDDEN_EXTS = {".tar.gz", ".tgz", ".zip", ".pdf", ".pem", ".key", ".env"}
FORBIDDEN_NAME_PATS = [
    re.compile(r"^stats_v", re.I),
    re.compile(r"^events.*\.(jsonl|json|csv|tsv)$", re.I),
    re.compile(r"deid_run9", re.I),
    re.compile(r"^SYNTH_"),
]
ALLOWED_JSONL = {
    "packages/rules/g6_core/q6_kit/official/example-ref.jsonl",
}
FORBIDDEN_TEXT_PATS = [
    (re.compile(r"\b122\.207\.\d+\.\d+\b"), "public_server_ip"),
    (re.compile(r"\b100\.79\.\d+\.\d+\b"), "internal_server_ip"),
    (re.compile(r"(?:sk-|hf_|ghp_|gho_)[A-Za-z0-9_]{16,}"), "secret_token"),
]
MAX_SINGLE_FILE_BYTES = 2 * 1024 * 1024  # 2 MB cap (public icd_names.csv is ~1.0 MB)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _remove_readonly(func, path, exc_info):
    os.chmod(path, stat.S_IWRITE)
    func(path)


def copy_tree_clean(src: Path, dst: Path) -> int:
    if not src.is_dir():
        raise FileNotFoundError(f"Missing source package directory: {src}")
    if dst.exists():
        shutil.rmtree(dst, onerror=_remove_readonly)
    copied = 0
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        rel = Path(root).relative_to(src)
        target_dir = dst / rel
        target_dir.mkdir(parents=True, exist_ok=True)
        for fn in files:
            sfile = Path(root) / fn
            if sfile.suffix in SKIP_SUFFIXES:
                continue
            dfile = target_dir / fn
            shutil.copy2(sfile, dfile)
            os.chmod(dfile, stat.S_IWRITE | stat.S_IREAD)
            copied += 1
    return copied


def sync_s5_kit_clean(src: Path, dst: Path) -> int:
    if not src.is_dir():
        raise FileNotFoundError(f"Missing s5_kit source directory: {src}")
    manifest = src / "MANIFEST.sha256"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing s5_kit MANIFEST.sha256: {manifest}")
    manifest_files = [
        re.split(r"\s+\*?", ln.strip(), maxsplit=1)[1]
        for ln in manifest.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    keep = ["MANIFEST.sha256"] + sorted(set(manifest_files) | set(S5_KIT_V14_ACTIVE_FILES))
    if dst.exists():
        shutil.rmtree(dst, onerror=_remove_readonly)
    dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    for fn in keep:
        sfile = src / fn
        if not sfile.is_file():
            raise FileNotFoundError(f"Missing s5_kit file: {sfile}")
        dfile = dst / fn
        shutil.copy2(sfile, dfile)
        os.chmod(dfile, stat.S_IWRITE | stat.S_IREAD)
        copied += 1
    # Sanitize local workstation username token in the repo copy only.
    quad_copy = dst / "v14_quad_blind_pack_and_score.py"
    q_txt = quad_copy.read_text(encoding="utf-8")
    q_txt_clean = q_txt.replace(', "91548"', "")
    if q_txt_clean != q_txt:
        quad_copy.write_text(q_txt_clean, encoding="utf-8")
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
        r"\[([^\]]+)\]\(file:///[^\)]+\)",
        lambda m: m.group(1) if "`" in m.group(1) else f"`{m.group(1)}`",
        txt,
    )
    txt = re.sub(r"[Cc]:[/\\]+Users[/\\]+91548[^\s\)\]`\"',，。；;]*", "<local-scratch-path>", txt)
    txt = re.sub(r"[Dd]:[/\\]+Panyto[^\s\)\]`\"',，。；;]*", "<local-workspace-path>", txt)
    txt = txt.replace("91548", "<user>")
    txt = re.sub(r"[A-Za-z0-9._-]*csu\.edu\.cn", "<campus-api-host>", txt, flags=re.I)
    txt = txt.replace("\u00b7", "-")
    txt = txt.replace("揭盲", "拆封").replace("脱盲", "拆封").replace("认识论", "时序可知性")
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
                for raw_pat, lbl in [("\u00b7", "middle_dot"), ("\u8131\u76f2", "forbidden_tuomang"), ("\u63ed\u76f2", "forbidden_jiemang"), ("\u8ba4\u8bc6\u8bba", "forbidden_epistemic"), ("91548", "local_user_id")]:
                    if raw_pat in txt:
                        raise AssertionError(f"Strict hygiene violation ({lbl}) in {rel}")
            if any(rel_posix.startswith(sub + "/") or rel_posix == sub for sub in DOC_PATH_HYGIENE_SUBTREES):
                for raw_pat, lbl in [("file:///", "local_file_uri"), ("C:\\Users\\", "local_windows_user_path"), ("C:/Users/", "local_windows_user_path"), ("csu.edu.cn", "campus_host")]:
                    if raw_pat in txt:
                        raise AssertionError(f"Doc path hygiene violation ({lbl}) in {rel}")
    return total_files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=str(DEFAULT_WORKSPACE), help="Source workspace root directory")
    ap.add_argument("--verify-only", action="store_true", help="Only verify manifests and safety gate without copying")
    args = ap.parse_args()
    ws = Path(args.workspace).resolve()

    if not args.verify_only:
        total_pkg = 0
        for src_rel, dst_rel in PACKAGE_MAP:
            n = copy_tree_clean(ws / src_rel, REPO_ROOT / dst_rel)
            total_pkg += n
            print(f"Synced package {dst_rel}: {n} files")
        n_s5 = sync_s5_kit_clean(ws / S5_KIT_SRC, REPO_ROOT / S5_KIT_DST)
        total_pkg += n_s5
        print(f"Synced package {S5_KIT_DST}: {n_s5} files")
        total_pub = 0
        for src_rel, dst_rel in PUBLIC_SOURCE_SUBDIRS:
            n = copy_public_texts(ws / src_rel, REPO_ROOT / dst_rel)
            total_pub += n
            print(f"Synced public texts {dst_rel}: {n} files")
        total_rep = copy_allowlisted_reports(ws)
        print(f"Synced allowlisted reports: {total_rep} files")
        print(f"Total synced: {total_pkg} package files, {total_pub} public text files, {total_rep} reports")

    manifests = verify_manifests()
    for pkg_rel, n in manifests:
        print(f"MANIFEST verified OK: {pkg_rel} ({n} entries)")
    total_files = run_public_safety_gate()
    print(f"PUBLIC SAFETY GATE PASSED: {total_files} files audited, 0 violations.")


if __name__ == "__main__":
    main()
