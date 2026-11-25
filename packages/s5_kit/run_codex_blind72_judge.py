# -*- coding: utf-8 -*-
"""Air-gapped runner for blinded clinical grading of the 72-case (9-batch) pack via local Codex CLI."""
import argparse
import concurrent.futures
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from s5_common import setup_paths  # noqa: E402

setup_paths()

import ai_blind75_pack_and_score as bps  # noqa: E402


QUOTA_KEYWORDS = (
    "usage limit",
    "rate limit",
    "too many requests",
    "quota",
    "exceeded your",
    "429",
)


def _discover_codex_exe(explicit=None):
    if explicit:
        p = os.path.abspath(explicit)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"codex binary not found: {p}")
        return p
    local_app = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
    cands = glob.glob(os.path.join(local_app, "OpenAI", "Codex", "bin", "*", "codex.exe"))
    if cands:
        cands.sort(key=lambda x: os.path.getmtime(x), reverse=True)
        return cands[0]
    found = shutil.which("codex.exe") or shutil.which("codex")
    if found:
        return found
    raise FileNotFoundError("Could not locate codex.exe; pass --codex-bin explicitly.")


def _validate_batch_response(raw_text, expected_cases):
    objs = bps._extract_json_records_from_text(raw_text or "")
    by_id = {}
    for obj in objs:
        cid = str(obj.get("case_id") or obj.get("blind_id") or "").strip().upper()
        if cid not in expected_cases:
            continue
        dims = {d: float(obj[d]) for d in bps.DIM_COLS if d in obj and obj[d] is not None}
        tot = obj.get("total_score")
        if tot is None and len(dims) == len(bps.DIM_COLS):
            tot = sum(dims.values())
        if tot is None or len(dims) != len(bps.DIM_COLS):
            continue
        if abs(sum(dims.values()) - float(tot)) > 1e-6:
            continue
        by_id[cid] = obj
    missing = [cid for cid in expected_cases if cid not in by_id]
    return len(missing) == 0, missing, len(by_id)


def _is_quota_error(stderr_text, stdout_text):
    blob = ((stderr_text or "") + "\n" + (stdout_text or "")).lower()
    return any(k in blob for k in QUOTA_KEYWORDS)


def _run_one_batch(idx, batch_info, pack_dir, raw_out_dir, codex_bin, model, effort, max_retries, timeout_s):
    bname = batch_info["file"]
    expected = list(batch_info["cases"])
    prompt_path = os.path.join(pack_dir, "prompted_batches", f"PROMPT_{bname}")
    out_path = os.path.join(raw_out_dir, f"BATCH_{idx + 1:02d}_raw.txt")

    if os.path.isfile(out_path):
        with open(out_path, encoding="utf-8", errors="replace") as f:
            prev = f.read()
        ok, _, _ = _validate_batch_response(prev, expected)
        if ok:
            print(f"[SKIP_VALID] BATCH_{idx + 1:02d} ({expected[0]}..{expected[-1]})", flush=True)
            return {"batch_idx": idx + 1, "status": "cached_ok", "cases": len(expected), "elapsed_s": 0.0}

    with open(prompt_path, encoding="utf-8") as f:
        prompt_bytes = f.read().encode("utf-8")

    last_err = ""
    t_start = time.perf_counter()
    for attempt in range(max_retries + 1):
        with tempfile.TemporaryDirectory(prefix=f"blind_sandbox_b{idx + 1:02d}_") as sandbox_dir, \
             tempfile.TemporaryDirectory(prefix=f"blind_out_b{idx + 1:02d}_") as tmp_out_dir:
            tmp_msg = os.path.join(tmp_out_dir, f"msg_b{idx + 1:02d}_try{attempt}.txt")
            cmd = [
                codex_bin,
                "exec",
                "--ephemeral",
                "--skip-git-repo-check",
                "-s", "read-only",
                "-C", sandbox_dir,
                "-m", model,
                "-c", f'model_reasoning_effort="{effort}"',
                "-c", "mcp_servers.node_repl.enabled=false",
                "-o", tmp_msg,
                "-",
            ]
            print(f"[START] BATCH_{idx + 1:02d} try={attempt + 1}/{max_retries + 1} ({expected[0]}..{expected[-1]})", flush=True)
            try:
                proc = subprocess.run(
                    cmd,
                    input=prompt_bytes,
                    cwd=sandbox_dir,
                    capture_output=True,
                    timeout=timeout_s,
                )
            except subprocess.TimeoutExpired as exc:
                last_err = f"TIMEOUT after {timeout_s}s: {exc}"
                print(f"[WARN] BATCH_{idx + 1:02d} {last_err}", flush=True)
                continue

            stdout_txt = (proc.stdout or b"").decode("utf-8", errors="replace")
            stderr_txt = (proc.stderr or b"").decode("utf-8", errors="replace")
            msg_txt = ""
            if os.path.isfile(tmp_msg):
                with open(tmp_msg, encoding="utf-8", errors="replace") as mf:
                    msg_txt = mf.read()

            ok, missing, got_n = _validate_batch_response(msg_txt, expected)
            if proc.returncode == 0 and ok:
                os.makedirs(raw_out_dir, exist_ok=True)
                with open(out_path, "w", encoding="utf-8") as of:
                    of.write(msg_txt)
                dt_s = round(time.perf_counter() - t_start, 2)
                print(f"[DONE] BATCH_{idx + 1:02d} valid={got_n}/{len(expected)} elapsed={dt_s}s", flush=True)
                return {"batch_idx": idx + 1, "status": "ok", "cases": got_n, "elapsed_s": dt_s, "attempts": attempt + 1}

            last_err = f"rc={proc.returncode} got={got_n}/{len(expected)} missing={missing} stderr={stderr_txt[-400:]}"
            print(f"[RETRY_WAIT] BATCH_{idx + 1:02d} {last_err}", flush=True)
            if _is_quota_error(stderr_txt, stdout_txt):
                time.sleep(min(45, 15 * (attempt + 1)))
                if attempt == max_retries:
                    raise RuntimeError(f"QUOTA_OR_RATE_LIMIT:BATCH_{idx + 1:02d}:{last_err}")
            else:
                time.sleep(5)

    raise RuntimeError(f"BATCH_FAILED:BATCH_{idx + 1:02d}:{last_err}")


def main():
    ap = argparse.ArgumentParser(description="Run blinded gpt-6.1-sol evaluation over BLIND72 batches.")
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--codex-bin", default="")
    ap.add_argument("--model", default="gpt-6.1-sol")
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--timeout-sec", type=int, default=900)
    args = ap.parse_args()

    pack_dir = os.path.abspath(args.pack_dir)
    sealed_in_ws = os.path.join(pack_dir, "sealed_do_not_send_to_ai")
    if os.path.exists(sealed_in_ws):
        raise RuntimeError(f"REFUSE_SEALED_KEY_IN_PACK_DIR_DURING_RATING: {sealed_in_ws}")

    codex_bin = _discover_codex_exe(args.codex_bin or None)
    with open(os.path.join(pack_dir, "BLIND72_MANIFEST.json"), encoding="utf-8") as mf:
        man = json.load(mf)
    batches = man["batches"]
    raw_out_dir = os.path.join(pack_dir, "ai_judge_raw_outputs")
    os.makedirs(raw_out_dir, exist_ok=True)

    print(
        f"CODEX_BLIND72_START codex_bin={codex_bin} model={args.model} effort={args.reasoning_effort} "
        f"batches={len(batches)} concurrency={args.concurrency}",
        flush=True,
    )
    t0 = time.perf_counter()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        futs = {
            ex.submit(
                _run_one_batch,
                i,
                b,
                pack_dir,
                raw_out_dir,
                codex_bin,
                args.model,
                args.reasoning_effort,
                args.max_retries,
                args.timeout_sec,
            ): i
            for i, b in enumerate(batches)
        }
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    results.sort(key=lambda r: r["batch_idx"])
    summary = {
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "batches_done": len(results),
        "total_cases_validated": sum(r["cases"] for r in results),
        "wall_s": round(time.perf_counter() - t0, 2),
        "per_batch": results,
    }
    with open(os.path.join(raw_out_dir, "run_summary.json"), "w", encoding="utf-8") as sf:
        json.dump(summary, sf, ensure_ascii=False, indent=2)
    print("CODEX_BLIND72_ALL_DONE", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
