# -*- coding: utf-8 -*-
"""Reusable 1-minute polling GPU grabber and job runner for Google Colab CLI.

Strictly targets high-tier GPUs (default priority: A100:hm -> A100:std -> H100:std)
without silently downgrading to L4/T4, and supports hot-cutover of fallback sessions,
file upload, live script execution, result download, and guaranteed VM release.
"""
import argparse
import datetime as dt
import os
import re
import shutil
import subprocess
import sys
import time


DEFAULT_COLAB_BIN = shutil.which("colab") or os.path.join(
    os.path.expanduser("~"), ".local", "bin", "colab.exe" if os.name == "nt" else "colab"
)
DEFAULT_TARGETS = "A100:hm,A100:std,H100:std"
BALANCE_RE = re.compile(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", re.IGNORECASE)


def parse_targets(spec):
    """Parse comma-separated '<GPU>:<hm|std>' targets into validated tuples."""
    targets = []
    for raw_item in str(spec or "").split(","):
        item = raw_item.strip()
        if not item:
            continue
        if ":" in item:
            gpu_part, shape_part = item.split(":", 1)
        else:
            gpu_part, shape_part = item, "std"
        gpu = gpu_part.strip().upper()
        shape = shape_part.strip().lower()
        if shape not in ("hm", "std"):
            raise ValueError(f"Invalid target shape {shape!r} in {item!r}; expected 'hm' or 'std'")
        if not gpu:
            raise ValueError(f"Empty GPU name in target {item!r}")
        targets.append((gpu, shape))
    if not targets:
        raise ValueError("No valid targets parsed from --targets")
    return targets


def parse_arrow_mappings(items, flag_name):
    """Parse repeatable 'SRC=>DST' path mappings safely on Windows paths."""
    pairs = []
    for raw in items or []:
        if "=>" not in raw:
            raise ValueError(f"{flag_name} requires 'SRC=>DST' separator, got: {raw!r}")
        src, dst = raw.split("=>", 1)
        src = src.strip()
        dst = dst.strip()
        if not src or not dst:
            raise ValueError(f"Empty source or destination in {flag_name}: {raw!r}")
        pairs.append((src, dst))
    return pairs


def resolve_colab_bin(cli_path):
    """Resolve existing colab CLI executable path."""
    if cli_path and os.path.isfile(cli_path):
        return cli_path
    for cand in (cli_path, "colab.EXE", "colab"):
        if cand:
            found = shutil.which(cand)
            if found:
                return found
    raise FileNotFoundError(f"Unable to locate colab CLI executable (checked {cli_path!r} and PATH)")


class Logger:
    """Line logger writing ISO-timestamped messages to stdout and optional log file."""

    def __init__(self, log_path=None):
        self._fh = None
        if log_path:
            parent = os.path.dirname(os.path.abspath(log_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            self._fh = open(log_path, "a", encoding="utf-8")

    def log(self, msg):
        ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] [grabber] {msg}"
        print(line, flush=True)
        if self._fh is not None:
            self._fh.write(line + "\n")
            self._fh.flush()

    def write_raw(self, line_text):
        print(line_text, end="", flush=True)
        if self._fh is not None:
            self._fh.write(line_text)
            self._fh.flush()

    def close(self):
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def cfg_flags(config_path):
    return ["--config", config_path] if config_path else []


def base_child_env(retry_zero=False):
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    if retry_zero:
        env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    return env


def check_cu_balance(colab_bin, config_path, min_cu, logger):
    """Check current Colab compute-unit balance and enforce --min-cu threshold."""
    cmd = [colab_bin, *cfg_flags(config_path), "usage"]
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=base_child_env(),
            timeout=45,
        )
    except subprocess.TimeoutExpired:
        logger.log("usage check timed out; skipping CU guard this round.")
        return True
    combined = f"{res.stdout or ''}\n{res.stderr or ''}"
    m = BALANCE_RE.search(combined)
    if not m:
        tail = last_meaningful_line(combined)
        logger.log(f"usage parse failed (rc={res.returncode}): {tail}")
        return True
    balance = float(m.group(1))
    logger.log(f"CU balance={balance:.2f} (min_cu={min_cu:.2f})")
    if balance < min_cu:
        logger.log(f"STOPPING: CU balance {balance:.2f} < min_cu {min_cu:.2f}")
        return False
    return True


def last_meaningful_line(text, limit=180):
    for ln in reversed((text or "").splitlines()):
        s = ln.strip()
        if s and not set(s) <= {"─", "│", "┌", "┐", "└", "┘", " "}:
            return s[:limit]
    return ""


def summarize_failure(combined, rc):
    if "Service Unavailable" in combined or "503" in combined:
        return f"503 Service Unavailable (rc={rc})"
    tail = last_meaningful_line(combined)
    return f"rc={rc} {tail}" if tail else f"rc={rc}"


def stop_session(colab_bin, config_path, session_name, logger):
    """Stop a Colab session cleanly without raising on teardown errors."""
    cmd = [colab_bin, *cfg_flags(config_path), "stop", "-s", session_name]
    logger.log(f"stopping session '{session_name}' (config={config_path or 'default'})...")
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=base_child_env(),
            timeout=60,
        )
        out = last_meaningful_line(f"{res.stdout or ''}\n{res.stderr or ''}")
        logger.log(f"stop '{session_name}' finished rc={res.returncode}: {out}")
        return res.returncode == 0
    except Exception as exc:  # noqa: BLE001
        logger.log(f"stop '{session_name}' warning: {exc}")
        return False


def parse_stop_spec(spec):
    if "|" in spec:
        cfg, sess = spec.split("|", 1)
        return cfg.strip() or None, sess.strip()
    return None, spec.strip()


def stream_exec_script(colab_bin, config_path, session_name, script_path, logger):
    cmd = [colab_bin, *cfg_flags(config_path), "exec", "-s", session_name, "--timeout", "0", "-f", script_path]
    logger.log(f"executing script on '{session_name}': {script_path}")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=base_child_env(),
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        logger.write_raw(line)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"colab exec failed rc={rc}")
    logger.log(f"exec completed rc=0 on '{session_name}'")


def run_transfer(colab_bin, config_path, session_name, direction, src, dst, logger):
    if direction == "download":
        parent = os.path.dirname(os.path.abspath(dst))
        if parent:
            os.makedirs(parent, exist_ok=True)
    cmd = [colab_bin, *cfg_flags(config_path), direction, "-s", session_name, src, dst]
    logger.log(f"{direction}: {src} -> {dst}")
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=base_child_env(),
        timeout=300,
    )
    out = f"{res.stdout or ''}\n{res.stderr or ''}".strip()
    if res.returncode != 0:
        raise RuntimeError(f"colab {direction} failed rc={res.returncode}: {out[-600:]}")
    logger.log(f"{direction} OK: {last_meaningful_line(out)}")


def main():
    ap = argparse.ArgumentParser(description="1-minute polling GPU grabber & runner for Google Colab CLI.")
    ap.add_argument("-s", "--session", required=True, help="Target Colab session name to allocate.")
    ap.add_argument("--targets", default=DEFAULT_TARGETS, help=f"Priority '<GPU>:<hm|std>' list (default: {DEFAULT_TARGETS}).")
    ap.add_argument("--interval", type=float, default=60.0, help="Target polling period in seconds (default: 60.0).")
    ap.add_argument("--max-polls", type=int, default=0, help="Max poll rounds (0 = unlimited).")
    ap.add_argument("--min-cu", type=float, default=15.0, help="Minimum Colab compute units required (default: 15.0).")
    ap.add_argument("--colab-bin", default=DEFAULT_COLAB_BIN, help=f"Path to colab CLI (default: {DEFAULT_COLAB_BIN}).")
    ap.add_argument("--config", default=None, help="Optional colab --config state JSON path for the target session.")
    ap.add_argument("--abort-if-exists", default=None, help="Exit 0 cleanly before polling if this local file exists.")
    ap.add_argument("--stop-on-acquire", default=None, help="Stop fallback session ('SESSION' or 'CONFIG|SESSION') upon acquire.")
    ap.add_argument("--upload", action="append", default=[], help="Repeatable 'LOCAL_PATH=>REMOTE_PATH' upload after acquire.")
    ap.add_argument("--exec-script", default=None, help="Optional local .py script to run with `colab exec --timeout 0 -f`.")
    ap.add_argument("--download", action="append", default=[], help="Repeatable 'REMOTE_PATH=>LOCAL_PATH' download after exec.")
    ap.add_argument("--auto-stop-after-exec", action="store_true", help="Always stop target session in finally block when --exec-script is set.")
    ap.add_argument("--log-file", default=None, help="Optional local log file path.")
    args = ap.parse_args()

    active_targets = parse_targets(args.targets)
    uploads = parse_arrow_mappings(args.upload, "--upload")
    downloads = parse_arrow_mappings(args.download, "--download")
    colab_bin = resolve_colab_bin(args.colab_bin)

    for local_src, _ in uploads:
        if not os.path.isfile(local_src):
            raise FileNotFoundError(f"Upload source does not exist: {local_src}")
    if args.exec_script and not os.path.isfile(args.exec_script):
        raise FileNotFoundError(f"Exec script does not exist: {args.exec_script}")
    if args.config:
        cfg_parent = os.path.dirname(os.path.abspath(args.config))
        if cfg_parent:
            os.makedirs(cfg_parent, exist_ok=True)

    logger = Logger(args.log_file)
    acquired = None
    try:
        target_str = ",".join(f"{g}:{s}" for g, s in active_targets)
        logger.log(f"STARTED session={args.session} targets=[{target_str}] interval={args.interval}s colab={colab_bin}")

        poll_idx = 0
        while True:
            poll_idx += 1
            round_t0 = time.monotonic()

            if args.abort_if_exists and os.path.exists(args.abort_if_exists):
                logger.log(f"abort-if-exists triggered: {args.abort_if_exists}")
                return 0

            if poll_idx == 1 or poll_idx % 10 == 1:
                if not check_cu_balance(colab_bin, args.config, args.min_cu, logger):
                    return 3

            if not active_targets:
                logger.log("No remaining entitled targets to poll; exiting rc=2.")
                return 2

            for gpu, shape in list(active_targets):
                if args.abort_if_exists and os.path.exists(args.abort_if_exists):
                    logger.log(f"abort-if-exists triggered: {args.abort_if_exists}")
                    return 0

                cmd = [colab_bin, *cfg_flags(args.config), "new", "-s", args.session, "--gpu", gpu]
                if shape == "hm":
                    cmd.append("--high-mem")
                logger.log(f"poll={poll_idx} trying {gpu}:{shape} ...")
                try:
                    res = subprocess.run(
                        cmd,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        env=base_child_env(retry_zero=True),
                        timeout=75,
                    )
                    combined = f"{res.stdout or ''}\n{res.stderr or ''}"
                    rc = res.returncode
                except subprocess.TimeoutExpired:
                    logger.log(f"poll={poll_idx} target={gpu}:{shape} timed out after 75s")
                    continue

                if rc == 0 and "Session READY" in combined:
                    acquired = (gpu, shape)
                    logger.log(f"GRABBED_GPU_READY session={args.session} gpu={gpu} shape={shape} poll={poll_idx}")
                    break

                if "Backend rejected accelerator" in combined:
                    logger.log(f"poll={poll_idx} target={gpu}:{shape} rejected by backend (400); dropping from targets.")
                    active_targets.remove((gpu, shape))
                    if not active_targets:
                        logger.log("All targets rejected by backend; exiting rc=2.")
                        return 2
                elif "Allocation refused (precondition failed)" in combined:
                    logger.log(f"poll={poll_idx} target={gpu}:{shape} ALLOCATION_REFUSED_412 (too many active sessions or quota limit).")
                else:
                    logger.log(f"poll={poll_idx} target={gpu}:{shape} unavailable: {summarize_failure(combined, rc)}")

            if acquired is not None:
                break

            if args.max_polls > 0 and poll_idx >= args.max_polls:
                logger.log(f"Reached max_polls={args.max_polls} without acquiring GPU; exiting rc=1.")
                return 1

            elapsed = time.monotonic() - round_t0
            sleep_s = max(5.0, args.interval - elapsed)
            logger.log(f"poll={poll_idx} round took {elapsed:.1f}s; sleeping {sleep_s:.1f}s ...")
            time.sleep(sleep_s)

        try:
            if args.stop_on_acquire:
                old_cfg, old_sess = parse_stop_spec(args.stop_on_acquire)
                if old_sess:
                    stop_session(colab_bin, old_cfg, old_sess, logger)

            for local_src, remote_dst in uploads:
                run_transfer(colab_bin, args.config, args.session, "upload", local_src, remote_dst, logger)

            if args.exec_script:
                stream_exec_script(colab_bin, args.config, args.session, args.exec_script, logger)

            for remote_src, local_dst in downloads:
                run_transfer(colab_bin, args.config, args.session, "download", remote_src, local_dst, logger)

            logger.log(f"ALL_POST_ACQUIRE_DONE session={args.session} acquired={acquired[0]}:{acquired[1]}")
            return 0
        finally:
            if args.auto_stop_after_exec and args.exec_script:
                stop_session(colab_bin, args.config, args.session, logger)
    finally:
        logger.close()


if __name__ == "__main__":
    sys.exit(main())
