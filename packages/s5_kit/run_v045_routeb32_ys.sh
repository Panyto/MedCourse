#!/bin/bash
set -uo pipefail
umask 077

BASE=/home/weify/pyt
ROOT=$BASE/product/s5_r2
PORT=8108
SERVED_MODEL="Qwen3-32B-AWQ"
MODEL_DIR="$BASE/models/Qwen3-32B-AWQ"
VL="$BASE/env/vllm032/bin/vllm"
PY="$BASE/env/bin/python"
OUT_DIR="${1:-$ROOT/generated/v045_heldout32_routeb_20261124}"
SERVE_LOG="$ROOT/logs/vllm_v045_routeb32_${PORT}.log"

source "$BASE/.secrets/llm.env"
source "$BASE/gates/S0/v02/code/env.sh"

export MEDCOURSE_CORE_DIR="$BASE/product/v037_s5r2/medcourse_core"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TMPDIR="$BASE/tmp"
export XDG_CACHE_HOME="$BASE/.cache"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONPATH="$ROOT/code:$MEDCOURSE_CORE_DIR:$BASE/gates/S0/bench_core:$BASE/gates/S0:$BASE/gates/G3/g2_core:$BASE/gates/Q45b/g45_core"

mkdir -p "$ROOT/logs" "$ROOT/generated" "$BASE/tmp" "$BASE/.cache"

if [ -e "$OUT_DIR/run_config.json" ] || [ -e "$OUT_DIR/scripts_and_schedules_pre_writer.jsonl" ] || [ -e "$OUT_DIR/heldout32_full_ledger.json" ]; then
  echo "[$(date '+%F %T')] ERROR: OUT_DIR already has artifacts: $OUT_DIR" >&2
  exit 2
fi

cleanup_vllm() {
  for p in $(pgrep -u "$(id -un)" -f "vllm serve .*--port ${PORT}( |$)" || true); do
    pkill -TERM -P "$p" 2>/dev/null || true
    kill -TERM "$p" 2>/dev/null || true
  done
  for _ in $(seq 1 15); do
    pgrep -u "$(id -un)" -f "vllm serve .*--port ${PORT}( |$)" >/dev/null 2>&1 || break
    sleep 1
  done
  for p in $(pgrep -u "$(id -un)" -f "vllm serve .*--port ${PORT}( |$)" || true); do
    pkill -KILL -P "$p" 2>/dev/null || true
    kill -KILL "$p" 2>/dev/null || true
  done
  sleep 2
}

trap cleanup_vllm EXIT INT TERM

served_ok() {
  "$PY" - <<PY 2>/dev/null
import json, os, urllib.request
req = urllib.request.Request(
    "http://127.0.0.1:${PORT}/v1/models",
    headers={"Authorization": "Bearer " + os.environ.get("VLLM_API_KEY", "")},
)
try:
    print(",".join(m["id"] for m in json.load(urllib.request.urlopen(req, timeout=5))["data"]))
except Exception:
    pass
PY
}

GPUS=$(
  "$PY" - <<'PY'
import subprocess
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
    text=True,
)
idle = []
for ln in out.strip().splitlines():
    idx_s, mem_s = [x.strip() for x in ln.split(",", 1)]
    idx, mem = int(idx_s), int(mem_s)
    if idx in (4, 5, 6, 7) and mem < 500:
        idle.append(str(idx))
if len(idle) < 2:
    raise SystemExit(1)
print(",".join(idle[:2]))
PY
) || {
  echo "[$(date '+%F %T')] ERROR: fewer than 2 idle GPUs in {4,5,6,7}" >&2
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader >&2
  exit 3
}

echo "[$(date '+%F %T')] ACQUIRED_IDLE_GPUS=$GPUS (strictly avoiding GPU 0,1,2,3)"
export CUDA_VISIBLE_DEVICES="$GPUS"
rm -f "$SERVE_LOG"

CUDA_VISIBLE_DEVICES="$GPUS" setsid "$VL" serve "$MODEL_DIR" \
  --host 127.0.0.1 --port "$PORT" --served-model-name "$SERVED_MODEL" \
  --no-enable-log-requests --tensor-parallel-size 2 --max-model-len 8192 \
  --gpu-memory-utilization 0.88 --attention-backend FLASH_ATTN \
  > "$SERVE_LOG" 2>&1 < /dev/null &

READY=0
for _ in $(seq 1 36); do
  sleep 10
  if [ "$(served_ok)" = "$SERVED_MODEL" ]; then
    READY=1
    break
  fi
  if ! pgrep -u "$(id -un)" -f "vllm serve .*--port ${PORT}( |$)" >/dev/null 2>&1; then
    echo "[$(date '+%F %T')] VLLM_EXITED_EARLY" >&2
    tail -n 40 "$SERVE_LOG" >&2
    exit 4
  fi
done

if [ "$READY" -ne 1 ]; then
  echo "[$(date '+%F %T')] VLLM_STARTUP_TIMEOUT_360S" >&2
  tail -n 40 "$SERVE_LOG" >&2
  exit 5
fi

echo "[$(date '+%F %T')] VLLM_READY port=$PORT gpus=$GPUS out=$OUT_DIR"
"$PY" -B "$ROOT/code/run_v045_heldout32.py" \
  --stats-mode public_route_b \
  --out "$OUT_DIR" \
  --base-url "http://127.0.0.1:${PORT}/v1" \
  --model "$SERVED_MODEL" \
  --n-profiles 32 \
  --reps 1 \
  --max-doc-tries 4 \
  --seed 20261201 \
  --concurrency 14 \
  --gpus "$GPUS"
RC=$?
echo "[$(date '+%F %T')] V045_ROUTEB32_EXIT_CODE=$RC"
if [ "$RC" -eq 0 ]; then
  "$PY" -B "$ROOT/code/audit_v045_heldout32.py" --dir "$OUT_DIR"
  RC=$?
  echo "[$(date '+%F %T')] V045_ROUTEB32_AUDIT_EXIT_CODE=$RC"
fi
exit "$RC"
