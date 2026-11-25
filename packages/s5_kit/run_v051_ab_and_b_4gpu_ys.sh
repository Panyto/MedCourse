#!/bin/bash
set -uo pipefail
umask 077

BASE=/home/weify/pyt
ROOT=$BASE/product/s5_r2
SERVED_MODEL="Qwen3-32B-AWQ"
MODEL_DIR="$BASE/models/Qwen3-32B-AWQ"
VL="$BASE/env/vllm032/bin/vllm"
PY="$BASE/env/bin/python"

OUT_AB="${1:-$ROOT/generated/v051_route_ab16_20261125}"
OUT_B="${2:-$ROOT/generated/v051_route_b16_20261125}"
FIXED_HOSP="$ROOT/generated/v050_hosp16_20261125/sampled_profiles.jsonl"
DEV_PROFILES="$ROOT/generated/v042_pilot16_20261124/sampled_profiles.jsonl"

PORT_A=8117
PORT_B=8118
LOG_A="$ROOT/logs/vllm_v051_route_ab_${PORT_A}.log"
LOG_B="$ROOT/logs/vllm_v051_route_b_${PORT_B}.log"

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

if [ ! -f "$FIXED_HOSP" ]; then
  echo "[$(date '+%F %T')] ERROR: missing fixed Route-A baseline profiles: $FIXED_HOSP" >&2
  exit 1
fi

for d in "$OUT_AB" "$OUT_B"; do
  if [ -e "$d/run_config.json" ] || [ -e "$d/scripts_and_schedules_pre_writer.jsonl" ] || [ -e "$d/v050_full_ledger.json" ]; then
    echo "[$(date '+%F %T')] ERROR: Output directory already has artifacts: $d" >&2
    exit 2
  fi
done

kill_port() {
  local pt="$1"
  for p in $(pgrep -u "$(id -un)" -f "vllm serve .*--port ${pt}( |$)" || true); do
    pkill -TERM -P "$p" 2>/dev/null || true
    kill -TERM "$p" 2>/dev/null || true
  done
  for _ in $(seq 1 15); do
    pgrep -u "$(id -un)" -f "vllm serve .*--port ${pt}( |$)" >/dev/null 2>&1 || break
    sleep 1
  done
  for p in $(pgrep -u "$(id -un)" -f "vllm serve .*--port ${pt}( |$)" || true); do
    pkill -KILL -P "$p" 2>/dev/null || true
    kill -KILL "$p" 2>/dev/null || true
  done
}

cleanup_all() {
  kill_port "$PORT_A"
  kill_port "$PORT_B"
  sleep 2
}

trap cleanup_all EXIT INT TERM

served_ok() {
  local pt="$1"
  "$PY" - <<PY 2>/dev/null
import json, os, urllib.request
req = urllib.request.Request(
    "http://127.0.0.1:${pt}/v1/models",
    headers={"Authorization": "Bearer " + os.environ.get("VLLM_API_KEY", "")},
)
try:
    print(",".join(m["id"] for m in json.load(urllib.request.urlopen(req, timeout=5))["data"]))
except Exception:
    pass
PY
}

echo "[$(date '+%F %T')] Running frozen v045 suite & v0.5.1-ab unit tests on ys..."
"$PY" -B "$ROOT/code/test_v041_contract_and_invariance.py" || exit 10
"$PY" -B "$ROOT/code/test_v05_core_fixes.py" || exit 11

IDLE_GPUS=$(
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
print(",".join(idle))
PY
) || {
  echo "[$(date '+%F %T')] ERROR: fewer than 2 idle GPUs in {4,5,6,7}" >&2
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader >&2
  exit 3
}

IFS=',' read -r -a GPU_ARR <<< "$IDLE_GPUS"
echo "[$(date '+%F %T')] ACQUIRED_IDLE_GPUS=${IDLE_GPUS} (count=${#GPU_ARR[@]}, strictly within {4,5,6,7})"

wait_vllm() {
  local pt="$1"
  local logf="$2"
  for _ in $(seq 1 42); do
    sleep 10
    if [ "$(served_ok "$pt")" = "$SERVED_MODEL" ]; then
      return 0
    fi
    if ! pgrep -u "$(id -un)" -f "vllm serve .*--port ${pt}( |$)" >/dev/null 2>&1; then
      echo "[$(date '+%F %T')] VLLM_EXITED_EARLY port=$pt" >&2
      tail -n 40 "$logf" >&2
      return 1
    fi
  done
  echo "[$(date '+%F %T')] VLLM_TIMEOUT port=$pt" >&2
  tail -n 40 "$logf" >&2
  return 2
}

if [ "${#GPU_ARR[@]}" -ge 4 ]; then
  GPUS_A="${GPU_ARR[0]},${GPU_ARR[1]}"
  GPUS_B="${GPU_ARR[2]},${GPU_ARR[3]}"
  echo "[$(date '+%F %T')] LAUNCHING_PARALLEL_4GPU_MODE route_ab=$GPUS_A(port=$PORT_A) route_b=$GPUS_B(port=$PORT_B)"
  rm -f "$LOG_A" "$LOG_B"

  CUDA_VISIBLE_DEVICES="$GPUS_A" setsid "$VL" serve "$MODEL_DIR" \
    --host 127.0.0.1 --port "$PORT_A" --served-model-name "$SERVED_MODEL" \
    --no-enable-log-requests --tensor-parallel-size 2 --max-model-len 8192 \
    --gpu-memory-utilization 0.88 --attention-backend FLASH_ATTN \
    > "$LOG_A" 2>&1 < /dev/null &

  CUDA_VISIBLE_DEVICES="$GPUS_B" setsid "$VL" serve "$MODEL_DIR" \
    --host 127.0.0.1 --port "$PORT_B" --served-model-name "$SERVED_MODEL" \
    --no-enable-log-requests --tensor-parallel-size 2 --max-model-len 8192 \
    --gpu-memory-utilization 0.88 --attention-backend FLASH_ATTN \
    > "$LOG_B" 2>&1 < /dev/null &

  wait_vllm "$PORT_A" "$LOG_A" || exit 4
  wait_vllm "$PORT_B" "$LOG_B" || exit 5
  echo "[$(date '+%F %T')] BOTH_VLLM_READY running route_ab & full route_b in parallel..."

  "$PY" -B "$ROOT/code/run_v050_heldout.py" \
    --stats-mode route_ab \
    --stats "$BASE/product/derived/m2_f27_v021/stats_v021.json" \
    --dev-profiles "$DEV_PROFILES" \
    --fixed-profiles "$FIXED_HOSP" \
    --out "$OUT_AB" \
    --base-url "http://127.0.0.1:${PORT_A}/v1" \
    --model "$SERVED_MODEL" \
    --n-profiles 16 --reps 1 --max-doc-tries 4 --seed 20261205 --concurrency 12 \
    --gpus "$GPUS_A" &
  PID_AB=$!

  "$PY" -B "$ROOT/code/run_v050_heldout.py" \
    --stats-mode route_b \
    --dev-profiles "" \
    --out "$OUT_B" \
    --base-url "http://127.0.0.1:${PORT_B}/v1" \
    --model "$SERVED_MODEL" \
    --n-profiles 16 --reps 1 --max-doc-tries 4 --seed 20261205 --concurrency 12 \
    --gpus "$GPUS_B" &
  PID_B=$!

  wait "$PID_AB"
  RC_AB=$?
  wait "$PID_B"
  RC_B=$?
  echo "[$(date '+%F %T')] RUN_EXIT_CODES RC_AB=$RC_AB RC_B=$RC_B"
  [ "$RC_AB" -eq 0 ] && "$PY" -B "$ROOT/code/audit_v050_heldout.py" --dir "$OUT_AB"
  [ "$RC_B" -eq 0 ] && "$PY" -B "$ROOT/code/audit_v050_heldout.py" --dir "$OUT_B"
  [ "$RC_AB" -eq 0 ] && [ "$RC_B" -eq 0 ] || exit 6
else
  GPUS_A="${GPU_ARR[0]},${GPU_ARR[1]}"
  echo "[$(date '+%F %T')] FALLBACK_2GPU_SEQUENTIAL_MODE GPUS=$GPUS_A(port=$PORT_A)"
  rm -f "$LOG_A"
  CUDA_VISIBLE_DEVICES="$GPUS_A" setsid "$VL" serve "$MODEL_DIR" \
    --host 127.0.0.1 --port "$PORT_A" --served-model-name "$SERVED_MODEL" \
    --no-enable-log-requests --tensor-parallel-size 2 --max-model-len 8192 \
    --gpu-memory-utilization 0.88 --attention-backend FLASH_ATTN \
    > "$LOG_A" 2>&1 < /dev/null &
  wait_vllm "$PORT_A" "$LOG_A" || exit 4

  "$PY" -B "$ROOT/code/run_v050_heldout.py" \
    --stats-mode route_ab \
    --stats "$BASE/product/derived/m2_f27_v021/stats_v021.json" \
    --dev-profiles "$DEV_PROFILES" \
    --fixed-profiles "$FIXED_HOSP" \
    --out "$OUT_AB" \
    --base-url "http://127.0.0.1:${PORT_A}/v1" \
    --model "$SERVED_MODEL" \
    --n-profiles 16 --reps 1 --max-doc-tries 4 --seed 20261205 --concurrency 12 \
    --gpus "$GPUS_A" || exit 6
  "$PY" -B "$ROOT/code/audit_v050_heldout.py" --dir "$OUT_AB"

  "$PY" -B "$ROOT/code/run_v050_heldout.py" \
    --stats-mode route_b \
    --dev-profiles "" \
    --out "$OUT_B" \
    --base-url "http://127.0.0.1:${PORT_A}/v1" \
    --model "$SERVED_MODEL" \
    --n-profiles 16 --reps 1 --max-doc-tries 4 --seed 20261205 --concurrency 12 \
    --gpus "$GPUS_A" || exit 7
  "$PY" -B "$ROOT/code/audit_v050_heldout.py" --dir "$OUT_B"
fi

echo "[$(date '+%F %T')] V051_AB_AND_B_COMPLETE"
