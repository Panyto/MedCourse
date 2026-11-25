#!/bin/bash
set -uo pipefail
umask 077

BASE=/home/weify/pyt
ROOT=$BASE/product/s5_r2
SERVED_MODEL="Qwen3-32B-AWQ"
MODEL_DIR="$BASE/models/Qwen3-32B-AWQ"
VL="$BASE/env/vllm032/bin/vllm"
PY="$BASE/env/bin/python"

OUT_A="${1:-$ROOT/generated/v060_route_a16_20261125}"
OUT_B="${2:-$ROOT/generated/v060_route_b16_20261125}"
OUT_AB="${3:-$ROOT/generated/v060_route_ab16_20261125}"
DEV_PROFILES="$ROOT/generated/v042_pilot16_20261124/sampled_profiles.jsonl"
STATS_JSON="$BASE/product/derived/m2_f27_v021/stats_v021.json"
ARCH_DIR="$BASE/product/derived/m2_f27_v060"
ARCH_JSON="$ARCH_DIR/stats_archetypes_v060.json"

PORT_A=8117
PORT_B=8118
LOG_A="$ROOT/logs/vllm_v060_port_${PORT_A}.log"
LOG_B="$ROOT/logs/vllm_v060_port_${PORT_B}.log"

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

for d in "$OUT_A" "$OUT_B" "$OUT_AB"; do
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

echo "[$(date '+%F %T')] Running frozen v045 suite & v0.6.0 unit tests on ys..."
"$PY" -B "$ROOT/code/test_v041_contract_and_invariance.py" || exit 10
"$PY" -B "$ROOT/code/test_v05_core_fixes.py" || exit 11

mkdir -p "$ARCH_DIR"
if [ ! -f "$ARCH_JSON" ]; then
  echo "[$(date '+%F %T')] Building fold 2-7 k>=11 joint clinical archetypes -> $ARCH_JSON"
  DEID_CSV="$BASE/data/deid_run9_fold2.jsonl,$BASE/data/deid_run9_fold3.jsonl,$BASE/data/deid_run9_fold4.jsonl,$BASE/data/deid_run9_fold5.jsonl,$BASE/data/deid_run9_fold6.jsonl,$BASE/data/deid_run9_fold7.jsonl"
  DXMAP_CSV="$BASE/product/s1s2_r1/work/dx_map_fold2.csv,$BASE/product/s1s2_r1/work/dx_map_fold3.csv,$BASE/product/s1s2_r1/work/dx_map_fold4.csv,$BASE/product/s1s2_r1/work/dx_map_fold5.csv,$BASE/product/s1s2_r1/work/dx_map_fold6.csv,$BASE/product/s1s2_r1/work/dx_map_fold7.csv"
  "$PY" -B "$ROOT/code/build_f27_archetypes.py" \
    --deid-paths "$DEID_CSV" \
    --dx-map-paths "$DXMAP_CSV" \
    --base-stats "$STATS_JSON" \
    --out "$ARCH_JSON" \
    --k 11 || exit 12
fi

IDLE_GPUS=$(
  "$PY" - <<'PY'
import subprocess
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
    text=True,
)
idle = []
for ln in out.strip().splitlines():
    idx_s, mem_s, util_s = [x.strip() for x in ln.split(",", 2)]
    idx, mem, util = int(idx_s), int(mem_s), int(util_s)
    if idx in (4, 5, 6, 7) and mem < 500 and util <= 5:
        idle.append(idx)
if len(idle) < 2:
    raise SystemExit(1)
if len(idle) >= 4:
    print("4,5,6,7")
elif 6 in idle and 7 in idle:
    print("6,7")
elif 4 in idle and 5 in idle:
    print("4,5")
else:
    print(f"{idle[0]},{idle[1]}")
PY
) || {
  echo "[$(date '+%F %T')] ERROR: fewer than 2 idle GPUs in {4,5,6,7}" >&2
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu,memory.total --format=csv,noheader >&2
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
  echo "[$(date '+%F %T')] LAUNCHING_4GPU_PARALLEL_MODE portA=$PORT_A($GPUS_A) portB=$PORT_B($GPUS_B)"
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
  echo "[$(date '+%F %T')] BOTH_VLLM_READY starting route_a_only(8117) and route_b(8118)..."

  "$PY" -B "$ROOT/code/run_v050_heldout.py" \
    --stats-mode route_a_only \
    --stats "$STATS_JSON" \
    --archetypes "$ARCH_JSON" \
    --dev-profiles "$DEV_PROFILES" \
    --out "$OUT_A" \
    --base-url "http://127.0.0.1:${PORT_A}/v1" \
    --model "$SERVED_MODEL" \
    --n-profiles 16 --reps 1 --max-script-tries 6 --max-doc-tries 4 --seed 20261205 --concurrency 12 \
    --gpus "$GPUS_A" &
  PID_A=$!

  "$PY" -B "$ROOT/code/run_v050_heldout.py" \
    --stats-mode route_b \
    --dev-profiles "" \
    --out "$OUT_B" \
    --base-url "http://127.0.0.1:${PORT_B}/v1" \
    --model "$SERVED_MODEL" \
    --n-profiles 16 --reps 1 --max-script-tries 6 --max-doc-tries 4 --seed 20261205 --concurrency 12 \
    --gpus "$GPUS_B" &
  PID_B=$!

  wait "$PID_A"
  RC_A=$?
  RC_AB=1
  if [ "$RC_A" -eq 0 ]; then
    "$PY" -B "$ROOT/code/audit_v050_heldout.py" --dir "$OUT_A"
    "$PY" -B "$ROOT/code/run_v050_heldout.py" \
      --stats-mode route_ab \
      --stats "$STATS_JSON" \
      --dev-profiles "$DEV_PROFILES" \
      --fixed-profiles "$OUT_A/sampled_profiles.jsonl" \
      --out "$OUT_AB" \
      --base-url "http://127.0.0.1:${PORT_A}/v1" \
      --model "$SERVED_MODEL" \
      --n-profiles 16 --reps 1 --max-script-tries 6 --max-doc-tries 4 --seed 20261205 --concurrency 12 \
      --gpus "$GPUS_A"
    RC_AB=$?
    if [ "$RC_AB" -eq 0 ]; then
      "$PY" -B "$ROOT/code/audit_v050_heldout.py" --dir "$OUT_AB"
    fi
  fi

  wait "$PID_B"
  RC_B=$?
  if [ "$RC_B" -eq 0 ]; then
    "$PY" -B "$ROOT/code/audit_v050_heldout.py" --dir "$OUT_B"
  fi
  echo "[$(date '+%F %T')] RUN_EXIT_CODES RC_A=$RC_A RC_AB=$RC_AB RC_B=$RC_B"
  [ "$RC_A" -eq 0 ] && [ "$RC_AB" -eq 0 ] && [ "$RC_B" -eq 0 ] || exit 6
else
  GPUS_A="${GPU_ARR[0]},${GPU_ARR[1]}"
  echo "[$(date '+%F %T')] LAUNCHING_2GPU_SEQUENTIAL_MODE GPUS=$GPUS_A(port=$PORT_A)"
  rm -f "$LOG_A"
  CUDA_VISIBLE_DEVICES="$GPUS_A" setsid "$VL" serve "$MODEL_DIR" \
    --host 127.0.0.1 --port "$PORT_A" --served-model-name "$SERVED_MODEL" \
    --no-enable-log-requests --tensor-parallel-size 2 --max-model-len 8192 \
    --gpu-memory-utilization 0.88 --attention-backend FLASH_ATTN \
    > "$LOG_A" 2>&1 < /dev/null &
  wait_vllm "$PORT_A" "$LOG_A" || exit 4

  "$PY" -B "$ROOT/code/run_v050_heldout.py" \
    --stats-mode route_a_only \
    --stats "$STATS_JSON" \
    --archetypes "$ARCH_JSON" \
    --dev-profiles "$DEV_PROFILES" \
    --out "$OUT_A" \
    --base-url "http://127.0.0.1:${PORT_A}/v1" \
    --model "$SERVED_MODEL" \
    --n-profiles 16 --reps 1 --max-script-tries 6 --max-doc-tries 4 --seed 20261205 --concurrency 12 \
    --gpus "$GPUS_A" || exit 6
  "$PY" -B "$ROOT/code/audit_v050_heldout.py" --dir "$OUT_A" || exit 6

  "$PY" -B "$ROOT/code/run_v050_heldout.py" \
    --stats-mode route_ab \
    --stats "$STATS_JSON" \
    --dev-profiles "$DEV_PROFILES" \
    --fixed-profiles "$OUT_A/sampled_profiles.jsonl" \
    --out "$OUT_AB" \
    --base-url "http://127.0.0.1:${PORT_A}/v1" \
    --model "$SERVED_MODEL" \
    --n-profiles 16 --reps 1 --max-script-tries 6 --max-doc-tries 4 --seed 20261205 --concurrency 12 \
    --gpus "$GPUS_A" || exit 7
  "$PY" -B "$ROOT/code/audit_v050_heldout.py" --dir "$OUT_AB" || exit 7

  "$PY" -B "$ROOT/code/run_v050_heldout.py" \
    --stats-mode route_b \
    --dev-profiles "" \
    --out "$OUT_B" \
    --base-url "http://127.0.0.1:${PORT_A}/v1" \
    --model "$SERVED_MODEL" \
    --n-profiles 16 --reps 1 --max-script-tries 6 --max-doc-tries 4 --seed 20261205 --concurrency 12 \
    --gpus "$GPUS_A" || exit 8
  "$PY" -B "$ROOT/code/audit_v050_heldout.py" --dir "$OUT_B" || exit 8
fi

echo "[$(date '+%F %T')] V060_ALL3ROUTES_COMPLETE"
