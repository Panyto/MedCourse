#!/bin/bash
set -uo pipefail
umask 077

BASE=/home/weify/pyt
ROOT=$BASE/product/s5_r2
PY="$BASE/env/bin/python"
TARGET_SH="$ROOT/code/run_v045_heldout32_ys.sh"
OUT_DIR="${1:-$ROOT/generated/v045_heldout32_20261124}"
POLL_INTERVAL=90
MAX_POLLS=480

count_idle_safe_gpus() {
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
print(",".join(idle))
PY
}

echo "[$(date '+%F %T')] QUEUE_WATCHER_STARTED target=$TARGET_SH out=$OUT_DIR poll=${POLL_INTERVAL}s max_polls=$MAX_POLLS"

for i in $(seq 1 "$MAX_POLLS"); do
  IDLE1=$(count_idle_safe_gpus || true)
  N1=0
  if [ -n "$IDLE1" ]; then
    N1=$(echo "$IDLE1" | awk -F',' '{print NF}')
  fi
  if [ "$N1" -ge 2 ]; then
    echo "[$(date '+%F %T')] IDLE_DETECTED_1 idle={$IDLE1}, re-checking in 30s..."
    sleep 30
    IDLE2=$(count_idle_safe_gpus || true)
    N2=0
    if [ -n "$IDLE2" ]; then
      N2=$(echo "$IDLE2" | awk -F',' '{print NF}')
    fi
    if [ "$N2" -ge 2 ]; then
      echo "[$(date '+%F %T')] IDLE_CONFIRMED idle={$IDLE2}, launching $TARGET_SH $OUT_DIR"
      exec "$TARGET_SH" "$OUT_DIR"
    fi
    echo "[$(date '+%F %T')] RECHECK_BUSY_AGAIN idle2={$IDLE2}, continuing queue wait."
  else
    if [ $((i % 10)) -eq 1 ]; then
      echo "[$(date '+%F %T')] QUEUE_WAIT poll=$i/$MAX_POLLS idle_safe={$IDLE1}"
    fi
  fi
  sleep "$POLL_INTERVAL"
done

echo "[$(date '+%F %T')] QUEUE_TIMEOUT_AFTER_12H" >&2
exit 11
