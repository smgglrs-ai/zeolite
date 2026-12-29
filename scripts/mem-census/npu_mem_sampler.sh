#!/bin/bash
# zeolite#2 census sampler: poll every NPU memory-accounting surface while a
# workload holds NPU buffers. One CSV row + one fdinfo snapshot per tick.
# usage: npu_mem_sampler.sh <pid> <outdir> [interval_ms] [max_ticks]
set -u
PID=$1; OUT=$2; INT=${3:-500}; MAX=${4:-7200}
mkdir -p "$OUT"
SYSFS=/sys/class/accel/accel0/device
CSV="$OUT/samples.csv"; FDLOG="$OUT/fdinfo.log"
echo "ts,npu_mem_bytes,npu_busy_us,npu_freq_mhz,rss_kb,hwm_kb,fd_total_mem,fd_shared_mem,fd_extra_keys" > "$CSV"
n=0
while kill -0 "$PID" 2>/dev/null && [ "$n" -lt "$MAX" ]; do
  ts=$(date +%s.%N)
  mem=$(cat "$SYSFS/npu_memory_utilization" 2>/dev/null)
  busy=$(cat "$SYSFS/npu_busy_time_us" 2>/dev/null)
  freq=$(cat "$SYSFS/npu_current_frequency_mhz" 2>/dev/null)
  rss=$(awk '/^VmRSS/{print $2}' "/proc/$PID/status" 2>/dev/null)
  hwm=$(awk '/^VmHWM/{print $2}' "/proc/$PID/status" 2>/dev/null)
  total=""; shared=""; extra=""
  for fdpath in /proc/"$PID"/fd/*; do
    fd=${fdpath##*/}
    tgt=$(readlink "$fdpath" 2>/dev/null)
    case "$tgt" in *accel*) ;; *) continue ;; esac
    info=$(cat "/proc/$PID/fdinfo/$fd" 2>/dev/null)
    total=$(echo "$info" | awk -F':\t' '$1=="drm-total-memory"{print $2}')
    shared=$(echo "$info" | awk -F':\t' '$1=="drm-shared-memory"{print $2}')
    extra=$(echo "$info" | grep '^drm-' | awk -F'[:\t]' '{print $2}' | grep -v 'total-memory\|shared-memory\|client-id\|driver\|pdev' | paste -sd, -)
    echo "[$ts fd=$fd]" "$info" >> "$FDLOG"
  done
  echo "$ts,$mem,$busy,$freq,$rss,$hwm,$total,$shared,$extra" >> "$CSV"
  n=$((n+1))
  sleep "$(awk "BEGIN{print $INT/1000}")"
done
echo "sampler: $n ticks, target pid gone or max reached" >&2
