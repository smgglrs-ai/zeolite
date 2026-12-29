#!/bin/bash
# zeolite#2 zes-mem round: the census-replay gate — the recorded census
# workload (Qwen2.5-1.5B f16-ov blob through `zeolite exec-graph`, the
# 2a96f4e run) replayed under the sampler AND the new zes memory tables
# live: npu_mem_sampler.sh polls the kernel surfaces (the census's own
# columns) while zes_mem_probe.py cross-checks the driver's new tables
# against those same kernel sources, per tick. The comparison against the
# recorded census numbers is the gate; this script only produces the run.
# usage: replay_zes_mem.sh [blob] [outdir]
set -u
BLOB=${1:-/home/fdupont/.cache/zeolite/qwen25-1.5b-fp16/genai/qwen-f16-genai.blob}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
OUT=${2:-/tmp/opencode/zeolite-mem-census/replay}
ZEOLITE=${ZEOLITE:-$REPO/target/release/zeolite}
mkdir -p "$OUT"

"$ZEOLITE" exec-graph "$BLOB" - "$OUT/qwen-out" > "$OUT/exec-graph.stdout" 2>&1 &
WPID=$!
echo "$WPID" > "$OUT/workload.pid"

"$REPO/scripts/mem-census/npu_mem_sampler.sh" "$WPID" "$OUT" 500 40 > "$OUT/sampler.log" 2>&1 &
SPID=$!

# the probe loop: live zes-vs-kernel cross-checks while the workload holds
# NPU buffers (runs until the workload exits)
(
  while kill -0 "$WPID" 2>/dev/null; do
    echo "=== probe tick $(date +%s.%N)"
    python3 "$REPO/scripts/mem-census/zes_mem_probe.py" "$WPID"
    echo "rc=$?"
    sleep 1
  done
  # one final probe after exit (teardown view)
  echo "=== probe final $(date +%s.%N)"
  python3 "$REPO/scripts/mem-census/zes_mem_probe.py"
  echo "rc=$?"
) > "$OUT/probe.log" 2>&1 &
LOOP=$!

wait "$WPID"
WRC=$?
wait "$SPID" 2>/dev/null
wait "$LOOP" 2>/dev/null
echo "replay: workload rc=$WRC"
exit "$WRC"
