#!/usr/bin/env bash
# Run every Kani proof harness in zeolite, ONE AT A TIME, under the
# memory-cap + timeout protocol (see the 2026-11-26 OOM post-mortem in
# docs/status; an unbounded CBMC run OOM-killed a 30 GB host -- never bare
# `cargo kani`).
#
# Each harness gets: 8 GB address-space cap (ulimit -v), 10-min wall clock
# (timeout). A harness that hits either cap is TOO BIG: tighten its
# #[kani::unwind] or concretize the dominating dimension; record the decision
# (see the network_metadata_chain_invariants note in src/workload.rs).
#
# Usage: scripts/run-kani.sh [harness ...]   (no args = all, discovered by grep)

set -u
cd "$(dirname "$0")/.."

CAP_KB=8000000   # 8 GB address space
LIMIT_S=600      # 10 minutes

# Per-harness logs. Overridable so CI can keep them inside the workspace
# (GH runners have no /tmp/opencode).
LOG_DIR="${KANI_LOG_DIR:-/tmp/opencode}"
mkdir -p "$LOG_DIR"

if [ $# -gt 0 ]; then
    harnesses=("$@")
else
    mapfile -t harnesses < <(grep -rn '^\s*#\[kani::proof\]' --include='*.rs' src -A3 \
        | grep -oP '(?<=fn )\w+' | sort -u)
    if [ "${#harnesses[@]}" -eq 0 ]; then
        echo "no harnesses found" >&2; exit 1
    fi
fi

pass=0; fail=0
for h in "${harnesses[@]}"; do
    printf '=== %-55s ' "$h"
    start=$(date +%s)
    if bash -c "ulimit -v $CAP_KB; timeout $LIMIT_S cargo kani --harness $h" \
        > "$LOG_DIR/kani-$h.log" 2>&1; then
        rc=0
    else
        rc=$?
    fi
    end=$(date +%s)
    if [ "$rc" -eq 0 ]; then
        printf 'PASS (%ds)\n' "$((end - start))"
        pass=$((pass + 1))
    else
        printf 'FAIL rc=%s (%ds) -- log: %s/kani-%s.log\n' "$rc" "$((end - start))" "$LOG_DIR" "$h"
        fail=$((fail + 1))
    fi
done

echo "----------------------------------------"
echo "kani: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
