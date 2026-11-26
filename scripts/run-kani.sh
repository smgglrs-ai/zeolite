#!/usr/bin/env bash
# Run every Kani proof harness in zeolite, ONE AT A TIME, under the
# memory-cap + timeout protocol (see docs/status in tempura; an unbounded
# CBMC run OOM-killed a 30 GB host on 2026-11-26 -- never bare `cargo kani`).
#
# Each harness gets: 8 GB address-space cap (ulimit -v), 10-min wall clock
# (timeout). A harness that hits either cap is TOO BIG: tighten its
# #[kani::unwind] or concretize the dominating dimension; record the decision.
#
# Usage: scripts/run-kani.sh [harness ...]   (no args = all, discovered by grep)

set -u
cd "$(dirname "$0")/.."

CAP_KB=8000000   # 8 GB address space
LIMIT_S=600      # 10 minutes

if [ $# -gt 0 ]; then
    harnesses=("$@")
else
    mapfile -t harnesses < <(grep -rhoP '(?<=fn )\w+(?=\(\) \{)' \
        --include='*.rs' src | sort -u > /dev/null; \
        grep -rn '#\[kani::proof\]' --include='*.rs' src -A3 | \
        grep -oP '(?<=fn )\w+' | sort -u)
    if [ "${#harnesses[@]}" -eq 0 ]; then
        echo "no harnesses found" >&2; exit 1
    fi
fi

pass=0; fail=0
for h in "${harnesses[@]}"; do
    printf '=== %-55s ' "$h"
    start=$(date +%s)
    if bash -c "ulimit -v $CAP_KB; timeout $LIMIT_S cargo kani --harness $h" \
        > "/tmp/opencode/kani-$h.log" 2>&1; then
        end=$(date +%s)
        printf 'PASS (%ds)\n' "$((end - start))"
        pass=$((pass + 1))
    else
        end=$(date +%s)
        rc=$?
        printf 'FAIL rc=%s (%ds) -- log: /tmp/opencode/kani-%s.log\n' "$rc" "$((end - start))" "$h"
        fail=$((fail + 1))
    fi
done

echo "----------------------------------------"
echo "kani: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
