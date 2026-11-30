#!/bin/bash
# vpux-perf.sh — the compile-TIME comparison runner (docs/vpux-translation.md §6).
#
# "Same perf" = (i) byte-identical blobs => identical device perf by
# construction; (ii) compile time NOT SLOWER than the C++ compiler
# (ratio <= 1.2, one-sided — faster than the reference is a PASS with
# the ratio recorded: the requirement guards against regression, not
# against improvement). This script measures (ii): it runs the perf
# protocol (same machine, warm page cache, N runs, MEDIAN) against two
# producers and prints the ratio table.
#
# usage:
#   scripts/vpux-perf.sh baseline <runs>   # re-measure the C++ oracle baseline
#   scripts/vpux-perf.sh compare <ours-manifest.json> <baseline-manifest.json>
#
# The OURS side is not wired yet (the Rust compiler does not exist); when
# wave 8 lands, `zeolite vpux-golden` gains a --engine rust mode and the
# same protocol runs against it.
set -euo pipefail
HERE=$(dirname "$0")

case "${1:-}" in
    baseline)
        exec "$HERE/vpux-golden.sh" --runs "${2:-5}"
        ;;
    compare)
        [ $# -eq 3 ] || { echo "usage: $0 compare <ours.json> <baseline.json>"; exit 2; }
        python3 - "$2" "$3" <<'EOF'
import json, sys
ours = {r["name"]: r for r in json.load(open(sys.argv[1]))}
base = {r["name"]: r for r in json.load(open(sys.argv[2]))}
print(f"{'model':20} {'ours(s)':>9} {'baseline(s)':>12} {'ratio':>7}  gate(<=1.2)")
fail = False
for name, b in base.items():
    o = ours.get(name)
    if not o or o.get("status") != "OK" or b.get("status") != "OK":
        print(f"{name:20} {'-':>9} {'-':>12} {'-':>7}  MISSING")
        fail = True
        continue
    ratio = o["compile_seconds_median"] / b["compile_seconds_median"]
    ok = ratio <= 1.2  # one-sided: not slower (see the header note)
    fail |= not ok
    print(f"{name:20} {o['compile_seconds_median']:9.3f} {b['compile_seconds_median']:12.3f} "
          f"{ratio:7.3f}  {'PASS' if ok else 'FAIL'}")
sys.exit(1 if fail else 0)
EOF
        ;;
    *)
        echo "usage: $0 baseline <runs> | compare <ours.json> <baseline.json>"; exit 2 ;;
esac
