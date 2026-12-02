#!/bin/bash
# scripts/mem-gate.sh <command...> — the UNIVERSAL memory gate.
#
# The 2026-12-02 double-OOM post-mortem: the build semaphore serialized
# cargo but NOTHING else — the 7 GB reference-compiler invocations, the
# 692 MB IR-dump parses, and the census scans all ran ungated, on a host
# whose swap has been exhausted for days. Prompt-level advisories are
# not enforcement. This script IS enforcement:
#
#   1. HARD memory preflight: ≥ MIN_GB available (default 10) or WAIT.
#   2. HOST-WIDE EXCLUSIVE LOCK: exactly ONE mem-gated process at a
#      time, across ALL agent sessions (build-sem's cargo slots are a
#      separate, subordinate pool).
#   3. Re-check after acquiring the lock (the wait itself may have been
#      for another gated process that just released memory).
#
# EVERY invocation of: the reference/staged/developer compiler
# (vpux-refdump.sh, vpux-golden.sh, ds-canonical-dump.sh, the .so
# builds), the big IR-dump parsers (python over the 692 MB files), and
# any single process expected to exceed ~2 GB MUST go through this.
MIN_GB=${MEM_GATE_MIN_GB:-10}
LOCK=${MEM_GATE_LOCK:-/tmp/opencode/mem-gate.lock}
mkdir -p "$(dirname "$LOCK")"

avail_gb() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }

# acquire the host-wide exclusive slot (blocking)
exec 8>"$LOCK"
flock 8

# THE FIFTH-INCIDENT FIX: mem-gate and build-sem were SEPARATE pools —
# a 7-GB gated process could run beside a 6-GB cargo build (13 GB on a
# 13-GB-available, swap-full box = the OOM). UNIFIED: a mem-gated
# process also holds build-sem's slot, so heavy processes and builds
# NEVER overlap.
SEM_DIR=${BUILD_SEM_DIR:-/tmp/opencode/build-sem}
mkdir -p "$SEM_DIR"
exec 9>"$SEM_DIR/slot0"
flock 9

# preflight + wait loop
while [ "$(avail_gb)" -lt "$MIN_GB" ]; do
    echo "mem-gate: ${MIN_GB}GB required, $(avail_gb)GB available — waiting" >&2
    sleep 60
done

# re-check once after a short settle (transients from the previous
# gated process releasing)
sleep 5
while [ "$(avail_gb)" -lt "$MIN_GB" ]; do
    echo "mem-gate: re-check failed — waiting" >&2
    sleep 60
done

exec "$@"

# (appended by the freeze post-mortem) — the fourth incident: mem-gate
# had a preflight but NO per-process cap; a gated parse grew unboundedly
# and, with swap exhausted for days, the box THRASHED instead of the OOM
# killer firing (freeze, not kill). ulimit -v 16 GB = the documented
# legitimate ceiling (the DeepSeek compile: 7.09 GB RSS under
# ulimit -v 16000000); anything needing more dies with ENOMEM.
ulimit -v 16777216 2>/dev/null || true
