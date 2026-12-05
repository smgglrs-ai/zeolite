#!/bin/bash
# scripts/build-sem.sh <command...> — run a build/test command under the
# HOST BUILD SEMAPHORE.
#
# The 2026-12-01 OOM: three parallel agent sessions each ran their own
# cargo build/test cycle on the 30 GB host (with the desktop session
# resident) and the box was OOM-killed. Parallel AGENTS are fine; parallel
# BUILDS are not. Every cargo/rustc invocation from any agent session MUST
# go through this script.
#
# MAX concurrent build slots (default 1 — the 2026-12-02 double-OOM: one
# desktop resident; override with BUILD_SEM_MAX).
MAX=${BUILD_SEM_MAX:-1}
SEM_DIR=${BUILD_SEM_DIR:-/tmp/opencode/build-sem}
mkdir -p "$SEM_DIR"

# (appended by the 14-GB-test post-mortem) — the semaphore caps
# CONCURRENCY, not memory: a runaway test (the lit census scan) hit
# 14 GB RSS and OOM-killed the host. ulimit -v is the per-process
# hard cap: a runaway now dies with ENOMEM inside its own process,
# failing the test loudly, instead of taking the box down.
# 6 GB virtual — the honest peak is ~1 GB (cargo+rustc); runaways die here.
# (ds31: moved BEFORE the exec calls — the 2026-12-05 reboot audit found
# both execs preceded these lines, so the ulimit and the jobs cap were
# DEAD CODE on master; they never ran. SOFT-only (-Sv): a hard cap would
# block the sanctioned heavy children (the gate test's heavy-run walks
# raise to 18 GB) — runaways still die at the inherited soft limit.)
ulimit -Sv 6291456 2>/dev/null || true

# THE PARALLEL-RUSTC FIX (the user-killed-two-rustc incident): the
# semaphore gates the CARGO PROCESS, but cargo fans out into parallel
# rustc children (default -j = every core, x 65 test targets — GBs of
# concurrent compilation). One rustc at a time, host-wide.
export CARGO_BUILD_JOBS=1
export CARGO_TERM_COLOR=never

# try to grab a free slot without waiting
for i in $(seq 0 $((MAX - 1))); do
    if flock -n 9 9>"$SEM_DIR/slot$i"; then
        exec "$@"
    fi
done

# all slots busy: block on one (the lock is held until the command exits)
i=$((RANDOM % MAX))
flock 9 9>"$SEM_DIR/slot$i"
exec "$@"
