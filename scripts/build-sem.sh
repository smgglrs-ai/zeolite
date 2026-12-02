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
