#!/bin/bash
# scripts/heavy-run.sh <mem-max> <command...> — the cgroup-bounded heavy runner.
#
# The reboot post-mortem (2026-12-05): ulimit -v caps VIRTUAL memory, but
# the DeepSeek emission (14.6 GB RSS under an 18-GB cap) + the box
# baseline exceeded RAM — the 32-GB swapfile turned the OOM-kill into a
# FREEZE (deep NVMe thrash, machine unresponsive, user rebooted). A
# cgroup MemoryMax makes the KERNEL stop the PROCESS at its budget —
# the process dies loudly, the box lives.
#
# Every zeolite walk / emission / diff invocation beyond ~8 GB runs
# through this: scripts/heavy-run.sh 16G zeolite vpux-dsie ...
HEAVY_RUN_MAX=${1:-16G}; shift
exec systemd-run --user --scope -q -p MemoryMax="$HEAVY_RUN_MAX" \
    -p MemorySwapMax=4G "$@"
