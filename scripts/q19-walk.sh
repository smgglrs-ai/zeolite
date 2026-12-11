#!/usr/bin/env bash
# q19-walk.sh [stem] — the ROUND-19 batched instrument walk (one qwen
# full-chain walk carrying EVERY round-19 observable at once — the
# process-cost rule; downstream analysis mines this walk's artifacts):
#   * the blob (ZEOLITE_DSIE_BLOB — the vpux-diff input);
#   * ZEOLITE_DEBUG_DPUREC (the [11]/[12] record->task mapping: one
#     line per DPU invariant/variant emission — index, op loc, shapes,
#     operand types, the divergent wmode/te_dim0/weight_start fields);
#   * ZEOLITE_DEBUG_DMAREC (the [151] fetch-rela addend windows + the
#     [13]/[14] one/two-word DMA tails — per-descriptor src/dst);
#   * ZEOLITE_DEBUG_CMX (the DeclareBuffer census — the [12] staging-
#     address attribution surface).
#
# usage: scripts/q19-walk.sh qwen-ours-r19
set -euo pipefail

STEM=${1:-qwen-ours-r19}
HERE=$(cd "$(dirname "$0")" && pwd)
export ZEOLITE_DEBUG_DPUREC=1
export ZEOLITE_DEBUG_DMAREC=1
export ZEOLITE_DEBUG_CMX=1
bash "$HERE/qg-walk.sh" "$STEM"
