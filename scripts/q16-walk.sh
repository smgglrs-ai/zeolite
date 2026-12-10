#!/usr/bin/env bash
# q16-walk.sh [stem] — the ROUND-16 batched instrument walk: one qwen
# full-chain walk carrying EVERY round-16 observable at once (the
# operator process-cost rule: no observable lives in a capture until
# THIS walk; downstream analysis mines this walk's artifacts, never
# re-walks):
#   * the blob (ZEOLITE_DSIE_BLOB — the vpux-diff input);
#   * ZEOLITE_DEBUG_DHWORDER (the layer-0 band order after every DHW
#     member — the old member-44 flip pin; the in-VF member must NOT
#     flip the band now, and the strategy member (slot after
#     ConvolutionSplitOverInputChannel) composes the golden layout);
#   * ZEOLITE_DEBUG_BANDORDER (the FA milestones — the part execs must
#     enter FeasibleAllocation ASC now, the r15 mirror resolved);
#   * ZEOLITE_DSIE_SHAVE_DUMP + DHW_EXIT_DUMP (the two boundary dumps —
#     the [slices DESC][convs ASC] pin vs q15c/q15b and q3-dhw-exit).
#
# usage: scripts/q16-walk.sh qwen-ours-r16a
set -euo pipefail

STEM=${1:-qwen-ours-r16a}
HERE=$(cd "$(dirname "$0")" && pwd)
export ZEOLITE_DEBUG_DHWORDER=1
export ZEOLITE_DEBUG_BANDORDER=1
OUT=$HOME/.cache/zeolite/refdump/qwen
export ZEOLITE_DSIE_SHAVE_DUMP="$OUT/q16a-shaveexit.txt"
export ZEOLITE_DSIE_DHW_EXIT_DUMP="$OUT/q16b-dhwexit.txt"
bash "$HERE/qg-walk.sh" "$STEM"
