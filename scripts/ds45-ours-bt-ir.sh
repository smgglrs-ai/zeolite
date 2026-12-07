#!/bin/bash
# scripts/ds45-ours-bt-ir.sh — dump the backend IR after tail member <i>
# (the tail-order bisect: where do the present.* net-result chains flip?).
set -euo pipefail
BT=${1:?member index}
STEM=${2:-ds45-bt$BT}
HERE=$(cd "$(dirname "$0")" && pwd)
export ZEOLITE_DSIE_BACKEND_IR_BT="$BT"
export ZEOLITE_DSIE_BACKEND_IR="$HOME/.cache/zeolite/refdump/ds-ie/$STEM-bt$BT.ir"
exec bash "$HERE/ds36-ours-fa-entry.sh" "$STEM"
