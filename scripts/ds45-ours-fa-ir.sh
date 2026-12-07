#!/bin/bash
# scripts/ds45-ours-fa-ir.sh — MILE-45: our FA-entry dump + the full backend
# IR after tail member 41 (the layer-0 broadcast_rhs exec inspection).
set -euo pipefail
STEM=${1:-ds45-ours-fa-ir}
HERE=$(cd "$(dirname "$0")" && pwd)
export ZEOLITE_DSIE_BACKEND_IR_BT=41
export ZEOLITE_DSIE_BACKEND_IR="$HOME/.cache/zeolite/refdump/ds-ie/$STEM-bt41.ir"
exec bash "$HERE/ds36-ours-fa-entry.sh" "$STEM"
