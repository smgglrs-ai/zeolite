#!/bin/bash
# scripts/ds46-evening-runbook.sh — MILE-46 evening sequence (run when the
# box frees up): the memory measurement walk (the profile table + the
# peak before/after the levers) + the barrier-order investigation dumps.
# Heavy: ~19 GB-class walks + the reference compile (~7 GB) — SEQUENTIAL.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$HOME/.cache/zeolite/refdump/ds-ie

echo "=== (1) THE MEMORY MEASUREMENT WALK (the levers' before/after) ==="
# the profile: per-member VmRSS on every leg + the post-import print +
# the streamed emission. Compare vs the mile-45 baseline peak ~19.2 GB
# (the ds46-sc2 walk's 18601 MB) and the reference's 7.09 GB.
DS45_HEAVY=19G bash "$HERE/ds45-ours-fa-entry.sh" ds46-mem1
python3 "$HERE/ds46-mem-profile.py" "$OUT/ds46-mem1.log"

echo "=== (2) THE BLOB PIN RE-CHECK (the levers must be byte-neutral) ==="
stat -c '%s bytes' "$OUT/ds46-mem1.blob"   # expect 1530470976 (the sc2 value)

echo "=== (3) THE BARRIER-ORDER INVESTIGATION (ours at BT84-entry) ==="
BT=83 STEM=ds46-bt83 DS45_HEAVY=19G bash "$HERE/ds45-ours-bt-ir.sh" 83 ds46-bt83
ZEOLITE_DS46_SC_DEBUG=1 DS45_HEAVY=19G bash "$HERE/ds45-ours-fa-entry.sh" ds46-sc3
grep "SC split sync" "$OUT/ds46-sc3.log"

echo "=== (4) THE REFERENCE'S PRE-SPLIT TASK ORDER (BEFORE SplitControlGraph) ==="
bash "$HERE/ds46-ref-ir.sh" ds46-ref-sc "SplitControlGraph" BEFORE

echo "=== runbook complete — the analysis: ==="
echo "  python3 scripts/ds46-task-order-diff.py (ours bt83 vs ref BEFORE-sc)"
echo "  the sync-choice comparison: ours' SC print vs the ref's 5059/10115/15172"
