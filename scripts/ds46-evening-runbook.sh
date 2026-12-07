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
DS45_HEAVY=19G ZEOLITE_DSIE_CONST_BYTES=1 bash "$HERE/ds45-ours-fa-entry.sh" ds46-mem1
python3 "$HERE/ds46-mem-profile.py" "$OUT/ds46-mem1.log"
grep "const-bytes:" "$OUT/ds46-mem1.log" | sort -t/ -k3 -n | tail -5  # the live-window curve's top
# MILE-46 round 3 (lever 5): the lazy-window census — the Window count,
# the summed VIRTUAL bytes (what the materializing form would hold),
# and the UNIQUE base Arcs behind them (what the arenas actually hold).
# THE FORK: if virtual >> unique at the DHW-54 peak, the lazy window is
# carrying real mass (the dedup/laziness win scales with the gap); if
# the rss peak builds where the census is flat, the mass is the
# in-member transients (the fold working state) and phase 2 (the
# strided/splat arms + the reorder products) is the follow-up.
grep "lazy-windows:" "$OUT/ds46-mem1.log" | sort -t/ -k2 -n | tail -5

echo "=== (2) THE BLOB PIN RE-CHECK (the levers must be byte-neutral) ==="
stat -c '%s bytes' "$OUT/ds46-mem1.blob"   # expect 1530470976 (the sc2 value)

echo "=== (2b) THE FREE-LIST BISECT ARM (lever 3 attribution) ==="
# the arena free-list (stage49-mem1) is fenced between members; its LLM
# value is the between-member regrowth, NOT the DHW-54 in-member peak.
# This arm measures its marginal contribution: same walk, recycling off.
# Compare: the TOTAL PEAK lines + the final 'free-list:' stderr line of
# the main walk (recycled ops/values at LLM scale) vs this arm's peak.
DS45_HEAVY=19G ZEOLITE_NO_FREELIST=1 bash "$HERE/ds45-ours-fa-entry.sh" ds46-mem1-nofree
python3 "$HERE/ds46-mem-profile.py" "$OUT/ds46-mem1-nofree.log" | tail -2
stat -c '%s bytes' "$OUT/ds46-mem1-nofree.blob"  # must EQUAL ds46-mem1.blob (byte-neutral)

echo "=== (2c) THE LAZY-WINDOW BISECT ARM (lever 5 attribution) ==="
# MILE-46 round 3: the DHW-54 Slice folds' contiguous tile products now
# carry (base Arc, range) instead of materialized windows. This arm
# turns the laziness OFF (the materializing form) for the peak
# attribution: the TOTAL PEAK of the main walk (lazy, default) vs this
# arm's, at the SAME blob. The lazy-windows census line of the main
# walk gives the virtual-vs-unique split; the peak delta is the lever's
# measured value. Byte-neutrality: the blobs must be IDENTICAL.
DS45_HEAVY=19G ZEOLITE_NO_LAZY_WINDOW=1 bash "$HERE/ds45-ours-fa-entry.sh" ds46-mem1-nolazy
python3 "$HERE/ds46-mem-profile.py" "$OUT/ds46-mem1-nolazy.log" | tail -2
stat -c '%s bytes' "$OUT/ds46-mem1-nolazy.blob"  # must EQUAL ds46-mem1.blob (byte-neutral)
cmp "$OUT/ds46-mem1.blob" "$OUT/ds46-mem1-nolazy.blob" \
    && echo "lazy-vs-materialized blobs IDENTICAL" \
    || echo "LAZY-WINDOW BLOB MISMATCH — STOP, the lever is not byte-neutral"

echo "=== (3) THE BARRIER-ORDER INVESTIGATION (ours at BT84-entry) ==="
BT=83 STEM=ds46-bt83 DS45_HEAVY=19G bash "$HERE/ds45-ours-bt-ir.sh" 83 ds46-bt83
ZEOLITE_DS46_SC_DEBUG=1 DS45_HEAVY=19G bash "$HERE/ds45-ours-fa-entry.sh" ds46-sc3
grep "SC split sync" "$OUT/ds46-sc3.log"

echo "=== (4) THE REFERENCE'S PRE-SPLIT TASK ORDER (BEFORE SplitControlGraph) ==="
bash "$HERE/ds46-ref-ir.sh" ds46-ref-sc "SplitControlGraph" BEFORE

echo "=== (5) THE PPE STATIC_SCALE PROVENANCE (the j.50 remainder 3) ==="
# the reference's FuseScale boundary: BEFORE shows the pool+multiply
# pairs, AFTER shows the folds into AvgPool static_scale (12.0/70.0)
bash "$HERE/ds46-ref-ir.sh" ds46-ref-fsb "FuseScale" BEFORE
bash "$HERE/ds46-ref-ir.sh" ds46-ref-fsa "FuseScale" AFTER
# then: grep -c 'static_scale' both dumps; grep the Multiply users of the
# as_avgpool chains; our side: ZEOLITE_DSIE_DUMP over the IE walk +
# the same grep (the ds37-ours-ie-exit.txt is STALE — 448 AvgPool from
# before a later fix; the census pins the current count at 224).

echo "=== runbook complete — the analysis: ==="
echo "  python3 scripts/ds46-task-order-diff.py (ours bt83 vs ref BEFORE-sc)"
echo "  the sync-choice comparison: ours' SC print vs the ref's 5059/10115/15172"
echo "  the static_scale comparison: ref fsa vs our IE-exit dump"
