#!/usr/bin/env bash
# scripts/lfm-ours-bracket.sh <stem> — the LFM campaign's OUR-side backend
# IR bracket (round 17, the r10-ours-bracket.sh form pointed at the LFM
# namespace): one walk with the backend IR dump at the named members in
# ONE run (the ZEOLITE_DSIE_BACKEND_IR_BT comma-list form — one
# <prefix>-bt<N>.ir per member, the reference's own print form). The
# convergence rounds' first instrument: the final-state dump (BT 99,
# FindWlmEnqueueBarrierWithPages AFTER = the blob emitter's input) is the
# ground truth the reference's AFTER-only bracket capture
# (scripts/lfm-bracket.sh with LFM_BRACKET_ORDER=AFTER,
# LFM_BRACKET_FILTER=FindWlmEnqueueBarrierWithPages) is diffed against.
#
# usage: scripts/lfm-ours-bracket.sh <stem> [bt-list]
#   default bt-list: 99 (the final state)
set -euo pipefail

STEM=${1:?stem}
BTS=${2:-99}
HERE=$(cd "$(dirname "$0")" && pwd)
ZEO=${ZEO:-$HERE/../target/release/zeolite}
[ -x "$ZEO" ] || { echo "build zeolite first (cargo build --release)"; exit 1; }
ZEO=$(cd "$(dirname "$ZEO")" && pwd)/$(basename "$ZEO")

MODEL=$HOME/.cache/zeolite/lfm25-1.2b/genai
OUT=$HOME/.cache/zeolite/refdump/lfm
CEN=$OUT/census
IE_REF=$HERE/../docs/data/census/lfm-ie-exit.txt
mkdir -p "$OUT" "$CEN"

# the census stubs: EMPTY until the reference boundary dumps exist
for s in nce-exit shave-exit dhw-entry dhw-exit bufferize-exit; do
    [ -f "$CEN/lfm-$s.txt" ] || : > "$CEN/lfm-$s.txt"
done
export ZEOLITE_DSIE_NCE_CENSUS="$CEN/lfm-nce-exit.txt"
export ZEOLITE_DSIE_SHAVE_CENSUS="$CEN/lfm-shave-exit.txt"
export ZEOLITE_DSIE_DHW_CENSUS="$CEN/lfm-dhw-entry.txt"
export ZEOLITE_DSIE_DHW_WALK=1
export ZEOLITE_DSIE_DHW_EXIT_CENSUS="$CEN/lfm-dhw-exit.txt"
export ZEOLITE_DSIE_BUFFERIZE=1
export ZEOLITE_DSIE_BUFFERIZE_EXIT_CENSUS="$CEN/lfm-bufferize-exit.txt"
export ZEOLITE_DSIE_BACKEND=1
export ZEOLITE_DSIE_BLOB="$OUT/$STEM.blob"
export ZEOLITE_DSIE_BACKEND_IR_BT=$BTS
export ZEOLITE_DSIE_BACKEND_IR="$OUT/$STEM"
rm -f "$OUT/$STEM.blob" "$OUT/$STEM"-bt*.ir

bash "$HERE/heavy-run.sh" ${LFM_HEAVY:-19G} bash -c "
    ulimit -v 24000000
    cd '$OUT'
    exec /usr/bin/time -v '$ZEO' vpux-dsie '$MODEL/openvino_model.xml' '$MODEL/openvino_model.bin' '$IE_REF'
" >"$OUT/$STEM.log" 2>"$OUT/$STEM.err" || { echo "walk FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
grep -E "Maximum resident|Elapsed" "$OUT/$STEM.err" || true
tail -3 "$OUT/$STEM.log"
ls -la "$OUT/$STEM"-bt*.ir 2>/dev/null || ls -la "$OUT/$STEM"
