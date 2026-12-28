#!/usr/bin/env bash
# scripts/lfm-run.sh <stem> — the LFM campaign's our-side full-chain LLM walk
# (round 1, docs/vpux-lfm-golden.md). The DS walk's own knob set
# (scripts/ds51-run.sh) pointed at the LFM2.5-1.2B genai export:
#
#   the IE walk (vpux-dsie) → the NCE stage (ConvertIEToVPUNCE) → the
#   SHAVE exit → the DHW leg → bufferize → the backend tail → THE BLOB
#   (ZEOLITE_DSIE_BLOB, under ~/.cache/zeolite/refdump/lfm/ — never /tmp).
#
# The census stubs start EMPTY (the qwen r1 form — the reference boundary
# dumps come with the round-2 probes; the gates are informational, only a
# pattern FAILURE stops the walk). /usr/bin/time -v captures the walk's
# MaxRSS for the envelope check (the 1.2B model must sit under the 1.5B
# campaign's ~5.5-GB envelope).
#
# usage: scripts/lfm-run.sh <stem> [keep]
set -euo pipefail

STEM=${1:?stem}
KEEP=${2:-}
HERE=$(cd "$(dirname "$0")" && pwd)
ZEO=${ZEO:-$HERE/../target/release/zeolite}
[ -x "$ZEO" ] || { echo "build zeolite first (cargo build --release)"; exit 1; }
ZEO=$(cd "$(dirname "$ZEO")" && pwd)/$(basename "$ZEO")

MODEL=$HOME/.cache/zeolite/lfm25-1.2b/genai
OUT=$HOME/.cache/zeolite/refdump/lfm
CEN=$OUT/census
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
[ -n "$KEEP" ] || rm -f "$OUT/$STEM.blob"

bash "$HERE/heavy-run.sh" ${LFM_HEAVY:-19G} bash -c "
    ulimit -v 24000000
    cd '$OUT'
    exec /usr/bin/time -v '$ZEO' vpux-dsie '$MODEL/openvino_model.xml' '$MODEL/openvino_model.bin'
" >"$OUT/$STEM.log" 2>"$OUT/$STEM.err" || { echo "walk FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
grep -E "Maximum resident|Elapsed" "$OUT/$STEM.err" || true
grep -E "STOP|FAILED|blob|COMPLETE" "$OUT/$STEM.log" | tail -10 || true
echo "log at $OUT/$STEM.log, blob $OUT/$STEM.blob"
