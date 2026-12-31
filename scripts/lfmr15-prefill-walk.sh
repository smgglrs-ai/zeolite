#!/usr/bin/env bash
# scripts/lfmr15-prefill-walk.sh <stem> — the LLM Compressor campaign rung
# 1.5 prefill walk (zeolite#1): the --input-size 16 genai export (the
# plugin's own chunked-prefill shape) through the full-chain walk — the
# lfm-run.sh knob set pointed at repro-b/genai-pf16 (the rung-1.5 export
# lfm-export.py --input-size 16 built over the reproduced IR).
#
#   the IE walk (vpux-dsie) → the NCE stage → the SHAVE exit → the DHW leg
#   → bufferize → the backend tail → THE BLOB (ZEOLITE_DSIE_BLOB).
#
# The census stubs start EMPTY (the decode campaign's own form — the
# gates are informational; only a pattern FAILURE stops the walk). The
# rung-1 prefill stop (MoveThroughSlice, member 211) is the walk's own
# first named boundary; the rung-1.5 translation closes it.
#
# usage: scripts/lfmr15-prefill-walk.sh <stem> [keep]
set -euo pipefail

STEM=${1:?stem}
KEEP=${2:-}
HERE=$(cd "$(dirname "$0")" && pwd)
ZEO=${ZEO:-$HERE/../target/release/zeolite}
[ -x "$ZEO" ] || { echo "build zeolite first (cargo build --release)"; exit 1; }
ZEO=$(cd "$(dirname "$ZEO")" && pwd)/$(basename "$ZEO")

MODEL=$HOME/.cache/zeolite/lfm25-1.2b/repro-b/genai-pf16
OUT=$HOME/.cache/zeolite/lfm25-1.2b/repro-b
CEN=$OUT/census-pf
mkdir -p "$CEN"

# the census stubs (the informational boundary gates)
for s in nce-exit shave-exit dhw-entry dhw-exit bufferize-exit; do
    [ -f "$CEN/$s.txt" ] || : > "$CEN/$s.txt"
done

export ZEOLITE_DSIE_NCE_CENSUS="$CEN/nce-exit.txt"
export ZEOLITE_DSIE_SHAVE_CENSUS="$CEN/shave-exit.txt"
export ZEOLITE_DSIE_DHW_CENSUS="$CEN/dhw-entry.txt"
export ZEOLITE_DSIE_DHW_WALK=1
export ZEOLITE_DSIE_DHW_EXIT_CENSUS="$CEN/dhw-exit.txt"
export ZEOLITE_DSIE_BUFFERIZE=1
export ZEOLITE_DSIE_BUFFERIZE_EXIT_CENSUS="$CEN/bufferize-exit.txt"
export ZEOLITE_DSIE_BACKEND=1
export ZEOLITE_DSIE_BLOB="$OUT/$STEM.blob"
[ -n "$KEEP" ] || rm -f "$OUT/$STEM.blob"

bash "$HERE/heavy-run.sh" ${LFM_HEAVY:-19G} bash -c "
    ulimit -v 24000000
    cd '$OUT'
    exec /usr/bin/time -v '$ZEO' vpux-dsie '$MODEL/openvino_model.xml' '$MODEL/openvino_model.bin'
" >"$OUT/$STEM.log" 2>"$OUT/$STEM.err" || { echo "walk FAILED (see $OUT/$STEM.log)"; tail -8 "$OUT/$STEM.log"; exit 1; }
grep -E "Maximum resident|Elapsed" "$OUT/$STEM.err" || true
grep -E "STOP|FAILED|blob|COMPLETE" "$OUT/$STEM.log" | tail -12 || true
echo "log at $OUT/$STEM.log, blob $OUT/$STEM.blob"
