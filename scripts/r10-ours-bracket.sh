#!/bin/bash
# scripts/r10-ours-bracket.sh <stem> — MILE-56/round-10: OUR walk with the
# backend IR dump at every barrier-machinery member in ONE walk (the
# r10 comma-list form of ZEOLITE_DSIE_BACKEND_IR_BT — one
# <prefix>-bt<N>.ir per member, the same print form as the ds53
# single-member dumps). Members: 51 CAT-AFTER (the binding base),
# 84 SplitControlGraph, 85 BarrierOptimization, 86 SimplifySchedule,
# 87 AddSwKernelInstructionPrefetch, 88 InsertBarrierToMarkTheEnd,
# 89 AddPlaceholderFetchDMAsPWLM, 90 AddFinalBarrier, 91 AddStartBarrier,
# 92 WlmSplitGraphToPages, 93 WlmLegalizeSplitGraphToPages,
# 94 DMAOutOfOrderOptimization, 95 AssignPhysicalBarriers,
# 96 OptimizeBarriersSlotsUsage, 99 FindWlmEnqueueBarrierWithPages (the
# final state — the blob emitter's input).
set -euo pipefail

STEM=${1:?stem}
BTS=${2:-51,84,85,86,87,88,89,90,91,92,93,94,95,96,99}
HERE=$(cd "$(dirname "$0")" && pwd)
ZEO=${ZEO:-$HERE/../target/release/zeolite}
[ -x "$ZEO" ] || { echo "build zeolite first (cargo build --release)"; exit 1; }
ZEO=$(cd "$(dirname "$ZEO")" && pwd)/$(basename "$ZEO")

MODEL=$HOME/.cache/zeolite/deepseek-r1-1.5b-genai
OUT=$HOME/.cache/zeolite/refdump/ds-ie
IE_REF=$HERE/../docs/data/census/ds-ie-exit.txt
mkdir -p "$OUT"

export ZEOLITE_DSIE_NCE_CENSUS="$HERE/../docs/data/census/ds-nce-exit.txt"
export ZEOLITE_DSIE_SHAVE_CENSUS="$HERE/../docs/data/census/ds-shave-exit.txt"
export ZEOLITE_DSIE_DHW_CENSUS="$HERE/../docs/data/census/ds-dhw-entry.txt"
export ZEOLITE_DSIE_DHW_WALK=1
export ZEOLITE_DSIE_DHW_EXIT_CENSUS="$HERE/../docs/data/census/ds26-dhw-exit.txt"
export ZEOLITE_DSIE_BUFFERIZE=1
export ZEOLITE_DSIE_BUFFERIZE_EXIT_CENSUS="$HERE/../docs/data/census/ds27-bufferize-exit.txt"
export ZEOLITE_DSIE_BACKEND=1
export ZEOLITE_DSIE_BLOB="$OUT/$STEM.blob"
export ZEOLITE_DSIE_BACKEND_IR_BT=$BTS
export ZEOLITE_DSIE_BACKEND_IR="$OUT/$STEM"
rm -f "$OUT/$STEM.blob" "$OUT/$STEM"-bt*.ir

bash "$HERE/heavy-run.sh" ${DS53_HEAVY:-19G} bash -c "
    ulimit -v 24000000
    cd '$OUT'
    exec '$ZEO' vpux-dsie '$MODEL/openvino_model.xml' '$MODEL/openvino_model.bin' '$IE_REF'
" >"$OUT/$STEM.log" 2>"$OUT/$STEM.err" || { echo "walk FAILED (see $OUT/$STEM.log)"; tail -5 "$OUT/$STEM.log"; exit 1; }
tail -3 "$OUT/$STEM.log"
ls -la "$OUT/$STEM"-bt*.ir | head -20
