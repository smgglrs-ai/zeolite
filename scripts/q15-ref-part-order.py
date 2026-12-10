#!/usr/bin/env python3
"""q15-ref-part-order.py — the REFERENCE's per-part unrolled-concat exec
order at its own DHW-exit boundary (q3-dhw-exit.ir): for the
mlp.down_proj and lm_head unrolled MatMul parts, the body order of the
NCE.Convolution ops that consume each part's weight subview, mapped to
the part's ROW OFFSET in the stacked weight (the [#const.SubView<[off,
0], [rows, ...]> attr) — the part index ground truth, independent of the
fold-engine's _NNN serialized names. Prints, per layer, the offsets in
consumption order (ASC offsets = the reference schedules part 0 first).

usage: q15-ref-part-order.py <ref-dhw-exit.ir> [layers...]
"""
import re
import sys

SUBVIEW = re.compile(
    r"const\.Declare tensor<[^>]*> = dense_resource<([A-Za-z0-9_]+)>[^,]*, "
    r"\[#const\.SubView<\[(\d+), 0[,^\]]*\], \[(\d+),"
)
NCE = re.compile(r"NCE\.Convolution")


def main(path, layers=("0", "1", "27", "lm_head")):
    decls = {}  # ssa name -> (resource, row_off, rows)
    uses = {L: [] for L in layers}  # layer -> [(lineno, row_off, rows, name)]
    with open(path, "r", errors="replace") as f:
        for ln, line in enumerate(f, 1):
            if "const.Declare" in line:
                m = SUBVIEW.search(line)
                if not m:
                    continue
                name = line.split("=", 1)[0].strip()
                decls[name] = (m.group(1), int(m.group(2)), int(m.group(3)))
                continue
            if "NCE.Convolution" not in line:
                continue
            for L in layers:
                if L == "lm_head":
                    pat = "lm_head2Fov_ext3A3Alinear2FMatMul_"
                    head = "__module.lm_head"
                else:
                    pat = f"layers.{L}.mlp.down_proj2Fov_ext3A3Alinear2FMatMul_"
                    head = f"layers.{L}.mlp.down_proj"
                if pat not in line:
                    continue
                # every decl operand of this conv line
                for name, (res, off, rows) in decls.items():
                    if pat in name and name in line:
                        uses[L].append((ln, off, rows, name, res))
                break
    for L in layers:
        seq = uses[L]
        # dedup consecutive identical (one conv line references weight+ zp)
        seen = []
        for ln, off, rows, name, res in seq:
            if seen and seen[-1][1] == off and seen[-1][0] == ln:
                continue
            seen.append((ln, off, rows))
        print(f"== {L}: {len(seen)} part convs in body order ==")
        print("  offsets:", " ".join(str(o) for (_, o, _) in seen))
        print("  rows:   ", " ".join(str(r) for (_, _, r) in seen))


if __name__ == "__main__":
    layers = sys.argv[2:] or ["0", "1", "27", "lm_head"]
    main(sys.argv[1], layers)
