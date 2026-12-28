#!/usr/bin/env python3
"""LFM round 34 — the CMX alloc-table match (ours vs the golden), the
loc-independent form.

The +0x5C00 residue decomposition instrument: parse both sides' final
DeclareBuffer CMX tables (the golden's r17-ref-final.ir MLIR text form
+ our r33d-bt99.ir compact dump form), group by the (shape, elem-class)
key, and

  1. name every class whose COUNT differs (population),
  2. name every equal-count class whose OFFSET MULTISET differs (the
     rotation), lowest address first,
  3. print the [lo, hi) address-region layout on both sides for the
     window given with --region lo hi (hex), address-sorted, with the
     loc strings.

The reference's %-names are MLIR-sanitized (2F = '/', 3A = ':') with
the SSA id as the trailing _NNNN; ours print the raw loc. The two
sides' loc forms differ on pass-suffix stamps (ours carries
`.as_convolution.conv_in`-class suffixes the reference never stamps),
so locs are REPORTED, not matched on.
"""
import re
import sys
from collections import defaultdict


def elem_class(e: str, sw: str = "") -> str:
    """Normalize both sides' elem spellings to one key form.

    The golden prints mlir spellings (si64/ui4/!quant.uniform<...>);
    ours prints the substrate spellings (I64/I4) with the quant param
    riding the res= line's last field. A quant-typed buffer is QUANT on
    both sides regardless of the storage elem spelling.
    """
    if "quant" in e or "quant" in sw:
        return "QUANT"
    e = e.upper()
    return {
        "SI64": "I64", "SI32": "I32", "SI8": "I8", "UI4": "U4",
        "UI8": "U8", "UI2": "U2", "I4": "U4",
    }.get(e, e)


def parse_golden(path):
    """r17-ref-final.ir: %name = VPURT.DeclareBuffer <CMX_NN> [k] <off> -> memref<shape, ...>."""
    rows = []
    pat = re.compile(
        r"^ *%(\S+) = VPURT\.DeclareBuffer <CMX_NN> \[(\d+)\] <(\d+)> -> memref<([0-9x]+)x([a-z!][a-z0-9!]*)"
    )
    with open(path, "r", errors="replace") as f:
        for line in f:
            if "DeclareBuffer" not in line or "CMX_NN" not in line:
                continue
            m = pat.match(line)
            if not m:
                continue
            name, _k, off, shape, elem = m.groups()
            rows.append((name, tuple(int(d) for d in shape.split("x")), elem_class(elem), int(off)))
    return rows


def parse_ours(path):
    """r33d-bt99.ir: 'VPURT.DeclareBuffer loc=[..] res=[[shape]|..|ELEM|MEM|-]' + '  byte_offset=N' + '  section=\"...\"'."""
    rows = []
    cur = None
    off = None
    section = None
    op_pat = re.compile(
        r"^VPURT\.DeclareBuffer loc=\[(.*)\] res=\[\[([\d, ]*)\]\|([^|]*)\|([^|]*)\|(\w+)\|(.*?)\]$"
    )
    with open(path, "r", errors="replace") as f:
        for line in f:
            if line.startswith("VPURT.DeclareBuffer "):
                if cur is not None and section == "CMX_NN" and off is not None:
                    rows.append(cur + (off,))
                m = op_pat.match(line.rstrip("\n"))
                if m:
                    loc, shape, _order, elem, mem, sw = m.groups()
                    shape = shape.strip()
                    cur = (loc, tuple(int(d) for d in shape.split(",")) if shape else (), elem_class(elem, sw))
                    off = None
                    section = mem
                else:
                    cur = None
                    section = None
            elif cur is not None and line.startswith("  byte_offset="):
                off = int(line.split("=")[1].strip())
            elif cur is not None and line.startswith('  section="'):
                section = line.split('"')[1]
        if cur is not None and section == "CMX_NN" and off is not None:
            rows.append(cur + (off,))
    return rows


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    region = None
    for i, a in enumerate(sys.argv):
        if a == "--region":
            region = (int(sys.argv[i + 1], 0), int(sys.argv[i + 2], 0))
    ours_path, gold_path = args[0], args[1]
    ours = parse_ours(ours_path)
    gold = parse_golden(gold_path)
    print(f"ours {len(ours)} CMX rows, golden {len(gold)} CMX rows")

    def group(rows):
        g = defaultdict(list)
        for loc, shape, elem, off in rows:
            g[(shape, elem)].append((off, loc))
        for k in g:
            g[k].sort()
        return g

    go, gg = group(ours), group(gold)
    only_ours = set(go) - set(gg)
    only_gold = set(gg) - set(go)
    print(f"classes ours {len(go)}, golden {len(gg)}, ours-only {len(only_ours)}, gold-only {len(only_gold)}")
    for k in sorted(only_ours, key=lambda k: go[k][0][0]):
        print(f"  OURS-ONLY {k[0]} {k[1]} x{len(go[k])} min_off={go[k][0][0]:#x}")
    for k in sorted(only_gold, key=lambda k: gg[k][0][0]):
        print(f"  GOLD-ONLY {k[0]} {k[1]} x{len(gg[k])} min_off={gg[k][0][0]:#x}")

    diff = []
    for k in set(go) & set(gg):
        o = sorted(x[0] for x in go[k])
        g = sorted(x[0] for x in gg[k])
        if o != g:
            diff.append(k)
    diff.sort(key=lambda k: min(x[0] for x in go[k] + gg[k]))
    print(f"\nequal-count classes with differing offset multisets: {len(diff)}")
    for k in diff:
        o = sorted(x[0] for x in go[k])
        g = sorted(x[0] for x in gg[k])
        # compress: show only the differing offsets
        oset, gset = set(o), set(g)
        od = [x for x in o if x not in gset]
        gd = [x for x in g if x not in oset]
        print(f"  ROT {k[0]} {k[1]} x{len(o)}/{len(g)}")
        print(f"    ours-only offs: {[hex(x) for x in od][:16]}")
        print(f"    gold-only offs: {[hex(x) for x in gd][:16]}")

    if region:
        lo, hi = region
        for side, rows in (("OURS", ours), ("GOLD", gold)):
            print(f"\n=== region [{lo:#x}, {hi:#x}) {side} ===")
            for loc, shape, elem, off in sorted((r for r in rows if lo <= r[3] < hi), key=lambda r: r[3]):
                print(f"  {off:#09x} {shape} {elem} {loc[:120]}")


if __name__ == "__main__":
    main()
