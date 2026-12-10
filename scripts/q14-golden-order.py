#!/usr/bin/env python3
"""q14-golden-order.py — the GOLDEN's full const emit order (the 5,200
VPUASM.ConstBuffer body order in the kept reference dump, layout by the
calibrated align-64 running model), matched BY CONTENT HASH to OURS'
ZEOLITE_DEBUG_CMX manifest (ours offset/size/loc) -> the golden order
expressed as ours-indices, with the unmatched golden members listed.

usage: q14-golden-order.py <q3-vpuasm.ir> <golden.blob> <ours.blob> <manifest-log>
"""
import hashlib
import mmap
import re
import struct
import sys

ELEM_BITS = {"f16": 16, "f32": 32, "ui8": 8, "si32": 32, "i64": 64, "f64": 64,
             "si8": 8, "ui4": 4, "i4": 4, "bf16": 16, "ui16": 16, "si16": 16,
             "ui32": 32, "si64": 64, "ui64": 64, "f8e4m3": 8}

CONST_RE = re.compile(
    r"VPUASM\.ConstBuffer @(\S+) !VPUASM\.Buffer< \"Constant\"\[0\] <0> : memref<([^>]+?)>"
)


def parse_golden(dump):
    table = []
    with open(dump, "r", errors="replace") as f:
        for line in f:
            if "VPUASM.ConstBuffer" not in line:
                continue
            mm = CONST_RE.search(line)
            sym, memref = mm.group(1), mm.group(2)
            dims, elem = memref.rsplit("x", 1)
            elem = elem.split(",")[0].strip()
            elems = 1
            for d in dims.replace("memref<", "").split("x"):
                d = d.strip()
                if d:
                    elems *= int(d)
            bits = ELEM_BITS.get(elem)
            if bits is None:
                print(f"UNKNOWN elem {elem!r}", file=sys.stderr)
                sys.exit(1)
            size = (elems * bits + 7) // 8
            table.append((sym, elems, elem, bits, size, line.rstrip()))
    return table


def layout(table):
    out, tracker = [], 0
    for (sym, elems, elem, bits, size, line) in table:
        pad = (-tracker) % 64
        tracker += pad
        out.append((sym, tracker, size))
        tracker += size
    return out, tracker


def section(path, name):
    f = open(path, "rb")
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    e_shoff = struct.unpack_from("<Q", m, 0x28)[0]
    e_shent = struct.unpack_from("<H", m, 0x3A)[0]
    e_shnum = struct.unpack_from("<H", m, 0x3C)[0]
    e_shstr = struct.unpack_from("<H", m, 0x3E)[0]
    hdrs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shent
        hdrs.append((struct.unpack_from("<I", m, off)[0],
                     struct.unpack_from("<Q", m, off + 0x18)[0],
                     struct.unpack_from("<Q", m, off + 0x20)[0]))
    st = hdrs[e_shstr][1]
    for n, off, size in hdrs:
        b = st + n
        e = m.find(b"\x00", b)
        if m[b:e].decode() == name:
            return m, off, size
    raise SystemExit(f"no section {name}")


PAT = re.compile(
    r"const-slot: off=(\d+) size=(\d+) (.*) head=([0-9a-f]*) attrs=\[([^\]]*)\] loc=Some\(\"([^\"]*)\"\)"
)


def main(dump, gold, ours, manifest):
    table = parse_golden(dump)
    lay, total = layout(table)
    mg, og, sg = section(gold, "buffer.Constant.0.constant")
    mo, oo, so = section(ours, "buffer.Constant.0.constant")
    print(f"golden {len(table)} consts, layout {total}, section {sg}"
          + (" (CALIBRATED)" if total == sg else " MISMATCH!"))
    ours_c = []
    for line in open(manifest, errors="replace"):
        m = PAT.search(line)
        if m:
            ours_c.append((int(m.group(1)), int(m.group(2)), m.group(6)))
    print(f"ours manifest {len(ours_c)}, section {so}")

    # ours hash index: size -> list of (off, hash, idx)
    by_size = {}
    for i, (off, size, loc) in enumerate(ours_c):
        h = hashlib.blake2b(mo[oo + off:oo + off + size], digest_size=16).digest()
        by_size.setdefault(size, []).append((h, off, i))

    out_rows = []
    unmatched = []
    for gi, (sym, goff, size) in enumerate(lay):
        found = None
        for h, off, i in by_size.get(size, ()):
            if hashlib.blake2b(mg[og + goff:og + goff + size], digest_size=16).digest() == h:
                found = i
                break
        if found is None:
            # the mismatch tolerance: hash the golden slice and compare
            # full bytes (handles any hash oddity); else record unmatched
            gb = mg[og + goff:og + goff + size]
            for h, off, i in by_size.get(size, ()):
                if bytes(mo[oo + off:oo + off + size]) == bytes(gb):
                    found = i
                    break
        if found is None:
            unmatched.append((gi, sym, goff, size))
            out_rows.append((gi, sym, goff, size, None))
        else:
            out_rows.append((gi, sym, goff, size, found))

    print(f"matched {sum(1 for r in out_rows if r[4] is not None)}, "
          f"unmatched {len(unmatched)}")

    # ours-contiguous run compression: a run = consecutive golden entries
    # that are consecutive ours-indices; U runs = unmatched golden entries
    runs2 = []  # [tag, count, gold_start, ours_first, ours_last]
    prev_ours = -2
    for gi, sym, goff, size, i in out_rows:
        if i is None:
            if runs2 and runs2[-1][0] == "U":
                runs2[-1][1] += 1
            else:
                runs2.append(["U", 1, gi, None, None])
            prev_ours = -2
            continue
        if runs2 and runs2[-1][0] == "R" and i == prev_ours + 1:
            runs2[-1][1] += 1
            runs2[-1][4] = i
        else:
            runs2.append(["R", 1, gi, i, i])
        prev_ours = i
    print(f"\ngolden order as ours-idx runs ({len(runs2)} runs):")
    for tag, cnt, gi, ofIRST, olast in runs2:
        if tag == "U":
            print(f"  gold[{gi:5d}] x{cnt:3d} UNMATCHED")
        else:
            print(f"  gold[{gi:5d}] = ours[{ofIRST}..{olast}] x{cnt:3d}"
                  f"  first-loc: {ours_c[ofIRST][2][:110]}")

    # full stream file for further analysis
    dumpout = manifest + ".q14golden"
    with open(dumpout, "w") as f:
        for gi, sym, goff, size, i in out_rows:
            f.write(f"{gi}\t{sym}\t{goff}\t{size}\t"
                    + ("X" if i is None else str(i)) + "\n")
    print(f"stream -> {dumpout}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
