#!/usr/bin/env python3
"""ds34-const-composition.py — the MILE-34 per-const composition pin.

The reference's buffer.Constant.0.constant composition, from the
reference's OWN VPUASM-stage dump (scripts/ds34-vpuasm-probe.sh — IR
AFTER convert-VPUMI40XX-to-VPUASM): every VPUASM.ConstBuffer op in
section-body order, with:
  - the sym name + the declared memref type (elems x elem bytes),
  - the byte size (getTotalAllocSize of the content type == the
    declared memref: the declare's output type IS the folded content
    type),
  - the SetOpOffsets/HandleAlignmentRequirements layout 1:1 (the
    running offsetTracker with 64-B VPUX_DEFAULT_ALIGNMENT padding
    between consts — handle_alignment_requirements.cpp:70-86 +
    set_op_offsets.cpp:63-82; ConstBufferOp::getAlignmentRequirements
    = VPUX_DEFAULT_ALIGNMENT, const_buffer.cpp:29-31),
then per-const slices of BOTH blobs (the golden and ours):
  - the golden's bytes at the computed offset (the layout model is
    CALIBRATED: sum(align64) must equal the golden's section size),
  - ours at the same offset / a needle search elsewhere / absent,
  - the ours-only regions (ours' coverage minus every matched golden
    const) — the +1,207,808-B band's owners.

Run via mem-gate (both blobs are 1.5 GB; mmap keeps RSS small).
"""
import hashlib
import mmap
import re
import struct
import sys

ELEM_BITS = {
    "f16": 16, "f32": 32, "f64": 64, "bf16": 16,
    "i1": 1, "i8": 8, "i16": 16, "i32": 32, "i64": 64, "si32": 32,
    "ui8": 8, "ui4": 4, "i4": 4,
}

CONST_RE = re.compile(
    r"VPUASM\.ConstBuffer @(\S+) !VPUASM\.Buffer< \"Constant\"\[0\] <(\d+)> : memref<([^,>]+)"
)


def sections(path):
    f = open(path, "rb")
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    assert m[:4] == b"\x7fELF" and m[4] == 2, "64-bit LE ELF expected"
    e_shoff = struct.unpack_from("<Q", m, 0x28)[0]
    e_shentsize = struct.unpack_from("<H", m, 0x3A)[0]
    e_shnum = struct.unpack_from("<H", m, 0x3C)[0]
    e_shstrndx = struct.unpack_from("<H", m, 0x3E)[0]
    out = {}
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name = struct.unpack_from("<I", m, off)[0]
        sh_offset = struct.unpack_from("<Q", m, off + 0x18)[0]
        sh_size = struct.unpack_from("<Q", m, off + 0x20)[0]
        out[i] = (sh_name, sh_offset, sh_size)
    strtab_off = out[e_shstrndx][1]
    names = {}
    for i, (sh_name, sh_offset, sh_size) in out.items():
        end = m.find(b"\0", strtab_off + sh_name)
        name = m[strtab_off + sh_name:end].decode()
        names[name] = (sh_offset, sh_size)
    return m, names


def parse_dump(dump_path):
    """The ConstBuffer table: [(sym, elems, elem_str, bits)] in body order."""
    table = []
    with open(dump_path, "r", errors="replace") as f:
        for line in f:
            if "VPUASM.ConstBuffer" not in line:
                continue
            mm = CONST_RE.search(line)
            if not mm:
                # a Constant-section const with an unexpected spelling —
                # report it loudly (the layout model must not guess)
                if '"Constant"' in line:
                    print(f"UNPARSED Constant line: {line[:200]}", file=sys.stderr)
                continue
            sym, _off, memref = mm.group(1), mm.group(2), mm.group(3)
            dims, elem = memref.rsplit("x", 1)
            elem = elem.strip()
            elems = 1
            for d in dims.replace("memref<", "").split("x"):
                d = d.strip()
                if not d:
                    continue
                elems *= int(d)
            bits = ELEM_BITS.get(elem)
            if bits is None:
                print(f"UNKNOWN elem type {elem!r}: {line[:160]}", file=sys.stderr)
                bits = 8
            table.append((sym, elems, elem, bits, line.rstrip()))
    return table


def layout(table):
    """HandleAlignmentRequirements + SetOpOffsets 1:1 (align 64)."""
    out = []
    tracker = 0
    for (sym, elems, elem, bits, line) in table:
        size = (elems * bits + 7) // 8
        pad = (-tracker) % 64
        tracker += pad
        out.append((sym, tracker, size, elem, elems, line))
        tracker += size
    return out, tracker


def sha(b):
    return hashlib.sha256(b).hexdigest()[:16]


def main(dump, golden, ours):
    table = parse_dump(dump)
    lay, total = layout(table)
    print(f"consts: {len(table)}, layout total {total} B (align-64 running)")

    mg, ng = sections(golden)
    mo, no = sections(ours)
    name = "buffer.Constant.0.constant"
    (og, sg) = ng[name]
    (oo, so) = no[name]
    print(f"golden section {sg} B, ours {so} B, delta {so - sg:+d}")
    if total != sg:
        print(f"LAYOUT CALIBRATION MISMATCH: model {total} vs golden {sg} "
              f"(diff {total - sg:+d}) — the layout model or the size parse is wrong")

    # per-const: golden bytes hash, ours-at-same-offset check
    same_off = shifted = absent = 0
    absent_list = []
    shifted_list = []
    # ours' coverage map: intervals of ours covered by matched golden consts
    covered = []
    for (sym, off, size, elem, elems, line) in lay:
        g = mg[og + off:og + off + size]
        o = mo[oo + off:oo + off + size]
        if g == o:
            same_off += 1
            covered.append((off, off + size))
            continue
        if sha(g) == sha(o):
            # same hash but g != o impossible; skip
            pass
        # needle: search ours for the golden const's bytes (64-KB needles
        # for the big consts, full for the small)
        needle = g[:65536] if size > 65536 else g
        pos = mo.find(needle, oo, oo + so)
        if pos >= 0:
            shifted += 1
            shifted_list.append((sym, off, size, pos - oo))
            covered.append((pos - oo, pos - oo + size))
        else:
            absent += 1
            absent_list.append((sym, off, size, elem))
    print(f"per-const verdict: {same_off} SAME-OFFSET, {shifted} SHIFTED, {absent} ABSENT-in-ours")

    with open("ds34-shifted.txt", "w") as f:
        for (sym, off, size, delta) in shifted_list:
            f.write(f"{sym}\tgolden@{off}\t{size}B\tours@+{delta}\n")
    with open("ds34-absent.txt", "w") as f:
        for (sym, off, size, elem) in absent_list:
            f.write(f"{sym}\tgolden@{off}\t{size}B\t{elem}\n")
    print("wrote ds34-shifted.txt / ds34-absent.txt")

    # the ours-only regions: complement of the covered intervals in ours
    covered.sort()
    gaps = []
    cur = 0
    for (s, e) in covered:
        if s > cur:
            gaps.append((cur, s))
        cur = max(cur, e)
    if cur < so:
        gaps.append((cur, so))
    gaps = [(s, e) for (s, e) in gaps if e - s >= 64]
    tot = sum(e - s for s, e in gaps)
    print(f"ours-only regions (>=64 B): {len(gaps)}, total {tot} B")
    with open("ds34-ours-only.txt", "w") as f:
        for (s, e) in gaps[:400]:
            w = mo[oo + s:oo + min(e, s + 32)]
            f.write(f"ours@{s}-{e} ({e - s} B) head={w.hex()}\n")
    print("wrote ds34-ours-only.txt")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
