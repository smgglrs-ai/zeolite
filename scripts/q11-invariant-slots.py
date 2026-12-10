#!/usr/bin/env python3
"""q11-invariant-slots.py — decode the per-invariant slot sequence
(the tensor_mode pad_value at record +52, the invariant's own CMX
address encoded (addr>>5)&0xFFFF — dpu.cpp:187-193) on both blobs and
print the slot streams + the implied per-group (size, ctr, start)
reconstruction: slot = ctr + (groupSize - n_g) + i  (groupSize 32,
resolve_WLM_task_locations.cpp :111-121).

usage: q11-invariant-slots.py A.blob B.blob [--max N]
"""
import mmap
import struct
import sys

BASE = 0x40203C00
INV_BASE = BASE & 0x1FFFF  # the mod-0x20000 ring offset of the window
GS = 32
BIN = 352


def section(path, name):
    f = open(path, "rb")
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    e_shoff = struct.unpack_from("<Q", m, 0x28)[0]
    e_shentsize = struct.unpack_from("<H", m, 0x3A)[0]
    e_shnum = struct.unpack_from("<H", m, 0x3C)[0]
    e_shstrndx = struct.unpack_from("<H", m, 0x3E)[0]
    hdrs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        hdrs.append(
            (
                struct.unpack_from("<I", m, off)[0],
                struct.unpack_from("<Q", m, off + 0x18)[0],
                struct.unpack_from("<Q", m, off + 0x20)[0],
            )
        )
    strtab_off = hdrs[e_shstrndx][1]
    for sh_name, sh_offset, sh_size in hdrs:
        base = strtab_off + sh_name
        end = m.find(b"\x00", base)
        if m[base:end].decode() == name:
            return m, sh_offset, sh_size
    raise SystemExit(f"no section {name}")


def slots(path, name, word_off, base_off, gsize, binary):
    m, o, s = section(path, name)
    rec = binary
    n = s // rec
    out = []
    for i in range(n):
        w = struct.unpack_from("<I", m, o + i * rec + word_off)[0]
        enc = (w >> 16) & 0xFFFF
        delta = ((enc * 32) - base_off) % 0x20000
        slot = delta // binary if delta % binary == 0 else None
        out.append(slot if slot is not None and slot < gsize * 2 else None)
    return out


def groups_from(slots, gsize):
    """invert slot = ctr + (gsize - n) + i, ctr cycling 0,gsize per group"""
    out = []
    cur = None  # (n, ctr)
    prev_slot = None
    for idx, sl in enumerate(slots):
        if sl is None:
            out.append(("?", idx))
            continue
        if prev_slot is None or sl < prev_slot or (sl - prev_slot) > 1:
            # new group: n = gsize - (sl % gsize); ctr = (sl//gsize)*gsize
            n = gsize - (sl % gsize)
            cur = [n, (sl // gsize) * gsize, idx]
            out.append(cur)
        prev_slot = sl
    return out


def main():
    a, b = sys.argv[1], sys.argv[2]
    nmax = 40
    if "--max" in sys.argv:
        nmax = int(sys.argv[sys.argv.index("--max") + 1])
    inv_base = 0x3C00  # (BASE >> 5) mod 0x20000 keeps 0x3C00
    sa = slots(a, "task.dpu.invariant.0.0", 52, inv_base, GS, BIN)
    sb = slots(b, "task.dpu.invariant.0.0", 52, inv_base, GS, BIN)
    ga = groups_from(sa, GS)
    gb = groups_from(sb, GS)
    print(f"ours slots[0:80]:   {sa[:80]}")
    print(f"gold slots[0:80]:   {sb[:80]}")
    print(f"ours groups (n, ctr, first_rec): {ga[:nmax]}")
    print(f"gold groups (n, ctr, first_rec): {gb[:nmax]}")
    print(f"ours group-count {len(ga)}, golden {len(gb)}")
    bad = [(i, x, y) for i, (x, y) in enumerate(zip(sa, sb)) if x != y]
    print(f"slot mismatches: {len(bad)} first: {bad[:nmax]}")


if __name__ == "__main__":
    main()
