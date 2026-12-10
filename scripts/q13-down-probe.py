#!/usr/bin/env python3
"""q13-down-probe.py — the down/o_proj 122880-B fused-part class probe:
dump ours' part-table words at a slot, compare to the golden at the
family-delta candidates, and hunt ours' scale word in the golden's
neighborhood (the first-divergent word column)."""
import mmap
import struct
import sys


def constbase(m):
    e_shoff = struct.unpack_from("<Q", m, 0x28)[0]
    e_shent = struct.unpack_from("<H", m, 0x3A)[0]
    e_shnum = struct.unpack_from("<H", m, 0x3C)[0]
    e_shstr = struct.unpack_from("<H", m, 0x3E)[0]
    hdrs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shent
        hdrs.append(
            (
                struct.unpack_from("<I", m, off)[0],
                struct.unpack_from("<Q", m, off + 0x18)[0],
                struct.unpack_from("<Q", m, off + 0x20)[0],
            )
        )
    st = hdrs[e_shstr][1]
    for n, off, size in hdrs:
        b = st + n
        e = m.find(b"\x00", b)
        if "buffer.Constant" in m[b:e].decode():
            return off
    raise SystemExit("no const section")


def main():
    fo = open(sys.argv[1], "rb")
    fg = open(sys.argv[2], "rb")
    ours = mmap.mmap(fo.fileno(), 0, access=mmap.ACCESS_READ)
    gold = mmap.mmap(fg.fileno(), 0, access=mmap.ACCESS_READ)
    slot = int(sys.argv[3], 0)
    ob, gb = constbase(ours), constbase(gold)
    S4 = struct.Struct("<4i")
    for lbl, m, b, s in (
        ("OURS", ours, ob, slot),
        ("GOLD@+0x1800", gold, gb, slot + 0x1800),
        ("GOLD@+0", gold, gb, slot),
    ):
        words = [S4.unpack_from(m, b + s + 16 * i) for i in range(4)]
        print(lbl, [tuple(hex(x & 0xFFFFFFFF) for x in w) for w in words])
    oscale = struct.unpack_from("<i", ours, ob + slot + 8)[0]
    print("ours scale word", hex(oscale & 0xFFFFFFFF))
    found = []
    for off in range(max(0, gb + slot - 0x800000), gb + slot + 0x800000, 16):
        if struct.unpack_from("<i", gold, off)[0] == oscale:
            found.append(off - gb)
    print("golden scale hits near slot (+-8MB):", [hex(x) for x in found[:8]], "n=", len(found))
    for g in found[:3]:
        d = [i for i in range(0, 122880, 4)
             if struct.unpack_from("<i", ours, ob + slot + i)[0]
             != struct.unpack_from("<i", gold, gb + g + i - 0 if False else g)[0]]
        print(f"first divergent word offsets vs golden scale-hit @{g:#x}:", d[:6], "of", len(d))
    # the +0x1800 candidate: full-range diff, table region vs data region
    g = slot + 0x1800
    tbl = [i for i in range(0, 24576)
           if ours[ob + slot + i] != gold[gb + g + i]]
    data = [i for i in range(24576, 122880)
            if ours[ob + slot + i] != gold[gb + g + i]]
    print(f"table-region differing bytes: {len(tbl)} first {tbl[:8]}")
    print(f"data-region  differing bytes: {len(data)} first {data[:8]}")
    # hunt ours' DATA-region bytes in the golden (a 64-B mid sample) —
    # is our part's weights content present anywhere in the golden?
    probe = ob + slot + 60 * 1024
    needle = bytes(ours[probe:probe + 64])
    hits = []
    start = 0
    while True:
        i = gold.find(needle, start)
        if i < 0:
            break
        hits.append(i - gb)
        start = i + 1
        if len(hits) > 8:
            break
    print("golden hits for ours' data sample:", [hex(x) for x in hits])
    for h in hits[:2]:
        print(f"  delta vs ours slot: {h - slot:+#x}; table-vs-data check:", end=" ")
        same_tbl = sum(1 for i in range(0, 24576) if ours[ob + slot + i] == gold[gb + h - 24576 - 24576 + i + 24576 * 2 - 24576] if False) if False else None
        # the fused blob = [table 24576][data 98304]: candidate blob start = h - 60*1024
        bs = h - 60 * 1024
        cols = [0, 0, 0, 0]
        for oc in range(1536):
            for c in range(4):
                if (struct.unpack_from("<i", ours, ob + slot + oc * 16 + c * 4)[0]
                        != struct.unpack_from("<i", gold, gb + bs + oc * 16 + c * 4)[0]):
                    cols[c] += 1
        dd = sum(1 for i in range(24576, 122880) if ours[ob + slot + i] != gold[gb + bs + i])
        print(f"blob-start {bs:#x} diff cols word0/1/2/3 = {cols}, data differing bytes {dd}")


if __name__ == "__main__":
    main()
