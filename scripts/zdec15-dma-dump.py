#!/usr/bin/env python3
# zdec15: dump DMA descriptors + applied relas for a blob (read-only).
# usage: scripts/zdec15-dma-dump.py <ours.blob> <golden.blob>
# (the byte-accounting instrument of docs/vpux-zdec15-report.md: the
#  per-descriptor widths + 2-D forms + src/dst symbol addends that
#  pinned the constant-band order/dedup roots and the gather-DMA form)
import struct, sys

def sections(path):
    d = open(path,'rb').read()
    assert d[:4] == b'\x7fELF'
    e_shoff, = struct.unpack_from('<Q', d, 0x28)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from('<HHH', d, 0x3a)
    secs = []
    for i in range(e_shnum):
        off = e_shoff + i*e_shentsize
        name, stype, flags, addr, offset, size, link, info, align, entsize = struct.unpack_from('<IIQQQQIIQQ', d, off)
        secs.append(dict(nameoff=name, type=stype, offset=offset, size=size, link=link, info=info, entsize=entsize, hdr=off))
    strtab = secs[e_shstrndx]
    def nm(s):
        o = strtab['offset'] + s['nameoff']
        e = d.index(b'\0', o)
        return d[o:e].decode()
    for s in secs: s['name'] = nm(s)
    return d, secs

def sym_name(d, secs, symtab, idx):
    s = secs[symtab]
    strtab = secs[s['link']]
    off = s['offset'] + idx*24
    _,_,_,_,nameoff = struct.unpack_from('<IBBHQQ', d, off)  # may be wrong; try 24-byte Elf64_Sym
    return None

def dump(path):
    d, secs = sections(path)
    for want in ('task.dma.0.0','task.dma.0.1'):
        dma = next(s for s in secs if s['name']==want)
        # relas that patch this section
        relas = []
        for s in secs:
            if s['type']==4 and s['info']==next(i for i,x in enumerate(secs) if x is dma):
                # RELA: 24-byte entries
                for i in range(s['size']//24):
                    r_off, r_info, r_add = struct.unpack_from('<QQq', d, s['offset']+i*24)
                    sym = r_info >> 32
                    symtab = secs[s['link']]
                    stro = secs[symtab['link']]['offset']
                    soff = symtab['offset'] + sym*24
                    noff, = struct.unpack_from('<I', d, soff)
                    e = d.index(b'\0', stro+noff)
                    name = d[stro+noff:e].decode()
                    relas.append((r_off, name, r_add))
        relas.sort()
        print(f"=== {path} {want}: {dma['size']//224} descriptors, {len(relas)} relas ===")
        n = dma['size']//224
        for i in range(n):
            base = dma['offset'] + i*224
            cfg, = struct.unpack_from('<Q', d, base+16)
            width, width_dst = struct.unpack_from('<II', d, base+24)
            sd1, dd1, ss1, ds1 = struct.unpack_from('<IIII', d, base+96)
            r = [x for x in relas if base-dma['offset'] <= x[0] < base-dma['offset']+224]
            print(f"[{i:2}] w={width:6} wdst={width_dst:6} cfg={cfg:#x} d1=({sd1+1},{ss1})/({dd1+1},{ds1}) " +
                  " ".join(f"{nm}+{ad}" for _,nm,ad in r))

dump(sys.argv[1]); dump(sys.argv[2])
