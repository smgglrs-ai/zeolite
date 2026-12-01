#!/usr/bin/env python3
# dump buffer.Constant regions of both blobs; annotate zero runs.
# usage: scripts/zdec15-band-probe.py <ours.blob> <golden.blob>
# (the band-structure prober of docs/vpux-zdec15-report.md: the golden's
#  [24576,29184) six-small-const block vs our 94-K placement)
import struct, sys

def sections(path):
    d = open(path,'rb').read()
    e_shoff, = struct.unpack_from('<Q', d, 0x28)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from('<HHH', d, 0x3a)
    secs = []
    for i in range(e_shnum):
        off = e_shoff + i*e_shentsize
        name, stype, flags, addr, offset, size, link, info, align, entsize = struct.unpack_from('<IIQQQQIIQQ', d, off)
        secs.append(dict(nameoff=name, type=stype, offset=offset, size=size))
    strtab = secs[e_shstrndx]
    def nm(s):
        o = strtab['offset'] + s['nameoff']
        e = d.index(b'\0', o)
        return d[o:e].decode()
    for s in secs: s['name'] = nm(s)
    return d, secs

def region(path, lo, hi, label):
    d, secs = sections(path)
    c = next(s for s in secs if s['name']=='buffer.Constant.0.constant')
    data = d[c['offset']:c['offset']+c['size']]
    print(f"--- {label} {path} [{lo},{hi}) of {len(data)} ---")
    # walk 256-B blocks, print nonzero/zero pattern
    for base in range(lo, hi, 256):
        blk = data[base:base+256]
        if len(blk)==0: break
        nz = sum(1 for b in blk if b!=0)
        tag = "ZERO" if nz==0 else ("nz%3d"%nz)
        print(f"  +{base:6d} {tag}")

region(sys.argv[1], 24576, 24576+34816+64, "ours")
region(sys.argv[2], 24576, 24576+34816+4608+64, "golden")
