#!/usr/bin/env python3
# scripts/ds46-mem-profile.py — MILE-46 (memory): extract the per-member
# RSS curve from a vpux-dsie walk log (the IE/NCE/SHAVE/DHW/backend legs
# all print `rss N MB` per member since mile-46) into the memory profile
# table: every member, the rss transitions, the top-10 members by rss,
# and the leg boundaries.
#
# usage: scripts/ds46-mem-profile.py <walk.log>
import re, sys
from collections import Counter

path = sys.argv[1]
stage = "pre"
rows = []
events = []
for l in open(path):
    if 'NCE stage' in l: stage = 'NCE'
    elif 'SHAVE stage' in l: stage = 'SHV'
    elif 'DHW walk —' in l: stage = 'DHW'
    elif 'CROSSED' in l and 'BUFFERIZE' in l: stage = 'BUF'
    elif 'BACKEND leg' in l: stage = 'BE'
    m = re.search(
        r'vpux-dsie: \[(\S*)\s*(\d+)\] (PASS|GAP|STOP)\s+(\S+)\s+([\d.]+) ms\s*(\d+ ops)?\s*rss\s+(\d+) MB',
        l)
    if m:
        rows.append((stage, m.group(1) or stage, int(m.group(2)), m.group(3),
                     m.group(4), float(m.group(5)), int(m.group(7))))
        continue
    m2 = re.search(r'vpux-dsie: \[BE-(\S+)\] PASS.*?rss\s+(\d+) MB', l)
    if m2:
        rows.append((stage, 'BE', 0, 'PASS', m2.group(1), 0.0, int(m2.group(2))))
    m3 = re.search(r'post-import rss (\d+) MB \(hwm (\d+) MB\)', l)
    if m3:
        events.append(('post-import', int(m3.group(1)), int(m3.group(2))))
    m4 = re.search(r'BLOB EMITTED \d+ bytes \(([\d.]+) s, rss (\d+) MB\)', l)
    if m4:
        events.append(('emitted', 0, int(m4.group(2))))

print(f"== memory profile: {path}")
for name, rss, hwm in events:
    print(f"  {name:<14} rss {rss:>6} MB   hwm {hwm:>6} MB")
prev = 0
print("  leg transitions (rss jumps > 300 MB):")
for r in rows:
    if r[6] > prev + 300:
        print(f"    {r[0]:>4} {r[1]:>3}[{r[2]:>3}] {r[4]:<44} rss {r[6]:>6} (+{r[6]-prev})")
    prev = max(prev, r[6])
print("  top-10 members by rss:")
for r in sorted(rows, key=lambda r: -r[6])[:10]:
    print(f"    {r[0]:>4} {r[1]:>3}[{r[2]:>3}] {r[3]} {r[4]:<44} {r[5]:>8.0f} ms  rss {r[6]:>6}")
peaks = {}
for r in rows:
    peaks[r[0]] = max(peaks.get(r[0], 0), r[6])
print("  per-leg peaks:", {k: f"{v} MB" for k, v in peaks.items()})
print(f"  TOTAL PEAK: {max((r[6] for r in rows), default=0)} MB")
