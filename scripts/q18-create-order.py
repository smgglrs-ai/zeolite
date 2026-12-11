#!/usr/bin/env python3
"""q18-create-order.py <q18-tree.log> — ROUND-18 instrument: classify
every uniquify-branches re-created slice band in the reference
capture's TRACE log (IE_NPU_LOG_FILTER=uniquify-branches, LOG_TRACE;
the "Create new Slice" line order = the getUsers() iteration order =
the band-root USE-LIST DIRECTION at that uniquify slot).

Bands = runs of >=6 'Create new Slice' lines under one 'Got layer op'
with step-128 offsets on the 2nd axis; classified (kind, ASC|DESC,
count). The qwen capture's expected product:
    ('AffineReshape', 'DESC', 12) 84  — site 1 (member 200)
    ('Reorder',       'ASC',  12) 84  — site 2 (member 210)
    ('Reorder',       'DESC', 70) 28  — the down_proj concat class
"""
import collections
import re
import sys

path = sys.argv[1]
sites, cur = [], None
for ln in open(path, errors="replace"):
    m = re.search(r"Got layer op: %\d+ = IE\.(\w+)\(%\d+\)", ln)
    if m:
        cur = {"kind": m.group(1), "creates": []}
        sites.append(cur)
        continue
    m = re.search(r"Create new Slice: %\d+ = IE\.Slice %\d+ \[0, (\d+), 0, 0\]", ln)
    if m and cur is not None:
        cur["creates"].append(int(m.group(1)))

cnt = collections.Counter()
for s in sites:
    c = s["creates"]
    if len(c) >= 6 and all(x % 128 == 0 for x in c):
        direction = "ASC" if c == sorted(c) else "DESC"
        cnt[(s["kind"], direction, len(c))] += 1
for k, v in sorted(cnt.items()):
    print(k, v)
print("total sites with creates:", sum(1 for s in sites if s["creates"]))
