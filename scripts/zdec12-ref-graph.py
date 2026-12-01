#!/usr/bin/env python3
"""zdec12: extract the barrier producer/consumer census from a tree-r6
reference MLIR dump (the ref_777_graph.txt format). Usage:
zdec12-ref-graph.py <dump.mlir> [outfile]"""
import re
import sys

src = open(sys.argv[1]).read()

# VPURT.DeclareVirtualBarrier -> SSA name, in IR order
bar_order = []
bar_names = {}
for m in re.finditer(r'(%[\w.]+) = VPURT\.DeclareVirtualBarrier[^\n]*?name = "([^"]+)"', src):
    ssa, name = m.group(1), m.group(2)
    if ssa not in bar_names:
        bar_order.append(ssa)
        bar_names[ssa] = name

# VPURT.Task blocks: waits(...) updates(...) { inner op }
tasks = []
for m in re.finditer(r'VPURT\.Task(?: waits\(([^)]*)\))?(?: updates\(([^)]*)\))?\s*\{', src):
    waits = re.findall(r'(%[\w.]+)', m.group(1) or '')
    ups = re.findall(r'(%[\w.]+)', m.group(2) or '')
    # find the inner op after this position
    rest = src[m.end():m.end() + 400]
    inner = re.search(r'VPUIP\.(\w+)', rest)
    kind = inner.group(1) if inner else '?'
    nm = re.search(r'<\{name = "([^"]+)"', rest)
    tasks.append((kind, nm.group(1) if nm else '', waits, ups))

prods = {b: [] for b in bar_order}
cons = {b: [] for b in bar_order}
for kind, nm, waits, ups in tasks:
    label = f'{kind}:{nm}:{nm}'
    for b in ups:
        if b in prods:
            prods[b].append(label)
    for b in waits:
        if b in cons:
            cons[b].append(label)

out = [f'{len(bar_order)} barriers, {len(tasks)} tasks']
for i, b in enumerate(bar_order):
    out.append(f'bar {i:2} %{bar_names[b]:<14} p={len(prods[b])} c={len(cons[b])} prods=[{", ".join(prods[b])}]')
    out.append(f'                     cons=[{", ".join(cons[b])}]')
text = '\n'.join(out) + '\n'
if len(sys.argv) > 2:
    open(sys.argv[2], 'w').write(text)
else:
    sys.stdout.write(text)
