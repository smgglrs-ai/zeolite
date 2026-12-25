import re
import sys
from collections import Counter

REF_PATH = sys.argv[1]
sec_re = re.compile(r"^// -----// IR Dump (Before|After) (.*?) //-----")
func_re = re.compile(r"^(\s*)func\.func @main")

# MLIR form: %name = VPUIP.Copy inputs(%a : memref<SHAPEx...>) outputs(%b : memref<SHAPE...>) -> ...
# count Copy ops by their LAST memref shape (the result type)
sections = {}
want = None
anchored = False
done = False
body_re = None
header_indent = 0
cur = None
with open(REF_PATH, errors='replace') as f:
    for line in f:
        m = sec_re.match(line)
        if m:
            want = f"{m.group(1)} {m.group(2)}"
            sections.setdefault(want, Counter())
            cur = sections[want]
            anchored = False
            done = False
            body_re = None
            continue
        if want is None or done:
            continue
        if not anchored:
            fm = func_re.match(line)
            if fm:
                header_indent = len(fm.group(1))
                body_re = re.compile(
                    "^ {" + str(header_indent + 2) + "}"
                    r"(?:%(\S+) = )?((?:[A-Za-z][\w]*\.)+[A-Za-z]\w*)[\s({<]"
                )
                anchored = True
                continue
            continue
        stripped = line.rstrip("\n")
        ind = len(stripped) - len(stripped.lstrip())
        if stripped.strip() and ind <= header_indent:
            if func_re.match(stripped) or not body_re.match(stripped):
                done = True
                continue
        m = body_re.match(stripped)
        if not m:
            continue
        opname = m.group(2)
        mems = re.findall(r"memref<([0-9x]+)x(\w+)", stripped)
        if opname == "VPUIP.Copy" and mems:
            cur['copy:' + mems[-1][0]] += 1
            # DDR->CMX staging: input mem has no @space (DDR default) and output has @CMX_NN
            if '@CMX_NN' in stripped.split('outputs(')[-1] and ' inputs(' in stripped:
                inm = stripped.split(' inputs(')[1]
                if '@CMX' not in inm.split(':')[0] + (inm.split('->')[0][:200] if '->' in inm else ''):
                    pass
            if re.search(r"inputs\([^@]*?\)\s*outputs\([^)]*@CMX", stripped) and 'memref<2048x16x1x1' in stripped:
                cur['stage2048x16'] += 1
        if opname == "VPUIP.ConcatView":
            if 'memref<2048x16x1x1' in stripped:
                cur['concat2048x16'] += 1
        if opname == "memref.alloc":
            if re.search(r"memref\.alloc\(\)\s*:\s*memref<2048x16x1x1xf16[^@]*$", stripped.strip()) or re.search(
                r"memref\.alloc\(\)\s*:\s*memref<2048x16x1x1xf16>", stripped.strip()
            ):
                cur['alloc2048x16_DDR'] += 1
            if 'memref<2048x16x1x1xf16' in stripped and '@CMX_NN' in stripped:
                cur['alloc2048x16_CMX'] += 1

for k in sorted(sections, key=lambda s: ('Before' in s, s)):
    c = sections[k]
    print('==', k)
    for kk in sorted(c):
        print(f'   {c[kk]:6}  {kk}')
