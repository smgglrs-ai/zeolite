import re
import sys

REF_PATH = sys.argv[1]
SECTION = sys.argv[2]
sec_re = re.compile(r"^// -----// IR Dump (Before|After) (.*?) //-----")
func_re = re.compile(r"^(\s*)func\.func @main")

want = False
anchored = False
done = False
body_re = None
header_indent = 0
alloc_ddr = alloc_cmx = 0
concat_ddr = concat_cmx = 0
old_subview_ddr = 0
with open(REF_PATH, errors='replace') as f:
    for line in f:
        m = sec_re.match(line)
        if m:
            want = SECTION in f"{m.group(1)} {m.group(2)}"
            anchored = False
            done = False
            body_re = None
            continue
        if not want or done:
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
        op = m.group(2)
        if op == 'memref.alloc' and 'memref<2048x16x1x1xf16' in stripped:
            if '@CMX_NN' in stripped:
                alloc_cmx += 1
            elif re.search(r'memref<2048x16x1x1xf16\s*,?\s*(\{[^}]*\}\s*,?\s*)?(@DDR|>)', stripped):
                alloc_ddr += 1
        if op == 'VPUIP.ConcatView' and 'memref<2048x16x1x1xf16' in stripped:
            outpart = stripped.split('outputs(')[-1]
            if '@CMX_NN' in outpart:
                concat_cmx += 1
            elif '@DDR' in outpart or '>' in outpart:
                concat_ddr += 1
print(SECTION)
print(f'  alloc 2048x16x1x1: CMX={alloc_cmx} DDR={alloc_ddr}')
print(f'  concat 2048x16x1x1 outputs: CMX={concat_cmx} DDR={concat_ddr}')
