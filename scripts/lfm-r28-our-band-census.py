import re
import sys

path = sys.argv[1]
# substrate-form census: [2048,16,1,1] allocs by mem kind + concats by
# output buffer kind + [2048,16,1,1] NNDMA count
alloc_cmx = alloc_ddr = concat_cmx = concat_ddr = nndma = copy1616 = 0
with open(path, 'r', errors='replace') as f:
    lines = f.readlines()
i = 0
while i < len(lines):
    line = lines[i]
    if not line.startswith(' '):
        if '2048, 16, 1, 1' in line:
            if line.startswith('memref.alloc'):
                if '|CMX_NN|' in line:
                    alloc_cmx += 1
                elif '|DDR|' in line:
                    alloc_ddr += 1
            elif line.startswith('VPUIP.ConcatView'):
                # find the output buff operand (op-last) among the indented lines
                j = i + 1
                outkind = None
                while j < len(lines) and lines[j].startswith('  '):
                    if lines[j].strip().startswith('op') and '|CMX_NN|' in lines[j]:
                        outkind = 'cmx'
                    elif lines[j].strip().startswith('op') and '|DDR|' in lines[j]:
                        outkind = outkind or 'ddr'
                    j += 1
                if outkind == 'cmx':
                    concat_cmx += 1
                else:
                    concat_ddr += 1
            elif line.startswith('VPUIP.NNDMA'):
                nndma += 1
            elif line.startswith('VPUIP.Copy'):
                copy1616 += 1
        i += 1
    else:
        i += 1
print(f'{path.split("/")[-1]}: alloc CMX={alloc_cmx} DDR={alloc_ddr}; '
      f'concat out CMX={concat_cmx} DDR={concat_ddr}; '
      f'NNDMA[2048x16x1x1]={nndma}; Copy[2048x16x1x1]={copy1616}')
