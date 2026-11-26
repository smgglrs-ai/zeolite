# The golden blob's DPU task pair — field-by-field decode

Source: `npu_compiler/tests/lit/NPU/data/profiling-40XX-meta2.0.blob`
(sections `task.dpu.invariant.0.0` = 704 B = 2 x 352 and
`task.dpu.variant.0.0` = 448 B = 2 x 224), cross-referenced with
`linux-npu-driver/firmware/include/api/{vpu_nnrt_api_40xx.h,
vpu_nce_hw_40xx.h, vpu_nnrt_common.h, vpu_nnrt_wlm.h, vpu_cmx_info_40xx.h}`
and the compiler emitters (`NPUReg40XX/ops/dpu.cpp`,
`VPUMI40XX/passes/resolve_WLM_task_locations.cpp`,
`VPUIPDPU/transforms/passes/expand_dpu_config/*`).

The network: the first conv of the `resnet-320-pytorch` test model —
input `result.1` [1,4,2,2] f16 -> **Convolution_6** (2x2 conv, 4->4 ch,
weights 0..63) -> **Conv_0** (a *shave* f16->u8 Convert) -> [1,4,1,1] u8.
The two DPU tasks are the compiler's decomposition of Convolution_6:

1. **invariant[0]/variant[0]** — the compiler-inserted ELTWISE
   "`reorder_in_0/PermuteQuantize`" pass: reads the user activation laid
   out in NCE Z-lines and rewrites it in the conv's expected arrangement.
2. **invariant[1]/variant[1]** — the real 2x2 convolution.

## CMX address map

Everything the DPU descriptors reference lives in the CMX workspace at
`VPU_VIRTUAL_CMX0_BASE + 0x200000 = 0x40200000`
(`vpu_cmx_info_40xx.h`; `set_cmx_symbol_value.cpp` workspaceAddr):

| address        | size | content |
|----------------|------|---------|
| `0x40206540`   | 704  | the invariant list (DMA'd from the DDR section; `variant[i].invariant_` = `0x40206540 + 352*i`) |
| `0x4020ca40`   | 448  | the variant list (DMA'd from the DDR section; **wi[2].wi_desc_ptr**) |
| `0x4020c000`   | 81 K | `program.metadata.cmx` (the VPU_SHT_CMX_METADATA section) |
| `0x40210000`   | 1.4 M| `buffer.CMX_NN.0` (network buffers) |
| `0x40218000`   | 64 B | conv weight-table base (`inv1.wt_offset`; KG data offsets are relative to it) |
| `0x40218040`   | 256  | activation lines: 8 x 32 B, each `[4 B real act | 28 B zero Z-pad]` (Z=16, 2 real f16 per line) |
| `0x40218080`   | 8    | conv ODU output (f16 [1,4,1,1]) |
| `0x40218140`   | 256  | eltwise ODU output |
| `0x40218240`   | 512  | conv weight DATA: 64 f16 weights in NCE order `[o][2y+x][i]`, zero-padded |
| `0x40218440`   | 256  | conv weight-table KG descriptors, 16 x 16 B |

## Register-block highlights (full bitfield decode in the module)

Both invariants share: `cmx_slice*_low_addr = 0x04000000`,
`cmx_slice_size = 0x18000`, `z_config.addr_format_sel = 1`, dense act+wt
(`act_dense`/`wt_dense`), `rst_ctxt`, FP16 ODU output (`odu_cfg.dtype=4`,
`write_ac`), identity PPE integer scale (`mult=1, shift=0`), clamps
`[0x80000000, 0x7fffffff]`, `hwp_ctrl = 0x7` (profiling on).

The decisive fields:

| field | inv0 (eltwise) | inv1 (conv) | meaning |
|---|---|---|---|
| `kernel_pad_cfg` | `0x40218220` (kernel 1x1) | `0x41a18440` (kernel **2x2**, layer1 cmp) | the conv is 2x2 |
| `tensor_size0/1` | (x=2, y=4, z=16) | (x=2, y=2, z=16) | input tensors, Z padded 4->16 |
| `tensor_start` | `0x1804` | 0 | >>4-encoded act lines (0x40218040) |
| `act_offset[0..3]` | [0, 0x18040 x3] | 0x18040 x4 | conv activation = the act lines |
| `wt_offset` | 0 | `0x18000` | KG-data offset base |
| `odu_ac_base` | `0x18140` | `0x18080` | ODU accumulator outputs |
| `elops_wload` | 1 | 0 | inv0 IS an eltwise |
| `nvar_tag` | 1 | 2 | variant link tag |

Variant registers:

| field | var0 (eltwise) | var1 (conv) | meaning |
|---|---|---|---|
| `invar_ptr` | `0x1032a` | `0x20335` | low16 = (invariant CMX addr >> 5) & 0xFFFF; high16 = `nvar_tag` |
| `workload_size0/1` | (2,4,16) | (2,2,16) | per-workload tensor window |
| `offset_addr` | `0x40006010` | `0x40006013` | var1: `nthw_ntk=3` (IDU 16x4 mode) |
| `var_cfg` | `0x0659c000` | `0x00004000` | var0 chains to var1 (`next_sram_job_addr = (0x4020cb20>>5)&0xFFFF = 0x659`, valid=1); var1 terminates |
| `cbarrier_lo` | 2 (b1) | 4 (b2) | consumed virtual barriers |
| `pbarrier_lo` | 8 (b3) | 0x10 (b4) | produced virtual barriers |
| `dpu_cfg` | `0x06520043` | `0x06584043` | bits 16..31 = own encoded variant ptr ((addr>>5)&0xFFFF); start_odu+start_idu+idu_auto_upd_0 |
| `te_end0/1` | (y=3,z=15),(x=1) | (y=0,z=15) | tensor-executor window ends |
| `weight_size` | 0x80 (=512 B) | 0x40 (=256 B) | in 4-byte units |
| `weight_num` | 0x10 | 0x10 | 16 KG descriptors |
| `weight_start` | `0x1804` | `0x18440` | eltwise: >>4-encoded act lines; conv: direct KG-table offset |

Invariant tails: `barriers_` (VpuTaskBarrierDependency 40 B):
wait/post masks mirror the variants' cbarrier/pbarrier; `deprecated_pad`
carries `0x201`/`0x401` (cloned verbatim); `variant_count=1`,
`cluster=0` each.

## The weight table

`buffer.Constant.0.constant` (1024 B):

- `+0x000` 224 B zeros — the Z-pad halves of the 8 act lines.
- `+0x100` the KG table (DMA'd to `0x40218440` = `weight_start`): 16
  entries `{u32 offset; u32 0x00ffffff; f32 scale 1.0; u32 0}` with
  `offset = 0x240 + 0x20*k`, i.e. data at `wt_offset(0x40218000) +
  offset` = `0x40218240 + 32*k`. KG k = output channel k; KGs 4..15 (the
  padded channels) read the zero tail.
- `+0x200` the weight data (512 B): 64 f16 values at position
  `p = 16*o + 4*(2y+x) + i` holding `W[o][i][y][x] = o*16 + i*4 + y*2 + x`
  — the NCE `[o][YX][I]` swizzle of the OIYX weight tensor.

## Work items and barriers

`program.workItem` (4 x 64 B): wi[0] DMA/`FROM_DDR` -> list
`task.dma.0.0` (12 chained descriptors), wi[1] DMA/`FROM_CMX`-interface
-> `task.dma.0.1` (5), wi[2] **DPU** with the hardcoded CMX pointer
`0x4020ca40` (the variant list), wi[3] SHAVE. `bootstrap_workitems_count
= 2` (the two DMA lists start immediately; the DPU work item is enqueued
when barrier 0 fires — `managedBarrier[0].work_item_idx = 2,
enqueue_count = 2` in the golden (DPU + shave; we use 1)).

`program.managedBarrier` (9 x 24 B VpuTaskBarrierMap): virtual->real id
map with producer/consumer counts; barrier 8 is the terminal
(`final_barrier = 8`, cons=0). The golden's dataflow:

```
dma[6] (w=0 memset tick) --b0--> dma[7] (input swizzle, 32B -> 8x4B lines)
dma[8] (224B zeros -> 8x28B pad halves) --b1--> var0 (eltwise)
var0 --b3--> dma0.1[0] (2x16B @ stride 128 -> conv act) --b2--> var1 (conv)
dma[10] (KG table) --b2 (2nd producer)--> var1
var1 --b4--> dma0.1[2] (conv out -> shave in) --b5--> shave --b6-->
dma0.1[3] (profiling) ... dma0.1[4] (4B result -> user) --b7-->
dma[11] (profiling out) --b8 (terminal)-->
```

DMA config words (DmaConfigFields): 1D copy `0x00010000AFFFF000`, the
b0 tick `0x00010000EFFFF000` (memset_en), 2D act swizzle
`0x00030000BFFFF001` (rwf_en), 2D pad scatter `0x00050000BFFFF001`
(rws_en), the eltwise-out reorder `0x00090000BFFFF001`. Barrier masks
are `[prod_lo, cons_lo, prod_hi, cons_hi]` u64s at descriptor offset 64.

## The zeolite re-emission

`src/workload_dpu.rs` re-emits this topology minus the shave Convert and
the profiling outputs: 7 DDR-list DMAs + 2 CMX-list DMAs, the two DPU
tasks (byte-identical to the golden — pinned by a fixture test), 6
barriers (identity real-id map), and an 8-B f16 result DMA replacing the
shave stage. The CPU reference (`conv_reference`) is an independent Rust
implementation of the model-level conv; `zeolite exec-dpu` verifies the
NCE-computed f16 output against it **bit-exactly** on hardware, for both
a sequential and a pseudorandom input pattern.
