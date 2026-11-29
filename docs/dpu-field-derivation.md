# DPU invariant/variant field derivation — golden values as functions of the conv parameters

The authority for every generalized field value is the open-source compiler's
own computation chain. The chain has four layers; each field below cites the
layer and line that computes it:

1. **VPUIP layer** (`src/vpux_compiler/src/conversion/passes/VPU2VPUIP/
   bufferize_vpu_nce_ops_interface.cpp`, `dialect/VPU/utils/*`) — decides
   *policy* from the conv: compression, superdensity, the weights-table
   format.
2. **Workload splitting** (`dialect/VPU/utils/workload_split_utils.cpp`,
   `dialect/VPUIP/utils/workload_utils.cpp`,
   `dialect/VPUIP/interfaces/dpu_tiler.cpp`) — tiles the output into DPU
   workloads (in/out start/end coordinates, pads).
3. **Expand DPU config** (`NPU40XX/dialect/VPUIPDPU/transforms/passes/
   expand_dpu_config/*.cpp`) — lowers the conv parameters into structured
   IDU/MPE/PPE/ODU configs.
4. **Register lowering** (`include/vpux/compiler/NPU40XX/dialect/VPUIPDPU/
   lower_to_registers.hpp`, `conversion/rewriters/VPUIPDPU2NPUReg40XX/
   dpu_{invariant,variant}_rewriter.cpp`) — writes the bitfields, with
   hardcoded defaults; final serialization + address relocations in
   `NPU40XX/dialect/NPUReg40XX/ops/dpu.cpp`.

`src/workload_dpu_gen.rs` is the translation of these computations for the
restricted family the generator supports: f16 CONV (optionally preceded by
the golden eltwise reorder pair), dense weights, single cluster, single
workload covering the whole output.

## Corrections to docs/dpu-golden-decode.md

- `z_config` of the conv invariant is `0x8001e000`; the 16-bit
  `cm_sp_pattern` field (bits 13..28, `vpu_nce_hw_40xx.h:34`) is
  `(0x8001e000 >> 13) & 0xFFFF = 0xF = 15`, not 30. The derivation below
  shows why 15 is exactly right.

## The activation layout (the decisive decode)

The golden's conv input at `0x40218040` is **32 B of packed NHWC** —
`[h][w][c]`, c = 0..C_in-1, channel stride 1 — not z-padded lines. Proof
from the golden's own DMA chain:

- `d3` (2D, `rwf_en`) writes the user's 32 B NCHW input as 8 rows of 4 B at
  32-B stride: row `r = 2c+h` holds `user[c][h][w=0..1]`. Read as the
  eltwise's input tensor `(X=H, Y=C, Z=W-padded-16)` in z-minor line
  storage, line `(y=c, x=h)` holds exactly that row — the tensor views the
  user NCHW data as `(H, C, W)` with W z-padded.
- The eltwise computes identity (elop scales a=b=1) and its ODU writes the
  output with `permutation=2` — memory order `(X, Z, Y)` = `[H][W][C]`
  (`configurePermuteMode`, expand_dpu_config_invariant_odu.cpp:108-128;
  the ODU permutation reorders the physical write of the same tensor).
- `e0` (2D reorder, `width_src=16 × 2 rows @ stride 128 → width_dst=32 × 1
  row`) gathers physical output elements 0..8 and 64..72 = `(x=0,z=0..1)`
  and `(x=1,z=0..1)` — i.e. `[h=0: w=0..1][h=1: w=0..1]` each with all 4
  channels: **packed NHWC**. The DMA 2D width semantics
  (`width_src × src_rows == width_dst × dst_rows == length`) are pinned by
  `VPUASM/dma_transaction.cpp:26-49`.

Channels below 16 are cm-compressed (packed) only at exactly C_in = 4:
the compiler sets `inputChannelsCompression` + `cm_sp_pattern = (1 << C_in) - 1`
for that case alone (see "The 4 < C_in < 16 activation format" below —
the alignment decision is `getInputChannelAlignment`, not the bufferize
pattern computation this sentence originally cited). Every other C_in < 16
is channel-expanded to 16 by ExpandActivationChannels before this point.
The conv's `layer1_cmp_en`
and the z_config pattern bits are this compression; the hardware masks the
z dimension to the real channel count, which is why the stale bytes the
eltwise chain leaves in the padding region are harmless.

The ODU **output** of a conv is the z-padded `[H][W][align16(C_out)]` line
layout (32 B per position, C_out real channels first): the buffer's
innermost dim (C, 16-aligned) never triggers superdensity, so the conv's
`odu_cfg.mode = 0` (MODE_DENSE) — verified against the golden conv's
0x06020004. It is the ELTWISE reorder — whose output buffer has W as the
innermost dim — that runs **superdense** (`mode=1`,
`NCESparsity::isSuperdenseRequired`, nce_sparsity.cpp:443-451) and writes
packed data. The result DMA therefore gathers the first `C_out*2` bytes of
each 32-B ODU line (the golden's e1 is the rows=1 degenerate case).

## Invariant fields

| field | rule | source line |
|---|---|---|
| `cmx_slice0..3_low_addr` | `0x04000000` | dpu_invariant_rewriter.cpp:28-31 |
| `cmx_slice_size` | `0x00018000` | dpu_invariant_rewriter.cpp:32 |
| `z_config.addr_format_sel` (bit 31) | 1 ("coherent with GFile") | dpu_invariant_rewriter.cpp:182 |
| `z_config.cm_sp_pattern` (bits 13..28) | `(1 << C_in) - 1` if cm-compressed (C_in == 4 exactly — see "The 4 < C_in < 16 activation format"), else 0 | aligned_channels_ops.cpp:57-58; bufferize_vpu_nce_ops_interface.cpp:488; lower_to_registers.hpp:237 |
| `kernel_pad_cfg.kernel_y/x` (bits 5..12) | KY, KX | configureKernel (expand…invariant_idu.cpp:180-189) → lower_to_registers.hpp:175-178 |
| `kernel_pad_cfg.pad_{right,left,bottom,top}_en` (bits 1..4) | pad > 0 per side | IDUPaddingOp semantics (the counts go in the variant) |
| `kernel_pad_cfg.wt_plt_cfg` | 0 (NO_PLT, dense f16) | lower_to_registers.hpp:278-285 |
| `kernel_pad_cfg.act_dense` (bit 15) | 1 (no input sparsity) | lower_to_registers.hpp:222 (`act_dense = !inSparse`) |
| `kernel_pad_cfg.wt_dense` (bit 16) | 1 | lower_to_registers.hpp:276 |
| `kernel_pad_cfg.stride_y_en/stride_y` (bits 17..20) | set iff strideY != strideX | lower_to_registers.hpp:188-196 |
| `kernel_pad_cfg.dynamic_bw_en` (bit 21) | 1 for CONV | lower_to_registers.hpp:385 (IDUWorkloadCfgOp CONV case) |
| `kernel_pad_cfg.layer1_wt_sp_ins` (bit 23) | 1 when InputLayerCfg present (cm compression, C_in == 4) | lower_to_registers.hpp:242 |
| `kernel_pad_cfg.layer1_cmp_en` (bit 24) | inputChannelsCompression (C_in == 4 exactly) | lower_to_registers.hpp:243 |
| `kernel_pad_cfg.rst_ctxt` (bit 30) | 1 | dpu_invariant_rewriter.cpp:185 |
| `tensor_size0` | `x = W_in \| (H_in << 14)` | lower_to_registers.hpp:218-219 (IDUInActivationsOp) |
| `tensor_size1.tensor_size_z` | 16 if `C_in < 16` (the channel-EXPANDED view — compression or padding), else C_in | lower_to_registers.hpp:244 |
| `tensor_start` | 0 for CONV (input reloc targets act_offset[0]) | dpu.cpp:56-66 |
| `tensor_mode.wmode/amode` | 0 (FP16, `VpuInputTensorDType::FP16 = 0`) | lower_to_registers.hpp:215,275 |
| `tensor_mode.stride` (bits 8..10) | `strideX - 1` | lower_to_registers.hpp:189-191 |
| `tensor_mode.zm_input` (bit 11) | 1 (z-minor/NHWC activation lines) | golden decode |
| `tensor_mode.pad_value` (bits 16..31) | `(invariant CMX addr >> 5) & 0xFFFF` — preemption workaround #E-97614 | dpu.cpp:189-194 |
| `elops_wload` | 0 for CONV, 1 for ELTWISE | lower_to_registers.hpp:398 |
| `act_offset[0..3]` | activation CMX base (low 21 bits), x4 | dpu.cpp:57-75 (R_VPU_LO_21 ×4) |
| `base_offset_a` | `0x200` — **pinned**: "hardcoded and directly copied from POC runtime" | dpu_invariant_rewriter.cpp:188, TODO E#82814 |
| `wt_offset` | weights-table CMX base (low 21 bits) | dpu.cpp:114-129 |
| `odu_cfg.dtype` (bits 0..2) | 4 (`VpuOutputTensorDType::FP16`) | vpu_nce_hw_40xx.h:594; lower_to_registers.hpp:689 |
| `odu_cfg.write_ac` (bit 17) | 1 | lower_to_registers.hpp:690 |
| `odu_cfg.mode` (bits 18..19) | 0 (MODE_DENSE) for CONV: the ODU output buffer is the z-padded `[H][W][align16(C_out)]` layout whose innermost dim (C, 16-aligned) never triggers `isSuperdenseRequired` (nce_sparsity.cpp:443-451). The golden conv carries mode=0; it is the ELTWISE reorder (packed output, inner dim W) that runs superdense (mode=1) | nce_sparsity.cpp:443-451 → lower_to_registers.hpp:695-697 |
| `odu_cfg.nthw` (bits 25..26) | 3 (NTHW_16) — CONV workloads are forced `CUBOID_16x16` | workload_split_utils.cpp:164,412; configureDataReuse:97-99 |
| `odu_cfg.permutation` (bits 27..29) | 0 for conv (NHWC default); 2 (memory order X,Z,Y) for the golden eltwise | configurePermuteMode:108-128 |
| `te_dim0/1` | `(out tensor X,Y,Z) - 1` where Z = align16(C_out) (z-padded ODU buffer). Register layout `te_dim_y:13 \| te_dim_z:13` — the z field sits at bit 13 (vpu_nce_hw_40xx.h:161-168), not 14 like tensor_size0's y | configureOutTensorSize:18-80 (from output strides) |
| `ppe_scale` | mult=1 (bits 16..31), shift=0 | configureIntPPE bypass (FP_FP case) :163-166,244-245 |
| `ppe_scale_ctrl` | 1 (int scale override; static mult) | lower_to_registers.hpp:563 |
| `ppe_prelu` | mult=1 (bits 16..26) | configureIntPPE:194 |
| `ppe_scale_hclamp/lclamp` | `0x7fffffff` / `0x80000000` | dpu_invariant_rewriter.cpp:35-36 |
| `ppe_misc.ppe_fp16_clamp` (bit 7) | 1 (FP_FP → f16 out clamp ON) | configurePPE:246-248 |
| `ppe_fp_cfg.ppe_fp_convert` | 1 (FP16 convert) | configurePPE:246-248; lower_to_registers.hpp:516 |
| `odu_ac_base` | ODU output CMX base | dpu.cpp:161-166 |
| `hwp_ctrl` | `hwp_en=1 \| hwp_stat_mode=3` when profiling | fillProfilingCfg:231-232 |
| `hwp_cmx_mem_addr` | profiling CMX addr >> 5 (golden `0x02000c00`) | dpu.cpp:180-186 (R_VPU_CMX_LOCAL_RSHIFT_5) |
| `nvar_tag` | `invariant index + 1` | dpu_invariant_rewriter.cpp:55 |
| `barriers wait/post` | dataflow masks (our own barrier plan) | lowerToRegBarrierCfgOp…:737-769 |
| `deprecated_pad` | **pinned** `0x201`/`0x401` (cloned; see residue) | — |
| `variant_count` | 1 (single workload) | dpu_invariant_rewriter.cpp:50-53 |
| `cluster` | 0 | golden |

## Variant fields

| field | rule | source line |
|---|---|---|
| `invar_ptr` | `((inv CMX addr >> 5) & 0xFFFF) \| nvar_tag << 16` | dpu.cpp:245-258 |
| `workload_size0` | input tile `W \| (H << 14)` (full input for one workload) | buildIDUWorkloadSet:16-22 → lower_to_registers.hpp:800-810 |
| `workload_size1.workload_size_z` | `align16(C_in)` — "must be aligned to 16 … even when IDU autopad is used" | lower_to_registers.hpp:806-809 |
| `workload_size1.pad_count_{up,left,down,right}` (bits 14..25) | the conv's per-side pads — the IDU inserts the zeros itself (without them, padded windows read outside the activation and the job faults, status 14 — found on hardware) | IDUPaddingOp -> lower_to_registers.hpp:821-826 |
| `workload_start*` | 0 (single tile at origin) | buildIDUWorkloadSet |
| `offset_addr.nthw_ntk` (bits 0..1) | 3 (`IDU_NTHW_NTK_16_4`) — CUBOID_16x16 forced for CONV | buildIDUNthwNtk:116-146; vpu_nce_hw_40xx.h:609 |
| `offset_addr.dense_se` (bit 4) | 1 (no SE table) | buildIDUSEDense:148-154 |
| `offset_addr.odu/idu_stat_en` (bits 13,14) | 1 when profiling (workload id present) | dpu_variant_rewriter.cpp:129-140 |
| `offset_addr.wt_swizzle_sel` (bit 30) | 1 ("match NNRT GF behaviour") | dpu_variant_rewriter.cpp:45-46 |
| `hwp_wload_id` | profiling workload id | dpu_variant_rewriter.cpp:135 |
| `var_cfg.invar_lptr_force` (bit 14) | 1 (first/only variant) | dpu_variant_rewriter.cpp:65 |
| `var_cfg.next_sram_job_valid` (bit 15) + addr (bits 16..31) | chain to the next variant's CMX slot; 0 for the last | dpu.cpp:267-272; dpu_variant_rewriter.cpp:69-71 |
| `cbarrier/pbarrier` | dataflow masks (first variant waits, last posts) | lowerToRegBarrierCfgOp…:1006-1042 |
| `dpu_cfg` bits 0..7 | `start_odu \| start_idu \| idu_auto_upd_0<<6` = 0x43 | dpu_variant_rewriter.cpp:41-44 |
| `dpu_cfg` ptr | own variant pointer under the #E-97614 preemption encoding: `v = (addr & 0x1FFFFF) >> 5`; `(v & ~1) << 16 \| (v & 1) << 14` — the pointer's LSB lands in bit 14, which is why the golden's variant[1] dpu_cfg reads 0x06584043 for slot 0x4020cb20 | relocation_functions.hpp:115-135 (R_VPU_16_LSB_21_RSHIFT_5_LSHIFT_CUSTOM); dpu.cpp:260-265 |
| `te_beg/end` | ODU output subtensor = the workload's out tile ends (inclusive): `x = W_out-1, y = H_out-1, z = align16(C_out)-1` (z at bit 13 like te_dim) | buildODUOutSubtensor:13-25 → lower_to_registers.hpp:857-864 |
| `weight_size` | `KX*KY * (C_in < 16 ? 16 : C_in)` | buildIDUWeightSet:50-58 (CONV case) |
| `weight_num` | `align16(C_out)` | buildIDUWeightSet:40 + lower_to_registers.hpp:837-838 |
| `weight_start` | KG-table CMX offset (low 21) + `((outStartZ - chOff) % C_out) << 4` (= 0 for a full-C_out workload) | buildIDUWeightSet:29-35; dpu.cpp:228-234 |
| `invariant_` | invariant CMX addr (`R_VPU_64_BIT_OR_B21_B26_UNSET`, tile mask 0) | dpu.cpp:246-252 |
| `invariant_index` | invariant list index | dpu_variant_rewriter.cpp:62 |

## The weight table (KG descriptors + data)

From `dialect/VPU/utils/nce_sparsity.cpp` and `const_utils.cpp`:

- **KG data stride** (`weightPtrStep`) = `IC_stored*KY*KX*eltSize` bytes
  (nce_sparsity.cpp:120-140) where IC_stored is the real C_in when
  cm-compressed (C_in == 4; golden: 32 B), else the channel-expanded
  align16(C_in) — = `C_in*KH*KW*2` for f16 multiples of 16.
- **KG data layout**: KG `o` holds `W[o][i][ky][kx]` at element
  `p = C_in*(ky*KW + kx) + i` (the golden swizzle `p = 16*o + 4*(2y+x) + i`).
- **KG table entry** (16 B): `{u32 data_offset (relative to wt_offset);
  u32 sparsity = 0x00ffffff (SPARSITY_PTR_WHEN_NO_SPARSITY = 0xFFFFFF,
  masked & 0x0FFFFFFF, nce_sparsity.cpp:163,179-183); f32 scale = 1.0
  (f16 in/out → identity); u32 0}` (getWeightsTable:190-260).
- **Entry count** = `weight_num` = align16(C_out); entries `C_out..16` keep
  stepping the offset into zero-padded data (the golden's layout —
  equivalent to `getExpandedWeightsTable` (nce_sparsity.cpp:142-153)
  because the tail data is zero).

## MPE mode policy

CONV workloads are forced `CUBOID_16x16` (workload_split_utils.cpp:164 and
412: `workloadMpeMode = isa<NCEMatMulOp> ? mpeMode : CUBOID_16x16`), which
selects `IDU_NTHW_NTK_16_4` (variant) and `ODU NTHW_16` (invariant) — for
every conv, independent of C_in. The eltwise is forced `CUBOID_8x16`
(expand…invariant_odu.cpp:85-87, buildIDUNthwNtk:119-120) → `NTHW_NTK_8_8`
(0, register default) and `ODU NTHW_8` (2).

## Pinned-constant residue

| constant | value(s) | candidates ruled out / notes |
|---|---|---|
| `base_offset_a` | 0x200 | dpu_invariant_rewriter.cpp:188 — the compiler itself pins it ("directly copied from POC runtime", TODO E#82814). No rule exists upstream. |
| `deprecated_pad` | 0x201 (eltwise), 0x401 (conv) | RESOLVED (stage11-poolconv): NOT a legacy artifact — the field is the invariant tail's group/mask pair carrying the task's own 8-bit-reduced wait mask, (mask << 8) \| group (reduceWaitMaskTo8bit, ELF/utils/utils.cpp:188-204, written by lowerToRegBarrierCfgOpWithDPUInvariantParent, lower_to_registers.hpp:751-756). The golden's 0x201/0x401 are its eltwise/conv's true waits b1/b2; the emitter now computes the rule per task. |
| `te_end_x` (resolved) | x = W_out-1 | Initially mis-read as padded: the golden CONV variant leaves te_end1 = 0 (W_out=1); the "x=1" in the decode table belongs to the ELTWISE variant (its tensor W=2). No padding rule exists. |
| `hwp_cmx_mem_addr` | 0x02000c00 | The profiling buffer CMX slot — an allocation-policy output of the compiler's profiling pass, derived from the network's profiling pool layout. Cloned; the gen path keeps the same workspace slot. |

## Hardware-validated activation formats

Proven on /dev/accel/accel0 by one-hot delta probes (the generator's input
DMA is JIT, so the association map can be read out of the DPU outputs
directly):

- **C_in = 4 with cm compression (pattern 0xF)**: the activation is
  PACKED — `C_in` f16 per position, positions contiguous (the golden's
  32-B conv input; reproduced bit-exactly by the gen path with the
  eltwise removed and a plain 1-D input DMA).
- **Everything else up to C_in = 16 (the channel-expanded dense path)**:
  the classic z-line format — one 32-B line per (y,x) position, 16 z
  slots, positions at 32-B stride (x-stride 32 B, row = W*32 B), the
  real channels first, z >= C_in zero. The KG data is likewise
  z-padded per kernel position: KG o = `[KY*KW][16 z]` f16 (stride
  `align16(C_in)*KY*KW*2`), z >= C_in zero. The packed user input is
  expanded by the input DMA itself — a 2-D scatter (the golden dma[7]
  "act swizzle" form: `width_src = H*W*C_in*2` packed, `width_dst =
  C_in*2` payload, dst rows = H*W at 32-B stride) plus a per-line
  zero-tail scatter (the golden dma[8] "pad scatter" form). Validated
  bit-exactly for EVERY C_in in 1..=16 (8->16ch and 12->16ch 3x3 pad-1
  8x8 as the primary gates, the rest of 1..15 swept) — `zeolite
  exec-dpu-zgroup`, `ZEOLITE_DPU_GEN_SPEC=zgroup<N>` for the sweep.
- **C_in >= 16 (C_in = 16 validated)**: the same dense z-line format
  with no padding needed (the packed user input already IS the line
  layout) — a plain 1-D input DMA (validated bit-exactly for 16->16ch,
  3x3, pad 1, 8x8 -> 8x8, 1024 outputs).

## The 4 < C_in < 16 activation format (RESOLVED 2026-11-27)

The old open item ("the cm-compression z-group interleaving for
4 < C_in < 16 resisted derivation") is dissolved: **that format does not
exist in the current compiler.** For f16 convs with dense const weights
(this generator's family), the compiler compresses the input channels at
exactly `C_in == VPU_COMPRESSED_INPUT_CHANNEL_NUM` (4) and nothing else
below 16 — every other C_in < 16 is channel-EXPANDED to 16 and runs the
dense z-line path above.

The rule, in the compiler's own computation chain:

- `IE::AlignedChannelsOpModel::getInputChannelAlignment`
  (NPU37XX/dialect/IE/interfaces/aligned_channels_ops.cpp:57-58, the
  model registered for NPU40XX by NPU40XX/interfaces_registry.cpp:38)
  returns 4 only when `inputC == 4 && filterIsConstOp`; the `inputC < 4`
  arms of the same function additionally require `!isFP16` (or the
  FP16_COMPRESSED_CONV constraint, default off) — an f16 conv never
  takes them. Alignment 4 routes the conv through
  NCECompressConvolutionOp: packed activation, `cm_sp_pattern =
  (1 << C_in) - 1`, layer1 bits (the golden's C_in = 4 case).
- Every other C_in returns `getAlignment(f16) = 16`, so the
  ExpandActivationChannels pass (IE/transforms/passes/
  expand_activation_channels.cpp, `generalRewrite` -> `IE::paddingChannel`)
  pads the input tensor to 16 channels; by bufferization time
  `inputShape[C] == 16`, so bufferize_vpu_nce_ops_interface.cpp:485-490
  computes no pattern and the conv emits dense descriptors.

Method: **compiler-as-oracle.** The real driver compiler
(`intel-driver-compiler-npu` .deb from the linux-npu-driver v1.39.1
release — `libopenvino_intel_npu_compiler_loader.so`, compiler id
fb82376a2ea = the npu_compiler checkout this derivation cites) was
driven directly through the vcl C ABI (vclCompilerCreate with the LNL
deviceID 0x643E -> NPU4000; vclExecutableCreate fed an OV-IR
xml+bin in the driver's `modelIRData` format — the header is
`{vcl_version_info_t = NPU_COMPILER_VERSION (8.5); u32 numElements = 2;
u64 xmlSize; xml; u64 weightsSize; bin}`, from
xml_deserializer.cpp:76-160). The blobs for C_in in
{1,2,3,4,5,6,7,8,9,10,12,15,16} (3x3 pad-1 8x8 f16, 16 out) all carry
the dense conv descriptors (z_config = 0x80000000, no layer1 bits,
tensor_size_z = 16, workload_size_z = 16, weight_size = KY*KX*16,
z-padded per-cluster activation regions — 1024 B = 4 rows x 8 pos x 32 B)
except C_in = 4, which carries pattern 0xF + the layer1 bits. The
decoded 8-channel conv invariant/variant are pinned as fixtures
(`src/dpu_zgroup_oracle_c8_{invariant,variant}.bin`,
`zgroup_oracle_c8_fixture` test).

The old delta-probe mystery (C_in = 8, pattern 0xFF, the IDU's z-group
stepper associating one 8-B fetch with three MPE weight slots) was an
artifact: the generator FORCED `pattern = (1 << C_in) - 1` for all
C_in < 16 (the pre-2026 reading of bufferize:485-490, which only ever
fires when the input tensor still has C < 16 at bufferization — never
the case for 4 < C_in < 16 f16). The hardware was fed a format the
compiler never emits.

Envelope: C_in is now unconstrained in 1..=16 (any count; 4 compresses,
the rest expand), and multiples of 16 above that. C_in > 16
non-multiples of 16 are rejected by the ONNX front-end (the z-line
layout for C_in > 16 is a multi-line-per-position form this generator
has not validated).

## What is NOT generalized

The compiler-inserted **eltwise reorder pair** (NCHW → cm-compressed NHWC)
is reproduced byte-exactly for the golden shape only. Its generalization
needs the VPUIP `Reorder`/`PermuteQuantize` lowering (the ODU-permutation
layout algebra above is derived and documented, but the full eltwise
config — `act_offset[1..3]` operand staging, `elop_scale`, the output
permutation — has degrees of freedom I could only pin by example). The
generator's parameterized path instead declares the network input in the
conv's native packed-NHWC layout (the metadata strides describe it), which
removes the need for the reorder; generalizing the eltwise is the main
remaining integration task for arbitrary ONNX NCHW inputs.

## The PPE post-op (fused Relu)

Relu after a conv is a PPE post-op — the npu_compiler never emits a
standalone Relu after an NCE conv. The chain, field by field:

1. `IE::attributizePostOp` maps `IE::ReLUOp` → `IE::ReluAttr`
   (`src/dialect/IE/IR/ops_interfaces.cpp:186-194`).
2. `PpeFactory::callback<IE::ReluAttr>` sets `PPEMode::LRELU` for
   non-quantized output (`src/NPU37XX/dialect/VPU/impl/ppe_factory.cpp:
   199-215`; PPEMode is a COMPILER-level enum, attributes.td:248-293 —
   LRELU=13 — not a 40XX register value).
3. `evalPPETasks` zeroes the FP negative slope for LRELU/LRELUX:
   `fpPreluAlpha = -0.0f` (`expand_dpu_config_invariant_ppe.cpp:448-452`
   — the -0.0 makes negative data scale to POSITIVE zero in f32,
   0x00000000, not negative zero).
4. `configurePPE` FP_FP case (:243-258): the FP add/mult pipeline is
   ACTIVE (PPEBypassMode::OFF) — the KG weight table's word 2 (scale
   1.0) and word 3 (bias) feed it — and `bypassPPEInt = true`.
   `configureFpPPE` (:96-100) copies the alpha into
   `scaleMult.preluAlpha` (CONV gets no static fp bias/scale — only
   ELTWISE/AVEPOOL/MAXPOOL do, :88-94).
5. `lowerToRegPPEFpScalePreluMultOp` (lower_to_registers.hpp:493-497):
   `ppe_fp_prelu_en = 1` (ppe_fp_cfg bit 5) + `ppe_fp_prelu` = the f32
   bits of -0.0 (0x80000000).

In OUR invariant registers the delta is EXACTLY two bytes: `ppe_fp_cfg`
0x1 → 0x21 and `ppe_fp_prelu` 0 → 0x80000000 (proven on hardware,
bit-exact vs the Relu'd CPU reference — the chain+relu fixture pins the
same 2-byte diff inside the emitted blob).

What does NOT change (each with the reason):

- `ppe_prelu` (prelu_mult) stays mult=1: the int-side preluMult=0
  zeroing (:188-192) sits inside the `else` of the `bypassPPEInt`
  check — NOT executed for FP_FP (bypassPPEInt=true, :163-166/:245), so
  the int prelu keeps its default 1 (it belongs to the quantized
  INT_INT/INT_FP use cases).
- `ppe_misc.ppe_mode` (2 bits) is a VPU50XX+ register field
  (vpu_nce_hw_40xx.h:248 marks it "(VPU50XX+ only)") — never written on
  40XX.
- **`ppe_fp_scale` resolution** (the statically-ambiguous 0x3f000000 =
  0.5 the golden decode left open): for CONV tasks
  `configureFpPPE` never sets `scaleMult.scaleStatic` (only
  ELTWISE/AVEPOOL/MAXPOOL do, :88-94), so `PPEFpScalePreluMultOp` takes
  the weights-TABLE operand and the lowering writes
  `ppe_fp_scale_override = 0` (lower_to_registers.hpp:485-487) — the FP
  scale/bias are read from the KG weight table's words 2/3 at runtime.
  The golden ELTWISE's 0x3f00_0000 is `fpScaleData` of the ELTWISE
  class (a quant-driven static scale), never a CONV field. The golden
  CONV invariant carries ppe_fp_scale = 0 (unused) and so does every
  generated conv, Relu or not.

The CPU reference models the same pipeline order: f32 accumulate →
bias (KG word 3) in f32 → `max(0, x)` (the -0.0 negative slope: x < 0
→ +0.0) → the single f16 convert+clamp. Under the x<0 comparator
semantics a numerically-negative -0.0 input passes through unclamped on
both sides (the reference's `biased < 0.0` is false for -0.0).

## Multi-conv graph chaining (stage 11)



`build_dpu_blob_gen_data(&[DpuConvSpec], ..)` compiles a CHAIN of N convs
into one blob. The topology is the generalization of the golden blob's own
two-task dataflow (docs/dpu-golden-decode.md, "Work items and barriers" —
the only hardware-proven multi-task chaining example); every design choice
below cites it.

### The CMX plan (first-fit bump over the golden's layout rules)

`DpuCmxPlan::for_chain` allocates, after the golden map's last buffer
(0x40218540), 64-B-aligned regions in order: conv0's activation region
(DMA'd from DDR: user input + zero pad), then per conv j: the ODU output
region, the KG table, and the KG data. The npu_compiler's own planner
allocates CMX with liveness-based reuse (VPUIP/allocate_buffers.cpp);
this family has no exploitable lifetime overlap (every intermediate is
consumed exactly once, immediately after production), so a bump allocator
is used and documented instead. Two layout rules matter for chains:

- **ODU region extent is the Z-PADDED output**, `out_h*out_w*
  align16(C_out)*2` bytes — not the packed `out_bytes()` the result DMA
  gathers. (Pre-stage11 the single-conv plan allocated the packed size;
  harmless for every hardware-validated shape — their ODU writes stayed
  inside the 64-B minimum — but a C_out<16 conv with a >2x2 output would
  have written past the region into the KG table. Fixed with
  `DpuConvSpec::odu_region_bytes()`; validated-shape plans are unchanged,
  byte-for-byte.)
- **conv j>0's activation IS conv (j-1)'s ODU region** (`act_addr` =
  the previous `odu_out_addr`): the intermediate never leaves CMX. This
  is exactly valid when the intermediate's channel count is a multiple
  of 16 — the ODU writes z-padded `[H][W][align16(C)]` lines and the
  next conv's dense IDU (C_in a multiple of 16) reads the same z-line
  layout (the "Hardware-validated activation formats" section). The
  compile-time envelope therefore REJECTS non-multiple-of-16
  intermediates (a packed cm-compressed intermediate would need an
  eltwise reorder task — not compiled).

### The barrier dataflow

Virtual barrier ids (identity real-id map), N convs:

```
b0  tick (d2)                    -> consumed by the input DMA d3;
                                   managedBarrier[0] enqueues the DPU
                                   work item (work_item_idx=2,
                                   enqueue_count=1)
b1  d3 + d4 + N KG-data + N KG-table DMAs (2+2N producers)
                                  -> consumed by conv0's variant
b(2+j) conv j's variant (pbarrier) -> consumed by conv j+1's variant
                                      (or the result DMA e0 for the
                                      last conv)
b(N+2) e0 (terminal, consumer_count=0) = final_barrier
```

`task_configs` (= the `program.managedBarrier` section) is indexed by
virtual barrier id (vpu_nnrt_wlm.h:353-358), so its count and the
`initial_barriers` list are both N+3. The template is the golden's
barrier table: its b0 enqueues the DPU + shave work items
(`managedBarrier[0].work_item_idx = 2, enqueue_count = 2`), and its
chained variants carry per-variant cbarrier/pbarrier (var1 waits b2, a
DMA-produced barrier that only fires after var0 completed).

### The work-item schedule

ONE DPU work item carries all N variants, chained via
`var_cfg.next_sram_job` (var j points at variant slot j+1's CMX address,
the last terminates) — the golden's own mechanism for its eltwise→conv
pair (dpu.cpp:267-272; the DPU fetches the next SRAM job on completion
and honors each variant's own barrier masks). This is chosen over N
work items deliberately: variants execute in program order inside the
engine (conv j before conv j+1 — no cross-engine deadlock is possible),
while N separately-enqueued work items could schedule conv j+1's variant
before conv j's, blocking the queue on a barrier the blocked variant
itself must eventually produce. `bootstrap_workitems_count` stays 2
(both DMA lists start immediately; the DPU work item is barrier-enqueued
by b0).

### Chained bias

Each conv carries its own KG weight table with the per-output-channel
bias in descriptor word 3 (the stage10-integrate mechanism, unchanged);
hardware-verified through a 3-conv chain with bias on every conv
(conv_chain.onnx, 288/288 outputs bit-exact vs the chained CPU
reference).

## The MAXPOOL task (stage11-maxpool)

ONNX MaxPool is `max` over the window — not expressible as a convolution
(sum), so no strided-conv trick or PPE fusion exists for it. The NPU40XX
answer is a dedicated DPU task class (docs/real-models.md §5):
`VPUIP::NCETaskType::MAXPOOL = 2` (VPUIP/attributes.td:62-77). The field
derivations, every one cross-checked against the REAL compiler's blob
for the exact conv-relu-pool-conv topology (the compiler-as-oracle
harness of the zgroup stage, `/tmp/opencode/zoracle_pool`):

| field | value | source |
|---|---|---|
| `tensor_mode.workload_operation` (bits 14-15) | `0b10` | lowerToRegIDUWorkloadCfgOp MAXPOOL arm, lower_to_registers.hpp:366-367 — this is what selects the MPE max reduction |
| `tensor_mode.dw_input` (bit 12) | 1 | same arm, :368 |
| `tensor_mode.zm_input`, `stride` | unchanged from CONV | :369, :371 |
| `kernel_pad_cfg.wt_dense` (bit 16) | 0 | configureWeights forces wtSparse for MAXPOOL (expand_dpu_config_invariant_idu.cpp:131) -> lowerToRegCommonIDUWeightsOp writes !wtSparse (:276) |
| `kernel_pad_cfg.dw_wt_sp_ins` (bit 22) | 1 | lowerToRegIDUWorkloadCfgOp :370 |
| `elops_wload.pool_wt_rd_dis` (bit 26) | 1 | :369 — the pool reads no weight data |
| `base_offset_b.dw_3x3s1_opt_dis` (bit 25 — after base_offset2:9 \| base_offset3:9 \| dw_opt_offset:6 \| dw_opt_en:1, vpu_nce_hw_40xx.h:123-132) | 1 | configureDepthWiseCfg "Must be set = 1 (true) for MAXPOOL ops" (expand_dpu_config_invariant_idu.cpp:236-240). NOTE: the bit position is 25, not the 29 a naive union read suggests — pinned against the oracle blob (`base_offset_b = 0x02000000`) |
| `wt_offset` | the pool's INPUT activation address | the register layer still emits the wt_offset reloc for MAXPOOL with the input buffer as source and addend 0 ("wt_offset needs to be set even if there is no weights operand in MAXPOOL", NPUReg40XX/ops/dpu.cpp:112-115, "Using input as source just as a placeholder"). The real blob's static field reads 0 only because it is relocation-patched at load time |
| `ppe_fp_cfg` | `1 << 3` (ppe_fp_bypass) | the oracle pool invariant (0x8); configureFpPPE's MAXPOOL arm (expand_dpu_config_invariant_ppe.cpp:96-99) never fires under the bypass — pooling copies f16 bits, nothing to convert |
| `ppe_misc`, `ppe_fp_scale` | 0 | same (no f16 clamp, no static fp scale) |
| `wmode`/`amode` | FP16 (0) | configureWeights: wMode = getBaseType(INPUT type) for MAXPOOL (expand_dpu_config_invariant_idu.cpp:118-120) |
| variant `weight_size` | `KY*KX*inSizeZ` | buildIDUWeightSet MAXPOOL arm (expand_dpu_config_variant_idu.cpp:60-62) |
| variant `weight_num` | `align16(outSizeZ)` | same :41 |
| variant `weight_start` | 0 | no weight table (weightStart stays 0 when !hasWeightTable, :31-40) |
| `z_config` | dense (no cm pattern) | pooling never compresses: the MaxPool channel alignment is getAlignment(f16) = 16 (aligned_channels_ops.cpp:82 — the non-Conv arm) |

Kernel/stride/pad fields carry the pool geometry exactly like a conv
(NCEMaxPoolOp::isSupported reuses NCEInvariant::isAttrsSupported,
nce_max_pool.cpp:104-108) — the same 4-bit kernel / 3-bit stride / pad
envelope. The `dw3x3s1OptDisable` name refers to the depthwise-CONV
3x3-stride-1 fast path being disabled, NOT a restriction on pool
windows: 3x3-s2/3x3-s3 pools (MNIST's second pool) are plain
kernel_x/kernel_y values and register-supported.

**Supported pool geometries** (derived + probed): any unpadded window
1x1..=15x15 with strides 1..=8 on 16-channel z-line activations.
PADDED pools are rejected at lowering: the IDU inserts ZERO pad data
(no pad-value field is written — lowerToRegIDUPaddingOp:821-827 writes
only the counts) and a zero would win the max against negative data;
the npu_compiler's own workaround is a slice+concat edge replication
(handle_large_kernels.cpp:578-611, "to avoid accuracy issue"), not
compiled here.

**Channel constraint**: a pool's input (the producing conv's ODU output)
must be a multiple of 16 — the same z-line chaining contract as conv
chaining (NCEMaxPoolOp's channel alignment is 16,
aligned_channels_ops.cpp:82).

### Per-layer DPU work items

Stage11-maxpool restructured the chain emitter: **one DPU work item per
layer** instead of a single next_sram_job-chained variant list. All N
work items are enqueued at the tick (the golden blob's own pattern:
`managedBarrier[0]` carries `work_item_idx = 2, enqueue_count = n`; the
golden's entry enqueues its DPU + shave with count 2), and each layer's
variant waits its own data barrier (layer 0 waits b1 = inputs + weights;
layer j waits b(2+j-1) = layer j-1's post). Variants live at 64-B-aligned
slots (`slot_off(j) = align64(224*j)`) because a DPU work item's
descriptor pointer must be 64-B aligned (the golden's wi[2] is; a 224-B
stride lands 32-mod-64 and the firmware ABORTS the job — probed).

This restructure is required for pools (see the blocker below:
conv-pool-pool chains are bit-exact with it, corrupt with the chained
form) and is bit-exact for pure-conv chains (conv_chain,
conv_chain_relu re-verified).

### The MAXPOOL -> CONV boundary (RESOLVED 2026-11-28, stage11-poolconv)

A CONV whose activation is a MaxPool's ODU output is bit-exact — the
recorded "stale bytes at the pool's completion barrier" was an EMITTER
BUG, not an engine visibility issue. Re-probed with the current emitter
(the per-layer DPU work items + the pool's wt_offset = its input
activation, both landed during the 2026-11-28 bisection), the
composition passes for every probed geometry: 8x8/12x12/16x16 inputs,
1x1 and 3x3 consuming convs, and the real-weights MNIST trunk below.

**The root cause**: `onnx::compile::emit_blob` zipped `model.convs`
with the LAYER-interleaved KG placement list ([conv0, pool-zero,
conv1, ...]) — a conv following a pool paired with the pool's ZERO
placement, so its weight table was copied to constant-section offset 0
(over the activation pad region) while its DPU descriptor pointed at
the planned CMX slot. The consuming conv read an unwritten weight
table: NaN/garbage, deterministic — exactly the recorded "stale bytes"
symptom. Every chain WITHOUT a mid-chain pool zipped correctly, which
is why Conv->Conv, Conv->Pool and pool-at-tail were all bit-exact.
Fix: the copy loop pairs convs with the conv-only placements.

**The re-probe vehicle** (examples/poolchain.rs — the chain emitter
driven directly, bypassing the front-end rejection) passed on hardware
from its first correct-reference run. Its own first run FAILED with
deterministic garbage: the vehicle's CPU reference numbered the
consuming conv's weight layer without counting the pool layer — the
same class of harness bug that best explains the 2026-11-28 bisection's
residual "still failing" observations on top of the pre-fix emitter.

**The compiler-as-oracle differential** (the real compiler's
conv-relu-pool-conv blob, both 3x3- and 1x1-consuming geometries,
emitted via /tmp/opencode/zoracle_pool*.cpp through the vcl C ABI —
the method of the zgroup stage): the decoded oracle structure, for the
record — none of it was needed for the fix, but every delta is now
identified:

| structure | the oracle's choice | verdict |
|---|---|---|
| work items | ONE DPU work item per CLUSTER (4), each carrying ALL variants chained via next_sram_job; per-cluster task lists in per-cluster CMX (0x4020/0x4040/0x4080/0x4100 + weights at 0x41e0) | a data-parallel split; our single-cluster per-layer work items are equally valid (the oracle's own pool->conv handoff is the same direct ODU-region read ours is) |
| head task | an ELTWISE reorder (NCHW input -> z-lines, ODU permutation 2) | the NCHW-input path; our metadata-strides NHWC input declaration removes the need (documented since stage 9) |
| DMA round-trip | eltwise output -> DMA -> conv0's activation region (through a vb3/vb4 barrier pair) | input staging, not at the pool boundary |
| pool->conv1 handoff | conv1's act_offset = the pool's odu_ac_base DIRECTLY (0x18000 per cluster), no DMA between | **the same structure ours uses — direct ODU->IDU consumption is legal** |
| barrier graph | cross-cluster joins (pool waits ALL clusters' conv0 posts; conv1 waits ALL pools) | a consequence of the 4-way split, not a visibility mechanism |
| swizzle keys | activation swizzling ON for DPU->DPU-consumed buffers (ODU swizzle key 5 + consumer IDU act swizzle key 5, 32-KB-aligned buffers — Swizzling::activationBufferSwizzling, SWIZZLING_KEY_5) | a CMX bank-distribution performance feature (canSwizzleActivation: buffers consumed only by NCE tasks); correctness-neutral — our unswizzled chains are bit-exact |
| halo regions | the 3x3-consuming oracle's pool variant carries halo_region[0] (tile_select 2, target_width 4, rect (0,0)-(3,0)) — the cross-cluster output replication; the 1x1-consuming oracle carries NONE | multi-cluster machinery only; not present when the consumer is 1x1 |
| invariant tail group/mask | "deprecated_pad" = the task's own 8-bit-reduced wait mask, (mask << 8) \| group (reduceWaitMaskTo8bit, ELF/utils/utils.cpp:188-204) — the oracle carries 0x8001/0x1001/0x801/0x401 for its eltwise/conv0/pool/conv1 real-waits 7/4/3/2, and the golden's 0x201/0x401 pair is the same rule | NOW IMPLEMENTED in the emitter (per task, computed from the wait mask) — the old residue-table reading ("a legacy emitters' artifact, cloned") was wrong: it is a deterministic compiler computation |

**Gates** (all on /dev/accel/accel0): `compile conv_relu_pool_conv.onnx
--exec` 256/256 bit-exact; `compile mnist_conv_trunk_16x16.onnx --exec`
1024/1024 (conv1->relu->pool1->conv2->relu, REAL trained weights —
the deepest real-model prefix yet, four ops); `compile
mnist_conv_trunk_full_16x16.onnx --exec` 64/64 (the COMPLETE MNIST conv
trunk, five ops, + pool2 3x3 s3); every prior fixture re-verified.

## Output tiling / workload_split (stage11-tiling)

The stage's mission lifted the recorded "per-conv output tile <= 16x16"
envelope. The derivation DISSOLVED the cap rather than implementing
around it — both halves below are hardware-proven on
/dev/accel/accel0.

### The 16x16 cap was a misreading

CUBOID_16x16 (the MPE mode every CONV is forced into,
workload_split_utils.cpp:164,412) is the MPE's internal processing
granularity — NTH=4/NTW=4/NTK=4 (expand_dpu_config_variant_idu.cpp:
133-134) — NOT a bound on the workload's H/W extents. Those are 14-bit
register fields (workload_size_x/y, vpu_nce_hw_40xx.h:388-395). Two
independent proofs:

1. **Compiler-as-oracle** (the zgroup-stage method: the real v1.39.1
   driver compiler, `libopenvino_intel_npu_compiler_loader.so`, driven
   through the vcl C ABI with device tile_count=1 — single cluster):
   a 16->16ch 3x3 pad-1 **28x28** conv emits ONE variant with
   `workload_size0 = 28 | 28<<14` and `te_end = (27, 27, 15)` — a
   single 28x28 workload, no tiling at all. At 64x64 and 128x128 it
   still emits ONE workload. At 224x224 it finally splits — over **H
   only**, into six slabs of 37-40 output rows, each **224 wide**.
   W is never split in any compiler blob.
2. **Hardware probes** (this stage, `zeolite exec-dpu-gen` with
   `ZEOLITE_DPU_GEN_SZ=HxW`): single workloads are bit-exact at
   28x28, 128x128, 512x16, 16x512, 224x16 and 320x16. The failures at
   160x160 / 1550x16 / 520x256 are CMX-region overflows (the plan
   writes past the workspace), not workload-extent limits.

The emitter therefore keeps ONE workload per layer for every output
that fits the per-workload extent — now `MAX_WORKLOAD_DIM = 512`
(hardware-proven; the real compiler's own single-workload ceiling on
one cluster is 128x128, and its slabs beyond are 224-wide) — with the
front-end's CMX budget check as the real bound.

### The tiling rules (what the compiler actually does when it tiles)

Derived from the 224x224 single-cluster oracle blob
(`/tmp/opencode/zoracle_sc`, six H-slabs) + the sources:

| rule | value | source |
|---|---|---|
| split dims | H only; W never split (rejected above the extent at lowering) | the oracle blob; no compiler blob splits W |
| slab sizes | `max = alignValUp(divUp(H, n), 16)`, `n = divUp(H, max)`, last slab = remainder | createWorkloadSplitOverHW, dpu_tiler.cpp:92-117 |
| per-slab invariant | ONE per slab: `tensor_size0` = the slab's input window, `te_dim` = the slab's output buffer, own `act_offset`/`odu_ac_base` | the oracle's six invariants (ts0 y = 39/40/38, te_dim y = 37/36) |
| slab placement | BUFFER OFFSET (act/odu bases at the slab's first row), `workload_start = 0` and `te_beg = 0` in EVERY slab, `te_end` slab-local | the oracle: all six variants carry start 0 / te_beg 0 |
| per-slab pads | up/down from `inputForOutputDim` (interior slabs 0; first slab carries pad_top, last pad_bottom); left/right = the layer's pads on every slab | backInferPadsTile, workload_split_utils.cpp:233-237 -> core/tiling.cpp:2293-2338 |
| chaining | slabs chain via `next_sram_job` inside ONE DPU work item; `invar_lptr_force` (var_cfg bit 14) on EVERY variant; `workload_odu_auto_upd` (dpu_cfg bit 8) on NONE | the oracle's 9-variant chain; dpu.cpp:267-272; dpu_variant_rewriter.cpp:75,77 |
| barriers | per-slab wait barriers in the oracle (each slab's input DMAs); with our shared input buffer, every slab waits the layer's data barrier (managed consumer count = slab count) and posts the layer's post barrier (producer count = slab count) | the oracle's per-slab cb masks; our b1 already has multi-producer counts |
| variant budget | 16 per task on NPU40XX (the SplitLargeInvariants threshold; the HW ceiling is 64/invariant) | split_large_invariants.cpp:26-33; dpu_variant_invariant_constraint.hpp:13 |

**The negative result this stage paid for** (recorded so it is never
retried): the first implementation placed tiles by DESCRIPTOR
COORDINATES — one shared invariant with full-tensor tensor_size/te_dim,
per-tile `workload_start`/`te_beg`, first-variant-waits/last-posts
(the lowerToRegBarrierCfgOpWithDPUVariantParent rule,
lower_to_registers.hpp:1006-1042, which turned out to apply to ONE
invariant's variant group, not to slab chains). That emission
deterministically aborts the job (status 256) or hangs — the hardware
does not place workload data by those coordinates. The re-probe with
`te_beg = 0` "passing" once was a race artifact, not a placement
mechanism. The oracle decode above is what dissolved it: per-slab
invariants with buffer-offset placement.

MAXPOOL slabs do NOT chain: hardware-probed 2026-11-28 (stage11-maxpool),
a MAXPOOL variant inside a >=3-variant next_sram_job chain corrupts its
input region — a tiled pool emits one single-variant work item PER slab,
all posting the layer barrier.

### Gates (all on /dev/accel/accel0)

- `compile mnist_conv1_relu_28x28.onnx --exec` — **6272/6272 bit-exact**
  (MNIST conv1 + Relu, REAL trained weights, the model's FULL 28x28
  input — the extraction the 16x16 crop existed to avoid).
- `compile mnist_conv_trunk_full_28x28.onnx --exec` — **256/256
  bit-exact** (the COMPLETE MNIST conv trunk at full size:
  conv1 -> relu -> pool1 (14x14) -> conv2 -> relu -> pool2 (3x3 s3,
  4x4) — the model's real geometry, five ops).
- Slab chains: `exec-dpu-gen` at 520x16 (2 slabs) and 1034x16 / 2092x8
  (3 slabs) bit-exact — the chained-slab emission is hardware-proven
  beyond the single-workload extent.
- No regression: every prior compile fixture (16x16 crops included,
  same acceptance), exec/exec-dpu/exec-dpu-gen/exec-dpu-zgroup/
  exec-shave/copy/copy2/copy3, `zeolite blob` sha256 unchanged
  (795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96).
- 292 tests green (287 + 5 new: the slab-split table, the per-slab
  invariant/variant fields, the tall-model slab/barrier emission, the
  two full-size fixtures); fmt clean.

## The NCE MatMul (stage12-matmul)

**The question**: what does the REAL compiler do with a classifier-head
MatMul (`Reshape([1,16,4,4] -> [1,256]) -> MatMul([256,10]) -> Add`) on
NPU4000? `VPU::NCEMatMulOp` is the one op NOT forced to
`CUBOID_16x16` (workload_split_utils.cpp:164,412 — it keeps its own
mpeMode), it has its own DPU task lowering, and `isNCEMatMulSupported`
(nce_matmul_utils.cpp:28-53) requires GNHWC 5D inputs and
`groups >= clusters` — all of which made "routes elsewhere" (SHAVE act
kernel — `sw_runtime_kernels/kernels/prebuild/act_shave_bin/
matmul.4000xx.elf` exists — or a conv decomposition) a real
possibility for a G=1, [1,256]x[256,10] GEMV.

**The oracle** (the zgroup-stage method: the v1.39.1 driver compiler
through the vcl C ABI, LNL device 0x643E, `/tmp/opencode/zoracle_mm`,
blobs `zmm_head0/1/trunk.blob`): **the head MatMul lowers to an
ALL-DPU blob — there are NO SHAVE sections at all.** Both the bare
head ([1,256]x[256,10], with and without the Add) and the full
conv-relu-pool-reshape-matmul-add topology emit `task.dpu.*` +
`task.dma.*` sections only. The head task, decoded (the full-model
blob's task [3], identical in all four per-cluster unrolls; the
head-only blob pins the same bytes — fixtures
`src/dpu_matmul_oracle_{invariant,variant}.bin`,
`matmul_oracle_head_fixture` test):

| field | the oracle's value | reading |
|---|---|---|
| `tensor_size0` | x=1, y=1 | a 1x1 SPATIAL tensor |
| `tensor_size1` | z = 256 = K | the GEMV as a 1x1-conv over K "channels" — `MatMulToNCE`'s "trivial 1x1 convolution" (convert_IE_to_VPU_NCE.cpp:458-479, the 5D GHNWC/GNHWC transposes) |
| `z_config` | 0x80000000 | dense z-lines, no cm compression (C=256) |
| variant `workload_size0/1` | 1x1, z=256 | one workload, whole output |
| variant `weight_size` | 256 = K | KG data extent = 1x1 kernel x IC_stored |
| variant `weight_num` | 16 = align16(10) | the conv rule verbatim |
| variant `offset_addr` nthw_ntk | 3 (`IDU_NTHW_NTK_16_4`) | **CUBOID_16x16** — even keeping its own mpeMode, the real compiler picks the conv cuboid at this shape |
| invariant `odu_cfg` | 0x06020004 | dtype FP16, write_ac, MODE_DENSE, NTHW_16 — the golden CONV's own odu_cfg |
| PPE block | fp_convert=1, f16 clamp, scale 1.0 | the conv PPE FP pipeline; the Add's bias rides the KG weight-table word 3 (the attributizePostOp fusion) |
| `var_cfg` | invar_lptr_force, no chain | one variant per invariant |
| clusters | 4 unrolls, per-cluster CMX invariants (0x4020/0x4040/0x4080/0x4100_66a0), identical descriptors | the small-G duplicate-over-clusters schedule (the `groups >= clusters` check governs the split-over-group strategy, not the fallback) |

So: **"NCE MatMul" at head scale IS a 1x1 CONV task.** No new MPE mode,
no new weight-table format (the KG table is the conv table: 16-B
descriptors, scale word, bias word), no new tiling (a single 1x1
workload).

**Our framing** (the implementation, `--npu-head`): instead of the
oracle's 1x1-kernel x Z=K view (which would exercise the
multi-line-per-position z-line form — 16 consecutive 32-B lines per
position — a layout this emitter has not validated), the head GEMV is
emitted as a **KY=H x KX=W kernel CONV over the trunk tail's own
[H][W][C] z-lines**: C_in = C (a multiple of 16 — the chaining
contract), C_out = N, pads 0, strides 1, output 1x1. The identity:

```
conv out[n] = Σ_{i,ky,kx} W'[n][i][ky][kx] · act[ky][kx][i]
            = Σ_k W[n][k] · x[k]        (x NCHW-flat, k = i·(H·W) + ky·W + kx)
  with W'[n][i][ky][kx] := W[n][ i·(H·W) + ky·W + kx ]
```

i.e. the [K,N] MatMul initializer read as [C,H,W,N] and transposed to
OIYX (`lower_npu_head_layer`) — the KG data extent is IDENTICAL to the
oracle's (K weights per output: weight_size = 4·4·16 = 256 = K,
weight_num = align16(10) = 16). Every mechanic is the
already-hardware-proven set: the C_in = multiple-of-16 dense z-line
path, the pool→conv ODU-region boundary (stage11-poolconv), C_out < 16
zero-pad (weight_num 16, tail KGs zero), the KG bias word (the Add),
and the e0 output-gather at align16(C_out)·2 (20 B to DDR). The
Oracle's framing and ours differ only in which identical-valued view of
the same 256-element reduction the descriptors describe.

**Envelope**: the head lowers onto the NPU exactly when the trunk tail
has C a multiple of 16 (or exactly 4) and H, W ≤ 15 (4-bit kernel
extents); anything else is a named rejection pointing at the host head.

**Gates** (all on /dev/accel/accel0): `compile mnist_full_28x28.onnx
--exec --npu-head` — job status 0, 10/10 logits BIT-EXACT vs the
head-conv CPU reference (pseudorandom input), max |logit| delta 0.0035
vs the f32 GEMV reference (the single PPE f16 output rounding — one
ulp at |logit| ≈ 10), prediction MATCH; `--image 0-31` — 32/32
predictions agree with the CPU reference, 32/32 = 100% vs labels, 1
element-level ulp diff over 320 logits; `--image 0-200` — 200/200
agreement, 199/200 = 99.5%. Timing (debug build, 32 images): NPU
trunk+NPU head 0.904 ms/image vs NPU trunk + host head 0.911 + 0.076 =
0.987 ms/image — **the on-device head is free** (the head layer adds
nothing measurable to the trunk's runtime and removes the host GEMV +
the 512-B trunk readback; only the 20-B logits come back to DDR). The
host head remains the default (A/B: `--npu-head` opts in).

## The multi-line z MatMul (stage13-zk, LLM ladder rung 1)

The load-bearing increment between zeolite's conv chains and transformer
FFNs (docs/llm-npu-gap.md §3.1): a [1,K]x[K,N] GEMV at LLM widths
(K = 1536 / 8960, the Qwen-1.5B hidden and intermediate sizes). The
stage-12 framing read K as C_in×KY×KX of a conv — valid only for
K ≤ 225 (4-bit kernel extents). The z=K form removes the cap entirely.

### The oracle (the stage-12 compiler-as-oracle harness, /tmp/opencode/zoracle_mm)

Blobs for [1,K]x[K,N]+Add heads at (K,N) = (1536,64), (8960,64) and
(1536,8960), decoded field-by-field. Fixtures:
`src/dpu_matmul_k1536_oracle_{invariant,variant}.bin` (the K=1536 task).

| field | the oracle's value | rule |
|---|---|---|
| `tensor_size0` | x=1, y=1 | a 1x1 SPATIAL tensor — MatMulToNCE's "trivial 1x1 convolution" (convert_IE_to_VPU_NCE.cpp:458-479) |
| `tensor_size1.tensor_size_z` | **K** (0x600 = 1536) | the reduction axis rides z: K/16 consecutive 32-B z-lines at the one position (z is a 14-bit field — the register ceiling is 16383) |
| activation | dense z-minor, K f16 contiguous (2K bytes) | the two K=4480 partials' act regions sit exactly 0x2300 = 4480*2 apart |
| `workload_size0/1` | 1x1, z=K | one workload, whole output |
| `weight_size` | K | per output channel |
| `weight_num` | align16(N) | the conv rule verbatim |
| KG data | [o][K] dense, entry stride K*2, data_offset relative to wt_offset | entries step 0xC00 = 1536*2 |
| `kernel_pad_cfg` | **0x40218220 — the CONV value verbatim** | 1x1 kernel, act_dense, wt_dense, dynamic_bw_en, rst_ctxt. The multi-line z MatMul needs NO kernel_pad_cfg delta vs a conv (an earlier reading of this table's decode — dynamic_bw_en clear — was wrong; the K=256 N=10 head blob's 0x40208220, wt_dense clear, is small-N sparsity residue) |
| `te_dim0` | y=0, z=align16(N)-1 | the FULL output tensor extent |
| variant `te_beg/te_end` z | the task's own output-channel slice | the oracle splits N over its 4 clusters (weight_num 16 each, te_beg z = 16c); our single-cluster task computes all N (te_beg 0, te_end z = align16(N)-1) |
| ODU / PPE | the conv FP_FP pipeline verbatim (odu_cfg 0x06020004, KG word 3 = the Add's bias) | no new classes |

**So the z=K MatMul IS a 1x1-conv in every register**: our
`DpuConvSpec` with task MatMul, kernel 1x1, in 1x1, c_in = K, c_out = N
emits the oracle's fields through the unmodified conv rules (the
`matmul_k1536_oracle_fixture` test pins every derived field against the
fixture bytes; the residue — pallet[0] = nvar_tag, halo_region[0],
wt_swizzle_key=5, no-profiling — is the oracle's multicluster/bank-
swizzle configuration, documented in the test).

### The K cap and the split

`VPU::NCEInvariant::VPU_DIMENSION_LIMIT = 8192`
(nce_invariant.hpp:41) is the compiler's NCE dimension policy limit
(ensure_nce_ops_size_requirements splits any input dim over it;
IE/utils/matmul.cpp:159-164 refuses NCE matmuls beyond it). The register
fields themselves allow 16383. The oracle's own answer to K=8960: **TWO
z=4480 partial tasks + ONE ELTWISE add** (`zmm_k8960_n64.blob`):
two matmul invariants (tensor_size1 = 0x1180, act regions at the two
K-halves) whose ODU outputs are summed by an eltwise (z=N, elop_scale
a=b=1, ODU NTHW_8 dense) writing the final row. `DpuMatMulSpec::
k_chunks` reproduces the split (8960 → [4480, 4480]); at most TWO
partials ever occur (ceil(16383/8192) = 2), so one eltwise suffices.

### The eltwise add (the K-split combine), decoded from the oracle's task

| field | value | source |
|---|---|---|
| `tensor_start` | operand B, (addr>>4)&0xFFFF | dpu.cpp:56-66 — for ELTWISE the input reloc targets tensor_start (R_VPU_LO_21_RSHIFT_4), NOT act_offset[0] |
| `act_offset[0]` | **0 (never written for ELTWISE)** | the same arm; the oracle's combine task carries act0 = 0 verbatim |
| `act_offset[1..3]` | operand B (raw low-21) | the input reloc |
| `weight_start` (variant) | operand A, (addr>>4)&0xFFFF | dpu.cpp:242-249, the ELTWISE arm — operand A rides the WEIGHT pipeline |
| `wt_offset` | 0 — "shouldn't be set for ELTWISE" | dpu.cpp:113-115 (no reloc emitted) |
| `weight_size` / `weight_num` | operand A's ELEMENT count / z | the golden eltwise's 128/16 and the oracle's 64/64 — NOT the conv per-entry semantics |
| `elops_wload` / `elop_scale` | 1 / a=b=1 (0x00010001) | the identity add |
| `odu_cfg` | 0x04020004 — NTHW_8, dense, perm 0 | the eltwise CUBOID_8x16 class (the golden eltwise's own NTHW_8) |
| PPE | ppe_scale_ctrl=3, ppe_fp_scale=1.0f, f16 convert+clamp | the ELTWISE-class static FP scale (configureFpPPE:88-94) |
| topology | the eltwise CHAINS AFTER the last partial in the SAME DPU work item (next_sram_job) | the oracle's variant[1] → variant[2] chain; hardware-probed: as a SEPARATE work item the eltwise deterministically writes nothing (the first split emission failed exactly so — the fix was the chain + act0=0) |

### The chained pair + the CMX budget

`build_dpu_mm_blob(&[DpuMatMulSpec])` chains GEMM layers through
CMX-resident intermediates (layer j's activation IS layer j-1's output
region — both the ODU z-line write and the eltwise output are the dense
[1,1,Z] layout, so the chaining contract holds for any multiple-of-16
intermediate). **The real limiter is WEIGHTS, not K**: N*K*2 resident
bytes per GEMM against the 1440-KiB workspace (~1.36 MiB free after the
fixed map). The Qwen pair [1,1536]x[1536,8960] then [1,8960]x[8960,1536]
needs 27.5 MB per GEMM — 20x over. The emitter asserts the budget and
names the follow-up; the full-width pair needs the oracle's own answer:
per-chunk weight STREAMING through double-buffered KG slots with
barrier-gated re-fill DMAs + BARRIER REUSE (`zmm_k1536_n8960.blob` runs
14 streaming tasks on SEVENTEEN virtual barriers — VpuTaskBarrierMap::
next_same_id chains re-program physical barriers; our emitter uses the
identity one-shot map and would need ~2 ids per chunk). That is rung 1b,
spec'd by that blob.

### Gates (all on /dev/accel/accel0, `zeolite exec-dpu-mm`)

- **K=1536** (`ZEOLITE_MM_SPEC=1536x64`): [1,1536]x[1536,64] — 64/64
  outputs BIT-EXACT vs the CPU GEMV reference. First run, no fixes.
- **K=8960** (`ZEOLITE_MM_SPEC=8960x64`): [1,8960]x[8960,64] — the
  Qwen down-projection K, as 2x4480 partials + eltwise — 64/64 BIT-EXACT
  (after the eltwise chain fix above; the K=4480 single partial passes
  standalone, which localized the bug to the combine).
- **The chained pair** (`ZEOLITE_MM_PAIR=1536x208,208x1536`): up then
  down, the intermediate CMX-resident — 1536/1536 BIT-EXACT. N=208 is
  the largest CMX-resident intermediate (N=224 = 1.51 MB exceeds the
  workspace; the assert names the streaming follow-up).
- **Split + chain composition** (`ZEOLITE_MM_PAIR=64x192,192x64
  ZEOLITE_MM_SPLIT=96`): the SECOND layer K-split inside a chained pair
  — 64/64 BIT-EXACT.
- Numerics: the chained contract is pseudorandom DYADIC weights
  ([-8,8) x 2^-8) x integer inputs [-4,4) — every f32 partial sum exact
  (numerator < 2^24) AND inside f16 range through two compounded gain
  stages (the bare-integer contract overflows to inf at the second
  layer: 192*49152 = 9.4M > 65504; the first pair emission failed
  exactly there — ref NaN vs DPU +-65504 saturation).

### What rung 2 (the SHAVE params emitter) needs from these structures

- `DpuMatMulSpec { k, n }` + `k_chunks()` is the GEMM layer vocabulary;
  the FFN assembly (rung 5) is `[..., Swish, ...]` around these layers —
  Swish consumes/produces the SAME dense [1,1,Z] z-line CMX layout the
  matmul chain uses (the eltwise output and ODU regions), so the SHAVE
  task's MMIO descriptors can point at `MmLayerPlan::out_addr` regions
  directly and the barrier plan extends with one wait/post pair per
  kernel.
- The eltwise-add task (gen_eltwise_add_*) is ALSO the residual-add
  primitive rung 5 needs (attention output + residual), already
  hardware-proven at z up to 1536-wide rows via the pair gate.
- The K-split machinery is the template for any op whose internal
  extent exceeds 8192: partial tasks + a combining eltwise, chained in
  one work item.

## The streamed z MatMul — RUNG 1b (weight streaming, 2026-11-28)

**LANDED.** The rung-1 blocker — GEMMs whose N*K*2 resident bytes exceed
the ~1.36-MiB CMX workspace — dissolved by implementing the oracle's own
streaming schedule: `DpuMatMulSpec::stream = Some(chunk_n)` streams the
N axis in chunks through double-buffered KG data+table slot pairs, the
re-fill DMAs barrier-gated, the compute variants chained per chunk.
`build_ffn_blob` carries it (the chain builder; `build_dpu_mm_blob`
asserts it away). Gates (a)/(b)/(c) — the full-width FFN — all
bit-exact on /dev/accel/accel0.

### The oracle's schedule, decoded (zmm_k1536_n8960.blob)

The [1,1536]x[1536,8960] GEMM (27.5 MB of weights, 20x the workspace):

- **N chunking, not K**: 14 rounds of 640 outputs, each round split over
  the 4 clusters (160 outputs per cluster per round — weight_num = 0xa0,
  te z-slices of a 640-wide chunk buffer). Every task carries the FULL
  K = 1536 reduction (weight_size = 0x600); the KG data per cluster per
  chunk = 160 x 1536 x 2 = 480 KB.
- **Double-buffered slots**: KG data at CMX+0x20000 / +0x98000 (0x78000
  = 480 KB apart), KG tables at +0x110000 / +0x118000, ODU outputs at
  +0x18c00 / +0x19100 — chunk i+1's re-fill overlaps chunk i's compute.
- **The re-fill gating**: chunk f>=2's data re-fill WAITS the barrier
  posted by variant f-2 (the slot's previous reader); chunk f's table
  fill POSTS the barrier variant f waits; the output DMA e[f] waits
  chunk f's done barrier and PRODUCES chunk f+2's ready barrier (the
  ODU-slot reuse gate).
- **The fused barrier chain**: 17 virtual barriers, real ids 16..0
  DESCENDING — tick = 16, chunk-0-ready = 15, then "chunk f done" and
  "chunk f+1 ready" share ONE real id (variant f's post + chunk f+1's
  table fill both produce it — the producer counts merge), terminal =
  0. ~1 id per chunk + 3. All next_same_id = 0xFFFFFFFF — NO reuse at
  14 chunks.
- **Two DDR DMA engines** (lists 0.0 and 1.0) each serve 2 clusters;
  within a list, in-order execution means only one descriptor per cycle
  carries the explicit wait/post.

### Our implementation shape (single cluster)

- ONE SHARED double-buffered KG data+table slot pair per BLOB (sized to
  the chain max; layer j>0's chunk-0 data fill waits b_out(j-1) — the
  slots are free then). The oracle's per-cluster 2-MB CMX is not
  available to a single-cluster blob; our slot budget is the workspace
  minus the regions (the up-projection's chunk 160 x 1536 x 2 = 480 KB
  is the oracle's own number).
- ODU output by TE SLICE instead of the oracle's double-buffered ODU
  slots: each chunk's te_beg/te_end z address its within-pane slice of
  the output region (the oracle's own per-cluster N-slice mechanism),
  the region split into <=8192-wide PANES because the te z fields are
  13-bit (N=8960 = 2 panes x 4480 — exactly the oracle's chunk-buffer
  width). The intermediate never leaves CMX: the swish reads the
  streamed up-projection output directly.
- K-split + streaming compose: each partial te-slices its OWN out
  region, the eltwise combines them (the flat chunk chain runs across
  the partial boundary in one next_sram_job work item).

### Three hardware discoveries (all probed, all confirmed by the
compiler's own constants)

1. **THE DPU PROFILING-OVERFLOW FLOOR.** The profiling buffer is 1024 B
   at CMX 0x40218000 with 32 B written PER WORKLOAD
   (VPUIP/utils.hpp:44-45: HW_DPU_PROFILING_BUFFER_SIZE /
   HW_DPU_PROFILING_SIZE_BYTES_40XX — the constant the
   SplitLargeInvariants threshold derives from), and the writes
   CONTINUE PAST the buffer's 32 entries: a 50-workload chain corrupts
   the bump region from 0x18000 + 32*w. Symptom: a 50-chunk standalone
   stream's act region at 0x18600 was clobbered by workload 49's entry
   (chunks 49+ computed on the corrupted activation — deterministic,
   ~7 wrong chunks at 56; the same chain after a leading layer PASSED
   because its streamed act was layer 0's ODU region, not the 0x18600
   input). Fix: the bump cursor floors at
   max(0x18600, 0x18000 + align64(32 * workloads)).
2. **THE 96-ID BARRIER BUDGET.** 96 barriers bit-exact, 97 aborts the
   job (status 12) — exactly the compiler's model (barriersPerTile 16
   x 6 tiles, VPU::getPlatformCapabilities NPU4000 /
   VPUIP::getNumAvailableBarriers, utils.cpp:105-113). The 128-bit
   masks (VpuTaskBarrierDependency wait/post hi words, DmaBarrierCfg
   prod/cons upper words — vpu_nnrt_common.h:154-161,
   vpu_dma_hw_40xx.h:214-223) span the id space but the barrier RAM is
   96 deep. The streamed emission computes 128-bit masks.
3. **BARRIER REUSE via VpuTaskBarrierMap::next_same_id** — required
   beyond 96 virtual barriers, decoded from the REAL compiler's own
   >96-barrier blob (the compiler-as-oracle harness: 200 conv+swish
   stages = 404 virtual barriers on a 64-entry bootstrap,
   /tmp/opencode/zoracle_barr.cpp):
   - real(v) = v mod budget (the first `budget` virtuals carry
     distinct reals; the compiler permutes, we use identity);
   - next_same_id[v] = the next virtual on the same real in FIRING
     order (the compiler's chains step by the budget; ours by 92);
   - the bootstrap list = the FIRST `budget` virtual ids
     (add_bootstrap_barriers.cpp: one entry per physical id,
     initialized from its first config);
   - final_barrier = the VIRTUAL id (the oracle's is 403, its last).
   Our scheme keeps reals 0..3 DEDICATED (tick, b1, b_final, b_eout):
   e0's bootstrap-registered wait targets b_eout and the completion
   check targets b_final — both must land on their own config (a
   shared real deadlocks the job: the bootstrap wait consumes the
   wrong config's consumer slot and the chain never completes —
   probed as a 63-s hang). The reuse pool is reals 4..95.
- **The DMA engine does not block the list at a barrier-waiting
   descriptor** (probed: with only the table fill posting the chunk's
   ready barrier, chunk 49+ of a 50-chunk stream computed on an
   unfilled slot) — the chunk's DATA fill is also a producer of the
   ready barrier, making the weight arrival explicit.

### Gates (all on /dev/accel/accel0, bit-exact vs the CPU reference)

| gate | shape | result |
|---|---|---|
| (a) up-projection | [1,1536]x[1536,8960] @160 — 56 chunks, 2 te panes, 60 barriers | **8960/8960 BIT-EXACT**, ~9.2 ms NPU job |
| (b) down-projection | [1,8960]x[8960,1536] @64 — K-split 2x4480 + 48 streamed chunks, 53 barriers | **1536/1536 BIT-EXACT**, ~10.3 ms |
| (c) THE RUNG GATE: full-width FFN | up(1536->8960) -> Swish(8960) -> down(8960->1536), 111 barriers on the 96-id budget (15 reuses) | **1536/1536 BIT-EXACT**, ~11.7 ms one job |
| reuse ladder | 93/96/97/98/101/106-barrier chains, multi-layer + acts | all BIT-EXACT |

### The CMX budget at full width (gate c)

| region | bytes |
|---|---|
| KG data slot pair (shared, max chunk data = 64x4480x2) | 1,146,880 |
| KG table slot pair | 5,120 |
| act (the 1536 input) + up staging (8960) + swished (8960) | 38,912 |
| down partial out regions x2 + eltwise out | 9,216 |
| ODU slots, profiling floor headroom | ~1,000 |
| invariant list (105 x 352) + variant list (105 slots) | ~63,800 |
| **total** | **~1.26 MB of the 1.376-MiB free workspace (92%)** |

The full-width LAYER (the stretch) additionally needs the attention
block's regions (QKV windows, scores, live-weight tabs) and ~50 more
barriers — the virtual count (~160) exceeds the 128-bit mask space, so
the layer integration must extend the reuse mapping beyond two rounds
(real(v) = 4 + ((v-96) mod 92), chains stepping by 92) and graft the
streaming machinery into workload_layer.rs's own builder. The FFN at
full width (the rung gate) is landed; the layer integration is the
recorded follow-up.

## The native INT4 compressed-weight format (stage17-int4)

**The question**: what is the NPU40XX KG-table "compressed mode" for
int4 weights — which IR weight layouts (e.g. int4-gq: i4 + group
scales) map to which KG encodings, and how does the DPU expand int4
into MAC operands?

**Method — compiler-as-oracle** (the zgroup-stage harness pattern,
`/tmp/opencode/zoracle_i4.cpp`): the real driver compiler (v1.39.1,
`libopenvino_intel_npu_compiler_loader.so`, compiler id fb82376a2ea)
driven through the vcl C ABI (LNL 0x643E → NPU4000) on OV models
`Parameter f16 [1,16,8,8] → Conv(FQ(levels=16) weights, 3x3 pad 1) →
Result`, with u8 act/out FakeQuantize wrappers as the
weights-quantization retention trigger. Ten probe modes; the canonical
blob (per-tensor u4-zp8 weights, scale 2^-2) is pinned as the fixture
`src/kg_i4_oracle_m6.bin` and reproduced BYTE-EXACTLY by
`src/kg_i4.rs` (the `oracle_m6_fixture_byte_exact` test).

### The format (every rule double-pinned: source line + oracle bytes)

| piece | rule | source |
|---|---|---|
| register delta | **wmode = I4 (3), tensor_mode bits 0..3 — and NOTHING ELSE**: the oracle's i4 conv invariant differs from its f16 conv twin by EXACTLY the wmode nibble (0x03350800 → 0x03350803); amode stays FP16, mpe_cfg stays 0, kernel_pad_cfg/PPE/odu_cfg verbatim | VpuInputTensorDType::I4 = 0x03, vpu_nce_hw_40xx.h:563-575; lowerToRegCommonIDUWeightsOp, lower_to_registers.hpp:274-275 (getTensorMode :95-96) |
| MPE class | f16 activations × i4 weights is NATIVE: the MPE multiplies the f16 activation by the sign-extended i4 code; mpe_mode/mpe_cfg unchanged (the oracle carries 0) | VpuMpeActivationWeightDtype (vpu_nce_hw_40xx.h:578-588) exists for the weight side; the oracle's mpe_cfg = 0 |
| KG table entry | 16 B per OC, count = align16(OC): `{u32 data_ptr (16-B-aligned steps); u32 0x00FFFFFF; f32 scale; f32 bias}` | WEIGHT_TABLE_NUM_ELEMENTS_PER_OC = 4 (nce_invariant.hpp:27); getWeightsTable (nce_sparsity.cpp:235-250); SPARSITY_PTR_WHEN_NO_SPARSITY (nce_sparsity.hpp:30, masked nce_sparsity.cpp:179-183) |
| scale word | **f32 bits of the PER-TENSOR weight dequant scale** (f16 in/out: exactly wScale) — the oracle's word = 0x3E800000 (0.25) | getMultShiftFunc: rescale = wScale·inScale/outScale (nce_sparsity.hpp:96-104); arch37xx::getScale returns toHex(rescale) for FloatType inputs (nce_sparsity_converters.cpp:14-21; the NPU37XX/40XX factory, factories/nce_sparsity_converters.cpp:18-21) |
| bias word | f32 bits of **bias / wScale** — the compiler PRE-DIVIDES the bias by the weight scale before storing, i.e. the PPE FP pipeline applies the scale AFTER the bias add: out = (acc + bias/s)·s (the derived model — the hardware gate below confirms) | getBiasFunc's isFloat path (nce_sparsity.cpp:92-99) |
| KG data | per-OC set of IC·KY·KX i4 codes; set stride = **align16(ceil(elems/2))** bytes (the oracle: 144 elems → 72 → 80 B, ptr steps 0x50, 8-B zero tail) | VPU_WEIGHT_SET_BYTE_ALIGNMENT = 16 (nce_invariant.hpp:39); getAlignment(i4) = 32 elems (nce_invariant.cpp:135-137) |
| the code | **clamp(round((w − low)/step), 0, 15) − 8** — the u4 zp=8 asymmetric code shifted into two's-complement i4 | changeStorageTypeToI4 (convert_weights_to_i4.cpp:159-186: offset = (storageMax+1)/2 = 8) |
| the packing | 2 codes/byte in 16-channel kk-groups: the set is `[kk = 0..KY·KX][16 channels]`, byte m of each group holds channel **2m in the LOW nibble, 2m+1 in the HIGH** | derived from the oracle by permutation intersection over all 32 channels (uniquely pinned 144/144); NOTE: the OPPOSITE nibble order from Const's unpackSubByteData (convert_elem_type.cpp:30-55) — the NCE-facing packing is not the const-dialect unpack order |
| variant weight_size | IC·KY·KX ELEMENTS — unchanged from f16 (the oracle's i4 conv carries 0x90 = 144, same as f16) | buildIDUWeightSet's CONV rule |
| weight_num | align16(OC); OC<16 emits REAL tail entries stepping into zero data (the oracle's OC=8 blob: 16 entries, 16 sets) | nce_sparsity.cpp:142-153 + the mode-9 oracle |

### The envelope (oracle-probed negatives — recorded so they are not retried)

- **Per-channel weight scales are NOT supported**: a genuinely
  per-channel FQ (varying bounds, zp still 8, f16-exact power-of-two
  ranges) makes the compiler DEQUANTIZE the weights back to f16 (const
  grows to table + OC·IC·KY·KX·2, wmode = 0; harness modes 3/5/7).
  Only the per-tensor (or per-channel-UNIFORM, which canonicalizes to
  per-tensor) class keeps i4 on the wire. The KG table's per-OC scale
  word exists but the pipeline never emits a varying one for sub-byte
  weights.
- **IC must be a multiple of 16**: IC = 8 (the channel-expand case)
  also dequantizes to f16 (mode 8) — the 16-channel kk-group packing
  has no sub-16 form on this path.
- **f16 GROUP scales do not exist in this format**: the mission's
  "int4-gq" (i4 + per-group f16 scales) has no NPU40XX KG-table
  representation — the legacy table is per-tensor-scale only. (The
  NPU60XX "new weights table format" — separate scale/bias/zero-point
  tables, f8 scale classes — is a different architecture, out of
  scope here.)
- **The retention trigger in OV IR terms**: the quantized-weights FQ
  (u4, zp = 8, per-tensor) surviving the pipeline — which the harness
  only achieved with a u8 act FQ present. With bare f16 activations
  the SAME weights dequantize — and the mode-0 blob is then internally
  INCONSISTENT (wmode = 0 while the table ptrs step 80-B i4 sets; the
  mode-0 vs mode-2 blob diff is exactly the wmode byte). The sanctioned
  emission is the mode-6 class: wmode = I4 with i4 data. The probable
  explanation: the f16-out PPE path expects dequantized weights and
  the quantized-out path keeps them — recorded as a compiler-internal
  detail, not something the emitter needs to reproduce.

### What is implemented vs derived-only

- **Implemented** (`src/kg_i4.rs`, all host-side): the quantizer
  (`i4_code`), the set packer/unpacker (`pack_i4_set`/`decode_i4_set`
  — decode-roundtrip verified), the KG table entry builder
  (`kg_table_entry`), the byte-exact oracle fixture pin, and the i4
  weight class in the M-GEMM blob emitter
  (`build_dpu_mm_blob_impl(.., Some(scale))` — the KG data halves, the
  table scale word, the wmode delta; `matmul_reference_impl` models
  the dequantized-code numerics). Selected by `ZEOLITE_MM_I4` on
  `exec-dpu-mm`.
- **Derived only (the hardware gates — the stage17-int4 recorded
  follow-ups, BOTH RUN AND PASSED stage22-qkv)**:
  1. `ZEOLITE_MM_I4=1 ZEOLITE_MM_SPEC=256x64 cargo run -- exec-dpu-mm`
     — the int4 hardware gate (dequantized-code CPU reference,
     bit-exact at the integer input class).
  2. The bias/s semantics — **RESOLVED (stage22-qkv, "The KG word-3
     bias" below)**: the DPU applies the bias BEFORE the scale,
     `out = (acc + bias/s)·s`, hardware-pinned by the order
     discriminator.

## The KG word-3 bias (stage22-qkv)

The PPE FP pipeline's bias/scale ORDER, derived and hardware-pinned:

- **Compiler citation**: `getBiasFunc`
  (nce_sparsity.cpp:34-105) pre-divides the bias by the filter's
  quantized scale before storing it in word 3 (:92-99) — a division
  that only produces the intended effective bias if the hardware
  applies the scale AFTER the bias add. For f16 in/out with
  non-quantized weights (the layer blob's class) the stored word is
  the bias VERBATIM and word 2 is 1.0.
- **Hardware probe** (the discriminator — f16 weights so the i4 class
  does not own the scale word, deterministic-integer inputs so both
  candidate orders are exactly representable in f16):
  `ZEOLITE_MM_BIAS=3 ZEOLITE_MM_SCALE=0.25 ZEOLITE_MM_SPEC=256x64
  zeolite exec-dpu-mm` writes word 3 = 3.0 and word 2 = 0.25; the two
  candidate orders differ by b·(1−s) = 2.25. Result: **M1
  `(acc + bias)·scale` matches 64/64 BIT-EXACT; M2 `acc·scale + bias`
  matches 0/64** — the DPU implements M1, bias BEFORE scale.
  The i4-class corollary (word 3 = b/s per the compiler, word 2 =
  s = 2^-8): `ZEOLITE_MM_I4=1 ZEOLITE_MM_BIAS=3` — 64/64 BIT-EXACT
  under `out = f16((acc + b/s)·s)`, i.e. effective bias exactly b.
  The bare i4 gate (`ZEOLITE_MM_I4=1`, bias 0) is likewise 64/64
  BIT-EXACT — the int4 format's first hardware gate.
- **Staged plumbing gate** (s = 1, both orders coincide — isolates the
  word-3 path): `ZEOLITE_MM_BIAS=5 ZEOLITE_MM_SPEC=256x64` — 64/64
  BIT-EXACT vs the CPU reference.
- **K-split caveat**: each K-split partial applies its own PPE
  post-op, so a bias on a split-K GEMM would be added once per
  partial — the mm emitter REJECTS bias on split-K layers (the layer
  blob's q/k/v are K=1536, unsplit; Wdown is split but bias-free).
- **The layer application** (docs/real-weights.md §10): Wq/Wk/Wv KG
  entries carry the real bf16→f32 biases (q/k rope-permuted like
  their rows), the CPU reference adds the same f32 bias pre-round —
  both sides identical, `layer-real`/`model-real`/`token-real`/
  `prompt-real` gated.
  3. The nibble order + wmode are byte-pinned against the real
     compiler, so a gate failure would localize to the PPE
     scale/bias-order model alone.

### The honest gaps

- The exact PPE FP-pipeline ORDER (bias-then-scale vs scale-then-bias)
  is derived from the compiler's bias pre-division, not from hardware.
- Whether the MPE accumulates i4×f16 products in f32 (the model) or a
  wider/different internal class is unverified — the gate's
  integer-code contract (codes ∈ [-8,7], integer activations) makes
  both orders exact, so gate (1) passing does not distinguish them; a
  fractional-input probe (ZEOLITE_MM_RANDOM) would.
- The KG-data nibble order is pinned for the DENSE 16-multiple-IC
  path only (the oracle's IC=16); the oracle never emits sub-16 i4
  sets (dequantized), so no sub-16 form is derived.
- The BTC (bit-compactor) DMA compression path (compress_weights_btc
  .cpp — a DIFFERENT mechanism: whole constant sections ≥4 KB
  compressed on the wire, decompressed by the DMA engine at fill
  time) is documented here as out of scope; it composes with any
  weight class but was not probed.
