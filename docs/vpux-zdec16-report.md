# vpux stage35-zdec16 (2026-12-01, branch stage35-zdec16) — THE FOUR zdec15 ROOTS CLOSED: the const-CSE arm LANDED (fold-chain + structural regimes — the gqa-13 recorded gap, translated with the reference's own mechanism), the pad-filter pair and the qk/pv table pairs merged, the DMA link chain broken at the enqueue-run boundaries, and the GatherDMA list form composed — the zdec2 blob is now SIZE-IDENTICAL WITH THE GOLDEN (852248 = 852248; was 853440) with buffer.Constant.0, program.workItem, rela.task.dma.0.1.symtab, shave.params, task.shave.invocation, task.dpu.variant, program.mapped_inference, perf.metrics, rela.shave.params ALL byte-identical; the remaining diff is ONE coherent root-cluster (the RoPE staging)

THE MISSION: close zdec15's four decomposed roots (the canonicalizer
const reorder/dedup composed with the gqa-13 machinery, the pad-filter
provenance, the wi-rela grouping, the GatherDMA 2-D row form) toward
`the_zdec2_full_blob_diff` → IDENTICAL.

## (a) PER-ROOT CLOSURE

**Root 1+2 (the const reorder/dedup + the pad-filter provenance) —
CLOSED, composed of THREE 1:1 translations:**

1. **The const-CSE arm of OperationFolder::insertKnownConstant**
   (FoldUtils.cpp:149-153) — the gqa-13 recorded gap. The reference
   dedups constants by (dialect, ContentAttr, type). This substrate
   materializes folded content into plain bytes, so the identity is
   RECORDED, in the reference's two regimes:
   - **the FOLD-CHAIN regime**: every const-materializing fold in the
     canonicalizer (fold_const_subview, fold_const_declare's
     reshape/convert kinds, fold_const_declare_splat_permute,
     fold_const_declare_transpose) stamps the derived const with
     `content_attr` = the base op's unique id (the OpId — ops are
     append-only in IrContext; the substrate's spelling of the
     reference's per-const base RESOURCE) + the fold's transform
     descriptor. Two identical chains off the same base collide —
     exactly ContentAttr base+chain equality.
   - **the DENSE-ATTR regime**: a pass-created const whose `content`
     is a plain byte value (ContentAttr::get(DenseElementsAttr) — the
     weights tables, EAC's zeros) carries STRUCTURAL identity: a
     64-bit FNV-1a of the bytes + the exact NdType.
   - Import windows (the Opaque offset-bearing `content` form) and
     FuseConstants products (no content attr) are RESOURCE-based —
     never merged. A first offset-keyed attempt over-merged a gqa
     import pair sharing a .bin window (shave.text +7216 explosion)
     and a first type-only key collapsed the fused consts — both
     re-keyed; the regime split is the faithful form.

   THE PAD-FILTER PAIR: both layers' pad DMAs read const chains
   (SubView+Reshape+PermuteCast) over the ONE ConvertExpand bucket
   const — the root-2 provenance pinned this session from the
   refdump: `global_expand_const` (tensor<512xf16>) appears between
   canonicalizers #46/#47 and is reshaped to 8x64 between #47/#48
   (convert_expand.cpp:235-346 getZeroConstOps — ONE bucket zero per
   element-type kind, sized to the max expansion function-wide; our
   ConvertExpand translation already had the bucket, the missing
   piece was the fold-chain dedup of its two consumers). The two
   chains' keys collide → ONE const: **buffer.Constant.0
   SIZE-IDENTICAL 677888 = 677888** (the +1024-B root).

2. **The qk/pv weights-table merge + the copy placement** (the band
   ORDER root): ConvertIEToVPUNCE creates the per-conv weights
   tables with IDENTICAL fp16 table content per kind — the reference
   canonicalizer CSEs them to ONE source per kind (its own band goes
   32→16, dump-pinned; its ConvertAsyncOpsToTasks-entry count is 20).
   With the structural regime, ours now merges too — and
   PatchWeightsTable's per-task relocated copies (patch_weights_
   table.cpp:129-130, `mlir::OpBuilder builder(cstOp)` = insert
   BEFORE the source; our InsertPos::After was the deviation) stack
   pair-forward at the source, so the tail canonicalizer's
   reverse-body-order front-hoist lands the pairs exactly as the
   golden band has them: **[Constant_2][EAC-z 64x8][qk_L1 256]
   [qk_L0 256][pv_L1 1024][pv_L0 1024][pad 8x64][13 fused]** —
   verified reader-for-reader against the golden's own DMA relas.
   **buffer.Constant.0 BYTE-IDENTICAL.**

**Root 3 (the wi-rela grouping) — CLOSED**: the golden's DMA
descriptor link chains are per ENQUEUE RANGE (LinkEnqueueTargets
link_enqueue_targets.cpp:132-195 links the tasks of each enqueue
range; UnrollEnqueueOps keeps the links — the range-end descriptor's
link word stays 0 with NO relocation). Our emitter linked one
linear chain over the whole queue. The run heads per list = the DMA
work items' head spec positions (the zdec11 model, hoisted above the
dma_lists loop); a link rela pos→pos+1 is emitted only when pos+1 is
not a run head. Dump-pinned against the golden's own (byte-identical)
rela.program.workItem.symtab: golden dma.0.0 chains
[0..19][20..24][25..29][30..33][34..37], dma.0.1 [0..3][4..5][6..7][8]
— heads exactly at the work-item relas' addends. **rela.task.dma.0.0
1848→1752, 0.1 336→264 (the 96+72-B root) — and the blob lands at
852248 = 852248, the golden's FULL size (the DEB 64-B boundary
composed away with it).**

**Root 4 (the GatherDMA form) — CLOSED**: two fixes in the ELF
emission: (a) the DST OPERAND — GatherDMA's layout is (input,
indices, outputBuff) (bufferize_vpu_ops_interface.cpp:646); our
generic paths read operands[1] as dst (the 64-B indices buffer!);
(b) **setGatherMode TRANSLATED** (dma_composer.cpp:120-157): the
elementSize row (256 B), src_list_cfg = DMA_LIST_REL_INDEX (2 bits
@35), the RAW index count into the +96 word shared by
dma_list_size_src/dma_dim_size_src_1 (types.td:923-933), dim_size_
dst_1 = 0, stride_dst_1 = elementSize, width_src = elementSize, and
the indices buffer's resolved CMX address into dma_list_addr_src
(+112 lo — reg_dma_list_addr at 0x70 OVERLAPPING dma_dim_size_src_2,
types.td:957-963). The golden's form decoded from its own bytes:
numDims stays 0 — the zdec15 "2-D row form" reading refined: it is
the GATHER LIST encoding. **Descriptor [16] byte-identical** (the
+3604 divergence gone).

**The gather-output alias cascade** (found post-round):
resolve_addr's value-chain walker treated every VPUIP DMA result as
aliasing operands[1] — the DPU invariants' input pointers resolved
to the 64-B indices alloc (0x40229900 vs 0x40229940). Fixed (plus
the OOO overlap check's dst). **Five more sections drop out of the
diff**: shave.params, task.shave.invocation, task.dpu.variant,
program.mapped_inference, perf.metrics, rela.shave.params.

## (b) THE COMPOSITION WITH THE GQA-13 MACHINERY

folder_insert_known_constants (gqa-13's insertKnownConstant
translation) gained the CSE arm as its missing half — the same
function, the same per-iteration registration walk, now with the
( ContentAttr-identity, type ) key checked BEFORE the move arm, per
FoldUtils.cpp:149-153's order. The gqa-13 machinery (the move-to-
front arm, the #225/#226 stages, the c2V createOrFold) is untouched;
gqa's own gates hold (state_pin, wrap-seq, blob form 310456 — the
gqa over-merge class is excluded by the regime split: imports are
resource-keyed). The wave-6 oracle was re-pinned per the documented
protocol (the header note records that the const.Declare drops ARE
the reference's own CSE counts — its band 32→16 and its
ConvertAsyncOpsToTasks-entry 20, both refdump-pinned).

## (c) THE zdec2 vpux-diff (the deliverable, honest form)

```
DIFFER: a=852248 bytes b=852248 bytes, first divergence at file offset Some(2081)
  [ 8] program.managedBarrier     DIFF 1176=1176, first payload divergence at +198
  [11] task.dpu.invariant.0.0     DIFF 8096=8096, first payload divergence at +1477
  [13] task.dma.0.0               DIFF 8512=8512, first payload divergence at +3824
  [14] task.dma.0.1               DIFF 2016=2016, first payload divergence at +41
  [39] rela.task.dma.0.0.symtab   DIFF 1752=1752, first payload divergence at +569
```

NOT IDENTICAL — but SIZE-IDENTICAL at the golden's full 852248 (the
DEB 64-B question is moot: the developer-reachable 852184 was never
needed), with 40+ of 46 sections byte-identical including the whole
constant band, the work items, and both dma rela sets' entry counts.
The remaining set decomposes as ONE coherent root-cluster:

- **the RoPE staging**: task.dma.0.0 descs [17],[18],[28],[29] are
  the golden's 8x128B-at-stride-256 2-D cache reads (ours flat 1024)
  and [30],[32] differ at +19; task.dma.0.1 descs [0],[4] are the
  golden's 3-D rope-output writes (dim2=7, stride2=128; ours 2-D);
  the six DDR staging addends (golden 1024/2064/5120/6160/8320/128
  vs ours 0/2048/4096/6144/8192/0 — rela.task.dma.0.0 +569); and
  dpu.invariant's four rope-buffer CMX pointers (ours 0x18500/
  0x19c00 vs gold 0x18400/0x19400 — 16 bytes at +1477/+3237/+5349/
  +7109). The refdump entry point: the VPUASM-stage rope views
  (zdec2.BEFORE.ir lines 539-542 — the [1,1,2,32] NCHW-strided CMX
  buffers) + the cos/sin NetworkInput staging chain.
- **two barrier consumer counts** (managedBarrier +198/+558: ours
  3 vs golden 4 on barriers 24 and 39 — a task-graph edge, possibly
  downstream of the rope DMA forms).

## (d) PERF

- **zdec2 compile**: median 0.0277 s (runs 0.0266-0.0389) — GREEN,
  well under the 0.1236 bar. (A first structural-key form that
  cloned the byte windows per folder-walk query hit 0.0535 s; the
  FNV-1a hash key brought it back. zdec15's 0.0205 baseline + the
  CSE arm's per-const hashing.)
- rope/m4/mnist compile gates green (0.0021/0.0032/0.0053 s).

## (e) THE HONEST STATE

- **rope**: blob IDENTICAL (66224 B) — green.
- **m4**: blob IDENTICAL (32528 B) — green.
- **mnist-12**: blob IDENTICAL (86000 B) — green.
- **gqa**: state_pin, wrap-seq, const-payload, blob form all hold
  (310456 of 311384 — gqa14's concurrent sandwich-collapse work is
  not on this branch; the shared canonicalizer surface was kept
  additive).
- **zdec2**: 852248 = 852248 (was 853440); the 1192-B mission
  surface is FULLY CLOSED (the +1024 pad dedup, the +96+72 wi-relas)
  and the same-size band-order + gather roots with it; the remaining
  content diff is the RoPE staging cluster (next session's entry
  point, above).
- **tests**: 1046 green, 0 failed (the wave-6 oracle re-pinned per
  the documented protocol with the reference's own counts as the
  justification). fmt clean; `zeolite blob` sha256
  795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96
  unchanged; goldens read-only; every cargo invocation through
  scripts/build-sem.sh; nothing over 10 MB in /tmp (the probe names
  are /tmp/opencode/zdec16_*).
- **Instruments landed this session**: tests/zdec16_dbg.rs
  `zdec16_table_band_probe` (the table consts across
  PatchWeightsTable — the shared-source/pair-placement evidence),
  the rela/section diff snippets in this report, and the
  refdump-derived pass-timeline mapping (the full-pass BEFORE dump,
  regenerable via `scripts/vpux-refdump.sh zdec2 ".*" BEFORE`).

## Commits (this session)

1. `zdec16 (1)` — the const-CSE arm (fold-chain regime) + the pad
   dedup: 853440 → 852416, buffer.Constant size-identical.
2. `zdec16 (2)` — the wi-rela grouping: 852416 → **852248** (the
   golden's full size).
3. `zdec16 (3)` — the structural CSE regime + the PatchWeightsTable
   Before-insertion: buffer.Constant BYTE-IDENTICAL; the wave-6
   oracle re-pinned.
4. `zdec16 (4)` — the GatherDMA list form (dst operand +
   setGatherMode): descriptor [16] byte-identical.
5. `zdec16 (5)` — the gather-output alias cascade: five more
   sections byte-identical.
6. `zdec16 (6)` — the FNV-1a structural key (perf back under
   0.028 s).
