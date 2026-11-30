# vpux m4-DPU session (2026-11-30, branch stage27-m4dpu) — the SW-vs-DPU routing bisected and closed: m4's compute task IS the DPU form (NCEClusterTask, the golden's task.dpu geometry); the blob diff's remaining bytes owned by exactly TWO upstream families

The mission: close the LAST divergence on zattn-m4 — the compute
task's SW-vs-DPU form. rope byte-identical; m4's every non-DPU section
byte-exact; the single diff the gate session named: m4's conv took the
SW.Kernel route where the reference routes it to the DPU.

## (a) THE ROUTING BISECT — the owner was the GATE CHAIN, not a legality check

The reference dump at the exact position (scripts/vpux-refdump.sh,
developer build, the m4 full-pass trace at
~/.cache/zeolite/refdump/zattn-m4.trace.ir, 565 dumps) pins the
reference's m4 NCE-conversion census:

- **BEFORE ConvertIEToVPUNCE**: one `IE.Convolution` with input
  `[1,128,4,1]` OYXI, filter `[16,128,1,1]` OYXI (the const's
  `#const.PadWithZero<[0,0,0,0],[8,0,0,0]>` — OC padded 8→16), wrapped
  in `AffineReshape + PermuteCast` (the batch dim folded into W) and
  followed by an `IE.Slice` cutting OC 16→8.
- **AFTER**: `VPU.NCE.Convolution` with the KG weights-table const
  (`[16,1,1,4] si32`) — the DPU form.

Two reference passes create that form (the live trace pins both):
- **ConvertBatchedLayerTo1N** (member 232) creates the
  `[4,128,1,1]→[1,128,4,1]` transpose wrap (the dump AFTER the pass,
  line 5276 of the trace);
- **ExpandActivationChannels** creates the OC `PadWithZero` const (the
  dump after member at trace line 6587, first PadWithZero at :6680).

**OUR side**: both passes were ALREADY TRANSLATED — but the gate
session's blob chain (`run_chain_with_module` in
tests/vpux_gate_check.rs) was a CONDENSED list that omitted the
members 13e–23r (ConvertBatchedLayerTo1N, propagate-transpose, the
whole positioning/EAC/OSE/ACIS/AIS/PAR-2/MemPermute tail). m4's conv
entered ConvertIEToVPUNCE in the raw NCHW OC-8 form
(`[4,128,1,1]`/`[8,128,1,1]`) and failed the NCE legality checks —
the SW fallback. The wave-6 oracle's FULL pinned chain already
converted it (stage 24: `VPU.NCEConvolution=1`); the divergence was
the composition, not a translation.

## (b) THE FIX

1. **THE CHAIN** (tests/vpux_gate_check.rs): `run_chain_with_module`
   now carries the FULL pinned IE chain (the wave-6 oracle's stage
   list — 07b/08b/10b, 13c/13d/13e, 14a, the 23b–23r
   positioning/expansion tail). m4's conv converts at 24; **the chain
   completes end-to-end to the task graph in the DPU form** —
   NCEClusterTask with the golden's 4-operand frame (input, filter,
   KG table, output buffer), 3 work items with the compute at wi 2
   (THE GOLDEN'S GEOMETRY), the DPU-form fetch pair (widths 352/224,
   the task.dpu.invariant/variant list fetches with the golden's
   exact rela spelling).
2. **THE VPU.Slice BUFFERIZE PATTERN** (one_shot_bufferize.rs,
   bufferize_vpu_ops_interface.cpp:229-243): SubView at the op's
   static offsets/sizes + one output buffer + `VPUIP.Copy` — the
   pattern m4's slice_out blocked on (the oracle's 27-line).
3. **THE VPU.Expand BUFFERIZE PATTERN** (:168-182): one output buffer
   + `VPUIP.Expand` carrying pads_begin/pads_end — unblocks mnist-12
   and zattn-gqa-rot past the bufferization.
4. **THE PERMUTECAST-REPLAY ARM OF FuseLastCopy**
   (fuse_last_copy.cpp:196-213): m4's output chain carries a
   PermuteCast; the replay arm (the same cast over the output buffer
   with the SWAPPED I/O types and the original dst_order/mem_perm
   attrs — the reference's own deliberately-"invalid" reverse form,
   its TODO #-141102) is translated 1:1 with the reference's
   insertion-point rule.
5. **getExecutorKind's NCEClusterTask arm** (add_final_barrier.rs):
   DPU (task.cpp:43-49 — the same derivation barrier_info.rs carries).
6. **THE DPU-FORM BLOB EMISSION** (elf_out/blob.rs +
   elf_out/task_sections.rs): the form detection (no SW.Kernel task +
   NCEClusterTask present) selects the golden m4's own section set —
   `buffer.Constant.0.constant` + `task.dpu.invariant.0.0` +
   `task.dpu.variant.0.0` (352/224 B, one per NCE task, emitted
   through workload_dpu_gen's 1:1 register model —
   gen_conv_invariant/gen_conv_variant, the translations of
   dpu_invariant_rewriter.cpp / dpu_variant_rewriter.cpp /
   lower_to_registers.hpp) with the spec/plan/cfg derived from the
   chain IR (the conv attrs, the operand buffers' CMX addresses, the
   task's barrier segments, the ResolveWLMTaskLocation slots). NO
   shave sections, no task.shave.*, no nnrt rela — the golden's form.
   - fillProfilingCfg's gate (dpu_invariant_rewriter.cpp:226-233 +
     dpu_variant_rewriter.cpp:129-140): the hwp/stat words are written
     only with profiling inputs — the chain has none, the golden m4's
     own form (hwp_ctrl=0, stat bits clear). Byte-equal after the fix.
   - the symtab: buffer.Constant.0.constant rides INSIDE the CMX
     symbol group (the golden's order).
   - the pinned perf activity word: the golden's exact f32
     (0.00063496624, bits 0x3a2673dd — the round 0.000635 the gate
     session pinned missed the bits).

## (c) THE m4 vpux-diff — the byte-granular ledger

```
$ zeolite vpux-diff m4_ours.blob zattn-m4.blob
DIFFER: a=34704 bytes b=32528 bytes
```

**BYTE-EXACT (18 sections)**: MetadataSection (19952),
meta.PlatformInfo, **program.workItem (192 = the golden's 3 work
items)**, both notes, **program.nnrt_config (112)**,
**perf.metrics (320)**, info.compiler.hash, compatibility_string,
both io NOBITS sections, **program.metadata.cmx (51200 — the DPU-form
task-location window)**, buffer.DDR.0, buffer.CMX_NN.0, both io
symtabs, **the main symtab (456 = 19 symbols, the golden's exact name
set and order)**, rela.program.workItem.symtab,
rela.program.mapped_inference.symtab.

**task.dpu.invariant.0.0 (352 B) + task.dpu.variant.0.0 (224 B)** —
emitted, the right sizes; the field-level diff (every word):

| word | ours | golden | owner |
|---|---|---|---|
| inv kernel_pad_cfg | 0x40218220 | 0x40208220 | the wt_dense bit — **OWNER A** |
| inv act_offset[0..4] | 0x19000 | 0x189c0 | the CMX allocation offsets (our weight buffers are 4352 B vs the golden's 2480 — **OWNER A** moves them) |
| inv wt_offset | 0x18000 | 0x0 | the KG-offset base convention RecomputeSparsityPtrs rewrites — **OWNER A** |
| inv odu_ac_base | 0x19500 | 0x18dc0 | allocation offsets — **OWNER A** |
| inv/variant barrier masks | 8/4 | 4/2 | the +1 barrier (the 5th ConfigureBarrier) — **OWNER B** |
| variant weight_start | 0x19400 | 0x18000 | the KG table address — **OWNER A** |

Every other word of both descriptors is byte-equal (incl.
invar_ptr/var_tag, the workload sizes/coords, te_beg/end, dpu_cfg's
own-variant encoding, the PPE words, tensor sizes/modes).

**OWNER A — the SparsifyWeights family (untranslated)**: the
reference's SparsifyWeights pass compresses m4's weights per-OC
(live dump: `SparsityCompression numElems = [118,123,122,120,119,126,
118,119,0×8]`, axis 0, alignment 16) and RecomputeSparsityPtrs rewrites
the KG table. The golden's `buffer.Constant.0.constant` (2480 B) is
the packed [KG table 256 B][8 per-OC compressed weight slots,
align16(numElems×2) each][sparsity map 256 B] blob, copied by ONE DMA
(width 0x9b0) to CMX 0x40218000. OURS: the DENSE padded filter
(4096 B) + the KG table (256 B) = 4352 B in two DMAs. Owns:
buffer.Constant's content/size, the 2-vs-1 weight DMAs (task.dma.0.0
1568-vs-1120 B, mapped_inference's ddr count 7-vs-5, the rela set),
and — through the buffer sizes — the FeasibleAllocation offsets.
(The pass family: SparsifyWeights + RecomputeSparsityPtrs +
WrapOpsInSparsifyDesparsifyPairs + the GroupSparseTensor bufferize arm
+ the const packing.)

**OWNER B — the result-chain fusion through the NCE-rooted alias**
(the NAMED GAP in fuse_last_copy.rs's alias_root — the
NCEClusterTask arm returns the root unfused): the golden's result is
ONE fused DMA on list 0.1 (the io.NetworkOutput rela form); ours
carries the unfused slice_out Copy + the DDR-class result DMA. Owns:
the 5th barrier (managedBarrier 120-vs-96, bootstrap 20-vs-16, every
barrier mask one bit up), task.dma.0.1's content/relas, the
only-in-A/B rela sections, the .strtab/.symstrtab residue.

No third owner: every divergent byte in the diff is tabled above or
is a size/order consequence of A or B.

## (d) mnist-12 (and gqa-rot) — ADVANCED

The VPU.Expand bufferize pattern unblocks mnist-12's tail: it now
crosses the bufferization with **NCEClusterTask=5 (the golden blob's
own DPU task count)** — its previously-named owner
(VPU.EnsureNCEOpsSizeRequirements) is now REACHED downstream, no
longer the blocker. zattn-gqa-rot crosses 31 entirely (VPURT.Task=24,
6 SW.Kernel tasks — the NCE+SHV mixed form). The oracle re-pinned
with the derivation comments. (The oracle's 31-line BLOCKED on
m4/mnist is the HARNESS's short-cut tail — no ConvertTransferOpsToDMAs
between its stages 29/30; the gate test's full-tail composition
completes m4 to the blob — noted in the oracle's header.)

## Honest records

- The wave-4 zdec2 pins `51->39` / `39->24` were STALE on the clean
  tree (pre-existing drift from the stage26-gate merge's combined
  fold surface — verified by stashing this session's changes); re-
  pinned to `51->35` / `35->24` with the derivation note.
- 887 test lines green, fmt clean, `zeolite blob` sha256
  795525b2…c96 unchanged, goldens untouched.
