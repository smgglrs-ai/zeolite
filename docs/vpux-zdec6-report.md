# vpux stage30-zdec6 (2026-12-01, branch stage30-zdec6) — THE zdec2 BLOB EMITS: the NCEEltwise DPU serializer + the workload MPE-mode selection land, the first full-blob diff is in hand (791496 B), every DPU register FORM is byte-correct, and the compile-perf gate PASSES at 0.38-0.97x

THE MISSION: close zdec2's remaining named owners toward
BYTE-IDENTICAL (rope + m4 already are). Four commits: (1) the
workload MPE-mode selection + the emitter's nthw wiring, (2) THE
NCEEltwise DPU serializer (the emission blocker of zdec5's report)
+ the static-0 wt_offset + the maxpool int-round, (3) the
page-gated DPU variant chain, (4) the compile-perf measurement +
the CSE fingerprint that makes it pass. THE BYTE GATE was NOT
reached; the blob now EMITS and the diff's remainder is
byte-granular and owner-attributed (section d).

## (a) The closure walk

### 1. THE WORKLOAD MPE-MODE SELECTION (commit 1)

zdec2's golden carries THREE cuboid classes across its 23 DPU
tasks (odu nthw 1/2/3), and the reference's per-task
`mpe_mode` attrs (the ConvertAsyncOpsToTasks exit dump) match
them exactly. Our split pass stamped CUBOID_16x16 always —
wrong on 13 of zdec2's tasks, invisible on m4/mnist (whose
shapes tie to 16x16). Translated:

- **getMpeModeForConv** (nce_utils.cpp:43-61, CUBOID_MPE_GRIDS
  :22-26): `cost = ceil(C/oc)*H*W + ceil(H/h)*ceil(W/w)*C` over
  the output shape. THE TIE-BREAK: the costs land in
  `std::pair<double, MPEMode>` and `min_element` compares PAIRS
  — on a cost tie the numerically-SMALLEST MPEMode wins
  (16x16=3 < 8x16=4 < 4x16=5, attributes.td:224-240), NOT the
  first grid in the array. Corpus-pinned on all 23: (128,4,2)→
  8x16 (the 136/136 tie with 4x16), (256,4,2)→4x16 (unique
  min), (16,4,4)/(64,2,8)→16x16 (all-tie), (96,4,2)→8x16; m4's
  (16,4,1)→16x16 and mnist's (16,26,26)/(16,24,24)→16x16 hold
  the byte gates.
- **The per-op models** (NPU37XX/dialect/VPU/impl/
  nce_op_interfaces.cpp:17-24, 73-74): NCEEltwise →
  Cuboid8MpeModeModel (ALWAYS 8x16), MAXPOOL/pools →
  Cuboid16MpeModeModel; the 5-D grouped-matmul shape → the
  forced 16x16 (workload_split_utils.cpp:163-166).
- **The emitter consumes the stamp**: odu_cfg nthw (bits 25-26,
  configureDataReuse, expand_dpu_config_invariant_odu.cpp:81-105)
  and the VARIANT offset_addr nthw_ntk (bits 0-1,
  buildIDUNthwNtk, expand_dpu_config_variant_idu.cpp:116-133:
  4x16→NTHW_NTK_4_16=1, 8x16→NTHW_NTK_8_8=0, 16x16→
  NTHW_NTK_16_16=3) — the golden's 0x0402/0x0202 odu words and
  0x40000010/11/13 offset_addr words reproduce exactly. The
  stamp rides the task's DPUTask variant entry (the workloads
  family's product) — the first emitter read targeted the
  cluster task itself and always missed (fixed in commit 2).

### 2. THE NCEEltwise DPU SERIALIZER (commit 2) — THE EMISSION BLOCKER CLOSES

The golden's 4 eltwise invariants (slots 6/10/17/21) decoded
word-by-word against their conv neighbors: the eltwise IS the
1x1-conv register form plus a small delta set, all with direct
reference citations. The serializer (task_sections.rs):

- task_type 4 rides the CONV generator (kernel/strides default
  1x1 — the NCEEltwiseOpModel's constants are never attrs; our
  task creation stamps an empty kernel_strides array, now
  tolerated);
- **tensor_start = operand A >> 4** (dpu.cpp:60-66 — for ELTWISE
  the input reloc targets tensor_start via
  R_VPU_LO_21_RSHIFT_4, NOT act_offset[0]);
- **elops_wload = elop_wload | elop_operation<<27**
  (configureWorkload's ELTWISE arm,
  expand_dpu_config_invariant_idu.cpp:217-223 + :327-338;
  ADD=0/SUBTRACT=1/MULT=2);
- act_offset[0] = 0; wt_offset = 0 ("shouldn't be set for
  ELTWISE", dpu.cpp:112-115);
- **elop_scale = 0x00010001** (configureEltwiseCfg's identity fp
  scales, :244-260);
- **ppe_scale_ctrl = 3 + ppe_fp_scale = 1.0f**
  (configureFpPPE's ELTWISE class,
  expand_dpu_config_invariant_ppe.cpp:88-94 — the static fp
  scale override);
- the VARIANT weight words (dpu.cpp:242-249, the ELTWISE arm of
  the weight_start reloc): **weight_start = operand B >> 4**
  (the task's "weights" slot IS the second input), weight_size =
  operand A's ELEMENT count, weight_num = z.

Two adjacent owners landed in the same commit:

- **THE STATIC-0 wt_offset for EVERY task** (dpu.cpp:114-129):
  the reloc's source is the INPUT placeholder and NO rela
  section patches the DPU invariant in ANY golden — zdec2's 23
  tasks and mnist's 5 all carry 0 (fused convs, non-fused convs
  AND maxpools). The KG data resolves via the VARIANT's
  weight_start + the table words. The gen's maxpool slab_act
  form (the hardware-probe rule for our standalone blobs) and
  the non-fused conv's resolved weights base were divergences
  the mnist content-diffs carried.
- **THE MAXPOOL INT-ROUND** (expand_dpu_config_invariant_ppe.cpp:
  199-201): roundMode = NONE (PPEIntRoundMode NONE = 3,
  attributes.td:106-115) lands in ppe_scale bits 10-11 — every
  golden maxpool (zdec2 AND mnist) carries 0x00010c00 against
  the conv's 0x00010000.
- **The GatherDMA/PermuteDMA arms in nce_operand_addr**: the
  zdec2 embedding gather — the first convs' and ALL FOUR
  eltwise As resolve through GatherDMA results, which alias the
  output buffer like every NNDMA. Without them those operands
  fell back to the CMX base (act words 0).

### 3. THE PAGE-GATED DPU VARIANT CHAIN (commit 3)

The golden's next_sram_job chain breaks at 6 boundaries
(after tasks 3/9/12/16/21 + the global last) — the WLM PAGE
boundaries: the chain is built per (TaskType, tileIdx, listIdx)
(enumerateAndChainOperations' chainKey,
convert_VPUIP_to_VPUMI40XX.cpp:76-84) and the DPU list index
separates at the page. The emitter now gates the link on
wlmPage equality; the single-page m4/mnist corpora keep the
chain-everything form (their byte gates re-verified). Our chain
breaks at {1,3,8,12,14,17,22} vs the golden's {3,9,12,16,21,22}
— the residual is the PAGE ASSIGNMENT itself (our barrier count
56 vs the golden's 49 → different 32-barrier page packing) plus
the task-order swap below.

### 4. THE COMPILE PERF (commit 4) — PASSES

`zdec6_dbg_compile_perf` (the m4/mnist protocol: warm cache, 7
runs, median): **0.039-0.100 s vs the reference's own 0.103 s
(zdec2.result.json) = ratio 0.38-0.97** — the one-sided ≤ 1.2
gate GREEN (the spread is host-load variance from the
concurrent sessions; both ends pass). THE ENABLER: the CSE
key's Bytes fingerprint — the old key Debug-formatted
Attribute::Bytes, materializing the whole ~600 KB embedding
const per op per pass (~25 ms PER CSE RUN, 4 runs in the IE
chain = ~85 ms of the 156 ms total). The key is only a hash
bucket (equivalence is decided by ops_equivalent's exact attr
compare), so the payload rides a deterministic length+hash
fingerprint — CSE 25 ms → ~1 ms, behavior-identical (the m4/rope
byte gates prove the graph output unchanged).

## (b) THE zdec2 vpux-diff (the deliverable)

```
DIFFER: a=791496 bytes b=852248 bytes
  OK (byte-identical): MetadataSection (39056), .strtab, .symstrtab,
    shave.data, meta.PlatformInfo, shave.runtime (9074),
    note.MappedInferenceVersion, program.nnrt_config,
    perf.metrics' extent, note.LoaderABIVersion, info.compiler.hash,
    compatibility_string, ALL io sections, program.metadata.cmx
    (59904), buffer.DDR.0, buffer.CMX_NN.0 (1571392 — the workspace
    SIZE exact), both io symtabs, the main symtab (600),
    rela.program.mapped_inference/nnrt_config.symtab
  DIFF (content or count):
  [ 4] buffer.Constant   a=678912 b=677888  (+1024; the content band)
  [ 5] shave.text        a=22144  b=73184   (the SW coverage)
  [ 7] shave.params      a=256    b=6344    (21 vs 13 SW tasks)
  [ 8] managedBarrier    a=1344   b=1176    (56 vs 49 barriers)
  [ 9] shave.range       a=520    b=840
  [10] shave.invocation  a=1248   b=2016
  [11] dpu.invariant     a=8096   b=8096    (the EXACT extent; content:
       addresses + the order swap)
  [12] dpu.variant       a=5152   b=5152    (the EXACT extent; same)
  [13] dma.0.0           a=9856   b=8512    (45+ vs 39+2+1 DMA tasks)
  [14] dma.0.1           a=1568   b=2016
  [17] workItem          a=256    b=1600    (1 vs ~6 WLM pages)
  [18] bootstrap         a=224    b=64
  [20] mapped_inference  a=2432   b=2432    (the list counts)
  + the follow-on rela sections
```

THE DPU REGISTER STATE (the signature-matched word diff, ours vs
golden): every task is down to 5-6 differing words, ALL of one
class — the CMX addresses (act_offset/tensor_start/odu_ac_base/
weight_start: ours 0xc0000-class vs golden 0x18000-class) + the
invariant-list base (tensor_mode's pad_value) — EXCEPT the
order-swapped slots 2/3 and 13/14 (the maxpool/expand-conv
pair). Every OTHER register — kernel_pad_cfg, tensor sizes,
tensor_mode, elops_wload, elop_scale, the whole PPE block,
odu_cfg (incl. nthw), te_dim, the variant workload sizes,
var_cfg chain bits, offset_addr (incl. nthw_ntk), te_end — is
byte-correct on all 23 tasks including the 4 eltwise.

## (c) The remainder, in dependency order (the honest ledger)

1. **THE CMX ALLOCATION** (the FeasibleMemoryScheduler): ours
   places activations at 0xc0000-class (after ~690 KB of
   weights-class buffers) vs the golden's 0x18000-class (the
   map head). The same family as mnist's ROOT 1 (the
   liveness-reuse LinearScan) — the mnist4 report's derivation
   notes apply; zdec2's 71-buffer graph is the next carrier.
   Owns: the DPU address words, the DMA descriptor addresses,
   the KG-table pointers in the constant band.
2. **THE BARRIER GRAPH + TASK ORDER**: the maxpool/expand-conv
   pairs swap at DPU slots 2/3 and 13/14 (ours conv-first, the
   golden maxpool-first — the reference's own ConvertAsyncOps
   exit order), and 56 vs 49 barriers. The same family as
   mnist's ROOT 2 (the FIFO simulation / enqueue-barrier
   modeling). Owns: managedBarrier, the invocation masks, the
   dma.0.0 descriptor order, the DPU list order, the variant
   chain's page breaks.
3. **THE WLM PAGE STRUCTURE**: WlmLegalizeSplitGraphToPages
   (the three legalization predicates + mutators of the
   4000-line barrier_pages_split.cpp interface) + the page
   assignment (the 32-barrier packing with sync-point breaks).
   Owns: workItem (256 vs 1600), bootstrap (224 vs 64), the
   mapped_inference list counts, the variant chain boundaries.
4. **THE SW.KERNEL COVERAGE (13 → 21)**: NOT UnrollSwKernel —
   our tasks each carry ONE SwKernelRun by construction, so
   the unroll pass is a provable no-op on our form (the
   reference's merge-then-unroll cycle is net-neutral). The
   gap is `isLegalAndBeneficialConvertToDMA`
   (convert_to_dma_utils.cpp:892-920): 8 MemPermutes the
   reference runs as SW kernels, we run as NNDMA (the counts
   reconcile exactly: 13+8 = 21 SW, 45-4 = 41 DMA-class). The
   VPUNN cost model is the untranslated owner.
5. **THE CONSTANT CONTENT BAND** (678912 vs 677888): the
   KG-table CMX-relative pointers + the packing — derived from
   owner 1 (the allocation) + the remaining view-composition
   family (SubView 38 vs 98, GenericReshape 63 vs 52 — the
   OptimizeExpandSubview/UnrollSwKernel-adjacent view
   composition).
6. The DEB-vs-developer 64-byte recording (zdec3 §4) applies to
   the last-mile attribution as before.

## (d) The honest state

- **rope**: blob IDENTICAL (66224 B) — gate green, unchanged.
- **m4**: blob IDENTICAL (32528 B) — gate green, unchanged
  (including through the CSE fingerprint change).
- **zdec2**: THE BLOB EMITS — the first full-blob diff, at
  791496 B (93% of the golden's 852248); the section frame
  largely byte-identical (MetadataSection, symtabs, strtabs,
  metadata.cmx, the CMX workspace SIZE, PlatformInfo,
  nnrt_config, both notes, compiler.hash); the DPU sections at
  the EXACT extents with every register form byte-correct
  including the 4 eltwise; the compile-perf gate PASSES. The
  remainder: the six owners above.
- **THE CONCURRENT-AGENT CORPUS INCIDENT**: the shared corpus
  input `zattn-m4.xml` was overwritten mid-session (10:58) with
  a 7808-byte ELF blob — the `one-dma.blob` size class — by a
  concurrent session's misdirected write; the m4 gate failed on
  the XML parse until the restore. RESTORED to the manifest's
  pinned sha256 38746a5da204…747ef477 via the deterministic
  `zoracle_attn 2` generator (the xml AND bin hashes verified
  against manifest.json). The goldens themselves were never
  touched (read-only throughout). Recommend: the corpus dir
  should be chmod a-w for the concurrent sessions.
- The unresolved merge markers the stage29 merges left in
  TRANSLATION_PLAN.md were resolved (both stage entries kept).
- All 967 tests green (961+ bar), fmt clean, `zeolite blob`
  sha256 795525b2f699354495325f8232216045608c064dcd60e1f062
  7be7401ec46c96 unchanged, every cargo invocation through
  scripts/build-sem.sh, nothing over 10 MB in /tmp.
