# The VPU dialect batch (stage39-opsvpu)

**The 100%-coverage program, batch 2: every VPU dialect op def
transcribed from the pinned reference .td tree into the
DialectRegistry.** Batch 1 was the census itself (stage38-gapcensus);
this batch takes the VPU supply column from 37/262 to **262/262** —
the full vocabulary, definitions with citations, behavior honestly
recorded as follow-up.

Everything here is machine-derived by the committed generator
(`scripts/vpux-gen-vpu-ops.py`, idempotent, `--check` drift guard,
rustfmt-clean output) against the pinned npu_compiler checkout
(0ce4ad625).

## (a) The op count landed

| Artifact | Content |
|---|---|
| `src/vpux/dialect/vpu/op_defs.rs` (GENERATED) | **242 op defs** — every `def VPU_*` in `tblgen/.../dialect/VPU/ops/*.td` (activation 16, arithmetic 27, bitwise 6, comparison 8, control_flow 2, convolution 6, data_movement 34, data_type 10, dpu 15, eltwise 11, image 9, internal 7, logical 4, normalization 13, pooling 6, recurrent 9, reduce 11, shape_manipulation 7, specialized 41) |
| `src/vpux/dialect/vpu/interfaces.rs` (GENERATED) | **20 OpInterfaces** — every def in `ops_interfaces.td` |
| Total | **262 = the census supply count exactly** (the generator's discovery replicates `vpux-census-supply.py`'s `census_ops()` regexes verbatim) |

Each op entry carries:

- the **.td citation** — `VPU/ops/<file>.td:<line> def VPU_<Name>Op`
  (file:line + def name, the 1:1 form);
- the **semantic .cpp** — `dialect/VPU/IR/ops/<snake>.cpp`
  (existence-checked against the reference tree, 236 of 242 resolve;
  the fallback `dialect/VPU/IR/ops.cpp` covers the shared-verifier
  ops, e.g. ReLU/PRelu/HSigmoid);
- the **.td summary** string;
- the **interface/trait surface** — the base-class trait list plus
  in-body `Traits<[...]>`, with `DeclareOpInterfaceMethods<VPU_X>`
  collapsed to `X` (the interface name the passes dispatch on) and
  description strings stripped.

Registry wiring (`wave3_registry`, src/vpux/ir/registry.rs): the full
table registers AFTER the corpus defs and skips every name the
corpus/infrastructure sets already carry — the corpus entries (with
their conversion-pattern citations) win `lookup`; the table only
fills names nothing else uses. `DialectRegistry::lookup` resolving is
the honest signal; **these are DEFINITIONS, not behavior** — no
verifier, builder, or conversion pattern is claimed by an entry.

Dotted IR names are preserved verbatim (`NCE.Convolution`,
`DPU.Workload`, ...): that IS the MLIR op name; the pre-existing
`ops.rs` consts (`OpName::new("VPU", "NCEConvolution")`) are the C++
class-name spelling used by the conversion-strategy dispatch and are
left untouched (both spellings now resolve).

## (b) The census before/after

`coverage-ops.tsv` (modeled = referenced in our code — an UPPER BOUND
on translated, stated as such):

| Dialect | Before | After |
|---|---|---|
| **VPU** | **37 / 262** | **262 / 262** |
| IE | 57 / 237 | 68 / 237 (the stage38-dsimport importers — stale committed tsv refreshed, not this batch) |
| VPUIP | 12 / 37 | 12 / 37 |
| VPURT | 5 / 9 | 5 / 9 |
| VPUIPDPU | 0 / 83 | 0 / 83 |
| **Total** | **113 / 934 (12.1%)** | **349 / 934 (37.4%)** |

The census scanner (`vpux-census-diff.py::our_modeled_ops`) was taught
the generated-table registration forms (`vpux_op_def!` /
`vpu_op_interface!`, with dotted-mnemonic support) — additive, with
the OPSIE RECONCILE note for unifying the .td parsers when the IE
tool lands. Pass-side census unchanged: translated 89/533 (16.7%),
loud gap 152, silently absent 210.

Also refreshed (pre-existing staleness from the dsimport round, not
this batch): `llm-gap.tsv` / `coverage-summary.json`
`layers_not_importable` 1203 → **0** — the dsimport importers cover
all 21 previously-missing types.

## (c) The interface inventory — the VPU dispatch surface

All 20 OpInterfaces from `ops_interfaces.td`, each in
`interfaces.rs` with its td citation, description, and method-name
list (the semantic .cpp is `dialect/VPU/IR/ops_interfaces.cpp`). The
pass families they key on (consumer examples, reference tree):

| Interface | td | The dispatch surface (consumers) |
|---|---|---|
| LayerOpInterface | :16 | the base layer vocabulary (getInputs/getOutputs) — everything |
| ClusteredOpInterface | :50 | multiclustering / strategy assignment (assign_tiles_for_sw_io_dma_modules.cpp, make_ops_with_distributed_tensor_strategy.cpp) |
| SWOpInterface | :188 | SW/shave conversion + CMX concat (cmx_concat.cpp, efficient_ir_order.cpp) |
| SwIoDmaOpInterface | :215 | SW I/O DMA module assignment (assign_tiles_for_sw_io_dma_modules.cpp) |
| AuxiliaryBufferOpInterface | :242 | SW serialization buffers |
| SparseOpInterface | :259 | the sparsity pass family (add_sparsity_map_to_sparse_activations.cpp, optimize_sparsity_ops.cpp) |
| NCEOpInterface | :276 | NCE-task passes + the VPUIP conversion (add_explicit_padding_before_nce_permute.cpp, nce_invariant, ppe_factory) |
| ShapeInfoOpInterface | :475 | shape calculation (ops/nce_*.cpp consumers) |
| TilingBuilderOpInterface | :496 | tiling (apply_tiling.cpp, ensure_nce_ops_size_requirements.cpp) |
| TilingViewLikeOpInterface | :572 | view-like tiling (scf_tiling_ops.cpp) |
| VerticalFusionOpInterface | :677 | vertical fusion (vertical_fusion/*) |
| TilingInfoOpInterface | :707 | tiling info (SwLayerTilingInfoOpModel attach sites, ops_interfaces.cpp:468+) |
| EltwiseOp (trait) | :764 | eltwise fusion/rewriters |
| ViewLikeOpInterface | :772 | view-op movement/canonicalization (add_explicit_padding_before_nce_permute.cpp, cmx_concat.cpp) |
| DistributedCastOpInterface | :782 | distributed-type casting |
| GroupedViewLikeOpInterface | :800 | grouped view handling |
| DDRAccessOpInterface | :810 | DDR access accounting (tiling_strategy_assignment.cpp) |
| AlignedWorkloadChannelsOpInterface | :827 | workload channel alignment (NPU40XX/dialect/VPUIP/interfaces/aligned_workload_channels_ops.cpp) |
| ClusterBroadcastingOpInterface | :858 | cluster broadcast (NPU40XX/dialect/VPU/interfaces/cluster_broadcasting_ops.cpp) |
| BoundsRepresentationInterface | :874 | dynamic-shape bounds |

**The load-bearing finding (unit-pinned):** `NCEOpInterface` is NOT a
tablegen trait — no `ops/*.td` def declares it. It attaches at
RUNTIME via arch-specific external models
(`NPU37XX/dialect/VPU/impl/nce_op_interfaces.cpp:101-116`:
NCEConvolution/MatMul/Reduce/Interpolate/CompressConvolution/
DepthConvolution/MaxPool/AveragePool/Eltwise/Permute; the 40XX
initializer reuses it). The .td trait lists of the NCE ops carry
instead: Clustered + TilingBuilder on all 10, ShapeInfoOpInterface on
9/10, SparseOpInterface on 8/10 (absent on NCE.MatMul — dpu.td:266 —
which declares NEITHER ShapeInfo nor Sparse, and NCE.Reduce —
dpu.td:909 — which carries ShapeInfo but not Sparse). Any pass-family
campaign keying on "isa<NCEOpInterface>" must translate the runtime
attachment, not grep the .td.

## (d) The behavioral-follow-up ledger (recorded, not faked)

1. **Verifiers/builders per op** — the semantic .cpp bodies
   (`dialect/VPU/IR/ops/*.cpp`, 241 files) are cited but untranslated;
   a per-op verifier/serializer coverage table is the census §8
   follow-up.
2. **NCEOpInterface runtime attachment** — the arch-specific external
   models (finding above) need translating for any NCE pass family.
3. **NCE conversion patterns** — the existing recorded wave-5 gap
   (weight tables / PPE / sparsity machinery), unchanged by this
   batch.
4. **`VpuOpDef::traits` is data, not dispatch** — no pass code
   consults the trait lists yet; the pass campaign (the bridge this
   inventory exists for) consumes them next.
5. **Generator unification** — OPSIE RECONCILE: when the IE-dialect
   transcription tool lands on master, unify the two .td parsers (the
   discovery regexes here already replicate the census's).
6. **`Interfaces` attachment sites beyond NCE** — TilingInfoOpModel,
   ClusterBroadcasting, AlignedWorkloadChannels etc. also attach
   runtime external models per-arch (`ops_interfaces.cpp:468+`,
   `NPU40XX/dialect/VPU/interfaces/*`) — same class as finding (2).

## (e) The next batch's entry points

- **VPUIP 37** (`tblgen/.../dialect/VPUIP/ops.td` + interfaces) —
  12/37 modeled today; the async-wrapping/bufferization surface the
  wave-6 backend consumes. The generator generalizes by parameter
  (point it at the VPUIP tblgen dir).
- **VPUIPDPU 83** (NPU37XX/dialect/VPUIPDPU/ops.td) — 0/83; the
  descriptor-level DPU ops our workload_dpu.rs already emits bytes
  for (the byte-level twin — transcription should reconcile names
  against the emitter's structs).
- **VPURT 9** — 5/9; the barrier/work-item ops the blob emitter
  already implements (task_sections.rs / wlm_sections.rs class).
- Then: Const 9, VPUMI40XX 22/23, Shave 16, VPURegMapped 13, ELF 13,
  Bytecode 110 — the same generator shape each time.

## Gates

- `cargo test` (via `scripts/build-sem.sh`): **1102 passed / 1
  failed** — the failure is `zdec6_dbg_compile_perf`, the DOCUMENTED
  pre-existing environmental flap (load avg ~23 from the parallel
  agent sessions; A/B at stashed HEAD measured 195 ms vs 154 ms on
  this tree — this batch's changes touch only registry construction,
  which no compile path calls). `gqa4_dbg_compile_perf` flapped the
  same way in an earlier run and passed in the final one (same
  class, stash-verified).
- The five full-blob byte gates GREEN (vpux_gate_check et al., part
  of the suite).
- `zeolite blob` sha256
  `795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96`
  — unchanged.
- `cargo fmt --check` clean; `vpux-gen-vpu-ops.py --check` no drift.
- Goldens + corpus READ-ONLY (untouched); every cargo invocation
  through the semaphore.
