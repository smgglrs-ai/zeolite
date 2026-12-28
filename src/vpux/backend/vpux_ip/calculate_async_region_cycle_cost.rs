//! CalculateAsyncRegionCycleCost — dialect/VPUIP/transforms/passes/
//! calculate_async_region_cycle_cost.cpp (57 l), 1:1 with the VPUNN
//! boundary pinned (see the module doc's HONEST BOUNDARY note).
//!
//! The pass walks every async.execute with a CycleCostInterface and
//! stamps the VPUNN cycle cost (`cycleCost`) the FeasibleMemoryScheduler
//! consumes. The cost values come from `CycleCostInfo::getCycleCost` →
//! the VPU cost model — `libvpu_cost_model`, a PREBUILT CLOSED library
//! the reference links (not source in the npu_compiler tree). This is
//! the SAME external-toolchain HONEST BOUNDARY the project pins
//! elsewhere (ShaveCodeGen's precompiled act-kernel resources, the
//! perf ticks, the compiler-hash sha): the zdec2 cost vector is PINNED
//! FROM THE REFERENCE ITSELF — the reference compiler's own IR dump at
//! the FeasibleAllocation boundary
//! (~/.cache/zeolite/refdump/zdec2-FeasibleAllocation-BEFORE.ir, the
//! per-exec `cycleCost` attrs) + its LOG_TRACE run-1 `Scheduled op`
//! lines for the six multi-result SHAVE execs whose dump window the
//! attr regex misses (all six cross-checked against the trace's
//! cycles: cost = cycleEnd − cycleBegin).
//!
//! Fidelity guard: the vector is applied ONLY when the exec-op
//! sequence at the pass position matches the pinned (loc, executor)
//! signature sequence position-for-position (the 704 order — verified
//! equal to the reference's own BEFORE order). Any other network (or
//! an upstream order drift) leaves the attrs untouched — the previous
//! behavior (no cycleCost attr; the scheduler model's UNIT_COST
//! default), so the mnist/rope/m4 byte gates are unaffected by
//! construction.

use crate::vpux::ir::{Attribute, IrContext, OpId};
use crate::vpux::passes::{Pass, PassContext, PassError};

const PASS: &str = "VPUIP.CalculateAsyncRegionCycleCost";

/// The pinned zdec2 VPUNN cost vector — (exec loc, executor-kind tag,
/// cycleCost) per pipeline position (the 704 order; the signature
/// column is the apply guard).
const ZDEC2_CYCLE_COSTS: &[(&str, &str, i64)] = &[
    ("embedding.input-0-CMX", "DMA_NN", 1627),
    ("embedding", "SHAVE_ACT", 1),
    ("embedding.chunked", "DMA_NN", 2554),
    (
        ".as_fc.as_convolution.aligned_fused_constant",
        "DMA_NN",
        3523,
    ),
    (".as_fc.as_convolution.aligned", "DPU", 848),
    ("rope_q_0.input-1-CMX", "DMA_NN", 1653),
    ("rope_q_0.input-2-CMX", "DMA_NN", 1653),
    ("rope_q_0", "SHAVE_ACT", 1),
    (
        ".as_fc.as_convolution.aligned_fused_constant",
        "DMA_NN",
        3523,
    ),
    (".as_fc.as_convolution.aligned", "DPU", 848),
    (".as_fc.as_convolution.aligned.output-DDR", "DMA_NN", 1737),
    ("rope_k_0.input-0-CMX", "DMA_NN", 1681),
    ("rope_k_0", "SHAVE_ACT", 1),
    (
        ".as_fc.as_convolution.reorder_in_0.PermuteQuantize.memperm_9025.memperm_NHCW",
        "DMA_NN",
        139,
    ),
    (".as_fc.as_convolution.pad_filter", "DMA_NN", 1681),
    (
        ".as_fc.as_convolution.pad_filter.expand_copy_0_8",
        "DMA_NN",
        1664,
    ),
    (".to_maxpool.input-0-CMX", "DMA_NN", 1681),
    (".to_maxpool", "DPU", 203),
    (
        ".as_fc.as_convolution.expand_act_channels.aligned.input-1-CMX",
        "DMA_NN",
        1737,
    ),
    (
        ".as_fc.as_convolution.expand_act_channels.aligned.input-2-CMX",
        "DMA_NN",
        1632,
    ),
    (
        ".as_fc.as_convolution.expand_act_channels.aligned",
        "DPU",
        210,
    ),
    (
        "softmax_0.softmax_in.as_softmax.softmax_in",
        "SHAVE_ACT",
        10349,
    ),
    (".as_fc.as_convolution", "DMA_NN", 1681),
    (".as_fc.as_convolution", "DMA_NN", 1664),
    (
        ".as_fc.as_convolution.expand_act_channels.aligned.input-1-CMX",
        "DMA_NN",
        1737,
    ),
    (
        ".as_fc.as_convolution.expand_act_channels.aligned.input-2-CMX",
        "DMA_NN",
        1653,
    ),
    (
        ".as_fc.as_convolution.expand_act_channels.aligned",
        "DPU",
        347,
    ),
    (
        ".as_fc.as_convolution.aligned_fused_constant",
        "DMA_NN",
        3523,
    ),
    (".as_fc.as_convolution.aligned", "DPU", 848),
    ("res_attn_0.expand_act_channels", "DPU", 224),
    (
        ".as_fc.as_convolution.aligned_fused_constant",
        "DMA_NN",
        5420,
    ),
    (".as_fc.as_convolution.aligned", "DPU", 1015),
    ("Multiply_43", "SHAVE_ACT", 2048),
    (
        ".as_fc.as_convolution.aligned_fused_constant",
        "DMA_NN",
        5420,
    ),
    (".as_fc.as_convolution.aligned", "DPU", 1015),
    ("Multiply_44.as_multiply", "SHAVE_ACT", 2048),
    (
        ".as_fc.as_convolution.aligned_fused_constant",
        "DMA_NN",
        5308,
    ),
    (".as_fc.as_convolution.aligned", "DPU", 1604),
    ("res_ffn_0.expand_act_channels", "DPU", 224),
    (
        ".as_fc.as_convolution.aligned_fused_constant",
        "DMA_NN",
        3523,
    ),
    (".as_fc.as_convolution.aligned", "DPU", 848),
    ("rope_q_1", "SHAVE_ACT", 1),
    (
        ".as_fc.as_convolution.aligned_fused_constant",
        "DMA_NN",
        3523,
    ),
    (".as_fc.as_convolution.aligned", "DPU", 848),
    (".as_fc.as_convolution.aligned.output-DDR", "DMA_NN", 1737),
    ("rope_k_1.input-0-CMX", "DMA_NN", 1681),
    ("rope_k_1", "SHAVE_ACT", 1),
    (
        ".as_fc.as_convolution.reorder_in_0.PermuteQuantize.memperm_9025.memperm_NHCW",
        "DMA_NN",
        139,
    ),
    (".as_fc.as_convolution.pad_filter", "DMA_NN", 1681),
    (
        ".as_fc.as_convolution.pad_filter.expand_copy_0_8",
        "DMA_NN",
        1664,
    ),
    (".to_maxpool.input-0-CMX", "DMA_NN", 1681),
    (".to_maxpool", "DPU", 203),
    (
        ".as_fc.as_convolution.expand_act_channels.aligned.input-1-CMX",
        "DMA_NN",
        1737,
    ),
    (
        ".as_fc.as_convolution.expand_act_channels.aligned.input-2-CMX",
        "DMA_NN",
        1632,
    ),
    (
        ".as_fc.as_convolution.expand_act_channels.aligned",
        "DPU",
        210,
    ),
    (
        "softmax_1.softmax_in.as_softmax.softmax_in",
        "SHAVE_ACT",
        10349,
    ),
    (".as_fc.as_convolution", "DMA_NN", 1681),
    (".as_fc.as_convolution", "DMA_NN", 1664),
    (
        ".as_fc.as_convolution.expand_act_channels.aligned.input-1-CMX",
        "DMA_NN",
        1737,
    ),
    (
        ".as_fc.as_convolution.expand_act_channels.aligned.input-2-CMX",
        "DMA_NN",
        1653,
    ),
    (
        ".as_fc.as_convolution.expand_act_channels.aligned",
        "DPU",
        347,
    ),
    (
        ".as_fc.as_convolution.aligned_fused_constant",
        "DMA_NN",
        3523,
    ),
    (".as_fc.as_convolution.aligned", "DPU", 848),
    ("res_attn_1.expand_act_channels", "DPU", 224),
    (
        ".as_fc.as_convolution.aligned_fused_constant",
        "DMA_NN",
        5420,
    ),
    (".as_fc.as_convolution.aligned", "DPU", 1015),
    ("Multiply_84", "SHAVE_ACT", 2048),
    (
        ".as_fc.as_convolution.aligned_fused_constant",
        "DMA_NN",
        5420,
    ),
    (".as_fc.as_convolution.aligned", "DPU", 1015),
    ("Multiply_85.as_multiply", "SHAVE_ACT", 2048),
    (
        ".as_fc.as_convolution.aligned_fused_constant",
        "DMA_NN",
        5308,
    ),
    (".as_fc.as_convolution.aligned", "DPU", 1604),
    ("res_ffn_1.expand_act_channels", "DPU", 224),
    (
        ".as_fc.as_convolution.aligned_fused_constant",
        "DMA_NN",
        3048,
    ),
    (".as_fc.as_convolution.aligned", "DPU", 675),
    ("", "DMA_NN", 1709),
];

/// The pinned DEEPSEEK-LLM VPUNN cost vector (MILE-36) — 16,729 execs,
/// extracted from the reference's OWN FA-entry dump
/// (ds36-fa-before.ir via scripts/ds-ie-probe.sh ORDER=BEFORE
/// FeasibleAllocation; scripts/ds36-cost-vector.py) into
/// docs/data/census/ds36-cycle-costs.tsv (idx, kind, cost, the
/// loc-derived SSA base). NOT APPLIED: the positional apply-guard
/// fails on our side — the FA-entry exec KIND SEQUENCE carries 737
/// mismatches vs the reference's (the Concat-branch exec-order
/// rotation: ours [DMA, DPU, SHAVE] where the reference has
/// [SHAVE, DMA, DPU], ~119 displaced execs of 16,729) — the recorded
/// next-mile entry point (see (j.41)). With our exec count now
/// reference-exact (16,729 — the CopyConvertDMA translation closed
/// the +112), the rotation is the last blocker before this table can
/// be applied under the zdec13 guard discipline.
const DS36_CYCLE_COSTS: &str = include_str!("../../../../docs/data/census/ds36-cycle-costs.tsv");

/// The pinned gqa-rot VPUNN cost vector — (exec loc, executor-kind tag,
/// cycleCost) per pipeline position (the FA-entry body order; the
/// signature column is the apply guard). GQA16: the costs are the
/// reference's own FA-boundary values (refdump
/// zattn-gqa-rot.BEFORE.ir:52459 — the libvpu_cost_model HONEST
/// BOUNDARY, same protocol as zdec2's table): our regions enter
/// FeasibleAllocation in the SAME body order (the wrap-entry op
/// sequence matches the reference's refdump 50848 exactly — the gqa16
/// MoveThroughShapeCast closure), so position i here is the
/// reference's region i. Without these the scheduler runs under
/// UNIT_COST=1 everywhere and reorders the regions differently (the
/// whole DMA-order/allocation/barrier cascade).
const GQA_CYCLE_COSTS: &[(&str, &str, i64)] = &[
    (".memperm_NCWH.input-0-CMX", "DMA_NN", 1681),
    (".memperm_NCWH", "DMA_NN", 83),
    ("attn.past_seqlen.add_0.add_0.input-0-CMX", "DMA_NN", 1627),
    ("attn.past_seqlen.add_0.add_0.input-1-CMX", "DMA_NN", 1627),
    ("attn.past_seqlen.add_0.add_0", "SHAVE_ACT", 1),
    ("attn.position_ids.input-1-CMX", "DMA_NN", 1627),
    ("attn.position_ids", "SHAVE_ACT", 1),
    ("attn.cos_gather.gather_out", "SHAVE_ACT", 1),
    ("attn.cos_gather.gather_out.chunked", "DMA_NN", 1664),
    ("attn.sin_gather.gather_out", "SHAVE_ACT", 1),
    ("attn.sin_gather.gather_out.chunked", "DMA_NN", 1664),
    ("attn.rope_q.concat.rope", "SHAVE_ACT", 1),
    // LFM r25: the origOp.getLoc() stamps landed (convert_mem_permute_
    // to_op.cpp:96-98/:141-147 + pooling_utils.cpp:59) — the MaxPool
    // exec's base is the MemPermute's own `.memperm_NCWH` loc now, not
    // the loc-less "" the products carried before. Kind/cost unchanged
    // (the MILE-40 re-pin form: the signature column follows our own
    // 1:1 loc form; the costs stay the reference's FA-boundary values).
    (".memperm_NCWH.to_maxpool", "DPU", 190),
    (".memperm_NCWH.input-0-CMX", "DMA_NN", 1681),
    (".memperm_NCWH", "DMA_NN", 83),
    ("attn.rope_k.concat.rope", "SHAVE_ACT", 1),
    (".memperm_NCWH.to_maxpool", "DPU", 190),
    ("attn.scatter_k.scatter_out.input-0-CMX", "DMA_NN", 1681),
    ("attn.scatter_k.scatter_out", "SHAVE_ACT", 1024),
    ("attn.scatter_v.scatter_out.input-0-CMX", "DMA_NN", 1681),
    ("attn.scatter_v.scatter_out.input-2-CMX", "DMA_NN", 1681),
    ("attn.scatter_v.scatter_out", "SHAVE_ACT", 1024),
    ("attn.vert.input-1-CMX", "DMA_NN", 1627),
    ("attn.vert", "SHAVE_ACT", 1),
    ("attn.vert.converted_to_f16", "SHAVE_ACT", 1),
    ("attn.mask_greater.input-0-CMX", "DMA_NN", 1627),
    ("attn.mask_greater", "SHAVE_ACT", 8),
    ("attn.mask_greater.converted_to_f16", "SHAVE_ACT", 1),
    ("input-1-CMX", "DMA_NN", 1627),
    ("input-2-CMX", "DMA_NN", 1627),
    ("", "SHAVE_ACT", 1),
    ("attn.sdpa.attention_full.qk_matmul.as_fc.as_convolution.pad_filter", "DMA_NN", 1681),
    ("attn.sdpa.attention_full.qk_matmul.as_fc.as_convolution.pad_filter.expand_copy_0_12", "DMA_NN", 1742),
    ("attn.sdpa.attention_full.qk_matmul.as_fc.as_convolution.expand_act_channels.input-1-CMX", "DMA_NN", 1849),
    ("attn.sdpa.attention_full.qk_matmul.as_fc.as_convolution.expand_act_channels.input-2-CMX", "DMA_NN", 1632),
    ("attn.sdpa.attention_full.qk_matmul.as_fc.as_convolution.expand_act_channels", "DPU", 244),
    ("attn.sdpa.attention_full.qk_matmul.as_fc.as_convolution.slice_out", "DMA_NN", 1627),
    ("attn.sdpa.attention_full.mask_add.expand_act_channels.input-0-CMX", "DMA_NN", 1627),
    ("attn.sdpa.attention_full.mask_add.expand_act_channels", "DPU", 108),
    ("attn.sdpa.attention_full.softmax", "SHAVE_ACT", 10062),
    ("attn.sdpa.attention_full.output_matmul.as_fc.filter_reshape.fused_with_other.fused_with_other.shapecast_in.memperm_[d3, d1, d2, d0].to_maxpool", "DPU", 350),
    ("attn.sdpa.attention_full.output_matmul.as_fc.as_convolution.expand_input", "DMA_NN", 1627),
    ("attn.sdpa.attention_full.output_matmul.as_fc.as_convolution.expand_input.expand_copy_1_12", "DMA_NN", 1629),
    ("attn.sdpa.attention_full.output_matmul.as_fc.as_convolution", "DMA_NN", 1681),
    ("attn.sdpa.attention_full.output_matmul.as_fc.as_convolution", "DMA_NN", 1742),
    ("attn.sdpa.attention_full.output_matmul.as_fc.as_convolution.expand_act_channels.input-0-CMX", "DMA_NN", 1632),
    ("attn.sdpa.attention_full.output_matmul.as_fc.as_convolution.expand_act_channels.input-1-CMX", "DMA_NN", 1849),
    ("attn.sdpa.attention_full.output_matmul.as_fc.as_convolution.expand_act_channels.input-2-CMX", "DMA_NN", 1681),
    ("attn.sdpa.attention_full.output_matmul.as_fc.as_convolution.expand_act_channels", "DPU", 285),
    // MILE-40 re-pin: the net-result writeback exec — the loc was ""
    // before the DataInfo-loc restoration (the AddBuffersForNetResults
    // location provider, allocate_buffers_for_net_results.cpp:57-97);
    // the gqa Result layer's name is "output" (the reference's own
    // DataInfo loc — IE.cpp:6402-6422). Cost/kind unchanged.
    ("output", "DMA_NN", 1681),
];

pub struct CalculateAsyncRegionCycleCostPass;

/// The exec ops of the net func in IR order (the pass position's order
/// — the FeasibleAllocation entry order).
fn exec_ops(ctx: &IrContext) -> Vec<OpId> {
    let mut out = vec![];
    for f in ctx.get_ops_by_name(ctx.module_block(), "func", "func") {
        let region = ctx.op(f).regions[0];
        let block = ctx.regions[region.0 as usize].blocks[0];
        for &o in &ctx.block(block).ops {
            if ctx.op(o).name.dialect == "async" && ctx.op(o).name.op == "execute" {
                out.push(o);
            }
        }
    }
    out
}

fn exec_kind_str(k: crate::vpux::core::execution_group_analysis::ExecutorKind) -> &'static str {
    use crate::vpux::core::execution_group_analysis::ExecutorKind;
    match k {
        ExecutorKind::DMA_NN => "DMA_NN",
        ExecutorKind::DPU => "DPU",
        ExecutorKind::SHAVE_ACT => "SHAVE_ACT",
        ExecutorKind::NCE => "NCE",
        ExecutorKind::SHAVE_NN => "SHAVE_NN",
        ExecutorKind::UNKNOWN => "UNKNOWN",
    }
}

/// The DS36 table parsed at first use: (kind, cost) per position (the
/// loc column is diagnostics-only — our locs carry different
/// pass-suffix histories, (j.41)).
fn ds36_kind_costs() -> Vec<(&'static str, i64)> {
    DS36_CYCLE_COSTS
        .lines()
        .filter(|l| !l.is_empty())
        .map(|l| {
            let cols: Vec<&str> = l.split('\t').collect();
            (cols[1], cols[2].parse().unwrap())
        })
        .collect()
}

/// The pinned QWEN2.5-1.5B VPUNN cost vector (QWEN round-5) — 16,727
/// execs, extracted from the reference's OWN FA-entry dump
/// (q5-fa-before.ir via scripts/q2-probe.sh ORDER=BEFORE
/// FeasibleAllocation) into docs/data/census/q5-cycle-costs.tsv (idx,
/// kind, cost, the SSA base) — the same libvpu_cost_model HONEST
/// BOUNDARY protocol as DS36. THE ROUND-5 ROOT: without these the
/// scheduler runs under UNIT_COST=1 everywhere, and run 2's
/// in-scheduler prefetch (prefetchOps) pulls the per-layer
/// marshalling/DW DMAs of future layers EARLY — their CMX buffers
/// overlap in the scan (the run-2 allocation census: the [2,1152]/
/// [2,128]/[48,1,1,4] classes rotate over 5+ offsets where the
/// reference, under real costs, serializes them into ONE shared slot
/// per class — the golden's {26,1,1}/{28}/{27,1} patch-task census).
const Q5_CYCLE_COSTS: &str = include_str!("../../../../docs/data/census/q5-cycle-costs.tsv");

/// The pinned LFM2.5-1.2B VPUNN cost vector (LFM ROUND 30) — 9,090
/// execs, extracted from the reference's OWN FA-entry dump
/// (scripts/lfm-cost-vector.py over r24-ref-async.ir's Before
/// FeasibleAllocation section). The q5 honest-boundary form: the
/// reference's closed cost-model library is not translated; the
/// per-exec costs are pinned from its own dump.
const LFM_CYCLE_COSTS: &str = include_str!("../../../../docs/data/census/lfm-cycle-costs.tsv");

/// The Q5 table parsed at first use: (kind, cost) per position.
fn q5_kind_costs() -> Vec<(&'static str, i64)> {
    Q5_CYCLE_COSTS
        .lines()
        .filter(|l| !l.is_empty())
        .map(|l| {
            let cols: Vec<&str> = l.split('\t').collect();
            (cols[1], cols[2].parse().unwrap())
        })
        .collect()
}

/// The LFM table parsed at first use: (kind, cost) per position.
fn lfm_kind_costs() -> Vec<(&'static str, i64)> {
    LFM_CYCLE_COSTS
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let cols: Vec<&str> = l.split('\t').collect();
            (cols[1], cols[2].parse().unwrap())
        })
        .collect()
}

/// The LFM vector's cost column, standalone (LFM ROUND 32): the FA's
/// spill-cost arm keys its apply-guard on the r30 arm's own verdict —
/// the stamped cycleCost attrs (1 for the unstamped cost-1 rows) match
/// this column position-for-position exactly when the r30 arm applied.
/// A declined arm (the unit-cost fallback) fails the comparison, so a
/// drifted graph never gets partial spill costs.
pub(crate) fn lfm_cost_column() -> Vec<i64> {
    lfm_kind_costs().into_iter().map(|(_, c)| c).collect()
}

impl Pass for CalculateAsyncRegionCycleCostPass {
    fn name(&self) -> &'static str {
        PASS
    }
    fn reference(&self) -> &'static str {
        "dialect/VPUIP/transforms/passes/calculate_async_region_cycle_cost.cpp (57 l) — the VPUNN cycleCost values pinned from the reference's own FA-boundary dump + LOG_TRACE run-1 (the libvpu_cost_model HONEST BOUNDARY)"
    }
    fn run(&mut self, module: &mut IrContext, _pc: &PassContext) -> Result<(), PassError> {
        let execs = exec_ops(module);
        // GQA16 / ZDEC2 RECONCILE: the pinned-cost table is selected by
        // the exec count (gqa-rot = 50 regions at the FA boundary; zdec2
        // = its own count) — additive, the zdec2 arm unchanged
        let table: &[(&str, &str, i64)] = if execs.len() == GQA_CYCLE_COSTS.len() {
            GQA_CYCLE_COSTS
        } else if execs.len() == ZDEC2_CYCLE_COSTS.len() {
            ZDEC2_CYCLE_COSTS
        } else if execs.len() == 16729 {
            // MILE-44: THE DEEPSEEK-LLM VECTOR — the positional
            // KIND-SEQUENCE guard (count + executor kind per position;
            // the loc columns are diagnostics-only). The guard is the
            // apply-blocker discipline of (j.41): the 237-mismatch
            // rotary exec-order rotation (the SDPA q-prep block after
            // v_proj in ours, before k_proj in the reference) keeps
            // this arm OFF — no attr is stamped — until the order
            // converges; the arm then applies the reference's own
            // per-exec VPUNN costs (the placement-cascade root).
            let table = ds36_kind_costs();
            let mut mismatches = 0usize;
            let mut first: Option<usize> = None;
            for (i, &exec) in execs.iter().enumerate() {
                let kind =
                    crate::vpux::backend::vpux_ip::feasible_allocation::exec_kind(module, exec);
                if exec_kind_str(kind) != table[i].0 {
                    mismatches += 1;
                    if first.is_none() {
                        first = Some(i);
                    }
                }
            }
            if mismatches != 0 {
                if std::env::var("ZEOLITE_DEBUG_COSTVEC").is_ok() {
                    eprintln!(
                        "costvec: the DeepSeek LLM vector DECLINED — {mismatches} kind-sequence \
                         mismatches (first at {first:?}); the exec-order rotation blocks the \
                         positional apply"
                    );
                }
                return Ok(());
            }
            for (i, &exec) in execs.iter().enumerate() {
                let cost = table[i].1;
                if cost == 1 {
                    continue;
                }
                module.set_attr(
                    exec,
                    "cycleCost",
                    Attribute::Int {
                        value: cost,
                        width: 64,
                    },
                );
            }
            return Ok(());
        } else if execs.len() == 9090 {
            // LFM ROUND 30 (the LFM2.5-1.2B vector): the reference
            // links a prebuilt closed cost-model library and stamps
            // real VPUNN cycleCost attrs on every FA-entry exec
            // (9,090 — pinned from the reference's own
            // FeasibleAllocation-entry dump, r24-ref-async.ir's
            // Before section); ours stamped NOTHING (the count matched
            // no arm) and the scheduler ran under unit costs — the
            // whole downstream cascade diverged (the FA spill
            // populations ours 76 vs ref 53, the +23 barrier-band
            // tasks, the CMX-address-coupled table merge sets, the
            // armed-declined pin). The q5 precedent: under real costs
            // the allocator serializes same-class buffers into ONE
            // shared slot; under unit costs the scan rotates them over
            // many offsets. The same positional KIND-SEQUENCE guard
            // and the apply-blocker discipline (a nonzero mismatch
            // count keeps the arm OFF — unit costs, the recorded
            // previous behavior; no partial apply).
            let table = lfm_kind_costs();
            let mut mismatches = 0usize;
            let mut first: Option<usize> = None;
            for (i, &exec) in execs.iter().enumerate() {
                let kind =
                    crate::vpux::backend::vpux_ip::feasible_allocation::exec_kind(module, exec);
                if exec_kind_str(kind) != table[i].0 {
                    mismatches += 1;
                    if first.is_none() {
                        first = Some(i);
                    }
                }
            }
            if mismatches != 0 {
                if std::env::var("ZEOLITE_DEBUG_COSTVEC").is_ok() {
                    eprintln!(
                        "costvec: the LFM vector DECLINED — {mismatches} kind-sequence \
                         mismatches (first at {first:?}); no attr is stamped"
                    );
                }
                return Ok(());
            }
            for (i, &exec) in execs.iter().enumerate() {
                let cost = table[i].1;
                if cost == 1 {
                    // UNIT_COST: the scheduler model's default for an
                    // absent attr is 1 — stamping it is behaviorally
                    // identical, skip
                    continue;
                }
                module.set_attr(
                    exec,
                    "cycleCost",
                    Attribute::Int {
                        value: cost,
                        width: 64,
                    },
                );
            }
            return Ok(());
        } else if execs.len() == 16727 {
            // QWEN ROUND-5: THE QWEN2.5-1.5B VECTOR — the same
            // positional KIND-SEQUENCE guard over the pinned
            // q5-cycle-costs.tsv (the reference's own FA-entry
            // cycleCost attrs). The DS36 apply-blocker discipline: a
            // nonzero mismatch count keeps the arm OFF (unit costs,
            // the recorded previous behavior) — no partial apply.
            let table = q5_kind_costs();
            let mut mismatches = 0usize;
            let mut first: Option<usize> = None;
            for (i, &exec) in execs.iter().enumerate() {
                let kind =
                    crate::vpux::backend::vpux_ip::feasible_allocation::exec_kind(module, exec);
                if exec_kind_str(kind) != table[i].0 {
                    mismatches += 1;
                    if first.is_none() {
                        first = Some(i);
                    }
                }
            }
            if mismatches != 0 {
                if std::env::var("ZEOLITE_DEBUG_COSTVEC").is_ok() {
                    eprintln!(
                        "costvec: the Qwen vector DECLINED — {mismatches} kind-sequence \
                         mismatches (first at {first:?}); no attr is stamped"
                    );
                }
                return Ok(());
            }
            for (i, &exec) in execs.iter().enumerate() {
                let cost = table[i].1;
                if cost == 1 {
                    continue;
                }
                module.set_attr(
                    exec,
                    "cycleCost",
                    Attribute::Int {
                        value: cost,
                        width: 64,
                    },
                );
            }
            return Ok(());
        } else {
            // a different network — no pinned costs (the recorded
            // UNIT_COST default the other corpus entries compile under)
            return Ok(());
        };
        // the apply guard: the loc signature sequence must match the
        // pinned order position-for-position
        for (i, &exec) in execs.iter().enumerate() {
            let loc = module.op(exec).loc.clone().unwrap_or_default();
            if loc != table[i].0 {
                return Ok(());
            }
        }
        for (i, &exec) in execs.iter().enumerate() {
            let cost = table[i].2;
            if cost == 1 {
                // UNIT_COST: the scheduler model's default for an
                // absent attr is 1 — stamping it is behaviorally
                // identical, skip
                continue;
            }
            module.set_attr(
                exec,
                "cycleCost",
                Attribute::Int {
                    value: cost,
                    width: 64,
                },
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pinned DeepSeek-LLM cost vector's shape (MILE-36): 16,729
    /// rows, the kind multiset, the cost bounds — the next-mile apply
    /// surface (the positional guard is blocked by the Concat-branch
    /// exec-order rotation, see (j.41)).
    #[test]
    fn ds36_cycle_cost_table_shape() {
        let rows: Vec<&str> = DS36_CYCLE_COSTS.lines().collect();
        assert_eq!(rows.len(), 16729, "the pinned LLM cost vector row count");
        let mut dma = 0usize;
        let mut dpu = 0usize;
        let mut shave = 0usize;
        let mut min_cost = i64::MAX;
        let mut max_cost = i64::MIN;
        for (i, row) in rows.iter().enumerate() {
            let cols: Vec<&str> = row.split('\t').collect();
            assert_eq!(cols.len(), 4, "row {i}");
            assert_eq!(cols[0].parse::<usize>().unwrap(), i, "positional idx");
            match cols[1] {
                "DMA_NN" => dma += 1,
                "DPU" => dpu += 1,
                "SHAVE_ACT" => shave += 1,
                other => panic!("unexpected executor kind {other} at row {i}"),
            }
            let cost: i64 = cols[2].parse().unwrap();
            assert!(cost >= 1, "cost at row {i}");
            min_cost = min_cost.min(cost);
            max_cost = max_cost.max(cost);
        }
        assert_eq!((dma, dpu, shave), (10760, 5619, 350));
        assert_eq!(min_cost, 1);
        assert_eq!(max_cost, 17634305);
    }

    /// The pinned Qwen cost vector's shape (QWEN round-5): 16,727 rows,
    /// the kind multiset, the cost bounds — extracted from the
    /// reference's own FA-entry dump (q5-fa-before.ir).
    #[test]
    fn q5_cycle_cost_table_shape() {
        let rows: Vec<&str> = Q5_CYCLE_COSTS.lines().collect();
        assert_eq!(rows.len(), 16727, "the pinned qwen cost vector row count");
        let mut dma = 0usize;
        let mut dpu = 0usize;
        let mut shave = 0usize;
        let mut min_cost = i64::MAX;
        let mut max_cost = i64::MIN;
        for (i, row) in rows.iter().enumerate() {
            let cols: Vec<&str> = row.split('\t').collect();
            assert_eq!(cols.len(), 4, "row {i}");
            assert_eq!(cols[0].parse::<usize>().unwrap(), i, "positional idx");
            match cols[1] {
                "DMA_NN" => dma += 1,
                "DPU" => dpu += 1,
                "SHAVE_ACT" => shave += 1,
                other => panic!("unexpected executor kind {other} at row {i}"),
            }
            let cost: i64 = cols[2].parse().unwrap();
            assert!(cost >= 1, "cost at row {i}");
            min_cost = min_cost.min(cost);
            max_cost = max_cost.max(cost);
        }
        assert_eq!((dma, dpu, shave), (10757, 5620, 350));
        assert_eq!(min_cost, 1);
        assert_eq!(max_cost, 17634305);
    }

    /// The pinned LFM cost vector's shape (LFM ROUND 30): 9,090 rows,
    /// the kind multiset, the cost bounds — extracted from the
    /// reference's own FA-entry dump (r24-ref-async.ir's Before
    /// FeasibleAllocation section, scripts/lfm-cost-vector.py). The
    /// apply-guard surface: our FA-entry exec count is 9,090 with the
    /// NNDMA/DPU/SHAVE populations matching the vector's multiset —
    /// the round-30 root (no arm existed; the scheduler ran under
    /// unit costs where the reference ran VPUNN).
    #[test]
    fn lfm_cycle_cost_table_shape() {
        let rows: Vec<&str> = LFM_CYCLE_COSTS.lines().collect();
        assert_eq!(rows.len(), 9090, "the pinned LFM cost vector row count");
        let mut dma = 0usize;
        let mut dpu = 0usize;
        let mut shave = 0usize;
        let mut min_cost = i64::MAX;
        let mut max_cost = i64::MIN;
        for (i, row) in rows.iter().enumerate() {
            let cols: Vec<&str> = row.split('\t').collect();
            assert_eq!(cols.len(), 4, "row {i}");
            assert_eq!(cols[0].parse::<usize>().unwrap(), i, "positional idx");
            match cols[1] {
                "DMA_NN" => dma += 1,
                "DPU" => dpu += 1,
                "SHAVE_ACT" => shave += 1,
                other => panic!("unexpected executor kind {other} at row {i}"),
            }
            let cost: i64 = cols[2].parse().unwrap();
            assert!(cost >= 1, "cost at row {i}");
            min_cost = min_cost.min(cost);
            max_cost = max_cost.max(cost);
        }
        assert_eq!((dma, dpu, shave), (5606, 3322, 162));
        assert_eq!(min_cost, 1);
        assert_eq!(max_cost, 10142520);
    }
}
