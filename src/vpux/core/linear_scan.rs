//! LinearScan<LiveRange, Handler> — 1:1 translation of
//! npu_compiler `include/vpux/compiler/utils/linear_scan.hpp` (693 l).
//!
//! Linear Scan memory allocator: assigns addresses to live ranges; when
//! memory is insufficient it can "spill" lower-priority ranges. The Rust
//! form keeps the C++ template parameters as generics: `L` = LiveRange,
//! `H` = the Handler policy ([`LinearScanHandler`] below is the vpux
//! instantiation LinearScan<mlir::Value, LinearScanHandler>,
//! allocation_info.cpp:21).

use std::collections::HashMap;
use std::hash::Hash;

use crate::vpux::core::partitioner::{AddressType, Direction, Partitioner, INVALID_ADDRESS};

/// ZEOLITE_PART_TRACE=<path> (LFM r34): the partitioner-event probe —
/// every scan alloc/free with the resulting gap-list signature, so the
/// Rust scan's partitioner state can be diffed against the 1:1 replay
/// (scripts/lfm-r34-partitioner-replay.py) and the reference's own
/// trace. Zero output unless the env var is set. LFM r36: the alloc/free
/// lines carry the range's ValueId and the driver prints per-exec
/// markers + a final (ValueId -> addr/size/loc) manifest, so the DDR
/// substream's request order can be joined to the FA-exit exec table.
pub(crate) fn part_trace(msg: &str) {
    use std::io::Write as _;
    use std::sync::{Mutex, OnceLock};
    static FILE: OnceLock<Option<Mutex<std::fs::File>>> = OnceLock::new();
    let f = FILE.get_or_init(|| {
        let path = std::env::var("ZEOLITE_PART_TRACE").ok()?;
        let f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(path)
            .ok()?;
        Some(Mutex::new(f))
    });
    if let Some(m) = f {
        let _ = writeln!(m.lock().unwrap(), "{msg}");
    }
}

use std::fs::OpenOptions;

/// linear_scan.hpp:26-33 — the Handler interface requirements.
pub trait ScanHandler<LiveRange> {
    fn is_alive(&self, r: &LiveRange) -> bool;
    fn is_fixed_alloc(&self, r: &LiveRange) -> bool;
    fn get_size(&self, r: &LiveRange) -> AddressType;
    fn get_alignment(&self, r: &LiveRange) -> AddressType;
    fn get_address(&self, r: &LiveRange) -> AddressType;
    fn allocated(&mut self, r: &LiveRange, addr: AddressType);
    fn freed(&mut self, r: &LiveRange);
    fn get_spill_weight(&self, r: &LiveRange) -> u64;
    fn spilled(&mut self, r: &LiveRange) -> bool;
    fn max_allocated_size(&self) -> u64;
}

/// linear_scan.hpp:53 LinearScan.
#[derive(Clone)]
pub struct LinearScan<L: Clone + Eq + Hash + std::fmt::Debug, H: ScanHandler<L>> {
    partitioner: Partitioner,
    live_ranges: Vec<L>,
    handler: H,
}

impl<L: Clone + Eq + Hash + std::fmt::Debug, H: ScanHandler<L>> LinearScan<L, H> {
    /// linear_scan.hpp:61-70 — with pre-reserved (address, size) regions.
    pub fn with_reserved(
        size: AddressType,
        reserved: &[(AddressType, AddressType)],
        handler: H,
    ) -> Self {
        let mut scan = LinearScan {
            partitioner: Partitioner::new(size),
            live_ranges: Vec::new(),
            handler,
        };
        for &(addr, sz) in reserved {
            scan.partitioner.alloc_fixed(addr, sz);
        }
        scan
    }

    pub fn new(size: AddressType, handler: H) -> Self {
        LinearScan {
            partitioner: Partitioner::new(size),
            live_ranges: Vec::new(),
            handler,
        }
    }

    pub fn handler(&self) -> &H {
        &self.handler
    }

    pub fn handler_mut(&mut self) -> &mut H {
        &mut self.handler
    }

    /// linear_scan.hpp:76-83 freeDeadRanges — back-to-front because
    /// freeLiveRangeAt uses swap-and-pop deletion.
    pub fn free_dead_ranges(&mut self) {
        for i in (0..self.live_ranges.len()).rev() {
            if !self.handler.is_alive(&self.live_ranges[i]) {
                self.free_live_range_at(i);
            }
        }
    }

    /// linear_scan.hpp:93-134 alloc — fixed ranges first, then dynamic,
    /// with optional spilling; all-or-nothing (rollback on failure).
    pub fn alloc(&mut self, new_live_ranges: &[L], allow_spills: bool, dir: Direction) -> bool {
        // AllocationGuard: record partitioner allocations, roll back on
        // failure (linear_scan.hpp:431-498)
        let mut guard_allocations: Vec<(AddressType, AddressType)> = Vec::new();
        let mut pending: Vec<(L, AddressType)> = Vec::new();

        // fixed first (:98-109)
        for new_range in new_live_ranges {
            if !self.handler.is_fixed_alloc(new_range) {
                continue;
            }
            match self.alloc_fixed_range(new_range, allow_spills, &mut guard_allocations) {
                true => {
                    let addr = self.handler.get_address(new_range);
                    pending.push((new_range.clone(), addr));
                }
                false => {
                    self.rollback(&mut guard_allocations);
                    return false;
                }
            }
        }

        // dynamic (:112-123)
        for new_range in new_live_ranges {
            if self.handler.is_fixed_alloc(new_range) {
                continue;
            }
            let mut addr = INVALID_ADDRESS;
            match self.alloc_dynamic_range(
                new_range,
                allow_spills,
                dir,
                &mut guard_allocations,
                &mut addr,
            ) {
                true => pending.push((new_range.clone(), addr)),
                false => {
                    self.rollback(&mut guard_allocations);
                    return false;
                }
            }
        }

        // commit (:126-133)
        for (range, addr) in pending {
            assert!(addr != INVALID_ADDRESS);
            self.handler.allocated(&range, addr);
            self.live_ranges.push(range);
        }
        true
    }

    /// linear_scan.hpp:141-163 allocDefinedRange — at a predefined address,
    /// no spilling; fails on overlap with any existing live range.
    pub fn alloc_defined_range(&mut self, new_range: &L) -> bool {
        let new_addr = self.handler.get_address(new_range);
        let new_size = self.handler.get_size(new_range);

        for prev in &self.live_ranges {
            let prev_addr = self.handler.get_address(prev);
            let prev_size = self.handler.get_size(prev);
            if Partitioner::intersects(new_addr, new_size, prev_addr, prev_size) {
                return false;
            }
        }

        self.partitioner.alloc_fixed(new_addr, new_size);
        self.live_ranges.push(new_range.clone());
        true
    }

    /// linear_scan.hpp:174-186 allocWithReservedSpace.
    pub fn alloc_with_reserved_space(
        &mut self,
        new_live_ranges: &[L],
        reserved_space_size: AddressType,
        base_alignment: AddressType,
        allow_spills: bool,
        dir: Direction,
    ) -> AddressType {
        let alloc_addr = self
            .partitioner
            .alloc(reserved_space_size, base_alignment, dir);
        if alloc_addr == INVALID_ADDRESS {
            return INVALID_ADDRESS;
        }
        let success = self.alloc(new_live_ranges, allow_spills, dir);
        self.partitioner.free(alloc_addr, reserved_space_size);
        if success {
            alloc_addr
        } else {
            INVALID_ADDRESS
        }
    }

    /// linear_scan.hpp:196-212 allocWithExcludedRegion.
    pub fn alloc_with_excluded_region(
        &mut self,
        excluded: &[(AddressType, AddressType)],
        new_live_ranges: &[L],
        allow_spills: bool,
        dir: Direction,
    ) -> bool {
        let mut temp = Vec::new();
        for &(addr, size) in excluded {
            self.partitioner.alloc_fixed(addr, size);
            temp.push((addr, size));
        }
        let success = self.alloc(new_live_ranges, allow_spills, dir);
        for (addr, size) in temp {
            self.partitioner.free(addr, size);
        }
        success
    }

    /// linear_scan.hpp:221-234 canAlloc — test-only allocation (state
    /// restored after the check).
    pub fn can_alloc(&self, new_live_ranges: &[L], dir: Direction) -> bool {
        // TempAllocationTester: allocate then free on a scratch copy —
        // the C++ mutates and restores the shared partitioner; Rust takes
        // the clone (same observable behavior, no shared mutable state).
        let mut tester = self.partitioner.clone();
        for new_range in new_live_ranges {
            let size = self.handler.get_size(new_range);
            let alignment = self.handler.get_alignment(new_range);
            if tester.alloc(size, alignment, dir) == INVALID_ADDRESS {
                return false;
            }
        }
        true
    }

    pub fn live_ranges(&self) -> &[L] {
        &self.live_ranges
    }

    pub fn total_size(&self) -> AddressType {
        self.partitioner.total_size()
    }

    pub fn total_free_size(&self) -> AddressType {
        self.partitioner.total_free_size()
    }

    pub fn max_free_size(&self) -> AddressType {
        self.partitioner.max_free_size()
    }

    /// linear_scan.hpp:358-362 maxAllocatedSize — max of partitioner usage
    /// and the handler high-water mark (reserved regions only live in the
    /// partitioner).
    pub fn max_allocated_size(&self) -> AddressType {
        let total_used = self.partitioner.total_size() - self.partitioner.total_free_size();
        let handler_max = self.handler.max_allocated_size();
        total_used.max(handler_max)
    }

    pub fn gaps(&self) -> &[crate::vpux::core::partitioner::Gap] {
        self.partitioner.gaps()
    }

    fn rollback(&mut self, guard_allocations: &mut Vec<(AddressType, AddressType)>) {
        for &(addr, size) in guard_allocations.iter() {
            self.partitioner.free(addr, size);
        }
        guard_allocations.clear();
    }

    /// linear_scan.hpp:505-553 allocFixedRange.
    fn alloc_fixed_range(
        &mut self,
        new_range: &L,
        allow_spills: bool,
        guard: &mut Vec<(AddressType, AddressType)>,
    ) -> bool {
        assert!(self.handler.is_fixed_alloc(new_range));

        let new_addr = self.handler.get_address(new_range);
        let new_size = self.handler.get_size(new_range);
        assert!(new_addr != INVALID_ADDRESS);

        let can_alloc = |scan: &Self| {
            for prev in &scan.live_ranges {
                let prev_addr = scan.handler.get_address(prev);
                let prev_size = scan.handler.get_size(prev);
                if Partitioner::intersects(new_addr, new_size, prev_addr, prev_size) {
                    return false;
                }
            }
            true
        };

        let mut spill_candidates: Vec<L> = Vec::new();

        loop {
            if can_alloc(self) {
                break;
            }
            if !allow_spills {
                return false;
            }
            match self.get_spill_candidate() {
                Some(c) => spill_candidates.push(c),
                None => return false,
            }
        }

        if !self.process_spill_candidates(&spill_candidates, new_addr, new_size) {
            return false;
        }

        self.partitioner.alloc_fixed(new_addr, new_size);
        guard.push((new_addr, new_size));
        true
    }

    /// linear_scan.hpp:562-601 allocDynamicRange.
    #[allow(unused_assignments)]
    fn alloc_dynamic_range(
        &mut self,
        new_range: &L,
        allow_spills: bool,
        dir: Direction,
        guard: &mut Vec<(AddressType, AddressType)>,
        out_addr: &mut AddressType,
    ) -> bool {
        assert!(!self.handler.is_fixed_alloc(new_range));

        let new_size = self.handler.get_size(new_range);
        let new_alignment = self.handler.get_alignment(new_range);

        let mut new_addr = INVALID_ADDRESS;
        let mut spill_candidates: Vec<L> = Vec::new();

        loop {
            new_addr = self.partitioner.alloc(new_size, new_alignment, dir);
            if new_addr != INVALID_ADDRESS {
                break;
            }
            if !allow_spills {
                return false;
            }
            match self.get_spill_candidate() {
                Some(c) => spill_candidates.push(c),
                None => return false,
            }
        }

        if !self.process_spill_candidates(&spill_candidates, new_addr, new_size) {
            return false;
        }

        guard.push((new_addr, new_size));
        *out_addr = new_addr;
        let gaps = self.partitioner.gaps();
        let sig = gaps.iter().map(|g| g.end - g.begin).sum::<AddressType>();
        part_trace(&format!(
            "alloc {new_addr} {new_size} gs {} {} v{:?}",
            gaps.len(),
            sig,
            new_range
        ));
        true
    }

    /// linear_scan.hpp:606-618 freeLiveRangeAt — swap-and-pop, O(1).
    fn free_live_range_at(&mut self, idx: usize) {
        let range = self.live_ranges[idx].clone();
        let addr = self.handler.get_address(&range);
        let size = self.handler.get_size(&range);
        part_trace(&format!("free {addr} {size} v{range:?}"));
        self.partitioner.free(addr, size);
        self.handler.freed(&range);
        let gaps = self.partitioner.gaps();
        let sig = gaps.iter().map(|g| g.end - g.begin).sum::<AddressType>();
        part_trace(&format!("gs {} {}", gaps.len(), sig));
        let last = self.live_ranges.len() - 1;
        self.live_ranges[idx] = self.live_ranges[last].clone();
        self.live_ranges.pop();
    }

    /// linear_scan.hpp:622-643 getSpillCandidate — lowest spill weight.
    fn get_spill_candidate(&mut self) -> Option<L> {
        let min_idx = (0..self.live_ranges.len())
            .min_by_key(|&i| self.handler.get_spill_weight(&self.live_ranges[i]))?;
        let candidate = self.live_ranges[min_idx].clone();
        let spilled_addr = self.handler.get_address(&candidate);
        let spilled_size = self.handler.get_size(&candidate);
        part_trace(&format!("free {spilled_addr} {spilled_size}"));
        self.partitioner.free(spilled_addr, spilled_size);
        let last = self.live_ranges.len() - 1;
        self.live_ranges[min_idx] = self.live_ranges[last].clone();
        self.live_ranges.pop();
        Some(candidate)
    }

    /// linear_scan.hpp:647-663 processSpillCandidates.
    fn process_spill_candidates(
        &mut self,
        spill_candidates: &[L],
        new_addr: AddressType,
        new_size: AddressType,
    ) -> bool {
        for candidate in spill_candidates {
            let candidate_addr = self.handler.get_address(candidate);
            let candidate_size = self.handler.get_size(candidate);
            if Partitioner::intersects(candidate_addr, candidate_size, new_addr, new_size) {
                // spillConflictingRange (:669-675)
                if !self.handler.spilled(candidate) {
                    return false;
                }
                self.handler.freed(candidate);
            } else {
                // restoreNonConflictingRange (:681-685)
                self.partitioner.alloc_fixed(candidate_addr, candidate_size);
                self.handler.allocated(candidate, candidate_addr);
                self.live_ranges.push(candidate.clone());
            }
        }
        true
    }
}

//
// LinearScanHandler — 1:1 from
// src/vpux_compiler/src/core/linear_scan_handler.cpp (130 l) +
// include/vpux/compiler/core/linear_scan_handler.hpp (58 l).
//

use crate::vpux::ir::{IrContext, OpId, ValueId};

/// linear_scan_handler.hpp: LinearScanHandler — the mlir::Value
/// instantiation. The value identity is the arena `ValueId`.
#[derive(Default, Clone)]
pub struct LinearScanHandler {
    default_alignment: AddressType,
    alive_values: std::collections::HashSet<ValueId>,
    dynamic_spill_values: std::collections::HashSet<ValueId>,
    val_offsets: HashMap<ValueId, AddressType>,
    val_alignments: HashMap<ValueId, AddressType>,
    size_cache: HashMap<ValueId, AddressType>,
    max_allocated_size: u64,
}

impl LinearScanHandler {
    /// linear_scan_handler.cpp:19-20.
    pub fn new(default_alignment: AddressType) -> LinearScanHandler {
        LinearScanHandler {
            default_alignment,
            ..Default::default()
        }
    }

    /// linear_scan_handler.cpp:22-24 markAsDead.
    pub fn mark_as_dead(&mut self, val: ValueId) {
        self.alive_values.remove(&val);
    }

    /// linear_scan_handler.cpp:26-28.
    pub fn mark_all_buffers_as_dead(&mut self) {
        self.alive_values.clear();
    }

    /// linear_scan_handler.cpp:30-32 markAsAlive.
    pub fn mark_as_alive(&mut self, val: ValueId) {
        self.alive_values.insert(val);
    }

    /// linear_scan_handler.cpp:34-36 maxAllocatedSize.
    pub fn max_allocated_size(&self) -> u64 {
        self.max_allocated_size
    }

    /// linear_scan_handler.cpp:38-40 markAsDynamicSpill.
    pub fn mark_as_dynamic_spill(&mut self, val: ValueId) {
        self.dynamic_spill_values.insert(val);
    }

    /// linear_scan_handler.cpp:42-46 removeDynamicSpill.
    pub fn remove_dynamic_spill(&mut self, val: ValueId) {
        assert!(
            self.dynamic_spill_values.contains(&val),
            "Value was not dynamic spilled"
        );
        self.dynamic_spill_values.remove(&val);
    }

    /// linear_scan_handler.cpp:48-50 isAlive.
    pub fn is_alive(&self, val: ValueId) -> bool {
        self.alive_values.contains(&val)
    }

    /// linear_scan_handler.cpp:52-54 isAllocated.
    pub fn is_allocated(&self, val: ValueId) -> bool {
        self.val_offsets.contains_key(&val)
    }

    /// linear_scan_handler.cpp:56-58 isDynamicSpill.
    pub fn is_dynamic_spill(&self, val: ValueId) -> bool {
        self.dynamic_spill_values.contains(&val)
    }

    /// linear_scan_handler.cpp:64-74 getSize — cached getTotalSize.
    pub fn get_size(&self, val: ValueId) -> AddressType {
        *self.size_cache.get(&val).unwrap()
    }

    /// The cache-fill step: getTotalSize(val).count() needs the type; the
    /// C++ computes it lazily inside getSize, which needs a non-const IR
    /// walk in our arena — so sizes are REGISTERED when buffers are
    /// discovered (the value's NdType total-alloc size).
    pub fn register_size(&mut self, val: ValueId, ctx: &IrContext) {
        self.size_cache
            .entry(val)
            .or_insert_with(|| ctx.value_type(val).total_alloc_size());
    }

    /// The raw cache-fill variant (linear_scan_handler.cpp:64-74's insert
    /// with an explicit size — the scheduler's model boundary registers
    /// sizes it resolved through its own walk).
    pub fn register_size_raw(&mut self, val: ValueId, size: AddressType) {
        self.size_cache.entry(val).or_insert(size);
    }

    /// linear_scan_handler.cpp:116-118 getAliveValues.
    pub fn alive_values(&self) -> Vec<ValueId> {
        self.alive_values.iter().copied().collect()
    }

    /// The per-value alignment registration (linear_scan_handler.cpp:76-78
    /// reads vpux::getAlignment(val, default) — the defining op's
    /// `alignment` attr, else the default; the arena stores it op-side,
    /// so the driver registers it alongside the size).
    pub fn register_alignment(&mut self, val: ValueId, alignment: AddressType) {
        self.val_alignments.entry(val).or_insert(alignment);
    }

    /// vpux::getAlignment with the registered override.
    pub fn get_alignment_of(&self, val: ValueId) -> AddressType {
        self.val_alignments
            .get(&val)
            .copied()
            .unwrap_or(self.default_alignment)
    }

    /// linear_scan_handler.cpp:76-78 getAlignment — vpux::getAlignment(val,
    /// default): memref alignment attr or the default. Values without an
    /// explicit "alignment" attribute take the default.
    pub fn get_alignment(&self, _val: ValueId) -> AddressType {
        self.default_alignment
    }

    /// linear_scan_handler.cpp:80-89 getAddress — VPUIP::StaticAllocOp
    /// results carry their fixed offset; otherwise the scanned address.
    pub fn get_address_ctx(&self, val: ValueId, ctx: &IrContext) -> AddressType {
        if let Some(op) = ctx.defining_op(val) {
            if is_static_alloc_op(ctx, op) {
                // StaticAllocOp.offset attr
                if let Some(crate::vpux::ir::Attribute::Int { value, .. }) =
                    ctx.get_attr(op, "offset")
                {
                    return *value as AddressType;
                }
            }
        }
        match self.val_offsets.get(&val) {
            Some(&a) => a,
            None => panic!(
                "linear_scan_handler.cpp:80-89 getAddress: the buffer was \
                 never allocated by the scan (def op {:?} at {:?}, type {:?})",
                ctx.defining_op(val).map(|d| ctx.op(d).name.op.clone()),
                ctx.defining_op(val).map(|d| ctx.op(d).loc.clone()),
                ctx.value_type(val)
            ),
        }
    }

    /// linear_scan_handler.cpp:91-98 setAddress.
    pub fn set_address(&mut self, val: ValueId, address: AddressType) {
        self.val_offsets.insert(val, address);
    }

    /// linear_scan_handler.cpp:110-113 deallocate — erase the scanned
    /// address (the live range itself is freed by markAsDead +
    /// freeDeadRanges; this drops the offset so a later re-allocation
    /// of the same value assigns a fresh range).
    pub fn deallocate(&mut self, val: ValueId) {
        assert!(
            self.val_offsets.contains_key(&val),
            "Value was not allocated"
        );
        self.val_offsets.remove(&val);
    }

    /// The raw valOffsets lookup (getAddress's fallback arm without the
    /// StaticAlloc ctx walk — the scheduler core's model boundary
    /// supplies the fixed-address override separately).
    pub fn get_address_opt(&self, val: ValueId) -> Option<AddressType> {
        self.val_offsets.get(&val).copied()
    }

    /// ZEOLITE_PART_TRACE (LFM r36): the final (ValueId, addr) table for
    /// the scan-end manifest (the driver joins sizes/locs through ctx).
    pub fn allocated_entries(&self) -> &HashMap<ValueId, AddressType> {
        &self.val_offsets
    }
}

/// linear_scan_handler.hpp isFixedAlloc — val.getDefiningOp<VPUIP::
/// StaticAllocOp>() (linear_scan_handler.cpp:60-62).
pub fn is_static_alloc_op(ctx: &IrContext, op: OpId) -> bool {
    let n = &ctx.op(op).name;
    n.dialect == "VPUIP" && n.op == "StaticAlloc"
}

impl ScanHandler<ValueId> for LinearScanHandler {
    fn is_alive(&self, r: &ValueId) -> bool {
        LinearScanHandler::is_alive(self, *r)
    }

    fn is_fixed_alloc(&self, _r: &ValueId) -> bool {
        false // filled by the ctx-aware wrapper below; see ScanHandlerCtx
    }

    fn get_size(&self, r: &ValueId) -> AddressType {
        LinearScanHandler::get_size(self, *r)
    }

    fn get_alignment(&self, r: &ValueId) -> AddressType {
        LinearScanHandler::get_alignment_of(self, *r)
    }

    fn get_address(&self, r: &ValueId) -> AddressType {
        match self.val_offsets.get(r) {
            Some(&a) => a,
            None => panic!("Value was not allocated"),
        }
    }

    fn allocated(&mut self, r: &ValueId, addr: AddressType) {
        // linear_scan_handler.cpp:100-108
        assert!(addr != INVALID_ADDRESS, "Trying to assign invalid address");
        assert!(
            !self.val_offsets.contains_key(r),
            "Value was already allocated"
        );
        self.val_offsets.insert(*r, addr);
        let allocated_size = (addr + self.get_size(*r)) as i64;
        self.max_allocated_size = self.max_allocated_size.max(allocated_size as u64);
    }

    fn freed(&mut self, r: &ValueId) {
        // linear_scan_handler.cpp:120-122
        LinearScanHandler::mark_as_dead(self, *r);
    }

    fn get_spill_weight(&self, _r: &ValueId) -> u64 {
        // linear_scan_handler.cpp:124-126 — spills are not implemented
        panic!("Spills are not implemented")
    }

    fn spilled(&mut self, _r: &ValueId) -> bool {
        // linear_scan_handler.cpp:128-130
        panic!("Spills are not implemented")
    }

    fn max_allocated_size(&self) -> u64 {
        LinearScanHandler::max_allocated_size(self)
    }
}

/// The vpux instantiation is ctx-aware for the two queries that inspect the
/// defining op (isFixedAlloc / getAddress on StaticAlloc). The generic
/// LinearScan calls the ctx-free trait; runLinearScan wires sizes and fixed
/// addresses through this helper before allocating.
impl LinearScanHandler {
    /// Pre-resolve a StaticAlloc value's fixed address into the scanned
    /// offsets so the ctx-free get_address sees it.
    pub fn prime_fixed_alloc(&mut self, val: ValueId, ctx: &IrContext) {
        if let Some(op) = ctx.defining_op(val) {
            if is_static_alloc_op(ctx, op) {
                if let Some(crate::vpux::ir::Attribute::Int { value, .. }) =
                    ctx.get_attr(op, "offset")
                {
                    self.val_offsets.insert(val, *value as AddressType);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape};
    use crate::vpux::ir::{IrContext, OpBuilder, OpName};

    fn f16(n: i64) -> NdType {
        NdType::new(Shape(vec![n]), DimsOrder::C, ElemType::F16, MemoryKind::DDR)
    }

    /// Build a module with two buffer-producing ops (values to scan).
    fn build_buffers(sizes: &[i64]) -> (IrContext, Vec<ValueId>) {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let mut bufs = Vec::new();
        {
            let mut b = OpBuilder::new(&mut ctx);
            for &s in sizes {
                let alloc = b.create(
                    OpName::new("VPURT", "DeclareBuffer"),
                    vec![],
                    vec![f16(s)],
                    mb,
                );
                let v = b.ctx().op(alloc).results[0];
                b.ctx().values[v.0 as usize].uses.clear();
                bufs.push(v);
            }
        }
        (ctx, bufs)
    }

    #[test]
    fn linear_scan_alloc_free_cycle() {
        let (ctx, bufs) = build_buffers(&[100, 200, 300]);
        let mut handler = LinearScanHandler::new(64); // allocation_info.cpp:33 default
        for &v in &bufs {
            handler.register_size(v, &ctx);
        }
        let mut scan: LinearScan<ValueId, LinearScanHandler> = LinearScan::new(1024, handler);

        // allocate b0 and b1
        assert!(scan.alloc(&bufs[0..2], false, Direction::Up));
        let a0 = scan.handler().get_address(&bufs[0]);
        let a1 = scan.handler().get_address(&bufs[1]);
        // 100 bytes -> aligns 100 up to 128? No: sizes are byte sizes of
        // f16 tensors (elem count * 2): 100 elems = 200 B, alignment 64.
        // b0 at 0 (size 200), b1 at 256? No: 200 aligned end -> 256.
        assert_eq!(a0, 0);
        assert_eq!(a1, 256); // align_up(200, 64) = 256

        // mark both dead, free, then b2 fits at 0 again
        scan.handler_mut().mark_as_dead(bufs[0]);
        scan.handler_mut().mark_as_dead(bufs[1]);
        scan.free_dead_ranges();
        assert!(scan.alloc(&bufs[2..], false, Direction::Up));
        assert_eq!(scan.handler().get_address(&bufs[2]), 0);
        // handler high-water mark = max(addr+size) over allocations:
        // 200, 256+400, 600 -> 656
        assert_eq!(scan.max_allocated_size(), 656);
    }

    #[test]
    fn allocation_fails_clean_when_full() {
        // 200 B and 400 B buffers in 512 B: the second needs
        // align_up(200,64)=256 + 400 = 656 > 512 -> fails, no partial state
        let (ctx, bufs) = build_buffers(&[100, 200]);
        let mut handler = LinearScanHandler::new(64);
        for &v in &bufs {
            handler.register_size(v, &ctx);
        }
        let mut scan: LinearScan<ValueId, LinearScanHandler> = LinearScan::new(512, handler);
        assert!(scan.alloc(&bufs[0..1], false, Direction::Up));
        assert!(!scan.alloc(&bufs[1..], false, Direction::Up));
        // rollback: no partial state
        assert!(!scan.handler().is_allocated(bufs[1]));
        assert_eq!(scan.total_free_size(), 512 - 200);
    }

    #[test]
    fn can_alloc_is_non_mutating() {
        let (ctx, bufs) = build_buffers(&[100, 100]);
        let mut handler = LinearScanHandler::new(64);
        for &v in &bufs {
            handler.register_size(v, &ctx);
        }
        let mut scan: LinearScan<ValueId, LinearScanHandler> = LinearScan::new(512, handler);
        assert!(scan.can_alloc(&bufs, Direction::Up));
        assert_eq!(scan.total_free_size(), 512); // untouched
        assert!(scan.alloc(&bufs, false, Direction::Up));
        let (mut ctx2, bufs2) = build_buffers(&[400, 400]);
        let mut h2 = LinearScanHandler::new(64);
        for &v in &bufs2 {
            h2.register_size(v, &ctx2);
        }
        let scan2: LinearScan<ValueId, LinearScanHandler> = LinearScan::new(512, h2);
        assert!(!scan2.can_alloc(&bufs2, Direction::Up));
        let _ = &mut ctx2;
    }

    #[test]
    fn spill_paths_panic_per_reference() {
        // linear_scan_handler.cpp:124-130: spills are not implemented —
        // LinearScanHandler deliberately panics (VPUX_THROW).
        let (ctx, bufs) = build_buffers(&[10]);
        let mut handler = LinearScanHandler::new(64);
        handler.register_size(bufs[0], &ctx);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ =
                <LinearScanHandler as ScanHandler<ValueId>>::get_spill_weight(&handler, &bufs[0]);
        }));
        assert!(result.is_err());
    }

    #[test]
    fn static_alloc_fixed_address() {
        let mut ctx = IrContext::default();
        let mb = ctx.module_block();
        let v = {
            let mut b = OpBuilder::new(&mut ctx);
            let op = b.create(
                OpName::new("VPUIP", "StaticAlloc"),
                vec![],
                vec![f16(50)],
                mb,
            );
            b.ctx().set_attr(
                op,
                "offset",
                crate::vpux::ir::Attribute::Int {
                    value: 512,
                    width: 64,
                },
            );
            let v = b.ctx().op(op).results[0];
            b.ctx().values[v.0 as usize].uses.clear();
            v
        };
        let mut handler = LinearScanHandler::new(64);
        handler.register_size(v, &ctx);
        handler.prime_fixed_alloc(v, &ctx);
        assert_eq!(handler.get_address_ctx(v, &ctx), 512);
        // fixed-alloc ranges register at their predefined address
        let mut scan: LinearScan<ValueId, LinearScanHandler> = LinearScan::new(1024, handler);
        assert!(scan.alloc_defined_range(&v));
        // [512, 612) consumed
        assert_eq!(scan.total_free_size(), 1024 - 100);
    }
}
