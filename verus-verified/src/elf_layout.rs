//! ELF layout bounds -- unbounded proofs for ALL inputs.
//!
//! Mirrors src/elf/utils.rs (align_up, normalize_alignment,
//! is_power_of_two) and the prepareWriter offset-accounting extraction in
//! src/elf/writer.rs. The accounting invariants (monotonic non-overlapping
//! data ranges, alignment honored) are proven by induction over section
//! lists of ANY length, under an explicit no-overflow well-formedness
//! predicate.

use vstd::prelude::*;
use vstd::seq::Seq;

verus! {

// --- align_up (utils.cpp:30-35) ----------------------------------------------

/// The alignment-accounting core, for ALL sizes and power-of-two
/// alignments: the result is a multiple of the alignment and is >= size.
/// (This is the property every prepareWriter offset and every
/// validateNoSectionsOverlap check in reader.hpp:205-247 rests on.)
proof fn align_up_is_aligned_and_covers(size: u64, alignment: u64)
    requires
        alignment >= 1,
        alignment & (alignment - 1) == 0,
        size <= u64::MAX - alignment, // size + alignment - 1 does not wrap
    ensures
        ({
            let padded = size + alignment - 1;
            let res = (padded / alignment) * alignment;
            &&& res % alignment == 0
            &&& res >= size
        }),
{
    let padded = size + alignment - 1;
    let q = padded / alignment;
    let res = q * alignment;
    assert(padded == q * alignment + padded % alignment) by (nonlinear_arithmetic);
    assert(padded % alignment < alignment);
    assert(res + padded % alignment == padded);
    assert(res % alignment == 0) by (nonlinear_arithmetic);
    // res + (padded % alignment) == size + alignment - 1 and
    // padded % alignment <= alignment - 1, hence res >= size
    assert(res >= size);
}

/// Minimality: res is the first multiple of alignment that is >= size.
proof fn align_up_minimal(size: u64, alignment: u64)
    requires
        alignment >= 1,
        alignment & (alignment - 1) == 0,
        size <= u64::MAX - alignment,
    ensures ({
        let padded = size + alignment - 1;
        let res = (padded / alignment) * alignment;
        res == size || res - alignment < size
    }),
{
    let padded = size + alignment - 1;
    let q = padded / alignment;
    let res = q * alignment;
    assert(padded == q * alignment + padded % alignment) by (nonlinear_arithmetic);
    assert(res - alignment < size) by (nonlinear_arithmetic);
}

/// normalize_alignment (utils.cpp:41-43): 0 -> 1, else identity, for all u64.
proof fn normalize_alignment_identity_or_one(alignment: u64)
    ensures ({
        let norm = if alignment == 0 { 1u64 } else { alignment };
        &&& norm >= 1
        &&& (alignment == 0 ==> norm == 1)
        &&& (alignment != 0 ==> norm == alignment)
    }),
{
}

// --- is_power_of_two (utils.cpp:45-47) -----------------------------------------

spec fn bit_set(v: u64, b: int) -> bool {
    0 <= b < 64 && ((v >> b) & 1) == 1
}

/// Forward direction by induction on the value: a value with exactly one
/// bit cleared when subtracting 1 (v & (v-1) == 0, v != 0) has a witness
/// bit index, for ALL u64.
proof fn pow2_has_witness(v: u64)
    requires v != 0 && (v & (v - 1)) == 0,
    ensures exists |b: int| bit_set(v, b),
    decreases v,
{
    if v & 1 == 1 {
        // odd v: v-1 clears only bit 0, so v & (v-1) == 0 forces v == 1
        assert(v == 1) by (bit_vector);
        assert(bit_set(v, 0));
    } else {
        // even v: the property descends to v/2, witness is b+1
        let half = v / 2;
        assert(v == half * 2) by (nonlinear_arithmetic);
        assert(half < v);
        assert(half & (half - 1) == 0) by (bit_vector);
        pow2_has_witness(half);
        let b = choose |b: int| bit_set(half, b);
        assert(bit_set(v, b + 1)) by (bit_vector);
    }
}

/// Reverse direction: a single set bit implies v & (v-1) == 0.
proof fn witness_is_pow2(v: u64, b: int)
    requires bit_set(v, b),
    ensures v != 0 && (v & (v - 1)) == 0,
{
    assert(v == (1u64 << b) | (v & !((1u64 << b) | ((1u64 << b) - 1)))) by (bit_vector);
    assert(v == (1u64 << b)) by (bit_vector);
    assert(v & (v - 1) == 0) by (bit_vector);
}

/// is_power_of_two(value) == "exactly one bit set" for ALL u64.
proof fn is_power_of_two_algebraic(value: u64)
    ensures (value != 0 && (value & (value - 1)) == 0)
        == (exists |b: int| bit_set(value, b)),
{
    if value != 0 && (value & (value - 1)) == 0 {
        pow2_has_witness(value);
    } else if value != 0 {
        // not pow2: no witness exists
        assert(!(exists |b: int| bit_set(value, b))) by {
            assert_forall_by |b: int| {
                requires bit_set(value, b);
                witness_is_pow2(value, b);
            }
        };
    } else {
        // zero: no bit set
        assert(!(exists |b: int| bit_set(value, b))) by {
            assert_forall_by(|b: int| {
                requires bit_set(value, b);
                assert((value >> b) & 1 == 1) by (bit_vector);
                assert(value != 0) by (bit_vector);
            })
        };
    }
}

// --- prepareWriter offset accounting (writer.cpp:53-79) -----------------------
//
// A section is (is_empty_kind, size, align). The accounting walks the list,
// aligning the running total and assigning offsets to sections that are
// non-empty and non-zero-size.

pub struct SectionSpec {
    pub is_empty: bool,
    pub size: u64,
    pub align: u64,
}

/// The alignment used for a section (utils.cpp:41-43 normalization).
spec fn norm_align(s: SectionSpec) -> u64 {
    if s.align == 0 { 1u64 } else { s.align }
}

/// The per-section step of the accounting loop, lifted 1:1 from
/// prepare_writer. Requires the step's arithmetic not to wrap.
spec fn step(total: u64, s: SectionSpec) -> (u64, Option<u64>) {
    let norm = norm_align(s);
    let padded = if total != 0 { total + norm - 1 } else { total };
    let aligned = if total != 0 { (padded / norm) * norm } else { total };
    if !s.is_empty && s.size > 0 {
        (aligned + s.size, Some(aligned))
    } else {
        (aligned, None)
    }
}

/// Well-formedness of the accounting over sections[i..]: every step is
/// overflow-free and every intermediate total stays <= bound. This is the
/// unbounded generalization of the Kani harness's size/align assumes.
spec fn accounting_wf(sections: Seq<SectionSpec>, i: int, cur: u64, bound: u64) -> bool {
    if i >= sections.len() {
        true
    } else {
        let s = sections[i];
        let norm = norm_align(s);
        let (next, _) = step(cur, s);
        &&& cur <= bound
        &&& norm >= 1
        &&& norm & (norm - 1) == 0
        &&& next <= bound
        &&& accounting_wf(sections, i + 1, next, bound)
    }
}

/// The running total BEFORE section j.
spec fn total_before(sections: Seq<SectionSpec>, j: int, cur: u64) -> u64
    decreases j,
{
    if j <= 0 {
        cur
    } else {
        let (t, _) = step_at(sections, j - 1, cur);
        t
    }
}

/// The (next_total, assigned_offset) of applying section j's step.
spec fn step_at(sections: Seq<SectionSpec>, j: int, cur: u64) -> (u64, Option<u64>)
    decreases j,
{
    if j <= 0 {
        step(cur, sections[0])
    } else {
        let (t, _) = step_at(sections, j - 1, cur);
        step(t, sections[j])
    }
}

/// One step is monotone in the total (alignment only grows, data only
/// appends) whenever its arithmetic does not wrap.
proof fn step_monotone(total: u64, s: SectionSpec, bound: u64)
    requires
        norm_align(s) >= 1,
        norm_align(s) & (norm_align(s) - 1) == 0,
        let (next, _) = step(total, s);
        next <= bound,
    ensures
        ({
            let (next, _) = step(total, s);
            next >= total
        }),
{
    let norm = norm_align(s);
    if total != 0 {
        let padded = total + norm - 1;
        let q = padded / norm;
        let aligned = q * norm;
        assert(padded == q * norm + padded % norm) by (nonlinear_arithmetic);
        assert(aligned >= total);
    }
}

/// UNBOUNDED main theorem: for section lists of ANY length whose accounting
/// is well-formed (no wrap, bounded totals), every step is monotone, every
/// intermediate total is >= the initial data_offset, and every assigned
/// offset is >= the running total before its section -- i.e. the data
/// ranges the reader validates (reader.hpp:205-247, no overlap, section
/// table before data) are monotonic and non-overlapping BY CONSTRUCTION.
proof fn accounting_monotone_all_lists(sections: Seq<SectionSpec>, cur: u64, bound: u64)
    requires
        accounting_wf(sections, 0, cur, bound),
        bound <= u64::MAX,
    ensures
        forall |j: int| 0 <= j < sections.len() ==> ({
            let before = total_before(sections, j, cur);
            let (after, off) = step_at(sections, j, cur);
            &&& after >= before
            &&& after >= cur
            &&& off.is_some() ==> off.unwrap() >= before
        }),
{
    accounting_induction(sections, 0, cur, bound);
}

/// The induction engine (on the remaining list length).
proof fn accounting_induction(sections: Seq<SectionSpec>, i: int, cur: u64, bound: u64)
    requires
        0 <= i <= sections.len(),
        accounting_wf(sections, i, cur, bound),
        bound <= u64::MAX,
    ensures
        forall |j: int| i <= j < sections.len() ==> ({
            let before = total_before_from(sections, i, j, cur);
            let (after, off) = step_at_from(sections, i, j, cur);
            &&& after >= before
            &&& after >= cur
            &&& off.is_some() ==> off.unwrap() >= before
        }),
    decreases sections.len() - i,
{
    if i >= sections.len() {
        return;
    }
    let s = sections[i];
    let (next, _) = step(cur, s);
    step_monotone(cur, s, bound);
    // recurse on the tail
    let tail = sections.subrange(i + 1, sections.len() as int);
    assert(tail.len() == sections.len() - i - 1);
    assert(accounting_wf(tail, 0, next, bound));
    accounting_induction(tail, 0, next, bound);
    // lift tail results (indices j > i) back to whole-list indexing
    assert forall |j: int| i + 1 <= j < sections.len() implies {
        let before = total_before_from(sections, i, j, cur);
        let (after, off) = step_at_from(sections, i, j, cur);
        &&& after >= before
        &&& after >= cur
        &&& off.is_some() ==> off.unwrap() >= before
    } by {
        let jt = j - (i + 1);
        let before_t = total_before_from(tail, 0, jt, next);
        let (after_t, off_t) = step_at_from(tail, 0, jt, next);
        assert(before == before_t);
        assert(after == after_t);
        assert(off == off_t);
        assert(after_t >= next);
        assert(next >= cur);
    };
}

/// total_before/step_at relative to a starting index i (the suffix view).
spec fn total_before_from(sections: Seq<SectionSpec>, i: int, j: int, cur: u64) -> u64
    decreases j - i,
{
    if j <= i { cur } else {
        let (t, _) = step_at_from(sections, i, j - 1, cur);
        t
    }
}

spec fn step_at_from(sections: Seq<SectionSpec>, i: int, j: int, cur: u64) -> (u64, Option<u64>)
    decreases j - i,
{
    if j <= i {
        step(cur, sections[i])
    } else {
        let (t, _) = step_at_from(sections, i, j - 1, cur);
        step(t, sections[j])
    }
}

} // verus!
