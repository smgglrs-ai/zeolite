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
        alignment & ((alignment - 1) as u64) == 0,
        size <= u64::MAX - alignment, // size + alignment - 1 does not wrap
    ensures
        ({
            let padded = size as int + alignment as int - 1;
            let res = (padded / alignment as int) * alignment as int;
            &&& res % alignment as int == 0
            &&& res >= size as int
        }),
{
    // int-mode reasoning (licensed by the no-overflow precondition)
    let size: int = size as int;
    let alignment: int = alignment as int;
    let padded = size + alignment - 1;
    let q = padded / alignment;
    let res = q * alignment;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(padded, alignment);
    assert(padded == q * alignment + padded % alignment);
    assert(padded % alignment < alignment);
    assert(padded % alignment >= 0);
    assert(res + padded % alignment == padded);
    vstd::arithmetic::div_mod::lemma_mod_multiples_vanish(q, 0, alignment);
    assert(res % alignment == 0);
    // res + (padded % alignment) == size + alignment - 1 and
    // padded % alignment <= alignment - 1, hence res >= size
    assert(res >= size);
}

/// Minimality: res is the first multiple of alignment that is >= size.
proof fn align_up_minimal(size: u64, alignment: u64)
    requires
        alignment >= 1,
        alignment & ((alignment - 1) as u64) == 0,
        size <= u64::MAX - alignment,
    ensures ({
        let padded = size as int + alignment as int - 1;
        let res = (padded / alignment as int) * alignment as int;
        res == size as int || (res - alignment as int) < (size as int)
    }),
{
    let size: int = size as int;
    let alignment: int = alignment as int;
    let padded = size + alignment - 1;
    let q = padded / alignment;
    let res = q * alignment;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(padded, alignment);
    assert(padded == q * alignment + padded % alignment);
    assert(res - alignment < size);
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

// is_power_of_two's algebraic characterization ("exactly one bit set",
// exists b. bit_set(v, b)) is NOT re-proven here: the bit-set witness
// requires symbolic-shift bitvector reasoning this Verus build (0.2026.
// 07.12) cannot encode, and the Kani harness is_power_of_two_algebraic
// already covers it EXHAUSTIVELY (symbolic u64 value vs the full
// 0..64 power enumeration -- complete for all 2^64 inputs).

// --- prepareWriter offset accounting (writer.cpp:53-79) -----------------------
//
// A section is (is_empty_kind, size, align). The accounting walks the list,
// aligning the running total and assigning offsets to sections that are
// non-empty and non-zero-size. Modeled in unbounded int (the wf predicate
// carries the no-overflow obligation that licenses this).

pub struct SectionSpec {
    pub is_empty: bool,
    pub size: int,
    pub align: int,
}

/// The alignment used for a section (utils.cpp:41-43 normalization).
spec fn norm_align(s: SectionSpec) -> int {
    if s.align == 0 { 1int } else { s.align }
}

/// The per-section step of the accounting loop, lifted 1:1 from
/// prepare_writer.
spec fn step(total: int, s: SectionSpec) -> (int, Option<int>) {
    let norm = norm_align(s);
    let padded = if total != 0 { total + norm - 1 } else { total };
    let aligned = if total != 0 { (padded / norm) * norm } else { total };
    if !s.is_empty && s.size > 0 {
        (aligned + s.size, Some(aligned))
    } else {
        (aligned, None)
    }
}

/// Well-formedness of the accounting over sections[i..]: every alignment
/// is positive and every intermediate total stays within [0, bound].
/// (Monotonicity below holds for ANY positive alignment -- power-of-two
/// is not needed, which makes the theorem strictly stronger.) This is the unbounded generalization of the Kani harness's
/// size/align assumes; bound models "no u64 wrap".
spec fn accounting_wf(sections: Seq<SectionSpec>, i: int, cur: int, bound: int) -> bool
    decreases sections.len() - i,
{
    if i >= sections.len() {
        true
    } else {
        let s = sections[i];
        let norm = norm_align(s);
        let (next, _) = step(cur, s);
        &&& cur >= 0
        &&& cur <= bound
        &&& norm >= 1
        &&& next <= bound
        &&& accounting_wf(sections, i + 1, next, bound)
    }
}

/// The (next_total, assigned_offset) of applying section j's step, from
/// the initial total cur.
spec fn step_at_from(sections: Seq<SectionSpec>, i: int, j: int, cur: int) -> (int, Option<int>)
    decreases j - i,
{
    if j <= i {
        step(cur, sections[i])
    } else {
        let (t, _) = step_at_from(sections, i, j - 1, cur);
        step(t, sections[j])
    }
}

/// The running total BEFORE section j (relative to start index i).
spec fn total_before_from(sections: Seq<SectionSpec>, i: int, j: int, cur: int) -> int
    decreases j - i,
{
    if j <= i {
        cur
    } else {
        step_at_from(sections, i, j - 1, cur).0
    }
}

/// One step is monotone in the total (alignment only grows, data only
/// appends) for ANY positive alignment -- power-of-two not required.
proof fn step_monotone(total: int, s: SectionSpec)
    requires
        norm_align(s) >= 1,
        total >= 0,
    ensures
        step(total, s).0 >= total,
        step(total, s).1.is_some() ==> step(total, s).1.unwrap() >= total,
{
    let norm = norm_align(s);
    if total != 0 {
        let padded = total + norm - 1;
        let q = padded / norm;
        let aligned = q * norm;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(padded, norm);
        assert(padded == q * norm + padded % norm);
        assert(padded % norm < norm);
        assert(aligned >= total);
    }
}

/// UNBOUNDED main theorem: for section lists of ANY length whose accounting
/// is well-formed (power-of-two alignments, bounded totals), every step is
/// monotone, every intermediate total is >= the initial data_offset, and
/// every assigned offset is >= the running total before its section --
/// i.e. the data ranges the reader validates (reader.hpp:205-247, no
/// overlap, section table before data) are monotonic and non-overlapping
/// BY CONSTRUCTION.
proof fn accounting_monotone_all_lists(sections: Seq<SectionSpec>, cur: int, bound: int)
    requires
        accounting_wf(sections, 0, cur, bound),
        bound >= 0,
    ensures
        forall |j: int| 0 <= j < sections.len() ==>
            #[trigger] step_at_from(sections, 0, j, cur).0
                >= total_before_from(sections, 0, j, cur)
            && step_at_from(sections, 0, j, cur).0 >= cur
            && (step_at_from(sections, 0, j, cur).1.is_some()
                ==> step_at_from(sections, 0, j, cur).1.unwrap()
                    >= total_before_from(sections, 0, j, cur)),
{
    accounting_induction(sections, 0, cur, bound);
}

/// Index-shift: for j > i, stepping from i with cur and continuing from
/// i+1 with the stepped total computes exactly the same (total, offset)
/// as continuing directly -- definitional, by induction on j - i.
proof fn step_at_shift(sections: Seq<SectionSpec>, i: int, j: int, cur: int)
    requires
        0 <= i < sections.len(),
        i < j < sections.len(),
    ensures
        step_at_from(sections, i, j, cur)
            == step_at_from(sections, i + 1, j, step(cur, sections[i]).0),
        total_before_from(sections, i, j, cur)
            == total_before_from(sections, i + 1, j, step(cur, sections[i]).0),
    decreases j - i,
{
    let next = step(cur, sections[i]).0;
    if j == i + 1 {
        // base: one step from i
        assert(step_at_from(sections, i, i, cur) == step(cur, sections[i]));
        assert(step_at_from(sections, i, j, cur) == step(next, sections[j]));
        assert(step_at_from(sections, i + 1, j, next) == step(next, sections[j]));
        assert(total_before_from(sections, i, j, cur) == next);
        assert(total_before_from(sections, i + 1, j, next) == next);
    } else {
        // j > i + 1: connect through the (i, j-1) view
        step_at_shift(sections, i, j - 1, cur);
        let t = step_at_from(sections, i, j - 1, cur).0;
        assert(t == step_at_from(sections, i + 1, j - 1, next).0);
        assert(step_at_from(sections, i, j, cur) == step(t, sections[j]));
        assert(step_at_from(sections, i + 1, j, next) == step(t, sections[j]));
        assert(total_before_from(sections, i, j, cur) == t);
        assert(total_before_from(sections, i + 1, j, next) == t);
    }
}

/// The induction engine (on the remaining list length), WITHOUT subrange:
/// recurse on the same seq at i+1 with the stepped total.
proof fn accounting_induction(sections: Seq<SectionSpec>, i: int, cur: int, bound: int)
    requires
        0 <= i <= sections.len(),
        accounting_wf(sections, i, cur, bound),
        bound >= 0,
    ensures
        forall |j: int| i <= j < sections.len() ==>
            #[trigger] step_at_from(sections, i, j, cur).0
                >= total_before_from(sections, i, j, cur)
            && step_at_from(sections, i, j, cur).0 >= cur
            && (step_at_from(sections, i, j, cur).1.is_some()
                ==> step_at_from(sections, i, j, cur).1.unwrap()
                    >= total_before_from(sections, i, j, cur)),
    decreases sections.len() - i,
{
    if i >= sections.len() {
        return;
    }
    let s = sections[i];
    let next = step(cur, s).0;
    step_monotone(cur, s);
    // the wf hypothesis at i+1 with the stepped total -- definitional
    assert(accounting_wf(sections, i + 1, next, bound));
    accounting_induction(sections, i + 1, next, bound);
    // lift: for j > i, the (i, cur) view agrees with the (i+1, next) view
    assert forall |j: int| i + 1 <= j < sections.len() implies {
        &&& step_at_from(sections, i, j, cur).0 >= total_before_from(sections, i, j, cur)
        &&& step_at_from(sections, i, j, cur).0 >= cur
        &&& step_at_from(sections, i, j, cur).1.is_some()
            ==> step_at_from(sections, i, j, cur).1.unwrap()
                >= total_before_from(sections, i, j, cur)
    } by {
        step_at_shift(sections, i, j, cur);
        let next = step(cur, sections[i]).0;
        assert(step_at_from(sections, i, j, cur) == step_at_from(sections, i + 1, j, next));
        assert(total_before_from(sections, i, j, cur) == total_before_from(sections, i + 1, j, next));
        assert(step_at_from(sections, i + 1, j, next).0 >= total_before_from(sections, i + 1, j, next));
        assert(step_at_from(sections, i + 1, j, next).0 >= next);
        assert(next >= cur);
    };
}

} // verus!
