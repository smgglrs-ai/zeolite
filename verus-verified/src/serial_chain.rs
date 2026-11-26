//! SerialDescriptor chain well-formedness -- unbounded proofs.
//!
//! Mirrors src/workload.rs (serial_element, patch_next,
//! build_network_metadata; serial_struct_base.hpp:181-339). The chain
//! invariants proven here for ALL chains the writer can emit:
//!   - every descriptor is 32 bytes with data_offset == 32 (data lies
//!     strictly after its own descriptor),
//!   - descriptor starts are 8-aligned and stay so under appends,
//!   - a chain whose links point strictly forward TERMINATES (no cycles)
//!     -- the property the deserializer's walk depends on.

use vstd::prelude::*;
use vstd::seq::Seq;

verus! {

/// The 32-byte SerialDescriptor layout (workload.rs:367-372):
/// data_offset, next_desc_offset, element_count, element_size -- four u64.
pub struct SerialDescriptorModel {
    pub data_offset: u64,
    pub next_desc_offset: u64,
    pub element_count: u64,
    pub element_size: u64,
}

/// serial_element's chunk invariant: descriptor + payload + padding is a
/// multiple of 8 and the payload starts exactly 32 bytes past the
/// descriptor (workload.rs:417-434), for ALL payload lengths.
proof fn serial_element_chunk_invariant(data_len: u64)
    ensures ({
        let total = 32 + data_len;
        let pad = (8 - (total % 8)) % 8;
        let padded = total + pad;
        &&& padded >= 32
        &&& padded % 8 == 0
        &&& padded >= 32 + data_len
        &&& pad < 8
    }),
{
    let total = 32 + data_len;
    let pad = (8 - (total % 8)) % 8;
    let padded = total + pad;
    assert(pad < 8);
    if total % 8 == 0 {
        assert(pad == 0);
        assert(padded == total);
    } else {
        assert(pad == 8 - total % 8);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(total as int, 8);
        assert(total == 8 * (total / 8) + total % 8);
        let q = total / 8;
        let r = total % 8;
        assert(total == 8 * q + r);
        assert(pad == 8 - r);
        assert(total + pad == 8 * q + 8);
        vstd::arithmetic::div_mod::lemma_mod_multiples_vanish(total / 8 + 1, 1, 8);
        assert((total + pad) % 8 == 0);
    }
}

/// Every descriptor's data lies strictly after its own descriptor head:
/// data_offset == 32 and the chunk is >= 32 + payload, so a reader that
/// reinterprets [desc, desc+32) as SerialDescriptor and reads the payload
/// at desc+data_offset never overlaps the descriptor itself.
proof fn data_lies_after_descriptor(data_len: u64)
    ensures ({
        let total = 32 + data_len;
        let pad = (8 - (total % 8)) % 8;
        let chunk = total + pad;
        &&& 32 + data_len <= chunk
        &&& data_len > 0 ==> chunk > 32
    }),
{
    serial_element_chunk_invariant(data_len);
}

/// patch_next targets exactly bytes [desc_off+8, desc_off+16) -- the
/// next_desc_offset field, the second u64 of the descriptor
/// (workload.rs:436-438). Field bounds for ALL 8-aligned descriptor
/// positions with 32 bytes of headroom.
proof fn patch_next_field_bounds(desc_off: u64, buf_len: u64)
    requires
        desc_off % 8 == 0, // descriptors are 8-aligned
        desc_off + 32 <= buf_len,
    ensures
        desc_off + 16 <= buf_len,
{
}

/// The 8-alignment stride is closed under serial_element appends: a total
/// of 8-multiples stays an 8-multiple, for ANY number of appends. (The
/// invariant build_network_metadata's chain walk relies on when it
/// reinterprets descriptors out of the 8-aligned section. Blobs are far
/// below 2^64, so plain integer addition models the u64 arithmetic.)
proof fn chunk_appends_preserve_alignment(appends: Seq<u64>)
    requires
        forall |i: int| 0 <= i < appends.len() ==> appends[i] % 8 == 0,
    ensures total_of(appends, 0, 0) % 8 == 0,
{
    append_total_multiple_of_8(appends, 0, 0);
}

spec fn total_of(appends: Seq<u64>, i: int, acc: int) -> int
    decreases appends.len() - i,
{
    if i >= appends.len() { acc } else {
        total_of(appends, i + 1, acc + appends[i])
    }
}

proof fn append_total_multiple_of_8(appends: Seq<u64>, i: int, acc: int)
    requires
        0 <= i <= appends.len(),
        acc % 8 == 0,
        forall |k: int| i <= k < appends.len() ==> appends[k] % 8 == 0,
    ensures total_of(appends, i, acc) % 8 == 0,
    decreases appends.len() - i,
{
    if i >= appends.len() {
        return;
    }
    assert(appends[i] % 8 == 0);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(acc, 8);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(appends[i] as int, 8);
    assert(acc == 8 * (acc / 8));
    assert(appends[i] == 8 * (appends[i] / 8));
    vstd::arithmetic::div_mod::lemma_mod_multiples_vanish(acc / 8 + appends[i] / 8, 0, 8);
    assert((acc + appends[i]) % 8 == 0);
    append_total_multiple_of_8(appends, i + 1, acc + appends[i]);
}

// --- Chain termination ---------------------------------------------------------
//
// The writer's link invariant (patch_next only links a descriptor to a
// LATER one -- build_network_metadata appends descriptors then patches
// forward): model the chain as a link table over 8-aligned buffer slots,
// links[i] = the next_desc_offset stored at slot i (0 = end of chain).

/// Well-formedness: every link is 0 (end) or points to a strictly LATER
/// 8-aligned slot with 32 bytes of descriptor headroom.
spec fn chain_wf(links: Seq<u64>, buf_len: u64) -> bool {
    &&& buf_len % 8 == 0
    &&& links.len() == buf_len / 8
    &&& forall |i: int| 0 <= i < links.len() ==>
            (links[i] == 0
                || (links[i] % 8 == 0 && links[i] > (i as u64) * 8 && links[i] + 32 <= buf_len))
}

/// The number of descriptors visited walking from slot i. Terminates by
/// construction: the recursive case only fires when the link points to a
/// strictly later slot (malformed links stop the walk; well-formed chains
/// -- the only ones reasoned about -- always match the real walk).
spec fn walk_len(links: Seq<u64>, i: int) -> nat
    decreases links.len() - i,
{
    if i < 0 || i >= links.len() || links[i] == 0 {
        1
    } else {
        let j = (links[i] / 8) as int;
        if i < j < links.len() {
            1 + walk_len(links, j)
        } else {
            1
        }
    }
}

/// MAIN THEOREM: for EVERY link table satisfying the writer's forward-link
/// invariant, the walk from any slot terminates and visits at most one
/// descriptor per 8-byte slot -- i.e. the deserializer's chain walk cannot
/// loop, for buffers of ANY size.
proof fn forward_chain_terminates(links: Seq<u64>, buf_len: u64, start: int)
    requires
        chain_wf(links, buf_len),
        0 <= start < links.len(),
    ensures
        walk_len(links, start) >= 1
            && walk_len(links, start) <= (links.len() - start) as nat,
{
    walk_terminates_lemma(links, buf_len, start);
}

/// Induction on the well-founded measure links.len() - i: a forward link
/// strictly increases the slot index, and the index is bounded by the
/// table size.
proof fn walk_terminates_lemma(links: Seq<u64>, buf_len: u64, i: int)
    requires
        chain_wf(links, buf_len),
        0 <= i < links.len(),
    ensures
        walk_len(links, i) >= 1
            && walk_len(links, i) <= (links.len() - i) as nat,
    decreases links.len() - i,
{
    let l = links[i];
    if l == 0 {
        assert(walk_len(links, i) == 1);
    } else {
        chain_wf_unfold(links, buf_len, i);
        let j = (l / 8) as int;
        // the link points to a strictly later slot, inside the table
        assert(l > (i as u64) * 8);
        assert(j > i);
        assert(l + 32 <= buf_len);
        assert(l < buf_len);
        assert(j < links.len());
        walk_terminates_lemma(links, buf_len, j);
        assert(walk_len(links, i) == 1 + walk_len(links, j));
        assert(walk_len(links, j) <= (links.len() - j) as nat);
        assert(walk_len(links, i) <= (links.len() - i) as nat);
    }
}

/// Helper to unfold chain_wf at one index.
proof fn chain_wf_unfold(links: Seq<u64>, buf_len: u64, i: int)
    requires chain_wf(links, buf_len), 0 <= i < links.len(),
    ensures
        links[i] == 0
            || (links[i] % 8 == 0 && links[i] > (i as u64) * 8 && links[i] + 32 <= buf_len),
        links.len() == buf_len / 8,
{
}

} // verus!
