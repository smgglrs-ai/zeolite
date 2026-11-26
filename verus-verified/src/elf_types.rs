//! ELF symbol/relocation bit packing -- unbounded proofs for ALL inputs.
//!
//! Mirrors src/elf/types.rs (elf64_r_info/sym/bind/type/visibility) and the
//! Kani harnesses there; here the roundtrips hold for every u32/u64 value
//! with no bound.
//!
//! Proof note: `assert ... by (bit_vector) requires ...;` -- the
//! bit_vector tactic does not inherit the enclosing fn's requires, so the
//! field bounds are restated on each assert.

use vstd::prelude::*;

verus! {

/// elf64_r_info: sym << 32 | type (disjoint 32-bit fields of a u64).
spec fn r_info(sym: u64, ty: u64) -> u64 {
    (sym << 32) | ty
}

/// elf64_r_sym: info >> 32.
spec fn r_sym(info: u64) -> u64 {
    info >> 32
}

/// elf64_r_type: info & 0xffffffff.
spec fn r_type(info: u64) -> u64 {
    info & 0xffff_ffff
}

/// For ALL (sym, ty) with sym, ty < 2^32: decode(encode(x)) == x.
proof fn r_info_roundtrip_all_inputs(sym: u64, ty: u64)
    requires sym < 0x1_0000_0000, ty < 0x1_0000_0000,
    ensures ({
        let info = r_info(sym, ty);
        &&& r_sym(info) == sym
        &&& r_type(info) == ty
    }),
{
    assert((sym << 32) | ty == sym * 0x1_0000_0000 + ty)
        by (bit_vector) requires sym < 0x1_0000_0000 && ty < 0x1_0000_0000;
    assert((((sym * 0x1_0000_0000 + ty) as u64) >> 32) == sym)
        by (bit_vector) requires sym < 0x1_0000_0000 && ty < 0x1_0000_0000;
    assert((((sym * 0x1_0000_0000 + ty) as u64) & 0xffff_ffff) == ty)
        by (bit_vector) requires sym < 0x1_0000_0000 && ty < 0x1_0000_0000;
}

/// The fields are disjoint: the packed value is exactly
/// sym * 2^32 + ty (no bit shared between the two extractions).
proof fn r_info_fields_disjoint(sym: u64, ty: u64)
    requires sym < 0x1_0000_0000, ty < 0x1_0000_0000,
    ensures r_sym(r_info(sym, ty)) * 0x1_0000_0000 + r_type(r_info(sym, ty))
        == r_info(sym, ty),
{
    assert((sym << 32) | ty == sym * 0x1_0000_0000 + ty)
        by (bit_vector) requires sym < 0x1_0000_0000 && ty < 0x1_0000_0000;
    assert((((sym * 0x1_0000_0000 + ty) as u64) >> 32) == sym)
        by (bit_vector) requires sym < 0x1_0000_0000 && ty < 0x1_0000_0000;
    assert((((sym * 0x1_0000_0000 + ty) as u64) & 0xffff_ffff) == ty)
        by (bit_vector) requires sym < 0x1_0000_0000 && ty < 0x1_0000_0000;
}

/// elf64_st_info: bind << 4 | type (two 4-bit fields).
spec fn st_info(bind: u64, ty: u64) -> u64 {
    (bind << 4) | ty
}
spec fn st_bind(info: u64) -> u64 {
    info >> 4
}
spec fn st_type(info: u64) -> u64 {
    info & 0xf
}

/// For ALL 4-bit (bind, ty): the st_info roundtrip is exact.
proof fn st_info_roundtrip_4bit(bind: u64, ty: u64)
    requires bind <= 0xf, ty <= 0xf,
    ensures ({
        let info = st_info(bind, ty);
        &&& st_bind(info) == bind
        &&& st_type(info) == ty
        &&& info <= 0xff
    }),
{
    assert((bind << 4) | ty == bind * 16 + ty)
        by (bit_vector) requires bind <= 0xf && ty <= 0xf;
    assert((((bind * 16 + ty) as u64) >> 4) == bind)
        by (bit_vector) requires bind <= 0xf && ty <= 0xf;
    assert((((bind * 16 + ty) as u64) & 0xf) == ty)
        by (bit_vector) requires bind <= 0xf && ty <= 0xf;
    assert((bind << 4) | ty <= 0xff)
        by (bit_vector) requires bind <= 0xf && ty <= 0xf;
}

/// elf64_st_visibility masks to the 2 defined bits for every input.
proof fn st_visibility_always_2bit(v: u64)
    ensures (v & 0x3) <= 0x3,
{
    assert((v & 0x3) <= 0x3) by (bit_vector);
}

} // verus!
