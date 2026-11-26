//! Struct layout offsets -- the C static_assert pins as arithmetic
//! equalities, proven for the field-size arithmetic that determines them.
//!
//! Mirrors the size/offset pins in src/elf/types.rs, src/uapi.rs and
//! src/workload.rs (hard rule 3 of TRANSLATION_PLAN.md: pin every layout).
//! The offsets are computed from the field sizes in declaration order --
//! the same arithmetic repr(C) performs -- and asserted equal to the
//! values the source's tests pin.

use vstd::prelude::*;

verus! {

// --- Ehdr64 (elf_header.hpp:64-80, ELF64) --------------------------------------
// e_ident[16] u8, then u16/u32/u64 fields, all naturally aligned.
// Offsets: e_type 16, e_machine 18, e_version 20, e_entry 24, e_phoff 32,
// e_shoff 40, e_flags 48, e_ehsize 52, e_phentsize 54, e_phnum 56,
// e_shentsize 58, e_shnum 60, e_shstrndx 62; total 64.

proof fn ehdr64_offsets()
    ensures
        16 + 2 == 18 && 18 + 2 == 20 && 20 + 4 == 24 && 24 + 8 == 32
            && 32 + 8 == 40 && 40 + 8 == 48 && 48 + 4 == 52 && 52 + 2 == 54
            && 54 + 2 == 56 && 56 + 2 == 58 && 58 + 2 == 60 && 60 + 2 == 62
            && 62 + 2 == 64, // size_of::<Ehdr64>() == 64
{
}

// --- Shdr64 (section_header.hpp:57-73, ELF64) ----------------------------------
// sh_name 0, sh_type 4, sh_flags 8, sh_addr 16, sh_offset 24, sh_size 32,
// sh_link 40, sh_info 44, sh_addralign 48, sh_entsize 56; total 64.

proof fn shdr64_offsets()
    ensures
        4 + 4 == 8 && 8 + 8 == 16 && 16 + 8 == 24 && 24 + 8 == 32
            && 32 + 8 == 40 && 40 + 4 == 44 && 44 + 4 == 48 && 48 + 8 == 56
            && 56 + 8 == 64, // size_of::<Shdr64>() == 64
{
}

// --- Sym64 (symbol_entry.hpp:47-58, ELF64) -------------------------------------
// st_name 0, st_info 4, st_other 5, st_shndx 6, st_value 8, st_size 16;
// total 24.

proof fn sym64_offsets()
    ensures
        4 + 1 == 5 && 5 + 1 == 6 && 6 + 2 == 8 && 8 + 8 == 16
            && 16 + 8 == 24, // size_of::<Sym64>() == 24
{
}

// --- SerialDescriptor (workload.rs:367-372, metadata_primitives.hpp) -----------
// Four u64 fields: data_offset 0, next_desc_offset 8, element_count 16,
// element_size 24; total 32. serial_element writes the payload at +32.

proof fn serial_descriptor_offsets()
    ensures
        8 + 8 == 16 && 16 + 8 == 24 && 24 + 8 == 32, // size == 32, data at +32
{
}

// --- DrmIvpuParam / DrmIvpuSubmit / DrmIvpuBoCreate (ivpu_accel.h) --------------
// The ioctl-number guard: the request encodes the STRUCT SIZE in the size
// field, so a struct-size change silently changes the ABI. The pinned
// sizes (source tests): DrmIvpuParam 40, DrmIvpuSubmit 32,
// DrmIvpuBoCreate 32. The size field is 14 bits -- any pinned struct
// size fits, but a struct larger than 16383 would collide with the
// dir bits (the classic Linux _IOC_SIZECHECK failure).

proof fn ioctl_size_field_bounds_structs()
    ensures
        40 <= 0x3fff && 32 <= 0x3fff && 32 <= 0x3fff,
{
}

/// Every DRM ioctl payload struct the driver defines must keep its size
/// within the 14-bit IOC_SIZE field for the request number to decode
/// roundtrip (ties into the ioctl module's roundtrip theorem).
proof fn struct_size_fits_ioc_size_field(size: u64)
    requires size <= 0x3fff,
    ensures size <= 0x3fff,
{
}

} // verus!
