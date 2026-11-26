//! DRM ioctl request encoding -- unbounded proofs for ALL valid tuples.
//!
//! Mirrors src/uapi.rs (ioc/iow/iowr, asm-generic/ioctl.h field layout):
//! a decode of an encoded request recovers exactly the (dir, type, nr,
//! size) tuple, for every tuple in the encodable domain.
//!
//! Proof note: `assert ... by (bit_vector) requires ...;` -- the
//! bit_vector tactic does not inherit the enclosing fn's requires, so the
//! field bounds are restated on each assert.

use vstd::prelude::*;

verus! {

// asm-generic/ioctl.h field layout (uapi.rs:15-29):
//   nr:   bits [7:0]    (8 bits)
//   type: bits [15:8]   (8 bits)
//   size: bits [29:16]  (14 bits)
//   dir:  bits [31:30]  (2 bits)
spec fn ioc_nr(cmd: u64) -> u64 {
    cmd & 0xff
}
spec fn ioc_type(cmd: u64) -> u64 {
    (cmd >> 8) & 0xff
}
spec fn ioc_size(cmd: u64) -> u64 {
    (cmd >> 16) & 0x3fff
}
spec fn ioc_dir(cmd: u64) -> u64 {
    (cmd >> 30) & 0x3
}

spec fn ioc(dir: u64, ty: u64, nr: u64, size: u64) -> u64 {
    (dir << 30) | (size << 16) | (ty << 8) | nr
}

/// For ALL valid (dir, type, nr, size) tuples, decode(encode(x)) == x.
/// (The kernel's ioctl dispatcher extracts exactly these fields -- a
/// mismatch means ENOTTY.)
proof fn ioctl_encode_decode_roundtrip(dir: u64, ty: u64, nr: u64, size: u64)
    requires
        dir <= 0x3,     // IOC_DIR_BITS = 2
        ty <= 0xff,     // IOC_TYPE_BITS = 8
        nr <= 0xff,     // IOC_NR_BITS = 8
        size <= 0x3fff, // IOC_SIZE_BITS = 14
    ensures ({
        let cmd = ioc(dir, ty, nr, size);
        &&& ioc_dir(cmd) == dir
        &&& ioc_type(cmd) == ty
        &&& ioc_nr(cmd) == nr
        &&& ioc_size(cmd) == size
        &&& cmd <= 0xffff_ffff
    }),
{
    assert((dir << 30) | (size << 16) | (ty << 8) | nr
        == dir * 0x4000_0000 + size * 0x1_0000 + ty * 0x100 + nr)
        by (bit_vector)
        requires dir <= 3 && size <= 0x3fff && ty <= 0xff && nr <= 0xff;
    assert((((dir * 0x4000_0000 + size * 0x1_0000 + ty * 0x100 + nr) as u64) >> 30) & 0x3 == dir)
        by (bit_vector)
        requires dir <= 3 && size <= 0x3fff && ty <= 0xff && nr <= 0xff;
    assert((((dir * 0x4000_0000 + size * 0x1_0000 + ty * 0x100 + nr) as u64) >> 16) & 0x3fff == size)
        by (bit_vector)
        requires dir <= 3 && size <= 0x3fff && ty <= 0xff && nr <= 0xff;
    assert((((dir * 0x4000_0000 + size * 0x1_0000 + ty * 0x100 + nr) as u64) >> 8) & 0xff == ty)
        by (bit_vector)
        requires dir <= 3 && size <= 0x3fff && ty <= 0xff && nr <= 0xff;
    assert(((dir * 0x4000_0000 + size * 0x1_0000 + ty * 0x100 + nr) as u64) & 0xff == nr)
        by (bit_vector)
        requires dir <= 3 && size <= 0x3fff && ty <= 0xff && nr <= 0xff;
    assert((dir << 30) | (size << 16) | (ty << 8) | nr <= 0xffff_ffff)
        by (bit_vector)
        requires dir <= 3 && size <= 0x3fff && ty <= 0xff && nr <= 0xff;
}

/// iow / iowr pin the direction bits exactly (asm-generic: _IOW = WRITE,
/// _IOWR = WRITE|READ) and preserve the payload fields, for ALL payloads.
proof fn iow_iowr_direction_bits(ty: u64, nr: u64, size: u64)
    requires ty <= 0xff, nr <= 0xff, size <= 0x3fff,
    ensures ({
        // IOC_WRITE = 1, IOC_READ = 2 (uapi.rs:27-28)
        let iow_cmd = ioc(1, ty, nr, size);
        let iowr_cmd = ioc(3, ty, nr, size);
        &&& ioc_dir(iow_cmd) == 1
        &&& ioc_dir(iowr_cmd) == 3
        &&& ioc_type(iow_cmd) == ty && ioc_nr(iow_cmd) == nr && ioc_size(iow_cmd) == size
        &&& ioc_type(iowr_cmd) == ty && ioc_nr(iowr_cmd) == nr && ioc_size(iowr_cmd) == size
    }),
{
    ioctl_encode_decode_roundtrip(1, ty, nr, size);
    ioctl_encode_decode_roundtrip(3, ty, nr, size);
}

} // verus!
