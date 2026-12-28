//! source/ext/cityhash/city.{cc,h} — the CityHash functions HashCity
//! (hash_function.hpp) uses: CityHash64 / CityHash64WithSeed(s) and
//! CityHashCrc256 (1:1). CityHash32 / CityHash128 are not referenced by the
//! driver's DiskCache path and are not translated (reported in the 7b handoff).
//!
//! `_mm_crc32_u64` (SSE4.2, city.cc:522-608) is implemented in software as
//! the identical CRC-32C step over the little-endian bytes of the operand —
//! bit-exact with the intrinsic (pinned by the crc32c test vector below).

#![allow(clippy::needless_range_loop)]

// city.cc:130-132 — some primes between 2^63 and 2^64.
const K0: u64 = 0xc3a5_c85c_97cb_3127;
const K1: u64 = 0xb492_b66f_be98_f273;
const K2: u64 = 0x9ae1_6a3b_2f90_404f;

// city.h:115-122 Hash128to64 (uint128 = pair<u64,u64>, Low = first).
fn hash_128_to_64(lo: u64, hi: u64) -> u64 {
    const K_MUL: u64 = 0x9ddf_ea08_eb38_2d69;
    let mut a = (lo ^ hi).wrapping_mul(K_MUL);
    a ^= a >> 47;
    let mut b = (hi ^ a).wrapping_mul(K_MUL);
    b ^= b >> 47;
    b.wrapping_mul(K_MUL)
}

// city.cc:114-116 Fetch64 / :118-120 Fetch32 (little-endian host,
// uint64_in_expected_order is the identity).
fn fetch64(p: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(p[off..off + 8].try_into().unwrap())
}
fn fetch32(p: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(p[off..off + 4].try_into().unwrap())
}

// city.cc:262-265 Rotate.
fn rotate(val: u64, shift: u32) -> u64 {
    if shift == 0 {
        val
    } else {
        val.rotate_right(shift)
    }
}

// city.cc:267-269 ShiftMix.
fn shift_mix(val: u64) -> u64 {
    val ^ (val >> 47)
}

// city.cc:271-273 HashLen16(u, v) + :275-283 HashLen16(u, v, mul).
fn hash_len16(u: u64, v: u64) -> u64 {
    hash_128_to_64(u, v)
}
fn hash_len16_mul(u: u64, v: u64, mul: u64) -> u64 {
    let mut a = (u ^ v).wrapping_mul(mul);
    a ^= a >> 47;
    let mut b = (v ^ a).wrapping_mul(mul);
    b ^= b >> 47;
    b.wrapping_mul(mul)
}

// city.cc:285-305 HashLen0to16.
fn hash_len_0_to_16(s: &[u8]) -> u64 {
    let len = s.len();
    if len >= 8 {
        let mul = K2.wrapping_add(len as u64 * 2);
        let a = fetch64(s, 0).wrapping_add(K2);
        let b = fetch64(s, len - 8);
        let c = rotate(b, 37).wrapping_mul(mul).wrapping_add(a);
        let d = rotate(a, 25).wrapping_add(b).wrapping_mul(mul);
        return hash_len16_mul(c, d, mul);
    }
    if len >= 4 {
        let mul = K2.wrapping_add(len as u64 * 2);
        let a = fetch32(s, 0) as u64;
        return hash_len16_mul(len as u64 + (a << 3), fetch32(s, len - 4) as u64, mul);
    }
    if len > 0 {
        let a = s[0] as u64;
        let b = s[len >> 1] as u64;
        let c = s[len - 1] as u64;
        let y = (a as u32).wrapping_add((b as u32) << 8) as u64;
        let z = (len as u32).wrapping_add((c as u32) << 2) as u64;
        return shift_mix(y.wrapping_mul(K2) ^ z.wrapping_mul(K0)).wrapping_mul(K2);
    }
    K2
}

// city.cc:312-320 HashLen17to32.
fn hash_len_17_to_32(s: &[u8]) -> u64 {
    let len = s.len();
    let mul = K2.wrapping_add(len as u64 * 2);
    let a = fetch64(s, 0).wrapping_mul(K1);
    let b = fetch64(s, 8);
    let c = fetch64(s, len - 8).wrapping_mul(mul);
    let d = fetch64(s, len - 16).wrapping_mul(K2);
    hash_len16_mul(
        rotate(a.wrapping_add(b), 43)
            .wrapping_add(rotate(c, 30))
            .wrapping_add(d),
        a.wrapping_add(rotate(b.wrapping_add(K2), 18))
            .wrapping_add(c),
        mul,
    )
}

// city.cc:336-345 WeakHashLen32WithSeeds (6-arg form).
fn weak_hash_len_32_with_seeds_6(
    w: u64,
    x: u64,
    y: u64,
    z: u64,
    mut a: u64,
    mut b: u64,
) -> (u64, u64) {
    a = a.wrapping_add(w);
    b = rotate(b.wrapping_add(a).wrapping_add(z), 21);
    let c = a;
    a = a.wrapping_add(x);
    a = a.wrapping_add(y);
    b = b.wrapping_add(rotate(a, 44));
    (a.wrapping_add(z), b.wrapping_add(c))
}

// city.cc:347-354 WeakHashLen32WithSeeds (buffer form).
fn weak_hash_len_32_with_seeds(s: &[u8], a: u64, b: u64) -> (u64, u64) {
    weak_hash_len_32_with_seeds_6(
        fetch64(s, 0),
        fetch64(s, 8),
        fetch64(s, 16),
        fetch64(s, 24),
        a,
        b,
    )
}

// city.cc:361-388 HashLen33to64.
fn hash_len_33_to_64(s: &[u8]) -> u64 {
    let len = s.len();
    let mul = K2.wrapping_add(len as u64 * 2);
    let mut a = fetch64(s, 0).wrapping_mul(K2);
    let mut b = fetch64(s, 8);
    let c = fetch64(s, len - 24);
    let d = fetch64(s, len - 32);
    let e = fetch64(s, 16).wrapping_mul(K2);
    let f = fetch64(s, 24).wrapping_mul(9);
    let g = fetch64(s, len - 8);
    let h = fetch64(s, len - 16).wrapping_mul(mul);
    let u =
        rotate(a.wrapping_add(g), 43).wrapping_add((rotate(b, 30).wrapping_add(c)).wrapping_mul(9));
    let v = (a.wrapping_add(g) ^ d).wrapping_add(f).wrapping_add(1);
    let w = u
        .wrapping_add(v)
        .wrapping_mul(mul)
        .swap_bytes()
        .wrapping_add(h);
    let x = rotate(e.wrapping_add(f), 42).wrapping_add(c);
    let y = v
        .wrapping_add(w)
        .wrapping_mul(mul)
        .swap_bytes()
        .wrapping_add(g)
        .wrapping_mul(mul);
    let z = e.wrapping_add(f).wrapping_add(c);
    a = x
        .wrapping_add(z)
        .wrapping_mul(mul)
        .wrapping_add(y)
        .swap_bytes()
        .wrapping_add(b);
    b = shift_mix(
        z.wrapping_add(a)
            .wrapping_mul(mul)
            .wrapping_add(d)
            .wrapping_add(h),
    )
    .wrapping_mul(mul);
    b.wrapping_add(x)
}

/// city.cc:390-414 CityHash64.
pub fn city_hash64(s: &[u8]) -> u64 {
    let len = s.len();
    if len <= 32 {
        if len <= 16 {
            return hash_len_0_to_16(s);
        } else {
            return hash_len_17_to_32(s);
        }
    } else if len <= 64 {
        return hash_len_33_to_64(s);
    }

    // For strings over 64 bytes we hash the end first, and then as we
    // loop we keep 56 bytes of state: v, w, x, y, and z.
    let mut x = fetch64(s, len - 40);
    let mut y = fetch64(s, len - 16).wrapping_add(fetch64(s, len - 56));
    let mut z = hash_len16(
        fetch64(s, len - 48).wrapping_add(len as u64),
        fetch64(s, len - 24),
    );
    let mut v = weak_hash_len_32_with_seeds(&s[len - 64..], len as u64, z);
    let mut w = weak_hash_len_32_with_seeds(&s[len - 32..], y.wrapping_add(K1), x);
    x = x.wrapping_mul(K1).wrapping_add(fetch64(s, 0));

    // Decrease len to the nearest multiple of 64, and operate on 64-byte chunks.
    let mut off = 0usize;
    let mut remaining = (len - 1) & !63usize;
    loop {
        x = rotate(
            x.wrapping_add(y)
                .wrapping_add(v.0)
                .wrapping_add(fetch64(s, off + 8)),
            37,
        )
        .wrapping_mul(K1);
        y = rotate(y.wrapping_add(v.1).wrapping_add(fetch64(s, off + 48)), 42).wrapping_mul(K1);
        x ^= w.1;
        y = y.wrapping_add(v.0).wrapping_add(fetch64(s, off + 40));
        z = rotate(z.wrapping_add(w.0), 33).wrapping_mul(K1);
        v = weak_hash_len_32_with_seeds(&s[off..], v.1.wrapping_mul(K1), x.wrapping_add(w.0));
        w = weak_hash_len_32_with_seeds(
            &s[off + 32..],
            z.wrapping_add(w.1),
            y.wrapping_add(fetch64(s, off + 16)),
        );
        std::mem::swap(&mut z, &mut x);
        off += 64;
        remaining -= 64;
        if remaining == 0 {
            break;
        }
    }
    hash_len16(
        hash_len16(v.0, w.0)
            .wrapping_add(shift_mix(y).wrapping_mul(K1))
            .wrapping_add(z),
        hash_len16(v.1, w.1).wrapping_add(x),
    )
}

/// city.cc:406-408 CityHash64WithSeed.
pub fn city_hash64_with_seed(s: &[u8], seed: u64) -> u64 {
    city_hash64_with_seeds(s, K2, seed)
}

/// city.cc:410-413 CityHash64WithSeeds.
pub fn city_hash64_with_seeds(s: &[u8], seed0: u64, seed1: u64) -> u64 {
    hash_len16(city_hash64(s).wrapping_sub(seed0), seed1)
}

// ---------------------------------------------------------------------------
// city.cc:522-608 CityHashCrc256Long / :610-615 Short / :617-622 entry.
// ---------------------------------------------------------------------------

/// `_mm_crc32_u64(crc, v)`: one CRC-32C (reflected, poly 0x82F63B78) step
/// over the 8 little-endian bytes of `v`, starting from `crc`. Bit-exact
/// with the SSE4.2 intrinsic city.cc uses.
fn crc32_u64_step(crc: u64, v: u64) -> u64 {
    let mut c = crc as u32;
    for b in v.to_le_bytes() {
        c = crc32c_byte(c, b);
    }
    c as u64
}

/// One reflected CRC-32C byte step (poly 0x82F63B78).
fn crc32c_byte(c: u32, b: u8) -> u32 {
    let mut c = c ^ b as u32;
    for _ in 0..8 {
        c = if c & 1 != 0 {
            (c >> 1) ^ 0x82F6_3B78
        } else {
            c >> 1
        };
    }
    c
}

/// city.cc:522-608 CityHashCrc256Long — `s` must be at least 240 bytes.
#[allow(unused_assignments)]
fn city_hash_crc256_long(s: &[u8], len_in: usize, seed: u32, result: &mut [u64; 5]) {
    let mut a = fetch64(s, 56).wrapping_add(K0);
    let mut b = fetch64(s, 96).wrapping_add(K0);
    let mut c = hash_len16(b, len_in as u64);
    result[0] = c;
    let mut d = fetch64(s, 120).wrapping_mul(K0).wrapping_add(len_in as u64);
    result[1] = d;
    let mut e = fetch64(s, 184).wrapping_add(seed as u64);
    let mut f = 0u64;
    let mut g = 0u64;
    let mut h = c.wrapping_add(d);
    let mut x = seed as u64;
    let mut y = 0u64;
    let mut z = 0u64;

    // 240 bytes of input per iter.
    let mut pos = 0usize;
    let iters = len_in / 240;
    let mut len = len_in - iters * 240;

    // The CHUNK macro (city.cc:533-551), as a closure over the state.
    macro_rules! permute3 {
        ($a:expr, $b:expr, $c:expr) => {{
            std::mem::swap(&mut $a, &mut $b);
            std::mem::swap(&mut $a, &mut $c);
        }};
    }
    macro_rules! chunk {
        ($r:expr) => {{
            permute3!(x, z, y);
            b = b.wrapping_add(fetch64(s, pos));
            c = c.wrapping_add(fetch64(s, pos + 8));
            d = d.wrapping_add(fetch64(s, pos + 16));
            e = e.wrapping_add(fetch64(s, pos + 24));
            f = f.wrapping_add(fetch64(s, pos + 32));
            a = a.wrapping_add(b);
            h = h.wrapping_add(f);
            b = b.wrapping_add(c);
            f = f.wrapping_add(d);
            g = g.wrapping_add(e);
            e = e.wrapping_add(z);
            g = g.wrapping_add(x);
            z = crc32_u64_step(z, b.wrapping_add(g));
            y = crc32_u64_step(y, e.wrapping_add(h));
            x = crc32_u64_step(x, f.wrapping_add(a));
            e = rotate(e, $r);
            c = c.wrapping_add(e);
            pos += 40;
        }};
    }

    let mut it = iters as i64;
    loop {
        chunk!(0);
        permute3!(a, h, c);
        chunk!(33);
        permute3!(a, h, f);
        chunk!(0);
        permute3!(b, h, f);
        chunk!(42);
        permute3!(b, h, d);
        chunk!(0);
        permute3!(b, h, e);
        chunk!(33);
        permute3!(a, h, e);
        it -= 1;
        if it <= 0 {
            break;
        }
    }

    while len >= 40 {
        chunk!(29);
        e ^= rotate(a, 20);
        h = h.wrapping_add(rotate(b, 30));
        g ^= rotate(c, 40);
        f = f.wrapping_add(rotate(d, 34));
        permute3!(c, h, g);
        len -= 40;
    }
    if len > 0 {
        // s = s + len - 40 (the trailing partial chunk reads backwards).
        pos = pos + len - 40;
        chunk!(33);
        e ^= rotate(a, 43);
        h = h.wrapping_add(rotate(b, 42));
        g ^= rotate(c, 41);
        f = f.wrapping_add(rotate(d, 40));
    }

    result[0] ^= h;
    result[1] ^= g;
    g = g.wrapping_add(h);
    a = hash_len16(a, g.wrapping_add(z));
    x += y << 32;
    b = b.wrapping_add(x);
    c = hash_len16(c, z).wrapping_add(h);
    d = hash_len16(d, e.wrapping_add(result[0]));
    g = g.wrapping_add(e);
    h = h.wrapping_add(hash_len16(x, f));
    e = hash_len16(a, d).wrapping_add(g);
    z = hash_len16(b, c).wrapping_add(a);
    y = hash_len16(g, h).wrapping_add(c);
    result[0] = e.wrapping_add(z).wrapping_add(y).wrapping_add(x);
    a = shift_mix(a.wrapping_add(y).wrapping_mul(K0))
        .wrapping_mul(K0)
        .wrapping_add(b);
    result[1] = result[1].wrapping_add(a).wrapping_add(result[0]);
    a = shift_mix(a.wrapping_mul(K0))
        .wrapping_mul(K0)
        .wrapping_add(c);
    result[2] = a.wrapping_add(result[1]);
    a = shift_mix(a.wrapping_add(e).wrapping_mul(K0)).wrapping_mul(K0);
    result[3] = a.wrapping_add(result[2]);
}

/// city.cc:617-622 CityHashCrc256.
pub fn city_hash_crc256(s: &[u8], result: &mut [u64; 5]) {
    if s.len() > 240 {
        city_hash_crc256_long(s, s.len(), 0, result);
    } else {
        // city.cc:610-615 CityHashCrc256Short — zero-pad to 240 bytes.
        let mut buf = [0u8; 240];
        buf[..s.len()].copy_from_slice(s);
        city_hash_crc256_long(&buf, 240, !(s.len() as u32), result);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// CRC-32C test vector: "123456789" -> 0xE3069283. The software step
    /// must match the SSE4.2 intrinsic the C++ compiles to.
    #[test]
    fn crc32c_step_matches_sse42() {
        // CRC-32C test vector: "123456789" -> 0xE3069283 (init/xorout
        // 0xFFFFFFFF — the hardware step itself carries neither).
        let mut crc = 0xFFFF_FFFFu32;
        for b in b"123456789" {
            crc = crc32c_byte(crc, *b);
        }
        assert_eq!(crc ^ 0xFFFF_FFFF, 0xE306_9283);
        // The 64-bit step must equal 8 chained byte steps (the intrinsic
        // processes the little-endian bytes of the operand in order).
        let v = 0x0123_4567_89ab_cdefu64;
        let mut chained = 0xdead_beefu32;
        for b in v.to_le_bytes() {
            chained = crc32c_byte(chained, b);
        }
        assert_eq!(crc32_u64_step(0xdead_beef, v), chained as u64);
    }

    /// Reference CityHash64 values generated by compiling the driver's own
    /// city.cc (-msse4.2) on this host (see the 7b report): pins the
    /// 0-16 / 17-32 / 33-64 / >64 length classes + the seed form.
    #[test]
    fn city_hash64_reference_vectors() {
        assert_eq!(city_hash64(b""), 0x9ae1_6a3b_2f90_404f); // k2 (len 0)
        assert_eq!(city_hash64(b"a"), 0xb345_4265_b6df_75e3);
        assert_eq!(city_hash64(b"abcdefg"), 0x3c40_c92b_1ccb_7355);
        assert_eq!(city_hash64(b"hello world"), 0x588f_b747_8bd6_b01b);
        assert_eq!(
            city_hash64(b"abcdefghijklmnopqrstuvwxyz012345"),
            0x0cf7_d548_b260_f41a
        );
        // 63 bytes (the 33-64 class; the earlier reference value used a
        // wrong hardcoded length).
        assert_eq!(
            city_hash64(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!"),
            0x55a0_92d5_8b9f_f433
        );
        assert_eq!(
            city_hash64_with_seed(b"hello world", 12345),
            0x3539_4c5c_c640_fe1b
        );
        let long: Vec<u8> = (0..1000u32).map(|i| (i % 251) as u8).collect();
        assert_eq!(city_hash64(&long), 0xc7b1_1baa_b7f2_974a);
    }

    /// CityHashCrc256 values from the same city.cc reference build: the
    /// short (<= 240, zero-padded) path, the 241-byte first-long path and a
    /// 600-byte multi-chunk path. result[4] is untouched by the C++.
    #[test]
    fn city_hash_crc256_reference() {
        let mut r = [7u64; 5];
        city_hash_crc256(b"short", &mut r);
        assert_eq!(
            r,
            [
                0x58f8_9870_4a05_c5b2,
                0x7196_a369_0576_1bec,
                0x437f_6dc0_84d8_cb2c,
                0x351f_8127_5136_6120,
                7
            ]
        );

        let mut r3 = [0u64; 5];
        let d241: Vec<u8> = (0..241u32).map(|i| i as u8).collect();
        city_hash_crc256(&d241, &mut r3);
        assert_eq!(
            r3,
            [
                0x38ea_d19f_5302_2f5e,
                0xe0c4_e99d_83c6_2caa,
                0xca96_6ab5_00d8_90ac,
                0xc0e6_f515_9f04_e9f9,
                0
            ]
        );

        let mut r2 = [0u64; 5];
        let data: Vec<u8> = (0..600u32).map(|i| (i % 253) as u8).collect();
        city_hash_crc256(&data, &mut r2);
        assert_eq!(
            r2,
            [
                0x061e_6da9_02db_a4b3,
                0x384c_045c_eefb_5441,
                0x5737_01bd_f0b9_ecce,
                0x3ecd_9f97_40be_750a,
                0
            ]
        );
    }
}
