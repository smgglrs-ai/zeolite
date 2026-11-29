//! The NPU40XX native INT4 compressed-weight format — the KG-table
//! legacy class (stage17-int4).
//!
//! Derived compiler-as-oracle (the zgroup-stage method: the v1.39.1
//! driver compiler, `libopenvino_intel_npu_compiler_loader.so`, compiler
//! id fb82376a2ea, driven through the vcl C ABI with the LNL device
//! 0x643E; the harness `/tmp/opencode/zoracle_i4.cpp`, mode 6 = a
//! 16->32ch 3x3 pad-1 8x8 conv with per-tensor u4-zp8 FakeQuantize'd
//! weights + u8 act/out FQ wrappers). The oracle blob's constant
//! section is pinned byte-exactly by the fixture
//! `src/kg_i4_oracle_m6.bin` (KG table 512 B + 32 i4 weight sets).
//!
//! THE FORMAT (every rule double-pinned: npu_compiler source line +
//! oracle bytes):
//!
//! - **Register delta vs the f16 conv: `wmode = I4` (3) and NOTHING
//!   ELSE.** tensor_mode bits 0..3 (VpuInputTensorDType::I4 = 0x03,
//!   vpu_nce_hw_40xx.h:563-575; written by lowerToRegCommonIDUWeightsOp,
//!   lower_to_registers.hpp:274-275 via getTensorMode:95-96). amode
//!   stays FP16 (0) — f16 activations x i4 weights is a native MPE
//!   class (mpe_cfg/mpe_mode unchanged: the oracle's conv carries
//!   mpe_cfg = 0). kernel_pad_cfg, PPE block, odu_cfg: the f16 conv
//!   verbatim.
//! - **KG table entry (16 B per OC, count = align16(OC))**:
//!   `{u32 data_ptr; u32 0x00FFFFFF (SPARSITY_PTR_WHEN_NO_SPARSITY,
//!   nce_sparsity.hpp:30, masked & 0x0FFFFFFF at nce_sparsity.cpp:179-183);
//!   f32 scale; f32 bias}` (WEIGHT_TABLE_NUM_ELEMENTS_PER_OC = 4,
//!   nce_invariant.hpp:27; getWeightsTable, nce_sparsity.cpp:235-250).
//! - **scale word = f32 bits of the PER-TENSOR weight dequant scale**
//!   — for f16 in/out exactly `wScale`: getMultShiftFunc computes
//!   rescale = wScale*inScale/outScale (nce_sparsity.hpp:96-104) and
//!   arch37xx::getScale returns toHex(rescale) (the f32 bits) whenever
//!   the input type is a FloatType (nce_sparsity_converters.cpp:14-21,
//!   the NPU37XX/40XX converter, factories/nce_sparsity_converters.cpp:
//!   18-21). The oracle's word = 0x3E800000 (0.25) for FQ bounds
//!   [-8*0.25, 7*0.25].
//! - **bias word = f32 bits of bias / wScale** (getBiasFunc's isFloat
//!   path divides the bias by the filter scale before storing,
//!   nce_sparsity.cpp:92-99) — i.e. the PPE FP pipeline applies the
//!   scale AFTER the bias add: out = (acc + bias/s) * s (the derived
//!   model; the hardware gate below is the confirmation).
//! - **KG data: per-OC weight set of IC*KY*KX i4 codes.** Set stride =
//!   align16(ceil(elems/2)) bytes (VPU_WEIGHT_SET_BYTE_ALIGNMENT = 16,
//!   nce_invariant.hpp:39; getAlignment(i4) = 32 elements,
//!   nce_invariant.cpp:135-137; the oracle: 144 elems -> 72 B -> 80 B,
//!   ptr steps 0x50, the 8-B tail zero).
//! - **Code = clamp(round((w - low)/step), 0, 15) - 8** — the u4 zp=8
//!   asymmetric code shifted into two's-complement i4 by
//!   changeStorageTypeToI4 (convert_weights_to_i4.cpp:159-186: offset =
//!   (storageMax+1)/2 = 8, zp -= offset). Verified byte-exact against
//!   the oracle's data (the fixture test).
//! - **Packing: 2 codes per byte, per 16-channel kk-group.** The set is
//!   [kk = 0..KY*KX)[16 channels]: nibble-stream index (HIGH nibble
//!   first) j = 16*kk + (i ^ 1) — equivalently byte m of each group
//!   holds channel 2m+1 in the HIGH nibble and channel 2m in the LOW.
//!   (Derived from the oracle by permutation intersection over all 32
//!   channels — uniquely pinned 144/144; see the fixture test. NOTE:
//!   this is the OPPOSITE nibble order from Const's unpackSubByteData
//!   (convert_elem_type.cpp:30-55, elem 2k from the HIGH nibble) — the
//!   NCE-facing KG packing is not the const-dialect's unpack order.)
//! - **weight_size (variant) = IC*KY*KX ELEMENTS — unchanged from
//!   f16** (buildIDUWeightSet's CONV rule; the oracle carries 0x90 =
//!   144 for the i4 conv, same as the f16 conv's). weight_num =
//!   align16(OC).
//!
//! ENVELOPE (oracle-probed negatives, each recorded so it is not
//! retried):
//! - **Per-channel weight scales are NOT supported**: a genuinely
//!   per-channel FQ (varying bounds, zp still 8) makes the compiler
//!   DEQUANTIZE the weights back to f16 (the const section grows to
//!   table + OC*IC*KY*KX*2, wmode = 0 — modes 3/5/7 of the harness).
//!   Only the per-tensor (or per-channel-uniform) class keeps i4 on the
//!   wire. The KG table's per-OC scale word exists, but the pipeline
//!   never emits a varying one for sub-byte weights.
//! - **IC must be a multiple of 16**: IC = 8 (the channel-expand case)
//!   also dequantizes to f16 (harness mode 8). The 16-channel kk-group
//!   packing has no sub-16 form on this path.
//! - **The retention trigger in OV IR terms** is the quantized-weights
//!   FQ (u4, zp = 8, per-tensor) surviving the pipeline — which the
//!   harness only achieved with an act FQ (u8) present; with bare f16
//!   activations the SAME weights dequantize (modes 0/1: wmode = 0 with
//!   the i4 data still in the const — an internally INCONSISTENT blob:
//!   table ptrs stepping 80 B over i4 data while wmode says FP16; the
//!   mode-0/2 blob diff is EXACTLY the wmode byte). The sanctioned
//!   emission is the mode-6 class: wmode = I4 with i4 data.
//! - f16 GROUP scales (the mission's "int4-gq" shape) do not exist in
//!   this format — the NPU40XX legacy KG table is per-tensor-scale
//!   only. (NPU60XX's "new weights table format" — separate scale/bias/
//!   zero-point tables, f8 scales — is a different architecture.)

use crate::workload_dpu_gen::align_up;

/// SPARSITY_PTR_WHEN_NO_SPARSITY (nce_sparsity.hpp:30), already masked
/// to the 28 bits the HW uses (nce_sparsity.cpp:179-183).
pub const SPARSITY_PTR_WHEN_NO_SPARSITY: u32 = 0x00FF_FFFF;
/// VpuInputTensorDType::I4 (vpu_nce_hw_40xx.h:567) — tensor_mode bits
/// 0..3.
pub const WMODE_I4: u32 = 0x3;
/// VPU_WEIGHT_SET_BYTE_ALIGNMENT (nce_invariant.hpp:39): the per-OC KG
/// data set stride in bytes.
pub const WEIGHT_SET_BYTE_ALIGNMENT: usize = 16;
/// KG table entry size: WEIGHT_TABLE_NUM_ELEMENTS_PER_OC (4,
/// nce_invariant.hpp:27) x 4 B.
pub const KG_ENTRY_BYTES: usize = 16;

/// The u4-zp8 asymmetric quantization code, shifted to two's-complement
/// i4 (changeStorageTypeToI4, convert_weights_to_i4.cpp:159-186):
/// `q = clamp(round((w - low)/step), 0, 15) - 8` with `low = -8*s`,
/// `step = s` (the FQ bounds [-8s, 7s], levels 16).
pub fn i4_code(w: f32, scale: f32) -> i8 {
    let q = ((w + 8.0 * scale) / scale).round();
    let q = q.clamp(0.0, 15.0) as i8;
    q - 8
}

/// The per-OC KG data set byte stride: align16(ceil(elems/2)).
pub fn kg_set_stride(elems: usize) -> usize {
    align_up(elems.div_ceil(2), WEIGHT_SET_BYTE_ALIGNMENT)
}

/// Packs ONE per-OC weight set: `codes[kk*16 + i]` (kk = kernel
/// position, i = channel — the OIYX order [i][ky][kx] flattened with i
/// OUTERMOST, i.e. the natural [OC][IC][KY][KX] const sliced per OC).
/// Output: `kg_set_stride(codes.len())` bytes, the tail zero.
///
/// The nibble rule (oracle-pinned, see the module doc): byte m of each
/// 16-channel kk-group holds channel 2m+1 in the HIGH nibble and
/// channel 2m in the LOW.
pub fn pack_i4_set(codes: &[i8]) -> Vec<u8> {
    assert!(
        codes.len() % 16 == 0,
        "i4 KG set: element count must be a multiple of 16 (the kk-group \
         granularity; IC must be a 16-multiple on this path)"
    );
    let stride = kg_set_stride(codes.len());
    let mut out = vec![0u8; stride];
    for kk in 0..codes.len() / 16 {
        for i in 0..16 {
            let nib = (codes[kk * 16 + i] & 0xF) as u8;
            let byte = kk * 8 + i / 2;
            if i % 2 == 0 {
                out[byte] |= nib; // even channel -> LOW nibble
            } else {
                out[byte] |= nib << 4; // odd channel -> HIGH nibble
            }
        }
    }
    out
}

/// Host-side decode (the roundtrip verification side): reads a KG data
/// set back into per-element i4 codes.
pub fn decode_i4_set(bytes: &[u8], elems: usize) -> Vec<i8> {
    assert_eq!(bytes.len(), kg_set_stride(elems), "set stride");
    let mut out = vec![0i8; elems];
    for kk in 0..elems / 16 {
        for i in 0..16 {
            let byte = bytes[kk * 8 + i / 2];
            let nib = if i % 2 == 0 {
                (byte & 0xF) as i8
            } else {
                ((byte >> 4) & 0xF) as i8
            };
            // sign-extend the 4-bit two's-complement code
            out[kk * 16 + i] = if nib >= 8 { nib - 16 } else { nib };
        }
    }
    out
}

/// One KG table entry (getWeightsTable, nce_sparsity.cpp:235-250):
/// `{data_ptr (relative to wt_base, 16-B aligned steps); 0x00FFFFFF;
/// f32 scale; f32 bias/scale}`. `bias` is the RAW addend — the stored
/// word is the compiler's pre-divided `bias / scale` (getBiasFunc's
/// isFloat path, nce_sparsity.cpp:92-99: the PPE applies the scale
/// after the bias add).
pub fn kg_table_entry(data_off: usize, scale: f32, bias: f32) -> [u8; KG_ENTRY_BYTES] {
    assert!(
        data_off % WEIGHT_SET_BYTE_ALIGNMENT == 0,
        "KG data pointers must be 16-B aligned (ALIGNMENT_REQUIREMENT_IN_ELEMENTS, \
         nce_sparsity.hpp:41)"
    );
    let mut e = [0u8; KG_ENTRY_BYTES];
    e[0..4].copy_from_slice(&(data_off as u32).to_le_bytes());
    e[4..8].copy_from_slice(&SPARSITY_PTR_WHEN_NO_SPARSITY.to_le_bytes());
    e[8..12].copy_from_slice(&scale.to_le_bytes());
    e[12..16].copy_from_slice(&(bias / scale).to_le_bytes());
    e
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The oracle fixture: the REAL compiler's constant section for the
    /// mode-6 conv (16->32ch 3x3 pad-1 8x8, per-tensor u4-zp8 weights,
    /// scale 0.25, act/out u8 FQ wrappers) — 512 B of KG table + 32 x
    /// 80 B of i4 weight sets. The harness's weight generator (LCG,
    /// seed 12345, values in [-8, 8)) is reproduced here and packed by
    /// OUR emitter: the data region must be BYTE-IDENTICAL.
    #[test]
    fn oracle_m6_fixture_byte_exact() {
        let fixture = include_bytes!("kg_i4_oracle_m6.bin");
        assert_eq!(fixture.len(), 512 + 32 * 80);

        // the harness's deterministic weights: [OC][IC][KY][KX]
        let mut st: u32 = 12345;
        let mut wf = [0f32; 32 * 16 * 9];
        for w in wf.iter_mut() {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            st ^= st >> 13;
            *w = (((st >> 8) % 17) as i32 - 8) as f32;
        }
        let scale = 0.25f32;

        // KG table: 32 entries, ptr steps 0x50, sparsity sentinel,
        // f32 0.25, bias 0 — pinned field by field.
        for e in 0..32 {
            let (ptr, sp, sc, bi) = (
                u32::from_le_bytes(fixture[e * 16..e * 16 + 4].try_into().unwrap()),
                u32::from_le_bytes(fixture[e * 16 + 4..e * 16 + 8].try_into().unwrap()),
                u32::from_le_bytes(fixture[e * 16 + 8..e * 16 + 12].try_into().unwrap()),
                u32::from_le_bytes(fixture[e * 16 + 12..e * 16 + 16].try_into().unwrap()),
            );
            assert_eq!(ptr, 0x18200 + 80 * e as u32, "entry {e} ptr");
            assert_eq!(sp, SPARSITY_PTR_WHEN_NO_SPARSITY, "entry {e} sparsity");
            assert_eq!(sc, scale.to_bits(), "entry {e} scale");
            assert_eq!(bi, 0, "entry {e} bias");
        }

        // KG data: our emitter vs the oracle bytes.
        for oc in 0..32 {
            // codes[kk*16 + i] = quantize(wf[oc][i][ky][kx]) — the
            // OIYX per-OC slice with i outermost (kk = ky*3+kx).
            let mut codes = [0i8; 144];
            for i in 0..16 {
                for kk in 0..9 {
                    codes[kk * 16 + i] = i4_code(wf[oc * 144 + i * 9 + kk], scale);
                }
            }
            let packed = pack_i4_set(&codes);
            let oracle = &fixture[512 + oc * 80..512 + (oc + 1) * 80];
            assert_eq!(&packed[..], oracle, "OC {oc} weight set");
            // roundtrip: decode(pack(q)) == q
            assert_eq!(
                decode_i4_set(&packed, 144),
                codes.to_vec(),
                "OC {oc} roundtrip"
            );
        }
    }

    /// The nibble rule in isolation (hand-computed): byte m of a
    /// 16-channel group holds ch 2m (LOW) and 2m+1 (HIGH).
    #[test]
    fn nibble_order_pin() {
        // codes for one kk-group: ch0..ch15 = 0..=15 (i4 codes -8..7)
        let codes: Vec<i8> = (0..16i8).collect();
        let packed = pack_i4_set(&codes);
        assert_eq!(packed.len(), 16); // 8 B used, set aligned to 16
        assert_eq!(&packed[8..], &[0u8; 8][..]); // the alignment tail
        for m in 0..8 {
            let lo = (packed[m] & 0xF) as i8; // ch 2m
            let hi = ((packed[m] >> 4) & 0xF) as i8; // ch 2m+1
            assert_eq!(
                lo,
                (2 * m as i8) & 0xF,
                "byte {m} low nibble = ch {}",
                2 * m
            );
            assert_eq!(
                hi,
                (2 * m as i8 + 1) & 0xF,
                "byte {m} high nibble = ch {}",
                2 * m + 1
            );
        }
        // two kk-groups: 32 elems -> 16 B, groups contiguous
        let codes2: Vec<i8> = codes.iter().cloned().chain(codes.iter().cloned()).collect();
        assert_eq!(pack_i4_set(&codes2).len(), 16);
    }

    /// The set-stride rule: align16(ceil(elems/2)) — the oracle's
    /// 144 elems -> 72 -> 80.
    #[test]
    fn stride_rule() {
        assert_eq!(kg_set_stride(16), 16); // one kk-group: 8 B used, 16-B set align
        assert_eq!(kg_set_stride(32), 16);
        assert_eq!(kg_set_stride(144), 80); // the oracle's conv
        assert_eq!(kg_set_stride(256), 128); // the K=256 M-GEMM gate
        assert_eq!(kg_set_stride(1536), 768); // the Qwen hidden width
    }

    /// The code rule: clamp(round((w+8s)/s)) - 8 — the changeStorageTypeToI4
    /// shift of the u4 zp=8 code.
    #[test]
    fn code_rule() {
        let s = 0.25f32;
        assert_eq!(i4_code(0.0, s), 0);
        assert_eq!(i4_code(1.75, s), 7); // high bound -> u4 15 -> i4 +7
        assert_eq!(i4_code(-2.0, s), -8); // low bound -> u4 0 -> i4 -8
        assert_eq!(i4_code(8.0, s), 7); // clamps high
        assert_eq!(i4_code(-8.0, s), -8); // clamps low
        assert_eq!(i4_code(0.13, s), 1); // round(8.52)=9 -> 1
        assert_eq!(i4_code(-0.13, s), -1); // round(7.48)=7 -> -1
    }

    /// The table entry: bias stored PRE-DIVIDED by the scale
    /// (getBiasFunc's isFloat path — the PPE applies the scale after
    /// the bias add).
    #[test]
    fn table_entry_bias_predivided() {
        let e = kg_table_entry(0x240, 0.25, 4.0);
        assert_eq!(u32::from_le_bytes(e[0..4].try_into().unwrap()), 0x240);
        assert_eq!(
            u32::from_le_bytes(e[4..8].try_into().unwrap()),
            SPARSITY_PTR_WHEN_NO_SPARSITY
        );
        assert_eq!(f32::from_le_bytes(e[8..12].try_into().unwrap()), 0.25);
        assert_eq!(f32::from_le_bytes(e[12..16].try_into().unwrap()), 16.0); // 4/0.25
    }

    /// The oracle's mode-9 pin (OC = 8): weight_num = align16(OC) = 16
    /// — the table carries 16 REAL entries stepping 0x50 over 16 sets
    /// (the last 8 pointing at zero data), not the expanded-clone form.
    /// (Verified against zi4_m9.blob at derivation time; the rule is
    /// the existing f16 emitter's, unchanged.)
    #[test]
    fn weight_num_align16() {
        assert_eq!(crate::workload_dpu_gen::align_up(8usize, 16), 16);
        assert_eq!(crate::workload_dpu_gen::align_up(32usize, 16), 32);
    }
}
