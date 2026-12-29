//! THE MODEL BOOKENDS (stage 16) — the embedding lookup and the lm_head
//! projection, completing the transformer's input and output paths around
//! the NPU decoder layer (docs/llm-npu-gap.md §3: "embedding: host
//! (trivial lookup); lm_head: ... weight streaming dominates").
//!
//! # The design — what is host, what is NPU, and why
//!
//! | bookend | where | mechanism | the real system's answer |
//! |---|---|---|---|
//! | embedding | HOST, ZERO-COPY | the [vocab, hidden] f16 matrix lives in one NPU-visible BO; the token id selects the row by POINTER — the layer blob's `token` input argument is bound at `embed + id*hidden*2`, so the blob's existing input DMA streams exactly the selected row. No per-step copy, no gather op, no extra task. | the same: the OV IR's `Gather(embed, input_ids)` is a 2.3-million-way select of a 3 KB row — the plugin materializes it on the host (or the NPU sees only the row); "compute" is the wrong tool for a row copy |
//! | lm_head | HOST | the layer's `layer_out` ([1, hidden] f16) returns from the NPU as it already does; the host applies the [hidden, vocab] GEMV in f32 and argmaxes. ~2*vocab*hidden FLOP (466 MFLOP at the Qwen vocab) — milliseconds on the CPU. | the MNIST head precedent (stage 11-head: "the sanctioned CPU-head hybrid"); OpenVINO keeps lm_head in the graph, but at 466 MB of f16 weights it is pure weight streaming — the NPU's only win there is bandwidth, and the honest chunk math (below) puts the streamed form past every proven graph boundary |
//!
//! THE NPU-SIDE lm_head CHUNK MATH (why host is not just pragmatic but
//! currently the only legal shape): a streamed lm_head at vocab 151936
//! needs N-chunks of at most ~192 outputs (two double-buffered KG slots
//! of chunk*1536*2 B inside the ~1.36-MiB workspace) = **792+ streamed
//! chunks**. The standalone rung-1b FFN gate is hardware-proven at 120
//! chunks and the in-layer boundary is 88 (docs/layer.md §8.3) — 792 is
//! an order of magnitude past both. An NPU lm_head therefore needs a
//! MULTI-JOB streaming design (re-submit per chunk group, partial logits
//! accumulated in DDR) — recorded as the follow-up, not attempted.
//!
//! THE NPU-SIDE EMBEDDING (the 1-hot GEMV) is likewise recorded, not
//! built: the zero-copy pointer binding IS a 1-hot gather with zero
//! tasks; a DPU 1-hot GEMV would stream the whole 3-466 MB embedding
//! matrix per step to multiply it by a basis vector.
//!
//! # Numerics
//!
//! - Embedding weights: pseudorandom fractional f16 in the layer's
//!   expf-pin input band (sign random, exponent 2^-2..2^1, 10-bit
//!   mantissa — the same generator class as the layer-full gate's
//!   random tokens, so every act kernel stays in its pinned domain).
//! - lm_head weights: the established DYADIC INTEGER contract
//!   (`mm_weight` lineage, distinct salt): values in [-8, 8) x 2^-8, so
//!   with INTEGER inputs every product is an exact multiple of 2^-8 and
//!   the f32 accumulation is ORDER-INDEPENDENT (pinned by test). On the
//!   gate's fractional layer outputs the host GEMV is bit-exact vs the
//!   reference BY CONSTRUCTION (same f32 k-ascending order on both
//!   sides); the honest cross-order check (k-ascending vs pairwise
//!   tree) is reported per step as ulp diffs + prediction agreement.

/// One embedding element: pseudorandom finite f16 in the expf-pin input
/// band (the layer-full random-token generator, seeded by (id, k) —
/// deterministic, no storage).
pub fn embed_bits(id: usize, k: usize) -> u16 {
    let mut state = 0xE4B1_2A55u32
        ^ (id as u32).wrapping_mul(0x9E37_79B9)
        ^ (k as u32).wrapping_mul(0x85EB_CA6B);
    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    let r = state >> 8;
    let sign = (r & 0x8000) as u16;
    let exp = (((r >> 12) & 0x3) + 13) as u16; // 2^-2..2^1
    sign | (exp << 10) | ((r & 0x3ff) as u16)
}

/// The lm_head weight W[v][k] — the dyadic integer contract (a distinct
/// salt from `mm_weight` so the bookends never collide with a layer
/// weight): (pseudorandom integer in [-8, 8)) / 256.
pub fn lm_weight(v: usize, k: usize) -> f32 {
    let mut state = 0xC0FF_EE00u32
        ^ (v as u32).wrapping_mul(0x27D4_EB2F)
        ^ (k as u32).wrapping_mul(0x1656_67B1);
    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    state ^= state >> 13;
    (((state >> 8) % 17) as i32 - 8) as f32 / 256.0
}

/// The host lm_head GEMV: logits[v] = sum_k W[v][k] * f32(x[k]) over
/// the f16 hidden state — f32 accumulation, k ascending (the order both
/// the pipeline and the reference use). Weights are generated on the
/// fly (`lm_weight`) — the 466-MB real-vocab matrix is never stored.
pub fn lm_head_gemv(hidden: usize, vocab: usize, x_f16: &[u16]) -> Vec<f32> {
    assert_eq!(x_f16.len(), hidden, "lm_head input width");
    let x: Vec<f32> = x_f16
        .iter()
        .map(|&h| crate::workload_dpu::f16_bits_to_f32_pub(h))
        .collect();
    let mut logits = vec![0.0f32; vocab];
    for (v, lv) in logits.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for k in 0..hidden {
            acc += lm_weight(v, k) * x[k];
        }
        *lv = acc;
    }
    logits
}

/// The CROSS-ORDER reference (gate (b)'s honest numerics check): the
/// same GEMV with a pairwise summation tree over k. Under the dyadic
/// INTEGER contract this is bit-identical to `lm_head_gemv`
/// (order-independent exact arithmetic — pinned by test); on fractional
/// data it differs only in final-ulp rounding, which the gate reports.
pub fn lm_head_gemv_pairwise(hidden: usize, vocab: usize, x_f16: &[u16]) -> Vec<f32> {
    assert_eq!(x_f16.len(), hidden, "lm_head input width");
    let x: Vec<f32> = x_f16
        .iter()
        .map(|&h| crate::workload_dpu::f16_bits_to_f32_pub(h))
        .collect();
    let pairwise = |terms: &[f32]| -> f32 {
        // bottom-up pairing; the odd tail folds in at the end.
        let mut level: Vec<f32> = terms.to_vec();
        while level.len() > 1 {
            let mut next = Vec::with_capacity(level.len().div_ceil(2));
            let mut i = 0;
            while i + 1 < level.len() {
                next.push(level[i] + level[i + 1]);
                i += 2;
            }
            if i < level.len() {
                next.push(level[i]);
            }
            level = next;
        }
        level[0]
    };
    let mut logits = vec![0.0f32; vocab];
    for v in 0..vocab {
        let terms: Vec<f32> = (0..hidden).map(|k| lm_weight(v, k) * x[k]).collect();
        logits[v] = pairwise(&terms);
    }
    logits
}

/// Argmax over the logits — the FIRST maximum wins (ties deterministic).
pub fn argmax(logits: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, &l) in logits.iter().enumerate() {
        if l > logits[best] {
            best = i;
        }
    }
    best
}

/// The deterministic per-step token id for the gate (random token ids,
/// seeded — the mission's dataset).
pub fn gate_token_id(seed: u32, step: usize, vocab: usize) -> usize {
    let mut state = seed ^ 0xDEAD_BEEF ^ (step as u32).wrapping_mul(0x9E37_79B9);
    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    ((state >> 8) as usize) % vocab
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_f16(x: f32) -> u16 {
        crate::workload_dpu::f32_to_f16_bits_generic_pub(x)
    }
    fn to_f32(h: u16) -> f32 {
        crate::workload_dpu::f16_bits_to_f32_pub(h)
    }

    /// The embedding generator: deterministic, finite, in the expf-pin
    /// band (exponent field 13..16 → magnitudes 2^-2..2^1), rows distinct.
    #[test]
    fn embed_band_and_determinism() {
        let row = |id: usize| -> Vec<u16> { (0..1536).map(|k| embed_bits(id, k)).collect() };
        let r0 = row(0);
        let r0b = row(0);
        assert_eq!(r0, r0b, "deterministic");
        let r1 = row(1);
        assert_ne!(r0, r1, "distinct rows");
        for (i, &h) in r0.iter().enumerate() {
            assert_eq!(h & 0x7C00, embed_bits(0, i) & 0x7C00);
            let exp = (h >> 10) & 0x1F;
            assert!(
                (13..=16).contains(&exp),
                "element {i}: exponent {exp} outside the input band"
            );
            assert!(to_f32(h).is_finite());
        }
    }

    /// The lm_head weights: dyadic multiples of 2^-8 in [-8, 8) — and
    /// f16-EXACT (m/256 with |m| < 2048 fits f16's 11-bit mantissa), so
    /// storing the matrix as f16 is lossless.
    #[test]
    fn lm_weights_dyadic() {
        for v in 0..64 {
            for k in 0..64 {
                let w = lm_weight(v, k);
                assert!(w.abs() < 8.0);
                assert_eq!(w * 256.0, (w * 256.0).round(), "not a multiple of 2^-8");
                assert_eq!(
                    to_f32(to_f16(w)),
                    w,
                    "the dyadic contract must be f16-exact (stored-matrix losslessness)"
                );
            }
        }
    }

    /// THE ORDER-INDEPENDENCE PIN (gate (b)'s foundation): under the
    /// dyadic integer contract (integer inputs x weights that are exact
    /// multiples of 2^-8 with |sum numerators| < 2^24) the k-ascending
    /// and pairwise-tree GEMVs are BIT-IDENTICAL — any summation order
    /// computes the same exact f32 value.
    #[test]
    fn gemv_order_independent_on_integer_contract() {
        let hidden = 256;
        let vocab = 48;
        let x: Vec<u16> = (0..hidden)
            .map(|k| to_f16(((k % 9) as i32 - 4) as f32))
            .collect();
        let a = lm_head_gemv(hidden, vocab, &x);
        let b = lm_head_gemv_pairwise(hidden, vocab, &x);
        assert_eq!(a, b, "the integer contract must be order-independent");
        // and against a hand-rolled third order (v-outer/k-descending).
        for v in 0..vocab {
            let mut acc = 0.0f32;
            for k in (0..hidden).rev() {
                acc += lm_weight(v, k) * to_f32(x[k]);
            }
            assert_eq!(acc, a[v], "v={v}");
        }
    }

    /// Argmax: the first maximum wins.
    #[test]
    fn argmax_first_max() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[f32::NEG_INFINITY; 4]), 0);
    }

    /// The gate token ids: deterministic, in range, non-degenerate
    /// (not all the same id).
    #[test]
    fn gate_token_ids_in_range() {
        let ids: Vec<usize> = (0..8)
            .map(|t| gate_token_id(0x1234_5678, t, 1000))
            .collect();
        assert!(ids.iter().all(|&i| i < 1000));
        assert!(ids.iter().any(|&i| i != ids[0]));
        assert_eq!(
            ids,
            (0..8)
                .map(|t| gate_token_id(0x1234_5678, t, 1000))
                .collect::<Vec<_>>()
        );
    }
}
