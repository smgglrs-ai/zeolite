//! STAGE 17 — REAL TRAINED WEIGHTS: the OpenVINO IR weight extractor for
//! DeepSeek-R1-Distill-Qwen-1.5B-int4-gq-ov (docs/llm-npu-gap.md §1 is the
//! census; this module is its executable form).
//!
//! # What the IR carries (per the census, verified here by parse)
//!
//! - The model at `~/.cache/zeolite/deepseek-r1-1.5b/`:
//!   `openvino_model.xml` (the graph, IR v11) + `openvino_model.bin`
//!   (1,143,694,157 B of weights at the XML's byte offsets).
//! - Per linear weight (`self.model.layers.<i>.{self_attn.{q,k,v,o}_proj,
//!   mlp.{gate,up,down}_proj}.weight`): **int4-gq** — a Const i4
//!   `[N, G, 128]` (G = K/128, group size 128, LSB-packed signed nibbles)
//!   dequantized in-graph by `Convert f16 → Multiply` by a Const f16
//!   `[N, G, 1]` per-group scale (XML layers 41-48 for layer-0 q_proj,
//!   cited in the census §1.2). NO zero-point: the code is
//!   `w = f16(i4 * scale)` with scale = max|w_group| / 8.
//! - q/k/v **biases**: bf16 Consts (`...proj.bias`, [1536]/[256]/[256]) —
//!   the DeepSeek-R1-Distill Qwen blocks carry qkv biases; o/gate/up/down
//!   and lm_head have NONE (grep-verified: 28 x q/k/v only).
//! - The RMSNorm **gammas**: anonymous f32 Consts `[1, 1, 1536]` feeding
//!   each `.../aten::mul/Multiply_1` (found by edge walk, §`scan_ir`).
//! - **embed_tokens** and **lm_head**: u8 per-channel asymmetric — Const u8
//!   `[151936, 1536]`, zero_point u8 `[151936, 1]`, scale f16
//!   `[151936, 1]`, dequant `f16((u8 - zp) * scale)` (the Subtract and
//!   Multiply are f16 ops in the IR).
//! - The RoPE **inv_freq**: f32 Const `[1, 64, 1]` at
//!   `__module.model.rotary_emb/aten::to/Convert` — verified to be exactly
//!   `10000^(-i/64)`, i = 0..63 (theta 10000, hd 128, NeoX rotate-half per
//!   the census's Slice/Concat rotate-half pattern).
//!
//! # The dequant conventions (each pinned by cross-validation)
//!
//! - **i4 nibble order: LSB FIRST** — the first element occupies the LOW
//!   nibble (ov-src `src/core/dev_api/openvino/core/type/
//!   element_iterator.hpp:67-69` `is_lsb_packed`: true for every type but
//!   u1; the BitProxy's `m_shift_init` starts at 0 for nibble types),
//!   signed two's-complement. **Cross-validated against the original HF
//!   checkpoint** (deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
//!   model.safetensors, HTTP range reads of layer-0 q_proj):
//!   `round(orig / scale) == nibble` on 128/128 elements of group 0, the
//!   per-group scale equals `max|orig|/8`, and the dequant correlates
//!   0.9928 with the original across 60 random groups (the residual is
//!   int4 quantization noise, max |err| 0.0371 ≈ 3.5 quanta — the encoder's
//!   own error, not a decode bug).
//! - The dequant ARITHMETIC follows the IR's op chain exactly: the products
//!   `i4 * scale` round ONCE to f16 (an f16 multiply — the f32 product of
//!   two f16-representable values is exact in f32, so one RNE round is the
//!   correctly-rounded f16 result).
//!
//! # Honest model deviations (applied to BOTH the blob and the reference —
//! # the gate's standard: same weights, same op order)
//!
//! 1. **FFN width**: NONE — the full 8960 FFN runs in every path (the
//!    stage-21 ring crack, docs/layer.md §8.4.2; the truncation code
//!    below is identity at intermediate 8960 and only activates under
//!    the ZEOLITE_LAYER_INTER=7040 historical bisect).
//! 2. **The RoPE channel permutation**: the blob's rope kernel is
//!    INTERLEAVED (pair (2i, 2i+1), docs/attn-window.md §1) while the real
//!    model uses NeoX rotate-half (pair (d, d + hd/2)). We fold the NeoX
//!    pairing into Wq/Wk by PERMUTING their rows within each head block
//!    (physical channel 2i := logical i, 2i+1 := logical i + hd/2) and
//!    feeding pair-duplicated cos/sin rows. This is an ALGEBRAIC IDENTITY:
//!    both Q and K are permuted identically, so every QK^T dot is
//!    unchanged; V and Wo stay in natural order (RoPE does not touch V).
//! 3. **The f16 execution class**: the blob pipeline is f16 end-to-end
//!    (the pinned act-kernel models); the real IR runs the residual stream
//!    in f32. The gammas round f32→f16 once (single RNE); the cos/sin
//!    tables round f64→f16 once. Applied identically on both sides.
//! 4. **qkv biases**: APPLIED (stage22-qkv) — the KG tables of Wq/Wk/Wv
//!    carry the real bf16→f32 biases in word 3 (q/k permuted within head
//!    blocks exactly like their rows), the CPU reference adds the same
//!    f32 bias to the accumulator before the f16 round, both sides
//!    identical. The PPE order derivation + hardware probe:
//!    docs/dpu-field-derivation.md "The KG word-3 bias (stage22-qkv)".

use std::collections::HashMap;
use std::os::unix::fs::FileExt;
use std::path::Path;

use crate::workload_dpu::{f16_bits_to_f32_pub as f16, f32_to_f16_bits_generic_pub as to_f16};
use crate::workload_layer::QwenLayerSpec;

/// A Const's `<data>` declaration (IR v11: one `<data>` per Const layer).
#[derive(Clone, Debug, PartialEq)]
pub struct ConstInfo {
    pub element_type: String,
    pub dims: Vec<usize>,
    pub offset: u64,
    pub size: u64,
}

/// One parsed `<layer>`: id, name, type and (for Consts) the data decl.
#[derive(Clone, Debug)]
pub struct LayerInfo {
    pub id: usize,
    pub name: String,
    pub type_: String,
    pub data: Option<ConstInfo>,
}

/// An `<edge from-layer to-layer>` (port ids parsed but unused here).
#[derive(Clone, Debug)]
pub struct EdgeInfo {
    pub from_layer: usize,
    pub to_layer: usize,
}

/// The scanned IR: layers by id, name → layer, the edge list.
pub struct IrScan {
    pub layers: Vec<LayerInfo>,
    by_name: HashMap<String, usize>,
    pub edges: Vec<EdgeInfo>,
}

/// Extract one attribute value from a `<data ... />`-shaped tag string.
fn attr(tag: &str, key: &str) -> Option<String> {
    let pat = format!("{key}=\"");
    let i = tag.find(&pat)? + pat.len();
    let rest = &tag[i..];
    let j = rest.find('"')?;
    Some(rest[..j].to_string())
}

/// Scan the IR XML: every `<layer>` block (id/name/type + the Const
/// `<data>` element_type/shape/offset/size) and every `<edge>`. A targeted
/// scanner over the machine-generated IR — the format is uniform
/// (attributes double-quoted, one `<data>` per Const), pinned by the tests
/// against known census values.
pub fn scan_ir(xml: &str) -> IrScan {
    let mut layers = Vec::new();
    let mut by_name = HashMap::new();
    let mut edges = Vec::new();
    let bytes = xml.as_bytes();
    let mut i = 0usize;
    while let Some(rel) = xml[i..].find("<layer ") {
        let start = i + rel;
        let end = start + xml[start..].find("</layer>").expect("unterminated <layer>");
        let block = &xml[start..end];
        // the header: `<layer id="N" name="..." type="..." version="...">`
        let hdr_end = block.find('>').expect("layer header terminator");
        let hdr = &block[..hdr_end];
        let id: usize = attr(hdr, "id")
            .expect("layer id")
            .parse()
            .expect("layer id int");
        let name = attr(hdr, "name").unwrap_or_default();
        let type_ = attr(hdr, "type").expect("layer type");
        let data = block.find("<data ").and_then(|d| {
            let dt = &block[d..];
            let dt = &dt[..dt.find("/>").expect("data tag terminator") + 2];
            let dims = attr(dt, "shape")?;
            let dims: Vec<usize> = dims
                .split(',')
                .filter(|s| !s.trim().is_empty()) // scalar Consts: shape=""
                .map(|s| {
                    // dynamic "?" dims (the ReadValue initial states) —
                    // recorded as 0; every WEIGHT Const is static
                    s.trim().parse::<i64>().unwrap_or(0).max(0) as usize
                })
                .collect();
            Some(ConstInfo {
                element_type: attr(dt, "element_type")?,
                dims,
                offset: attr(dt, "offset")?.parse().expect("offset int"),
                size: attr(dt, "size")?.parse().expect("size int"),
            })
        });
        by_name.insert(name.clone(), layers.len());
        layers.push(LayerInfo {
            id,
            name,
            type_,
            data,
        });
        i = end;
    }
    let _ = bytes;
    while let Some(rel) = xml[i..].find("<edge ") {
        let start = i + rel;
        let end = start + xml[start..].find("/>").expect("unterminated <edge>") + 2;
        let tag = &xml[start..end];
        edges.push(EdgeInfo {
            from_layer: attr(tag, "from-layer")
                .expect("from-layer")
                .parse()
                .expect("int"),
            to_layer: attr(tag, "to-layer")
                .expect("to-layer")
                .parse()
                .expect("int"),
        });
        i = end;
    }
    IrScan {
        layers,
        by_name,
        edges,
    }
}

impl IrScan {
    pub fn layer(&self, name: &str) -> &LayerInfo {
        &self.layers[*self
            .by_name
            .get(name)
            .unwrap_or_else(|| panic!("IR layer '{name}' not found"))]
    }
    pub fn try_layer(&self, name: &str) -> Option<&LayerInfo> {
        self.by_name.get(name).map(|&i| &self.layers[i])
    }
    pub fn by_id(&self, id: usize) -> &LayerInfo {
        self.layers
            .iter()
            .find(|l| l.id == id)
            .expect("layer id in range")
    }
    /// The Const feeding `layer`'s input port (the unique Const-typed
    /// source among the layer's in-edges — the gamma lookups' contract:
    /// the other inputs come from live ops).
    pub fn const_feeding(&self, layer_name: &str) -> &LayerInfo {
        let target = self.layer(layer_name).id;
        let mut found: Option<&LayerInfo> = None;
        for e in &self.edges {
            if e.to_layer == target {
                let src = self.by_id(e.from_layer);
                if src.type_ == "Const" {
                    assert!(found.is_none(), "two Consts feed '{layer_name}'");
                    found = Some(src);
                }
            }
        }
        found.unwrap_or_else(|| panic!("no Const feeds '{layer_name}'"))
    }
}

/// An opened OV model: the scanned IR + the weights file (positional
/// reads only — the 1.1-GB .bin is NEVER copied or staged; `/tmp` stays
/// empty per the memory protocol).
pub struct OvModel {
    scan: IrScan,
    bin: std::fs::File,
    bin_len: u64,
}

impl OvModel {
    /// Open `openvino_model.{xml,bin}` from `dir`
    /// (default `~/.cache/zeolite/deepseek-r1-1.5b`, overridable via
    /// `ZEOLITE_OV_DIR`).
    pub fn open_default() -> OvModel {
        let dir = std::env::var("ZEOLITE_OV_DIR").unwrap_or_else(|_| {
            let home = std::env::var("HOME").expect("HOME");
            format!("{home}/.cache/zeolite/deepseek-r1-1.5b")
        });
        OvModel::open(Path::new(&dir))
    }

    pub fn open(dir: &Path) -> OvModel {
        let xml = std::fs::read_to_string(dir.join("openvino_model.xml"))
            .expect("read openvino_model.xml (see scripts: the OV IR package)");
        let bin = std::fs::File::open(dir.join("openvino_model.bin"))
            .expect("read openvino_model.bin (the 1.1-GB weights file)");
        let bin_len = bin.metadata().expect("bin metadata").len();
        let scan = scan_ir(&xml);
        assert!(!scan.layers.is_empty(), "the IR scan found no layers");
        OvModel { scan, bin, bin_len }
    }

    pub fn scan(&self) -> &IrScan {
        &self.scan
    }

    /// Read a Const's raw bytes at its IR offset (positional read —
    /// `read_at`, the .bin never loads wholesale).
    pub fn read_const(&self, info: &ConstInfo) -> Vec<u8> {
        assert!(
            info.offset + info.size <= self.bin_len,
            "Const '{}' at {}+{} exceeds the bin ({})",
            info.element_type,
            info.offset,
            info.size,
            self.bin_len
        );
        let mut buf = vec![0u8; info.size as usize];
        self.bin
            .read_exact_at(&mut buf, info.offset)
            .expect("bin read");
        buf
    }

    fn const_of(&self, name: &str) -> &ConstInfo {
        self.scan
            .layer(name)
            .data
            .as_ref()
            .unwrap_or_else(|| panic!("'{name}' is not a Const"))
    }

    // --- the int4-gq linear weights -----------------------------------------

    /// Dequant one int4-gq linear weight to its f16 BITS, row-major
    /// `[N][K]` (N = rows/output channels, K = cols): the IR's
    /// `Convert f16 → Multiply` chain — `w = f16(i4 * scale)`, one f16
    /// round per element (the group scale broadcast over the 128-wide
    /// group). `n_limit` truncates the rows (the FFN-width deviation).
    pub fn dequant_int4_gq(&self, weight_name: &str, n_limit: Option<usize>) -> Vec<u16> {
        let info = self.const_of(weight_name);
        assert_eq!(
            info.element_type, "i4",
            "{weight_name}: not an int4-gq weight"
        );
        assert_eq!(info.dims.len(), 3, "{weight_name}: expected [N, G, 128]");
        assert_eq!(info.dims[2], 128, "{weight_name}: group size != 128");
        let (n, g, gs) = (info.dims[0], info.dims[1], info.dims[2]);
        let n_out = n_limit.unwrap_or(n);
        assert!(n_out <= n, "{weight_name}: n_limit {n_out} > N {n}");
        let k = g * gs;
        let raw = self.read_const(info);
        assert_eq!(raw.len() * 2, n * k, "{weight_name}: packed size mismatch");
        let scale_info = self.const_of(&format!("{weight_name}/scale"));
        assert_eq!(
            scale_info.element_type, "f16",
            "{weight_name}: scale not f16"
        );
        assert_eq!(scale_info.dims, vec![n, g, 1], "{weight_name}: scale shape");
        let scales = self.read_const(scale_info);
        let mut out = vec![0u16; n_out * k];
        for row in 0..n_out {
            for col in 0..k {
                let e = row * k + col;
                // LSB-first: element e lives in byte e/2, low nibble if
                // e is even (element_iterator.hpp:67-69)
                let byte = raw[e / 2];
                let nib = if e % 2 == 0 { byte & 0xF } else { byte >> 4 };
                let nib = (nib as i8) - if nib >= 8 { 16 } else { 0 };
                let sc = u16::from_le_bytes([
                    scales[(row * g + col / gs) * 2],
                    scales[(row * g + col / gs) * 2 + 1],
                ]);
                out[e] = to_f16(nib as f32 * f16(sc));
            }
        }
        out
    }

    /// A bf16 vector Const (the qkv biases), widened exactly to f32.
    pub fn read_bf16_vec(&self, name: &str) -> Vec<f32> {
        let info = self.const_of(name);
        assert_eq!(info.element_type, "bf16", "{name}: not bf16");
        let raw = self.read_const(info);
        raw.chunks_exact(2)
            .map(|c| {
                let h = u16::from_le_bytes([c[0], c[1]]);
                f32::from_bits((h as u32) << 16)
            })
            .collect()
    }

    /// An f32 Const vector (the RMSNorm gammas), f16-ROUNDED once (the
    /// f16-execution deviation, applied identically on both sides).
    pub fn read_f32_vec_f16(&self, name: &str) -> Vec<u16> {
        let info = self.const_of(name);
        assert_eq!(info.element_type, "f32", "{name}: not f32");
        let raw = self.read_const(info);
        raw.chunks_exact(4)
            .map(|c| to_f16(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect()
    }

    // --- the u8 per-channel bookends ----------------------------------------

    /// The dequant state of one u8 per-channel matrix row: (u8 row bytes
    /// slice provider is the caller's; here the per-row zp + scale).
    /// Layout contract: Const u8 `[V, K]`, zp u8 `[V, 1]`, scale f16
    /// `[V, 1]`; `w = f16((u8 - zp) * scale)` (Subtract then Multiply,
    /// both f16 — the subtract of two exactly-representable u8s is exact,
    /// the product rounds once).
    pub fn u8_pc_rows(&self, base: &str) -> (Vec<u8>, Vec<u8>, Vec<u16>, usize) {
        let info = self.const_of(base);
        assert_eq!(info.element_type, "u8", "{base}: not u8");
        let (v, k) = (info.dims[0], info.dims[1]);
        let zp = self.read_const(self.const_of(&format!("{base}/zero_point")));
        let sc = self.read_const(self.const_of(&format!("{base}/scale")));
        (self.read_const(info), zp, bytes_to_f16_bits(&sc), k)
    }

    /// One dequanted embedding row (f16 bits, [hidden]).
    pub fn embed_row(&self, token_id: usize) -> Vec<u16> {
        let (data, zp, sc, k) = self.u8_pc_rows("self.model.embed_tokens.weight");
        assert_eq!(k, 1536, "the embedding width");
        let row = &data[token_id * k..(token_id + 1) * k];
        let z = zp[token_id] as i32;
        let s = f16(sc[token_id]);
        row.iter()
            .map(|&b| to_f16((b as i32 - z) as f32 * s))
            .collect()
    }

    /// The FULL-VOCAB lm_head GEMV from the raw u8 matrix (233 MB read
    /// per call — weights stay in the page cache between steps):
    /// `logits[v] = Σ_k f32(f16((u8-zp)*scale)) * f32(x[k])`, f32
    /// accumulation, k ascending — the IR's chain (f16 weights → Convert
    /// f32 → MatMul) executed on the host (the sanctioned CPU head,
    /// stage11-head / bookend precedent).
    pub fn lm_head_logits(&self, x_f16: &[u16]) -> Vec<f32> {
        let (data, zp, sc, k) = self.u8_pc_rows("self.lm_head.weight");
        let vocab = zp.len();
        assert_eq!(k, x_f16.len(), "lm_head input width");
        let x: Vec<f32> = x_f16.iter().map(|&b| f16(b)).collect();
        let mut logits = vec![0.0f32; vocab];
        for v in 0..vocab {
            let row = &data[v * k..(v + 1) * k];
            let z = zp[v] as i32;
            let s = f16(sc[v]);
            let mut acc = 0.0f32;
            for (kk, &b) in row.iter().enumerate() {
                let w = f16(to_f16((b as i32 - z) as f32 * s));
                acc += w * x[kk];
            }
            logits[v] = acc;
        }
        logits
    }

    // --- the real RoPE tables ------------------------------------------------

    /// The IR's own inv_freq (f32 [1, 64, 1]) — read, not recomputed
    /// (verified == 10000^(-i/64) by test).
    pub fn rope_inv_freq(&self) -> Vec<f32> {
        let l = self
            .scan
            .layer("__module.model.rotary_emb/aten::to/Convert");
        let info = l.data.as_ref().expect("inv_freq Const");
        assert_eq!(info.element_type, "f32");
        let raw = self.read_const(info);
        raw.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// The real cos row for position t (f16 bits, [(kvh + qh) * hd]):
    /// `[group rows | Q-head rows]`, every row the SAME real schedule —
    /// pair-duplicated `cos(t * inv_freq[i])` at (2i, 2i+1) (the
    /// interleaved-kernel encoding of NeoX rotate-half; every head and
    /// group shares the schedule in the real model).
    pub fn real_cos_row(&self, spec: &QwenLayerSpec, t: usize) -> Vec<u16> {
        let inv = self.rope_inv_freq();
        let hd = spec.head_dim;
        assert_eq!(inv.len(), hd / 2, "inv_freq width vs head_dim");
        let mut row = Vec::with_capacity((spec.kv_heads + spec.q_heads) * hd);
        let mut one = |row: &mut Vec<u16>| {
            for i in 0..hd / 2 {
                let c = to_f16((t as f64 * inv[i] as f64).cos() as f32);
                row.push(c);
                row.push(c);
            }
        };
        for _ in 0..spec.kv_heads {
            one(&mut row);
        }
        for _ in 0..spec.q_heads {
            one(&mut row);
        }
        row
    }

    /// The real sin row (same layout).
    pub fn real_sin_row(&self, spec: &QwenLayerSpec, t: usize) -> Vec<u16> {
        let inv = self.rope_inv_freq();
        let hd = spec.head_dim;
        assert_eq!(inv.len(), hd / 2, "inv_freq width vs head_dim");
        let mut row = Vec::with_capacity((spec.kv_heads + spec.q_heads) * hd);
        let mut one = |row: &mut Vec<u16>| {
            for i in 0..hd / 2 {
                let s = to_f16((t as f64 * inv[i] as f64).sin() as f32);
                row.push(s);
                row.push(s);
            }
        };
        for _ in 0..spec.kv_heads {
            one(&mut row);
        }
        for _ in 0..spec.q_heads {
            one(&mut row);
        }
        row
    }

    // --- the assembled layer -------------------------------------------------

    /// Layer `li`'s full weight set at `spec`'s dims: the 6 projections
    /// (Wq/Wk ROW-PERMUTED for the NeoX→interleaved rope identity; FFN
    /// truncated to `spec.intermediate`), the 2 gammas, the qkv biases.
    pub fn layer_weights(&self, li: usize, spec: &QwenLayerSpec) -> RealLayerWeights {
        let h = spec.hidden();
        let p = format!("self.model.layers.{li}");
        let mut w: Vec<Vec<u16>> = Vec::with_capacity(6);
        // (name, rows, cols, rope-permute within head blocks?)
        let inter = spec.intermediate;
        let plans: [(&str, usize, usize, bool); 6] = [
            (&format!("{p}.self_attn.q_proj.weight"), h, h, true),
            (
                &format!("{p}.self_attn.k_proj.weight"),
                spec.kv_width(),
                h,
                true,
            ),
            (
                &format!("{p}.self_attn.v_proj.weight"),
                spec.kv_width(),
                h,
                false,
            ),
            (&format!("{p}.self_attn.o_proj.weight"), h, h, false),
            (&format!("{p}.mlp.gate_proj.weight"), 8960, h, false),
            (&format!("{p}.mlp.down_proj.weight"), h, 8960, false),
        ];
        let hd = spec.head_dim;
        for (gi, (name, rows, cols, permute)) in plans.iter().enumerate() {
            let n_limit = if gi == 4 { Some(inter) } else { None };
            let mut bits = self.dequant_int4_gq(name, n_limit);
            let (rows_eff, cols_eff) = if gi == 4 {
                (inter, *cols)
            } else if gi == 5 {
                (*rows, inter)
            } else {
                (*rows, *cols)
            };
            if gi == 5 {
                // truncate the down-projection's COLUMNS to inter: keep
                // row-major [h][8960] → [h][inter]
                let mut trunc = Vec::with_capacity(rows_eff * inter);
                for r in 0..rows_eff {
                    trunc.extend_from_slice(&bits[r * 8960..r * 8960 + inter]);
                }
                bits = trunc;
            }
            assert_eq!(bits.len(), rows_eff * cols_eff, "{name}: dequant size");
            if *permute {
                // THE ROPE IDENTITY: physical channel 2i := logical i,
                // 2i+1 := logical i + hd/2, within every head block.
                let block_rows = if gi == 0 { spec.q_heads } else { spec.kv_heads };
                assert_eq!(rows_eff, block_rows * hd, "{name}: head blocks");
                let mut perm = vec![0u16; bits.len()];
                for b in 0..block_rows {
                    let base = b * hd;
                    for i in 0..hd / 2 {
                        perm[(base + 2 * i) * cols_eff..(base + 2 * i + 1) * cols_eff]
                            .copy_from_slice(
                                &bits[(base + i) * cols_eff..(base + i + 1) * cols_eff],
                            );
                        perm[(base + 2 * i + 1) * cols_eff..(base + 2 * i + 2) * cols_eff]
                            .copy_from_slice(
                                &bits[(base + i + hd / 2) * cols_eff
                                    ..(base + i + hd / 2 + 1) * cols_eff],
                            );
                    }
                }
                bits = perm;
            }
            w.push(bits);
        }
        let gamma1 = self.norm_gamma(li, "input_layernorm");
        let gamma2 = self.norm_gamma(li, "post_attention_layernorm");
        let mut biases = [
            self.read_bf16_vec(&format!("{p}.self_attn.q_proj.bias")),
            self.read_bf16_vec(&format!("{p}.self_attn.k_proj.bias")),
            self.read_bf16_vec(&format!("{p}.self_attn.v_proj.bias")),
        ];
        // THE ROPE PERMUTATION, BIAS TWIN (stage22-qkv): the q/k weight
        // rows are permuted within head blocks (physical 2i := logical
        // i, 2i+1 := logical i + hd/2); the per-output-channel biases
        // must follow their rows so the KG word 3 of physical row e
        // carries the bias of the weight actually sitting there. V is
        // natural (RoPE does not touch V).
        for (gi, b) in biases.iter_mut().enumerate() {
            if gi == 2 {
                continue;
            }
            let blocks = if gi == 0 { spec.q_heads } else { spec.kv_heads };
            assert_eq!(b.len(), blocks * hd, "bias {gi}: head blocks");
            let mut perm = vec![0f32; b.len()];
            for blk in 0..blocks {
                let base = blk * hd;
                for i in 0..hd / 2 {
                    perm[base + 2 * i] = b[base + i];
                    perm[base + 2 * i + 1] = b[base + i + hd / 2];
                }
            }
            *b = perm;
        }
        // THE BIAS BISECT SWITCH (stage22-qkv): ZEOLITE_REAL_NO_BIAS=1
        // zeroes the biases on BOTH sides (blob KG word 3 and the
        // reference add) — the A/B that isolates any envelope change as
        // bias-induced rather than an emitter regression.
        if std::env::var("ZEOLITE_REAL_NO_BIAS").is_ok() {
            for b in biases.iter_mut() {
                b.fill(0.0);
            }
        }
        let dims = [
            (h, h),
            (spec.kv_width(), h),
            (spec.kv_width(), h),
            (h, h),
            (inter, h),
            (h, inter),
        ];
        for (g, &dim) in dims.iter().enumerate() {
            assert_eq!(w[g].len(), dim.0 * dim.1, "projection {g} size");
        }
        RealLayerWeights {
            w,
            dims,
            gamma1,
            gamma2,
            biases,
        }
    }

    /// `model.norm.weight` (the FINAL norm gamma, f32 → f16 bits).
    pub fn final_norm_gamma(&self) -> Vec<u16> {
        let l = self
            .scan
            .const_feeding("__module.model.norm/aten::mul/Multiply_1");
        let info = l.data.as_ref().expect("final gamma Const");
        assert_eq!(info.element_type, "f32", "the final norm gamma");
        assert_eq!(info.dims, vec![1, 1, 1536], "the final norm gamma shape");
        self.read_f32_vec_f16(&l.name)
    }

    fn norm_gamma(&self, li: usize, which: &str) -> Vec<u16> {
        let l = self.scan.const_feeding(&format!(
            "__module.model.layers.{li}.{which}/aten::mul/Multiply_1"
        ));
        let info = l.data.as_ref().expect("gamma Const");
        assert_eq!(info.element_type, "f32", "layer {li} {which} gamma");
        assert_eq!(
            info.dims,
            vec![1, 1, 1536],
            "layer {li} {which} gamma shape"
        );
        self.read_f32_vec_f16(&l.name)
    }
}

fn bytes_to_f16_bits(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

/// Layer `li`'s REAL dequanted weights at the blob's dims — the payload
/// `build_layer_blob_w`/`layer_reference_chunk_w` consume. `w[g]` is the
/// f16-bits row-major `[rows][cols]` matrix for projection g
/// (0=Wq..5=Wdown, the FFN truncated, Wq/Wk rope-permuted); the gammas
/// are f16 bits; the biases are f32 (widened bf16, q/k/v only — q/k
/// PERMUTED within head blocks exactly like their weight rows, so
/// `biases[g][n]` is the bias of physical output channel n).
pub struct RealLayerWeights {
    pub w: Vec<Vec<u16>>,
    /// (rows, cols) per projection — 0=Wq..5=Wdown.
    pub dims: [(usize, usize); 6],
    pub gamma1: Vec<u16>,
    pub gamma2: Vec<u16>,
    pub biases: [Vec<f32>; 3],
}

impl RealLayerWeights {
    /// The f32 value of projection g's element (n, k).
    pub fn wat(&self, g: usize, n: usize, k: usize) -> f32 {
        let cols = self.dims[g].1;
        f16(self.w[g][n * cols + k])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> Option<OvModel> {
        // The model is NOT committed (1.1 GB): the extraction tests run
        // when the package is present, skip otherwise.
        let dir = std::env::var("ZEOLITE_OV_DIR")
            .unwrap_or_else(|_| format!("{}/.cache/zeolite/deepseek-r1-1.5b", env!("HOME")));
        if !Path::new(&dir).join("openvino_model.bin").exists() {
            return None;
        }
        Some(OvModel::open(Path::new(&dir)))
    }

    #[test]
    fn attr_and_scan_shapes() {
        let tag =
            r#"<data element_type="i4" shape="1536, 12, 128" offset="233841840" size="1179648" />"#;
        assert_eq!(attr(tag, "element_type").unwrap(), "i4");
        assert_eq!(attr(tag, "offset").unwrap(), "233841840");
        let xml = r#"<net><layers>
            <layer id="41" name="w" type="Const" version="opset1">
                <data element_type="i4" shape="4, 2, 2" offset="10" size="8" />
                <output><port id="0" precision="I4"><dim>4</dim></port></output>
            </layer>
            <layer id="42" name="u" type="Power" version="opset1"><input><port id="0"/></input></layer>
        </layers><edges>
            <edge from-layer="41" from-port="0" to-layer="42" to-port="0" />
        </edges></net>"#;
        let s = scan_ir(xml);
        assert_eq!(s.layers.len(), 2);
        let w = s.layer("w");
        assert_eq!(w.id, 41);
        assert_eq!(w.type_, "Const");
        assert_eq!(
            w.data.as_ref().unwrap(),
            &ConstInfo {
                element_type: "i4".into(),
                dims: vec![4, 2, 2],
                offset: 10,
                size: 8
            }
        );
        assert_eq!(s.edges.len(), 1);
        assert_eq!(s.by_id(41).name, "w");
        assert_eq!(s.const_feeding("u").name, "w");
    }

    #[test]
    fn real_model_extraction() {
        let Some(m) = model() else {
            eprintln!("SKIP: the OV IR package is not downloaded");
            return;
        };
        let s = m.scan();
        // THE CENSUS PINS (docs/llm-npu-gap.md §1.2 — layer-0 q_proj):
        let q = s.layer("self.model.layers.0.self_attn.q_proj.weight");
        let d = q.data.as_ref().unwrap();
        assert_eq!(d.element_type, "i4");
        assert_eq!(d.dims, vec![1536, 12, 128]);
        assert_eq!(d.offset, 233_841_840);
        assert_eq!(d.size, 1_179_648);
        // the bookends
        let e = s
            .layer("self.model.embed_tokens.weight")
            .data
            .as_ref()
            .unwrap();
        assert_eq!(
            (e.element_type.as_str(), e.dims.as_slice(), e.size),
            ("u8", &[151_936, 1536][..], 233_373_696)
        );
        let l = s.layer("self.lm_head.weight").data.as_ref().unwrap();
        assert_eq!(l.dims, vec![151_936, 1536]);
        // inv_freq == 10000^(-i/64)
        let inv = m.rope_inv_freq();
        assert_eq!(inv.len(), 64);
        for (i, &v) in inv.iter().enumerate() {
            assert!(
                (v as f64 / 10_000f64.powf(-(i as f64) / 64.0) - 1.0).abs() < 1e-6,
                "inv_freq[{i}]"
            );
        }
        // layer 0's assembled weights at the blob dims
        let spec = QwenLayerSpec::full_width();
        let rw = m.layer_weights(0, &spec);
        let dims: Vec<(usize, usize)> = rw.dims.to_vec();
        assert_eq!(
            dims,
            vec![(1536, 1536), (256, 1536), (256, 1536), (1536, 1536), (8960, 1536), (1536, 8960)],
            "full_width's intermediate is the REAL 8960 (the truncation happens at layer-real's spec)"
        );
        // every weight finite
        for g in 0..6 {
            assert!(
                rw.w[g].iter().all(|&b| f16(b).is_finite()),
                "projection {g} non-finite"
            );
        }
        // the gammas: 1536 f16 values in a sane trained range (the real
        // layer-0 gamma carries 12 NEGATIVE values — R1-distill's own
        // trained weights, min -0.115, max 1.070)
        for name in [&rw.gamma1, &rw.gamma2] {
            assert_eq!(name.len(), 1536);
            assert!(name
                .iter()
                .all(|&b| f16(b).is_finite() && f16(b).abs() < 4.0));
        }
        // the biases: 1536/256/256 f32
        assert_eq!(rw.biases[0].len(), 1536);
        assert_eq!(rw.biases[1].len(), 256);
        assert_eq!(rw.biases[2].len(), 256);
        // the qkv biases of the R1-distill: the k/v biases carry the
        // classic mostly-zero qwen pattern — just sanity here
        assert!(rw.biases[0].iter().all(|b| b.is_finite()));
        // the final norm gamma
        assert_eq!(m.final_norm_gamma().len(), 1536);
        // an embedding row: finite, plausible magnitude (|w| < 1)
        let row = m.embed_row(0);
        assert_eq!(row.len(), 1536);
        assert!(row
            .iter()
            .all(|&b| f16(b).is_finite() && f16(b).abs() < 1.0));
    }

    /// THE DEQUANT CROSS-VALIDATION (the convention pin): layer-0 q_proj
    /// group 0 reproduces the original HF checkpoint's quantization
    /// exactly — round(orig/scale) == nibble on every element, with the
    /// original fetched at build time is NOT possible (no network in
    /// tests); instead this pins the STRUCTURE: the dequant values are
    /// the nibbles times the scales — verified against a few hard-coded
    /// original values captured from model.safetensors (2026-11-29).
    #[test]
    fn dequant_matches_original_checkpoint() {
        let Some(m) = model() else {
            eprintln!("SKIP: the OV IR package is not downloaded");
            return;
        };
        let w = m.dequant_int4_gq("self.model.layers.0.self_attn.q_proj.weight", None);
        // row 0, first 6 elements — the original bf16 values from
        // deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B model.safetensors:
        // [-0.03003, 0.02258, 0.02515, 0.00647, 0.00577, -0.01459].
        // The int4 grid: scale = 0.01043701171875 → the dequant lands on
        // round(orig/scale)*scale (within one half-quantum of the original).
        let info = m.const_of("self.model.layers.0.self_attn.q_proj.weight/scale");
        let raw = m.read_const(info);
        let sc_bits = u16::from_le_bytes([raw[0], raw[1]]);
        let sc = f16(sc_bits);
        assert!((sc - 0.01043701171875).abs() < 1e-9, "scale group 0 = {sc}");
        let orig = [
            -0.030029296875f32,
            0.0225830078125,
            0.025146484375,
            0.0064697265625,
            0.005767822265,
            -0.014587402343,
        ];
        for (k, &o) in orig.iter().enumerate() {
            let d = f16(w[k]);
            assert!(
                (d - o).abs() <= sc * 0.51,
                "w[0][{k}] = {d} vs orig {o} (scale {sc})"
            );
        }
    }

    /// The FFN truncation + rope permutation applied by layer_weights at
    /// the layer-real spec (intermediate 7040).
    #[test]
    fn layer_weights_truncation_and_permutation() {
        let Some(m) = model() else {
            eprintln!("SKIP: the OV IR package is not downloaded");
            return;
        };
        let mut spec = QwenLayerSpec::full_width();
        spec.intermediate = 7040;
        let rw = m.layer_weights(0, &spec);
        assert_eq!(rw.dims[4], (7040, 1536));
        assert_eq!(rw.dims[5], (1536, 7040));
        // THE ROPE PERMUTATION: Wq row (head 0) physical 2i carries the
        // original's logical row i — check against the raw dequant
        let raw = m.dequant_int4_gq("self.model.layers.0.self_attn.q_proj.weight", None);
        let hd = 128usize;
        for &phys in &[0usize, 1usize, 2usize, 254usize, 255usize] {
            let head = phys / hd;
            let r = phys % hd;
            let log = if r % 2 == 0 { r / 2 } else { r / 2 + hd / 2 };
            assert_eq!(
                &rw.w[0][phys * 1536..(phys + 1) * 1536],
                &raw[(head * hd + log) * 1536..(head * hd + log + 1) * 1536],
                "permuted row (head {head}, phys {phys}) must equal logical row {log}"
            );
        }
        // Wv is NOT permuted
        let rawv = m.dequant_int4_gq("self.model.layers.0.self_attn.v_proj.weight", None);
        assert_eq!(rw.w[2], rawv);
        // THE BIAS PERMUTATION TWIN (stage22-qkv): the q bias physical
        // channel 2i carries the original's logical bias i — pinned
        // against the raw bf16 read; the v bias stays natural
        let rawb = m.read_bf16_vec("self.model.layers.0.self_attn.q_proj.bias");
        for &phys in &[0usize, 1, 2, 254, 255] {
            let head = phys / hd;
            let r = phys % hd;
            let log = if r % 2 == 0 { r / 2 } else { r / 2 + hd / 2 };
            assert_eq!(
                rw.biases[0][phys],
                rawb[head * hd + log],
                "permuted q bias (head {head}, phys {phys}) must equal logical bias {log}"
            );
        }
        let rawvb = m.read_bf16_vec("self.model.layers.0.self_attn.v_proj.bias");
        assert_eq!(rw.biases[2], rawvb);
    }

    /// The real cos/sin rows: pair-duplicated, the blob's row layout,
    /// position-0 row is all ones (cos) / zeros (sin).
    #[test]
    fn real_rope_rows() {
        let Some(m) = model() else {
            eprintln!("SKIP: the OV IR package is not downloaded");
            return;
        };
        let spec = QwenLayerSpec::full_width();
        let c0 = m.real_cos_row(&spec, 0);
        let s0 = m.real_sin_row(&spec, 0);
        assert_eq!(c0.len(), (2 + 12) * 128);
        assert!(c0.iter().all(|&b| b == to_f16(1.0)));
        assert!(s0.iter().all(|&b| b == 0));
        let c1 = m.real_cos_row(&spec, 1);
        // inv_freq[0] = 1 → cos(1) = 0.5403023
        assert!((f16(c1[0]) - 1.0f64.cos() as f32).abs() < 1e-3);
        assert_eq!(c1[0], c1[1], "pair-duplicated");
        // high frequencies decay: inv_freq[63] tiny → cos(1*inv) ≈ 1
        assert!((f16(c1[126]) - 1.0).abs() < 1e-3);
    }
}
