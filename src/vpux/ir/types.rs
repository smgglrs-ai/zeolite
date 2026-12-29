//! The vpux type system core: Dim / Shape / DimsOrder / Strides / NDType.
//!
//! Translated 1:1 from npu_compiler `src/vpux_compiler/src/core/attributes/`
//! (dim.cpp, shape.cpp, dims_order.cpp, strides.cpp) + the NDTypeInterface
//! contract (include/vpux/compiler/dialect/core/interfaces/type_interfaces.hpp).
//! Citations on each item.

use std::fmt;

/// vpux::Bit — a size/stride in bits (TypeTraits::Byte-like class in
/// include/vpux/utils/core/mem_size.hpp; strides are Bit-typed in the C++).
pub type Bit = i64;

/// vpux::Byte — byte-typed size. Kept as plain u64; the C++ wraps it in a
/// strong type with `.count()`; Rust call sites use the raw integer.
pub type Byte = u64;

/// mlir::ShapedType::kDynamic — the negative sentinel for a dynamic dim.
pub const DYNAMIC_DIM: i64 = -1;

/// core/attributes/dim.hpp — checked dimension index for logical (Shape)
/// indexing. C++ is a strong wrapper over int64 with checked construction
/// (details::throwNegativeDim / throwDimOutOfRange against MAX_NUM_DIMS).
pub const MAX_NUM_DIMS: usize = 6;

pub fn throw_negative_dim(class_name: &str, ind: i64) -> String {
    // dim.cpp:14-16
    format!("Got negative index {} for {}", ind, class_name)
}

/// dim.hpp: Dim — logical-dim index (position in the logical shape).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct Dim(pub i64);

impl Dim {
    pub fn new(ind: i64) -> Result<Dim, String> {
        // dim.hpp Dim::Dim — checked against negative and MAX_NUM_DIMS
        if ind < 0 {
            return Err(throw_negative_dim("Dim", ind));
        }
        if ind as u64 >= MAX_NUM_DIMS as u64 {
            // dim.cpp:18-20 throwDimOutOfRange
            return Err(format!(
                "Dim index {} exceeds maximal supported value {}",
                ind, MAX_NUM_DIMS
            ));
        }
        Ok(Dim(ind))
    }

    /// Unchecked construction used by the C++ in tablegen-generated code
    /// paths (Dim(curDigit - 1), dims_order.cpp:251).
    pub fn unchecked(ind: i64) -> Dim {
        Dim(ind)
    }

    pub fn ind(&self) -> i64 {
        self.0
    }
}

impl fmt::Display for Dim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Dim({})", self.0)
    }
}

/// dim.hpp: MemDim — memory-dim index (position in the major-to-minor
/// memory-ordered shape).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct MemDim(pub i64);

impl MemDim {
    pub fn ind(&self) -> i64 {
        self.0
    }
}

impl fmt::Display for MemDim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MemDim({})", self.0)
    }
}

/// shape.cpp:35-38 details::isDynamicDimValues — any negative value.
pub fn is_dynamic_dim_values(shape: &[i64]) -> bool {
    shape.iter().any(|&v| v < 0)
}

/// shape.cpp:41-48 details::calcTotalShapeSize — product with overflow checks.
pub fn calc_total_shape_size(shape: &[i64]) -> Result<i64, String> {
    let mut acc: i64 = 1;
    for &d in shape {
        if d < 0 {
            return Err("Can't compute total shape size on dynamic shape".into());
        }
        let mult = acc
            .checked_mul(d)
            .ok_or("integer overflow in element count computation")?;
        if mult < 0 {
            return Err("integer overflow in element count computation".into());
        }
        acc = mult;
    }
    Ok(acc)
}

/// shape.hpp: Shape — an owned (or borrowed, here a slice wrapper) logical
/// shape. `isStatic`/`isDynamic` over the raw values; indexed by Dim.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Shape(pub Vec<i64>);

impl Shape {
    pub fn new(vals: Vec<i64>) -> Shape {
        Shape(vals)
    }

    /// shape.hpp Shape::size
    pub fn size(&self) -> usize {
        self.0.len()
    }

    pub fn rank(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// shape.hpp Shape::isStatic — no dynamic dims.
    pub fn is_static(&self) -> bool {
        !is_dynamic_dim_values(&self.0)
    }

    /// shape.hpp Shape::isDynamic
    pub fn is_dynamic(&self) -> bool {
        is_dynamic_dim_values(&self.0)
    }

    /// shape.hpp Shape::totalSize (details::calcTotalShapeSize).
    pub fn total_size(&self) -> Result<i64, String> {
        calc_total_shape_size(&self.0)
    }

    /// shape.hpp Shape::operator[](Dim)
    pub fn get(&self, d: Dim) -> i64 {
        self.0[d.0 as usize]
    }

    pub fn set(&mut self, d: Dim, val: i64) {
        self.0[d.0 as usize] = val;
    }

    /// shape.hpp Shape::raw
    pub fn raw(&self) -> &[i64] {
        &self.0
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[")?;
        for (i, v) in self.0.iter().enumerate() {
            if i != 0 {
                write!(f, ", ")?;
            }
            write!(f, "{}", v)?;
        }
        write!(f, "]")
    }
}

/// shape.hpp: MemShape — shape in memory (major-to-minor) order, indexed by
/// MemDim. Same container as Shape in the C++ (SmallVector<int64_t>); the
/// distinction is which index space addresses it.
pub type MemShape = Vec<i64>;

/// shape.cpp:140-161 getMemIndexND — decompose a linear memory index.
pub fn get_mem_index_nd(mem_index_1d: i64, mem_shape: &MemShape) -> Result<MemShape, String> {
    // shape.cpp:142
    let mut mem_index_nd = vec![0i64; mem_shape.len()];
    let mut temp_index_1d = mem_index_1d;

    // shape.cpp:146-155 — memShape stores shape in major to minor
    for ind in (0..mem_shape.len()).rev() {
        let md_size = mem_shape[ind];
        mem_index_nd[ind] = temp_index_1d % md_size;
        temp_index_1d = (temp_index_1d - mem_index_nd[ind]) / md_size;
        if temp_index_1d < 0 {
            return Err(format!(
                "Memory index 1D '{}' is not compatible with memory shape",
                mem_index_1d
            ));
        }
    }

    if temp_index_1d != 0 {
        // shape.cpp:157-158
        return Err(format!(
            "Memory index 1D '{}' is not compatible with memory shape",
            mem_index_1d
        ));
    }

    Ok(mem_index_nd)
}

/// shape.cpp:163-185 getMemIndex1D — linearize a memory index.
pub fn get_mem_index_1d(mem_index_nd: &MemShape, mem_shape: &MemShape) -> Result<i64, String> {
    if mem_index_nd.len() != mem_shape.len() {
        return Err("Memory index ND is not compatible with memory shape".into());
    }

    let mut mem_index_1d: i64 = 0;
    let mut temp_size: i64 = 1;

    for ind in (0..mem_shape.len()).rev() {
        let md_size = mem_shape[ind];
        let md_ind = mem_index_nd[ind];
        if md_ind >= md_size {
            return Err("Memory index ND is not compatible with memory shape".into());
        }
        mem_index_1d += md_ind * temp_size;
        temp_size *= md_size;
    }

    Ok(mem_index_1d)
}

/// dims_order.cpp: DimsOrder — the layout descriptor. Packed 4-bits-per-dim
/// code, digit N at nibble position (numDims-1-N)... concretely: the code's
/// LOW nibble is the LAST (most minor) dimension digit; `_invertedCode`'s
/// low nibble is the FIRST (most major) digit. See the constructor at
/// dims_order.cpp:376-394.
pub const BITS_PER_DIM: usize = 4;
pub const MAX_DIM_IND: i64 = 0xF; // dims_order.hpp MAX_DIM_IND
const INDEX_MASK: u64 = 0xF; // dims_order.cpp:79

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct DimsOrder {
    code: u64,
    inverted_code: u64,
    num_dims: usize,
}

impl DimsOrder {
    // dims_order.cpp:29-75 — the canonical layouts.
    pub const C: DimsOrder = DimsOrder::from_code_const(0x1);
    pub const NC: DimsOrder = DimsOrder::from_code_const(0x12);
    pub const CN: DimsOrder = DimsOrder::from_code_const(0x21);
    pub const CHW: DimsOrder = DimsOrder::from_code_const(0x123);
    pub const HWC: DimsOrder = DimsOrder::from_code_const(0x231);
    pub const HCW: DimsOrder = DimsOrder::from_code_const(0x213);
    pub const WHC: DimsOrder = DimsOrder::from_code_const(0x321);
    pub const CWH: DimsOrder = DimsOrder::from_code_const(0x132);
    pub const NCHW: DimsOrder = DimsOrder::from_code_const(0x1234);
    pub const NHWC: DimsOrder = DimsOrder::from_code_const(0x1342);
    pub const NHCW: DimsOrder = DimsOrder::from_code_const(0x1324);
    pub const NWHC: DimsOrder = DimsOrder::from_code_const(0x1432);
    pub const NWCH: DimsOrder = DimsOrder::from_code_const(0x1423);
    pub const NCWH: DimsOrder = DimsOrder::from_code_const(0x1243);
    pub const WCHN: DimsOrder = DimsOrder::from_code_const(0x4231);
    pub const WHNC: DimsOrder = DimsOrder::from_code_const(0x4312);
    pub const HWCN: DimsOrder = DimsOrder::from_code_const(0x3421);
    pub const HCNW: DimsOrder = DimsOrder::from_code_const(0x3214);
    pub const HNWC: DimsOrder = DimsOrder::from_code_const(0x3142);
    pub const CWNH: DimsOrder = DimsOrder::from_code_const(0x2413);
    pub const CNHW: DimsOrder = DimsOrder::from_code_const(0x2134);
    pub const CNWH: DimsOrder = DimsOrder::from_code_const(0x2143);
    pub const CHWN: DimsOrder = DimsOrder::from_code_const(0x2341);
    pub const HCWN: DimsOrder = DimsOrder::from_code_const(0x3241);
    pub const NCDHW: DimsOrder = DimsOrder::from_code_const(0x12345);
    pub const NDHWC: DimsOrder = DimsOrder::from_code_const(0x13452);
    pub const GNCHW: DimsOrder = DimsOrder::from_code_const(0x12345);
    pub const GNHWC: DimsOrder = DimsOrder::from_code_const(0x12453);
    pub const GHNWC: DimsOrder = DimsOrder::from_code_const(0x14253);
    pub const OIYX: DimsOrder = DimsOrder::from_code_const(0x1234);
    pub const OYXI: DimsOrder = DimsOrder::from_code_const(0x1342);
    pub const YXOI: DimsOrder = DimsOrder::from_code_const(0x3412);
    pub const GOIYX: DimsOrder = DimsOrder::from_code_const(0x12345);
    pub const GOYXI: DimsOrder = DimsOrder::from_code_const(0x12453);
    pub const IOYX: DimsOrder = DimsOrder::from_code_const(0x2134);
    pub const OYIX: DimsOrder = DimsOrder::from_code_const(0x1324);
    pub const OGIYX: DimsOrder = DimsOrder::from_code_const(0x21345);
    pub const GIOYX: DimsOrder = DimsOrder::from_code_const(0x13245);
    pub const GOIZYX: DimsOrder = DimsOrder::from_code_const(0x123456);
    pub const GIOZYX: DimsOrder = DimsOrder::from_code_const(0x132456);

    /// Compute the derived fields at const time is not possible for loops in
    /// const fn on stable for this shape — instead the constructor logic is
    /// `from_code`; the const items above precompute via a const fn mirroring
    /// dims_order.cpp:376-394.
    const fn from_code_const(code: u64) -> DimsOrder {
        let mut inverted: u64 = 0;
        let mut num_dims: usize = 0;
        let mut c = code;
        // MAX_NUM_DIMS iterations, unrolled via while (const fn compatible)
        let mut i = 0;
        while i < MAX_NUM_DIMS {
            let digit = c & INDEX_MASK;
            if digit == 0 {
                break;
            }
            inverted <<= BITS_PER_DIM;
            inverted |= digit;
            num_dims += 1;
            c >>= BITS_PER_DIM;
            i += 1;
        }
        DimsOrder {
            code,
            inverted_code: inverted,
            num_dims,
        }
    }

    /// dims_order.cpp:83-124 validateCode — no duplicated dim, contiguous
    /// prefix of dims in [0, numDims), no digits past numDims.
    fn validate_code(code: u64) -> Result<(), String> {
        let mut dim_used = [false; MAX_NUM_DIMS];
        let mut num_dims: usize = 0;
        let mut code_copy = code;

        for _ in 0..MAX_NUM_DIMS {
            let mut dim_ind = (code_copy & INDEX_MASK) as usize;
            if dim_ind == 0 {
                break;
            }
            dim_ind -= 1;
            num_dims += 1;
            if dim_used[dim_ind] {
                // dims_order.cpp:99
                return Err(format!(
                    "Dimension {} was used twice in DimsOrder code {}",
                    dim_ind, code
                ));
            }
            dim_used[dim_ind] = true;
            code_copy >>= BITS_PER_DIM;
        }

        // dims_order.cpp:106-113 — the used dims must be a prefix [0, numDims)
        for dim_ind in 0..MAX_NUM_DIMS {
            if !dim_used[dim_ind] {
                break;
            }
            if dim_ind >= num_dims {
                return Err(format!(
                    "Dimension {} in DimsOrder code {} is out of range [0, {})",
                    dim_ind, code, num_dims
                ));
            }
        }

        // dims_order.cpp:118-123 — no digits past the order length
        let mut code_copy = code >> (BITS_PER_DIM * num_dims);
        for _ in num_dims..MAX_NUM_DIMS {
            if (code_copy & INDEX_MASK) != 0 {
                return Err(format!("DimsOrder code {} is not contiguous", code));
            }
            code_copy >>= BITS_PER_DIM;
        }
        Ok(())
    }

    /// dims_order.cpp:126-130 fromCode
    pub fn from_code(code: u64) -> Result<DimsOrder, String> {
        Self::validate_code(code)?;
        Ok(DimsOrder::from_code_const(code))
    }

    /// dims_order.cpp:139-156 fromNumDims — identity order of the given rank.
    pub fn from_num_dims(num_dims: usize) -> DimsOrder {
        // validateNumDims:132-137
        assert!(num_dims <= MAX_NUM_DIMS);
        let mut code: u64 = 0;
        for i in 0..num_dims {
            let dim_digit = (num_dims - i) as u64;
            code |= dim_digit << (BITS_PER_DIM * i);
        }
        DimsOrder::from_code_const(code)
    }

    /// dims_order.cpp:199-201 fromPermutation — perm in major-to-min order.
    pub fn from_permutation(perm: &[Dim]) -> Result<DimsOrder, String> {
        Self::validate_permutation(perm)?;
        Ok(DimsOrder::from_code_const(Self::get_code_from_permutation(
            perm,
        )))
    }

    /// dims_order.cpp:158-180 validatePermutation
    fn validate_permutation(perm: &[Dim]) -> Result<(), String> {
        let mut dim_used = [false; MAX_NUM_DIMS];
        for d in perm {
            if d.0 > MAX_DIM_IND {
                return Err(format!(
                    "Dim {} is too large to be used in DimsOrder permutation",
                    d
                ));
            }
            // the used-dim table is MAX_NUM_DIMS wide — a deeper
            // permutation (a rank->8 affine_map alias) declines here
            // instead of indexing past the table
            if d.0 as usize >= MAX_NUM_DIMS {
                return Err(format!("Dim {} is out of DimsOrder permutation range", d));
            }
            if d.0 as usize >= perm.len() {
                return Err(format!("Dim {} is out of DimsOrder permutation range", d));
            }
            if dim_used[d.0 as usize] {
                return Err(format!("Dim {} was used twice in DimsOrder permutation", d));
            }
            dim_used[d.0 as usize] = true;
        }
        Ok(())
    }

    /// dims_order.cpp:182-197
    fn get_code_from_permutation(perm: &[Dim]) -> u64 {
        let mut code: u64 = 0;
        for d in perm {
            let dim_digit = (d.0 + 1) as u64;
            code <<= BITS_PER_DIM;
            code |= dim_digit;
        }
        code
    }

    pub fn num_dims(&self) -> usize {
        self.num_dims
    }

    pub fn code(&self) -> u64 {
        self.code
    }

    /// dims_order.hpp:114-116 — the permutation code in minor-to-major
    /// nibble order (the sw_params::MemRefData dimsOrder field's own
    /// form, sw_kernel_rewriter.cpp:106-108).
    pub fn inverted_code(&self) -> u64 {
        self.inverted_code
    }

    /// dims_order.cpp:207-224 hasDim
    pub fn has_dim(&self, d: Dim) -> bool {
        let dim_digit = (d.0 + 1) as u64;
        let mut code = self.code;
        for _ in 0..MAX_NUM_DIMS {
            let cur = code & INDEX_MASK;
            if cur == 0 {
                break;
            }
            if cur == dim_digit {
                return true;
            }
            code >>= BITS_PER_DIM;
        }
        false
    }

    /// dims_order.cpp:226-242 dimPos — position of Dim in major-to-min order.
    pub fn dim_pos(&self, d: Dim) -> Result<usize, String> {
        let dim_digit = (d.0 + 1) as u64;
        let mut code = self.inverted_code;
        for i in 0..MAX_NUM_DIMS {
            let cur = code & INDEX_MASK;
            if cur == 0 {
                break;
            }
            if cur == dim_digit {
                return Ok(i);
            }
            code >>= BITS_PER_DIM;
        }
        Err(format!("Dim {} is not available in layout {}", d, self))
    }

    /// dims_order.cpp:244-252 dimAt
    pub fn dim_at(&self, pos: usize) -> Result<Dim, String> {
        let code = self.inverted_code >> (pos * BITS_PER_DIM);
        let cur = code & INDEX_MASK;
        if cur == 0 {
            return Err(format!(
                "DimsOrder {} doesn't have Dim at pos {}",
                self, pos
            ));
        }
        Ok(Dim::unchecked(cur as i64 - 1))
    }

    /// dims_order.cpp:254-256
    pub fn to_mem_dim(&self, d: Dim) -> Result<MemDim, String> {
        Ok(MemDim(self.dim_pos(d)? as i64))
    }

    /// dims_order.cpp:258-260
    pub fn to_dim(&self, d: MemDim) -> Result<Dim, String> {
        self.dim_at(d.0 as usize)
    }

    /// dims_order.cpp:262-264 — permutation in major-to-min order, eagerly
    /// built in the constructor (dims_order.cpp:388-393).
    pub fn to_permutation(&self) -> Vec<Dim> {
        let mut perm = Vec::with_capacity(self.num_dims);
        let mut inv = self.inverted_code;
        for _ in 0..self.num_dims {
            perm.push(Dim::unchecked(((inv & INDEX_MASK) - 1) as i64));
            inv >>= BITS_PER_DIM;
        }
        perm
    }

    /// dims_order.cpp:266-268
    pub fn is_identity(&self) -> bool {
        *self == DimsOrder::from_num_dims(self.num_dims)
    }

    /// dims_order.hpp toMemoryOrder — reorder a logical shape into memory
    /// (major-to-min) order.
    pub fn to_memory_order(&self, shape: &Shape) -> MemShape {
        let perm = self.to_permutation();
        perm.iter().map(|&d| shape.get(d)).collect()
    }

    /// dims_order.hpp toLogicalOrder — inverse of toMemoryOrder.
    pub fn to_logical_order(&self, mem_shape: &MemShape) -> Shape {
        let mut shape = vec![0i64; self.num_dims];
        for (pos, &d) in self.to_permutation().iter().enumerate() {
            shape[d.0 as usize] = mem_shape[pos];
        }
        Shape(shape)
    }

    /// dims_order.cpp:324-366 getCanonicalName
    pub fn canonical_name(&self) -> &'static str {
        // Order of comparisons mirrors the reference.
        if *self == DimsOrder::default() {
            "SCALAR"
        } else if *self == Self::C {
            "C"
        } else if *self == Self::NC {
            "NC"
        } else if *self == Self::CN {
            "CN"
        } else if *self == Self::CHW {
            "CHW"
        } else if *self == Self::HWC {
            "HWC"
        } else if *self == Self::HCW {
            "HCW"
        } else if *self == Self::NCHW {
            "NCHW"
        } else if *self == Self::NHWC {
            "NHWC"
        } else if *self == Self::NHCW {
            "NHCW"
        } else if *self == Self::NWHC {
            "NWHC"
        } else if *self == Self::NWCH {
            "NWCH"
        } else if *self == Self::NCWH {
            "NCWH"
        } else if *self == Self::NCDHW {
            "NCDHW"
        } else if *self == Self::NDHWC {
            "NDHWC"
        } else if *self == Self::GNHWC {
            "GNHWC"
        } else if *self == Self::YXOI {
            "YXOI"
        } else if *self == Self::GOIYX {
            "GOIYX"
        } else if *self == Self::GOYXI {
            "GOYXI"
        } else {
            ""
        }
    }
}

impl fmt::Display for DimsOrder {
    /// dims_order.cpp:368-374 printFormat
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = self.canonical_name();
        if !name.is_empty() {
            write!(f, "{}", name)
        } else {
            let perm = self.to_permutation();
            write!(f, "[")?;
            for (i, d) in perm.iter().enumerate() {
                if i != 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{}", d.0)?;
            }
            write!(f, "]")
        }
    }
}

/// dims_order.cpp:396-405 getHighestNonTrivialDim
pub fn get_highest_non_trivial_dim(shape: &Shape, order: &DimsOrder) -> Option<Dim> {
    for idx in 0..order.num_dims() {
        let cur_dim = order.dim_at(idx).ok()?;
        if shape.get(cur_dim) != 1 {
            return Some(cur_dim);
        }
    }
    None
}

/// dims_order.cpp:407-416 getInnermostNonTrivialDim
pub fn get_innermost_non_trivial_dim(shape: &Shape, order: &DimsOrder) -> Option<Dim> {
    for idx in (0..order.num_dims()).rev() {
        let cur_dim = order.dim_at(idx).ok()?;
        if shape.get(cur_dim) != 1 {
            return Some(cur_dim);
        }
    }
    None
}

/// dims_order.cpp:418-427 getInnermostDynamicDim
pub fn get_innermost_dynamic_dim(shape: &Shape, order: &DimsOrder) -> Option<Dim> {
    for idx in (0..order.num_dims()).rev() {
        let cur_dim = order.dim_at(idx).ok()?;
        if shape.get(cur_dim) == DYNAMIC_DIM {
            return Some(cur_dim);
        }
    }
    None
}

/// strides.hpp / strides.cpp:22-26 — dynamic-stride detection (Bit-typed,
/// negative count = dynamic).
pub fn is_dynamic_strides(strides: &[Bit]) -> bool {
    strides.iter().any(|&v| v < 0)
}

/// strides.hpp: Strides — logical-order strides in bits.
pub type Strides = Vec<Bit>;

/// strides.hpp: MemStrides — memory-order strides in bits.
pub type MemStrides = Vec<Bit>;

/// VPU::MemoryKind — the memory-space enum
/// (tblgen/vpux/compiler/dialect/VPU/types.td def VPU_MemoryKind).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
// the .td spellings (CMX_NN...) kept verbatim
#[allow(non_camel_case_types)]
pub enum MemoryKind {
    DDR,
    CMX_NN,
    CMX_NN_ACT,
    Unified,
}

impl MemoryKind {
    /// stringifyEnum(MemoryKind) — the symbol form used in module attributes
    /// (allocation_info.cpp:28, 248).
    pub fn stringify(&self) -> &'static str {
        match self {
            MemoryKind::DDR => "DDR",
            MemoryKind::CMX_NN => "CMX_NN",
            MemoryKind::CMX_NN_ACT => "CMX_NN_ACT",
            MemoryKind::Unified => "Unified",
        }
    }
}

/// The element-type universe the corpus uses (ov element::Type names, mapped
/// through IE.cpp's import; bit widths from ov). Only the kinds the corpus +
/// cost models touch — the full set lands with the IE dialect wave.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ElemType {
    F16,
    F32,
    BF16,
    F64,
    I1,
    I4,
    U4,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
}

impl ElemType {
    /// ov element type bit width.
    pub fn bit_width(&self) -> u32 {
        match self {
            ElemType::F16 => 16,
            ElemType::F32 => 32,
            ElemType::BF16 => 16,
            ElemType::F64 => 64,
            ElemType::I1 => 1,
            ElemType::I4 | ElemType::U4 => 4,
            ElemType::I8 | ElemType::U8 => 8,
            ElemType::I16 | ElemType::U16 => 16,
            ElemType::I32 | ElemType::U32 => 32,
            ElemType::I64 | ElemType::U64 => 64,
        }
    }

    pub fn is_float(&self) -> bool {
        matches!(
            self,
            ElemType::F16 | ElemType::F32 | ElemType::BF16 | ElemType::F64
        )
    }

    /// The integer element classes (the storage side of the folded
    /// int->float const casts).
    pub fn is_integer(&self) -> bool {
        matches!(
            self,
            ElemType::I4
                | ElemType::U4
                | ElemType::I8
                | ElemType::U8
                | ElemType::I16
                | ElemType::U16
                | ElemType::I32
                | ElemType::U32
                | ElemType::I64
                | ElemType::U64
        )
    }

    /// mlir IntegerType signedness for the integer classes: this
    /// substrate's iN spellings are the ov signed classes, uN the
    /// unsigned ones (never signless — the DynamicDequantize verifier
    /// rejects signless input/zp).
    pub fn is_signed_int(&self) -> bool {
        matches!(
            self,
            ElemType::I4 | ElemType::I8 | ElemType::I16 | ElemType::I32 | ElemType::I64
        )
    }

    /// getStorageRange(intType, isSigned) (utils/quantization.cpp:963-984
    /// — the width-keyed min/max table): the nominal representable
    /// range of the integer class.
    pub fn int_storage_range(&self) -> Result<(i64, i64), String> {
        let signed = self.is_signed_int();
        match self.bit_width() {
            64 => {
                if signed {
                    Ok((i64::MIN, i64::MAX))
                } else {
                    Err("u64 storage range overflows i64".into())
                }
            }
            w if self.is_integer() => {
                if signed {
                    Ok((-(1i64 << (w - 1)), (1i64 << (w - 1)) - 1))
                } else {
                    Ok((0, (1i64 << w) - 1))
                }
            }
            _ => Err(format!("{} has no integer storage range", self.name())),
        }
    }

    /// The ov/print spelling (used by the frontend and dumps).
    pub fn name(&self) -> &'static str {
        match self {
            ElemType::F16 => "f16",
            ElemType::F32 => "f32",
            ElemType::BF16 => "bf16",
            ElemType::F64 => "f64",
            ElemType::I1 => "boolean",
            ElemType::I4 => "i4",
            ElemType::U4 => "u4",
            ElemType::I8 => "i8",
            ElemType::I16 => "i16",
            ElemType::I32 => "i32",
            ElemType::I64 => "i64",
            ElemType::U8 => "u8",
            ElemType::U16 => "u16",
            ElemType::U32 => "u32",
            ElemType::U64 => "u64",
        }
    }

    /// The inverse of `name` (the attr round-trip for the storage-elem
    /// model). The mlir quant storage spellings are accepted as aliases
    /// ('si8'/'ui8'/'ui4' — the quant dialect's own 'i'|'u'|'si'|'ui'
    /// NumBits forms).
    pub fn from_name(s: &str) -> Option<ElemType> {
        Some(match s {
            "f16" => ElemType::F16,
            "f32" => ElemType::F32,
            "bf16" => ElemType::BF16,
            "f64" => ElemType::F64,
            "boolean" => ElemType::I1,
            "i4" | "si4" => ElemType::I4,
            "u4" | "ui4" => ElemType::U4,
            "i8" | "si8" => ElemType::I8,
            "i16" | "si16" => ElemType::I16,
            "i32" | "si32" => ElemType::I32,
            "i64" | "si64" => ElemType::I64,
            "u8" | "ui8" => ElemType::U8,
            "u16" | "ui16" => ElemType::U16,
            "u32" | "ui32" => ElemType::U32,
            "u64" | "ui64" => ElemType::U64,
            _ => return None,
        })
    }
}

// ---------------------------------------------------------------------------
// The quantized element-type substrate — mlir::quant (QuantTypes.h) +
// the vpux quantile-types library (core/types/quantile_types).
//
// SUBSTRATE DECISION (recorded): mlir models a quantized element type AS
// the tensor's element type (NDTypeInterface::getElementType returns the
// mlir::quant::QuantizedType). This substrate keeps `elem_type` as the
// STORAGE element class (i4/u8/... — the width/sign the allocators and
// byte windows read, QuantizedType::getStorageTypeIntegralWidth's role)
// and carries the quantization as an optional decorator `quant` on the
// NdType. `elem_type` + `quant.is_some()` together ARE the reference's
// getElementType(); a type with quant=None is the reference's plain
// (non-quantized) element type. Ops that clone `.ty` propagate the
// decoration (the reference's type-preserving casts); ops that build a
// fresh NdType drop it (the reference's elem-changing Converts).
// ---------------------------------------------------------------------------

/// mlir::quant::QuantizationFlags (QuantTypes.h:43-50) — the only flag
/// defined: whether the storage type is a signed quantity.
pub const QUANT_FLAG_SIGNED: u32 = 1;

/// mlir::quant::QuantileType (QuantTypes.h:558-660): a quantile-based
/// floating point encoding — discrete storage values are totally defined
/// by the entries of a quantile lookup table (`getQuantiles`), stored in
/// a `quantile_type`-typed element (f16/f32/...). Used by weight
/// compression schemes like NF4 and the ui4 palletization LUT
/// (core/types/quantile_types/types.hpp — the vpux NF4 helper wraps this
/// with the 16-entry spec table).
///
/// `!quant.quantile<ui4:f16, {-1.0,-0.696,0.0,0.079,1.0}, <-8,7>>`
#[derive(Clone, PartialEq, Debug)]
pub struct QuantileType {
    /// getStorageType — the raw storage class ('ui4': width + sign).
    pub storage: ElemType,
    /// getQuantileType — the LUT entries' own element type.
    pub quantile: ElemType,
    /// getQuantiles — the LUT.
    pub quantiles: Vec<f64>,
    /// getStorageMin — the explicit storage minimum, if set.
    pub storage_min: Option<i64>,
    /// getStorageMax — the explicit storage maximum, if set.
    pub storage_max: Option<i64>,
}

impl QuantileType {
    /// QuantTypes.h shouldDefaultToSigned — the vpux quantile storage is
    /// read as signed when its storage class is (types.cpp).
    pub fn should_default_to_signed(&self) -> bool {
        matches!(
            self.storage,
            ElemType::I4 | ElemType::I8 | ElemType::I16 | ElemType::I32 | ElemType::I64
        )
    }

    /// The mlir pretty spelling inside a quant type:
    /// `quantile<ui4:f16, {...}>` (the storage-only form drops the tail).
    pub fn to_quant_storage_string(&self) -> String {
        if self.quantiles.is_empty() {
            return format!("quantile<{}>", self.storage.name());
        }
        let luts: Vec<String> = self.quantiles.iter().map(|q| format!("{q}")).collect();
        format!(
            "quantile<{}:{}, {{{}}}>",
            self.storage.name(),
            self.quantile.name(),
            luts.join(",")
        )
    }
}

/// The storage side of a mlir::quant::QuantizedType: either a plain
/// signed/unsigned integer element or a quantile LUT type
/// (QuantTypes.h StorageType grammar: 'i'|'u' NumBits | 'quantile').
#[derive(Clone, PartialEq, Debug)]
pub enum QuantStorage {
    Elem(ElemType),
    Quantile(QuantileType),
}

impl QuantStorage {
    pub fn bit_width(&self) -> u32 {
        match self {
            QuantStorage::Elem(e) => e.bit_width(),
            QuantStorage::Quantile(q) => q.storage.bit_width(),
        }
    }

    pub fn to_string_form(&self) -> String {
        match self {
            QuantStorage::Elem(e) => e.name().to_string(),
            QuantStorage::Quantile(q) => q.to_quant_storage_string(),
        }
    }
}

/// mlir::quant::QuantizedType — the base contract shared by the uniform
/// family (QuantTypes.h:58-180): the real_value = scale *
/// (quantized_value - zero_point) mapping, the storage/expressed type
/// pair, and the storage range. Two forms on this substrate:
/// `UniformQuantizedType` (per-tensor) and `UniformQuantizedPerAxisType`
/// (per-axis, with the quantizedDimension).
#[derive(Clone, PartialEq, Debug)]
pub enum QuantizedType {
    /// mlir::quant::UniformQuantizedType (QuantTypes.h:246-311):
    /// `!quant.uniform<i8:f32, 1.0:3>`
    Uniform {
        /// getFlags (QuantizationFlags::Signed).
        flags: u32,
        /// getStorageType.
        storage: QuantStorage,
        /// getExpressedType.
        expressed: ElemType,
        /// getScale.
        scale: f64,
        /// getZeroPoint.
        zero_point: i64,
        /// getStorageTypeMin.
        storage_min: i64,
        /// getStorageTypeMax.
        storage_max: i64,
    },
    /// mlir::quant::UniformQuantizedPerAxisType (QuantTypes.h:342-406):
    /// `!quant.uniform<u8:f16:2, {0.001:1, 0.002:2}>`
    UniformPerAxis {
        flags: u32,
        storage: QuantStorage,
        expressed: ElemType,
        /// getScales — the i-th scale belongs to the i-th slice of
        /// quantized_dim.
        scales: Vec<f64>,
        /// getZeroPoints.
        zero_points: Vec<i64>,
        /// getQuantizedDimension.
        quantized_dim: i32,
        storage_min: i64,
        storage_max: i64,
    },
    /// mlir::quant::QuantileType STANDALONE (QuantTypes.h:558-660 — the
    /// type IS a QuantizedType subclass, no uniform wrapper): the
    /// NF4-LUT element type outside a !quant.uniform wrapper,
    /// `!quant.quantile<ui4:f16, {…}>`. Distinct from the
    /// uniform-WRAPPED quantile storage (Uniform/UniformPerAxis with
    /// QuantStorage::Quantile) — mlir treats the two spellings as
    /// different types and so does the alias-equality printer.
    Quantile {
        qt: QuantileType,
        /// getStorageType — the plain storage integer (ui4), kept
        /// materialized so storage() can borrow it
        storage: QuantStorage,
    },
}

impl QuantizedType {
    /// QuantizedType::getFlags.
    pub fn flags(&self) -> u32 {
        match self {
            QuantizedType::Uniform { flags, .. } | QuantizedType::UniformPerAxis { flags, .. } => {
                *flags
            }
            // QuantileType::getFlags — shouldDefaultToSigned's carrier
            QuantizedType::Quantile { qt, .. } if qt.should_default_to_signed() => {
                QUANT_FLAG_SIGNED
            }
            QuantizedType::Quantile { .. } => 0,
        }
    }

    /// QuantizedType::isSigned — (flags & Signed) == Signed.
    pub fn is_signed(&self) -> bool {
        (self.flags() & QUANT_FLAG_SIGNED) == QUANT_FLAG_SIGNED
    }

    /// QuantizedType::getStorageType (the storage side, both forms).
    pub fn storage(&self) -> &QuantStorage {
        match self {
            QuantizedType::Uniform { storage, .. }
            | QuantizedType::UniformPerAxis { storage, .. } => storage,
            QuantizedType::Quantile { storage, .. } => storage,
        }
    }

    /// QuantizedType::getExpressedType.
    pub fn expressed(&self) -> ElemType {
        match self {
            QuantizedType::Uniform { expressed, .. }
            | QuantizedType::UniformPerAxis { expressed, .. } => *expressed,
            // the LUT entries' own element type (getQuantileType)
            QuantizedType::Quantile { qt, .. } => qt.quantile,
        }
    }

    /// QuantizedType::getStorageTypeMin.
    pub fn storage_min(&self) -> i64 {
        match self {
            QuantizedType::Uniform { storage_min, .. }
            | QuantizedType::UniformPerAxis { storage_min, .. } => *storage_min,
            QuantizedType::Quantile { qt, .. } => qt.storage_min.unwrap_or(0),
        }
    }

    /// QuantizedType::getStorageTypeMax.
    pub fn storage_max(&self) -> i64 {
        match self {
            QuantizedType::Uniform { storage_max, .. }
            | QuantizedType::UniformPerAxis { storage_max, .. } => *storage_max,
            QuantizedType::Quantile { qt, .. } => qt.storage_max.unwrap_or(0),
        }
    }

    /// QuantizedType::getStorageTypeIntegralWidth.
    pub fn storage_integral_width(&self) -> u32 {
        self.storage().bit_width()
    }

    /// UniformQuantizedType::isFixedPoint — signed storage, zero zp.
    pub fn is_fixed_point(&self) -> bool {
        match self {
            QuantizedType::Uniform { zero_point, .. } => self.is_signed() && *zero_point == 0,
            // QuantTypes.h:396-401 — per-axis: signed and NO zero point 0.
            QuantizedType::UniformPerAxis { zero_points, .. } => {
                self.is_signed() && !zero_points.iter().any(|&zp| zp == 0)
            }
            QuantizedType::Quantile { .. } => false,
        }
    }

    /// The mlir pretty spelling (the lit parser/printer round-trip and
    /// the dstElemType attr form). Storage bounds print only when set
    /// explicitly (hasStorageTypeBounds); per-axis zps print only when
    /// some zp != 0 (the reference's own fixtures omit all-zero lists).
    pub fn to_mlir_string(&self) -> String {
        // the standalone quantile spelling (QuantTypes.h:558-660 — no
        // uniform wrapper; the LUT prints comma-separated, no spaces)
        if let QuantizedType::Quantile { qt, .. } = self {
            let luts: Vec<String> = qt.quantiles.iter().map(|q| format!("{q}")).collect();
            return format!(
                "!quant.quantile<{}:{}, {{{}}}>",
                qt.storage.name(),
                qt.quantile.name(),
                luts.join(",")
            );
        }
        let mut storage = self.storage().to_string_form();
        if self.has_storage_bounds() {
            storage = format!("{}<{}:{}>", storage, self.storage_min(), self.storage_max());
        }
        match self {
            // (the standalone quantile early-returned above)
            QuantizedType::Quantile { .. } => unreachable!(),
            QuantizedType::Uniform {
                expressed,
                scale,
                zero_point,
                ..
            } => {
                if *zero_point == 0 {
                    format!("!quant.uniform<{storage}:{}, {scale}>", expressed.name())
                } else {
                    format!(
                        "!quant.uniform<{storage}:{}, {scale}:{zero_point}>",
                        expressed.name()
                    )
                }
            }
            QuantizedType::UniformPerAxis {
                expressed,
                scales,
                zero_points,
                quantized_dim,
                ..
            } => {
                let params: Vec<String> = if zero_points.iter().any(|&zp| zp != 0) {
                    scales
                        .iter()
                        .zip(zero_points.iter())
                        .map(|(s, z)| format!("{s}:{z}"))
                        .collect()
                } else {
                    scales.iter().map(|s| format!("{s}")).collect()
                };
                format!(
                    "!quant.uniform<{storage}:{}:{quantized_dim}, {{{}}}>",
                    expressed.name(),
                    params.join(", ")
                )
            }
        }
    }

    /// QuantizedType::hasStorageTypeBounds — explicit min/max different
    /// from the minimum/maximum representable values. On this substrate
    /// the representable range of the plain storage class is what
    /// getStorageParams computes; a bound pair differing from it is
    /// explicit. (Kept conservative: any i64 bounds outside the nominal
    /// power-of-two range print.)
    pub fn has_storage_bounds(&self) -> bool {
        let w = self.storage_integral_width();
        if w >= 64 {
            return false;
        }
        let (nominal_min, nominal_max) = if self.is_signed() {
            (-(1i64 << (w - 1)), (1i64 << (w - 1)) - 1)
        } else {
            (0, (1i64 << w) - 1)
        };
        self.storage_min() != nominal_min || self.storage_max() != nominal_max
    }

    /// Verify construction invariants (QuantTypes.h verifyInvariants —
    /// the checks this substrate can express): scales/zeroPoints same
    /// length, positive scale, storage width.
    pub fn verify(&self) -> Result<(), String> {
        let w = self.storage_integral_width();
        if w == 0 || w > 64 {
            return Err(format!("QuantizedType storage width {w} out of range"));
        }
        if self.storage_min() > self.storage_max() {
            return Err(format!(
                "QuantizedType storage range [{}, {}] is empty",
                self.storage_min(),
                self.storage_max()
            ));
        }
        // QuantTypes.cpp:323-330 — the scale range is the expressed
        // type's [most-negative-largest, largest] (getMinScale =
        // APFloat::getLargest(negative=true)): NEGATIVE AND ZERO SCALES
        // ARE LEGAL (the reference's own exit types carry negative
        // per-axis GPTQ scales, dump-pinned; SplitFakeQuant's
        // zero-scale-for-dead-channels keeps 0.0)
        let (min_scale, max_scale) = match self.expressed() {
            ElemType::F16 => (-65504.0, 65504.0),
            ElemType::F32 => (-f32::MAX as f64, f32::MAX as f64),
            _ => (-f64::MAX, f64::MAX),
        };
        let check_scale = |s: &f64| -> Result<(), String> {
            if *s < min_scale || *s > max_scale || s.is_nan() {
                return Err(format!(
                    "QuantizedType scale {s} out of expressed type range [{min_scale}, {max_scale}]"
                ));
            }
            Ok(())
        };
        match self {
            QuantizedType::Quantile { .. } => {}
            QuantizedType::Uniform { scale, .. } => {
                check_scale(scale)?;
            }
            QuantizedType::UniformPerAxis {
                scales,
                zero_points,
                quantized_dim,
                ..
            } => {
                if scales.len() != zero_points.len() {
                    return Err(format!(
                        "per-axis scales ({}) and zero points ({}) length mismatch",
                        scales.len(),
                        zero_points.len()
                    ));
                }
                if scales.is_empty() {
                    return Err("per-axis quantization with no scales".into());
                }
                if *quantized_dim < 0 {
                    return Err(format!("negative quantized dimension {quantized_dim}"));
                }
                for s in scales {
                    check_scale(s)?;
                }
            }
        }
        Ok(())
    }
}

impl fmt::Display for QuantizedType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_mlir_string())
    }
}

/// Parse the mlir quant type spelling (the lit fixtures' element types +
/// the `dstElemType` attr round-trip). Grammar (QuantTypes.h synopses):
///
///   quant-type  ::= '!quant.uniform' '<' storage (bounds)? ':'
///                   expressed (':' dim)? (',' params)? '>'
///   storage     ::= 'i'N | 'u'N | 'si'N | 'ui'N | 'quantile<'...'>'
///   bounds      ::= '<' int ':' int '>'
///   params      ::= double (':' int)? | '{' (double (':' int)?)+ '}'
///
/// The expressed type may be omitted entirely (the quant.any-omitted
/// form the palletization LUT uses: `!quant.uniform<quantile<ui4>>`).
pub fn parse_quantized_type(text: &str) -> Result<QuantizedType, String> {
    let s = text.trim();
    // the STANDALONE quantile element type (QuantTypes.h:558-660): the
    // NF4-LUT type OUTSIDE a !quant.uniform wrapper — its own
    // QuantizedType subclass (`!quant.quantile<ui4:f16, {…}>`)
    if let Some(qbody) = s
        .strip_prefix("!quant.quantile<")
        .and_then(|r| r.strip_suffix('>'))
    {
        let storage = parse_quant_storage(&format!("quantile<{qbody}>"))?;
        let QuantStorage::Quantile(qt) = storage else {
            return Err(format!("not a quantile type: {text}"));
        };
        let qt_storage = qt.storage;
        return Ok(QuantizedType::Quantile {
            qt,
            storage: QuantStorage::Elem(qt_storage),
        });
    }
    let body = s
        .strip_prefix("!quant.uniform<")
        .and_then(|r| r.strip_suffix('>'))
        .ok_or_else(|| format!("not a !quant.uniform type: {text}"))?;

    // the storage's standalone spelling carries the dialect prefix
    // ('!quant.quantile<...>' inside !quant.uniform) — normalize once
    // so the byte offsets the storage parser returns stay aligned
    let body = body.strip_prefix("!quant.").unwrap_or(body);
    // split storage [: expressed [: dim]] [, params] at top level
    let (head, params) = match find_top_level_comma(body) {
        Some(pos) => (&body[..pos], Some(body[pos + 1..].trim())),
        None => (body, None),
    };

    // storage [+ optional explicit bounds]; `consumed` is the byte length
    // of the storage form (bounds included) at the head of `head`
    let (storage_str, bounds, consumed) = parse_storage_with_bounds(head)?;
    let rest = &head[consumed..];

    let storage = parse_quant_storage(storage_str.trim())?;

    // expressed type (optional), then the per-axis quantized dim
    let mut parts = rest.split(':').filter(|p| !p.trim().is_empty());

    let expressed_str = parts.next();
    let dim_str = parts.next();

    // the quantile storage carries its own ':'s — reparse: for the
    // quantile form the expressed type is the segment AFTER the closing
    // '>' of the quantile type
    let (expressed, quantized_dim): (ElemType, Option<i32>) = match storage {
        QuantStorage::Quantile(_) => {
            // head = "quantile<...>" [: expressed [: dim]]
            let after = head
                .split_once('>')
                .map(|(_, r)| r)
                .unwrap_or("")
                .trim()
                .trim_start_matches(':')
                .trim();
            let mut segs = after.split(':').filter(|p| !p.trim().is_empty());
            let e = segs.next().map(|p| parse_elem_or_err(p.trim()));
            let d = segs.next().and_then(|p| p.trim().parse::<i32>().ok());
            (e.transpose()?.unwrap_or(ElemType::F32), d)
        }
        QuantStorage::Elem(_) => (
            expressed_str
                .map(|p| parse_elem_or_err(p.trim()))
                .transpose()?
                .unwrap_or(ElemType::F32),
            dim_str.and_then(|p| p.trim().parse::<i32>().ok()),
        ),
    };

    let (nominal_min, nominal_max) = storage_nominal_range(&storage)?;
    let (storage_min, storage_max) = bounds.unwrap_or((nominal_min, nominal_max));

    let parsed: QuantizedType = match (params, quantized_dim) {
        (None, _) | (Some(""), _) => {
            // no params: the identity single-scale form is NOT valid mlir
            // for uniform (params are mandatory) — but the palletization
            // `!quant.uniform<quantile<ui4>>` form carries none; model it
            // as the per-tensor identity with the storage's own range.
            QuantizedType::Uniform {
                flags: if storage_is_signed(&storage) {
                    QUANT_FLAG_SIGNED
                } else {
                    0
                },
                storage,
                expressed,
                scale: 1.0,
                zero_point: 0,
                storage_min,
                storage_max,
            }
        }
        (Some(p), None) => {
            // per-tensor: "1.0" or "1.0:3"
            let p = p.trim();
            let (scale, zp) = parse_scale_zp(p)?;
            QuantizedType::Uniform {
                flags: if storage_is_signed(&storage) {
                    QUANT_FLAG_SIGNED
                } else {
                    0
                },
                storage,
                expressed,
                scale,
                zero_point: zp,
                storage_min,
                storage_max,
            }
        }
        (Some(p), Some(dim)) => {
            // per-axis: "{0.001:1, 0.002}" (zp per pair, default 0)
            let p = p.trim();
            let list = p
                .strip_prefix('{')
                .and_then(|r| r.strip_suffix('}'))
                .ok_or_else(|| format!("per-axis params must be a list: {p}"))?;
            let mut scales = Vec::new();
            let mut zps = Vec::new();
            for pair in split_top_level_commas(list) {
                let (s, z) = parse_scale_zp(pair.trim())?;
                scales.push(s);
                zps.push(z);
            }
            QuantizedType::UniformPerAxis {
                flags: if storage_is_signed(&storage) {
                    QUANT_FLAG_SIGNED
                } else {
                    0
                },
                storage,
                expressed,
                scales,
                zero_points: zps,
                quantized_dim: dim,
                storage_min,
                storage_max,
            }
        }
    };
    parsed.verify()?;
    Ok(parsed)
}

fn parse_elem_or_err(s: &str) -> Result<ElemType, String> {
    ElemType::from_name(s).ok_or_else(|| format!("quant expressed type: {s}"))
}

fn parse_scale_zp(s: &str) -> Result<(f64, i64), String> {
    match s.split_once(':') {
        Some((sc, z)) => Ok((
            sc.trim()
                .parse::<f64>()
                .map_err(|e| format!("scale {sc}: {e}"))?,
            z.trim()
                .parse::<i64>()
                .map_err(|e| format!("zero point {z}: {e}"))?,
        )),
        None => Ok((s.parse::<f64>().map_err(|e| format!("scale {s}: {e}"))?, 0)),
    }
}

/// The storage head + optional explicit `<min:max>` bounds that follow
/// it (QuantTypes.h storageType grammar). Returns (storage text, bounds,
/// bytes consumed from the head).
fn parse_storage_with_bounds(head: &str) -> Result<(&str, Option<(i64, i64)>, usize), String> {
    if head.starts_with("quantile<") {
        // find the matching '>' of the quantile type
        let close = find_matching_angle(head, "quantile<".len() - 1)
            .ok_or_else(|| format!("unbalanced quantile storage: {head}"))?;
        let rest = &head[close + 1..];
        if let Some(bpos) = rest.find('<') {
            let after = &rest[bpos + 1..];
            let gt = after.find('>').ok_or("storage bounds")?;
            let b = &after[..gt];
            let (mn, mx) = b.split_once(':').ok_or("storage bounds")?;
            let bounds = (
                mn.trim()
                    .parse::<i64>()
                    .map_err(|e| format!("bound {mn}: {e}"))?,
                mx.trim()
                    .parse::<i64>()
                    .map_err(|e| format!("bound {mx}: {e}"))?,
            );
            let consumed = close + 1 + bpos + 1 + gt + 1;
            return Ok((&head[..close + 1], Some(bounds), consumed));
        }
        return Ok((&head[..close + 1], None, close + 1));
    }
    // plain storage: an identifier possibly followed by <min:max> — the
    // bounds end at the FIRST '>' (the rest of the head continues with
    // ':expressed[:dim]')
    let end = head.find(['<', ':']).unwrap_or(head.len());
    let storage = &head[..end];
    if let Some(rest) = head[end..].strip_prefix('<') {
        let gt = rest.find('>').ok_or("storage bounds")?;
        let b = &rest[..gt];
        let (mn, mx) = b.split_once(':').ok_or("storage bounds")?;
        let bounds = (
            mn.trim()
                .parse::<i64>()
                .map_err(|e| format!("bound {mn}: {e}"))?,
            mx.trim()
                .parse::<i64>()
                .map_err(|e| format!("bound {mx}: {e}"))?,
        );
        let consumed = end + 1 + gt + 1;
        return Ok((storage, Some(bounds), consumed));
    }
    Ok((storage, None, end))
}

fn parse_quant_storage(s: &str) -> Result<QuantStorage, String> {
    // the '!quant.quantile<...>' standalone spelling (the fixtures'
    // nested storage form inside !quant.uniform) normalizes here too
    let s = s.strip_prefix("!quant.").unwrap_or(s);
    if let Some(q) = s
        .strip_prefix("quantile<")
        .and_then(|r| r.strip_suffix('>'))
    {
        // quantile<ui4> (storage-only) | quantile<ui4:f16, {lut}>
        let (storage_s, rest) = match q.split_once(':') {
            Some((st, r)) => (st, Some(r)),
            None => (q, None),
        };
        let storage = ElemType::from_name(storage_s.trim())
            .ok_or_else(|| format!("quantile storage: {storage_s}"))?;
        match rest {
            None => Ok(QuantStorage::Quantile(QuantileType {
                storage,
                quantile: ElemType::F32,
                quantiles: Vec::new(),
                storage_min: None,
                storage_max: None,
            })),
            Some(r) => {
                let mut segs = r.splitn(2, ", {");
                let qt = segs.next().unwrap_or("").trim();
                let quantile =
                    ElemType::from_name(qt).ok_or_else(|| format!("quantile type: {qt}"))?;
                let mut quantiles = Vec::new();
                if let Some(lut) = segs.next() {
                    let lut = lut
                        .trim()
                        .trim_end_matches('>')
                        .trim()
                        .trim_end_matches('}');
                    for v in lut.split(',') {
                        if !v.trim().is_empty() {
                            quantiles.push(
                                v.trim()
                                    .parse::<f64>()
                                    .map_err(|e| format!("quantile LUT value {v}: {e}"))?,
                            );
                        }
                    }
                }
                Ok(QuantStorage::Quantile(QuantileType {
                    storage,
                    quantile,
                    quantiles,
                    storage_min: None,
                    storage_max: None,
                }))
            }
        }
    } else {
        let e = ElemType::from_name(s).ok_or_else(|| format!("quant storage type: {s}"))?;
        Ok(QuantStorage::Elem(e))
    }
}

fn storage_is_signed(s: &QuantStorage) -> bool {
    match s {
        QuantStorage::Elem(e) => e.is_signed_int(),
        QuantStorage::Quantile(q) => q.should_default_to_signed(),
    }
}

fn storage_nominal_range(s: &QuantStorage) -> Result<(i64, i64), String> {
    match s {
        QuantStorage::Quantile(q) => {
            // getStorageRange(quantileType, shouldDefaultToSigned): the
            // quantile table's own index range [0, 2^w) when unsigned,
            // the symmetric signed window when signed.
            let w = q.storage.bit_width();
            if w >= 63 {
                return Err("quantile storage too wide".into());
            }
            if q.should_default_to_signed() {
                Ok((-(1i64 << (w - 1)), (1i64 << (w - 1)) - 1))
            } else {
                Ok((0, (1i64 << w) - 1))
            }
        }
        QuantStorage::Elem(e) => e.int_storage_range(),
    }
}

fn find_top_level_comma(s: &str) -> Option<usize> {
    let mut depth = 0i32;
    for (i, c) in s.char_indices() {
        match c {
            '<' | '[' | '{' | '(' => depth += 1,
            '>' | ']' | '}' | ')' => depth -= 1,
            ',' if depth == 0 => return Some(i),
            _ => {}
        }
    }
    None
}

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut start = 0usize;
    for (i, c) in s.char_indices() {
        match c {
            '<' | '[' | '{' | '(' => depth += 1,
            '>' | ']' | '}' | ')' => depth -= 1,
            ',' if depth == 0 => {
                out.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(&s[start..]);
    out
}

fn find_matching_angle(s: &str, from: usize) -> Option<usize> {
    let mut depth = 0i32;
    for (i, c) in s[from..].char_indices() {
        match c {
            '<' => depth += 1,
            '>' => {
                depth -= 1;
                if depth == 0 {
                    return Some(from + i);
                }
            }
            _ => {}
        }
    }
    None
}

/// NDTypeInterface (dialect/core/interfaces/type_interfaces.hpp): the shape/
/// order/strides/memSpace contract every vpux buffer type implements.
#[derive(Clone, PartialEq, Debug)]
pub struct NdType {
    /// getShape — logical-order dims.
    pub shape: Shape,
    /// getDimsOrder.
    pub order: DimsOrder,
    /// getElementType — the STORAGE element class when `quant` is set
    /// (the substrate decision above); the plain element type otherwise.
    pub elem_type: ElemType,
    /// getMemSpace -> getMemoryKind.
    pub mem_kind: MemoryKind,
    /// getStrides — logical order, in bits; None = compact/derivable.
    pub strides: Option<Strides>,
    /// The quantization decorator: Some(q) == the reference's
    /// mlir::quant::QuantizedType element type (NDTypeInterface::
    /// getElementType isa<quant::QuantizedType>).
    pub quant: Option<std::rc::Rc<QuantizedType>>,
    /// Core::BoundedTensorType's dim bounds (the `?` dims' upper
    /// bounds; the LIT print form only — the corpus is static).
    pub bounds: Option<Vec<i64>>,
    /// The parsed type DECLARED its order explicitly
    /// (`tensor<.., {order = #NCDHW}>`): the encoding is a distinct
    /// mlir type from the bare form (core/IR/tensor_attr.cpp:162 —
    /// getTensorAttr ELIDES identity orders, so derived types drop the
    /// flag; only the parse sets it).
    pub order_explicit: bool,
}

impl NdType {
    pub fn new(
        shape: Shape,
        order: DimsOrder,
        elem_type: ElemType,
        mem_kind: MemoryKind,
    ) -> NdType {
        NdType {
            shape,
            order,
            elem_type,
            mem_kind,
            strides: None,
            quant: None,
            bounds: None,
            order_explicit: false,
        }
    }

    /// The quantized form: same shape/order/memSpace, the quant type as
    /// the element type (QuantizedType::castFromStorageType — the
    /// storage-class tensor re-typed at the quant type).
    pub fn with_quant(&self, quant: std::rc::Rc<QuantizedType>) -> NdType {
        NdType {
            bounds: None,
            order_explicit: false,
            quant: Some(quant),
            ..self.clone()
        }
    }

    /// NDTypeInterface::getElementType isa<quant::QuantizedType>.
    pub fn is_quantized(&self) -> bool {
        self.quant.is_some()
    }

    /// NDTypeInterface::getElementType isa<quant::UniformQuantizedPer
    /// AxisType> — the PER-AXIS form only (QuantTypes.h:342-406). The
    /// reference's eltwise-permute gates decline per-axis quant types
    /// and let the per-tensor `Uniform` form pass (the propagate-mem-
    /// permute-through-eltwise family: propagate_mem_permute_through_
    /// eltwise.cpp:402/:550/:812/:1021/:1186 — `dyn_cast<
    /// UniformQuantizedPerAxisType>`, never `isa<QuantizedType>`).
    pub fn is_per_axis_quantized(&self) -> bool {
        matches!(
            self.quant.as_deref(),
            Some(QuantizedType::UniformPerAxis { .. })
        )
    }

    /// type_interfaces.hpp getMemShape — shape in memory order.
    pub fn mem_shape(&self) -> MemShape {
        self.order.to_memory_order(&self.shape)
    }

    /// type_interfaces.hpp getStrides — compact strides when not explicitly
    /// set: major-to-min contiguous, in bits (stride of the most-minor dim =
    /// elem bit width).
    pub fn get_strides(&self) -> Strides {
        if let Some(s) = &self.strides {
            return s.clone();
        }
        let mem_shape = self.mem_shape();
        let mut mem_strides = vec![0 as Bit; mem_shape.len()];
        let mut cur: Bit = self.elem_type.bit_width() as Bit;
        // innermost (last in major-to-min) stride = elem size
        if !mem_shape.is_empty() {
            mem_strides[mem_shape.len() - 1] = cur;
            for i in (0..mem_shape.len() - 1).rev() {
                cur *= mem_shape[i + 1];
                mem_strides[i] = cur;
            }
        }
        // convert memory-order to logical-order
        let mut logical = vec![0 as Bit; self.shape.rank()];
        for (pos, d) in self.order.to_permutation().iter().enumerate() {
            logical[d.0 as usize] = mem_strides[pos];
        }
        logical
    }

    /// type_interfaces.hpp getMemStrides — memory order.
    pub fn get_mem_strides(&self) -> MemStrides {
        let logical = self.get_strides();
        self.order
            .to_permutation()
            .iter()
            .map(|&d| logical[d.0 as usize])
            .collect()
    }

    /// getNumElements — total element count (static shapes only).
    pub fn num_elements(&self) -> i64 {
        self.shape.total_size().unwrap_or(0)
    }

    /// getTotalSize — total size in bits.
    pub fn total_size_bits(&self) -> Bit {
        self.num_elements() * self.elem_type.bit_width() as i64
    }

    /// getTotalAllocSize .count() — total size in bytes (type_interfaces).
    pub fn total_alloc_size(&self) -> Byte {
        ((self.total_size_bits() + 7) / 8) as Byte
    }

    /// MemRefNDTypeInterface::getTotalAllocSize
    /// (core/interfaces/type_interfaces.cpp:588-655) — the STRIDE-SPAN
    /// allocation size: the window's REACH in its backing buffer,
    /// `elem + Σ (dim[i] − 1) · memStride[i]` in bits, byte-aligned.
    /// This is the form `VPUIP::getRequiredCMXSize` sums (utils.cpp:
    /// 2384 → VPU::getRequiredCMXSize → getTotalAllocSize): a strided
    /// view type counts its full span, not the compact shape product.
    /// The arms this substrate never models stay unexercised and
    /// recorded: the MemRefAttr allocSize override (:595-600), the
    /// dynamic-shape bounds re-derivation (:608-620), the sparsity-
    /// compression / swizzling / compression-state adjustments
    /// (:644-662). The rank-0 arm (:604-606) is carried; a 0-extent
    /// dim returns 0 (:635-637); a 0 major-most stride (a broadcast
    /// view) leaves the size 0 (:631-641 — the `if` never runs).
    pub fn total_alloc_size_span(&self) -> Byte {
        if self.shape.rank() == 0 {
            return (((self.elem_type.bit_width() as i64) + 7) / 8) as Byte;
        }
        let mem_shape = self.mem_shape();
        let mem_strides = self.get_mem_strides();
        if mem_strides.is_empty() || mem_strides[0] == 0 {
            return 0;
        }
        let mut span_bits = self.elem_type.bit_width() as i64;
        for (i, &d) in mem_shape.iter().enumerate() {
            if d == 0 {
                return 0;
            }
            span_bits += (d - 1) * mem_strides[i];
        }
        ((span_bits + 7) / 8) as Byte
    }

    /// getCompactAllocSize — compact allocation size in bytes
    /// (mem_live_range_info / control edges use it for subview tracking).
    pub fn compact_alloc_size(&self) -> Byte {
        self.total_alloc_size()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dims_order_codes() {
        // dims_order.cpp:29-75 constants — spot-check code packing.
        assert_eq!(DimsOrder::NCHW.code(), 0x1234);
        assert_eq!(DimsOrder::NHWC.code(), 0x1342);
        assert_eq!(DimsOrder::NCDHW.code(), 0x12345);
        // NCDHW and GNCHW share the code (same 5-digit identity packing).
        assert_eq!(DimsOrder::NCDHW, DimsOrder::GNCHW);
        assert_eq!(DimsOrder::NCHW.num_dims(), 4);
    }

    #[test]
    fn dims_order_permutation() {
        // NHWC = code 0x1342: perm is the memory order (major-to-minor) as
        // logical dim indices in the NCHW-canonical assignment
        // (N=0,C=1,H=2,W=3): N,H,W,C -> [0,2,3,1]
        // (dims_order.cpp:388-393, built from the inverted code).
        let o = DimsOrder::NHWC;
        let perm: Vec<i64> = o.to_permutation().iter().map(|d| d.0).collect();
        assert_eq!(perm, vec![0, 2, 3, 1]);
        assert_eq!(o.dim_pos(Dim(0)).unwrap(), 0); // N is major
        assert_eq!(o.dim_at(0).unwrap(), Dim(0));
        assert_eq!(o.canonical_name(), "NHWC");
        assert!(!o.is_identity());
        assert!(DimsOrder::from_num_dims(4).is_identity());
    }

    #[test]
    fn dims_order_validation() {
        // dims_order.cpp:99 — duplicated digit
        assert!(DimsOrder::from_code(0x1134).is_err());
        // dims_order.cpp:118-123 — digit hole past numDims (zero nibble in
        // the middle => non-contiguous)
        assert!(DimsOrder::from_code(0x12034).is_err());
        assert!(DimsOrder::from_code(0x1234).is_ok());
        // QUIRK (faithful): 0x1235 passes validateCode — the prefix check
        // (dims_order.cpp:106-113) stops at the first UNUSED dim (3), so
        // the out-of-range dim 4 in the low nibble is never examined, and
        // the contiguity check only looks at nibbles >= numDims. The
        // reference accepts this code via fromCode.
        assert!(DimsOrder::from_code(0x1235).is_ok());
    }

    #[test]
    fn mem_index_roundtrip() {
        // shape.cpp:140-185 — the 1D<->ND memory index conversions.
        // memShape [2,3,4] major-to-minor: 23 = ((1*3)+2)*4+3.
        let mem_shape: MemShape = vec![2, 3, 4]; // major to minor
        let nd = get_mem_index_nd(23, &mem_shape).unwrap();
        assert_eq!(nd, vec![1, 2, 3]);
        assert_eq!(get_mem_index_1d(&nd, &mem_shape).unwrap(), 23);
        assert!(get_mem_index_nd(24, &mem_shape).is_err()); // out of range
    }

    #[test]
    fn shape_total_size() {
        assert_eq!(Shape(vec![2, 3, 4]).total_size().unwrap(), 24);
        assert!(Shape(vec![2, -1, 4]).total_size().is_err());
        assert!(Shape(vec![2, -1, 4]).is_dynamic());
        assert!(Shape(vec![2, 3, 4]).is_static());
    }

    #[test]
    fn ndtype_strides_and_size() {
        // NCHW f16 [1,3,8,8]: compact strides (bits), logical order
        // [N,C,H,W]: W=16, H=128, C=1024, N=3072
        let t = NdType::new(
            Shape(vec![1, 3, 8, 8]),
            DimsOrder::NCHW,
            ElemType::F16,
            MemoryKind::DDR,
        );
        assert_eq!(t.get_strides(), vec![3072, 1024, 128, 16]);
        assert_eq!(t.total_alloc_size(), 3 * 8 * 8 * 2);
        assert_eq!(t.mem_shape(), vec![1, 3, 8, 8]);
    }

    #[test]
    fn non_trivial_dims() {
        let shape = Shape(vec![1, 3, 8, 1]);
        let order = DimsOrder::NCHW;
        // dims_order.cpp:396-405: first non-1 dim from the major side = C(1)
        assert_eq!(get_highest_non_trivial_dim(&shape, &order), Some(Dim(1)));
        // dims_order.cpp:407-416: from the minor side = H(2)
        assert_eq!(get_innermost_non_trivial_dim(&shape, &order), Some(Dim(2)));
    }

    #[test]
    fn quant_uniform_per_axis_parse_roundtrip() {
        // the transpose.mlir fixture's own form
        let t = "!quant.uniform<u8:f16:2, {0.0016649433210784313, 0.0026649433210784313}>";
        let q = parse_quantized_type(t).unwrap();
        match &q {
            QuantizedType::UniformPerAxis {
                scales,
                zero_points,
                quantized_dim,
                ..
            } => {
                assert_eq!(*quantized_dim, 2);
                assert_eq!(scales.len(), 2);
                assert_eq!(zero_points, &[0, 0]);
            }
            _ => panic!("wrong form"),
        }
        assert!(!q.is_signed());
        assert_eq!(q.storage_min(), 0);
        assert_eq!(q.storage_max(), 255);
        assert_eq!(q.storage_integral_width(), 8);
        assert_eq!(q.expressed(), ElemType::F16);
        // the printer's scale spelling is Rust's shortest-roundtrip f64
        // form (the reference's own double print differs in trailing
        // digits); the load-bearing contract is parse(print(q)) == q
        let re = parse_quantized_type(&q.to_mlir_string()).unwrap();
        assert_eq!(re, q);
        // QuantTypes.h:396-401 — per-axis isFixedPoint: signed + no zp 0
        assert!(!q.is_fixed_point());
    }

    #[test]
    fn quant_uniform_per_axis_bounds_and_zp() {
        // the affine_reshape.mlir fixture: explicit bounds + i8 storage
        let t = "!quant.uniform<i8<-127:127>:f16:1, {0.002174197219488189, 0.0013370063361220473}>";
        let q = parse_quantized_type(t).unwrap();
        assert!(q.is_signed());
        assert_eq!(q.storage_min(), -127);
        assert_eq!(q.storage_max(), 127);
        assert!(q.has_storage_bounds());
        assert_eq!(parse_quantized_type(&q.to_mlir_string()).unwrap(), q);
        // zps present print as pairs
        let t2 = "!quant.uniform<i8:f16:0, {1.5:3, 2.5:4}>";
        let q2 = parse_quantized_type(t2).unwrap();
        match &q2 {
            QuantizedType::UniformPerAxis { zero_points, .. } => {
                assert_eq!(zero_points, &[3, 4]);
            }
            _ => panic!("wrong form"),
        }
        assert_eq!(q2.to_mlir_string(), t2);
    }

    #[test]
    fn quant_uniform_per_tensor_and_quantile() {
        // per-tensor with zp
        let q = parse_quantized_type("!quant.uniform<i8:f32, 0.5:3>").unwrap();
        match &q {
            QuantizedType::Uniform {
                scale, zero_point, ..
            } => {
                assert!(*scale - 0.5 < 1e-12);
                assert_eq!(*zero_point, 3);
            }
            _ => panic!("wrong form"),
        }
        assert!(q.is_signed());
        // UniformQuantizedType::isFixedPoint — signed AND zp == 0
        assert!(!q.is_fixed_point());
        assert!(parse_quantized_type("!quant.uniform<i8:f32, 0.5>")
            .unwrap()
            .is_fixed_point());
        // the palletization LUT storage form (expressed omitted)
        let p = parse_quantized_type("!quant.uniform<quantile<ui4>>").unwrap();
        match p.storage() {
            QuantStorage::Quantile(qt) => {
                assert_eq!(qt.storage, ElemType::U4);
                assert!(!qt.should_default_to_signed());
            }
            _ => panic!("wrong storage"),
        }
        assert_eq!(p.storage_integral_width(), 4);
        assert_eq!(p.storage_min(), 0);
        assert_eq!(p.storage_max(), 15);
        // the printer emits the storage by ElemType::name ("u4") + the
        // identity params; the round-trip contract is re-parse equality
        // (both 'u4'/'ui4' spellings parse to the same type)
        assert_eq!(parse_quantized_type(&p.to_mlir_string()).unwrap(), p);
        // NEGATIVE SCALES ARE LEGAL (QuantTypes.cpp:323-330: the range
        // is the expressed type's [most-negative-largest, largest] —
        // the reference's own exit types carry negative GPTQ scales);
        // the malformed-form declines are the structural ones
        assert!(parse_quantized_type("!quant.uniform<u8:f16:1, {1.0, -2.0}>").is_ok());
        assert!(parse_quantized_type("!quant.uniform<u8:f16:1, {}>").is_err());
    }

    #[test]
    fn ndtype_quant_decoration() {
        // the substrate contract: elem_type stays the storage class,
        // quant carries the QuantizedType; with_quant keeps shape/order.
        let base = NdType::new(
            Shape(vec![16, 128]),
            DimsOrder::NC,
            ElemType::I4,
            MemoryKind::DDR,
        );
        let q = std::rc::Rc::new(parse_quantized_type("!quant.uniform<i4:f16, 1.0>").unwrap());
        let t = base.with_quant(q);
        assert!(t.is_quantized());
        assert_eq!(t.elem_type, ElemType::I4);
        assert_eq!(t.shape.raw(), &[16, 128]);
        // allocation reads the storage width (QuantizedType::
        // getStorageTypeIntegralWidth's role)
        assert_eq!(t.total_alloc_size(), 16 * 128 / 2);
        assert!(!base.is_quantized());
    }
}
