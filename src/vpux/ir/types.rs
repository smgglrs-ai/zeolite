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
            ElemType::I4 => 4,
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

    /// The ov/print spelling (used by the frontend and dumps).
    pub fn name(&self) -> &'static str {
        match self {
            ElemType::F16 => "f16",
            ElemType::F32 => "f32",
            ElemType::BF16 => "bf16",
            ElemType::F64 => "f64",
            ElemType::I1 => "boolean",
            ElemType::I4 => "i4",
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
    /// model).
    pub fn from_name(s: &str) -> Option<ElemType> {
        Some(match s {
            "f16" => ElemType::F16,
            "f32" => ElemType::F32,
            "bf16" => ElemType::BF16,
            "f64" => ElemType::F64,
            "boolean" => ElemType::I1,
            "i4" => ElemType::I4,
            "i8" => ElemType::I8,
            "i16" => ElemType::I16,
            "i32" => ElemType::I32,
            "i64" => ElemType::I64,
            "u8" => ElemType::U8,
            "u16" => ElemType::U16,
            "u32" => ElemType::U32,
            "u64" => ElemType::U64,
            _ => return None,
        })
    }
}

/// NDTypeInterface (dialect/core/interfaces/type_interfaces.hpp): the shape/
/// order/strides/memSpace contract every vpux buffer type implements.
#[derive(Clone, PartialEq, Debug)]
pub struct NdType {
    /// getShape — logical-order dims.
    pub shape: Shape,
    /// getDimsOrder.
    pub order: DimsOrder,
    /// getElementType.
    pub elem_type: ElemType,
    /// getMemSpace -> getMemoryKind.
    pub mem_kind: MemoryKind,
    /// getStrides — logical order, in bits; None = compact/derivable.
    pub strides: Option<Strides>,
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
        }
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
}
