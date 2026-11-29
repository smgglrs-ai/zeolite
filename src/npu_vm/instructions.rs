//! instructions.hpp + instructions.cpp — the bytecode VM ISA
//! (instructions.hpp:18-178, instructions.cpp:18-300).

/// instructions.hpp:18-107 — opcodes recognized by the bytecode interpreter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum OpCode {
    AbsI64 = 0x01,
    AddI64 = 0x02,
    DivI64 = 0x03,
    MaxI64 = 0x04,
    MinI64 = 0x05,
    MulI64 = 0x06,
    RemI64 = 0x07,
    SubI64 = 0x08,
    AddU64 = 0x09,
    DivU64 = 0x0A,
    MaxU64 = 0x0B,
    MinU64 = 0x0C,
    MulU64 = 0x0D,
    RemU64 = 0x0E,
    SubU64 = 0x0F,
    AbsF64 = 0x10,
    AddF64 = 0x11,
    CeilF64 = 0x12,
    DivF64 = 0x13,
    FloorF64 = 0x14,
    MaxF64 = 0x15,
    MinF64 = 0x16,
    MulF64 = 0x17,
    NegF64 = 0x18,
    RemF64 = 0x19,
    RoundF64 = 0x1A,
    SubF64 = 0x1B,
    And64 = 0x1C,
    Not64 = 0x1D,
    Or64 = 0x1E,
    Xor64 = 0x1F,
    Sll64 = 0x20,
    Srl64 = 0x21,
    Sra64 = 0x22,
    CmpI64 = 0x23,
    CmpF64 = 0x24,
    ConvertI8ToF32 = 0x25,
    ConvertI8ToF64 = 0x26,
    ConvertI16ToI8 = 0x27,
    ConvertI16ToF32 = 0x28,
    ConvertI16ToF64 = 0x29,
    ConvertI32ToI8 = 0x2A,
    ConvertI32ToI16 = 0x2B,
    ConvertI32ToF32 = 0x2C,
    ConvertI32ToF64 = 0x2D,
    ConvertI64ToI8 = 0x2E,
    ConvertI64ToI16 = 0x2F,
    ConvertI64ToI32 = 0x30,
    ConvertI64ToF32 = 0x31,
    ConvertI64ToF64 = 0x32,
    ConvertF32ToI8 = 0x33,
    ConvertF32ToI16 = 0x34,
    ConvertF32ToI32 = 0x35,
    ConvertF32ToI64 = 0x36,
    ConvertF32ToF64 = 0x37,
    ConvertF64ToI8 = 0x38,
    ConvertF64ToI16 = 0x39,
    ConvertF64ToI32 = 0x3A,
    ConvertF64ToI64 = 0x3B,
    ConvertF64ToF32 = 0x3C,
    Select = 0x3D,
    Call = 0x3E,
    Ret = 0x3F,
    Retv = 0x40,
    Jmp = 0x41,
    Je = 0x42,
    Jne = 0x43,
    Assert = 0x44,
    KernelCreate = 0x45,
    CmdListCreate = 0x46,
    CmdListAddKernel = 0x47,
    CmdListClose = 0x48,
    CmdListExec = 0x49,
    BufferCreate = 0x4A,
    BufferGetDim = 0x4B,
    BufferSubview = 0x4C,
    BufferView = 0x4D,
    BufferStore = 0x4E,
    Set = 0x4F,
    SetImm = 0x50,
    BufferLoad = 0x51,
    BufferFromConst = 0x52,
    BufferCopy = 0x53,
}

impl OpCode {
    pub fn from_u16(v: u16) -> Option<OpCode> {
        if (0x01..=0x53).contains(&v) {
            // contiguous 1..=0x53 with discriminant == value
            Some(unsafe { std::mem::transmute::<u16, OpCode>(v) })
        } else {
            None
        }
    }
}

/// instructions.hpp:109-115
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i16)]
pub enum RoundingMode {
    Rne = 0x0,
    Rna = 0x1,
    Rdn = 0x2,
    Rup = 0x3,
    Rtz = 0x4,
}

/// instructions.hpp:117-123
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CmpPredicate {
    Eq = 0x00,
    Ne = 0x01,
    Gt = 0x02,
    Gte = 0x03,
    Lt = 0x04,
    Lte = 0x05,
}

/// instructions.hpp:126 — sizeof(OpCode)
pub const OPCODE_SIZE: usize = 2;
/// instructions.hpp:127 — sizeof(int16_t)
pub const OPERAND_SIZE: usize = 2;
/// instructions.hpp:129
pub const CMP_SIGN_BIT: u16 = 0x100;

/// instructions.hpp:131-133
pub const fn make_cmp_flag(pred: CmpPredicate, is_signed: bool) -> u16 {
    if is_signed {
        CMP_SIGN_BIT | (pred as u16)
    } else {
        pred as u16
    }
}

/// instructions.hpp:145-150 — getOpcode
pub fn get_opcode(instruction_begin: &[u8]) -> Option<OpCode> {
    OpCode::from_u16(u16::from_le_bytes([
        instruction_begin[0],
        instruction_begin[1],
    ]))
}

/// instructions.hpp:153-158 — getOperand: i-th 16-bit signed operand.
/// Panics past the end like the C++ UB would; callers bounds-check via
/// getInstructionSize first (bytecode_reader.cpp:31-42).
pub fn get_operand(instruction_begin: &[u8], operand_index: usize) -> i16 {
    let off = OPCODE_SIZE + operand_index * OPERAND_SIZE;
    i16::from_le_bytes([instruction_begin[off], instruction_begin[off + 1]])
}

/// instructions.hpp:160-165 — get64BitImm.
pub fn get_64bit_imm(instruction_begin: &[u8], operand_index: usize) -> i64 {
    let off = OPCODE_SIZE + operand_index * OPERAND_SIZE;
    let mut b = [0u8; 8];
    b.copy_from_slice(&instruction_begin[off..off + 8]);
    i64::from_le_bytes(b)
}

/// instructions.hpp:167-171 — getAsOperand<T> at a byte offset.
pub fn get_i16_at(instruction_begin: &[u8], byte_offset: usize) -> i16 {
    i16::from_le_bytes([
        instruction_begin[byte_offset],
        instruction_begin[byte_offset + 1],
    ])
}

/// instructions.cpp:20-27 — overflow-safe opcode + n*operand size.
fn instruction_size_for_operand_count(operand_count: usize) -> Option<usize> {
    operand_count
        .checked_mul(OPERAND_SIZE)
        .and_then(|v| v.checked_add(OPCODE_SIZE))
}

/// instructions.cpp:29-40 — decodeRankBasedVariadicInstructionSize.
fn decode_rank_based_variadic_size(
    instruction_begin: &[u8],
    base_operands: usize,
    operands_per_dim: usize,
    rank_operand_index: usize,
) -> Option<usize> {
    let rank = get_operand(instruction_begin, rank_operand_index);
    if rank < 0 {
        return None;
    }
    let rank = rank as usize;
    let total = base_operands.checked_add(rank.checked_mul(operands_per_dim)?)?;
    instruction_size_for_operand_count(total)
}

/// instructions.cpp:43-123 — getStaticInstructionSize.
pub fn get_static_instruction_size(opcode: OpCode) -> Option<usize> {
    use OpCode::*;
    let n_operands = |n: usize| Some(OPCODE_SIZE + n * OPERAND_SIZE);
    match opcode {
        Ret => Some(OPCODE_SIZE), // instructions.cpp:45
        Set => n_operands(2),
        SetImm => Some(OPCODE_SIZE + OPERAND_SIZE + 8), // + 1 operand + imm64
        Assert => n_operands(2),
        AddI64 | MulI64 | MinI64 | MaxI64 | SubI64 | DivI64 | RemI64 => n_operands(3),
        CmpI64 | CmpF64 => n_operands(4),
        AbsI64 => n_operands(2),
        And64 | Or64 | Xor64 | Sll64 | Srl64 | Sra64 => n_operands(3),
        Not64 => n_operands(2),
        Select => n_operands(4),
        BufferGetDim => n_operands(3),
        CmdListCreate | CmdListClose => n_operands(1),
        CmdListExec => n_operands(2),
        AddF64 | SubF64 | MulF64 | DivF64 | RemF64 | MaxF64 | MinF64 => n_operands(3),
        AbsF64 | NegF64 | CeilF64 | FloorF64 => n_operands(2),
        RoundF64 => n_operands(3),    // 2 operands + 1 imm flag
        Jmp => Some(OPCODE_SIZE + 8), // + imm64
        Je | Jne => Some(OPCODE_SIZE + 8 + 2 * OPERAND_SIZE), // + imm64 + lhs + rhs
        DivU64 | MinU64 | AddU64 | MaxU64 | MulU64 | RemU64 | SubU64 => n_operands(3),
        ConvertI8ToF32 | ConvertI8ToF64 | ConvertI16ToI8 | ConvertI16ToF32 | ConvertI16ToF64
        | ConvertI32ToI8 | ConvertI32ToI16 | ConvertI32ToF32 | ConvertI32ToF64 | ConvertI64ToI8
        | ConvertI64ToI16 | ConvertI64ToI32 | ConvertI64ToF32 | ConvertI64ToF64
        | ConvertF32ToI8 | ConvertF32ToI16 | ConvertF32ToI32 | ConvertF32ToI64
        | ConvertF32ToF64 | ConvertF64ToI8 | ConvertF64ToI16 | ConvertF64ToI32
        | ConvertF64ToI64 | ConvertF64ToF32 => n_operands(2),
        BufferCopy => n_operands(2),
        // variadic opcodes have no static size
        Retv | BufferCreate | BufferFromConst | BufferLoad | BufferSubview | BufferView
        | BufferStore | KernelCreate | CmdListAddKernel | Call => None,
    }
}

/// instructions.cpp:127-157 — the decode header size for variadic opcodes.
fn instruction_size_decode_byte_size(opcode: OpCode) -> Option<usize> {
    use OpCode::*;
    match opcode {
        Retv => Some(OPCODE_SIZE + OPERAND_SIZE),
        BufferCreate | BufferFromConst | BufferLoad | BufferSubview | BufferStore => {
            Some(OPCODE_SIZE + 3 * OPERAND_SIZE) // dst + src + rank
        }
        BufferView => Some(OPCODE_SIZE + 5 * OPERAND_SIZE), // dst + src + offset + elem type + rank
        KernelCreate => Some(OPCODE_SIZE + 4 * OPERAND_SIZE), // dst + kidx + kNameIdx + N
        CmdListAddKernel => Some(OPCODE_SIZE + 3 * OPERAND_SIZE), // dst + src + N
        Call => Some(OPCODE_SIZE + 2 * OPERAND_SIZE),       // rs + N
        _ => None,
    }
}

/// instructions.cpp:160-287 — getVariadicInstructionSize.
fn get_variadic_instruction_size(
    opcode: OpCode,
    instruction_begin: &[u8],
    available_bytes: usize,
) -> Option<usize> {
    use OpCode::*;
    let decode_byte_size = instruction_size_decode_byte_size(opcode)?;
    if available_bytes < decode_byte_size {
        return None;
    }
    match opcode {
        Retv => {
            let num_results = get_operand(instruction_begin, 0);
            if num_results < 0 {
                return None;
            }
            instruction_size_for_operand_count(1 + num_results as usize)
        }
        BufferCreate => decode_rank_based_variadic_size(
            instruction_begin,
            3, // dst + size + rank
            2, // size + stride per dim
            2,
        ),
        BufferFromConst => decode_rank_based_variadic_size(
            instruction_begin,
            4, // dst + constant index + element type + rank
            2,
            3,
        ),
        BufferLoad => decode_rank_based_variadic_size(
            instruction_begin,
            3, // dst + buffer + rank
            1, // index per dim
            2,
        ),
        BufferSubview => decode_rank_based_variadic_size(
            instruction_begin,
            3, // dst + src + rank
            3, // offset + size + stride per dim
            2,
        ),
        BufferView => decode_rank_based_variadic_size(
            instruction_begin,
            5, // dst + src + offset + elem type + rank
            2, // size + stride per dim
            4,
        ),
        BufferStore => decode_rank_based_variadic_size(
            instruction_begin,
            3, // dst + src + rank
            1, // offset per dim
            2,
        ),
        KernelCreate => {
            // [opcode:2][dst:2][kidx:2][kNameIdx:2][N:2][N×input:2][M:2][M×output:2]
            let n = get_operand(instruction_begin, 3);
            if n < 0 {
                return None;
            }
            let n = n as usize;
            let m_byte_offset = OPCODE_SIZE + (4 + n) * OPERAND_SIZE;
            if available_bytes < m_byte_offset + OPERAND_SIZE {
                return None;
            }
            let m = get_operand(instruction_begin, 4 + n);
            if m < 0 {
                return None;
            }
            let m = m as usize;
            const FIXED_OPERANDS: usize = 6; // opcode word + dst + kidx + kNameIndex + N + M
            n.checked_add(m)?
                .checked_add(FIXED_OPERANDS)?
                .checked_mul(OPERAND_SIZE)
        }
        CmdListAddKernel => {
            // rs1, rs2, N, rN..., M, rM...
            let num_signal_events = get_operand(instruction_begin, 2);
            if num_signal_events < 0 {
                return None;
            }
            let n_sig = num_signal_events as usize;
            let wait_count_idx = 3 + n_sig;
            let m_byte_offset = OPCODE_SIZE + wait_count_idx * OPERAND_SIZE;
            if available_bytes < m_byte_offset + OPERAND_SIZE {
                return None;
            }
            let num_wait_events = get_operand(instruction_begin, wait_count_idx);
            if num_wait_events < 0 {
                return None;
            }
            let n_wait = num_wait_events as usize;
            instruction_size_for_operand_count(4 + n_sig + n_wait)
        }
        Call => {
            // [opcode:2][rs:2][N:2][N*dst:2][M:2][M*arg:2] — N/M read as
            // uint16 (no sign rejection, instructions.cpp:268/272)
            let n = get_operand(instruction_begin, 1) as u16 as usize;
            let m_byte_offset = OPCODE_SIZE + (2 + n) * OPERAND_SIZE;
            if available_bytes < m_byte_offset + OPERAND_SIZE {
                return None;
            }
            let m = get_operand(instruction_begin, 2 + n) as u16 as usize;
            const FIXED_OPERANDS: usize = 4; // opcode word + rs + N + M
            n.checked_add(m)?
                .checked_add(FIXED_OPERANDS)?
                .checked_mul(OPERAND_SIZE)
        }
        _ => None,
    }
}

/// instructions.cpp:289-296 — getInstructionSize.
pub fn get_instruction_size(
    opcode: OpCode,
    instruction_begin: &[u8],
    available_bytes: usize,
) -> Option<usize> {
    if let Some(s) = get_static_instruction_size(opcode) {
        return Some(s);
    }
    get_variadic_instruction_size(opcode, instruction_begin, available_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enc(op: OpCode, operands: &[i16]) -> Vec<u8> {
        let mut v = (op as u16).to_le_bytes().to_vec();
        for o in operands {
            v.extend_from_slice(&o.to_le_bytes());
        }
        v
    }

    #[test]
    fn opcode_values() {
        assert_eq!(OpCode::AbsI64 as u16, 0x01);
        assert_eq!(OpCode::BufferCopy as u16, 0x53);
        assert_eq!(OpCode::BufferLoad as u16, 0x51); // v1.1.0
        assert_eq!(OpCode::BufferFromConst as u16, 0x52); // v1.2.0
        assert_eq!(OpCode::from_u16(0x53), Some(OpCode::BufferCopy));
        assert_eq!(OpCode::from_u16(0x00), None);
        assert_eq!(OpCode::from_u16(0x54), None);
    }

    #[test]
    fn static_sizes() {
        let s = |op| get_static_instruction_size(op).unwrap();
        assert_eq!(s(OpCode::Ret), 2);
        assert_eq!(s(OpCode::Set), 6);
        assert_eq!(s(OpCode::SetImm), 12); // 2 + 2 + 8
        assert_eq!(s(OpCode::AddI64), 8);
        assert_eq!(s(OpCode::CmpI64), 10);
        assert_eq!(s(OpCode::Jmp), 10); // 2 + 8
        assert_eq!(s(OpCode::Je), 14); // 2 + 8 + 2 + 2
        assert_eq!(s(OpCode::RoundF64), 8);
        assert_eq!(get_static_instruction_size(OpCode::Call), None);
        assert_eq!(get_static_instruction_size(OpCode::Retv), None);
    }

    #[test]
    fn static_instruction_size_matches_decoded_operands() {
        // add.i64 dst, s1, s2 -> 8 bytes total
        let ins = enc(OpCode::AddI64, &[1, 2, 3]);
        let op = get_opcode(&ins).unwrap();
        assert_eq!(get_instruction_size(op, &ins, ins.len()), Some(8));
        assert_eq!(get_operand(&ins, 0), 1);
        assert_eq!(get_operand(&ins, 2), 3);
    }

    #[test]
    fn variadic_buffer_create() {
        // buffer.create dst, elem_type, rank=2, 4 dim operands
        let mut ins = enc(OpCode::BufferCreate, &[0, 1, 2]);
        ins.extend_from_slice(&enc(OpCode::BufferCreate, &[10, 20, 30, 40])[2..]);
        let op = get_opcode(&ins).unwrap();
        // 3 base + 2*2 rank operands = 7 words = 16 bytes
        assert_eq!(get_instruction_size(op, &ins, ins.len()), Some(16));
    }

    #[test]
    fn variadic_retv() {
        let mut ins = enc(OpCode::Retv, &[3, 4, 5, 6]);
        let op = get_opcode(&ins).unwrap();
        // 1 + 3 = 4 words = 8 bytes... (2 + 4*2)
        assert_eq!(get_instruction_size(op, &ins, ins.len()), Some(10));
    }

    #[test]
    fn variadic_kernel_create() {
        // dst kidx kname N=2 in1 in2 M=1 out1
        let ins = enc(OpCode::KernelCreate, &[0, 1, 2, 2, 10, 11, 1, 20]);
        let op = get_opcode(&ins).unwrap();
        assert_eq!(get_instruction_size(op, &ins, ins.len()), Some(18));
        // header guarantee: 10 bytes readable
        let short = &ins[..10];
        assert_eq!(get_instruction_size(op, short, 10), None); // M not available
    }

    #[test]
    fn variadic_call_uses_unsigned_counts() {
        // call rs, N=2, d1, d2, M=1, a1  -> (4+2+1)*2 = 14
        let ins = enc(OpCode::Call, &[5, 2, 7, 8, 1, 9]);
        let op = get_opcode(&ins).unwrap();
        assert_eq!(get_instruction_size(op, &ins, ins.len()), Some(14));
    }

    #[test]
    fn negative_rank_rejected() {
        let ins = enc(OpCode::BufferCreate, &[0, 1, -1]);
        let op = get_opcode(&ins).unwrap();
        assert_eq!(get_instruction_size(op, &ins, ins.len()), None);
    }

    #[test]
    fn header_too_short_rejected() {
        let ins = enc(OpCode::KernelCreate, &[0, 1, 2]);
        let op = get_opcode(&ins).unwrap();
        assert_eq!(get_instruction_size(op, &ins, ins.len()), None);
    }

    #[test]
    fn cmp_flag_packing() {
        assert_eq!(make_cmp_flag(CmpPredicate::Eq, false), 0x00);
        assert_eq!(make_cmp_flag(CmpPredicate::Gt, false), 0x02);
        assert_eq!(make_cmp_flag(CmpPredicate::Eq, true), 0x100);
        assert_eq!(make_cmp_flag(CmpPredicate::Lte, true), 0x105);
    }

    #[test]
    fn imm64_read() {
        // set.imm dst, imm64
        let mut ins = enc(OpCode::SetImm, &[3]);
        ins.extend_from_slice(&(-1234567890123i64).to_le_bytes());
        assert_eq!(get_64bit_imm(&ins, 1), -1234567890123);
        assert_eq!(get_i16_at(&ins, OPCODE_SIZE + 8), -1); // top imm bytes (sign ext)
    }
}
