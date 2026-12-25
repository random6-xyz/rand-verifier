// ── BPF instruction representation ──────────────────────────────────────────

/// Opcodes of the supported eBPF subset, using the kernel's UAPI encoding
/// (include/uapi/linux/bpf.h): `code = class | op | src` with the same
/// field layout as `struct bpf_insn`. This is the encoding clang and the
/// kernel selftests emit, so programs can be fed to the verifier as-is
/// (issue #56).
///
/// ALU32 is the separate BPF_ALU class (0x04) vs BPF_ALU64 (0x07), like
/// the kernel; ALU32 results are truncated to 32 bits and zero-extended
/// into the 64-bit register.
pub(crate) mod opcode {
    // ALU64 (class 0x07) — BPF_K (0x00) / BPF_X (0x08) source forms
    pub const MOV_IMM: u8 = 0xb7; // BPF_ALU64 | BPF_MOV | BPF_K
    pub const LD_IMM64: u8 = 0x18; // BPF_LD | BPF_DW | BPF_IMM (two slots)
    // pseudo classes in the src_reg of an ldimm64 first slot (kernel:
    // BPF_PSEUDO_MAP_FD / BPF_PSEUDO_MAP_VALUE / BPF_PSEUDO_FUNC)
    pub const PSEUDO_MAP_FD: u8 = 1;
    pub const PSEUDO_MAP_VALUE: u8 = 2;
    /// `BPF_PSEUDO_FUNC` (include/uapi/linux/bpf.h): the ldimm64 loads the
    /// address of the static subprogram at `pc + 1 + imm`.
    pub const PSEUDO_FUNC: u8 = 4;
    pub const MOV_REG: u8 = 0xbf; // BPF_ALU64 | BPF_MOV | BPF_X
    pub const ADD_IMM: u8 = 0x07; // BPF_ALU64 | BPF_ADD | BPF_K
    pub const ADD_REG: u8 = 0x0f; // BPF_ALU64 | BPF_ADD | BPF_X
    pub const SUB_IMM: u8 = 0x17;
    pub const SUB_REG: u8 = 0x1f;
    pub const AND_IMM: u8 = 0x57;
    pub const AND_REG: u8 = 0x5f;
    pub const OR_IMM: u8 = 0x47;
    pub const OR_REG: u8 = 0x4f;
    pub const XOR_IMM: u8 = 0xa7;
    pub const XOR_REG: u8 = 0xaf;
    pub const LSH_IMM: u8 = 0x67;
    pub const LSH_REG: u8 = 0x6f;
    pub const RSH_IMM: u8 = 0x77;
    pub const RSH_REG: u8 = 0x7f;
    pub const ARSH_IMM: u8 = 0xc7;
    pub const ARSH_REG: u8 = 0xcf;
    pub const MUL_IMM: u8 = 0x27;
    pub const MUL_REG: u8 = 0x2f;
    pub const DIV_IMM: u8 = 0x37;
    pub const DIV_REG: u8 = 0x3f;
    pub const MOD_IMM: u8 = 0x97;
    pub const MOD_REG: u8 = 0x9f;
    pub const NEG: u8 = 0x87;

    // ALU32 (class 0x04)
    pub const ADD32_IMM: u8 = 0x04;
    pub const ADD32_REG: u8 = 0x0c;
    pub const SUB32_IMM: u8 = 0x14;
    pub const SUB32_REG: u8 = 0x1c;
    pub const AND32_IMM: u8 = 0x54;
    pub const AND32_REG: u8 = 0x5c;
    pub const OR32_IMM: u8 = 0x44;
    pub const OR32_REG: u8 = 0x4c;
    pub const XOR32_IMM: u8 = 0xa4;
    pub const XOR32_REG: u8 = 0xac;
    pub const LSH32_IMM: u8 = 0x64;
    pub const LSH32_REG: u8 = 0x6c;
    pub const RSH32_IMM: u8 = 0x74;
    pub const RSH32_REG: u8 = 0x7c;
    pub const ARSH32_IMM: u8 = 0xc4;
    pub const ARSH32_REG: u8 = 0xcc;
    pub const MUL32_IMM: u8 = 0x24;
    pub const MUL32_REG: u8 = 0x2c;
    pub const DIV32_IMM: u8 = 0x34;
    pub const DIV32_REG: u8 = 0x3c;
    pub const MOD32_IMM: u8 = 0x94;
    pub const MOD32_REG: u8 = 0x9c;
    pub const NEG32: u8 = 0x84;
    pub const MOV32_IMM: u8 = 0xb4; // BPF_ALU | BPF_MOV | BPF_K
    pub const MOV32_REG: u8 = 0xbc; // BPF_ALU | BPF_MOV | BPF_X

    // stack loads/stores — DW aliases for the common frame-pointer
    // forms; the decoder handles every MEM/MEMSX width and base register
    // generically (#100), these stay for the tests
    #[allow(dead_code)]
    pub const LD_STACK: u8 = 0x79; // BPF_LDX | BPF_MEM | BPF_DW, src_reg = R10
    #[allow(dead_code)]
    pub const ST_STACK: u8 = 0x7b; // BPF_STX | BPF_MEM | BPF_DW, dst_reg = R10

    // jumps (class 0x05): every compare exists in the register-register
    // (BPF_X) and the immediate (BPF_K) form (#57)
    pub const JMP: u8 = 0x05; // BPF_JA
    pub const JEQ: u8 = 0x1d; // BPF_JMP | BPF_JEQ | BPF_X
    pub const JEQ_IMM: u8 = 0x15; // BPF_JMP | BPF_JEQ | BPF_K
    pub const JNE: u8 = 0x5d; // BPF_JMP | BPF_JNE | BPF_X
    pub const JNE_IMM: u8 = 0x55; // BPF_JMP | BPF_JNE | BPF_K
    pub const JGT: u8 = 0x2d; // BPF_JMP | BPF_JGT | BPF_X (unsigned)
    pub const JGT_IMM: u8 = 0x25; // BPF_JMP | BPF_JGT | BPF_K (unsigned)
    pub const JGE: u8 = 0x3d; // BPF_JMP | BPF_JGE | BPF_X (unsigned)
    pub const JGE_IMM: u8 = 0x35; // BPF_JMP | BPF_JGE | BPF_K (unsigned)
    pub const JLT: u8 = 0xad; // BPF_JMP | BPF_JLT | BPF_X (unsigned)
    pub const JLT_IMM: u8 = 0xa5; // BPF_JMP | BPF_JLT | BPF_K (unsigned)
    pub const JLE: u8 = 0xbd; // BPF_JMP | BPF_JLE | BPF_X (unsigned)
    pub const JLE_IMM: u8 = 0xb5; // BPF_JMP | BPF_JLE | BPF_K (unsigned)
    pub const JSGT: u8 = 0x6d; // BPF_JMP | BPF_JSGT | BPF_X (signed)
    pub const JSGT_IMM: u8 = 0x65; // BPF_JMP | BPF_JSGT | BPF_K (signed)
    pub const JSGE: u8 = 0x7d; // BPF_JMP | BPF_JSGE | BPF_X (signed)
    pub const JSGE_IMM: u8 = 0x75; // BPF_JMP | BPF_JSGE | BPF_K (signed)
    pub const JSLT: u8 = 0xcd; // BPF_JMP | BPF_JSLT | BPF_X (signed)
    pub const JSLT_IMM: u8 = 0xc5; // BPF_JMP | BPF_JSLT | BPF_K (signed)
    pub const JSLE: u8 = 0xdd; // BPF_JMP | BPF_JSLE | BPF_X (signed)
    pub const JSLE_IMM: u8 = 0xd5; // BPF_JMP | BPF_JSLE | BPF_K (signed)
    pub const JSET: u8 = 0x4d; // BPF_JMP | BPF_JSET | BPF_X
    pub const JSET_IMM: u8 = 0x45; // BPF_JMP | BPF_JSET | BPF_K
    pub const CALL: u8 = 0x85; // BPF_JMP | BPF_CALL — imm is the helper id
    pub const EXIT: u8 = 0x95; // BPF_JMP | BPF_EXIT
    /// `BPF_JMP | BPF_JCOND` (#169): conditional pseudo jumps whose target
    /// is in `off`; `src_reg` selects the kind.
    pub const JCOND: u8 = 0xe5;
    /// `BPF_JCOND` selector for `unwind_goto` (#169, kernel `BPF_UNWIND_GOTO`).
    pub const UNWIND_GOTO: u8 = 1;
    /// `BPF_EXIT` selector for `unwind_exit` (#169, kernel `BPF_UNWIND_EXIT`).
    pub const UNWIND_EXIT: u8 = 1;
    /// `BPF_JCOND` selector for `may_goto` (kernel `BPF_MAY_GOTO`; not
    /// modeled yet).
    pub const MAY_GOTO: u8 = 0;

    // jumps (class 0x06, BPF_JMP32): compare the low 32 bits (#136)
    pub const JMP32_JEQ_IMM: u8 = 0x16;
    pub const JMP32_JEQ: u8 = 0x1e;
    pub const JMP32_JGT_IMM: u8 = 0x26;
    pub const JMP32_JGT: u8 = 0x2e;
    pub const JMP32_JGE_IMM: u8 = 0x36;
    pub const JMP32_JGE: u8 = 0x3e;
    pub const JMP32_JNE_IMM: u8 = 0x56;
    pub const JMP32_JNE: u8 = 0x5e;
    pub const JMP32_JSGT_IMM: u8 = 0x66;
    pub const JMP32_JSGT: u8 = 0x6e;
    pub const JMP32_JSGE_IMM: u8 = 0x76;
    pub const JMP32_JSGE: u8 = 0x7e;
    pub const JMP32_JLT_IMM: u8 = 0xa6;
    pub const JMP32_JLT: u8 = 0xae;
    pub const JMP32_JLE_IMM: u8 = 0xb6;
    pub const JMP32_JLE: u8 = 0xbe;
    pub const JMP32_JSLT_IMM: u8 = 0xc6;
    pub const JMP32_JSLT: u8 = 0xce;
    pub const JMP32_JSLE_IMM: u8 = 0xd6;
    pub const JMP32_JSLE: u8 = 0xde;
    pub const JMP32_JSET_IMM: u8 = 0x46;
    pub const JMP32_JSET: u8 = 0x4e;

    // atomic memory operations (#133): BPF_STX | BPF_ATOMIC | W/DW.
    // The operation and the fetch flag live in `imm` (BPF_ADD..BPF_CMPXCHG
    // in the high nibble, BPF_FETCH in bit 0).
    pub const ATOMIC_W: u8 = 0xc3; // BPF_STX | BPF_ATOMIC | BPF_W
    pub const ATOMIC_DW: u8 = 0xdb; // BPF_STX | BPF_ATOMIC | BPF_DW
    pub const FETCH: i32 = 0x01;

    // legacy packet access (#136): BPF_LD|BPF_ABS/BPF_IND
    pub const LD_ABS: u8 = 0x20; // | BPF_W
    pub const LD_ABS_H: u8 = 0x28;
    pub const LD_ABS_B: u8 = 0x30;
    pub const LD_ABS_DW: u8 = 0x38;
    pub const LD_IND: u8 = 0x40; // | BPF_W
    pub const LD_IND_H: u8 = 0x48;
    pub const LD_IND_B: u8 = 0x50;
    pub const LD_IND_DW: u8 = 0x58;
}

/// The memory access width of a load/store (kernel BPF_SIZE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemSize {
    B,
    H,
    W,
    DW,
}

impl MemSize {
    pub fn bytes(self) -> usize {
        match self {
            MemSize::B => 1,
            MemSize::H => 2,
            MemSize::W => 4,
            MemSize::DW => 8,
        }
    }
}

/// The `off` selector of an ALU64 MUL (kernel `BPF_UHMUL`/`BPF_SHMUL`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MulHigh {
    /// `off == 0`: the low 64 bits of the product.
    #[default]
    Low,
    /// `off == 1` (BPF_UHMUL): the unsigned high half.
    UnsignedHigh,
    /// `off == 2` (BPF_SHMUL): the signed high half.
    SignedHigh,
}

impl MulHigh {
    /// Decode the `off` selector; `None` is a reserved off value.
    pub fn from_off(off: i16) -> Option<Self> {
        match off {
            0 => Some(MulHigh::Low),
            1 => Some(MulHigh::UnsignedHigh),
            2 => Some(MulHigh::SignedHigh),
            _ => None,
        }
    }

    pub fn to_off(self) -> i16 {
        match self {
            MulHigh::Low => 0,
            MulHigh::UnsignedHigh => 1,
            MulHigh::SignedHigh => 2,
        }
    }
}

/// The operation of a `STX|ATOMIC` instruction (#133), from the high
/// nibble of `imm` (kernel `BPF_ADD`..`BPF_CMPXCHG`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtomicOp {
    Add,
    Or,
    And,
    Xor,
    Xchg,
    Cmpxchg,
}

impl AtomicOp {
    pub fn from_imm(imm: i32) -> Option<Self> {
        Some(match imm & 0xf0 {
            0x00 => AtomicOp::Add,
            0x40 => AtomicOp::Or,
            0x50 => AtomicOp::And,
            0xa0 => AtomicOp::Xor,
            0xe0 => AtomicOp::Xchg,
            0xf0 => AtomicOp::Cmpxchg,
            _ => return None,
        })
    }

    pub fn to_imm(self) -> i32 {
        match self {
            AtomicOp::Add => 0x00,
            AtomicOp::Or => 0x40,
            AtomicOp::And => 0x50,
            AtomicOp::Xor => 0xa0,
            AtomicOp::Xchg => 0xe0,
            AtomicOp::Cmpxchg => 0xf0,
        }
    }

    /// Whether the operation requires `BPF_FETCH` (xchg/cmpxchg).
    pub fn requires_fetch(self) -> bool {
        matches!(self, AtomicOp::Xchg | AtomicOp::Cmpxchg)
    }
}

/// The comparison of a `BPF_JMP32` instruction (#136).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Jmp32Op {
    Eq,
    Ne,
    Gt,
    Ge,
    Lt,
    Le,
    Sgt,
    Sge,
    Slt,
    Sle,
    /// `BPF_JMP32 | BPF_JSET`: `(u32)(dst & src) != 0`.
    Jset,
}

/// The supported eBPF subset, decoded from the kernel encoding (see
/// [`opcode`]).
#[derive(Debug, Clone, PartialEq)]
// register fields (dst/src/imm/offset) are consumed by state tracking (v0.2)
pub enum BpfInsn {
    MovImm {
        dst: u8,
        imm: i32,
    },
    MovReg {
        dst: u8,
        src: u8,
    },
    /// `BPF_ALU | BPF_MOV | BPF_K` (#136): `wDST = IMM`, zero-extended
    /// into the 64-bit register like every ALU32 op.
    Mov32Imm {
        dst: u8,
        imm: i32,
    },
    /// `BPF_ALU | BPF_MOV | BPF_X` (#136): `wDST = wSRC`, zero-extended.
    Mov32Reg {
        dst: u8,
        src: u8,
    },
    /// ALU64 MUL with the HMUL selector in `off` (kernel `c9ec5e4256c1`):
    /// `off == 0` is the low half, 1 the unsigned high half (UHMUL),
    /// 2 the signed high half (SHMUL). ALU32 MUL must keep `off == 0`.
    MulImm {
        dst: u8,
        imm: i32,
        high: MulHigh,
    },
    MulReg {
        dst: u8,
        src: u8,
        high: MulHigh,
    },
    DivImm {
        dst: u8,
        imm: i32,
    },
    DivReg {
        dst: u8,
        src: u8,
    },
    ModImm {
        dst: u8,
        imm: i32,
    },
    ModReg {
        dst: u8,
        src: u8,
    },
    Neg {
        dst: u8,
    },
    Mul32Imm {
        dst: u8,
        imm: i32,
    },
    Mul32Reg {
        dst: u8,
        src: u8,
    },
    Div32Imm {
        dst: u8,
        imm: i32,
    },
    Div32Reg {
        dst: u8,
        src: u8,
    },
    Mod32Imm {
        dst: u8,
        imm: i32,
    },
    Mod32Reg {
        dst: u8,
        src: u8,
    },
    Neg32 {
        dst: u8,
    },
    // ALU64
    AddImm {
        dst: u8,
        imm: i32,
    },
    AddReg {
        dst: u8,
        src: u8,
    },
    SubImm {
        dst: u8,
        imm: i32,
    },
    SubReg {
        dst: u8,
        src: u8,
    },
    AndImm {
        dst: u8,
        imm: i32,
    },
    AndReg {
        dst: u8,
        src: u8,
    },
    OrImm {
        dst: u8,
        imm: i32,
    },
    OrReg {
        dst: u8,
        src: u8,
    },
    XorImm {
        dst: u8,
        imm: i32,
    },
    XorReg {
        dst: u8,
        src: u8,
    },
    LshImm {
        dst: u8,
        imm: i32,
    },
    LshReg {
        dst: u8,
        src: u8,
    },
    RshImm {
        dst: u8,
        imm: i32,
    },
    RshReg {
        dst: u8,
        src: u8,
    },
    ArshImm {
        dst: u8,
        imm: i32,
    },
    ArshReg {
        dst: u8,
        src: u8,
    },
    // ALU32 (#39): truncating, zero-extended forms of every ALU op
    Add32Imm {
        dst: u8,
        imm: i32,
    },
    Add32Reg {
        dst: u8,
        src: u8,
    },
    Sub32Imm {
        dst: u8,
        imm: i32,
    },
    Sub32Reg {
        dst: u8,
        src: u8,
    },
    And32Imm {
        dst: u8,
        imm: i32,
    },
    And32Reg {
        dst: u8,
        src: u8,
    },
    Or32Imm {
        dst: u8,
        imm: i32,
    },
    Or32Reg {
        dst: u8,
        src: u8,
    },
    Xor32Imm {
        dst: u8,
        imm: i32,
    },
    Xor32Reg {
        dst: u8,
        src: u8,
    },
    Lsh32Imm {
        dst: u8,
        imm: i32,
    },
    Lsh32Reg {
        dst: u8,
        src: u8,
    },
    Rsh32Imm {
        dst: u8,
        imm: i32,
    },
    Rsh32Reg {
        dst: u8,
        src: u8,
    },
    Arsh32Imm {
        dst: u8,
        imm: i32,
    },
    Arsh32Reg {
        dst: u8,
        src: u8,
    },
    // Memory access through a base register (any register; the
    // verifier requires a stack pointer base, #87). `base` is the
    // kernel's src_reg for loads and dst_reg for stores. `size` is the
    // access width; `sign_extend` marks the sign-extending LDX|MEMSX
    // forms (#100). 32-bit and narrower loads zero-extend into the
    // 64-bit destination (or sign-extend for MEMSX).
    LdMem {
        dst: u8,
        base: u8,
        offset: i16,
        size: MemSize,
        sign_extend: bool,
    },
    StMem {
        src: u8,
        base: u8,
        offset: i16,
        size: MemSize,
    },
    /// `BPF_ST`: store an immediate to memory (#100).
    StMemImm {
        imm: i32,
        base: u8,
        offset: i16,
        size: MemSize,
    },
    // BPF_LD|BPF_DW|BPF_IMM (ldimm64, #89): two 8-byte slots in the
    // kernel encoding, decoded as TWO entries — the real instruction
    // plus a transparent `LdImm64Second` marker so every pc-relative
    // offset stays in kernel slot units (branch targets count both
    // slots; jumping into the marker is rejected like the kernel's
    // "jump into the middle of ldimm64 insn").
    LdImm64 {
        dst: u8,
        imm: u64,
    },
    /// `BPF_PSEUDO_MAP_FD`: `key_size`/`value_size` are filled at load
    /// time from the map registry (decode yields 0).
    LdMapFd {
        dst: u8,
        fd: u32,
        key_size: u32,
        value_size: u32,
        /// The kernel map type (0 = ARRAY, 1 = RINGBUF), filled at
        /// load time from the fd (#101).
        map_type: u8,
    },
    /// `BPF_PSEUDO_MAP_VALUE`: second-slot imm is the offset into the
    /// value; sizes filled at load time.
    LdMapValue {
        dst: u8,
        fd: u32,
        offset: u32,
        key_size: u32,
        value_size: u32,
    },
    /// `BPF_PSEUDO_FUNC` (src_reg = 4): the address of a static
    /// subprogram, the kernel's PTR_TO_FUNC. `offset` is the raw
    /// pc-relative imm: the target is `pc + 1 + offset` (kernel slot
    /// units, like `CallSub`), resolved and validated by the cfg pass.
    /// The kernel's check_ld_imm rejects a callback that names the main
    /// program; its BTF func_info / static-linkage checks are not
    /// modelled here (there is no BTF). The second slot is the
    /// transparent `LdImm64Second` marker.
    LdPseudoFunc {
        dst: u8,
        offset: i32,
    },
    /// The second slot of a decoded ldimm64 — never executed; jumps
    /// into it are rejected by the CFG checks. Carries the slot's imm
    /// (the high 32 bits of a plain constant, or the value offset for
    /// BPF_PSEUDO_MAP_VALUE) so the pair roundtrips through the
    /// encoder (#89).
    LdImm64Second {
        imm_hi: u32,
    },
    // compares: equality, unsigned family, signed family (#39)
    Jeq {
        dst: u8,
        src: u8,
        offset: i16,
    },
    Jne {
        dst: u8,
        src: u8,
        offset: i16,
    },
    Jgt {
        dst: u8,
        src: u8,
        offset: i16,
    },
    Jge {
        dst: u8,
        src: u8,
        offset: i16,
    },
    Jlt {
        dst: u8,
        src: u8,
        offset: i16,
    },
    Jle {
        dst: u8,
        src: u8,
        offset: i16,
    },
    Jsgt {
        dst: u8,
        src: u8,
        offset: i16,
    },
    Jsge {
        dst: u8,
        src: u8,
        offset: i16,
    },
    Jslt {
        dst: u8,
        src: u8,
        offset: i16,
    },
    Jsle {
        dst: u8,
        src: u8,
        offset: i16,
    },
    // immediate forms of every compare (BPF_J*_K, #57)
    JeqImm {
        dst: u8,
        imm: i32,
        offset: i16,
    },
    JneImm {
        dst: u8,
        imm: i32,
        offset: i16,
    },
    JgtImm {
        dst: u8,
        imm: i32,
        offset: i16,
    },
    JgeImm {
        dst: u8,
        imm: i32,
        offset: i16,
    },
    JltImm {
        dst: u8,
        imm: i32,
        offset: i16,
    },
    JleImm {
        dst: u8,
        imm: i32,
        offset: i16,
    },
    JsgtImm {
        dst: u8,
        imm: i32,
        offset: i16,
    },
    JsgeImm {
        dst: u8,
        imm: i32,
        offset: i16,
    },
    JsltImm {
        dst: u8,
        imm: i32,
        offset: i16,
    },
    JsleImm {
        dst: u8,
        imm: i32,
        offset: i16,
    },
    Jmp {
        offset: i16,
    },
    /// `BPF_JMP | BPF_JSET` (#136): `if (DST & SRC) != 0 goto off`.
    Jset {
        dst: u8,
        src: u8,
        offset: i16,
    },
    JsetImm {
        dst: u8,
        imm: i32,
        offset: i16,
    },
    /// `BPF_JMP32` (#136): the comparison uses the low 32 bits of both
    /// operands; the model keeps both successors (no refinement), which
    /// is sound and matches the kernel's zero-extending compare.
    Jmp32 {
        dst: u8,
        /// The register operand of the BPF_X form.
        src: Option<u8>,
        /// The immediate operand of the BPF_K form.
        imm: Option<i32>,
        offset: i16,
        op: Jmp32Op,
    },
    /// `BPF_STX | BPF_ATOMIC` (#133): `[dst + off] op= src` with the
    /// optional fetch (`r0 = old`) and the cmpxchg form (`r0` is the
    /// comparand and receives the old value).
    Atomic {
        dst: u8,
        src: u8,
        offset: i16,
        size: MemSize,
        op: AtomicOp,
        fetch: bool,
    },
    /// `BPF_LD | BPF_ABS` (#136): `r0 = *(size *)(packet + imm)`.
    LdAbs {
        size: MemSize,
        imm: i32,
    },
    /// `BPF_LD | BPF_IND` (#136): `r0 = *(size *)(packet + rSRC + imm)`.
    LdInd {
        src: u8,
        size: MemSize,
        imm: i32,
    },
    Call {
        imm: i32,
    },
    /// `BPF_PSEUDO_CALL`: a call to a subprogram (the kernel's
    /// BPF-to-BPF calls, #100). `offset` is the pc-relative imm; the
    /// absolute target is `pc + 1 + offset`, resolved by the cfg pass,
    /// which also checks it is a subprogram entry.
    CallSub {
        offset: i32,
    },
    /// `BPF_PSEUDO_KFUNC_CALL`: a call to a kernel function resolved
    /// by its BTF id (#101). The mini has no BTF support, so the
    /// verification rejects every kfunc call ("unknown kfunc") — a
    /// documented gap; the kernel resolves the BTF id and validates
    /// the kfunc's arguments and return.
    CallKfunc {
        btf_id: i32,
    },
    Exit,
    /// `BPF_JMP | BPF_JCOND` with `src_reg = BPF_UNWIND_GOTO` (#169):
    /// taken to `offset` when the preceding subprog call left through
    /// `unwind_exit`; otherwise control falls through to the next
    /// instruction.
    UnwindGoto {
        offset: i16,
    },
    /// `BPF_JMP | BPF_EXIT` with `src_reg = BPF_UNWIND_EXIT` (#169):
    /// returns from the current subprogram with the unwind flag set so
    /// the caller's `unwind_goto` (or its caller) receives the path.
    UnwindExit,
}

impl BpfInsn {
    /// Whether this instruction forks into a taken branch and a
    /// fall-through successor (all compare opcodes, register and
    /// immediate forms).
    pub(crate) fn is_conditional_branch(&self) -> bool {
        matches!(
            self,
            BpfInsn::Jeq { .. }
                | BpfInsn::Jne { .. }
                | BpfInsn::Jgt { .. }
                | BpfInsn::Jge { .. }
                | BpfInsn::Jlt { .. }
                | BpfInsn::Jle { .. }
                | BpfInsn::Jsgt { .. }
                | BpfInsn::Jsge { .. }
                | BpfInsn::Jslt { .. }
                | BpfInsn::Jsle { .. }
                | BpfInsn::JeqImm { .. }
                | BpfInsn::JneImm { .. }
                | BpfInsn::JgtImm { .. }
                | BpfInsn::JgeImm { .. }
                | BpfInsn::JltImm { .. }
                | BpfInsn::JleImm { .. }
                | BpfInsn::JsgtImm { .. }
                | BpfInsn::JsgeImm { .. }
                | BpfInsn::JsltImm { .. }
                | BpfInsn::JsleImm { .. }
                | BpfInsn::Jset { .. }
                | BpfInsn::JsetImm { .. }
                | BpfInsn::Jmp32 { .. }
        )
    }

    /// Whether this instruction is expanded by `successors()` instead of
    /// `step()`: terminal (exit), unconditional jumps and comparisons.
    pub(crate) fn is_control_flow(&self) -> bool {
        matches!(
            self,
            BpfInsn::Exit | BpfInsn::UnwindExit | BpfInsn::Jmp { .. } | BpfInsn::UnwindGoto { .. }
        ) || self.is_conditional_branch()
    }

    /// The decoded branch displacement of a conditional jump, if any.
    ///
    /// An `offset == 0` conditional branch has its taken and fall-through
    /// successors at the same pc (`path=0` in the kernel log); callers that
    /// infer which successor ran from control flow alone cannot do so.
    pub(crate) fn branch_offset(&self) -> i16 {
        match self {
            BpfInsn::Jeq { offset, .. }
            | BpfInsn::Jne { offset, .. }
            | BpfInsn::Jgt { offset, .. }
            | BpfInsn::Jge { offset, .. }
            | BpfInsn::Jlt { offset, .. }
            | BpfInsn::Jle { offset, .. }
            | BpfInsn::Jsgt { offset, .. }
            | BpfInsn::Jsge { offset, .. }
            | BpfInsn::Jslt { offset, .. }
            | BpfInsn::Jsle { offset, .. }
            | BpfInsn::JeqImm { offset, .. }
            | BpfInsn::JneImm { offset, .. }
            | BpfInsn::JgtImm { offset, .. }
            | BpfInsn::JgeImm { offset, .. }
            | BpfInsn::JltImm { offset, .. }
            | BpfInsn::JleImm { offset, .. }
            | BpfInsn::JsgtImm { offset, .. }
            | BpfInsn::JsgeImm { offset, .. }
            | BpfInsn::JsltImm { offset, .. }
            | BpfInsn::JsleImm { offset, .. }
            | BpfInsn::Jset { offset, .. }
            | BpfInsn::JsetImm { offset, .. }
            | BpfInsn::Jmp32 { offset, .. } => *offset,
            _ => 0,
        }
    }
}

/// A decode-level rejection, mirroring the kernel's instruction checks
/// (`bpf_opcode_in_insntable` + `check_insn_fields` in verifier.c).
/// Decode failures are program rejections — never internal errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeError {
    /// The opcode is not in the kernel's instruction table.
    UnknownOpcode { op: u8 },
    /// A valid kernel opcode this verifier does not implement yet.
    Unsupported { op: u8, reason: &'static str },
    /// A register field names a register above R10 (kernel: "R%d is invalid").
    InvalidRegister { reg: u8 },
    /// Non-zero reserved fields (kernel's check_*_fields messages).
    ReservedFields { message: &'static str },
    /// A raw instruction slot is not the kernel's fixed 8-byte size.
    InvalidInstructionLength { actual: usize },
    /// A `BPF_LD|BPF_DW|BPF_IMM` first slot without its second slot
    /// (kernel: "invalid bpf_ldimm64 insn").
    LdImm64Truncated,
    /// `BPF_DIV`/`BPF_MOD` with an immediate zero divisor (kernel:
    /// "div by zero" in check_alu_op).
    DivisionByZero,
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DecodeError::UnknownOpcode { op } => write!(f, "unknown opcode {:#04x}", op),
            DecodeError::Unsupported { op, reason } => {
                write!(f, "unsupported instruction {:#04x}: {}", op, reason)
            }
            DecodeError::InvalidRegister { reg } => write!(f, "R{} is invalid", reg),
            DecodeError::ReservedFields { message } => f.write_str(message),
            DecodeError::InvalidInstructionLength { actual } => {
                write!(
                    f,
                    "invalid instruction length: expected 8 bytes, got {actual}"
                )
            }
            DecodeError::LdImm64Truncated => {
                write!(f, "invalid bpf_ldimm64 insn (missing second slot)")
            }
            DecodeError::DivisionByZero => write!(f, "div by zero"),
        }
    }
}

/// Is `op` one of the supported ALU/ALU64/MOV opcodes (all BPF_ALU and
/// BPF_ALU64 forms this verifier implements)?
fn is_supported_alu(op: u8) -> bool {
    matches!(
        op,
        opcode::MOV_IMM
            | opcode::MOV_REG
            | opcode::MOV32_IMM
            | opcode::MOV32_REG
            | opcode::ADD_IMM
            | opcode::ADD_REG
            | opcode::SUB_IMM
            | opcode::SUB_REG
            | opcode::AND_IMM
            | opcode::AND_REG
            | opcode::OR_IMM
            | opcode::OR_REG
            | opcode::XOR_IMM
            | opcode::XOR_REG
            | opcode::LSH_IMM
            | opcode::LSH_REG
            | opcode::RSH_IMM
            | opcode::RSH_REG
            | opcode::ARSH_IMM
            | opcode::ARSH_REG
            | opcode::ADD32_IMM
            | opcode::ADD32_REG
            | opcode::SUB32_IMM
            | opcode::SUB32_REG
            | opcode::AND32_IMM
            | opcode::AND32_REG
            | opcode::OR32_IMM
            | opcode::OR32_REG
            | opcode::XOR32_IMM
            | opcode::XOR32_REG
            | opcode::LSH32_IMM
            | opcode::LSH32_REG
            | opcode::RSH32_IMM
            | opcode::RSH32_REG
            | opcode::ARSH32_IMM
            | opcode::ARSH32_REG
            | opcode::MUL_IMM
            | opcode::MUL_REG
            | opcode::DIV_IMM
            | opcode::DIV_REG
            | opcode::MOD_IMM
            | opcode::MOD_REG
            | opcode::NEG
            | opcode::MUL32_IMM
            | opcode::MUL32_REG
            | opcode::DIV32_IMM
            | opcode::DIV32_REG
            | opcode::MOD32_IMM
            | opcode::MOD32_REG
            | opcode::NEG32
    )
}

/// Reason for rejecting a valid kernel opcode that this verifier does
/// not implement yet. `None` means the opcode is not in the kernel's
/// instruction table at all (`unknown opcode`).
///
/// LD/ST/LDX/STX memory forms of every width, LD_ABS/LD_IND, MOV32,
/// JMP32 compares and JSET, ALU64 HMUL and STX|ATOMIC W/DW are decoded
/// before this fallback, so only the remaining kernel opcodes listed
/// here are reported as unsupported.
fn unsupported_reason(op: u8) -> Option<&'static str> {
    match op {
        // BPF_STX | BPF_ATOMIC with H/B width (#133 decodes W/DW only)
        0xcb | 0xd3 => Some("BPF_ATOMIC B/H forms are not implemented"),
        // BPF_JMP32 unconditional jump (#136 decodes the compares and JSET)
        0x06 => Some("BPF_JMP32 JA is not implemented"),
        // BPF_ALU/BPF_ALU64 | BPF_END: ALU TO_LE/TO_BE and ALU64 TO_LE
        0xd4 | 0xdc | 0xd7 => Some("BPF_END is not implemented"),
        // BPF_JMP | BPF_JA with the BPF_X source bit
        0x0d => Some("indirect jumps (BPF_JA|BPF_X) are not implemented"),
        _ => None,
    }
}

/// Decode one 8-byte instruction from raw bytecode (kernel `struct
/// bpf_insn` layout: `[code, (src_reg << 4 | dst_reg), off_le16, imm_le32]`).
///
/// The checks mirror the kernel's order: register range first ("R%d is
/// invalid"), then opcode validity ("unknown opcode"), then reserved
/// fields (check_insn_fields, "BPF_* uses reserved fields"). Valid
/// kernel opcodes the verifier does not implement are rejected as
/// unsupported.
pub fn parse_insn(bytes: &[u8]) -> Result<BpfInsn, DecodeError> {
    if bytes.len() != 8 {
        return Err(DecodeError::InvalidInstructionLength {
            actual: bytes.len(),
        });
    }

    let op = bytes[0];
    let regs = bytes[1];
    let dst = regs & 0x0F;
    let src = (regs >> 4) & 0x0F;
    let offset = i16::from_le_bytes([bytes[2], bytes[3]]);
    let imm = i32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);

    // the kernel's register-range pass rejects R11..R15 before the
    // opcode checks (verifier.c: "R%d is invalid")
    if dst > 10 {
        return Err(DecodeError::InvalidRegister { reg: dst });
    }
    if src > 10 {
        return Err(DecodeError::InvalidRegister { reg: src });
    }

    match op {
        // ALU / ALU64 / MOV — field rules mirror check_alu_fields:
        // BPF_X requires imm == 0, BPF_K requires src_reg == 0, and
        // off is reserved except for the ALU64 MUL HMUL selector; the
        // kernel's other off hints (MOV subreg widths/casts, DIV/MOD
        // signedness) are not modelled here
        _ if is_supported_alu(op) => {
            let is_x = op & 0x08 != 0; // the kernel's BPF_SRC bit
            // ALU64 MUL carries the HMUL selector in `off` (kernel
            // c9ec5e4256c1); every other ALU op requires off == 0 and
            // ALU32 MUL keeps the field reserved.
            let mul64 = matches!(op, opcode::MUL_IMM | opcode::MUL_REG);
            let high = if mul64 {
                MulHigh::from_off(offset)
            } else if offset == 0 {
                Some(MulHigh::Low)
            } else {
                None
            };
            // BPF_NEG has no source operand and reserves src_reg, off
            // and imm (kernel check_alu_fields: BPF_SRC == BPF_K,
            // src_reg == 0, off == 0, imm == 0).
            let neg = matches!(op, opcode::NEG | opcode::NEG32);
            if (is_x && imm != 0) || (!is_x && src != 0) || high.is_none() || (neg && imm != 0) {
                let message = if neg {
                    "BPF_NEG uses reserved fields"
                } else if op == opcode::MOV_IMM || op == opcode::MOV_REG {
                    "BPF_MOV uses reserved fields"
                } else {
                    "BPF_ALU uses reserved fields"
                };
                return Err(DecodeError::ReservedFields { message });
            }
            if matches!(
                op,
                opcode::DIV_IMM | opcode::MOD_IMM | opcode::DIV32_IMM | opcode::MOD32_IMM
            ) && imm == 0
            {
                return Err(DecodeError::DivisionByZero);
            }
            let high = high.expect("checked above");
            Ok(match op {
                opcode::MOV_IMM => BpfInsn::MovImm { dst, imm },
                opcode::MOV_REG => BpfInsn::MovReg { dst, src },
                opcode::MOV32_IMM => BpfInsn::Mov32Imm { dst, imm },
                opcode::MOV32_REG => BpfInsn::Mov32Reg { dst, src },
                opcode::ADD_IMM => BpfInsn::AddImm { dst, imm },
                opcode::ADD_REG => BpfInsn::AddReg { dst, src },
                opcode::SUB_IMM => BpfInsn::SubImm { dst, imm },
                opcode::SUB_REG => BpfInsn::SubReg { dst, src },
                opcode::AND_IMM => BpfInsn::AndImm { dst, imm },
                opcode::AND_REG => BpfInsn::AndReg { dst, src },
                opcode::OR_IMM => BpfInsn::OrImm { dst, imm },
                opcode::OR_REG => BpfInsn::OrReg { dst, src },
                opcode::XOR_IMM => BpfInsn::XorImm { dst, imm },
                opcode::XOR_REG => BpfInsn::XorReg { dst, src },
                opcode::LSH_IMM => BpfInsn::LshImm { dst, imm },
                opcode::LSH_REG => BpfInsn::LshReg { dst, src },
                opcode::RSH_IMM => BpfInsn::RshImm { dst, imm },
                opcode::RSH_REG => BpfInsn::RshReg { dst, src },
                opcode::ARSH_IMM => BpfInsn::ArshImm { dst, imm },
                opcode::ARSH_REG => BpfInsn::ArshReg { dst, src },
                opcode::ADD32_IMM => BpfInsn::Add32Imm { dst, imm },
                opcode::ADD32_REG => BpfInsn::Add32Reg { dst, src },
                opcode::SUB32_IMM => BpfInsn::Sub32Imm { dst, imm },
                opcode::SUB32_REG => BpfInsn::Sub32Reg { dst, src },
                opcode::AND32_IMM => BpfInsn::And32Imm { dst, imm },
                opcode::AND32_REG => BpfInsn::And32Reg { dst, src },
                opcode::OR32_IMM => BpfInsn::Or32Imm { dst, imm },
                opcode::OR32_REG => BpfInsn::Or32Reg { dst, src },
                opcode::XOR32_IMM => BpfInsn::Xor32Imm { dst, imm },
                opcode::XOR32_REG => BpfInsn::Xor32Reg { dst, src },
                opcode::LSH32_IMM => BpfInsn::Lsh32Imm { dst, imm },
                opcode::LSH32_REG => BpfInsn::Lsh32Reg { dst, src },
                opcode::RSH32_IMM => BpfInsn::Rsh32Imm { dst, imm },
                opcode::RSH32_REG => BpfInsn::Rsh32Reg { dst, src },
                opcode::ARSH32_IMM => BpfInsn::Arsh32Imm { dst, imm },
                opcode::ARSH32_REG => BpfInsn::Arsh32Reg { dst, src },
                opcode::MUL_IMM => BpfInsn::MulImm { dst, imm, high },
                opcode::MUL_REG => BpfInsn::MulReg { dst, src, high },
                opcode::DIV_IMM => BpfInsn::DivImm { dst, imm },
                opcode::DIV_REG => BpfInsn::DivReg { dst, src },
                opcode::MOD_IMM => BpfInsn::ModImm { dst, imm },
                opcode::MOD_REG => BpfInsn::ModReg { dst, src },
                opcode::NEG => BpfInsn::Neg { dst },
                opcode::MUL32_IMM => BpfInsn::Mul32Imm { dst, imm },
                opcode::MUL32_REG => BpfInsn::Mul32Reg { dst, src },
                opcode::DIV32_IMM => BpfInsn::Div32Imm { dst, imm },
                opcode::DIV32_REG => BpfInsn::Div32Reg { dst, src },
                opcode::MOD32_IMM => BpfInsn::Mod32Imm { dst, imm },
                opcode::MOD32_REG => BpfInsn::Mod32Reg { dst, src },
                opcode::NEG32 => BpfInsn::Neg32 { dst },
                _ => unreachable!("is_supported_alu covered the opcode"),
            })
        }
        // conditional compares — BPF_J*_X (imm reserved) and BPF_J*_K
        // (src_reg reserved, #57): mirrors check_jmp_fields
        opcode::JEQ
        | opcode::JNE
        | opcode::JGT
        | opcode::JGE
        | opcode::JLT
        | opcode::JLE
        | opcode::JSGT
        | opcode::JSGE
        | opcode::JSLT
        | opcode::JSLE
        | opcode::JEQ_IMM
        | opcode::JNE_IMM
        | opcode::JGT_IMM
        | opcode::JGE_IMM
        | opcode::JLT_IMM
        | opcode::JLE_IMM
        | opcode::JSGT_IMM
        | opcode::JSGE_IMM
        | opcode::JSLT_IMM
        | opcode::JSLE_IMM => {
            let is_x = op & 0x08 != 0; // the kernel's BPF_SRC bit
            if (is_x && imm != 0) || (!is_x && src != 0) {
                return Err(DecodeError::ReservedFields {
                    message: "BPF_JMP uses reserved fields",
                });
            }
            Ok(match op {
                opcode::JEQ => BpfInsn::Jeq { dst, src, offset },
                opcode::JNE => BpfInsn::Jne { dst, src, offset },
                opcode::JGT => BpfInsn::Jgt { dst, src, offset },
                opcode::JGE => BpfInsn::Jge { dst, src, offset },
                opcode::JLT => BpfInsn::Jlt { dst, src, offset },
                opcode::JLE => BpfInsn::Jle { dst, src, offset },
                opcode::JSGT => BpfInsn::Jsgt { dst, src, offset },
                opcode::JSGE => BpfInsn::Jsge { dst, src, offset },
                opcode::JSLT => BpfInsn::Jslt { dst, src, offset },
                opcode::JSLE => BpfInsn::Jsle { dst, src, offset },
                opcode::JEQ_IMM => BpfInsn::JeqImm { dst, imm, offset },
                opcode::JNE_IMM => BpfInsn::JneImm { dst, imm, offset },
                opcode::JGT_IMM => BpfInsn::JgtImm { dst, imm, offset },
                opcode::JGE_IMM => BpfInsn::JgeImm { dst, imm, offset },
                opcode::JLT_IMM => BpfInsn::JltImm { dst, imm, offset },
                opcode::JLE_IMM => BpfInsn::JleImm { dst, imm, offset },
                opcode::JSGT_IMM => BpfInsn::JsgtImm { dst, imm, offset },
                opcode::JSGE_IMM => BpfInsn::JsgeImm { dst, imm, offset },
                opcode::JSLT_IMM => BpfInsn::JsltImm { dst, imm, offset },
                opcode::JSLE_IMM => BpfInsn::JsleImm { dst, imm, offset },
                _ => unreachable!("compare opcode matched above"),
            })
        }
        // BPF_JMP|BPF_JSET (#136): register and immediate forms
        opcode::JSET | opcode::JSET_IMM => {
            let is_x = op & 0x08 != 0;
            if (is_x && imm != 0) || (!is_x && src != 0) {
                return Err(DecodeError::ReservedFields {
                    message: "BPF_JMP uses reserved fields",
                });
            }
            Ok(if is_x {
                BpfInsn::Jset { dst, src, offset }
            } else {
                BpfInsn::JsetImm { dst, imm, offset }
            })
        }
        // BPF_JMP32 (#136): the 32-bit compare forms and JSET (the
        // low-32-bit bit-test form, opcode 0x46/0x4e).
        opcode::JMP32_JSET
        | opcode::JMP32_JSET_IMM
        | opcode::JMP32_JEQ
        | opcode::JMP32_JNE
        | opcode::JMP32_JGT
        | opcode::JMP32_JGE
        | opcode::JMP32_JLT
        | opcode::JMP32_JLE
        | opcode::JMP32_JSGT
        | opcode::JMP32_JSGE
        | opcode::JMP32_JSLT
        | opcode::JMP32_JSLE
        | opcode::JMP32_JEQ_IMM
        | opcode::JMP32_JNE_IMM
        | opcode::JMP32_JGT_IMM
        | opcode::JMP32_JGE_IMM
        | opcode::JMP32_JLT_IMM
        | opcode::JMP32_JLE_IMM
        | opcode::JMP32_JSGT_IMM
        | opcode::JMP32_JSGE_IMM
        | opcode::JMP32_JSLT_IMM
        | opcode::JMP32_JSLE_IMM => {
            let is_x = op & 0x08 != 0;
            if (is_x && imm != 0) || (!is_x && src != 0) {
                return Err(DecodeError::ReservedFields {
                    message: "BPF_JMP32 uses reserved fields",
                });
            }
            let jop = match op & 0xf0 {
                0x10 => Jmp32Op::Eq,
                0x20 => Jmp32Op::Gt,
                0x40 => Jmp32Op::Jset,
                0x30 => Jmp32Op::Ge,
                0x50 => Jmp32Op::Ne,
                0x60 => Jmp32Op::Sgt,
                0x70 => Jmp32Op::Sge,
                0xa0 => Jmp32Op::Lt,
                0xb0 => Jmp32Op::Le,
                0xc0 => Jmp32Op::Slt,
                0xd0 => Jmp32Op::Sle,
                _ => unreachable!("the JMP32 opcode list covers these"),
            };
            Ok(BpfInsn::Jmp32 {
                dst,
                src: is_x.then_some(src),
                imm: (!is_x).then_some(imm),
                offset,
                op: jop,
            })
        }
        // BPF_LD|BPF_ABS / BPF_IND (#136): the legacy packet loads.
        // dst_reg must be R0 and off is reserved; ABS reserves src_reg,
        // IND uses it as the index register (kernel check_insn_fields:
        // "BPF_LD_[ABS|IND] uses reserved fields").
        op @ (opcode::LD_ABS
        | opcode::LD_ABS_H
        | opcode::LD_ABS_B
        | opcode::LD_IND
        | opcode::LD_IND_H
        | opcode::LD_IND_B) => {
            let abs = op < 0x40;
            if dst != 0 || offset != 0 || (abs && src != 0) {
                return Err(DecodeError::ReservedFields {
                    message: "BPF_LD_[ABS|IND] uses reserved fields",
                });
            }
            let size = match (op >> 3) & 0x3 {
                0x0 => MemSize::W,
                0x1 => MemSize::H,
                0x2 => MemSize::B,
                _ => MemSize::DW,
            };
            if abs {
                Ok(BpfInsn::LdAbs { size, imm })
            } else {
                Ok(BpfInsn::LdInd { src, size, imm })
            }
        }
        // BPF_JA: src_reg, dst_reg and imm are reserved (check_jmp_fields)
        opcode::JMP => {
            if src != 0 || dst != 0 || imm != 0 {
                return Err(DecodeError::ReservedFields {
                    message: "BPF_JA uses reserved fields",
                });
            }
            Ok(BpfInsn::Jmp { offset })
        }
        // BPF_CALL: dst_reg must be R0 and off must be 0. src_reg 0 is a
        // helper call (imm = helper id, kernel convention); 1 and 2 are
        // BPF_PSEUDO_CALL / BPF_PSEUDO_KFUNC_CALL, decoded as subprogram
        // and kfunc calls (#100/#101).
        opcode::CALL => {
            if dst != 0 || offset != 0 {
                return Err(DecodeError::ReservedFields {
                    message: "BPF_CALL uses reserved fields",
                });
            }
            match src {
                0 => Ok(BpfInsn::Call { imm }),
                1 => Ok(BpfInsn::CallSub { offset: imm }),
                2 => Ok(BpfInsn::CallKfunc { btf_id: imm }),
                _ => Err(DecodeError::ReservedFields {
                    message: "BPF_CALL uses reserved fields",
                }),
            }
        }
        // BPF_EXIT and its unwind form (#169): dst_reg, imm and the
        // source form are reserved; src_reg selects exit/unwind_exit
        // (cancel_exit is verifier-internal and rejected here).
        op if (op & 0x07 == 0x05 || op & 0x07 == 0x06) && op & 0xf0 == 0x90 => {
            if op != opcode::EXIT || src > opcode::UNWIND_EXIT || dst != 0 || imm != 0 {
                return Err(DecodeError::ReservedFields {
                    message: "BPF_EXIT uses reserved fields",
                });
            }
            Ok(if src == opcode::UNWIND_EXIT {
                BpfInsn::UnwindExit
            } else {
                BpfInsn::Exit
            })
        }
        // BPF_JMP | BPF_JCOND (#169): dst_reg and imm are reserved; the
        // offset is the branch target and src_reg selects the kind.
        // BPF_JMP32 | BPF_JCOND is verifier-internal (cancel_goto / the
        // 32-bit verifier-added unwind_goto), never a user instruction.
        op if (op & 0x07 == 0x05 || op & 0x07 == 0x06) && op & 0xf0 == 0xe0 => {
            if op != opcode::JCOND || src > opcode::UNWIND_GOTO || dst != 0 || imm != 0 {
                return Err(DecodeError::ReservedFields {
                    message: "BPF_JCOND uses reserved fields",
                });
            }
            match src {
                opcode::MAY_GOTO => Err(DecodeError::Unsupported {
                    op,
                    reason: "BPF_MAY_GOTO is not implemented",
                }),
                opcode::UNWIND_GOTO => Ok(BpfInsn::UnwindGoto { offset }),
                _ => unreachable!("the selector range was checked above"),
            }
        }
        // ldimm64 is two slots: the first slot alone is truncated. The
        // full two-slot decode happens in `parse_ldimm64` (driven by the
        // program loader, which owns the chunk stream).
        opcode::LD_IMM64 => Err(DecodeError::LdImm64Truncated),
        // BPF_LDX|BPF_MEM (0x60) / BPF_LDX|BPF_MEMSX (0x80) — loads of
        // every width (#100); BPF_STX|BPF_MEM stores a register,
        // BPF_ST|BPF_MEM stores an immediate. The low 3 bits carry the
        // access class (1 = LDX, 2 = ST, 3 = STX), bits 3-4 the size.
        // BPF_MEMSX only exists for B/H/W sizes: LDX|MEMSX|DW (0x99) is
        // not in the kernel instruction table ("unknown opcode 99"), so
        // it falls through to the unknown-opcode arm.
        op if (op & 0xe0 == 0x60 && (1..=3).contains(&(op & 0x07)))
            || (op & 0xe0 == 0x80 && op & 0x07 == 0x01 && op & 0x18 != 0x18) =>
        {
            let size = match (op >> 3) & 0x3 {
                0x0 => MemSize::W,
                0x1 => MemSize::H,
                0x2 => MemSize::B,
                _ => MemSize::DW,
            };
            if imm != 0 && op & 0x07 != 0x02 {
                return Err(DecodeError::ReservedFields {
                    message: "memory access uses reserved fields",
                });
            }
            let sign_extend = op & 0xe0 == 0x80;
            match op & 0x07 {
                0x01 => Ok(BpfInsn::LdMem {
                    dst,
                    base: src,
                    offset,
                    size,
                    sign_extend,
                }),
                // BPF_ST stores an immediate; src_reg is reserved
                // (kernel check_insn_fields: src_reg == BPF_REG_0).
                0x02 => {
                    if src != 0 {
                        return Err(DecodeError::ReservedFields {
                            message: "BPF_ST uses reserved fields",
                        });
                    }
                    Ok(BpfInsn::StMemImm {
                        imm,
                        base: dst,
                        offset,
                        size,
                    })
                }
                0x03 => Ok(BpfInsn::StMem {
                    src,
                    base: dst,
                    offset,
                    size,
                }),
                _ => Err(DecodeError::Unsupported {
                    op,
                    reason: "memory access with an unsupported modifier",
                }),
            }
        }
        // STX | ATOMIC (#133)
        op @ (opcode::ATOMIC_W | opcode::ATOMIC_DW) => {
            // dst is the base pointer; src the operand. `imm` carries
            // the operation (high nibble) and BPF_FETCH (bit 0); the
            // other bits are reserved (kernel check_atomic).
            let size = if op == opcode::ATOMIC_W {
                MemSize::W
            } else {
                MemSize::DW
            };
            if imm & 0x0e != 0 {
                return Err(DecodeError::ReservedFields {
                    message: "BPF_ATOMIC uses reserved fields",
                });
            }
            let Some(atomic_op) = AtomicOp::from_imm(imm) else {
                return Err(DecodeError::Unsupported {
                    op,
                    reason: "unknown atomic operation",
                });
            };
            let fetch = imm & opcode::FETCH != 0;
            if atomic_op.requires_fetch() && !fetch {
                return Err(DecodeError::ReservedFields {
                    message: "BPF_ATOMIC uses reserved fields",
                });
            }
            Ok(BpfInsn::Atomic {
                dst,
                src,
                offset,
                size,
                op: atomic_op,
                fetch,
            })
        }
        _ => {
            if let Some(reason) = unsupported_reason(op) {
                Err(DecodeError::Unsupported { op, reason })
            } else {
                Err(DecodeError::UnknownOpcode { op })
            }
        }
    }
}

/// Decode a whole program (kernel slot stream) into instructions (#89).
/// ldimm64 (0x18) consumes two slots and decodes to the instruction
/// plus a transparent `LdImm64Second` marker, so branch offsets stay in
/// kernel slot units. The first decode error stops the decode; the
/// error carries the failing slot index.
pub fn decode_program(bytes: &[u8]) -> Result<Vec<BpfInsn>, (usize, DecodeError)> {
    let mut insns = Vec::new();
    let mut idx = 0usize;
    let (chunks, remainder) = bytes.as_chunks::<8>();
    while idx < chunks.len() {
        if chunks[idx][0] == opcode::LD_IMM64 {
            let second = chunks
                .get(idx + 1)
                .ok_or((idx, DecodeError::LdImm64Truncated))?;
            insns.push(parse_ldimm64(&chunks[idx], second).map_err(|e| (idx, e))?);
            insns.push(BpfInsn::LdImm64Second {
                imm_hi: u32::from_le_bytes([second[4], second[5], second[6], second[7]]),
            });
            idx += 2;
        } else {
            insns.push(parse_insn(&chunks[idx]).map_err(|e| (idx, e))?);
            idx += 1;
        }
    }
    if !remainder.is_empty() {
        return Err((
            idx,
            DecodeError::InvalidInstructionLength {
                actual: remainder.len(),
            },
        ));
    }
    Ok(insns)
}

/// Decode a two-slot `BPF_LD|BPF_DW|BPF_IMM` (ldimm64, #89). `first` is
/// the instruction slot, `second` its 64-bit continuation. The pseudo
/// classes (kernel `BPF_PSEUDO_*` in `src_reg`) select the meaning:
/// 0 = plain 64-bit constant, 1 = `BPF_PSEUDO_MAP_FD`, 2 =
/// `BPF_PSEUDO_MAP_VALUE` (second-slot imm = offset into the value).
/// The map fd forms carry `key_size`/`value_size` filled by the program
/// loader from the map registry (decode yields 0).
pub fn parse_ldimm64(first: &[u8], second: &[u8]) -> Result<BpfInsn, DecodeError> {
    if first.len() != 8 {
        return Err(DecodeError::InvalidInstructionLength {
            actual: first.len(),
        });
    }
    if second.len() != 8 {
        return Err(DecodeError::InvalidInstructionLength {
            actual: second.len(),
        });
    }

    let regs = first[1];
    let dst = regs & 0x0F;
    let src = (regs >> 4) & 0x0F;
    let offset = i16::from_le_bytes([first[2], first[3]]);
    let imm_lo = u32::from_le_bytes([first[4], first[5], first[6], first[7]]);
    let imm_hi = u32::from_le_bytes([second[4], second[5], second[6], second[7]]);

    if dst > 10 {
        return Err(DecodeError::InvalidRegister { reg: dst });
    }
    // first slot: off is reserved; second slot: code/src/off reserved
    if offset != 0 {
        return Err(DecodeError::ReservedFields {
            message: "BPF_LD uses reserved fields",
        });
    }
    if second[0] != 0 || second[1] != 0 || i16::from_le_bytes([second[2], second[3]]) != 0 {
        return Err(DecodeError::ReservedFields {
            message: "invalid second part of bpf_ldimm64 insn",
        });
    }
    match src {
        0 => Ok(BpfInsn::LdImm64 {
            dst,
            imm: (imm_hi as u64) << 32 | imm_lo as u64,
        }),
        opcode::PSEUDO_MAP_FD => {
            if imm_hi != 0 {
                return Err(DecodeError::ReservedFields {
                    message: "BPF_PSEUDO_MAP_FD uses the second slot as a reserved field",
                });
            }
            Ok(BpfInsn::LdMapFd {
                dst,
                fd: imm_lo,
                key_size: 0,
                value_size: 0,
                map_type: 0,
            })
        }
        opcode::PSEUDO_MAP_VALUE => Ok(BpfInsn::LdMapValue {
            dst,
            fd: imm_lo,
            offset: imm_hi,
            key_size: 0,
            value_size: 0,
        }),
        // BPF_PSEUDO_FUNC: the first-slot imm is the pc-relative subprog
        // offset. The kernel's check_and_resolve_insns does NOT validate
        // the second-slot imm for this pseudo class (the UAPI documents
        // it as 0, but only the map-fd classes reject a non-zero one),
        // so a non-zero imm_hi is accepted here like the kernel does.
        opcode::PSEUDO_FUNC => Ok(BpfInsn::LdPseudoFunc {
            dst,
            offset: imm_lo as i32,
        }),
        _ => Err(DecodeError::Unsupported {
            op: 0x18,
            reason: "unknown ldimm64 pseudo class",
        }),
    }
}

/// Render a single instruction in a readable eBPF-like syntax.
pub fn disassemble(insn: &BpfInsn) -> String {
    match insn {
        BpfInsn::MovImm { dst, imm } => format!("r{} = {}", dst, imm),
        BpfInsn::LdImm64 { dst, imm } => format!("r{} = 0x{:016x}", dst, imm),
        BpfInsn::LdMapFd { dst, fd, .. } => format!("r{} = map_fd({})", dst, fd),
        BpfInsn::LdMapValue {
            dst, fd, offset, ..
        } => format!("r{} = map_value_fd({})+{}", dst, fd, offset),
        BpfInsn::LdPseudoFunc { dst, offset } => format!("r{} = func_ref {:+}", dst, offset),
        BpfInsn::LdImm64Second { imm_hi } => format!("(second slot of ldimm64, imm_hi={})", imm_hi),
        BpfInsn::MovReg { dst, src } => format!("r{} = r{}", dst, src),
        BpfInsn::Mov32Imm { dst, imm } => format!("w{} = {}", dst, imm),
        BpfInsn::Mov32Reg { dst, src } => format!("w{} = r{}", dst, src),
        BpfInsn::Jset { dst, src, offset } => {
            format!("if r{} & r{} goto {:+}", dst, src, offset)
        }
        BpfInsn::JsetImm { dst, imm, offset } => {
            format!("if r{} & {} goto {:+}", dst, imm, offset)
        }
        BpfInsn::Jmp32 {
            dst,
            src,
            imm,
            offset,
            op,
        } => {
            let cmp = format!("{op:?}").to_lowercase();
            match (src, imm) {
                (Some(s), _) => format!("if w{dst} {cmp} w{s} goto {offset:+}"),
                (_, Some(i)) => format!("if w{dst} {cmp} {i} goto {offset:+}"),
                _ => unreachable!("a JMP32 carries one operand"),
            }
        }
        BpfInsn::Atomic {
            dst,
            src,
            offset,
            size,
            op,
            fetch,
        } => format!(
            "[r{}{:+}] {op:?}{} {size:?} <- r{}",
            dst,
            offset,
            if *fetch { "(fetch)" } else { "" },
            src
        ),
        BpfInsn::LdAbs { size, imm } => format!("r0 = *(packet+{imm}) ({size:?})"),
        BpfInsn::LdInd { src, size, imm } => {
            format!("r0 = *(packet+r{src}+{imm}) ({size:?})")
        }
        BpfInsn::AddImm { dst, imm } => format!("r{} += {}", dst, imm),
        BpfInsn::AddReg { dst, src } => format!("r{} += r{}", dst, src),
        BpfInsn::SubImm { dst, imm } => format!("r{} -= {}", dst, imm),
        BpfInsn::SubReg { dst, src } => format!("r{} -= r{}", dst, src),
        BpfInsn::AndImm { dst, imm } => format!("r{} &= {}", dst, imm),
        BpfInsn::AndReg { dst, src } => format!("r{} &= r{}", dst, src),
        BpfInsn::OrImm { dst, imm } => format!("r{} |= {}", dst, imm),
        BpfInsn::OrReg { dst, src } => format!("r{} |= r{}", dst, src),
        BpfInsn::XorImm { dst, imm } => format!("r{} ^= {}", dst, imm),
        BpfInsn::XorReg { dst, src } => format!("r{} ^= r{}", dst, src),
        BpfInsn::LshImm { dst, imm } => format!("r{} <<= {}", dst, imm),
        BpfInsn::LshReg { dst, src } => format!("r{} <<= r{}", dst, src),
        BpfInsn::RshImm { dst, imm } => format!("r{} >>= {}", dst, imm),
        BpfInsn::RshReg { dst, src } => format!("r{} >>= r{}", dst, src),
        BpfInsn::ArshImm { dst, imm } => format!("r{} s>>= {}", dst, imm),
        BpfInsn::ArshReg { dst, src } => format!("r{} s>>= r{}", dst, src),
        // ALU32 forms use the kernel's w-register notation: the operation
        // is 32-bit and the result is zero-extended into the r-register
        BpfInsn::Add32Imm { dst, imm } => format!("w{} += {}", dst, imm),
        BpfInsn::Add32Reg { dst, src } => format!("w{} += r{}", dst, src),
        BpfInsn::Sub32Imm { dst, imm } => format!("w{} -= {}", dst, imm),
        BpfInsn::Sub32Reg { dst, src } => format!("w{} -= r{}", dst, src),
        BpfInsn::And32Imm { dst, imm } => format!("w{} &= {}", dst, imm),
        BpfInsn::And32Reg { dst, src } => format!("w{} &= r{}", dst, src),
        BpfInsn::Or32Imm { dst, imm } => format!("w{} |= {}", dst, imm),
        BpfInsn::Or32Reg { dst, src } => format!("w{} |= r{}", dst, src),
        BpfInsn::Xor32Imm { dst, imm } => format!("w{} ^= {}", dst, imm),
        BpfInsn::Xor32Reg { dst, src } => format!("w{} ^= r{}", dst, src),
        BpfInsn::Lsh32Imm { dst, imm } => format!("w{} <<= {}", dst, imm),
        BpfInsn::Lsh32Reg { dst, src } => format!("w{} <<= r{}", dst, src),
        BpfInsn::Rsh32Imm { dst, imm } => format!("w{} >>= {}", dst, imm),
        BpfInsn::Rsh32Reg { dst, src } => format!("w{} >>= r{}", dst, src),
        BpfInsn::Arsh32Imm { dst, imm } => format!("w{} s>>= {}", dst, imm),
        BpfInsn::Arsh32Reg { dst, src } => format!("w{} s>>= r{}", dst, src),
        BpfInsn::MulImm { dst, imm, high } => match high {
            MulHigh::Low => format!("r{} *= {}", dst, imm),
            MulHigh::UnsignedHigh => format!("r{} = uhmul(r{}, {})", dst, dst, imm),
            MulHigh::SignedHigh => format!("r{} = shmul(r{}, {})", dst, dst, imm),
        },
        BpfInsn::MulReg { dst, src, high } => match high {
            MulHigh::Low => format!("r{} *= r{}", dst, src),
            MulHigh::UnsignedHigh => format!("r{} = uhmul(r{}, r{})", dst, dst, src),
            MulHigh::SignedHigh => format!("r{} = shmul(r{}, r{})", dst, dst, src),
        },
        BpfInsn::DivImm { dst, imm } => format!("r{} /= {}", dst, imm),
        BpfInsn::DivReg { dst, src } => format!("r{} /= r{}", dst, src),
        BpfInsn::ModImm { dst, imm } => format!("r{} %= {}", dst, imm),
        BpfInsn::ModReg { dst, src } => format!("r{} %= r{}", dst, src),
        BpfInsn::Neg { dst } => format!("r{} = -r{}", dst, dst),
        BpfInsn::Mul32Imm { dst, imm } => format!("w{} *= {}", dst, imm),
        BpfInsn::Mul32Reg { dst, src } => format!("w{} *= w{}", dst, src),
        BpfInsn::Div32Imm { dst, imm } => format!("w{} /= {}", dst, imm),
        BpfInsn::Div32Reg { dst, src } => format!("w{} /= w{}", dst, src),
        BpfInsn::Mod32Imm { dst, imm } => format!("w{} %= {}", dst, imm),
        BpfInsn::Mod32Reg { dst, src } => format!("w{} %= w{}", dst, src),
        BpfInsn::Neg32 { dst } => format!("w{} = -w{}", dst, dst),
        BpfInsn::LdMem {
            dst,
            base,
            offset,
            size,
            sign_extend,
        } => format!(
            "r{} = {}[r{}{:+}]",
            dst,
            match (size, sign_extend) {
                (MemSize::B, false) => "(u8)",
                (MemSize::H, false) => "(u16)",
                (MemSize::W, false) => "(u32)",
                (MemSize::DW, false) => "",
                (MemSize::B, true) => "(s8)",
                (MemSize::H, true) => "(s16)",
                (MemSize::W, true) => "(s32)",
                (MemSize::DW, true) => "",
            },
            base,
            offset
        ),
        BpfInsn::StMem {
            src,
            base,
            offset,
            size,
        } => format!(
            "[r{}{:+}] = {}{}",
            base,
            offset,
            match size {
                MemSize::B => "u8 ",
                MemSize::H => "u16 ",
                MemSize::W => "u32 ",
                MemSize::DW => "r",
            },
            src
        ),
        BpfInsn::StMemImm {
            imm,
            base,
            offset,
            size,
        } => format!(
            "[r{}{:+}] = {}{}",
            base,
            offset,
            match size {
                MemSize::B => "u8 ",
                MemSize::H => "u16 ",
                MemSize::W => "u32 ",
                MemSize::DW => "",
            },
            imm
        ),
        BpfInsn::Jeq { dst, src, offset } => {
            format!("if r{} == r{} goto {:+}", dst, src, offset)
        }
        BpfInsn::Jne { dst, src, offset } => {
            format!("if r{} != r{} goto {:+}", dst, src, offset)
        }
        BpfInsn::Jgt { dst, src, offset } => {
            format!("if r{} > r{} goto {:+}", dst, src, offset)
        }
        BpfInsn::Jge { dst, src, offset } => {
            format!("if r{} >= r{} goto {:+}", dst, src, offset)
        }
        BpfInsn::Jlt { dst, src, offset } => {
            format!("if r{} < r{} goto {:+}", dst, src, offset)
        }
        BpfInsn::Jle { dst, src, offset } => {
            format!("if r{} <= r{} goto {:+}", dst, src, offset)
        }
        // signed compares use the kernel's s-prefix notation
        BpfInsn::Jsgt { dst, src, offset } => {
            format!("if r{} s> r{} goto {:+}", dst, src, offset)
        }
        BpfInsn::Jsge { dst, src, offset } => {
            format!("if r{} s>= r{} goto {:+}", dst, src, offset)
        }
        BpfInsn::Jslt { dst, src, offset } => {
            format!("if r{} s< r{} goto {:+}", dst, src, offset)
        }
        BpfInsn::Jsle { dst, src, offset } => {
            format!("if r{} s<= r{} goto {:+}", dst, src, offset)
        }
        // immediate forms (#57): the kernel's `if rX == imm` notation
        BpfInsn::JeqImm { dst, imm, offset } => {
            format!("if r{} == {} goto {:+}", dst, imm, offset)
        }
        BpfInsn::JneImm { dst, imm, offset } => {
            format!("if r{} != {} goto {:+}", dst, imm, offset)
        }
        BpfInsn::JgtImm { dst, imm, offset } => {
            format!("if r{} > {} goto {:+}", dst, imm, offset)
        }
        BpfInsn::JgeImm { dst, imm, offset } => {
            format!("if r{} >= {} goto {:+}", dst, imm, offset)
        }
        BpfInsn::JltImm { dst, imm, offset } => {
            format!("if r{} < {} goto {:+}", dst, imm, offset)
        }
        BpfInsn::JleImm { dst, imm, offset } => {
            format!("if r{} <= {} goto {:+}", dst, imm, offset)
        }
        BpfInsn::JsgtImm { dst, imm, offset } => {
            format!("if r{} s> {} goto {:+}", dst, imm, offset)
        }
        BpfInsn::JsgeImm { dst, imm, offset } => {
            format!("if r{} s>= {} goto {:+}", dst, imm, offset)
        }
        BpfInsn::JsltImm { dst, imm, offset } => {
            format!("if r{} s< {} goto {:+}", dst, imm, offset)
        }
        BpfInsn::JsleImm { dst, imm, offset } => {
            format!("if r{} s<= {} goto {:+}", dst, imm, offset)
        }
        BpfInsn::Jmp { offset } => format!("goto {:+}", offset),
        BpfInsn::Call { imm } => format!("call {}", imm),
        BpfInsn::CallSub { offset } => format!("call subprog +{}", offset),
        BpfInsn::CallKfunc { btf_id } => format!("call kfunc#{}", btf_id),
        BpfInsn::Exit => "exit".to_string(),
        BpfInsn::UnwindGoto { offset } => format!("unwind_goto {offset:+}"),
        BpfInsn::UnwindExit => "unwind_exit".to_string(),
    }
}

// ── Unit tests ────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn parse_insn_mov_imm() {
        let insn = parse(opcode::MOV_IMM, 1, 0, 0, 42);
        assert!(matches!(insn, BpfInsn::MovImm { dst: 1, imm: 42 }));
    }

    #[test]
    fn parse_insn_mov_reg() {
        let insn = parse(opcode::MOV_REG, 2, 3, 0, 0);
        assert!(matches!(insn, BpfInsn::MovReg { dst: 2, src: 3 }));
    }

    #[test]
    fn parse_insn_add_imm() {
        // negative imm must be preserved
        let insn = parse(opcode::ADD_IMM, 1, 0, 0, -7);
        assert!(matches!(insn, BpfInsn::AddImm { dst: 1, imm: -7 }));
    }

    #[test]
    fn parse_insn_add_reg() {
        let insn = parse(opcode::ADD_REG, 0, 6, 0, 0);
        assert!(matches!(insn, BpfInsn::AddReg { dst: 0, src: 6 }));
    }

    #[test]
    fn parse_insn_ld_stack() {
        // BPF_LDX|BPF_MEM|BPF_DW: src_reg is the base register (#87 —
        // any register; the verifier requires a stack pointer at exec)
        let insn = parse(opcode::LD_STACK, 0, 10, -8, 0);
        assert!(matches!(
            insn,
            BpfInsn::LdMem {
                dst: 0,
                base: 10,
                offset: -8,
                size: MemSize::DW,
                sign_extend: false
            }
        ));
        let insn = parse(opcode::LD_STACK, 0, 6, -8, 0);
        assert!(matches!(
            insn,
            BpfInsn::LdMem {
                dst: 0,
                base: 6,
                offset: -8,
                size: MemSize::DW,
                sign_extend: false
            }
        ));
    }

    #[test]
    fn parse_insn_st_stack() {
        // BPF_STX|BPF_MEM|BPF_DW: dst_reg is the base register (#87)
        let insn = parse(opcode::ST_STACK, 10, 1, -8, 0);
        assert!(matches!(
            insn,
            BpfInsn::StMem {
                src: 1,
                base: 10,
                offset: -8,
                size: MemSize::DW
            }
        ));
        let insn = parse(opcode::ST_STACK, 6, 1, -8, 0);
        assert!(matches!(
            insn,
            BpfInsn::StMem {
                src: 1,
                base: 6,
                offset: -8,
                size: MemSize::DW
            }
        ));
    }

    #[test]
    fn parse_insn_jeq() {
        let insn = parse(opcode::JEQ, 1, 2, 4, 0);
        assert!(matches!(
            insn,
            BpfInsn::Jeq {
                dst: 1,
                src: 2,
                offset: 4
            }
        ));
    }

    #[test]
    fn decode_program_rejects_trailing_partial_instruction() {
        let mut bytes = prog_bytes(&[insn_bytes(opcode::EXIT, 0, 0, 0, 0)]);
        bytes.push(0xb7);

        assert_eq!(
            decode_program(&bytes),
            Err((1, DecodeError::InvalidInstructionLength { actual: 1 }))
        );
        assert_eq!(
            decode_program(&[0u8; 7]),
            Err((0, DecodeError::InvalidInstructionLength { actual: 7 }))
        );
    }

    #[test]
    fn parse_functions_reject_invalid_instruction_lengths() {
        assert_eq!(
            parse_insn(&[0u8; 7]),
            Err(DecodeError::InvalidInstructionLength { actual: 7 })
        );
        assert_eq!(
            parse_insn(&[0u8; 9]),
            Err(DecodeError::InvalidInstructionLength { actual: 9 })
        );

        let first = insn_bytes(opcode::LD_IMM64, 0, 0, 0, 0);
        let second = [0u8; 8];
        assert_eq!(
            parse_ldimm64(&first[..7], &second),
            Err(DecodeError::InvalidInstructionLength { actual: 7 })
        );
        assert_eq!(
            parse_ldimm64(&first, &second[..7]),
            Err(DecodeError::InvalidInstructionLength { actual: 7 })
        );
    }

    #[test]
    fn parse_ldimm64_variants() {
        // plain 64-bit constant: imm64 = low | high << 32
        let first = insn_bytes(opcode::LD_IMM64, 2, 0, 0, 0x90abcdef_u32 as i32);
        let second = insn_bytes(0x00, 0, 0, 0, 0x12345678_u32 as i32);
        assert_eq!(
            parse_ldimm64(&first, &second).unwrap(),
            BpfInsn::LdImm64 {
                dst: 2,
                imm: 0x1234567890abcdef,
            }
        );
        // BPF_PSEUDO_MAP_FD: fd in the low imm, the high imm is reserved
        let first = insn_bytes(opcode::LD_IMM64, 1, opcode::PSEUDO_MAP_FD, 0, 3);
        let insn = parse_ldimm64(&first, &[0u8; 8]).unwrap();
        assert!(matches!(insn, BpfInsn::LdMapFd { dst: 1, fd: 3, .. }));
        let err = parse_ldimm64(&first, &insn_bytes(0x00, 0, 0, 0, 7)).unwrap_err();
        assert!(err.to_string().contains("reserved"), "{err}");
        // BPF_PSEUDO_MAP_VALUE: the high imm is the value offset
        let first = insn_bytes(opcode::LD_IMM64, 4, opcode::PSEUDO_MAP_VALUE, 0, 3);
        let second = insn_bytes(0x00, 0, 0, 0, 8);
        let insn = parse_ldimm64(&first, &second).unwrap();
        assert!(matches!(
            insn,
            BpfInsn::LdMapValue {
                dst: 4,
                fd: 3,
                offset: 8,
                ..
            }
        ));
        // unknown pseudo classes are unsupported
        let first = insn_bytes(opcode::LD_IMM64, 1, 9, 0, 3);
        assert!(matches!(
            parse_ldimm64(&first, &[0u8; 8]).unwrap_err(),
            DecodeError::Unsupported { .. }
        ));
        // reserved fields in the second slot
        let first = insn_bytes(opcode::LD_IMM64, 1, 0, 0, 3);
        let err = parse_ldimm64(&first, &insn_bytes(0x01, 0, 0, 0, 0)).unwrap_err();
        assert!(err.to_string().contains("second part"), "{err}");
        // a lone first slot is truncated
        assert!(matches!(
            parse_insn(&insn_bytes(opcode::LD_IMM64, 1, 0, 0, 3)),
            Err(DecodeError::LdImm64Truncated)
        ));
    }

    #[test]
    fn parse_insn_jmp32_jset() {
        // BPF_JMP32 | BPF_JSET (#189): the 32-bit bit test, immediate
        // (0x46) and register (0x4e) forms
        assert_eq!(
            parse(opcode::JMP32_JSET_IMM, 3, 0, 5, 0x0f0f),
            BpfInsn::Jmp32 {
                dst: 3,
                src: None,
                imm: Some(0x0f0f),
                offset: 5,
                op: Jmp32Op::Jset,
            }
        );
        assert_eq!(
            parse(opcode::JMP32_JSET, 3, 4, -2, 0),
            BpfInsn::Jmp32 {
                dst: 3,
                src: Some(4),
                imm: None,
                offset: -2,
                op: Jmp32Op::Jset,
            }
        );
        // check_jmp_fields: the BPF_X form reserves imm, the BPF_K form
        // reserves src_reg
        for bytes in [
            insn_bytes(opcode::JMP32_JSET, 1, 2, 0, 1),
            insn_bytes(opcode::JMP32_JSET_IMM, 1, 2, 0, 1),
        ] {
            assert_eq!(
                parse_insn(&bytes).unwrap_err(),
                DecodeError::ReservedFields {
                    message: "BPF_JMP32 uses reserved fields"
                }
            );
        }
        assert_eq!(
            disassemble(&BpfInsn::Jmp32 {
                dst: 3,
                src: Some(4),
                imm: None,
                offset: -2,
                op: Jmp32Op::Jset,
            }),
            "if w3 jset w4 goto -2"
        );
    }

    #[test]
    fn parse_ldimm64_pseudo_func() {
        // BPF_PSEUDO_FUNC (src_reg = 4): the first-slot imm is the
        // pc-relative subprogram offset
        let first = insn_bytes(opcode::LD_IMM64, 2, opcode::PSEUDO_FUNC, 0, -15);
        let insn = parse_ldimm64(&first, &[0u8; 8]).unwrap();
        assert_eq!(
            insn,
            BpfInsn::LdPseudoFunc {
                dst: 2,
                offset: -15
            }
        );
        // the kernel does not validate the second-slot imm for this
        // pseudo class (the UAPI documents 0, but only the map-fd
        // classes reject a non-zero one)
        let insn = parse_ldimm64(&first, &insn_bytes(0x00, 0, 0, 0, 7)).unwrap();
        assert_eq!(
            insn,
            BpfInsn::LdPseudoFunc {
                dst: 2,
                offset: -15
            }
        );
        // first-slot off and second-slot code/src/off stay reserved
        let err = parse_ldimm64(
            &insn_bytes(opcode::LD_IMM64, 2, opcode::PSEUDO_FUNC, 1, 0),
            &[0u8; 8],
        )
        .unwrap_err();
        assert_eq!(
            err,
            DecodeError::ReservedFields {
                message: "BPF_LD uses reserved fields"
            }
        );
        let err = parse_ldimm64(&first, &insn_bytes(0x01, 0, 0, 0, 0)).unwrap_err();
        assert!(err.to_string().contains("second part"), "{err}");
        // an unknown pseudo class is still unsupported
        let err = parse_ldimm64(&insn_bytes(opcode::LD_IMM64, 1, 9, 0, 3), &[0u8; 8]).unwrap_err();
        assert!(matches!(err, DecodeError::Unsupported { op: 0x18, .. }));
        // the decoded program keeps the transparent second-slot marker
        let bytes = prog_bytes(&[first, [0u8; 8]]);
        assert_eq!(
            decode_program(&bytes).unwrap(),
            vec![
                BpfInsn::LdPseudoFunc {
                    dst: 2,
                    offset: -15
                },
                BpfInsn::LdImm64Second { imm_hi: 0 },
            ]
        );
        assert_eq!(
            disassemble(&BpfInsn::LdPseudoFunc {
                dst: 2,
                offset: -15
            }),
            "r2 = func_ref -15"
        );
    }

    #[test]
    fn parse_insn_jgt() {
        let insn = parse(opcode::JGT, 1, 2, -4, 0);
        assert!(matches!(
            insn,
            BpfInsn::Jgt {
                dst: 1,
                src: 2,
                offset: -4
            }
        ));
    }

    #[test]
    fn parse_insn_jmp() {
        let insn = parse(opcode::JMP, 0, 0, 3, 0);
        assert!(matches!(insn, BpfInsn::Jmp { offset: 3 }));
    }

    #[test]
    fn parse_insn_call() {
        // the immediate is the helper id (kernel convention)
        let insn = parse(opcode::CALL, 0, 0, 0, 100);
        assert!(matches!(insn, BpfInsn::Call { imm: 100 }));
    }

    #[test]
    fn parse_insn_exit() {
        let insn = parse(opcode::EXIT, 0, 0, 0, 0);
        assert!(matches!(insn, BpfInsn::Exit));
    }

    // ── unwind instructions (#169) ──────────────────────────────────────────

    #[test]
    fn parse_insn_unwind_goto() {
        let insn = parse(opcode::JCOND, 0, opcode::UNWIND_GOTO, 4, 0);
        assert_eq!(insn, BpfInsn::UnwindGoto { offset: 4 });
        let insn = parse(opcode::JCOND, 0, opcode::UNWIND_GOTO, -3, 0);
        assert_eq!(insn, BpfInsn::UnwindGoto { offset: -3 });
        assert_eq!(
            disassemble(&BpfInsn::UnwindGoto { offset: 4 }),
            "unwind_goto +4"
        );
    }

    #[test]
    fn parse_insn_unwind_exit() {
        let insn = parse(opcode::EXIT, 0, opcode::UNWIND_EXIT, 0, 0);
        assert_eq!(insn, BpfInsn::UnwindExit);
        assert_eq!(disassemble(&BpfInsn::UnwindExit), "unwind_exit");
    }

    #[test]
    fn parse_insn_unwind_reserved_fields() {
        // JCOND: dst_reg, imm, selector > BPF_UNWIND_GOTO and the
        // JMP32/source-bit forms are reserved.
        for bytes in [
            insn_bytes(opcode::JCOND, 0, opcode::UNWIND_GOTO, 0, 1),
            insn_bytes(opcode::JCOND, 1, opcode::UNWIND_GOTO, 0, 0),
            insn_bytes(opcode::JCOND, 0, opcode::UNWIND_GOTO + 1, 0, 0),
            insn_bytes(0xe6, 0, opcode::UNWIND_GOTO, 0, 0),
            insn_bytes(0xed, 0, opcode::UNWIND_GOTO, 0, 0),
        ] {
            let err = parse_insn(&bytes).unwrap_err();
            assert_eq!(
                err,
                DecodeError::ReservedFields {
                    message: "BPF_JCOND uses reserved fields"
                },
                "{bytes:02x?}"
            );
        }
        // EXIT: selector > BPF_UNWIND_EXIT and the JMP32/source-bit
        // forms are reserved (check_jmp_fields BPF_EXIT).
        for bytes in [
            insn_bytes(opcode::EXIT, 0, opcode::UNWIND_EXIT + 1, 0, 0),
            insn_bytes(opcode::EXIT, 1, 0, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 1),
            insn_bytes(0x96, 0, 0, 0, 0),
            insn_bytes(0x9d, 0, 0, 0, 0),
        ] {
            let err = parse_insn(&bytes).unwrap_err();
            assert_eq!(
                err,
                DecodeError::ReservedFields {
                    message: "BPF_EXIT uses reserved fields"
                },
                "{bytes:02x?}"
            );
        }
        // may_goto is a valid selector but stays an unsupported surface.
        let err = parse_insn(&insn_bytes(opcode::JCOND, 0, opcode::MAY_GOTO, 2, 0)).unwrap_err();
        assert!(matches!(err, DecodeError::Unsupported { .. }), "{err:?}");
    }

    #[test]
    fn decode_program_unwind_roundtrip() {
        let bytes = prog_bytes(&[
            insn_bytes(opcode::CALL, 0, 1, 0, 2),
            insn_bytes(opcode::JCOND, 0, opcode::UNWIND_GOTO, 1, 0),
            insn_bytes(opcode::EXIT, 0, opcode::UNWIND_EXIT, 0, 0),
        ]);
        let decoded = decode_program(&bytes).unwrap();
        assert_eq!(
            decoded,
            vec![
                BpfInsn::CallSub { offset: 2 },
                BpfInsn::UnwindGoto { offset: 1 },
                BpfInsn::UnwindExit,
            ]
        );
    }

    // ── ALU extension (Meso #39) ─────────────────────────────────────────────

    #[test]
    fn parse_insn_sub_imm() {
        let insn = parse(opcode::SUB_IMM, 1, 0, 0, -7);
        assert!(matches!(insn, BpfInsn::SubImm { dst: 1, imm: -7 }));
    }

    #[test]
    fn parse_insn_sub_reg() {
        let insn = parse(opcode::SUB_REG, 0, 6, 0, 0);
        assert!(matches!(insn, BpfInsn::SubReg { dst: 0, src: 6 }));
    }

    #[test]
    fn parse_insn_and_or_xor() {
        assert!(matches!(
            parse(opcode::AND_IMM, 1, 0, 0, 8),
            BpfInsn::AndImm { dst: 1, imm: 8 }
        ));
        assert!(matches!(
            parse(opcode::AND_REG, 1, 2, 0, 0),
            BpfInsn::AndReg { dst: 1, src: 2 }
        ));
        assert!(matches!(
            parse(opcode::OR_IMM, 1, 0, 0, 8),
            BpfInsn::OrImm { dst: 1, imm: 8 }
        ));
        assert!(matches!(
            parse(opcode::OR_REG, 1, 2, 0, 0),
            BpfInsn::OrReg { dst: 1, src: 2 }
        ));
        assert!(matches!(
            parse(opcode::XOR_IMM, 1, 0, 0, 8),
            BpfInsn::XorImm { dst: 1, imm: 8 }
        ));
        assert!(matches!(
            parse(opcode::XOR_REG, 1, 2, 0, 0),
            BpfInsn::XorReg { dst: 1, src: 2 }
        ));
    }

    #[test]
    fn parse_insn_shifts() {
        assert!(matches!(
            parse(opcode::LSH_IMM, 1, 0, 0, 4),
            BpfInsn::LshImm { dst: 1, imm: 4 }
        ));
        assert!(matches!(
            parse(opcode::LSH_REG, 1, 2, 0, 0),
            BpfInsn::LshReg { dst: 1, src: 2 }
        ));
        assert!(matches!(
            parse(opcode::RSH_IMM, 1, 0, 0, 4),
            BpfInsn::RshImm { dst: 1, imm: 4 }
        ));
        assert!(matches!(
            parse(opcode::RSH_REG, 1, 2, 0, 0),
            BpfInsn::RshReg { dst: 1, src: 2 }
        ));
        assert!(matches!(
            parse(opcode::ARSH_IMM, 1, 0, 0, 4),
            BpfInsn::ArshImm { dst: 1, imm: 4 }
        ));
        assert!(matches!(
            parse(opcode::ARSH_REG, 1, 2, 0, 0),
            BpfInsn::ArshReg { dst: 1, src: 2 }
        ));
    }

    #[test]
    fn parse_insn_alu32_forms() {
        // ALU32 is the BPF_ALU class (0x04), not a flag on the ALU64 op
        assert!(matches!(
            parse(opcode::ADD32_IMM, 1, 0, 0, 5),
            BpfInsn::Add32Imm { dst: 1, imm: 5 }
        ));
        assert!(matches!(
            parse(opcode::ADD32_REG, 1, 2, 0, 0),
            BpfInsn::Add32Reg { dst: 1, src: 2 }
        ));
        assert!(matches!(
            parse(opcode::SUB32_IMM, 1, 0, 0, 5),
            BpfInsn::Sub32Imm { dst: 1, imm: 5 }
        ));
        assert!(matches!(
            parse(opcode::AND32_REG, 1, 2, 0, 0),
            BpfInsn::And32Reg { dst: 1, src: 2 }
        ));
        assert!(matches!(
            parse(opcode::OR32_IMM, 1, 0, 0, 5),
            BpfInsn::Or32Imm { dst: 1, imm: 5 }
        ));
        assert!(matches!(
            parse(opcode::XOR32_REG, 1, 2, 0, 0),
            BpfInsn::Xor32Reg { dst: 1, src: 2 }
        ));
        assert!(matches!(
            parse(opcode::LSH32_IMM, 1, 0, 0, 4),
            BpfInsn::Lsh32Imm { dst: 1, imm: 4 }
        ));
        assert!(matches!(
            parse(opcode::RSH32_REG, 1, 2, 0, 0),
            BpfInsn::Rsh32Reg { dst: 1, src: 2 }
        ));
        assert!(matches!(
            parse(opcode::ARSH32_IMM, 1, 0, 0, 4),
            BpfInsn::Arsh32Imm { dst: 1, imm: 4 }
        ));
    }

    #[test]
    fn parse_insn_compare_variants() {
        assert!(matches!(
            parse(opcode::JNE, 1, 2, 1, 0),
            BpfInsn::Jne {
                dst: 1,
                src: 2,
                offset: 1
            }
        ));
        assert!(matches!(
            parse(opcode::JGE, 1, 2, 1, 0),
            BpfInsn::Jge {
                dst: 1,
                src: 2,
                offset: 1
            }
        ));
        assert!(matches!(
            parse(opcode::JLT, 1, 2, 1, 0),
            BpfInsn::Jlt {
                dst: 1,
                src: 2,
                offset: 1
            }
        ));
        assert!(matches!(
            parse(opcode::JLE, 1, 2, 1, 0),
            BpfInsn::Jle {
                dst: 1,
                src: 2,
                offset: 1
            }
        ));
        assert!(matches!(
            parse(opcode::JSGT, 1, 2, 1, 0),
            BpfInsn::Jsgt {
                dst: 1,
                src: 2,
                offset: 1
            }
        ));
        assert!(matches!(
            parse(opcode::JSGE, 1, 2, 1, 0),
            BpfInsn::Jsge {
                dst: 1,
                src: 2,
                offset: 1
            }
        ));
        assert!(matches!(
            parse(opcode::JSLT, 1, 2, 1, 0),
            BpfInsn::Jslt {
                dst: 1,
                src: 2,
                offset: 1
            }
        ));
        assert!(matches!(
            parse(opcode::JSLE, 1, 2, 1, 0),
            BpfInsn::Jsle {
                dst: 1,
                src: 2,
                offset: 1
            }
        ));
    }

    // ── Real-ISA decode rules (issue #56) ───────────────────────────────────

    #[test]
    fn parse_insn_unknown_opcode_rejected() {
        // an opcode outside the kernel's instruction table is a decode
        // error, not a panic (0xef: ALU64 class with an unused op bits)
        let err = parse_insn(&insn_bytes(0xEF, 0, 0, 0, 0)).unwrap_err();
        assert_eq!(err, DecodeError::UnknownOpcode { op: 0xEF });
        assert_eq!(err.to_string(), "unknown opcode 0xef");
    }

    #[test]
    fn parse_insn_invalid_register() {
        // register fields above R10 are rejected like the kernel
        // ("R%d is invalid"), before any opcode check
        let err = parse_insn(&insn_bytes(opcode::MOV_IMM, 11, 0, 0, 0)).unwrap_err();
        assert_eq!(err, DecodeError::InvalidRegister { reg: 11 });
        let err = parse_insn(&insn_bytes(opcode::MOV_REG, 0, 15, 0, 0)).unwrap_err();
        assert_eq!(err, DecodeError::InvalidRegister { reg: 15 });
    }

    #[test]
    fn parse_insn_reserved_fields() {
        // BPF_K form with a non-zero src_reg
        let err = parse_insn(&insn_bytes(opcode::ADD_IMM, 1, 2, 0, 5)).unwrap_err();
        assert_eq!(
            err,
            DecodeError::ReservedFields {
                message: "BPF_ALU uses reserved fields"
            }
        );
        // BPF_X form with a non-zero imm
        let err = parse_insn(&insn_bytes(opcode::ADD_REG, 1, 2, 0, 5)).unwrap_err();
        assert_eq!(
            err,
            DecodeError::ReservedFields {
                message: "BPF_ALU uses reserved fields"
            }
        );
        // MOV uses its own message
        let err = parse_insn(&insn_bytes(opcode::MOV_IMM, 1, 2, 0, 5)).unwrap_err();
        assert_eq!(
            err,
            DecodeError::ReservedFields {
                message: "BPF_MOV uses reserved fields"
            }
        );
        // compare X-form with a non-zero imm
        let err = parse_insn(&insn_bytes(opcode::JEQ, 1, 2, 1, 3)).unwrap_err();
        assert_eq!(
            err,
            DecodeError::ReservedFields {
                message: "BPF_JMP uses reserved fields"
            }
        );
        // JA with a non-zero src_reg / dst_reg / imm
        let err = parse_insn(&insn_bytes(opcode::JMP, 1, 0, 2, 0)).unwrap_err();
        assert_eq!(
            err,
            DecodeError::ReservedFields {
                message: "BPF_JA uses reserved fields"
            }
        );
        // EXIT with a non-zero imm
        let err = parse_insn(&insn_bytes(opcode::EXIT, 0, 0, 0, 1)).unwrap_err();
        assert_eq!(
            err,
            DecodeError::ReservedFields {
                message: "BPF_EXIT uses reserved fields"
            }
        );
        // CALL with a non-zero dst_reg or off
        let err = parse_insn(&insn_bytes(opcode::CALL, 1, 0, 0, 7)).unwrap_err();
        assert_eq!(
            err,
            DecodeError::ReservedFields {
                message: "BPF_CALL uses reserved fields"
            }
        );
        let err = parse_insn(&insn_bytes(opcode::CALL, 0, 0, 1, 7)).unwrap_err();
        assert_eq!(
            err,
            DecodeError::ReservedFields {
                message: "BPF_CALL uses reserved fields"
            }
        );
        // LDX/STX with a non-zero imm
        let err = parse_insn(&insn_bytes(opcode::LD_STACK, 0, 10, -8, 1)).unwrap_err();
        assert_eq!(
            err,
            DecodeError::ReservedFields {
                message: "memory access uses reserved fields"
            }
        );
        let err = parse_insn(&insn_bytes(opcode::ST_STACK, 10, 1, -8, 1)).unwrap_err();
        assert_eq!(
            err,
            DecodeError::ReservedFields {
                message: "memory access uses reserved fields"
            }
        );
    }

    #[test]
    fn parse_insn_st_reserved_src_reg() {
        // BPF_ST|BPF_MEM (0x62/0x6a/0x72/0x7a) stores an immediate; the
        // kernel's check_insn_fields requires src_reg == BPF_REG_0
        // ("BPF_ST uses reserved fields").
        for (op, size) in [
            (0x62, MemSize::W),
            (0x6a, MemSize::H),
            (0x72, MemSize::B),
            (0x7a, MemSize::DW),
        ] {
            let err = parse_insn(&insn_bytes(op, 10, 1, -8, 7)).unwrap_err();
            assert_eq!(
                err,
                DecodeError::ReservedFields {
                    message: "BPF_ST uses reserved fields"
                }
            );
            // the legal form (src_reg = 0, imm carried) still decodes
            assert_eq!(
                parse_insn(&insn_bytes(op, 10, 0, -8, 7)).unwrap(),
                BpfInsn::StMemImm {
                    imm: 7,
                    base: 10,
                    offset: -8,
                    size
                }
            );
        }
    }

    #[test]
    fn parse_insn_ld_abs_ind_reserved_off() {
        // BPF_LD|BPF_ABS/BPF_IND: dst_reg must be R0, off is reserved,
        // and ABS reserves src_reg (kernel check_insn_fields:
        // "BPF_LD_[ABS|IND] uses reserved fields").
        for op in [
            opcode::LD_ABS,
            opcode::LD_ABS_H,
            opcode::LD_ABS_B,
            opcode::LD_IND,
            opcode::LD_IND_H,
            opcode::LD_IND_B,
        ] {
            for bytes in [
                insn_bytes(op, 0, 0, 1, 0), // off != 0
                insn_bytes(op, 1, 0, 0, 0), // dst_reg != R0
            ] {
                let err = parse_insn(&bytes).unwrap_err();
                assert_eq!(
                    err,
                    DecodeError::ReservedFields {
                        message: "BPF_LD_[ABS|IND] uses reserved fields"
                    }
                );
            }
            // legal forms still decode: ABS uses src_reg 0, IND any index
            let src = if op < 0x40 { 0 } else { 6 };
            let parsed = parse_insn(&insn_bytes(op, 0, src, 0, 16)).unwrap();
            assert!(
                matches!(parsed, BpfInsn::LdAbs { .. } | BpfInsn::LdInd { .. }),
                "op {op:#04x} should decode, got {parsed:?}"
            );
        }
        // ABS reserves src_reg
        let err = parse_insn(&insn_bytes(opcode::LD_ABS, 0, 1, 0, 0)).unwrap_err();
        assert_eq!(
            err,
            DecodeError::ReservedFields {
                message: "BPF_LD_[ABS|IND] uses reserved fields"
            }
        );
    }

    #[test]
    fn parse_insn_neg_reserved_fields() {
        // BPF_NEG / BPF_NEG32 have no source operand and reserve src_reg,
        // off and imm (kernel check_alu_fields: "BPF_NEG uses reserved
        // fields").
        for op in [opcode::NEG, opcode::NEG32] {
            for (src, off, imm) in [
                (0u8, 0i16, 7i32),
                (0, 0, -1),
                (2, 0, 0),
                (0, 4, 0),
                (0, -1, 0),
            ] {
                let err = parse_insn(&insn_bytes(op, 1, src, off, imm)).unwrap_err();
                assert_eq!(
                    err,
                    DecodeError::ReservedFields {
                        message: "BPF_NEG uses reserved fields"
                    }
                );
            }
            let expected = if op == opcode::NEG {
                BpfInsn::Neg { dst: 1 }
            } else {
                BpfInsn::Neg32 { dst: 1 }
            };
            assert_eq!(parse_insn(&insn_bytes(op, 1, 0, 0, 0)).unwrap(), expected);
        }
    }

    #[test]
    fn parse_insn_ldx_memsx_dw_unknown_opcode() {
        // BPF_LDX|BPF_MEMSX|BPF_DW (0x99) is not in the kernel's
        // instruction table (MEMSX only has B/H/W sizes): the kernel
        // reports "unknown opcode 99".
        let err = parse_insn(&insn_bytes(0x99, 0, 10, -8, 0)).unwrap_err();
        assert_eq!(err, DecodeError::UnknownOpcode { op: 0x99 });
        // the B/H/W MEMSX loads still decode
        for (op, size) in [(0x81, MemSize::W), (0x89, MemSize::H), (0x91, MemSize::B)] {
            assert_eq!(
                parse_insn(&insn_bytes(op, 0, 10, -8, 0)).unwrap(),
                BpfInsn::LdMem {
                    dst: 0,
                    base: 10,
                    offset: -8,
                    size,
                    sign_extend: true
                }
            );
        }
    }

    #[test]
    fn parse_insn_ld_st_base_register() {
        // LDX/STX accept any base register at decode (#87); the
        // verifier requires a stack pointer at exec time
        let insn = parse_insn(&insn_bytes(opcode::LD_STACK, 0, 1, -8, 0)).unwrap();
        assert!(matches!(
            insn,
            BpfInsn::LdMem {
                dst: 0,
                base: 1,
                offset: -8,
                size: MemSize::DW,
                sign_extend: false
            }
        ));
        let insn = parse_insn(&insn_bytes(opcode::ST_STACK, 1, 2, -8, 0)).unwrap();
        assert!(matches!(
            insn,
            BpfInsn::StMem {
                src: 2,
                base: 1,
                offset: -8,
                size: MemSize::DW
            }
        ));
    }

    #[test]
    fn parse_insn_call_src_reg_rules() {
        // src_reg 1 is BPF_PSEUDO_CALL — decoded as a subprogram call
        // with the pc-relative offset (#100)
        assert_eq!(
            parse_insn(&insn_bytes(opcode::CALL, 0, 1, 0, 7)).unwrap(),
            BpfInsn::CallSub { offset: 7 }
        );
        // src_reg 2 is BPF_PSEUDO_KFUNC_CALL — decoded as a kfunc call
        // with the BTF id (#101)
        assert_eq!(
            parse_insn(&insn_bytes(opcode::CALL, 0, 2, 0, 7)).unwrap(),
            BpfInsn::CallKfunc { btf_id: 7 }
        );
        // src_reg 3+ is a reserved field violation
        let err = parse_insn(&insn_bytes(opcode::CALL, 0, 3, 0, 7)).unwrap_err();
        assert_eq!(
            err,
            DecodeError::ReservedFields {
                message: "BPF_CALL uses reserved fields"
            }
        );
    }

    #[test]
    fn parse_insn_unsupported_opcodes() {
        // every genuine remaining unimplemented kernel opcode gets a
        // structured Unsupported error with a specific reason
        let unsupported = [
            // BPF_STX|BPF_ATOMIC with H/B width (#133 decodes W/DW)
            (0xcb, "BPF_ATOMIC"),
            (0xd3, "BPF_ATOMIC"),
            // BPF_JMP32|BPF_JA (#136 decodes the compares and JSET)
            (0x06, "BPF_JMP32 JA"),
            // BPF_END: ALU TO_LE/TO_BE and ALU64 TO_LE
            (0xd4, "BPF_END"),
            (0xdc, "BPF_END"),
            (0xd7, "BPF_END"),
            // BPF_JMP|BPF_JA|BPF_X
            (0x0d, "BPF_JA|BPF_X"),
        ];
        for (op, needle) in unsupported {
            let err = parse_insn(&insn_bytes(op, 0, 0, 0, 0)).unwrap_err();
            assert!(
                matches!(err, DecodeError::Unsupported { .. }),
                "op {:#04x} should be unsupported, got {:?}",
                op,
                err
            );
            let text = err.to_string();
            assert!(
                text.contains(needle),
                "op {:#04x}: {:?} does not mention {:?}",
                op,
                err,
                needle
            );
        }
    }

    #[test]
    fn parse_insn_formerly_stale_surfaces_are_decoded() {
        // Surfaces that used to be reported as "not implemented" must
        // keep decoding: every memory width, MOV32, JMP32 compares, JSET,
        // LD_ABS/LD_IND, STX|ATOMIC W/DW and ALU64 MUL (HMUL selector).
        let decoded = [
            0x61, 0x69, 0x71, 0x79, // LDX|MEM W/H/B/DW
            0x81, 0x89, 0x91, // LDX|MEMSX B/H/W
            0x62, 0x6a, 0x72, 0x7a, // ST|MEM B/H/W/DW
            0x63, 0x6b, 0x73, 0x7b, // STX|MEM B/H/W/DW
            0xb4, 0xbc, // MOV32 IMM/REG
            0x16, 0x1e, // JMP32 JEQ IMM/REG
            0x46, 0x4e, // JMP32 JSET IMM/REG
            0x45, 0x4d, // JSET IMM/REG
            0x20, 0x28, 0x30, // LD ABS W/H/B
            0x40, 0x48, 0x50, // LD IND W/H/B
            0xc3, 0xdb, // STX|ATOMIC W/DW
            0x27, 0x2f, // ALU64 MUL (HMUL is selected by off)
        ];
        for op in decoded {
            let parsed = parse_insn(&insn_bytes(op, 0, 0, 0, 0));
            assert!(
                parsed.is_ok(),
                "op {:#04x} should decode, got {:?}",
                op,
                parsed
            );
        }
    }

    #[test]
    fn parse_insn_non_kernel_memory_forms_are_unknown() {
        // BPF_ST with a non-MEM mode (0xc2) and BPF_LD with a non-ABS/IND
        // mode (0x60) are not in the kernel instruction table; they stay
        // unknown opcodes rather than claiming implemented surfaces are
        // "not implemented".
        for op in [0x60, 0xc2] {
            let err = parse_insn(&insn_bytes(op, 0, 0, 0, 0)).unwrap_err();
            assert_eq!(err, DecodeError::UnknownOpcode { op });
        }
    }

    #[test]
    fn unsupported_reason_matches_decoder_surface() {
        // Documentation consistency: no opcode that decodes successfully
        // may keep an unsupported reason, and every Unsupported error must
        // come from `unsupported_reason`.
        for op in 0u8..=255 {
            // BPF_JCOND is selector-sensitive: src_reg=0 is may_goto
            // (unsupported), src_reg=1 is unwind_goto (supported). The
            // generic loop uses a representative valid selector.
            let bytes = if op == opcode::JCOND {
                insn_bytes(op, 0, opcode::UNWIND_GOTO, 0, 0)
            } else {
                insn_bytes(op, 0, 0, 0, 0)
            };
            let parsed = parse_insn(&bytes);
            let reason = unsupported_reason(op);
            match parsed {
                Ok(_) => assert!(
                    reason.is_none(),
                    "op {op:#04x} decodes but has unsupported reason {reason:?}"
                ),
                Err(DecodeError::Unsupported { reason: got, .. }) => {
                    assert_eq!(reason, Some(got), "op {op:#04x} reason mismatch")
                }
                Err(_) => assert!(
                    reason.is_none(),
                    "op {op:#04x} has unsupported reason {reason:?} but parsed as another error"
                ),
            }
        }
    }

    #[test]
    fn documented_program_opcode_map_matches_decoder() {
        // The opcode map in tests/programs/README.md must only document
        // opcodes the decoder accepts.
        let doc = include_str!("../tests/programs/README.md");
        let mut documented = 0usize;
        for line in doc.lines() {
            let Some(rest) = line.strip_prefix('|') else {
                continue;
            };
            let first = rest.split('|').next().unwrap().trim();
            for token in first.split('/') {
                let token = token.trim().trim_matches('`');
                let Some(hex) = token.strip_prefix("0x") else {
                    continue;
                };
                if hex.len() != 2 {
                    continue;
                }
                let op = u8::from_str_radix(hex, 16)
                    .unwrap_or_else(|_| panic!("invalid documented opcode {token}"));
                let bytes = if op == opcode::JCOND {
                    insn_bytes(op, 0, opcode::UNWIND_GOTO, 0, 0)
                } else {
                    insn_bytes(op, 0, 0, 0, 0)
                };
                let parsed = parse_insn(&bytes);
                assert!(
                    parsed.is_ok(),
                    "tests/programs/README.md documents op {op:#04x} but decoder returned {parsed:?}"
                );
                documented += 1;
            }
        }
        assert!(
            documented >= 30,
            "expected the opcode map to document at least 30 opcodes, checked {documented}"
        );
    }

    /// #132: MUL decodes with the HMUL selector in `off`; ALU32 MUL and
    /// the other ALU ops keep the field reserved; `div by zero` is a
    /// decode rejection.
    #[test]
    fn parse_insn_mul_div_mod_neg() {
        assert!(matches!(
            parse(opcode::MUL_IMM, 1, 0, 0, 7),
            BpfInsn::MulImm {
                dst: 1,
                imm: 7,
                high: MulHigh::Low
            }
        ));
        assert!(matches!(
            parse(opcode::MUL_REG, 2, 3, 1, 0),
            BpfInsn::MulReg {
                dst: 2,
                src: 3,
                high: MulHigh::UnsignedHigh
            }
        ));
        assert!(matches!(
            parse(opcode::MUL_REG, 2, 3, 2, 0),
            BpfInsn::MulReg {
                high: MulHigh::SignedHigh,
                ..
            }
        ));
        // off > 2 is reserved
        assert!(matches!(
            parse_insn(&insn_bytes(opcode::MUL_IMM, 1, 0, 3, 7)),
            Err(DecodeError::ReservedFields { .. })
        ));
        // ALU32 MUL keeps off reserved
        assert!(matches!(
            parse_insn(&insn_bytes(opcode::MUL32_IMM, 1, 0, 1, 7)),
            Err(DecodeError::ReservedFields { .. })
        ));
        // div/mod by an immediate zero
        assert!(matches!(
            parse_insn(&insn_bytes(opcode::DIV_IMM, 1, 0, 0, 0)),
            Err(DecodeError::DivisionByZero)
        ));
        assert!(matches!(
            parse_insn(&insn_bytes(opcode::MOD_IMM, 1, 0, 0, 0)),
            Err(DecodeError::DivisionByZero)
        ));
        assert!(matches!(
            parse(opcode::DIV_IMM, 1, 0, 0, 3),
            BpfInsn::DivImm { dst: 1, imm: 3 }
        ));
        assert!(matches!(
            parse(opcode::MOD32_REG, 1, 2, 0, 0),
            BpfInsn::Mod32Reg { dst: 1, src: 2 }
        ));
        assert!(matches!(
            parse(opcode::NEG, 1, 0, 0, 0),
            BpfInsn::Neg { dst: 1 }
        ));
        assert!(matches!(
            parse(opcode::NEG32, 1, 0, 0, 0),
            BpfInsn::Neg32 { dst: 1 }
        ));
        // NEG has no source register
        assert!(matches!(
            parse_insn(&insn_bytes(opcode::NEG, 1, 2, 0, 0)),
            Err(DecodeError::ReservedFields { .. })
        ));
    }

    #[test]
    fn parse_insn_compare_imm_forms() {
        // the BPF_J*_K forms decode to the immediate compare variants
        // (#57); the immediate is the compare operand
        assert!(matches!(
            parse(opcode::JEQ_IMM, 1, 0, 2, 42),
            BpfInsn::JeqImm {
                dst: 1,
                imm: 42,
                offset: 2
            }
        ));
        assert!(matches!(
            parse(opcode::JNE_IMM, 1, 0, 2, -1),
            BpfInsn::JneImm {
                dst: 1,
                imm: -1,
                offset: 2
            }
        ));
        assert!(matches!(
            parse(opcode::JGT_IMM, 1, 0, 2, 5),
            BpfInsn::JgtImm {
                dst: 1,
                imm: 5,
                offset: 2
            }
        ));
        assert!(matches!(
            parse(opcode::JGE_IMM, 1, 0, 2, 5),
            BpfInsn::JgeImm {
                dst: 1,
                imm: 5,
                offset: 2
            }
        ));
        assert!(matches!(
            parse(opcode::JLT_IMM, 1, 0, 2, 5),
            BpfInsn::JltImm {
                dst: 1,
                imm: 5,
                offset: 2
            }
        ));
        assert!(matches!(
            parse(opcode::JLE_IMM, 1, 0, 2, 5),
            BpfInsn::JleImm {
                dst: 1,
                imm: 5,
                offset: 2
            }
        ));
        assert!(matches!(
            parse(opcode::JSGT_IMM, 1, 0, 2, -7),
            BpfInsn::JsgtImm {
                dst: 1,
                imm: -7,
                offset: 2
            }
        ));
        assert!(matches!(
            parse(opcode::JSGE_IMM, 1, 0, 2, -7),
            BpfInsn::JsgeImm {
                dst: 1,
                imm: -7,
                offset: 2
            }
        ));
        assert!(matches!(
            parse(opcode::JSLT_IMM, 1, 0, 2, -7),
            BpfInsn::JsltImm {
                dst: 1,
                imm: -7,
                offset: 2
            }
        ));
        assert!(matches!(
            parse(opcode::JSLE_IMM, 1, 0, 2, -7),
            BpfInsn::JsleImm {
                dst: 1,
                imm: -7,
                offset: 2
            }
        ));
    }

    #[test]
    fn parse_insn_compare_imm_reserved_src() {
        // the BPF_J*_K form reserves src_reg (check_jmp_fields)
        let err = parse_insn(&insn_bytes(opcode::JEQ_IMM, 1, 2, 1, 5)).unwrap_err();
        assert_eq!(
            err,
            DecodeError::ReservedFields {
                message: "BPF_JMP uses reserved fields"
            }
        );
    }

    #[test]
    fn parse_insn_real_layout() {
        // pin the raw byte layout of one instruction: kernel
        // bpf_insn is [code, dst|src, off_le16, imm_le32]
        // r1 = 42  →  BPF_ALU64|BPF_MOV|BPF_K, dst_reg = 1
        let insn = parse_insn(&[0xb7, 0x01, 0x00, 0x00, 0x2a, 0x00, 0x00, 0x00]).unwrap();
        assert!(matches!(insn, BpfInsn::MovImm { dst: 1, imm: 42 }));
    }

    // ── RegState (v0.2) ─────────────────────────────────────────────────────

    #[test]
    fn disassemble_instructions() {
        assert_eq!(disassemble(&BpfInsn::MovImm { dst: 2, imm: 10 }), "r2 = 10");
        assert_eq!(disassemble(&BpfInsn::MovReg { dst: 0, src: 2 }), "r0 = r2");
        assert_eq!(disassemble(&BpfInsn::AddImm { dst: 2, imm: 5 }), "r2 += 5");
        assert_eq!(disassemble(&BpfInsn::AddReg { dst: 1, src: 2 }), "r1 += r2");
        assert_eq!(
            disassemble(&BpfInsn::LdMem {
                dst: 0,
                base: 10,
                offset: -8,
                size: MemSize::DW,
                sign_extend: false
            }),
            "r0 = [r10-8]"
        );
        assert_eq!(
            disassemble(&BpfInsn::StMem {
                src: 2,
                base: 10,
                offset: -16,
                size: MemSize::DW
            }),
            "[r10-16] = r2"
        );
        assert_eq!(
            disassemble(&BpfInsn::LdMem {
                dst: 0,
                base: 6,
                offset: 0,
                size: MemSize::DW,
                sign_extend: false
            }),
            "r0 = [r6+0]"
        );
        assert_eq!(
            disassemble(&BpfInsn::Jeq {
                dst: 1,
                src: 2,
                offset: 1
            }),
            "if r1 == r2 goto +1"
        );
        assert_eq!(
            disassemble(&BpfInsn::Jgt {
                dst: 1,
                src: 2,
                offset: -2
            }),
            "if r1 > r2 goto -2"
        );
        assert_eq!(disassemble(&BpfInsn::Jmp { offset: 3 }), "goto +3");
        assert_eq!(disassemble(&BpfInsn::Call { imm: 2 }), "call 2");
        assert_eq!(disassemble(&BpfInsn::Exit), "exit");
    }

    // ── ALU extension (Meso #39) ─────────────────────────────────────────────

    #[test]
    fn disassemble_alu_extension() {
        assert_eq!(disassemble(&BpfInsn::SubImm { dst: 2, imm: 3 }), "r2 -= 3");
        assert_eq!(disassemble(&BpfInsn::SubReg { dst: 1, src: 2 }), "r1 -= r2");
        assert_eq!(disassemble(&BpfInsn::AndImm { dst: 2, imm: 3 }), "r2 &= 3");
        assert_eq!(disassemble(&BpfInsn::AndReg { dst: 1, src: 2 }), "r1 &= r2");
        assert_eq!(disassemble(&BpfInsn::OrImm { dst: 2, imm: 3 }), "r2 |= 3");
        assert_eq!(disassemble(&BpfInsn::OrReg { dst: 1, src: 2 }), "r1 |= r2");
        assert_eq!(disassemble(&BpfInsn::XorImm { dst: 2, imm: 3 }), "r2 ^= 3");
        assert_eq!(disassemble(&BpfInsn::XorReg { dst: 1, src: 2 }), "r1 ^= r2");
        assert_eq!(disassemble(&BpfInsn::LshImm { dst: 2, imm: 4 }), "r2 <<= 4");
        assert_eq!(
            disassemble(&BpfInsn::LshReg { dst: 1, src: 2 }),
            "r1 <<= r2"
        );
        assert_eq!(disassemble(&BpfInsn::RshImm { dst: 2, imm: 4 }), "r2 >>= 4");
        assert_eq!(
            disassemble(&BpfInsn::RshReg { dst: 1, src: 2 }),
            "r1 >>= r2"
        );
        assert_eq!(
            disassemble(&BpfInsn::ArshImm { dst: 2, imm: 4 }),
            "r2 s>>= 4"
        );
        assert_eq!(
            disassemble(&BpfInsn::ArshReg { dst: 1, src: 2 }),
            "r1 s>>= r2"
        );
    }

    #[test]
    fn disassemble_alu32_forms() {
        // ALU32 uses the kernel's w-register notation
        assert_eq!(
            disassemble(&BpfInsn::Add32Imm { dst: 2, imm: 5 }),
            "w2 += 5"
        );
        assert_eq!(
            disassemble(&BpfInsn::Add32Reg { dst: 1, src: 2 }),
            "w1 += r2"
        );
        assert_eq!(
            disassemble(&BpfInsn::Sub32Imm { dst: 2, imm: 5 }),
            "w2 -= 5"
        );
        assert_eq!(
            disassemble(&BpfInsn::And32Imm { dst: 2, imm: 3 }),
            "w2 &= 3"
        );
        assert_eq!(
            disassemble(&BpfInsn::Or32Reg { dst: 1, src: 2 }),
            "w1 |= r2"
        );
        assert_eq!(
            disassemble(&BpfInsn::Xor32Imm { dst: 2, imm: 3 }),
            "w2 ^= 3"
        );
        assert_eq!(
            disassemble(&BpfInsn::Lsh32Imm { dst: 2, imm: 4 }),
            "w2 <<= 4"
        );
        assert_eq!(
            disassemble(&BpfInsn::Rsh32Imm { dst: 2, imm: 4 }),
            "w2 >>= 4"
        );
        assert_eq!(
            disassemble(&BpfInsn::Arsh32Imm { dst: 2, imm: 4 }),
            "w2 s>>= 4"
        );
    }

    #[test]
    fn disassemble_compare_variants() {
        assert_eq!(
            disassemble(&BpfInsn::Jne {
                dst: 1,
                src: 2,
                offset: 1
            }),
            "if r1 != r2 goto +1"
        );
        assert_eq!(
            disassemble(&BpfInsn::Jge {
                dst: 1,
                src: 2,
                offset: 1
            }),
            "if r1 >= r2 goto +1"
        );
        assert_eq!(
            disassemble(&BpfInsn::Jlt {
                dst: 1,
                src: 2,
                offset: 1
            }),
            "if r1 < r2 goto +1"
        );
        assert_eq!(
            disassemble(&BpfInsn::Jle {
                dst: 1,
                src: 2,
                offset: 1
            }),
            "if r1 <= r2 goto +1"
        );
        assert_eq!(
            disassemble(&BpfInsn::Jsgt {
                dst: 1,
                src: 2,
                offset: 1
            }),
            "if r1 s> r2 goto +1"
        );
        assert_eq!(
            disassemble(&BpfInsn::Jsge {
                dst: 1,
                src: 2,
                offset: 1
            }),
            "if r1 s>= r2 goto +1"
        );
        assert_eq!(
            disassemble(&BpfInsn::Jslt {
                dst: 1,
                src: 2,
                offset: 1
            }),
            "if r1 s< r2 goto +1"
        );
        assert_eq!(
            disassemble(&BpfInsn::Jsle {
                dst: 1,
                src: 2,
                offset: 1
            }),
            "if r1 s<= r2 goto +1"
        );
    }

    #[test]
    fn disassemble_compare_imm_forms() {
        assert_eq!(
            disassemble(&BpfInsn::JeqImm {
                dst: 1,
                imm: 5,
                offset: 2
            }),
            "if r1 == 5 goto +2"
        );
        assert_eq!(
            disassemble(&BpfInsn::JneImm {
                dst: 1,
                imm: 5,
                offset: 2
            }),
            "if r1 != 5 goto +2"
        );
        assert_eq!(
            disassemble(&BpfInsn::JgtImm {
                dst: 1,
                imm: 5,
                offset: 2
            }),
            "if r1 > 5 goto +2"
        );
        assert_eq!(
            disassemble(&BpfInsn::JgeImm {
                dst: 1,
                imm: 5,
                offset: 2
            }),
            "if r1 >= 5 goto +2"
        );
        assert_eq!(
            disassemble(&BpfInsn::JltImm {
                dst: 1,
                imm: 5,
                offset: 2
            }),
            "if r1 < 5 goto +2"
        );
        assert_eq!(
            disassemble(&BpfInsn::JleImm {
                dst: 1,
                imm: 5,
                offset: 2
            }),
            "if r1 <= 5 goto +2"
        );
        assert_eq!(
            disassemble(&BpfInsn::JsgtImm {
                dst: 1,
                imm: -1,
                offset: 2
            }),
            "if r1 s> -1 goto +2"
        );
        assert_eq!(
            disassemble(&BpfInsn::JsgeImm {
                dst: 1,
                imm: -1,
                offset: 2
            }),
            "if r1 s>= -1 goto +2"
        );
        assert_eq!(
            disassemble(&BpfInsn::JsltImm {
                dst: 1,
                imm: -1,
                offset: 2
            }),
            "if r1 s< -1 goto +2"
        );
        assert_eq!(
            disassemble(&BpfInsn::JsleImm {
                dst: 1,
                imm: -1,
                offset: 2
            }),
            "if r1 s<= -1 goto +2"
        );
    }
}
