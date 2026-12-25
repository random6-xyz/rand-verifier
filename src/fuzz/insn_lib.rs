// ── Typed instruction builders, value pools, and the encoder (v0.7, #65) ────

//! Typed building blocks for fuzz program generation, following
//! syzkaller's structured instruction templates
//! ([sys/linux/bpf_prog.txt](https://github.com/google/syzkaller/blob/master/sys/linux/bpf_prog.txt)):
//! builders can only emit decodable instructions (the kernel `struct
//! bpf_insn` encoding), so the generator never produces garbage.
//!
//! This module is deterministic — random selection of values belongs to
//! the generator (`crate::fuzz::gen`, #66).

use crate::insn::{BpfInsn, opcode};

#[cfg(test)]
use crate::insn::parse_insn;

// ── Encoder (the inverse of parse_insn) ─────────────────────────────────────

/// Encode a decoded instruction back into the raw kernel 8-byte
/// encoding (`[code, (src_reg << 4 | dst_reg), off:le16, imm:le32]`).
/// The inverse of `parse_insn`: `parse_insn(&encode(&i)) == Ok(i)` for
/// every builder output. Field rules mirror `parse_insn` — BPF_X forms
/// use `imm = 0`, BPF_K forms use `src_reg = 0`.
pub fn encode(insn: &BpfInsn) -> [u8; 8] {
    let (code, dst, src, off, imm) = match insn {
        // ALU64
        BpfInsn::MovImm { dst, imm } => (opcode::MOV_IMM, *dst, 0, 0, *imm),
        BpfInsn::MovReg { dst, src } => (opcode::MOV_REG, *dst, *src, 0, 0),
        BpfInsn::Mov32Imm { dst, imm } => (opcode::MOV32_IMM, *dst, 0, 0, *imm),
        BpfInsn::Mov32Reg { dst, src } => (opcode::MOV32_REG, *dst, *src, 0, 0),
        BpfInsn::Jset { dst, src, offset } => (opcode::JSET, *dst, *src, *offset, 0),
        BpfInsn::JsetImm { dst, imm, offset } => (opcode::JSET_IMM, *dst, 0, *offset, *imm),
        BpfInsn::Jmp32 {
            dst,
            src,
            imm,
            offset,
            op,
        } => {
            let o = match op {
                crate::insn::Jmp32Op::Eq => (opcode::JMP32_JEQ, opcode::JMP32_JEQ_IMM),
                crate::insn::Jmp32Op::Ne => (opcode::JMP32_JNE, opcode::JMP32_JNE_IMM),
                crate::insn::Jmp32Op::Gt => (opcode::JMP32_JGT, opcode::JMP32_JGT_IMM),
                crate::insn::Jmp32Op::Ge => (opcode::JMP32_JGE, opcode::JMP32_JGE_IMM),
                crate::insn::Jmp32Op::Lt => (opcode::JMP32_JLT, opcode::JMP32_JLT_IMM),
                crate::insn::Jmp32Op::Le => (opcode::JMP32_JLE, opcode::JMP32_JLE_IMM),
                crate::insn::Jmp32Op::Sgt => (opcode::JMP32_JSGT, opcode::JMP32_JSGT_IMM),
                crate::insn::Jmp32Op::Sge => (opcode::JMP32_JSGE, opcode::JMP32_JSGE_IMM),
                crate::insn::Jmp32Op::Slt => (opcode::JMP32_JSLT, opcode::JMP32_JSLT_IMM),
                crate::insn::Jmp32Op::Sle => (opcode::JMP32_JSLE, opcode::JMP32_JSLE_IMM),
                crate::insn::Jmp32Op::Jset => (opcode::JMP32_JSET, opcode::JMP32_JSET_IMM),
            };
            match (src, imm) {
                (Some(s), _) => (o.0, *dst, *s, *offset, 0),
                (_, Some(i)) => (o.1, *dst, 0, *offset, *i),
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
        } => (
            if *size == crate::insn::MemSize::W {
                opcode::ATOMIC_W
            } else {
                opcode::ATOMIC_DW
            },
            *dst,
            *src,
            *offset,
            op.to_imm() | i32::from(*fetch),
        ),
        BpfInsn::LdAbs { size, imm } => (
            match size {
                crate::insn::MemSize::W => opcode::LD_ABS,
                crate::insn::MemSize::H => opcode::LD_ABS_H,
                crate::insn::MemSize::B => opcode::LD_ABS_B,
                crate::insn::MemSize::DW => opcode::LD_ABS_DW,
            },
            0,
            0,
            0,
            *imm,
        ),
        BpfInsn::LdInd { src, size, imm } => (
            match size {
                crate::insn::MemSize::W => opcode::LD_IND,
                crate::insn::MemSize::H => opcode::LD_IND_H,
                crate::insn::MemSize::B => opcode::LD_IND_B,
                crate::insn::MemSize::DW => opcode::LD_IND_DW,
            },
            0,
            *src,
            0,
            *imm,
        ),
        BpfInsn::AddImm { dst, imm } => (opcode::ADD_IMM, *dst, 0, 0, *imm),
        BpfInsn::AddReg { dst, src } => (opcode::ADD_REG, *dst, *src, 0, 0),
        BpfInsn::SubImm { dst, imm } => (opcode::SUB_IMM, *dst, 0, 0, *imm),
        BpfInsn::SubReg { dst, src } => (opcode::SUB_REG, *dst, *src, 0, 0),
        BpfInsn::AndImm { dst, imm } => (opcode::AND_IMM, *dst, 0, 0, *imm),
        BpfInsn::AndReg { dst, src } => (opcode::AND_REG, *dst, *src, 0, 0),
        BpfInsn::OrImm { dst, imm } => (opcode::OR_IMM, *dst, 0, 0, *imm),
        BpfInsn::OrReg { dst, src } => (opcode::OR_REG, *dst, *src, 0, 0),
        BpfInsn::XorImm { dst, imm } => (opcode::XOR_IMM, *dst, 0, 0, *imm),
        BpfInsn::XorReg { dst, src } => (opcode::XOR_REG, *dst, *src, 0, 0),
        BpfInsn::LshImm { dst, imm } => (opcode::LSH_IMM, *dst, 0, 0, *imm),
        BpfInsn::LshReg { dst, src } => (opcode::LSH_REG, *dst, *src, 0, 0),
        BpfInsn::RshImm { dst, imm } => (opcode::RSH_IMM, *dst, 0, 0, *imm),
        BpfInsn::RshReg { dst, src } => (opcode::RSH_REG, *dst, *src, 0, 0),
        BpfInsn::ArshImm { dst, imm } => (opcode::ARSH_IMM, *dst, 0, 0, *imm),
        BpfInsn::ArshReg { dst, src } => (opcode::ARSH_REG, *dst, *src, 0, 0),
        BpfInsn::MulImm { dst, imm, high } => (opcode::MUL_IMM, *dst, 0, high.to_off(), *imm),
        BpfInsn::MulReg { dst, src, high } => (opcode::MUL_REG, *dst, *src, high.to_off(), 0),
        BpfInsn::DivImm { dst, imm } => (opcode::DIV_IMM, *dst, 0, 0, *imm),
        BpfInsn::DivReg { dst, src } => (opcode::DIV_REG, *dst, *src, 0, 0),
        BpfInsn::ModImm { dst, imm } => (opcode::MOD_IMM, *dst, 0, 0, *imm),
        BpfInsn::ModReg { dst, src } => (opcode::MOD_REG, *dst, *src, 0, 0),
        BpfInsn::Neg { dst } => (opcode::NEG, *dst, 0, 0, 0),
        // ALU32
        BpfInsn::Add32Imm { dst, imm } => (opcode::ADD32_IMM, *dst, 0, 0, *imm),
        BpfInsn::Add32Reg { dst, src } => (opcode::ADD32_REG, *dst, *src, 0, 0),
        BpfInsn::Sub32Imm { dst, imm } => (opcode::SUB32_IMM, *dst, 0, 0, *imm),
        BpfInsn::Sub32Reg { dst, src } => (opcode::SUB32_REG, *dst, *src, 0, 0),
        BpfInsn::And32Imm { dst, imm } => (opcode::AND32_IMM, *dst, 0, 0, *imm),
        BpfInsn::And32Reg { dst, src } => (opcode::AND32_REG, *dst, *src, 0, 0),
        BpfInsn::Or32Imm { dst, imm } => (opcode::OR32_IMM, *dst, 0, 0, *imm),
        BpfInsn::Or32Reg { dst, src } => (opcode::OR32_REG, *dst, *src, 0, 0),
        BpfInsn::Xor32Imm { dst, imm } => (opcode::XOR32_IMM, *dst, 0, 0, *imm),
        BpfInsn::Xor32Reg { dst, src } => (opcode::XOR32_REG, *dst, *src, 0, 0),
        BpfInsn::Lsh32Imm { dst, imm } => (opcode::LSH32_IMM, *dst, 0, 0, *imm),
        BpfInsn::Lsh32Reg { dst, src } => (opcode::LSH32_REG, *dst, *src, 0, 0),
        BpfInsn::Rsh32Imm { dst, imm } => (opcode::RSH32_IMM, *dst, 0, 0, *imm),
        BpfInsn::Rsh32Reg { dst, src } => (opcode::RSH32_REG, *dst, *src, 0, 0),
        BpfInsn::Arsh32Imm { dst, imm } => (opcode::ARSH32_IMM, *dst, 0, 0, *imm),
        BpfInsn::Arsh32Reg { dst, src } => (opcode::ARSH32_REG, *dst, *src, 0, 0),
        BpfInsn::Mul32Imm { dst, imm } => (opcode::MUL32_IMM, *dst, 0, 0, *imm),
        BpfInsn::Mul32Reg { dst, src } => (opcode::MUL32_REG, *dst, *src, 0, 0),
        BpfInsn::Div32Imm { dst, imm } => (opcode::DIV32_IMM, *dst, 0, 0, *imm),
        BpfInsn::Div32Reg { dst, src } => (opcode::DIV32_REG, *dst, *src, 0, 0),
        BpfInsn::Mod32Imm { dst, imm } => (opcode::MOD32_IMM, *dst, 0, 0, *imm),
        BpfInsn::Mod32Reg { dst, src } => (opcode::MOD32_REG, *dst, *src, 0, 0),
        BpfInsn::Neg32 { dst } => (opcode::NEG32, *dst, 0, 0, 0),
        // stack accesses — DW only, any base register (#87; the
        // verifier requires a stack pointer at exec time)
        BpfInsn::LdMem {
            dst,
            base,
            offset,
            size,
            sign_extend,
        } => (
            match (size, sign_extend) {
                (crate::insn::MemSize::W, false) => 0x61,
                (crate::insn::MemSize::H, false) => 0x69,
                (crate::insn::MemSize::B, false) => 0x71,
                (crate::insn::MemSize::DW, false) => 0x79,
                // BPF_MEMSX (0x80) with the LDX class (0x01)
                (crate::insn::MemSize::W, true) => 0x81,
                (crate::insn::MemSize::H, true) => 0x89,
                (crate::insn::MemSize::B, true) => 0x91,
                // BPF_LDX|BPF_MEMSX|BPF_DW (0x99) is not in the kernel
                // instruction table; parse_insn rejects it as an unknown
                // opcode, so no decoded instruction reaches this arm. Encode
                // it as 0x99 anyway instead of panicking, keeping encode
                // total for directly constructed instructions.
                (crate::insn::MemSize::DW, true) => 0x99,
            },
            *dst,
            *base,
            *offset,
            0,
        ),
        BpfInsn::StMem {
            src,
            base,
            offset,
            size,
        } => (
            match size {
                crate::insn::MemSize::W => 0x63,
                crate::insn::MemSize::H => 0x6b,
                crate::insn::MemSize::B => 0x73,
                crate::insn::MemSize::DW => 0x7b,
            },
            *base,
            *src,
            *offset,
            0,
        ),
        BpfInsn::StMemImm {
            imm,
            base,
            offset,
            size,
        } => (
            match size {
                crate::insn::MemSize::W => 0x62,
                crate::insn::MemSize::H => 0x6a,
                crate::insn::MemSize::B => 0x72,
                crate::insn::MemSize::DW => 0x7a,
            },
            *base,
            0,
            *offset,
            *imm,
        ),
        // ldimm64 (#89): each entry encodes one 8-byte slot — the
        // instruction pair [LdImm64/LdMap*, LdImm64Second] roundtrips
        // to the kernel's two-slot encoding
        BpfInsn::LdImm64 { dst, imm } => (opcode::LD_IMM64, *dst, 0, 0, *imm as u32 as i32),
        BpfInsn::LdMapFd { dst, fd, .. } => {
            (opcode::LD_IMM64, *dst, opcode::PSEUDO_MAP_FD, 0, *fd as i32)
        }
        BpfInsn::LdMapValue { dst, fd, .. } => (
            opcode::LD_IMM64,
            *dst,
            opcode::PSEUDO_MAP_VALUE,
            0,
            *fd as i32,
        ),
        BpfInsn::LdPseudoFunc { dst, offset } => {
            (opcode::LD_IMM64, *dst, opcode::PSEUDO_FUNC, 0, *offset)
        }
        BpfInsn::LdImm64Second { imm_hi } => (0x00, 0, 0, 0, *imm_hi as i32),
        // compares — register and immediate forms
        BpfInsn::Jeq { dst, src, offset } => (opcode::JEQ, *dst, *src, *offset, 0),
        BpfInsn::Jne { dst, src, offset } => (opcode::JNE, *dst, *src, *offset, 0),
        BpfInsn::Jgt { dst, src, offset } => (opcode::JGT, *dst, *src, *offset, 0),
        BpfInsn::Jge { dst, src, offset } => (opcode::JGE, *dst, *src, *offset, 0),
        BpfInsn::Jlt { dst, src, offset } => (opcode::JLT, *dst, *src, *offset, 0),
        BpfInsn::Jle { dst, src, offset } => (opcode::JLE, *dst, *src, *offset, 0),
        BpfInsn::Jsgt { dst, src, offset } => (opcode::JSGT, *dst, *src, *offset, 0),
        BpfInsn::Jsge { dst, src, offset } => (opcode::JSGE, *dst, *src, *offset, 0),
        BpfInsn::Jslt { dst, src, offset } => (opcode::JSLT, *dst, *src, *offset, 0),
        BpfInsn::Jsle { dst, src, offset } => (opcode::JSLE, *dst, *src, *offset, 0),
        BpfInsn::JeqImm { dst, imm, offset } => (opcode::JEQ_IMM, *dst, 0, *offset, *imm),
        BpfInsn::JneImm { dst, imm, offset } => (opcode::JNE_IMM, *dst, 0, *offset, *imm),
        BpfInsn::JgtImm { dst, imm, offset } => (opcode::JGT_IMM, *dst, 0, *offset, *imm),
        BpfInsn::JgeImm { dst, imm, offset } => (opcode::JGE_IMM, *dst, 0, *offset, *imm),
        BpfInsn::JltImm { dst, imm, offset } => (opcode::JLT_IMM, *dst, 0, *offset, *imm),
        BpfInsn::JleImm { dst, imm, offset } => (opcode::JLE_IMM, *dst, 0, *offset, *imm),
        BpfInsn::JsgtImm { dst, imm, offset } => (opcode::JSGT_IMM, *dst, 0, *offset, *imm),
        BpfInsn::JsgeImm { dst, imm, offset } => (opcode::JSGE_IMM, *dst, 0, *offset, *imm),
        BpfInsn::JsltImm { dst, imm, offset } => (opcode::JSLT_IMM, *dst, 0, *offset, *imm),
        BpfInsn::JsleImm { dst, imm, offset } => (opcode::JSLE_IMM, *dst, 0, *offset, *imm),
        // control
        BpfInsn::Jmp { offset } => (opcode::JMP, 0, 0, *offset, 0),
        BpfInsn::Call { imm } => (opcode::CALL, 0, 0, 0, *imm),
        BpfInsn::CallSub { offset } => (opcode::CALL, 0, 1, 0, *offset),
        BpfInsn::CallKfunc { btf_id } => (opcode::CALL, 0, 2, 0, *btf_id),
        BpfInsn::Exit => (opcode::EXIT, 0, 0, 0, 0),
        BpfInsn::UnwindGoto { offset } => (opcode::JCOND, 0, opcode::UNWIND_GOTO, *offset, 0),
        BpfInsn::UnwindExit => (opcode::EXIT, 0, opcode::UNWIND_EXIT, 0, 0),
    };
    let mut b = [0u8; 8];
    b[0] = code;
    b[1] = (src << 4) | (dst & 0x0F);
    b[2..4].copy_from_slice(&off.to_le_bytes());
    b[4..8].copy_from_slice(&imm.to_le_bytes());
    b
}

// ── Typed builders ──────────────────────────────────────────────────────────

macro_rules! alu_k_builder {
    ($name:ident => $variant:ident) => {
        /// ALU64 with an immediate source (`BPF_K`).
        pub fn $name(dst: u8, imm: i32) -> BpfInsn {
            BpfInsn::$variant { dst, imm }
        }
    };
}
macro_rules! alu_x_builder {
    ($name:ident => $variant:ident) => {
        /// ALU64 with a register source (`BPF_X`).
        pub fn $name(dst: u8, src: u8) -> BpfInsn {
            BpfInsn::$variant { dst, src }
        }
    };
}
macro_rules! alu32_k_builder {
    ($name:ident => $variant:ident) => {
        /// ALU32 (truncating, zero-extending) with an immediate source.
        pub fn $name(dst: u8, imm: i32) -> BpfInsn {
            BpfInsn::$variant { dst, imm }
        }
    };
}
macro_rules! alu32_x_builder {
    ($name:ident => $variant:ident) => {
        /// ALU32 (truncating, zero-extending) with a register source.
        pub fn $name(dst: u8, src: u8) -> BpfInsn {
            BpfInsn::$variant { dst, src }
        }
    };
}
macro_rules! cmp_x_builder {
    ($name:ident => $variant:ident) => {
        /// Conditional compare with a register source (`BPF_J*_X`).
        pub fn $name(dst: u8, src: u8, offset: i16) -> BpfInsn {
            BpfInsn::$variant { dst, src, offset }
        }
    };
}
macro_rules! cmp_k_builder {
    ($name:ident => $variant:ident) => {
        /// Conditional compare with an immediate source (`BPF_J*_K`).
        pub fn $name(dst: u8, imm: i32, offset: i16) -> BpfInsn {
            BpfInsn::$variant { dst, imm, offset }
        }
    };
}

// ALU64 — K forms
alu_k_builder!(mov_imm => MovImm);
alu_k_builder!(add_imm => AddImm);
alu_k_builder!(sub_imm => SubImm);
alu_k_builder!(and_imm => AndImm);
alu_k_builder!(or_imm => OrImm);
alu_k_builder!(xor_imm => XorImm);
alu_k_builder!(lsh_imm => LshImm);
alu_k_builder!(rsh_imm => RshImm);
alu_k_builder!(arsh_imm => ArshImm);
alu32_k_builder!(div32_imm => Div32Imm);
alu32_k_builder!(mod32_imm => Mod32Imm);
alu32_x_builder!(div32_reg => Div32Reg);
alu32_x_builder!(mod32_reg => Mod32Reg);

/// MUL with the HMUL selector (ALU64 only, #132).
pub fn mul_imm(dst: u8, imm: i32, high: crate::insn::MulHigh) -> BpfInsn {
    BpfInsn::MulImm { dst, imm, high }
}

pub fn mul_reg(dst: u8, src: u8, high: crate::insn::MulHigh) -> BpfInsn {
    BpfInsn::MulReg { dst, src, high }
}

pub fn mul32_imm(dst: u8, imm: i32) -> BpfInsn {
    BpfInsn::Mul32Imm { dst, imm }
}

pub fn mul32_reg(dst: u8, src: u8) -> BpfInsn {
    BpfInsn::Mul32Reg { dst, src }
}

/// BPF-to-BPF call (`BPF_PSEUDO_CALL`, #137): the offset is relative to
/// the next instruction.
pub fn call_sub(offset: i32) -> BpfInsn {
    BpfInsn::CallSub { offset }
}

/// BPF_NEG / BPF_NEG32 (#132).
pub fn neg(dst: u8) -> BpfInsn {
    BpfInsn::Neg { dst }
}

pub fn neg32(dst: u8) -> BpfInsn {
    BpfInsn::Neg32 { dst }
}
alu_k_builder!(div_imm => DivImm);
alu_k_builder!(mod_imm => ModImm);
alu_x_builder!(div_reg => DivReg);
alu_x_builder!(mod_reg => ModReg);
// ALU64 — X forms
alu_x_builder!(mov_reg => MovReg);
alu_x_builder!(add_reg => AddReg);
alu_x_builder!(sub_reg => SubReg);
alu_x_builder!(and_reg => AndReg);
alu_x_builder!(or_reg => OrReg);
alu_x_builder!(xor_reg => XorReg);
alu_x_builder!(lsh_reg => LshReg);
alu_x_builder!(rsh_reg => RshReg);
alu_x_builder!(arsh_reg => ArshReg);
// ALU32 — K forms (no MOV32 — MovImm/MovReg are ALU64 only)
alu32_k_builder!(add32_imm => Add32Imm);
alu32_k_builder!(sub32_imm => Sub32Imm);
alu32_k_builder!(and32_imm => And32Imm);
alu32_k_builder!(or32_imm => Or32Imm);
alu32_k_builder!(xor32_imm => Xor32Imm);
alu32_k_builder!(lsh32_imm => Lsh32Imm);
alu32_k_builder!(rsh32_imm => Rsh32Imm);
alu32_k_builder!(arsh32_imm => Arsh32Imm);
// ALU32 — X forms
alu32_x_builder!(add32_reg => Add32Reg);
alu32_x_builder!(sub32_reg => Sub32Reg);
alu32_x_builder!(and32_reg => And32Reg);
alu32_x_builder!(or32_reg => Or32Reg);
alu32_x_builder!(xor32_reg => Xor32Reg);
alu32_x_builder!(lsh32_reg => Lsh32Reg);
alu32_x_builder!(rsh32_reg => Rsh32Reg);
alu32_x_builder!(arsh32_reg => Arsh32Reg);

/// Load an 8-byte stack slot into `dst`: `dst = *(u64 *)(r10 + offset)`.
pub fn ld_stack(dst: u8, offset: i16) -> BpfInsn {
    BpfInsn::LdMem {
        dst,
        base: 10,
        offset,
        size: crate::insn::MemSize::DW,
        sign_extend: false,
    }
}

/// Store `src` into an 8-byte stack slot: `*(u64 *)(r10 + offset) = src`.
pub fn st_stack(src: u8, offset: i16) -> BpfInsn {
    BpfInsn::StMem {
        src,
        base: 10,
        offset,
        size: crate::insn::MemSize::DW,
    }
}

// compares — X forms (dst, src, offset)
cmp_x_builder!(jeq => Jeq);
cmp_x_builder!(jne => Jne);
cmp_x_builder!(jgt => Jgt);
cmp_x_builder!(jge => Jge);
cmp_x_builder!(jlt => Jlt);
cmp_x_builder!(jle => Jle);
cmp_x_builder!(jsgt => Jsgt);
cmp_x_builder!(jsge => Jsge);
cmp_x_builder!(jslt => Jslt);
cmp_x_builder!(jsle => Jsle);
// compares — K forms (dst, imm, offset)
cmp_k_builder!(jeq_imm => JeqImm);
cmp_k_builder!(jne_imm => JneImm);
cmp_k_builder!(jgt_imm => JgtImm);
cmp_k_builder!(jge_imm => JgeImm);
cmp_k_builder!(jlt_imm => JltImm);
cmp_k_builder!(jle_imm => JleImm);
cmp_k_builder!(jsgt_imm => JsgtImm);
cmp_k_builder!(jsge_imm => JsgeImm);
cmp_k_builder!(jslt_imm => JsltImm);
cmp_k_builder!(jsle_imm => JsleImm);

/// Unconditional jump: `goto pc + 1 + offset` (kernel relative offset).
pub fn jmp(offset: i16) -> BpfInsn {
    BpfInsn::Jmp { offset }
}

/// Helper call: `imm` is the kernel helper id (`BPF_JMP|BPF_CALL`).
pub fn call(helper_id: i32) -> BpfInsn {
    BpfInsn::Call { imm: helper_id }
}

/// Program exit (`BPF_JMP|BPF_EXIT`).
pub fn exit() -> BpfInsn {
    BpfInsn::Exit
}

/// `unwind_goto` (#169): the landing-pad jump after a subprog call
/// (`BPF_JMP|BPF_JCOND` with `BPF_UNWIND_GOTO`).
pub fn unwind_goto(offset: i16) -> BpfInsn {
    BpfInsn::UnwindGoto { offset }
}

/// `unwind_exit` (#169): a subprog return that marks the call as unwound
/// (`BPF_JMP|BPF_EXIT` with `BPF_UNWIND_EXIT`).
pub fn unwind_exit() -> BpfInsn {
    BpfInsn::UnwindExit
}

// ── Extra builders for idioms and the structural mutator (#P1-3) ────────────

/// `wDST = IMM` (`BPF_ALU | BPF_MOV | BPF_K`, #136). The immediate is
/// zero-extended into the 64-bit register.
pub fn mov32_imm(dst: u8, imm: i32) -> BpfInsn {
    BpfInsn::Mov32Imm { dst, imm }
}

/// `wDST = wSRC` (`BPF_ALU | BPF_MOV | BPF_X`, #136).
pub fn mov32_reg(dst: u8, src: u8) -> BpfInsn {
    BpfInsn::Mov32Reg { dst, src }
}

/// `if (DST & SRC) != 0 goto off` (`BPF_JMP | BPF_JSET | BPF_X`).
pub fn jset(dst: u8, src: u8, offset: i16) -> BpfInsn {
    BpfInsn::Jset { dst, src, offset }
}

/// `if (DST & IMM) != 0 goto off` (`BPF_JMP | BPF_JSET | BPF_K`).
pub fn jset_imm(dst: u8, imm: i32, offset: i16) -> BpfInsn {
    BpfInsn::JsetImm { dst, imm, offset }
}

/// `if (u32)(DST & SRC) != 0 goto off` (`BPF_JMP32 | BPF_JSET | BPF_X`).
pub fn jset32(dst: u8, src: u8, offset: i16) -> BpfInsn {
    jmp32_reg(dst, src, offset, crate::insn::Jmp32Op::Jset)
}

/// `if (u32)(DST & IMM) != 0 goto off` (`BPF_JMP32 | BPF_JSET | BPF_K`).
pub fn jset32_imm(dst: u8, imm: i32, offset: i16) -> BpfInsn {
    jmp32_imm(dst, imm, offset, crate::insn::Jmp32Op::Jset)
}

/// `BPF_JMP32` compare with a register source.
pub fn jmp32_reg(dst: u8, src: u8, offset: i16, op: crate::insn::Jmp32Op) -> BpfInsn {
    BpfInsn::Jmp32 {
        dst,
        src: Some(src),
        imm: None,
        offset,
        op,
    }
}

/// `BPF_JMP32` compare with an immediate source.
pub fn jmp32_imm(dst: u8, imm: i32, offset: i16, op: crate::insn::Jmp32Op) -> BpfInsn {
    BpfInsn::Jmp32 {
        dst,
        src: None,
        imm: Some(imm),
        offset,
        op,
    }
}

/// `BPF_STX | BPF_ATOMIC`: `[dst + offset] op= src`, with the optional
/// fetch and cmpxchg forms (#133).
pub fn atomic(
    dst: u8,
    src: u8,
    offset: i16,
    size: crate::insn::MemSize,
    op: crate::insn::AtomicOp,
    fetch: bool,
) -> BpfInsn {
    BpfInsn::Atomic {
        dst,
        src,
        offset,
        size,
        op,
        fetch,
    }
}

/// A typed memory load from any base register.
pub fn ld_mem(
    dst: u8,
    base: u8,
    offset: i16,
    size: crate::insn::MemSize,
    sign_extend: bool,
) -> BpfInsn {
    BpfInsn::LdMem {
        dst,
        base,
        offset,
        size,
        sign_extend,
    }
}

/// A typed memory store to any base register.
pub fn st_mem(src: u8, base: u8, offset: i16, size: crate::insn::MemSize) -> BpfInsn {
    BpfInsn::StMem {
        src,
        base,
        offset,
        size,
    }
}

/// `BPF_ST`: store an immediate to memory.
pub fn st_imm(imm: i32, base: u8, offset: i16, size: crate::insn::MemSize) -> BpfInsn {
    BpfInsn::StMemImm {
        imm,
        base,
        offset,
        size,
    }
}

/// Legacy packet load (`BPF_LD | BPF_ABS`): `r0 = *(size *)(packet + imm)`.
pub fn ld_abs(size: crate::insn::MemSize, imm: i32) -> BpfInsn {
    BpfInsn::LdAbs { size, imm }
}

/// Legacy packet load (`BPF_LD | BPF_IND`): `r0 = *(size *)(packet + src + imm)`.
pub fn ld_ind(src: u8, size: crate::insn::MemSize, imm: i32) -> BpfInsn {
    BpfInsn::LdInd { src, size, imm }
}

/// A 64-bit constant load: the two-slot `ldimm64` pair (the second slot
/// is the transparent `LdImm64Second` marker). `key_size`/`value_size` are
/// filled at load time from the map registry for `ld_map_fd`.
pub fn ld_imm64(dst: u8, imm: u64) -> [BpfInsn; 2] {
    [
        BpfInsn::LdImm64 { dst, imm },
        BpfInsn::LdImm64Second {
            imm_hi: (imm >> 32) as u32,
        },
    ]
}

/// A map-fd `ldimm64` pair (`BPF_PSEUDO_MAP_FD`).
pub fn ld_map_fd(dst: u8, fd: u32) -> [BpfInsn; 2] {
    [
        BpfInsn::LdMapFd {
            dst,
            fd,
            key_size: 0,
            value_size: 0,
            map_type: 0,
        },
        BpfInsn::LdImm64Second { imm_hi: 0 },
    ]
}

/// A function-reference `ldimm64` pair (`BPF_PSEUDO_FUNC`): the target
/// is `pc + 1 + offset`.
pub fn ld_pseudo_func(dst: u8, offset: i32) -> [BpfInsn; 2] {
    [
        BpfInsn::LdPseudoFunc { dst, offset },
        BpfInsn::LdImm64Second { imm_hi: 0 },
    ]
}

// ── Value pools ─────────────────────────────────────────────────────────────

/// Interesting 16-bit offsets: syzkaller's `bpf_insn_offsets` pool
/// (sys/linux/bpf_prog.txt). Used for both branch offsets and stack
/// access offsets.
pub const OFFSETS: &[i16] = &[
    0, 1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 80, 128, 256, -1, -2, -4, -8, -12, -16, -32, -64,
];

/// Interesting 32-bit immediates: syzkaller's `bpf_insn_immediates` pool
/// plus the i32 boundary values. Wider boundaries (UINT32_MAX, INT64_*)
/// do not fit the i32 imm field — the ALU32/ALU64 opcode width covers
/// the truncation/extension dimension instead.
pub const IMMEDIATES: &[i32] = &[0, 1, 4, 8, 16, -1, -4, -16, i32::MIN, i32::MAX];

/// Large immediates that force 32/64-bit overflow on ADD/SUB — the
/// stress values for the overflow idiom (#67).
pub const LARGE_IMMEDIATES: &[i32] = &[
    1_000_000_000,
    -1_000_000_000,
    2_000_000_000,
    -2_000_000_000,
    i32::MAX,
    i32::MIN,
    0x7FFF_FFFF,
    -0x4000_0000,
];

/// Every register index R0..R10.
pub const REGS: &[u8] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];

/// Registers usable as ALU/compare operands. R10 is the read-only frame
/// pointer (the kernel rejects arithmetic on it), so it is excluded.
pub const ALU_REGS: &[u8] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9];

/// The opcode family of an instruction, coarser than the individual
/// variants — used for coverage statistics in the campaign runner
/// (#69). The families match the milestone's target dimensions.
pub fn opcode_family(insn: &BpfInsn) -> &'static str {
    match insn {
        BpfInsn::MovImm { .. }
        | BpfInsn::MovReg { .. }
        | BpfInsn::AddImm { .. }
        | BpfInsn::AddReg { .. }
        | BpfInsn::SubImm { .. }
        | BpfInsn::SubReg { .. }
        | BpfInsn::AndImm { .. }
        | BpfInsn::AndReg { .. }
        | BpfInsn::OrImm { .. }
        | BpfInsn::OrReg { .. }
        | BpfInsn::XorImm { .. }
        | BpfInsn::XorReg { .. }
        | BpfInsn::LshImm { .. }
        | BpfInsn::LshReg { .. }
        | BpfInsn::RshImm { .. }
        | BpfInsn::RshReg { .. }
        | BpfInsn::ArshImm { .. }
        | BpfInsn::ArshReg { .. }
        | BpfInsn::MulImm { .. }
        | BpfInsn::MulReg { .. }
        | BpfInsn::DivImm { .. }
        | BpfInsn::DivReg { .. }
        | BpfInsn::ModImm { .. }
        | BpfInsn::ModReg { .. }
        | BpfInsn::Neg { .. } => "alu64",
        BpfInsn::Mov32Imm { .. }
        | BpfInsn::Mov32Reg { .. }
        | BpfInsn::Add32Imm { .. }
        | BpfInsn::Add32Reg { .. }
        | BpfInsn::Sub32Imm { .. }
        | BpfInsn::Sub32Reg { .. }
        | BpfInsn::And32Imm { .. }
        | BpfInsn::And32Reg { .. }
        | BpfInsn::Or32Imm { .. }
        | BpfInsn::Or32Reg { .. }
        | BpfInsn::Xor32Imm { .. }
        | BpfInsn::Xor32Reg { .. }
        | BpfInsn::Lsh32Imm { .. }
        | BpfInsn::Lsh32Reg { .. }
        | BpfInsn::Rsh32Imm { .. }
        | BpfInsn::Rsh32Reg { .. }
        | BpfInsn::Arsh32Imm { .. }
        | BpfInsn::Arsh32Reg { .. }
        | BpfInsn::Mul32Imm { .. }
        | BpfInsn::Mul32Reg { .. }
        | BpfInsn::Div32Imm { .. }
        | BpfInsn::Div32Reg { .. }
        | BpfInsn::Mod32Imm { .. }
        | BpfInsn::Mod32Reg { .. }
        | BpfInsn::Neg32 { .. } => "alu32",
        BpfInsn::Jset { .. }
        | BpfInsn::JsetImm { .. }
        | BpfInsn::Jmp32 { .. }
        | BpfInsn::Jeq { .. }
        | BpfInsn::JeqImm { .. }
        | BpfInsn::Jne { .. }
        | BpfInsn::JneImm { .. } => "cmp_eq",
        BpfInsn::Jgt { .. }
        | BpfInsn::JgtImm { .. }
        | BpfInsn::Jge { .. }
        | BpfInsn::JgeImm { .. }
        | BpfInsn::Jlt { .. }
        | BpfInsn::JltImm { .. }
        | BpfInsn::Jle { .. }
        | BpfInsn::JleImm { .. } => "cmp_unsigned",
        BpfInsn::Jsgt { .. }
        | BpfInsn::JsgtImm { .. }
        | BpfInsn::Jsge { .. }
        | BpfInsn::JsgeImm { .. }
        | BpfInsn::Jslt { .. }
        | BpfInsn::JsltImm { .. }
        | BpfInsn::Jsle { .. }
        | BpfInsn::JsleImm { .. } => "cmp_signed",
        BpfInsn::LdMem { .. } | BpfInsn::StMem { .. } | BpfInsn::StMemImm { .. } => "stack",
        BpfInsn::LdImm64 { .. }
        | BpfInsn::LdMapFd { .. }
        | BpfInsn::LdMapValue { .. }
        | BpfInsn::LdPseudoFunc { .. }
        | BpfInsn::LdImm64Second { .. } => "ldimm64",
        BpfInsn::Call { .. } => "helper",
        BpfInsn::CallSub { .. } | BpfInsn::CallKfunc { .. } => "subcall",
        BpfInsn::Atomic { .. } => "atomic",
        BpfInsn::LdAbs { .. } | BpfInsn::LdInd { .. } => "ldabs",
        BpfInsn::Jmp { .. } | BpfInsn::UnwindGoto { .. } => "jmp",
        BpfInsn::Exit | BpfInsn::UnwindExit => "exit",
    }
}

// ── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::insn_bytes;

    /// One builder output per supported opcode — the exhaustive builder
    /// inventory. Used by the round-trip and coverage tests.
    fn all_builders() -> Vec<BpfInsn> {
        vec![
            // ALU64 K/X
            mov_imm(0, 0),
            mov_reg(0, 1),
            add_imm(1, 0),
            add_reg(1, 2),
            sub_imm(2, 0),
            sub_reg(2, 3),
            and_imm(3, 0),
            and_reg(3, 4),
            or_imm(4, 0),
            or_reg(4, 5),
            xor_imm(5, 0),
            xor_reg(5, 6),
            lsh_imm(6, 0),
            lsh_reg(6, 7),
            rsh_imm(7, 0),
            rsh_reg(7, 8),
            arsh_imm(8, 0),
            arsh_reg(8, 9),
            // ALU32 K/X
            add32_imm(1, 0),
            add32_reg(1, 2),
            sub32_imm(2, 0),
            sub32_reg(2, 3),
            and32_imm(3, 0),
            and32_reg(3, 4),
            or32_imm(4, 0),
            or32_reg(4, 5),
            xor32_imm(5, 0),
            xor32_reg(5, 6),
            lsh32_imm(6, 0),
            lsh32_reg(6, 7),
            rsh32_imm(7, 0),
            rsh32_reg(7, 8),
            arsh32_imm(8, 0),
            arsh32_reg(8, 9),
            // stack
            ld_stack(6, -8),
            st_stack(6, -8),
            // compares X
            jeq(0, 1, 1),
            jne(0, 1, 1),
            jgt(0, 1, 1),
            jge(0, 1, 1),
            jlt(0, 1, 1),
            jle(0, 1, 1),
            jsgt(0, 1, 1),
            jsge(0, 1, 1),
            jslt(0, 1, 1),
            jsle(0, 1, 1),
            // compares K
            jeq_imm(0, 0, 1),
            jne_imm(0, 0, 1),
            jgt_imm(0, 0, 1),
            jge_imm(0, 0, 1),
            jlt_imm(0, 0, 1),
            jle_imm(0, 0, 1),
            jsgt_imm(0, 0, 1),
            jsge_imm(0, 0, 1),
            jslt_imm(0, 0, 1),
            jsle_imm(0, 0, 1),
            // control
            jmp(1),
            call(7),
            exit(),
            unwind_goto(1),
            unwind_exit(),
            // extended builders for idioms / structural mutator
            mov32_imm(1, 0),
            mov32_reg(1, 2),
            jset(0, 1, 1),
            jset_imm(0, 0, 1),
            jmp32_reg(0, 1, 1, crate::insn::Jmp32Op::Sgt),
            jmp32_imm(0, 0, 1, crate::insn::Jmp32Op::Gt),
            jset32(0, 1, 1),
            jset32_imm(0, 0, 1),
            atomic(
                10,
                1,
                -8,
                crate::insn::MemSize::DW,
                crate::insn::AtomicOp::Add,
                true,
            ),
            atomic(
                10,
                1,
                -8,
                crate::insn::MemSize::W,
                crate::insn::AtomicOp::Xor,
                false,
            ),
            ld_abs(crate::insn::MemSize::W, 0),
            ld_ind(1, crate::insn::MemSize::H, 0),
            ld_mem(0, 10, -8, crate::insn::MemSize::DW, false),
            st_mem(0, 10, -8, crate::insn::MemSize::DW),
            st_imm(0, 10, -8, crate::insn::MemSize::DW),
        ]
    }

    /// Every builder output must encode and decode back to itself.
    #[test]
    fn encode_roundtrip() {
        for insn in all_builders() {
            let bytes = encode(&insn);
            let decoded =
                parse_insn(&bytes).unwrap_or_else(|e| panic!("{insn:?} failed to decode: {e}"));
            assert_eq!(decoded, insn, "round-trip mismatch");
        }
    }

    /// The encoder must reproduce the exact kernel byte encoding.
    #[test]
    fn encode_known_bytes() {
        assert_eq!(
            encode(&mov_imm(0, 42)),
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 42)
        );
        assert_eq!(
            encode(&add_reg(0, 2)),
            insn_bytes(opcode::ADD_REG, 0, 2, 0, 0)
        );
        assert_eq!(
            encode(&add32_imm(3, -1)),
            insn_bytes(opcode::ADD32_IMM, 3, 0, 0, -1)
        );
        assert_eq!(
            encode(&jeq_imm(1, 0, 2)),
            insn_bytes(opcode::JEQ_IMM, 1, 0, 2, 0)
        );
        assert_eq!(
            encode(&ld_stack(6, -8)),
            insn_bytes(opcode::LD_STACK, 6, 10, -8, 0)
        );
        assert_eq!(
            encode(&st_stack(6, -8)),
            insn_bytes(opcode::ST_STACK, 10, 6, -8, 0)
        );
        assert_eq!(encode(&call(7)), insn_bytes(opcode::CALL, 0, 0, 0, 7));
        assert_eq!(encode(&exit()), insn_bytes(opcode::EXIT, 0, 0, 0, 0));
        assert_eq!(
            encode(&unwind_goto(4)),
            insn_bytes(opcode::JCOND, 0, opcode::UNWIND_GOTO, 4, 0)
        );
        assert_eq!(
            encode(&unwind_exit()),
            insn_bytes(opcode::EXIT, 0, opcode::UNWIND_EXIT, 0, 0)
        );
    }

    /// The builder inventory covers exactly the supported opcode table:
    /// every opcode constant decodes from some builder output, and no
    /// builder output uses an opcode outside the table.
    #[test]
    fn opcode_coverage() {
        let supported = [
            opcode::MOV_IMM,
            opcode::MOV_REG,
            opcode::ADD_IMM,
            opcode::ADD_REG,
            opcode::SUB_IMM,
            opcode::SUB_REG,
            opcode::AND_IMM,
            opcode::AND_REG,
            opcode::OR_IMM,
            opcode::OR_REG,
            opcode::XOR_IMM,
            opcode::XOR_REG,
            opcode::LSH_IMM,
            opcode::LSH_REG,
            opcode::RSH_IMM,
            opcode::RSH_REG,
            opcode::ARSH_IMM,
            opcode::ARSH_REG,
            opcode::ADD32_IMM,
            opcode::ADD32_REG,
            opcode::SUB32_IMM,
            opcode::SUB32_REG,
            opcode::AND32_IMM,
            opcode::AND32_REG,
            opcode::OR32_IMM,
            opcode::OR32_REG,
            opcode::XOR32_IMM,
            opcode::XOR32_REG,
            opcode::LSH32_IMM,
            opcode::LSH32_REG,
            opcode::RSH32_IMM,
            opcode::RSH32_REG,
            opcode::ARSH32_IMM,
            opcode::ARSH32_REG,
            opcode::LD_STACK,
            opcode::ST_STACK,
            opcode::JEQ,
            opcode::JEQ_IMM,
            opcode::JNE,
            opcode::JNE_IMM,
            opcode::JGT,
            opcode::JGT_IMM,
            opcode::JGE,
            opcode::JGE_IMM,
            opcode::JLT,
            opcode::JLT_IMM,
            opcode::JLE,
            opcode::JLE_IMM,
            opcode::JSGT,
            opcode::JSGT_IMM,
            opcode::JSGE,
            opcode::JSGE_IMM,
            opcode::JSLT,
            opcode::JSLT_IMM,
            opcode::JSLE,
            opcode::JSLE_IMM,
            opcode::JMP,
            opcode::CALL,
            opcode::EXIT,
            opcode::JCOND,
            opcode::MOV32_IMM,
            opcode::MOV32_REG,
            opcode::JSET,
            opcode::JSET_IMM,
            opcode::JMP32_JGT_IMM,
            opcode::JMP32_JSGT,
            opcode::JMP32_JSET_IMM,
            opcode::JMP32_JSET,
            opcode::ATOMIC_DW,
            opcode::ATOMIC_W,
            opcode::LD_ABS,
            opcode::LD_IND_H,
            0x7a, // st_imm DW (`BPF_ST|BPF_MEM|BPF_DW`)
        ];

        let mut builder_codes: Vec<u8> = all_builders().iter().map(|i| encode(i)[0]).collect();
        builder_codes.sort_unstable();
        // selectors share an opcode (unwind_exit uses BPF_EXIT), so the
        // coverage comparison is over the distinct opcode set.
        builder_codes.dedup();
        let mut supported_codes = supported.to_vec();
        supported_codes.sort_unstable();
        supported_codes.dedup();

        assert_eq!(
            builder_codes, supported_codes,
            "builder inventory and the opcode table drifted apart"
        );
    }

    /// The two-slot pair helpers encode and decode as the kernel's
    /// ldimm64 forms.
    #[test]
    fn pair_builder_roundtrip() {
        for pair in [
            ld_imm64(2, 0x1234_5678_9abc_def0),
            ld_map_fd(1, 7),
            ld_pseudo_func(2, -3),
        ] {
            let bytes: Vec<u8> = pair.iter().flat_map(encode).collect();
            let decoded = crate::insn::decode_program(&bytes).expect("decode pair");
            assert_eq!(decoded, pair);
        }
    }

    /// The value pools stay within their field widths and carry the
    /// boundary values the fuzzer relies on.
    #[test]
    fn value_pool_bounds() {
        assert!(OFFSETS.contains(&0));
        assert!(OFFSETS.contains(&256));
        assert!(OFFSETS.contains(&-64));
        assert!(IMMEDIATES.contains(&i32::MIN));
        assert!(IMMEDIATES.contains(&i32::MAX));
        assert!(IMMEDIATES.contains(&0));
        assert!(IMMEDIATES.contains(&-1));
        assert_eq!(REGS.len(), 11);
        assert!(REGS.contains(&10));
        assert_eq!(ALU_REGS.len(), 10);
        assert!(!ALU_REGS.contains(&10), "R10 must not be an ALU operand");
    }

    /// Every instruction the decoder accepts re-encodes without panicking
    /// and decodes back to itself. In particular 0x99
    /// (BPF_LDX|BPF_MEMSX|BPF_DW) is rejected at decode, so no decoded
    /// instruction can reach an invalid MEMSX encoding.
    #[test]
    fn decoded_instructions_roundtrip_through_encode() {
        for op in 0u8..=255 {
            for (dst, src, off, imm) in [
                (0u8, 0u8, 0i16, 0i32),
                (1, 0, 0, 0),
                (0, 1, 0, 0),
                (0, 0, 1, 0),
                (0, 0, 0, 1),
                (10, 10, -8, -1),
            ] {
                let bytes = insn_bytes(op, dst, src, off, imm);
                let Ok(insn) = parse_insn(&bytes) else {
                    continue;
                };
                let reencoded = encode(&insn);
                let decoded = parse_insn(&reencoded).unwrap_or_else(|e| {
                    panic!(
                        "op {op:#04x}: {insn:?} re-encoded to {reencoded:?} which fails to decode: {e}"
                    )
                });
                assert_eq!(decoded, insn, "op {op:#04x} round-trip mismatch");
            }
        }
        // 0x99 is rejected as an unknown opcode (kernel: MEMSX has no
        // DW size), so it never becomes a BpfInsn to encode.
        assert!(matches!(
            parse_insn(&insn_bytes(0x99, 0, 10, -8, 0)),
            Err(crate::insn::DecodeError::UnknownOpcode { op: 0x99 })
        ));
        // Encoding a directly constructed LDX|MEMSX|DW stays panic-free.
        assert_eq!(
            encode(&ld_mem(0, 10, -8, crate::insn::MemSize::DW, true))[0],
            0x99
        );
    }
}
