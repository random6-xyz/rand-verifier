// ── Seed-based mutation (v0.7, #71) ─────────────────────────────────────────

//! Mutation of known-good seed programs (syzkaller's `prog/mutation.go`
//! strategies: argument replacement, insert/delete, splice). The corpus
//! fixtures are verdict-known seeds; a mutation that flips a verdict
//! exposes a boundary in the verifier's reasoning.
//!
//! Mutations happen at the `BpfInsn` level (never raw bytes), so the
//! output always decodes. Structural validity is enforced here:
//! [`Mutator::try_mutate`] runs the nano checks (`add_subprog` +
//! `check_cfg`) and returns `None` for invalid mutants — the runner
//! counts the drop rate. The frame is preserved (the r0 init and the
//! trailing EXIT are never mutated), which keeps the validity rate
//! high.

use crate::cfg::{add_subprog, check_cfg};
use crate::fuzz::generator::gen_body_insn;
use crate::fuzz::idiom::{self, Idiom};
use crate::fuzz::insn_lib::{ALU_REGS, IMMEDIATES, OFFSETS, encode};
use crate::fuzz::prng::SplitMix64;
use crate::insn::{BpfInsn, Jmp32Op};

/// Immediate values seen in verifier-log-style constants: boundary
/// widths, alignment/size values, and sign/overflow edges. The mutator
/// uses this pool for the kernel-log-like constant replacement strategy;
/// callers can supply their own list through
/// [`Mutator::replace_immediate_with`].
pub const KERNEL_LOG_IMMEDIATES: &[i32] = &[
    0,
    1,
    2,
    3,
    4,
    7,
    8,
    16,
    32,
    64,
    255,
    256,
    512,
    4096,
    -1,
    -2,
    -4,
    -8,
    -16,
    -32,
    i32::MIN,
    i32::MAX,
    1_000_000_000,
];

/// Whether `imm` is decodable for the immediate field of `insn`
/// (DIV/MOD immediate zero is a decode rejection, not a fuzz input).
fn imm_decodable(insn: &BpfInsn, imm: i32) -> bool {
    !(imm == 0
        && matches!(
            insn,
            BpfInsn::DivImm { .. }
                | BpfInsn::ModImm { .. }
                | BpfInsn::Div32Imm { .. }
                | BpfInsn::Mod32Imm { .. }
        ))
}

/// A complete structural validation of a BpfInsn program: encode and
/// decode back (the kernel decoder accepts it), resolve subprograms,
/// check the CFG, and enforce unwind placement.
fn program_is_valid(insns: &[BpfInsn]) -> bool {
    let bytes: Vec<u8> = insns.iter().flat_map(encode).collect();
    if crate::insn::decode_program(&bytes).is_err() {
        return false;
    }
    let Ok(subprogs) = add_subprog(insns) else {
        return false;
    };
    if check_cfg(insns, &subprogs).is_err() {
        return false;
    }
    crate::cfg::check_unwind_placement(insns).is_ok()
}

/// The PC-relative offset of a branch/jump or BPF-to-BPF call, if the
/// instruction carries one.
fn branch_offset(insn: &BpfInsn) -> Option<i64> {
    match insn {
        BpfInsn::CallSub { offset } | BpfInsn::LdPseudoFunc { offset, .. } => Some(*offset as i64),
        BpfInsn::Jmp { offset }
        | BpfInsn::UnwindGoto { offset }
        | BpfInsn::Jeq { offset, .. }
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
        | BpfInsn::Jmp32 { offset, .. } => Some(*offset as i64),
        _ => None,
    }
}

/// Rewrite the offset field of a branch/jump/call to `new_offset`,
/// returning false when the offset does not fit its field width.
fn set_branch_offset(insn: &mut BpfInsn, new_offset: i64) -> bool {
    let Ok(off16) = i16::try_from(new_offset) else {
        return false;
    };
    match insn {
        BpfInsn::CallSub { offset } | BpfInsn::LdPseudoFunc { offset, .. } => {
            match i32::try_from(new_offset) {
                Ok(v) => {
                    *offset = v;
                    true
                }
                Err(_) => false,
            }
        }
        BpfInsn::Jmp { offset }
        | BpfInsn::UnwindGoto { offset }
        | BpfInsn::Jeq { offset, .. }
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
        | BpfInsn::Jmp32 { offset, .. } => {
            *offset = off16;
            true
        }
        _ => true,
    }
}

/// Structural insert/delete/replace with branch and call offset fixup.
///
/// Removes `remove` instructions at `pos`, inserts `insert` there, and
/// rewrites every surviving branch/jump/`call_sub` offset so its target
/// points at the same logical instruction. Returns `None` when a
/// surviving branch targeted a removed instruction, when a target falls
/// out of range, or when an offset no longer fits its field.
pub fn fix_offsets_after_edit(
    insns: &[BpfInsn],
    pos: usize,
    remove: usize,
    insert: &[BpfInsn],
) -> Option<Vec<BpfInsn>> {
    let removed_end = pos.checked_add(remove)?;
    if pos > insns.len() || removed_end > insns.len() {
        return None;
    }
    let inserted_len = insert.len();
    let new_len = insns.len() - remove + inserted_len;
    let map_pc = |old: usize| -> Option<usize> {
        if old < pos {
            Some(old)
        } else if old >= removed_end {
            Some(old - remove + inserted_len)
        } else {
            None
        }
    };
    let mut out = Vec::with_capacity(new_len);
    out.extend_from_slice(&insns[..pos]);
    out.extend_from_slice(insert);
    out.extend_from_slice(&insns[removed_end..]);

    for old_pc in 0..insns.len() {
        if old_pc >= pos && old_pc < removed_end {
            continue;
        }
        let Some(off) = branch_offset(&insns[old_pc]) else {
            continue;
        };
        let old_target = old_pc as i64 + 1 + off;
        if old_target < 0 || old_target as usize >= insns.len() {
            return None;
        }
        let new_target = map_pc(old_target as usize)?;
        let new_pc = map_pc(old_pc)?;
        if new_pc >= out.len() || new_target >= out.len() {
            return None;
        }
        let new_off = new_target as i64 - (new_pc as i64 + 1);
        if !set_branch_offset(&mut out[new_pc], new_off) {
            return None;
        }
    }
    Some(out)
}

/// Splice a complete idiom body into a seed by replacing the main
/// program's trailing EXIT with the body. Surrounding branch/call
/// offsets are fixed up (branches that targeted the old exit land on
/// the idiom's exit); returns `None` if the result would not be
/// decodable and CFG-valid.
pub fn splice_idiom_body(insns: &[BpfInsn], body: &[BpfInsn]) -> Option<Vec<BpfInsn>> {
    if body.is_empty()
        || !matches!(body.last(), Some(BpfInsn::Exit | BpfInsn::UnwindExit))
        || insns.len() < 2
    {
        return None;
    }
    let subprogs = add_subprog(insns).ok()?;
    let main_end = subprogs.get(1).copied().unwrap_or(insns.len() as u32) as usize;
    if main_end < 2 {
        return None;
    }
    let exit_idx = main_end - 1;
    if !matches!(insns[exit_idx], BpfInsn::Exit | BpfInsn::UnwindExit) {
        return None;
    }
    let body_len = body.len();
    let old_to_new_pc = |old: usize| -> Option<usize> {
        if old == exit_idx {
            None
        } else if old < exit_idx {
            Some(old)
        } else {
            Some(old - 1 + body_len)
        }
    };
    let mut out = Vec::with_capacity(insns.len() - 1 + body_len);
    out.extend_from_slice(&insns[..exit_idx]);
    out.extend_from_slice(body);
    out.extend_from_slice(&insns[exit_idx + 1..]);
    let new_exit = exit_idx + body_len - 1;
    for old_pc in 0..insns.len() {
        if old_pc == exit_idx {
            continue;
        }
        let Some(off) = branch_offset(&insns[old_pc]) else {
            continue;
        };
        let old_target = old_pc as i64 + 1 + off;
        if old_target < 0 || old_target as usize >= insns.len() {
            return None;
        }
        let old_target = old_target as usize;
        let new_target = if old_target == exit_idx {
            new_exit
        } else {
            old_to_new_pc(old_target)?
        };
        let new_pc = old_to_new_pc(old_pc)?;
        let new_off = new_target as i64 - (new_pc as i64 + 1);
        if !set_branch_offset(&mut out[new_pc], new_off) {
            return None;
        }
    }
    program_is_valid(&out).then_some(out)
}

/// Toggle an ALU32 operation to its ALU64 form and vice versa. Returns
/// `None` when the instruction has no width pair (MUL with a high-half
/// selector, compares, memory ops, etc.).
pub fn toggle_alu_width(insn: &BpfInsn) -> Option<BpfInsn> {
    Some(match insn {
        BpfInsn::MovImm { dst, imm } => BpfInsn::Mov32Imm {
            dst: *dst,
            imm: *imm,
        },
        BpfInsn::Mov32Imm { dst, imm } => BpfInsn::MovImm {
            dst: *dst,
            imm: *imm,
        },
        BpfInsn::MovReg { dst, src } => BpfInsn::Mov32Reg {
            dst: *dst,
            src: *src,
        },
        BpfInsn::Mov32Reg { dst, src } => BpfInsn::MovReg {
            dst: *dst,
            src: *src,
        },
        BpfInsn::AddImm { dst, imm } => BpfInsn::Add32Imm {
            dst: *dst,
            imm: *imm,
        },
        BpfInsn::Add32Imm { dst, imm } => BpfInsn::AddImm {
            dst: *dst,
            imm: *imm,
        },
        BpfInsn::AddReg { dst, src } => BpfInsn::Add32Reg {
            dst: *dst,
            src: *src,
        },
        BpfInsn::Add32Reg { dst, src } => BpfInsn::AddReg {
            dst: *dst,
            src: *src,
        },
        BpfInsn::SubImm { dst, imm } => BpfInsn::Sub32Imm {
            dst: *dst,
            imm: *imm,
        },
        BpfInsn::Sub32Imm { dst, imm } => BpfInsn::SubImm {
            dst: *dst,
            imm: *imm,
        },
        BpfInsn::SubReg { dst, src } => BpfInsn::Sub32Reg {
            dst: *dst,
            src: *src,
        },
        BpfInsn::Sub32Reg { dst, src } => BpfInsn::SubReg {
            dst: *dst,
            src: *src,
        },
        BpfInsn::AndImm { dst, imm } => BpfInsn::And32Imm {
            dst: *dst,
            imm: *imm,
        },
        BpfInsn::And32Imm { dst, imm } => BpfInsn::AndImm {
            dst: *dst,
            imm: *imm,
        },
        BpfInsn::AndReg { dst, src } => BpfInsn::And32Reg {
            dst: *dst,
            src: *src,
        },
        BpfInsn::And32Reg { dst, src } => BpfInsn::AndReg {
            dst: *dst,
            src: *src,
        },
        BpfInsn::OrImm { dst, imm } => BpfInsn::Or32Imm {
            dst: *dst,
            imm: *imm,
        },
        BpfInsn::Or32Imm { dst, imm } => BpfInsn::OrImm {
            dst: *dst,
            imm: *imm,
        },
        BpfInsn::OrReg { dst, src } => BpfInsn::Or32Reg {
            dst: *dst,
            src: *src,
        },
        BpfInsn::Or32Reg { dst, src } => BpfInsn::OrReg {
            dst: *dst,
            src: *src,
        },
        BpfInsn::XorImm { dst, imm } => BpfInsn::Xor32Imm {
            dst: *dst,
            imm: *imm,
        },
        BpfInsn::Xor32Imm { dst, imm } => BpfInsn::XorImm {
            dst: *dst,
            imm: *imm,
        },
        BpfInsn::XorReg { dst, src } => BpfInsn::Xor32Reg {
            dst: *dst,
            src: *src,
        },
        BpfInsn::Xor32Reg { dst, src } => BpfInsn::XorReg {
            dst: *dst,
            src: *src,
        },
        BpfInsn::LshImm { dst, imm } => BpfInsn::Lsh32Imm {
            dst: *dst,
            imm: *imm,
        },
        BpfInsn::Lsh32Imm { dst, imm } => BpfInsn::LshImm {
            dst: *dst,
            imm: *imm,
        },
        BpfInsn::LshReg { dst, src } => BpfInsn::Lsh32Reg {
            dst: *dst,
            src: *src,
        },
        BpfInsn::Lsh32Reg { dst, src } => BpfInsn::LshReg {
            dst: *dst,
            src: *src,
        },
        BpfInsn::RshImm { dst, imm } => BpfInsn::Rsh32Imm {
            dst: *dst,
            imm: *imm,
        },
        BpfInsn::Rsh32Imm { dst, imm } => BpfInsn::RshImm {
            dst: *dst,
            imm: *imm,
        },
        BpfInsn::RshReg { dst, src } => BpfInsn::Rsh32Reg {
            dst: *dst,
            src: *src,
        },
        BpfInsn::Rsh32Reg { dst, src } => BpfInsn::RshReg {
            dst: *dst,
            src: *src,
        },
        BpfInsn::ArshImm { dst, imm } => BpfInsn::Arsh32Imm {
            dst: *dst,
            imm: *imm,
        },
        BpfInsn::Arsh32Imm { dst, imm } => BpfInsn::ArshImm {
            dst: *dst,
            imm: *imm,
        },
        BpfInsn::ArshReg { dst, src } => BpfInsn::Arsh32Reg {
            dst: *dst,
            src: *src,
        },
        BpfInsn::Arsh32Reg { dst, src } => BpfInsn::ArshReg {
            dst: *dst,
            src: *src,
        },
        BpfInsn::MulImm {
            dst,
            imm,
            high: crate::insn::MulHigh::Low,
        } => BpfInsn::Mul32Imm {
            dst: *dst,
            imm: *imm,
        },
        BpfInsn::Mul32Imm { dst, imm } => BpfInsn::MulImm {
            dst: *dst,
            imm: *imm,
            high: crate::insn::MulHigh::Low,
        },
        BpfInsn::MulReg {
            dst,
            src,
            high: crate::insn::MulHigh::Low,
        } => BpfInsn::Mul32Reg {
            dst: *dst,
            src: *src,
        },
        BpfInsn::Mul32Reg { dst, src } => BpfInsn::MulReg {
            dst: *dst,
            src: *src,
            high: crate::insn::MulHigh::Low,
        },
        BpfInsn::DivImm { dst, imm } => BpfInsn::Div32Imm {
            dst: *dst,
            imm: *imm,
        },
        BpfInsn::Div32Imm { dst, imm } => BpfInsn::DivImm {
            dst: *dst,
            imm: *imm,
        },
        BpfInsn::DivReg { dst, src } => BpfInsn::Div32Reg {
            dst: *dst,
            src: *src,
        },
        BpfInsn::Div32Reg { dst, src } => BpfInsn::DivReg {
            dst: *dst,
            src: *src,
        },
        BpfInsn::ModImm { dst, imm } => BpfInsn::Mod32Imm {
            dst: *dst,
            imm: *imm,
        },
        BpfInsn::Mod32Imm { dst, imm } => BpfInsn::ModImm {
            dst: *dst,
            imm: *imm,
        },
        BpfInsn::ModReg { dst, src } => BpfInsn::Mod32Reg {
            dst: *dst,
            src: *src,
        },
        BpfInsn::Mod32Reg { dst, src } => BpfInsn::ModReg {
            dst: *dst,
            src: *src,
        },
        BpfInsn::Neg { dst } => BpfInsn::Neg32 { dst: *dst },
        BpfInsn::Neg32 { dst } => BpfInsn::Neg { dst: *dst },
        _ => return None,
    })
}

/// Toggle unsigned and signed forms of a comparison (`JGT <-> JSGT`,
/// `JGE <-> JSGE`, `JLT <-> JSLT`, `JLE <-> JSLE`), for register,
/// immediate, and JMP32 compare forms. Equality/bit tests have no
/// signedness and return `None`.
pub fn toggle_cmp_signedness(insn: &BpfInsn) -> Option<BpfInsn> {
    Some(match insn {
        BpfInsn::Jgt { dst, src, offset } => BpfInsn::Jsgt {
            dst: *dst,
            src: *src,
            offset: *offset,
        },
        BpfInsn::Jsgt { dst, src, offset } => BpfInsn::Jgt {
            dst: *dst,
            src: *src,
            offset: *offset,
        },
        BpfInsn::Jge { dst, src, offset } => BpfInsn::Jsge {
            dst: *dst,
            src: *src,
            offset: *offset,
        },
        BpfInsn::Jsge { dst, src, offset } => BpfInsn::Jge {
            dst: *dst,
            src: *src,
            offset: *offset,
        },
        BpfInsn::Jlt { dst, src, offset } => BpfInsn::Jslt {
            dst: *dst,
            src: *src,
            offset: *offset,
        },
        BpfInsn::Jslt { dst, src, offset } => BpfInsn::Jlt {
            dst: *dst,
            src: *src,
            offset: *offset,
        },
        BpfInsn::Jle { dst, src, offset } => BpfInsn::Jsle {
            dst: *dst,
            src: *src,
            offset: *offset,
        },
        BpfInsn::Jsle { dst, src, offset } => BpfInsn::Jle {
            dst: *dst,
            src: *src,
            offset: *offset,
        },
        BpfInsn::JgtImm { dst, imm, offset } => BpfInsn::JsgtImm {
            dst: *dst,
            imm: *imm,
            offset: *offset,
        },
        BpfInsn::JsgtImm { dst, imm, offset } => BpfInsn::JgtImm {
            dst: *dst,
            imm: *imm,
            offset: *offset,
        },
        BpfInsn::JgeImm { dst, imm, offset } => BpfInsn::JsgeImm {
            dst: *dst,
            imm: *imm,
            offset: *offset,
        },
        BpfInsn::JsgeImm { dst, imm, offset } => BpfInsn::JgeImm {
            dst: *dst,
            imm: *imm,
            offset: *offset,
        },
        BpfInsn::JltImm { dst, imm, offset } => BpfInsn::JsltImm {
            dst: *dst,
            imm: *imm,
            offset: *offset,
        },
        BpfInsn::JsltImm { dst, imm, offset } => BpfInsn::JltImm {
            dst: *dst,
            imm: *imm,
            offset: *offset,
        },
        BpfInsn::JleImm { dst, imm, offset } => BpfInsn::JsleImm {
            dst: *dst,
            imm: *imm,
            offset: *offset,
        },
        BpfInsn::JsleImm { dst, imm, offset } => BpfInsn::JleImm {
            dst: *dst,
            imm: *imm,
            offset: *offset,
        },
        BpfInsn::Jmp32 {
            dst,
            src,
            imm,
            offset,
            op,
        } => {
            let op = match op {
                Jmp32Op::Gt => Jmp32Op::Sgt,
                Jmp32Op::Sgt => Jmp32Op::Gt,
                Jmp32Op::Ge => Jmp32Op::Sge,
                Jmp32Op::Sge => Jmp32Op::Ge,
                Jmp32Op::Lt => Jmp32Op::Slt,
                Jmp32Op::Slt => Jmp32Op::Lt,
                Jmp32Op::Le => Jmp32Op::Sle,
                Jmp32Op::Sle => Jmp32Op::Le,
                Jmp32Op::Eq | Jmp32Op::Ne | Jmp32Op::Jset => return None,
            };
            BpfInsn::Jmp32 {
                dst: *dst,
                src: *src,
                imm: *imm,
                offset: *offset,
                op,
            }
        }
        _ => return None,
    })
}

/// Mutates one seed program per call. The seed fully determines the
/// mutation sequence (in-house SplitMix64).
pub struct Mutator {
    rng: SplitMix64,
}

impl Mutator {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: SplitMix64::new(seed),
        }
    }

    /// A deterministic `percent`-chance roll (mixing ratios, #71).
    pub fn chance(&mut self, percent: u64) -> bool {
        self.rng.below(100) < percent
    }

    /// A uniformly picked element of a pool (seed selection, #71).
    pub fn pick<'a, T>(&mut self, pool: &'a [T]) -> &'a T {
        &pool[self.rng.below(pool.len() as u64) as usize]
    }

    /// A weighted element index (#140 novelty scheduling). Zero/NaN
    /// weights are skipped; an all-zero vector falls back to uniform.
    pub fn pick_weighted(&mut self, weights: &[f64]) -> usize {
        crate::fuzz::novelty::pick_index(&mut self.rng, weights)
    }

    /// One mutation of `seed`. `other` is the second seed for the
    /// splice strategy. Returns `None` when the mutant fails the nano
    /// structural checks (dropped — the runner counts the rate).
    pub fn try_mutate(
        &mut self,
        seed: &[BpfInsn],
        other: Option<&[BpfInsn]>,
    ) -> Option<Vec<BpfInsn>> {
        // the frame (r0 init + EXIT) needs at least one body instruction
        if seed.len() < 3 {
            return None;
        }
        let roll = self.rng.below(100);
        let mutant = if roll < 45 {
            self.field_replace(seed)
        } else if roll < 60 {
            self.insert(seed)
                .unwrap_or_else(|| self.field_replace(seed))
        } else if roll < 72 {
            self.delete(seed)
                .unwrap_or_else(|| self.field_replace(seed))
        } else if roll < 82 {
            match other {
                Some(b) if b.len() >= 2 => self.splice(seed, b),
                _ => self.field_replace(seed), // no second seed: fall back
            }
        } else if roll < 90 {
            self.idiom_splice(seed)
                .unwrap_or_else(|| self.field_replace(seed))
        } else if roll < 95 {
            self.replace_immediate_with(seed, KERNEL_LOG_IMMEDIATES)
                .unwrap_or_else(|| self.field_replace(seed))
        } else {
            self.toggle_width(seed)
                .or_else(|| self.toggle_signedness(seed))
                .unwrap_or_else(|| self.field_replace(seed))
        };
        if !program_is_valid(&mutant) {
            return None;
        }
        Some(mutant)
    }

    /// Replace one field (immediate / offset / register) of one body
    /// instruction, drawn from the interesting value pools. Immediate
    /// replacement draws from `KERNEL_LOG_IMMEDIATES` on some rolls.
    fn field_replace(&mut self, seed: &[BpfInsn]) -> Vec<BpfInsn> {
        let mut out = seed.to_vec();
        let idx = 1 + self.rng.below((out.len() - 2) as u64) as usize;
        let insn = &out[idx];
        out[idx] = match self.rng.below(3) {
            0 => {
                let pool = if self.rng.below(4) == 0 {
                    KERNEL_LOG_IMMEDIATES
                } else {
                    IMMEDIATES
                };
                let mut imm = *self.rng.pick(pool);
                if !imm_decodable(insn, imm) {
                    imm = 1;
                }
                replace_imm(insn, imm)
            }
            1 => replace_off(insn, *self.rng.pick(OFFSETS)),
            _ => replace_reg(insn, *self.rng.pick(ALU_REGS)),
        };
        out
    }

    /// Insert one fresh instruction at a random body position (the
    /// weighted generator distribution, #66), fixing surviving branch
    /// and call offsets. Returns `None` when the edit cannot preserve a
    /// valid CFG/decoding.
    fn insert(&mut self, seed: &[BpfInsn]) -> Option<Vec<BpfInsn>> {
        if seed.len() < 3 {
            return None;
        }
        let pos = 1 + self.rng.below((seed.len() - 1) as u64) as usize;
        if matches!(
            seed[pos - 1],
            BpfInsn::LdImm64 { .. }
                | BpfInsn::LdMapFd { .. }
                | BpfInsn::LdMapValue { .. }
                | BpfInsn::LdPseudoFunc { .. }
        ) {
            return None; // do not split an ldimm64 pair
        }
        // body coordinates: the inserted instruction is at body index
        // pos-1 inside the new body of length seed.len()-1.
        let insn = gen_body_insn(&mut self.rng, pos - 1, seed.len() - 1);
        let out = fix_offsets_after_edit(seed, pos, 0, &[insn])?;
        program_is_valid(&out).then_some(out)
    }

    /// Remove one random body instruction and fix surviving offsets.
    fn delete(&mut self, seed: &[BpfInsn]) -> Option<Vec<BpfInsn>> {
        if seed.len() <= 3 {
            return None;
        }
        let pos = 1 + self.rng.below((seed.len() - 2) as u64) as usize;
        if matches!(
            seed[pos],
            BpfInsn::LdImm64 { .. }
                | BpfInsn::LdImm64Second { .. }
                | BpfInsn::LdMapFd { .. }
                | BpfInsn::LdMapValue { .. }
                | BpfInsn::LdPseudoFunc { .. }
        ) {
            return None; // removing an ldimm64 slot breaks the pair
        }
        let out = fix_offsets_after_edit(seed, pos, 1, &[])?;
        program_is_valid(&out).then_some(out)
    }

    /// Splice a complete idiom body into `seed` (replacing the main
    /// program's trailing exit and fixing surrounding offsets). Returns
    /// `None` when the result would not be decodable and CFG-valid.
    pub fn splice_idiom(&mut self, seed: &[BpfInsn], idiom: Idiom) -> Option<Vec<BpfInsn>> {
        let body = idiom::gen_idiom_body(idiom, &mut self.rng);
        splice_idiom_body(seed, &body)
    }

    /// Internal idiom splice for `try_mutate`: chooses among the
    /// self-contained idioms whose metadata needs no map registry, so
    /// legacy callers without map metadata can load the result.
    fn idiom_splice(&mut self, seed: &[BpfInsn]) -> Option<Vec<BpfInsn>> {
        let candidates: Vec<Idiom> = idiom::ALL_IDIOMS
            .iter()
            .copied()
            .filter(|i| crate::fuzz::generator::idiom_meta(*i).maps.is_empty())
            .collect();
        if candidates.is_empty() {
            return None;
        }
        let idiom = candidates[self.rng.below(candidates.len() as u64) as usize];
        self.splice_idiom(seed, idiom)
    }

    /// Replace an immediate field of one body instruction with a value
    /// from the supplied constant list (e.g. a verifier-log constant
    /// pool or [`KERNEL_LOG_IMMEDIATES`]).
    pub fn replace_immediate_with(
        &mut self,
        seed: &[BpfInsn],
        constants: &[i32],
    ) -> Option<Vec<BpfInsn>> {
        if constants.is_empty() || seed.len() < 3 {
            return None;
        }
        let candidates: Vec<usize> = (1..seed.len() - 1)
            .filter(|&i| has_imm_field(&seed[i]))
            .collect();
        if candidates.is_empty() {
            return None;
        }
        let idx = candidates[self.rng.below(candidates.len() as u64) as usize];
        let mut chosen = None;
        for _ in 0..8 {
            let imm = constants[self.rng.below(constants.len() as u64) as usize];
            if imm_decodable(&seed[idx], imm) {
                chosen = Some(imm);
                break;
            }
        }
        let imm = chosen?;
        let mut out = seed.to_vec();
        let replaced = replace_imm(&seed[idx], imm);
        if replaced == seed[idx] {
            return None;
        }
        out[idx] = replaced;
        program_is_valid(&out).then_some(out)
    }

    /// Toggle one ALU32 operation to ALU64 (or vice versa).
    pub fn toggle_width(&mut self, seed: &[BpfInsn]) -> Option<Vec<BpfInsn>> {
        if seed.len() < 3 {
            return None;
        }
        let candidates: Vec<usize> = (1..seed.len() - 1)
            .filter(|&i| toggle_alu_width(&seed[i]).is_some())
            .collect();
        if candidates.is_empty() {
            return None;
        }
        let idx = candidates[self.rng.below(candidates.len() as u64) as usize];
        let mut out = seed.to_vec();
        out[idx] = toggle_alu_width(&seed[idx])?;
        program_is_valid(&out).then_some(out)
    }

    /// Toggle one comparison between its unsigned and signed form
    /// (`JGT <-> JSGT`, etc.).
    pub fn toggle_signedness(&mut self, seed: &[BpfInsn]) -> Option<Vec<BpfInsn>> {
        if seed.len() < 3 {
            return None;
        }
        let candidates: Vec<usize> = (1..seed.len() - 1)
            .filter(|&i| toggle_cmp_signedness(&seed[i]).is_some())
            .collect();
        if candidates.is_empty() {
            return None;
        }
        let idx = candidates[self.rng.below(candidates.len() as u64) as usize];
        let mut out = seed.to_vec();
        out[idx] = toggle_cmp_signedness(&seed[idx])?;
        program_is_valid(&out).then_some(out)
    }

    /// Cut-and-join two seeds: the head of `a` (frame kept) plus the
    /// tail of `b` (EXIT kept).
    fn splice(&mut self, a: &[BpfInsn], b: &[BpfInsn]) -> Vec<BpfInsn> {
        let cut_a = 1 + self.rng.below((a.len() - 1) as u64) as usize;
        let cut_b = 1 + self.rng.below((b.len() - 1) as u64) as usize;
        let mut out = Vec::with_capacity(cut_a + (b.len() - cut_b));
        out.extend_from_slice(&a[..cut_a]);
        out.extend_from_slice(&b[cut_b..]);
        out
    }
}

/// Whether the instruction carries an i32 immediate field that
/// `replace_imm` can rewrite.
fn has_imm_field(insn: &BpfInsn) -> bool {
    matches!(
        insn,
        BpfInsn::MovImm { .. }
            | BpfInsn::Mov32Imm { .. }
            | BpfInsn::AddImm { .. }
            | BpfInsn::SubImm { .. }
            | BpfInsn::AndImm { .. }
            | BpfInsn::OrImm { .. }
            | BpfInsn::XorImm { .. }
            | BpfInsn::LshImm { .. }
            | BpfInsn::RshImm { .. }
            | BpfInsn::ArshImm { .. }
            | BpfInsn::MulImm { .. }
            | BpfInsn::DivImm { .. }
            | BpfInsn::ModImm { .. }
            | BpfInsn::Add32Imm { .. }
            | BpfInsn::Sub32Imm { .. }
            | BpfInsn::And32Imm { .. }
            | BpfInsn::Or32Imm { .. }
            | BpfInsn::Xor32Imm { .. }
            | BpfInsn::Lsh32Imm { .. }
            | BpfInsn::Rsh32Imm { .. }
            | BpfInsn::Arsh32Imm { .. }
            | BpfInsn::Mul32Imm { .. }
            | BpfInsn::Div32Imm { .. }
            | BpfInsn::Mod32Imm { .. }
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
            | BpfInsn::JsetImm { .. }
            | BpfInsn::StMemImm { .. }
            | BpfInsn::LdAbs { .. }
            | BpfInsn::LdInd { .. }
            | BpfInsn::Call { .. }
    )
}

/// Replace the immediate of an instruction (instructions without an
/// imm field are returned unchanged).
fn replace_imm(insn: &BpfInsn, imm: i32) -> BpfInsn {
    match insn {
        BpfInsn::MovImm { dst, .. } => BpfInsn::MovImm { dst: *dst, imm },
        BpfInsn::Mov32Imm { dst, .. } => BpfInsn::Mov32Imm { dst: *dst, imm },
        BpfInsn::MulImm { dst, high, .. } => BpfInsn::MulImm {
            dst: *dst,
            imm,
            high: *high,
        },
        BpfInsn::DivImm { dst, .. } => BpfInsn::DivImm { dst: *dst, imm },
        BpfInsn::ModImm { dst, .. } => BpfInsn::ModImm { dst: *dst, imm },
        BpfInsn::Mul32Imm { dst, .. } => BpfInsn::Mul32Imm { dst: *dst, imm },
        BpfInsn::Div32Imm { dst, .. } => BpfInsn::Div32Imm { dst: *dst, imm },
        BpfInsn::Mod32Imm { dst, .. } => BpfInsn::Mod32Imm { dst: *dst, imm },
        BpfInsn::AddImm { dst, .. } => BpfInsn::AddImm { dst: *dst, imm },
        BpfInsn::SubImm { dst, .. } => BpfInsn::SubImm { dst: *dst, imm },
        BpfInsn::AndImm { dst, .. } => BpfInsn::AndImm { dst: *dst, imm },
        BpfInsn::OrImm { dst, .. } => BpfInsn::OrImm { dst: *dst, imm },
        BpfInsn::XorImm { dst, .. } => BpfInsn::XorImm { dst: *dst, imm },
        BpfInsn::LshImm { dst, .. } => BpfInsn::LshImm { dst: *dst, imm },
        BpfInsn::RshImm { dst, .. } => BpfInsn::RshImm { dst: *dst, imm },
        BpfInsn::ArshImm { dst, .. } => BpfInsn::ArshImm { dst: *dst, imm },
        BpfInsn::Add32Imm { dst, .. } => BpfInsn::Add32Imm { dst: *dst, imm },
        BpfInsn::Sub32Imm { dst, .. } => BpfInsn::Sub32Imm { dst: *dst, imm },
        BpfInsn::And32Imm { dst, .. } => BpfInsn::And32Imm { dst: *dst, imm },
        BpfInsn::Or32Imm { dst, .. } => BpfInsn::Or32Imm { dst: *dst, imm },
        BpfInsn::Xor32Imm { dst, .. } => BpfInsn::Xor32Imm { dst: *dst, imm },
        BpfInsn::Lsh32Imm { dst, .. } => BpfInsn::Lsh32Imm { dst: *dst, imm },
        BpfInsn::Rsh32Imm { dst, .. } => BpfInsn::Rsh32Imm { dst: *dst, imm },
        BpfInsn::Arsh32Imm { dst, .. } => BpfInsn::Arsh32Imm { dst: *dst, imm },
        BpfInsn::JeqImm { dst, offset, .. } => BpfInsn::JeqImm {
            dst: *dst,
            imm,
            offset: *offset,
        },
        BpfInsn::JneImm { dst, offset, .. } => BpfInsn::JneImm {
            dst: *dst,
            imm,
            offset: *offset,
        },
        BpfInsn::JgtImm { dst, offset, .. } => BpfInsn::JgtImm {
            dst: *dst,
            imm,
            offset: *offset,
        },
        BpfInsn::JgeImm { dst, offset, .. } => BpfInsn::JgeImm {
            dst: *dst,
            imm,
            offset: *offset,
        },
        BpfInsn::JltImm { dst, offset, .. } => BpfInsn::JltImm {
            dst: *dst,
            imm,
            offset: *offset,
        },
        BpfInsn::JleImm { dst, offset, .. } => BpfInsn::JleImm {
            dst: *dst,
            imm,
            offset: *offset,
        },
        BpfInsn::JsgtImm { dst, offset, .. } => BpfInsn::JsgtImm {
            dst: *dst,
            imm,
            offset: *offset,
        },
        BpfInsn::JsgeImm { dst, offset, .. } => BpfInsn::JsgeImm {
            dst: *dst,
            imm,
            offset: *offset,
        },
        BpfInsn::JsltImm { dst, offset, .. } => BpfInsn::JsltImm {
            dst: *dst,
            imm,
            offset: *offset,
        },
        BpfInsn::JsleImm { dst, offset, .. } => BpfInsn::JsleImm {
            dst: *dst,
            imm,
            offset: *offset,
        },
        BpfInsn::JsetImm { dst, offset, .. } => BpfInsn::JsetImm {
            dst: *dst,
            imm,
            offset: *offset,
        },
        BpfInsn::StMemImm {
            base, offset, size, ..
        } => BpfInsn::StMemImm {
            imm,
            base: *base,
            offset: *offset,
            size: *size,
        },
        BpfInsn::LdAbs { size, .. } => BpfInsn::LdAbs { size: *size, imm },
        BpfInsn::LdInd { src, size, .. } => BpfInsn::LdInd {
            src: *src,
            size: *size,
            imm,
        },
        BpfInsn::Call { .. } => BpfInsn::Call { imm },
        other => other.clone(),
    }
}

/// Replace the offset of an instruction (jumps and stack accesses;
/// other instructions are returned unchanged).
fn replace_off(insn: &BpfInsn, offset: i16) -> BpfInsn {
    match insn {
        BpfInsn::LdMem {
            dst,
            size,
            sign_extend,
            ..
        } => BpfInsn::LdMem {
            dst: *dst,
            base: 10,
            offset,
            size: *size,
            sign_extend: *sign_extend,
        },
        BpfInsn::StMem { src, size, .. } => BpfInsn::StMem {
            src: *src,
            base: 10,
            offset,
            size: *size,
        },
        BpfInsn::Jeq { dst, src, .. } => BpfInsn::Jeq {
            dst: *dst,
            src: *src,
            offset,
        },
        BpfInsn::Jne { dst, src, .. } => BpfInsn::Jne {
            dst: *dst,
            src: *src,
            offset,
        },
        BpfInsn::Jgt { dst, src, .. } => BpfInsn::Jgt {
            dst: *dst,
            src: *src,
            offset,
        },
        BpfInsn::Jge { dst, src, .. } => BpfInsn::Jge {
            dst: *dst,
            src: *src,
            offset,
        },
        BpfInsn::Jlt { dst, src, .. } => BpfInsn::Jlt {
            dst: *dst,
            src: *src,
            offset,
        },
        BpfInsn::Jle { dst, src, .. } => BpfInsn::Jle {
            dst: *dst,
            src: *src,
            offset,
        },
        BpfInsn::Jsgt { dst, src, .. } => BpfInsn::Jsgt {
            dst: *dst,
            src: *src,
            offset,
        },
        BpfInsn::Jsge { dst, src, .. } => BpfInsn::Jsge {
            dst: *dst,
            src: *src,
            offset,
        },
        BpfInsn::Jslt { dst, src, .. } => BpfInsn::Jslt {
            dst: *dst,
            src: *src,
            offset,
        },
        BpfInsn::Jsle { dst, src, .. } => BpfInsn::Jsle {
            dst: *dst,
            src: *src,
            offset,
        },
        BpfInsn::JeqImm { dst, imm, .. } => BpfInsn::JeqImm {
            dst: *dst,
            imm: *imm,
            offset,
        },
        BpfInsn::JneImm { dst, imm, .. } => BpfInsn::JneImm {
            dst: *dst,
            imm: *imm,
            offset,
        },
        BpfInsn::JgtImm { dst, imm, .. } => BpfInsn::JgtImm {
            dst: *dst,
            imm: *imm,
            offset,
        },
        BpfInsn::JgeImm { dst, imm, .. } => BpfInsn::JgeImm {
            dst: *dst,
            imm: *imm,
            offset,
        },
        BpfInsn::JltImm { dst, imm, .. } => BpfInsn::JltImm {
            dst: *dst,
            imm: *imm,
            offset,
        },
        BpfInsn::JleImm { dst, imm, .. } => BpfInsn::JleImm {
            dst: *dst,
            imm: *imm,
            offset,
        },
        BpfInsn::JsgtImm { dst, imm, .. } => BpfInsn::JsgtImm {
            dst: *dst,
            imm: *imm,
            offset,
        },
        BpfInsn::JsgeImm { dst, imm, .. } => BpfInsn::JsgeImm {
            dst: *dst,
            imm: *imm,
            offset,
        },
        BpfInsn::JsltImm { dst, imm, .. } => BpfInsn::JsltImm {
            dst: *dst,
            imm: *imm,
            offset,
        },
        BpfInsn::JsleImm { dst, imm, .. } => BpfInsn::JsleImm {
            dst: *dst,
            imm: *imm,
            offset,
        },
        BpfInsn::Jmp { .. } => BpfInsn::Jmp { offset },
        BpfInsn::UnwindGoto { .. } => BpfInsn::UnwindGoto { offset },
        other => other.clone(),
    }
}

/// Replace the destination register of an instruction (register-source
/// forms keep their source; instructions without a register operand
/// are returned unchanged).
fn replace_reg(insn: &BpfInsn, reg: u8) -> BpfInsn {
    match insn {
        BpfInsn::MovImm { imm, .. } => BpfInsn::MovImm {
            dst: reg,
            imm: *imm,
        },
        BpfInsn::MovReg { src, .. } => BpfInsn::MovReg {
            dst: reg,
            src: *src,
        },
        BpfInsn::AddImm { imm, .. } => BpfInsn::AddImm {
            dst: reg,
            imm: *imm,
        },
        BpfInsn::AddReg { src, .. } => BpfInsn::AddReg {
            dst: reg,
            src: *src,
        },
        BpfInsn::SubImm { imm, .. } => BpfInsn::SubImm {
            dst: reg,
            imm: *imm,
        },
        BpfInsn::SubReg { src, .. } => BpfInsn::SubReg {
            dst: reg,
            src: *src,
        },
        BpfInsn::AndImm { imm, .. } => BpfInsn::AndImm {
            dst: reg,
            imm: *imm,
        },
        BpfInsn::AndReg { src, .. } => BpfInsn::AndReg {
            dst: reg,
            src: *src,
        },
        BpfInsn::OrImm { imm, .. } => BpfInsn::OrImm {
            dst: reg,
            imm: *imm,
        },
        BpfInsn::OrReg { src, .. } => BpfInsn::OrReg {
            dst: reg,
            src: *src,
        },
        BpfInsn::XorImm { imm, .. } => BpfInsn::XorImm {
            dst: reg,
            imm: *imm,
        },
        BpfInsn::XorReg { src, .. } => BpfInsn::XorReg {
            dst: reg,
            src: *src,
        },
        BpfInsn::LshImm { imm, .. } => BpfInsn::LshImm {
            dst: reg,
            imm: *imm,
        },
        BpfInsn::LshReg { src, .. } => BpfInsn::LshReg {
            dst: reg,
            src: *src,
        },
        BpfInsn::RshImm { imm, .. } => BpfInsn::RshImm {
            dst: reg,
            imm: *imm,
        },
        BpfInsn::RshReg { src, .. } => BpfInsn::RshReg {
            dst: reg,
            src: *src,
        },
        BpfInsn::ArshImm { imm, .. } => BpfInsn::ArshImm {
            dst: reg,
            imm: *imm,
        },
        BpfInsn::ArshReg { src, .. } => BpfInsn::ArshReg {
            dst: reg,
            src: *src,
        },
        BpfInsn::Add32Imm { imm, .. } => BpfInsn::Add32Imm {
            dst: reg,
            imm: *imm,
        },
        BpfInsn::Add32Reg { src, .. } => BpfInsn::Add32Reg {
            dst: reg,
            src: *src,
        },
        BpfInsn::Sub32Imm { imm, .. } => BpfInsn::Sub32Imm {
            dst: reg,
            imm: *imm,
        },
        BpfInsn::Sub32Reg { src, .. } => BpfInsn::Sub32Reg {
            dst: reg,
            src: *src,
        },
        BpfInsn::And32Imm { imm, .. } => BpfInsn::And32Imm {
            dst: reg,
            imm: *imm,
        },
        BpfInsn::And32Reg { src, .. } => BpfInsn::And32Reg {
            dst: reg,
            src: *src,
        },
        BpfInsn::Or32Imm { imm, .. } => BpfInsn::Or32Imm {
            dst: reg,
            imm: *imm,
        },
        BpfInsn::Or32Reg { src, .. } => BpfInsn::Or32Reg {
            dst: reg,
            src: *src,
        },
        BpfInsn::Xor32Imm { imm, .. } => BpfInsn::Xor32Imm {
            dst: reg,
            imm: *imm,
        },
        BpfInsn::Xor32Reg { src, .. } => BpfInsn::Xor32Reg {
            dst: reg,
            src: *src,
        },
        BpfInsn::Lsh32Imm { imm, .. } => BpfInsn::Lsh32Imm {
            dst: reg,
            imm: *imm,
        },
        BpfInsn::Lsh32Reg { src, .. } => BpfInsn::Lsh32Reg {
            dst: reg,
            src: *src,
        },
        BpfInsn::Rsh32Imm { imm, .. } => BpfInsn::Rsh32Imm {
            dst: reg,
            imm: *imm,
        },
        BpfInsn::Rsh32Reg { src, .. } => BpfInsn::Rsh32Reg {
            dst: reg,
            src: *src,
        },
        BpfInsn::Arsh32Imm { imm, .. } => BpfInsn::Arsh32Imm {
            dst: reg,
            imm: *imm,
        },
        BpfInsn::Arsh32Reg { src, .. } => BpfInsn::Arsh32Reg {
            dst: reg,
            src: *src,
        },
        BpfInsn::LdMem {
            offset,
            size,
            sign_extend,
            ..
        } => BpfInsn::LdMem {
            dst: reg,
            base: 10,
            offset: *offset,
            size: *size,
            sign_extend: *sign_extend,
        },
        BpfInsn::StMem { offset, size, .. } => BpfInsn::StMem {
            src: reg,
            base: 10,
            offset: *offset,
            size: *size,
        },
        BpfInsn::Jeq { src, offset, .. } => BpfInsn::Jeq {
            dst: reg,
            src: *src,
            offset: *offset,
        },
        BpfInsn::Jne { src, offset, .. } => BpfInsn::Jne {
            dst: reg,
            src: *src,
            offset: *offset,
        },
        BpfInsn::Jgt { src, offset, .. } => BpfInsn::Jgt {
            dst: reg,
            src: *src,
            offset: *offset,
        },
        BpfInsn::Jge { src, offset, .. } => BpfInsn::Jge {
            dst: reg,
            src: *src,
            offset: *offset,
        },
        BpfInsn::Jlt { src, offset, .. } => BpfInsn::Jlt {
            dst: reg,
            src: *src,
            offset: *offset,
        },
        BpfInsn::Jle { src, offset, .. } => BpfInsn::Jle {
            dst: reg,
            src: *src,
            offset: *offset,
        },
        BpfInsn::Jsgt { src, offset, .. } => BpfInsn::Jsgt {
            dst: reg,
            src: *src,
            offset: *offset,
        },
        BpfInsn::Jsge { src, offset, .. } => BpfInsn::Jsge {
            dst: reg,
            src: *src,
            offset: *offset,
        },
        BpfInsn::Jslt { src, offset, .. } => BpfInsn::Jslt {
            dst: reg,
            src: *src,
            offset: *offset,
        },
        BpfInsn::Jsle { src, offset, .. } => BpfInsn::Jsle {
            dst: reg,
            src: *src,
            offset: *offset,
        },
        BpfInsn::JeqImm { imm, offset, .. } => BpfInsn::JeqImm {
            dst: reg,
            imm: *imm,
            offset: *offset,
        },
        BpfInsn::JneImm { imm, offset, .. } => BpfInsn::JneImm {
            dst: reg,
            imm: *imm,
            offset: *offset,
        },
        BpfInsn::JgtImm { imm, offset, .. } => BpfInsn::JgtImm {
            dst: reg,
            imm: *imm,
            offset: *offset,
        },
        BpfInsn::JgeImm { imm, offset, .. } => BpfInsn::JgeImm {
            dst: reg,
            imm: *imm,
            offset: *offset,
        },
        BpfInsn::JltImm { imm, offset, .. } => BpfInsn::JltImm {
            dst: reg,
            imm: *imm,
            offset: *offset,
        },
        BpfInsn::JleImm { imm, offset, .. } => BpfInsn::JleImm {
            dst: reg,
            imm: *imm,
            offset: *offset,
        },
        BpfInsn::JsgtImm { imm, offset, .. } => BpfInsn::JsgtImm {
            dst: reg,
            imm: *imm,
            offset: *offset,
        },
        BpfInsn::JsgeImm { imm, offset, .. } => BpfInsn::JsgeImm {
            dst: reg,
            imm: *imm,
            offset: *offset,
        },
        BpfInsn::JsltImm { imm, offset, .. } => BpfInsn::JsltImm {
            dst: reg,
            imm: *imm,
            offset: *offset,
        },
        BpfInsn::JsleImm { imm, offset, .. } => BpfInsn::JsleImm {
            dst: reg,
            imm: *imm,
            offset: *offset,
        },
        other => other.clone(),
    }
}

// ── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::BpfVerifierEnv;
    use crate::error::Verdict;
    use crate::fuzz::insn_lib;
    use crate::fuzz::insn_lib::encode;

    /// Load every corpus fixture as a decoded seed.
    fn corpus_seeds() -> Vec<(String, Vec<BpfInsn>, &'static str)> {
        let mut seeds = Vec::new();
        for (dir, verdict) in [
            ("tests/programs/accept", "ACCEPT"),
            ("tests/programs/reject", "REJECT"),
        ] {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if !path.is_file() || path.extension().is_some() {
                    continue;
                }
                let bytes = std::fs::read(&path).unwrap();
                // skip decode-invalid fixtures (e.g. ldimm64_bad_pseudo)
                let Some(insns) = crate::insn::decode_program(&bytes).ok() else {
                    continue;
                };
                seeds.push((
                    path.file_stem().unwrap().to_string_lossy().into_owned(),
                    insns,
                    verdict,
                ));
            }
        }
        seeds
    }

    fn verify_bytes(insns: &[BpfInsn]) -> Verdict {
        let bytes: Vec<u8> = insns.iter().flat_map(encode).collect();
        let mut env = BpfVerifierEnv::new();
        env.setup_prog_bytes(&bytes).unwrap();
        env.verify().unwrap()
    }

    /// Returned mutants always pass the nano checks (guaranteed by
    /// `try_mutate`), and the validity rate stays above 50% across the
    /// whole corpus — documented by this fixed-seed test.
    #[test]
    fn mutate_validity() {
        let seeds = corpus_seeds();
        let mut total = 0usize;
        let mut valid = 0usize;
        for (si, (_, insns, _)) in seeds.iter().enumerate() {
            for m in 0..10 {
                let mut mutator = Mutator::new((si as u64) * 10 + m);
                total += 1;
                if mutator.try_mutate(insns, None).is_some() {
                    valid += 1;
                }
            }
        }
        assert!(
            valid > total / 2,
            "mutation validity rate too low: {valid}/{total}"
        );
    }

    /// A verdict-flipping mutation exists: an accepted corpus program
    /// mutates into a rejected one (fixed seed — the regression sample
    /// for #71's acceptance).
    #[test]
    fn mutate_verdict_flip() {
        let seeds = corpus_seeds();
        let mut flips = Vec::new();
        for m in 0..2000u64 {
            let mut mutator = Mutator::new(m);
            let (name, insns, verdict) = mutator.pick(&seeds);
            if let Some(mutant) = mutator.try_mutate(insns, None) {
                let new_verdict = verify_bytes(&mutant);
                let flipped = matches!(
                    (*verdict, &new_verdict),
                    ("ACCEPT", Verdict::Unsafe(_)) | ("REJECT", Verdict::Safe)
                );
                if flipped {
                    flips.push((m, name.clone(), *verdict, format!("{new_verdict:?}")));
                    if flips.len() >= 5 {
                        break;
                    }
                }
            }
        }
        assert!(
            !flips.is_empty(),
            "no verdict-flipping mutation found in 2000 seeds"
        );
        eprintln!("verdict flips found: {flips:?}");
    }

    /// Same seed → the same mutation sequence and outcome.
    #[test]
    fn mutate_deterministic() {
        let seeds = corpus_seeds();
        let (_, insns, _) = &seeds[0];
        let mut a = Mutator::new(9);
        let mut b = Mutator::new(9);
        let mut a_out = Vec::new();
        let mut b_out = Vec::new();
        for _ in 0..20 {
            a_out.push(a.try_mutate(insns, None));
            b_out.push(b.try_mutate(insns, None));
        }
        assert_eq!(a_out, b_out);
    }

    fn branch_seed() -> Vec<BpfInsn> {
        vec![
            insn_lib::mov_imm(0, 0),
            insn_lib::jeq(0, 0, 1), // target index 3 (the exit)
            insn_lib::mov_imm(0, 1),
            insn_lib::exit(),
        ]
    }

    /// Insert/delete offset fixup keeps surviving branch targets
    /// pointing at the same logical instruction and the result valid.
    #[test]
    fn offset_fixup_insert_delete_and_call() {
        let seed = branch_seed();
        let inserted = [insn_lib::mov_imm(1, 7)];
        let out = fix_offsets_after_edit(&seed, 2, 0, &inserted).unwrap();
        assert_eq!(out.len(), seed.len() + 1);
        assert_eq!(out[1], insn_lib::jeq(0, 0, 2)); // old target 3 -> new 4
        assert!(program_is_valid(&out));

        let deleted = fix_offsets_after_edit(&seed, 2, 1, &[]).unwrap();
        assert_eq!(deleted.len(), seed.len() - 1);
        assert_eq!(deleted[1], insn_lib::jeq(0, 0, 0)); // old target 3 -> new 2
        assert!(program_is_valid(&deleted));

        // a branch targeting the removed instruction has no valid
        // mapping: fallback signal
        assert!(fix_offsets_after_edit(&seed, 3, 1, &[]).is_none());

        let call_seed = vec![
            insn_lib::mov_imm(0, 0),
            insn_lib::call_sub(1), // target = 1 + 1 + 1 = 3
            insn_lib::exit(),
            insn_lib::mov_imm(0, 1),
            insn_lib::exit(),
        ];
        assert!(program_is_valid(&call_seed));
        let out = fix_offsets_after_edit(&call_seed, 2, 0, &inserted).unwrap();
        assert_eq!(out[1], insn_lib::call_sub(2)); // subprog entry moved 3 -> 4
        assert!(program_is_valid(&out));
    }

    /// Idiom splice replaces the main exit with a complete idiom body,
    /// fixes branch targets to the idiom's exit, and rejects invalid
    /// splices instead of emitting them.
    #[test]
    fn idiom_splice_fixup() {
        let seed = branch_seed();
        let body = vec![insn_lib::mov_imm(0, 42), insn_lib::exit()];
        let out = splice_idiom_body(&seed, &body).unwrap();
        assert_eq!(out.len(), seed.len() - 1 + body.len());
        assert_eq!(out[1], insn_lib::jeq(0, 0, 2)); // branch now lands on the idiom exit
        assert!(program_is_valid(&out));

        // a body that does not end in an exit is not a complete idiom
        assert!(splice_idiom_body(&seed, &[insn_lib::mov_imm(0, 42)]).is_none());

        let mut a = Mutator::new(17);
        let mut b = Mutator::new(17);
        let sa = a.splice_idiom(&seed, Idiom::Alu32BoundaryCheck).unwrap();
        let sb = b.splice_idiom(&seed, Idiom::Alu32BoundaryCheck).unwrap();
        assert_eq!(sa, sb);
        assert!(program_is_valid(&sa));
        assert!(sa.iter().any(|i| matches!(i, BpfInsn::Add32Imm { .. })));
    }

    /// Immediate replacement draws only from the supplied / kernel-log
    /// pools, rejects DIV/MOD zero, and stays deterministic.
    #[test]
    fn immediate_constant_pool_replacement() {
        assert!(KERNEL_LOG_IMMEDIATES.contains(&-1));
        assert!(KERNEL_LOG_IMMEDIATES.contains(&256));
        let seed = vec![
            insn_lib::mov_imm(0, 1),
            insn_lib::mov_imm(1, 2),
            insn_lib::exit(),
        ];
        let pool = [-1i32, 42, 7, 256];
        let mut a = Mutator::new(3);
        let mut b = Mutator::new(3);
        let ma = a.replace_immediate_with(&seed, &pool).unwrap();
        let mb = b.replace_immediate_with(&seed, &pool).unwrap();
        assert_eq!(ma, mb);
        assert!(program_is_valid(&ma));
        let changed = ma.iter().zip(&seed).any(|(new, old)| new != old);
        assert!(changed);
        assert!(
            matches!(
                ma[1],
                BpfInsn::MovImm { imm, .. } if pool.contains(&imm)
            ) || matches!(
                ma[2],
                BpfInsn::MovImm { imm, .. } if pool.contains(&imm)
            )
        );

        let div_seed = vec![
            insn_lib::mov_imm(0, 1),
            insn_lib::div_imm(2, 5),
            insn_lib::exit(),
        ];
        let mut m = Mutator::new(4);
        assert!(m.replace_immediate_with(&div_seed, &[0]).is_none());
    }

    /// ALU32 <-> ALU64 and signed <-> unsigned compare toggles.
    #[test]
    fn width_and_signedness_toggles() {
        assert_eq!(
            toggle_alu_width(&insn_lib::add32_imm(1, 5)),
            Some(insn_lib::add_imm(1, 5))
        );
        assert_eq!(
            toggle_alu_width(&insn_lib::add_imm(1, 5)),
            Some(insn_lib::add32_imm(1, 5))
        );
        assert_eq!(
            toggle_alu_width(&insn_lib::mov32_reg(2, 3)),
            Some(insn_lib::mov_reg(2, 3))
        );
        assert!(toggle_alu_width(&insn_lib::jgt_imm(0, 1, 2)).is_none());

        assert_eq!(
            toggle_cmp_signedness(&insn_lib::jgt_imm(0, 1, 2)),
            Some(insn_lib::jsgt_imm(0, 1, 2))
        );
        assert_eq!(
            toggle_cmp_signedness(&insn_lib::jsge(2, 3, 4)),
            Some(insn_lib::jge(2, 3, 4))
        );
        assert!(toggle_cmp_signedness(&insn_lib::jset(0, 1, 2)).is_none());
        assert!(toggle_cmp_signedness(&insn_lib::jeq_imm(0, 1, 2)).is_none());
        assert_eq!(
            toggle_cmp_signedness(&insn_lib::jmp32_imm(1, 7, 2, crate::insn::Jmp32Op::Lt)),
            Some(insn_lib::jmp32_imm(1, 7, 2, crate::insn::Jmp32Op::Slt))
        );

        let alu_seed = vec![
            insn_lib::mov_imm(0, 0),
            insn_lib::add_imm(0, 1),
            insn_lib::exit(),
        ];
        let mut mw = Mutator::new(5);
        let toggled = mw.toggle_width(&alu_seed).unwrap();
        assert_eq!(toggled[1], insn_lib::add32_imm(0, 1));
        assert!(program_is_valid(&toggled));

        let cmp_seed = vec![
            insn_lib::mov_imm(0, 0),
            insn_lib::mov_imm(1, 1),
            insn_lib::jgt(0, 1, 0),
            insn_lib::exit(),
        ];
        let mut ms = Mutator::new(6);
        let toggled = ms.toggle_signedness(&cmp_seed).unwrap();
        assert_eq!(toggled[2], insn_lib::jsgt(0, 1, 0));
        assert!(program_is_valid(&toggled));
    }

    /// Every structural mutator output decodes and passes the nano
    /// checks; direct insertion/deletion/splice helpers also validate.
    #[test]
    fn structural_mutators_decode_valid() {
        let seeds = corpus_seeds();
        let mut insert_ok = 0usize;
        let mut delete_ok = 0usize;
        let mut idiom_ok = 0usize;
        for (si, (_, insns, _)) in seeds.iter().enumerate().take(20) {
            let mut m = Mutator::new(si as u64 + 100);
            if let Some(out) = m.insert(insns) {
                assert!(program_is_valid(&out));
                insert_ok += 1;
            }
            let mut m = Mutator::new(si as u64 + 200);
            if let Some(out) = m.delete(insns) {
                assert!(program_is_valid(&out));
                delete_ok += 1;
            }
            let mut m = Mutator::new(si as u64 + 300);
            if let Some(out) = m.splice_idiom(insns, Idiom::SubprogSpillFill) {
                assert!(program_is_valid(&out));
                idiom_ok += 1;
            }
        }
        assert!(insert_ok > 0 && delete_ok > 0 && idiom_ok > 0);
    }
}
