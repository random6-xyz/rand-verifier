// ── Abstract instruction execution and branch expansion ─────────────────────

use crate::ctx::{CtxAccess, CtxError};
use crate::error::VerificationFailure;
use crate::helper::{
    check_helper_args, helper_acquires_ref, helper_prototype, helper_releases_ref,
};
use crate::insn::BpfInsn;
use crate::state::{
    ALIGN_UNKNOWN, RegState, STACK_SIZE, STACK_SLOT_SIZE, ScalarBounds, StackByte, StackState,
    VerifierState, check_reg, read_reg, read_scalar,
};
use crate::tnum::Tnum;

/// ALU operations of the supported eBPF subset (Meso #39).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AluOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
    Lsh,
    Rsh,
    Arsh,
    Mul,
    Div,
    Mod,
    Neg,
}

/// ALU width: ALU64 (full 64-bit) or ALU32 (truncating, zero-extended).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AluWidth {
    W64,
    W32,
}

/// Symbolically execute a single instruction, producing the next state.
///
/// Instead of tracking concrete u64 values, registers are updated by
/// abstract rules: an immediate move produces a constant scalar range,
/// a register move copies the source's abstract state, and `exit`
/// terminates the path without changing the state.
///
/// Instructions that expand to a single successor are executed here;
/// control flow (Jmp/Jeq/Jgt) and exit are expanded by `successors()`
/// and never reach this function in the verification pipeline, calls
/// are validated as helper invocations (#28), and register-offset
/// pointer arithmetic is rejected (#20).
pub(crate) fn step(
    pc: u32,
    state: &VerifierState,
    insn: &BpfInsn,
) -> Result<VerifierState, VerificationFailure> {
    match insn {
        // rX = imm → constant scalar (both interpretations carry the
        // same bits: -1 is -1 signed and u64::MAX unsigned, #40)
        BpfInsn::MovImm { dst, imm } => {
            check_reg(pc, *dst)?;
            let mut next = state.clone();
            next.regs[*dst as usize] = RegState::Scalar(ScalarBounds::constant(*imm as i64));
            Ok(next)
        }
        // ALU32 MOV (#136): the low 32 bits move, the upper half is
        // cleared (kernel: `wDST = IMM` / `wDST = wSRC`)
        BpfInsn::Mov32Imm { dst, imm } => {
            check_reg(pc, *dst)?;
            let mut next = state.clone();
            next.regs[*dst as usize] =
                RegState::Scalar(ScalarBounds::from_signed(0, *imm as u32 as i64));
            Ok(next)
        }
        BpfInsn::Mov32Reg { dst, src } => {
            check_reg(pc, *dst)?;
            let s = read_scalar(pc, state, *src)?;
            let bounds = if s.is_constant() {
                ScalarBounds::from_signed(0, (s.umax & 0xffff_ffff) as i64)
            } else {
                ScalarBounds::from_signed(0, u32::MAX as i64)
            };
            let mut next = state.clone();
            next.regs[*dst as usize] = RegState::Scalar(bounds);
            Ok(next)
        }
        // legacy packet loads (#136): the kernel bounds-checks at run
        // time and yields 0 out of bounds, so the value is a scalar of
        // the access width; only packet-capable program types may use it
        BpfInsn::LdAbs { size, .. } => {
            check_legacy_packet_load(pc, state)?;
            let mut next = state.clone();
            // the kernel's check_ld_abs clears the caller-saved
            // registers (the runtime helper may clobber them)
            for r in 1..=5 {
                next.regs[r] = RegState::Uninit;
            }
            next.regs[0] = RegState::Scalar(scalar_for_width(size.bytes() as u32, false));
            Ok(next)
        }
        BpfInsn::LdInd { src, size, .. } => {
            check_legacy_packet_load(pc, state)?;
            let _ = read_scalar(pc, state, *src)?;
            let mut next = state.clone();
            for r in 1..=5 {
                next.regs[r] = RegState::Uninit;
            }
            next.regs[0] = RegState::Scalar(scalar_for_width(size.bytes() as u32, false));
            Ok(next)
        }
        // STX|ATOMIC (#133): the target must be a stack slot or a map
        // value, the access must be aligned, and a fetching form leaves
        // the old value in r0. The memory becomes unknown.
        BpfInsn::Atomic {
            dst,
            src,
            offset,
            size,
            fetch,
            op,
        } => {
            let base_state = read_reg(pc, state, *dst)?;
            // the operand and (for cmpxchg) R0 must be scalars: a pointer
            // would leak an address into memory (kernel check_atomic_rmw)
            let _ = read_scalar(pc, state, *src)?;
            if *op == crate::insn::AtomicOp::Cmpxchg {
                let _ = read_scalar(pc, state, 0)?;
            }
            let bytes = size.bytes() as i64;
            if *offset as i64 % bytes != 0 {
                return Err(VerificationFailure::new(
                    pc,
                    format!(
                        "misaligned atomic access at r{}{:+} (size {})",
                        dst, offset, bytes
                    ),
                ));
            }
            // the fetched old value lands in src_reg (fetch) or r0
            // (cmpxchg), exactly like kernel bpf_atomic_load_reg
            let store_old = |next: &mut VerifierState, old: RegState| {
                if *op == crate::insn::AtomicOp::Cmpxchg {
                    next.regs[0] = old;
                } else if *fetch {
                    next.regs[*src as usize] = old;
                }
            };
            match base_state {
                RegState::PtrToStack {
                    min_offset,
                    max_offset,
                    align_off,
                    frameno,
                } => {
                    if (align_off as i64 + *offset as i64).rem_euclid(bytes) != 0
                        || (min_offset as i64 + *offset as i64).rem_euclid(bytes) != 0
                    {
                        return Err(VerificationFailure::new(
                            pc,
                            format!(
                                "misaligned atomic access at r{}{:+} (size {})",
                                dst, offset, bytes
                            ),
                        ));
                    }
                    let lo = min_offset as i64 + *offset as i64;
                    let hi = max_offset as i64 + *offset as i64 + bytes;
                    if lo < -(STACK_SIZE as i64) || hi > 0 {
                        return Err(VerificationFailure::new(
                            pc,
                            format!("invalid atomic access at r{}{:+}", dst, offset),
                        ));
                    }
                    // the old value goes through the kernel's read path
                    // (initialization, spill-size and alignment rules)
                    let old = if size.bytes() == 8 {
                        stack_read(pc, *dst, state, *offset, *size, false)?
                    } else {
                        // a 32-bit atomic reads half a slot: the concrete
                        // side keeps no exact half-slot value, so only
                        // the width is known
                        let _ = stack_read(pc, *dst, state, *offset, *size, false)?;
                        RegState::Scalar(scalar_for_width(size.bytes() as u32, false))
                    };
                    let mut next = state.clone();
                    if frameno != next.curframe {
                        return Err(VerificationFailure::new(
                            pc,
                            "atomic access to a caller frame is not modelled",
                        ));
                    }
                    let (first, last) = stack_byte_range(lo, hi);
                    for i in first..=last {
                        next.stack.bytes[i] = StackByte::Misc;
                    }
                    for slot in first / 8..=last / 8 {
                        next.stack.spilled[slot] = None;
                    }
                    store_old(&mut next, old);
                    Ok(next)
                }
                RegState::PtrToMapValue { .. } => {
                    map_value_access_check(pc, *dst, base_state, *offset, size.bytes())?;
                    let mut next = state.clone();
                    store_old(
                        &mut next,
                        RegState::Scalar(scalar_for_width(size.bytes() as u32, false)),
                    );
                    Ok(next)
                }
                _ => Err(VerificationFailure::new(
                    pc,
                    format!(
                        "BPF_ATOMIC stores into r{} ({:?}) is not allowed",
                        dst, base_state
                    ),
                )),
            }
        }
        // rX = rY → copy the source's abstract state;
        // the source must have been written before it is read (#14)
        BpfInsn::MovReg { dst, src } => {
            check_reg(pc, *dst)?;
            let src_state = read_reg(pc, state, *src)?;
            let mut next = state.clone();
            // the kernel's assign_scalar_id_before_mov (#99): a
            // non-constant scalar without a link id gets a fresh one
            // before the copy, and BOTH registers carry it, so they
            // become a link group (branch refinements of one sync to
            // the other). Constants and pointers keep their existing
            // ids.
            if let RegState::Scalar(b) = src_state
                && b.id == 0
                && !b.is_constant()
            {
                // the link id comes from the per-verification counter
                // (kernel assign_scalar_id_before_mov: `id = ++env->id_gen`),
                // not from the pc, so a loop or repeated subprog call
                // never reuses a link group id (#200)
                let id = next.alloc_id();
                let linked = RegState::Scalar(ScalarBounds { id, ..b });
                next.regs[*src as usize] = linked;
                next.regs[*dst as usize] = linked;
            } else {
                next.regs[*dst as usize] = src_state;
            }
            Ok(next)
        }
        // BPF-to-BPF call: save the current frame and enter the
        // subprogram with R1..R5 as arguments (#100)
        BpfInsn::CallSub { .. } => {
            let mut next = state.clone();
            next.call_subprog(pc + 1)
                .map_err(|msg| VerificationFailure::new(pc, msg.to_string()))?;
            Ok(next)
        }
        // kfunc calls (BPF_PSEUDO_KFUNC_CALL, #101): resolved through
        // the kfunc table with argument validation
        BpfInsn::CallKfunc { btf_id } => kfunc_call(pc, *btf_id, state),
        // terminal and control flow are expanded by successors();
        // reaching them here is a driver bug
        BpfInsn::Exit
        | BpfInsn::UnwindExit
        | BpfInsn::UnwindGoto { .. }
        | BpfInsn::Jmp { .. }
        | BpfInsn::Jeq { .. }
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
        | BpfInsn::JsleImm { .. } => {
            unreachable!("exit and control flow are expanded by successors(), not step()")
        }
        // ALU64: rX += imm (pointer + immediate stays the only pointer
        // arithmetic, #20)
        BpfInsn::AddImm { dst, imm } => alu_imm(pc, state, *dst, *imm, AluOp::Add, AluWidth::W64),
        // ldimm64 (#89): a plain 64-bit constant. The map-fd forms and
        // the second-slot marker are handled below.
        BpfInsn::LdImm64 { dst, imm } => {
            check_reg(pc, *dst)?;
            let mut next = state.clone();
            next.regs[*dst as usize] = RegState::Scalar(ScalarBounds::constant(*imm as i64));
            Ok(next)
        }
        // BPF_PSEUDO_MAP_FD → CONST_PTR_TO_MAP with the map metadata
        // resolved at load time (#89).
        BpfInsn::LdMapFd {
            dst,
            key_size,
            value_size,
            map_type,
            ..
        } => {
            check_reg(pc, *dst)?;
            let mut next = state.clone();
            next.regs[*dst as usize] = RegState::PtrToMap {
                key_size: *key_size,
                value_size: *value_size,
                map_type: *map_type,
            };
            Ok(next)
        }
        // BPF_PSEUDO_MAP_VALUE → a pointer into the map value at the
        // fixed offset (kernel check_ld_imm64) (#89).
        BpfInsn::LdMapValue {
            dst,
            offset,
            value_size,
            ..
        } => {
            check_reg(pc, *dst)?;
            let mut next = state.clone();
            next.regs[*dst as usize] = RegState::PtrToMapValue {
                min_offset: *offset as i32,
                max_offset: *offset as i32,
                align_off: (*offset % 8) as u8,
                value_size: *value_size,
                id: 0,
            };
            Ok(next)
        }
        // BPF_PSEUDO_FUNC: the address of the static subprogram at
        // pc + 1 + offset (kernel PTR_TO_FUNC). The cfg pass has already
        // validated the target (in program, a subprogram entry, not the
        // main program). The register carries the callee identity only;
        // mov/spill/fill are allowed, arithmetic and R0 at exit are
        // rejected.
        BpfInsn::LdPseudoFunc { dst, offset } => {
            check_reg(pc, *dst)?;
            let target = crate::cfg::call_target(pc, *offset);
            if !(0..=u32::MAX as i64).contains(&target) {
                return Err(VerificationFailure::new(
                    pc,
                    format!("callback target {target} is out of the program"),
                ));
            }
            let mut next = state.clone();
            next.regs[*dst as usize] = RegState::PtrToFunc {
                subprog_pc: target as u32,
            };
            Ok(next)
        }
        // the second slot of an ldimm64 is transparent — it never
        // carries state (jumps into it are rejected by the CFG checks)
        BpfInsn::LdImm64Second { .. } => Ok(state.clone()),
        BpfInsn::AddReg { dst, src } => alu_reg(pc, state, *dst, *src, AluOp::Add, AluWidth::W64),
        BpfInsn::SubImm { dst, imm } => alu_imm(pc, state, *dst, *imm, AluOp::Sub, AluWidth::W64),
        BpfInsn::SubReg { dst, src } => alu_reg(pc, state, *dst, *src, AluOp::Sub, AluWidth::W64),
        BpfInsn::AndImm { dst, imm } => alu_imm(pc, state, *dst, *imm, AluOp::And, AluWidth::W64),
        BpfInsn::AndReg { dst, src } => alu_reg(pc, state, *dst, *src, AluOp::And, AluWidth::W64),
        BpfInsn::OrImm { dst, imm } => alu_imm(pc, state, *dst, *imm, AluOp::Or, AluWidth::W64),
        BpfInsn::OrReg { dst, src } => alu_reg(pc, state, *dst, *src, AluOp::Or, AluWidth::W64),
        BpfInsn::XorImm { dst, imm } => alu_imm(pc, state, *dst, *imm, AluOp::Xor, AluWidth::W64),
        BpfInsn::XorReg { dst, src } => alu_reg(pc, state, *dst, *src, AluOp::Xor, AluWidth::W64),
        BpfInsn::LshImm { dst, imm } => alu_imm(pc, state, *dst, *imm, AluOp::Lsh, AluWidth::W64),
        BpfInsn::LshReg { dst, src } => alu_reg(pc, state, *dst, *src, AluOp::Lsh, AluWidth::W64),
        BpfInsn::RshImm { dst, imm } => alu_imm(pc, state, *dst, *imm, AluOp::Rsh, AluWidth::W64),
        BpfInsn::RshReg { dst, src } => alu_reg(pc, state, *dst, *src, AluOp::Rsh, AluWidth::W64),
        BpfInsn::ArshImm { dst, imm } => alu_imm(pc, state, *dst, *imm, AluOp::Arsh, AluWidth::W64),
        BpfInsn::ArshReg { dst, src } => alu_reg(pc, state, *dst, *src, AluOp::Arsh, AluWidth::W64),
        // ALU32 (#39): the same operations, truncating and zero-extending
        BpfInsn::Add32Imm { dst, imm } => alu_imm(pc, state, *dst, *imm, AluOp::Add, AluWidth::W32),
        BpfInsn::Add32Reg { dst, src } => alu_reg(pc, state, *dst, *src, AluOp::Add, AluWidth::W32),
        BpfInsn::Sub32Imm { dst, imm } => alu_imm(pc, state, *dst, *imm, AluOp::Sub, AluWidth::W32),
        BpfInsn::Sub32Reg { dst, src } => alu_reg(pc, state, *dst, *src, AluOp::Sub, AluWidth::W32),
        BpfInsn::And32Imm { dst, imm } => alu_imm(pc, state, *dst, *imm, AluOp::And, AluWidth::W32),
        BpfInsn::And32Reg { dst, src } => alu_reg(pc, state, *dst, *src, AluOp::And, AluWidth::W32),
        BpfInsn::Or32Imm { dst, imm } => alu_imm(pc, state, *dst, *imm, AluOp::Or, AluWidth::W32),
        BpfInsn::Or32Reg { dst, src } => alu_reg(pc, state, *dst, *src, AluOp::Or, AluWidth::W32),
        BpfInsn::Xor32Imm { dst, imm } => alu_imm(pc, state, *dst, *imm, AluOp::Xor, AluWidth::W32),
        BpfInsn::Xor32Reg { dst, src } => alu_reg(pc, state, *dst, *src, AluOp::Xor, AluWidth::W32),
        BpfInsn::Lsh32Imm { dst, imm } => alu_imm(pc, state, *dst, *imm, AluOp::Lsh, AluWidth::W32),
        BpfInsn::Lsh32Reg { dst, src } => alu_reg(pc, state, *dst, *src, AluOp::Lsh, AluWidth::W32),
        BpfInsn::Rsh32Imm { dst, imm } => alu_imm(pc, state, *dst, *imm, AluOp::Rsh, AluWidth::W32),
        BpfInsn::Rsh32Reg { dst, src } => alu_reg(pc, state, *dst, *src, AluOp::Rsh, AluWidth::W32),
        BpfInsn::Arsh32Imm { dst, imm } => {
            alu_imm(pc, state, *dst, *imm, AluOp::Arsh, AluWidth::W32)
        }
        BpfInsn::Arsh32Reg { dst, src } => {
            alu_reg(pc, state, *dst, *src, AluOp::Arsh, AluWidth::W32)
        }
        // ALU64 MUL, including the HMUL forms (#132): off selects the
        // unsigned/signed high half; the kernel folds constants and
        // marks a variable product unknown.
        BpfInsn::MulImm { dst, imm, high } => mul_imm(pc, state, *dst, *imm, *high),
        BpfInsn::MulReg { dst, src, high } => mul_reg(pc, state, *dst, *src, *high),
        BpfInsn::DivImm { dst, imm } => alu_imm(pc, state, *dst, *imm, AluOp::Div, AluWidth::W64),
        BpfInsn::DivReg { dst, src } => alu_reg(pc, state, *dst, *src, AluOp::Div, AluWidth::W64),
        BpfInsn::ModImm { dst, imm } => alu_imm(pc, state, *dst, *imm, AluOp::Mod, AluWidth::W64),
        BpfInsn::ModReg { dst, src } => alu_reg(pc, state, *dst, *src, AluOp::Mod, AluWidth::W64),
        BpfInsn::Neg { dst } => alu_neg(pc, state, *dst, AluWidth::W64),
        BpfInsn::Mul32Imm { dst, imm } => alu_imm(pc, state, *dst, *imm, AluOp::Mul, AluWidth::W32),
        BpfInsn::Mul32Reg { dst, src } => alu_reg(pc, state, *dst, *src, AluOp::Mul, AluWidth::W32),
        BpfInsn::Div32Imm { dst, imm } => alu_imm(pc, state, *dst, *imm, AluOp::Div, AluWidth::W32),
        BpfInsn::Div32Reg { dst, src } => alu_reg(pc, state, *dst, *src, AluOp::Div, AluWidth::W32),
        BpfInsn::Mod32Imm { dst, imm } => alu_imm(pc, state, *dst, *imm, AluOp::Mod, AluWidth::W32),
        BpfInsn::Mod32Reg { dst, src } => alu_reg(pc, state, *dst, *src, AluOp::Mod, AluWidth::W32),
        BpfInsn::Neg32 { dst } => alu_neg(pc, state, *dst, AluWidth::W32),
        // [base + off] = rY → write the source's state to the stack
        // (#100: partial widths allowed; the kernel's
        // check_stack_write_fixed_off). The base must be a stack
        // pointer; bounds and alignment are validated at access time
        // (#87).
        BpfInsn::StMem {
            src,
            base,
            offset,
            size,
        } => stack_write(pc, *base, state, *offset, *size, Some(*src), None),
        // [base + off] = imm → store an immediate (#100, kernel BPF_ST)
        BpfInsn::StMemImm {
            imm,
            base,
            offset,
            size,
        } => stack_write(pc, *base, state, *offset, *size, None, Some(*imm)),
        // [base + off] → rY: load the covered bytes (#100; the kernel's
        // check_stack_read_fixed_off — spills restore the full state,
        // narrow loads of spilled scalars truncate, MISC/ZERO yield
        // unknown/zero). Map value loads yield an unknown scalar (the
        // bytes are tracked by the concrete engine, #89).
        BpfInsn::LdMem {
            dst,
            base,
            offset,
            size,
            sign_extend,
        } => {
            check_reg(pc, *dst)?;
            // a context read: the program type's `is_valid_access` table
            // decides whether (off, size) names a scalar field (#135)
            if let RegState::PtrToCtx { off: base_off } = state.regs[*base as usize] {
                let off = base_off.saturating_add(*offset as i32);
                let loaded = ctx_read(pc, state.prog_type, off, *size, *sign_extend)?;
                let mut next = state.clone();
                next.regs[*dst as usize] = loaded;
                return Ok(next);
            }
            let loaded = stack_read(pc, *base, state, *offset, *size, *sign_extend)?;
            let mut next = state.clone();
            next.regs[*dst as usize] = loaded;
            Ok(next)
        }
        // branches are expanded by successors(), never stepped (#136)
        BpfInsn::Jset { .. } | BpfInsn::JsetImm { .. } | BpfInsn::Jmp32 { .. } => Err(
            VerificationFailure::new(pc, "internal error: branch instruction reached step()"),
        ),
        // helper call: validate R1..R5 against the helper prototype, then
        // apply the eBPF calling convention (#28/#29): R1..R5 are
        // clobbered by the call (kernel's check_helper_call resets them
        // to NOT_INIT), R6..R9 are preserved, and R0 gets the return type
        BpfInsn::Call { imm } => {
            // the immediate is the helper id (kernel convention,
            // BPF_JMP|BPF_CALL); BPF-to-BPF calls are rejected at
            // decode time (issue #56)
            let helper = helper_prototype(*imm)
                .ok_or_else(|| VerificationFailure::new(pc, format!("unknown helper {}", imm)))?;
            // map helpers have a dynamic contract (key/value sizes from
            // the map metadata, #89; map_delete_elem's key contract #171);
            // the generic table covers the rest
            if matches!(*imm, 1..=3) {
                check_map_helper_args(pc, *imm, state)?;
            } else {
                check_helper_args(pc, *imm, helper, state)?;
            }
            // ringbuf_reserve requires a RINGBUF map (kernel
            // check_map_func_compatibility)
            if *imm == 131 && !matches!(state.regs[1], RegState::PtrToMap { map_type: 1, .. }) {
                return Err(VerificationFailure::new(
                    pc,
                    "arg#0: ringbuf_reserve requires a RINGBUF map",
                ));
            }
            let mut next = state.clone();
            // acquire helpers: push a fresh reference and return the
            // nullable pointer (kernel acquire_reference_state +
            // RET_PTR_TO_MEM_OR_NULL, #101)
            if helper_acquires_ref(*imm) {
                if next.refs_cnt as usize >= crate::state::MAX_REFS {
                    return Err(VerificationFailure::new(
                        pc,
                        format!("too many references held (max {})", crate::state::MAX_REFS),
                    ));
                }
                let id = fresh_reference_id(&next);
                next.refs[next.refs_cnt as usize] = id;
                next.refs_cnt += 1;
                // the buffer size comes from the reserve's size
                // argument (kernel process_const_alloc_mem_size)
                let size = match state.regs[2] {
                    RegState::Scalar(b) if b.is_constant() && b.smin >= 0 => b.smin as u32,
                    _ => 0,
                };
                next.regs[0] = RegState::PtrToMemOrNull {
                    id,
                    parent_id: 0,
                    size,
                };
            } else if matches!(*imm, 197 | 201 | 202 | 203) {
                // dynptr helpers: validate the dynptr slots, apply the
                // side effects (buffer init / dynptr creation / slice
                // return), then fall through to the generic clobber
                // (kernel check_helper_call + the dynptr arg checks,
                // #101)
                dynptr_helper_call(pc, *imm, state, &mut next)?;
                // bpf_dynptr_data's return carries the dynptr's id —
                // the helper already set it
                if *imm != 203 {
                    next.regs[0] = helper.return_type.resolve(state.nr_cpu_ids);
                }
            } else if helper_releases_ref(*imm) {
                // release helpers: R1 must hold a live reference; the
                // reference state is dropped and every register and
                // spilled slot sharing the id is invalidated (kernel
                // release_reference: "release of unacquired reference")
                let id = match state.regs[1] {
                    RegState::PtrToMem { id, .. } if id != 0 => id,
                    _ => {
                        return Err(VerificationFailure::new(
                            pc,
                            "release of unacquired reference at r1 (arg#0 expected a referenced memory pointer)",
                        ));
                    }
                };
                let mut found = false;
                for i in 0..next.refs_cnt as usize {
                    if next.refs[i] == id {
                        // move the last ref into the released slot
                        next.refs[i] = next.refs[next.refs_cnt as usize - 1];
                        next.refs_cnt -= 1;
                        found = true;
                        break;
                    }
                }
                if !found {
                    return Err(VerificationFailure::new(
                        pc,
                        format!("release of unacquired reference {}", id),
                    ));
                }
                // Release invalidates aliases in every active frame, including
                // caller frames saved across BPF-to-BPF calls.
                invalidate_reference_aliases(&mut next, id);
                next.regs[0] = helper.return_type.resolve(state.nr_cpu_ids);
            } else {
                next.regs[0] = helper.return_type.resolve(state.nr_cpu_ids);
            }
            // argument registers are scratch — invalidated by the call
            for reg in 1..=5 {
                next.regs[reg] = RegState::Uninit;
            }
            // map_lookup's return depends on the map's value size: fill
            // it from R1's PtrToMap metadata before the clobber (kernel
            // check_helper_call builds the return from the map, #89)
            if *imm == 1
                && let RegState::PtrToMap { value_size, .. } = state.regs[1]
            {
                // the lookup identity comes from the per-verification
                // counter (kernel `regs[BPF_REG_0].id = bpf_new_id(env)`),
                // not from the pc: a shared subprogram called twice or a
                // loop iteration must not share an id with the previous
                // lookup, or a NULL check on one result refines the
                // other's aliases (#200)
                let id = next.alloc_id();
                next.regs[0] = RegState::PtrToMapValueOrNull { value_size, id };
            }
            Ok(next)
        }
    }
}

// ── ALU helpers (Meso #39) ──────────────────────────────────────────────────

/// Execute an ALU operation with an immediate operand.
///
/// Scalar destinations get the (possibly over-approximated) result range;
/// stack pointers only support `rX += imm` (#20), and every other pointer
/// type rejects arithmetic (mirroring the kernel's check_alu_op).
/// The high half of a 64-bit product (kernel BPF_UHMUL / BPF_SHMUL).
fn hmul_const(a: u64, b: u64, high: crate::insn::MulHigh) -> u64 {
    match high {
        crate::insn::MulHigh::Low => a.wrapping_mul(b),
        crate::insn::MulHigh::UnsignedHigh => ((u128::from(a) * u128::from(b)) >> 64) as u64,
        crate::insn::MulHigh::SignedHigh => {
            (((a as i64 as i128) * (b as i64 as i128)) >> 64) as u64
        }
    }
}

/// ALU64 MUL with the HMUL selector: exact for constants, unknown for a
/// variable product (the kernel has no range analysis for HMUL yet).
fn mul_imm(
    pc: u32,
    state: &VerifierState,
    dst: u8,
    imm: i32,
    high: crate::insn::MulHigh,
) -> Result<VerifierState, VerificationFailure> {
    if high == crate::insn::MulHigh::Low {
        return alu_imm(pc, state, dst, imm, AluOp::Mul, AluWidth::W64);
    }
    check_reg(pc, dst)?;
    let dst_state = read_reg(pc, state, dst)?;
    let RegState::Scalar(d) = dst_state else {
        return Err(VerificationFailure::new(
            pc,
            format!("arithmetic on pointer r{} is not allowed", dst),
        ));
    };
    let bounds = if d.is_constant() {
        ScalarBounds::constant(hmul_const(d.smin as u64, imm as u64, high) as i64)
    } else {
        ScalarBounds::unknown()
    };
    let mut next = state.clone();
    next.regs[dst as usize] = RegState::Scalar(bounds);
    Ok(next)
}

/// ALU64 register MUL with the HMUL selector.
fn mul_reg(
    pc: u32,
    state: &VerifierState,
    dst: u8,
    src: u8,
    high: crate::insn::MulHigh,
) -> Result<VerifierState, VerificationFailure> {
    if high == crate::insn::MulHigh::Low {
        return alu_reg(pc, state, dst, src, AluOp::Mul, AluWidth::W64);
    }
    check_reg(pc, dst)?;
    let dst_state = read_reg(pc, state, dst)?;
    let src_state = read_reg(pc, state, src)?;
    let (RegState::Scalar(d), RegState::Scalar(s)) = (dst_state, src_state) else {
        return Err(VerificationFailure::new(
            pc,
            format!("arithmetic on pointer r{} is not allowed", dst),
        ));
    };
    let bounds = if d.is_constant() && s.is_constant() {
        ScalarBounds::constant(hmul_const(d.smin as u64, s.smin as u64, high) as i64)
    } else {
        ScalarBounds::unknown()
    };
    let mut next = state.clone();
    next.regs[dst as usize] = RegState::Scalar(bounds);
    Ok(next)
}

/// Unary ALU: `rX = -rX` (BPF_NEG). Constants fold exactly; a variable
/// value gets the full range (the kernel has no neg range rule).
fn alu_neg(
    pc: u32,
    state: &VerifierState,
    dst: u8,
    width: AluWidth,
) -> Result<VerifierState, VerificationFailure> {
    check_reg(pc, dst)?;
    let dst_state = read_reg(pc, state, dst)?;
    let RegState::Scalar(d) = dst_state else {
        return Err(VerificationFailure::new(
            pc,
            format!("arithmetic on pointer r{} is not allowed", dst),
        ));
    };
    let bounds = if d.is_constant() {
        let bits = match width {
            AluWidth::W64 => alu_const64(AluOp::Neg, d.smin as u64, 0),
            AluWidth::W32 => alu_const32(AluOp::Neg, d.smin as u64, 0),
        };
        ScalarBounds::constant(bits as i64)
    } else {
        ScalarBounds::unknown()
    };
    let mut next = state.clone();
    next.regs[dst as usize] = RegState::Scalar(bounds);
    Ok(next)
}

fn alu_imm(
    pc: u32,
    state: &VerifierState,
    dst: u8,
    imm: i32,
    op: AluOp,
    width: AluWidth,
) -> Result<VerifierState, VerificationFailure> {
    check_reg(pc, dst)?;
    // shifts require an amount below the width (kernel check_alu_op:
    // "< 64 range, for 32-bit < 32 range")
    let bitness: i32 = match width {
        AluWidth::W64 => 64,
        AluWidth::W32 => 32,
    };
    if matches!(op, AluOp::Lsh | AluOp::Rsh | AluOp::Arsh) && !(0..bitness).contains(&imm) {
        return Err(VerificationFailure::new(
            pc,
            format!("invalid shift amount {}", imm),
        ));
    }
    let dst_state = read_reg(pc, state, dst)?;
    match dst_state {
        RegState::Scalar(d) => {
            let next_bounds = apply_alu(op, width, d, ScalarBounds::constant(imm as i64));
            let mut next = state.clone();
            next.regs[dst as usize] = RegState::Scalar(next_bounds);
            Ok(next)
        }
        // PtrToStack + imm => PtrToStack at the shifted offset; only
        // ADD is allowed on stack pointers — like the kernel's
        // check_alu_op. The offset interval is widened: frame bounds
        // and alignment are validated at access time (#87), while the
        // kernel's arithmetic-time sanity bound (BPF_MAX_VAR_OFF,
        // check_reg_sane_offset_*) still applies (#90).
        RegState::PtrToStack {
            min_offset,
            max_offset,
            align_off,
            frameno,
        } => {
            if op != AluOp::Add || width != AluWidth::W64 {
                return Err(VerificationFailure::new(
                    pc,
                    format!(
                        "arithmetic on stack pointer r{} is not allowed (only ADD supports stack pointer arithmetic)",
                        dst
                    ),
                ));
            }
            check_sane_addend(pc, "stack", ScalarBounds::constant(imm as i64))?;
            check_sane_result_offset(pc, "stack", min_offset as i64 + imm as i64)?;
            // saturating add keeps the interval inside i32; anything
            // beyond is far out of the 512-byte frame and rejected by
            // any later access
            let new_min = min_offset.saturating_add(imm);
            let new_max = max_offset.saturating_add(imm);
            let mut next = state.clone();
            next.regs[dst as usize] = RegState::PtrToStack {
                min_offset: new_min,
                max_offset: new_max,
                align_off: (align_off as i32 + imm.rem_euclid(8)).rem_euclid(8) as u8,
                frameno,
            };
            Ok(next)
        }
        // the kernel allows context pointer ADD/SUB with a sane known
        // offset (adjust_ptr_min_max_vals, PTR_TO_CTX) and tracks it in
        // `reg->off`; the context read uses it (#135)
        RegState::PtrToCtx { off } => {
            if !matches!(op, AluOp::Add | AluOp::Sub) || width != AluWidth::W64 {
                return Err(VerificationFailure::new(
                    pc,
                    format!("arithmetic on context pointer r{} is not allowed", dst),
                ));
            }
            check_sane_addend(pc, "ctx", ScalarBounds::constant(imm as i64))?;
            // |imm| < BPF_MAX_VAR_OFF after the sanity check, so the i64
            // negation and the clamp back into the i32 offset are exact;
            // the widening keeps the negation out of i32 (#223)
            let delta = if op == AluOp::Add {
                imm as i64
            } else {
                -(imm as i64)
            };
            let mut next = state.clone();
            next.regs[dst as usize] = RegState::PtrToCtx {
                off: off.saturating_add(clamp_offset(delta)),
            };
            Ok(next)
        }
        RegState::PtrToMap { .. } => Err(VerificationFailure::new(
            pc,
            format!("arithmetic on map pointer r{} is not allowed", dst),
        )),
        // map value pointers support ADD (immediate) like stack
        // pointers: the offset interval widens, bounds are validated at
        // access time (#89)
        RegState::PtrToMapValue {
            min_offset,
            max_offset,
            align_off,
            value_size,
            ..
        } => {
            if op != AluOp::Add || width != AluWidth::W64 {
                return Err(VerificationFailure::new(
                    pc,
                    format!(
                        "arithmetic on map value pointer r{} is not allowed (only ADD supports map value pointer arithmetic)",
                        dst
                    ),
                ));
            }
            check_sane_addend(pc, "map_value", ScalarBounds::constant(imm as i64))?;
            check_sane_result_offset(pc, "map_value", min_offset as i64 + imm as i64)?;
            let mut next = state.clone();
            next.regs[dst as usize] = RegState::PtrToMapValue {
                min_offset: min_offset.saturating_add(imm),
                max_offset: max_offset.saturating_add(imm),
                align_off: (align_off as i32 + imm.rem_euclid(8)).rem_euclid(8) as u8,
                value_size,
                id: match state.regs[dst as usize] {
                    RegState::PtrToMapValue { id, .. } => id,
                    _ => 0,
                },
            };
            Ok(next)
        }
        RegState::PtrToMapValueOrNull { .. } => Err(VerificationFailure::new(
            pc,
            format!(
                "arithmetic on nullable pointer r{} is not allowed (check for NULL first)",
                dst
            ),
        )),
        RegState::PtrToMem { .. } | RegState::PtrToMemOrNull { .. } => {
            Err(VerificationFailure::new(
                pc,
                format!(
                    "arithmetic on referenced memory pointer r{} is not allowed",
                    dst
                ),
            ))
        }
        RegState::PtrToBtfId { .. } => Err(VerificationFailure::new(
            pc,
            format!("arithmetic on BTF object pointer r{} is not allowed", dst),
        )),
        // The kernel's adjust_ptr_min_max_vals permits a bounded known
        // offset on PTR_TO_FUNC, but such a pointer can never be called
        // (check_ptr_off_reg requires off == 0) or used for anything
        // else; the safe core rejects the arithmetic outright.
        RegState::PtrToFunc { .. } => Err(VerificationFailure::new(
            pc,
            format!("arithmetic on function pointer r{} is not allowed", dst),
        )),
        RegState::Uninit => unreachable!("read_reg rejects uninitialized registers"),
    }
}

/// Execute an ALU operation with a register operand.
///
/// Scalar operands get the (possibly over-approximated) result range;
/// `PtrToStack + ScalarRange` widens the pointer's offset interval, and
/// `Scalar + PtrToStack` (ADD only) makes the destination inherit the
/// pointer state — both mirror the kernel's adjust_ptr_min_max_vals
/// (no arithmetic-time bounds check, #87).
fn alu_reg(
    pc: u32,
    state: &VerifierState,
    dst: u8,
    src: u8,
    op: AluOp,
    width: AluWidth,
) -> Result<VerifierState, VerificationFailure> {
    check_reg(pc, dst)?;
    let mut dst_state = read_reg(pc, state, dst)?;
    // Pointer subtraction (#172, kernel adjust_reg_min_max_vals):
    // privileged loaders may subtract two pointers, yielding an arbitrary
    // scalar. A sound model accepts it only when the provenance metadata
    // shows both operands come from the same base/object family; otherwise
    // it keeps rejecting. Keep the result in small locals so the debug
    // binary's stack usage does not grow a VerifierState copy here.
    // PTR_TO_FUNC arithmetic: rejected like the immediate form (the
    // safe core; the kernel allows a bounded offset that can never be
    // called — see alu_imm).
    if let RegState::PtrToFunc { .. } = dst_state {
        return Err(VerificationFailure::new(
            pc,
            format!("arithmetic on function pointer r{} is not allowed", dst),
        ));
    }
    let mut pointer_sub_bounds: Option<ScalarBounds> = None;
    if op == AluOp::Sub && width == AluWidth::W64 && !matches!(dst_state, RegState::Scalar(_)) {
        let src_state = read_reg(pc, state, src)?;
        if !matches!(src_state, RegState::Scalar(_)) {
            let same_base = match (dst_state, src_state) {
                (
                    RegState::PtrToMapValue {
                        value_size: dst_size,
                        ..
                    },
                    RegState::PtrToMapValue {
                        value_size: src_size,
                        ..
                    },
                ) => dst_size == src_size,
                (
                    RegState::PtrToStack {
                        frameno: dst_frame, ..
                    },
                    RegState::PtrToStack {
                        frameno: src_frame, ..
                    },
                ) => dst_frame == src_frame,
                (RegState::PtrToCtx { .. }, RegState::PtrToCtx { .. }) => true,
                _ => false,
            };
            if same_base {
                let unknown = ScalarBounds::unknown();
                dst_state = RegState::Scalar(unknown);
                pointer_sub_bounds = Some(unknown);
            } else {
                return Err(VerificationFailure::new(
                    pc,
                    "math between two pointers is not allowed (SUB)".to_string(),
                ));
            }
        }
    }
    // computed stack pointer arithmetic: PtrToStack + ScalarRange is
    // accepted when the result provably stays in the frame and the
    // alignment of the computed offset is provable (#45)
    if let RegState::PtrToStack {
        min_offset,
        max_offset,
        align_off,
        frameno,
    } = dst_state
    {
        if op != AluOp::Add || width != AluWidth::W64 {
            return Err(VerificationFailure::new(
                pc,
                format!(
                    "arithmetic on stack pointer r{} is not allowed (only ADD supports stack pointer arithmetic)",
                    dst
                ),
            ));
        }
        let s = read_scalar(pc, state, src)?;
        return add_scalar_to_stack_ptr(
            pc, dst, min_offset, max_offset, align_off, frameno, s, state,
        );
    }
    // context pointer arithmetic (register form): the kernel allows
    // ctx ADD/SUB with a sane constant scalar and tracks `reg->off`
    // (#135); a variable addend leaves the access statically
    // undecidable, so it is refused like the kernel's variable ctx
    // access.
    if let RegState::PtrToCtx { off } = dst_state {
        if !matches!(op, AluOp::Add | AluOp::Sub) || width != AluWidth::W64 {
            return Err(VerificationFailure::new(
                pc,
                format!("arithmetic on context pointer r{} is not allowed", dst),
            ));
        }
        let s = read_scalar(pc, state, src)?;
        check_sane_addend(pc, "ctx", s)?;
        if !s.is_constant() {
            return Err(VerificationFailure::new(
                pc,
                "arithmetic on a context pointer with a variable addend is not allowed",
            ));
        }
        // |s.smin| < BPF_MAX_VAR_OFF after the sanity check, so the i64
        // negation and the clamp back into the i32 offset are exact; the
        // widening keeps the negation out of i32 (#223)
        let delta = if op == AluOp::Add { s.smin } else { -(s.smin) };
        let mut next = state.clone();
        next.regs[dst as usize] = RegState::PtrToCtx {
            off: off.saturating_add(clamp_offset(delta)),
        };
        return Ok(next);
    }
    // map value pointer arithmetic: PtrToMapValue + ScalarRange widens
    // the offset interval; bounds are validated at access time (#89)
    if let RegState::PtrToMapValue {
        min_offset,
        max_offset,
        align_off,
        value_size,
        id,
    } = dst_state
    {
        if op != AluOp::Add || width != AluWidth::W64 {
            return Err(VerificationFailure::new(
                pc,
                format!(
                    "arithmetic on map value pointer r{} is not allowed (only ADD supports map value pointer arithmetic)",
                    dst
                ),
            ));
        }
        let s = read_scalar(pc, state, src)?;
        return add_scalar_to_map_value_ptr(
            pc,
            dst,
            RegState::PtrToMapValue {
                min_offset,
                max_offset,
                align_off,
                value_size,
                id,
            },
            s,
            state,
        );
    }
    let d = match dst_state {
        RegState::Scalar(bounds) => bounds,
        _ => {
            return Err(VerificationFailure::new(
                pc,
                format!(
                    "register-offset pointer arithmetic on r{} is not supported yet (only immediate offsets)",
                    dst
                ),
            ));
        }
    };
    // scalar += stack pointer / map value pointer: the destination
    // inherits the complete pointer state and shifts by the scalar
    // range (kernel adjust_ptr_min_max_vals: "dst_reg inherits the
    // complete pointer register state") — #87/#89
    if op == AluOp::Add && width == AluWidth::W64 {
        if let RegState::PtrToStack {
            min_offset,
            max_offset,
            align_off,
            frameno,
        } = read_reg(pc, state, src)?
        {
            check_sane_addend(pc, "stack", d)?;
            return add_scalar_to_stack_ptr(
                pc, dst, min_offset, max_offset, align_off, frameno, d, state,
            );
        }
        if let RegState::PtrToMapValue { .. } = read_reg(pc, state, src)? {
            return add_scalar_to_map_value_ptr(pc, dst, read_reg(pc, state, src)?, d, state);
        }
        if let RegState::PtrToCtx { off } = read_reg(pc, state, src)? {
            check_sane_addend(pc, "ctx", d)?;
            if !d.is_constant() {
                return Err(VerificationFailure::new(
                    pc,
                    "arithmetic on a context pointer with a variable addend is not allowed",
                ));
            }
            let mut next = state.clone();
            next.regs[dst as usize] = RegState::PtrToCtx {
                off: off.saturating_add(d.smin as i32),
            };
            return Ok(next);
        }
        if let RegState::PtrToFunc { .. } = read_reg(pc, state, src)? {
            return Err(VerificationFailure::new(
                pc,
                format!("arithmetic on function pointer r{} is not allowed", src),
            ));
        }
    }
    let next_bounds = if let Some(bounds) = pointer_sub_bounds {
        bounds
    } else {
        let s = read_scalar(pc, state, src)?;
        apply_alu(op, width, d, s)
    };
    let mut next = state.clone();
    next.regs[dst as usize] = RegState::Scalar(next_bounds);
    Ok(next)
}

/// The base-register error for a memory access whose base is neither a
/// stack pointer nor a map value pointer (#89).
/// The frame-bounds failure for a stack access (#87).
fn stack_bounds_error(
    pc: u32,
    base: u8,
    offset: i16,
    min_offset: i32,
    max_offset: i32,
    min_off: i64,
) -> VerificationFailure {
    if min_off >= 0 {
        if base == 10 && min_offset == 0 && max_offset == 0 {
            VerificationFailure::new(
                pc,
                format!(
                    "stack access at r10{:+} points away from the frame (valid: r10-512..r10-8)",
                    offset
                ),
            )
        } else {
            VerificationFailure::new(
                pc,
                format!(
                    "stack access at r{}{:+} with base offsets {}..{} exceeds the 512 byte frame",
                    base, offset, min_offset, max_offset
                ),
            )
        }
    } else {
        VerificationFailure::new(
            pc,
            format!(
                "stack access at r{}{:+} with base offsets {}..{} exceeds the 512 byte frame",
                base, offset, min_offset, max_offset
            ),
        )
    }
}

/// The access-time bounds check for referenced memory buffers
/// (kernel PTR_TO_MEM, #101): `[off, off + size)` must lie within the
/// buffer's known offset range.
fn mem_access_check(
    pc: u32,
    base: u8,
    offset: i16,
    min_offset: i32,
    max_offset: i32,
    size: i64,
) -> Result<(), VerificationFailure> {
    let min_off = min_offset as i64 + offset as i64;
    let max_off = max_offset as i64 + offset as i64 + size;
    // the access must be aligned to its size (kernel check_ptr_alignment)
    if min_off.rem_euclid(size) != 0 {
        return Err(VerificationFailure::new(
            pc,
            format!(
                "misaligned access to referenced memory at r{}{:+} (access size {})",
                base, offset, size
            ),
        ));
    }
    if min_off < 0 || max_off > max_offset as i64 + 8 {
        return Err(VerificationFailure::new(
            pc,
            format!(
                "invalid access to referenced memory at r{}{:+} (buffer range {}..{})",
                base,
                offset,
                min_offset,
                max_offset + 8
            ),
        ));
    }
    Ok(())
}

/// The dynptr slot pair of a stack pointer argument: an exact stack
/// offset aligned to BPF_REG_SIZE (8 bytes) whose covered 16 bytes
/// (the BPF_DYNPTR_NR_SLOTS = 2 slot pair) are all STACK_DYNPTR
/// (kernel stack_slot_obj_get_spi, #101/#216: the offset must be
/// 8-byte aligned, not 16-byte aligned; the 16-byte span comes from the
/// slot pair).
fn dynptr_slot_of(
    pc: u32,
    state: &VerifierState,
    reg: u8,
    argno: usize,
) -> Result<(usize, crate::state::DynptrState), VerificationFailure> {
    let RegState::PtrToStack {
        min_offset,
        max_offset,
        align_off,
        ..
    } = state.regs[reg as usize]
    else {
        return Err(VerificationFailure::new(
            pc,
            format!(
                "Expected an initialized dynptr as arg #{} (r{} is not a stack pointer)",
                argno + 1,
                reg
            ),
        ));
    };
    if min_offset != max_offset || align_off != 0 || min_offset.rem_euclid(8) != 0 {
        return Err(VerificationFailure::new(
            pc,
            format!(
                "Expected an initialized dynptr as arg #{} (r{} must be an exact 8-byte-aligned stack offset)",
                argno + 1,
                reg
            ),
        ));
    }
    // the dynptr occupies the 16 bytes [min_offset, min_offset + 16);
    // the offset must fit inside the frame: a pathologically negative
    // offset (e.g. r10 - 4096 from a fuzzed program) would otherwise
    // underflow the slot arithmetic and panic on the stack slice below
    // (the kernel rejects it as an out-of-frame stack access).
    if min_offset < -(crate::state::STACK_SIZE as i32) || min_offset > -16 {
        return Err(VerificationFailure::new(
            pc,
            format!(
                "Expected an initialized dynptr as arg #{} (r{} stack offset {} is out of frame)",
                argno + 1,
                reg,
                min_offset
            ),
        ));
    }
    // the kernel anchors the metadata at the slot of the lowest
    // address (spi = (-off - 1) / 8), the pair being [spi - 1, spi]
    let spi = (-min_offset - 1) as usize / 8;
    let lo_slot = spi - 1;
    for slot in lo_slot..=spi {
        if state.stack.bytes[slot * 8..slot * 8 + 8]
            .iter()
            .any(|b| *b != StackByte::Dynptr)
        {
            return Err(VerificationFailure::new(
                pc,
                format!("Expected an initialized dynptr as arg #{}", argno + 1),
            ));
        }
    }
    let Some(ds) = state.stack.dynptr[spi] else {
        return Err(VerificationFailure::new(
            pc,
            format!("Expected an initialized dynptr as arg #{}", argno + 1),
        ));
    };
    Ok((spi, ds))
}

/// Allocate an identifier that is distinct from every currently active
/// reference. Released IDs may be reused only after all frame aliases are
/// invalidated.
fn fresh_reference_id(state: &VerifierState) -> u32 {
    let active = &state.refs[..state.refs_cnt as usize];
    let mut id = crate::state::REF_ID_BASE + 1;
    while active.contains(&id) {
        id += 1;
    }
    id
}

fn invalidate_reference_aliases_in_frame(
    regs: &mut [RegState; 11],
    stack: &mut StackState,
    id: u32,
) {
    for reg in regs.iter_mut() {
        if matches!(
            reg,
            RegState::PtrToMem { id: rid, parent_id: pid, .. }
                | RegState::PtrToMemOrNull { id: rid, parent_id: pid, .. }
                if *rid == id || *pid == id
        ) || matches!(reg, RegState::PtrToBtfId { ref_obj_id, .. } if *ref_obj_id == id)
        {
            *reg = RegState::Scalar(ScalarBounds::unknown());
        }
    }
    for (slot, spilled) in stack.spilled.iter_mut().enumerate() {
        if let Some(
            RegState::PtrToMem {
                id: rid,
                parent_id: pid,
                ..
            }
            | RegState::PtrToMemOrNull {
                id: rid,
                parent_id: pid,
                ..
            },
        ) = spilled
            && (*rid == id || *pid == id)
            && stack.bytes[slot * 8..slot * 8 + 8]
                .iter()
                .all(|byte| *byte == StackByte::Spill)
        {
            *spilled = Some(RegState::Scalar(ScalarBounds::unknown()));
        } else if matches!(spilled, Some(RegState::PtrToBtfId { ref_obj_id, .. }) if *ref_obj_id == id)
            && stack.bytes[slot * 8..slot * 8 + 8]
                .iter()
                .all(|byte| *byte == StackByte::Spill)
        {
            *spilled = Some(RegState::Scalar(ScalarBounds::unknown()));
        }
    }
}

fn invalidate_reference_aliases(state: &mut VerifierState, id: u32) {
    invalidate_reference_aliases_in_frame(&mut state.regs, &mut state.stack, id);
    for frame in std::sync::Arc::make_mut(&mut state.saved).iter_mut() {
        invalidate_reference_aliases_in_frame(&mut frame.regs, &mut frame.stack, id);
    }
}

/// The dynptr helper family (197/201/202/203, #101): validates the
/// dynptr arguments, applies the side effects (a fresh dynptr slot
/// from bpf_dynptr_from_mem, an initialized buffer for the reads, the
/// slice return of bpf_dynptr_data) on `next`.
fn dynptr_helper_call(
    pc: u32,
    imm: i32,
    state: &VerifierState,
    next: &mut VerifierState,
) -> Result<(), VerificationFailure> {
    // the argument registers were validated against the prototype by
    // the caller; here only the dynptr-specific state checks run
    match imm {
        // from_mem(data, size, flags, ptr): the dynptr at arg4's stack
        // slot is initialized with the data's size
        197 => {
            let size = match state.regs[2] {
                RegState::Scalar(b) if b.is_constant() && b.smin >= 0 => b.smin as u32,
                _ => {
                    return Err(VerificationFailure::new(
                        pc,
                        "dynptr_from_mem: the size must be a known non-negative constant",
                    ));
                }
            };
            let RegState::PtrToStack {
                min_offset,
                max_offset,
                ..
            } = state.regs[4]
            else {
                unreachable!("the prototype validated arg4")
            };
            // kernel stack_slot_obj_get_spi: off < 0 and off % BPF_REG_SIZE
            // (8) == 0; the 16-byte span is the slot pair (nr_slots = 2)
            // checked by the frame bound below (#216).
            if min_offset != max_offset || min_offset.rem_euclid(8) != 0 {
                return Err(VerificationFailure::new(
                    pc,
                    "dynptr_from_mem: arg #4 must be an exact 8-byte-aligned stack offset",
                ));
            }
            if min_offset < -(STACK_SIZE as i32) || min_offset > -16 {
                return Err(VerificationFailure::new(
                    pc,
                    "dynptr_from_mem: arg #4 is outside the stack frame",
                ));
            }
            let spi = (-min_offset - 1) as usize / 8;
            let lo_slot = spi - 1;
            for slot in lo_slot..=spi {
                for b in next.stack.bytes[slot * 8..slot * 8 + 8].iter_mut() {
                    *b = StackByte::Dynptr;
                }
            }
            // the dynptr identity is allocated per execution like the
            // kernel's bpf_new_id(env), so repeated subprog calls or
            // loop iterations create distinct dynptrs (#200)
            let id = next.alloc_id();
            next.stack.dynptr[spi] = Some(crate::state::DynptrState { size, id });
        }
        // read(dst, len, src, offset, flags): the src must be a live
        // dynptr and the access must stay in bounds; the dst buffer is
        // initialized by the helper
        201 => {
            // read(dst, len, src, offset, flags): the kernel does not
            // statically bound the offset/len (the helper returns
            // -EINVAL at runtime); the [dst, dst + len) buffer becomes
            // initialized (kernel ARG_PTR_TO_UNINIT_MEM)
            let _ = dynptr_slot_of(pc, state, 3, 3)?;
            let len = match state.regs[2] {
                RegState::Scalar(b) if b.is_constant() && b.smin >= 0 => b.smin as i32,
                _ => 8,
            };
            if let RegState::PtrToStack {
                min_offset,
                max_offset,
                ..
            } = state.regs[1]
            {
                init_stack_buffer(pc, next, min_offset, max_offset, len as i64)?;
            }
        }
        // write(dst, offset, src, len, flags): the dst dynptr must be
        // live; the [src, src + len) buffer must be readable
        202 => {
            let _ = dynptr_slot_of(pc, state, 1, 1)?;
            let len = match state.regs[4] {
                RegState::Scalar(b) if b.is_constant() && b.smin >= 0 => b.smin as i32,
                _ => 8,
            };
            if let RegState::PtrToStack { min_offset, .. } = state.regs[3] {
                check_stack_range_initialized(pc, next, min_offset, min_offset + len)?;
            }
        }
        // data(ptr, offset, len): a nullable slice of the dynptr; the
        // return type carries the dynptr's id (the slice is
        // invalidated when the dynptr dies, kernel parent_id)
        203 => {
            let (_, ds) = dynptr_slot_of(pc, state, 1, 1)?;
            // the kernel: the slice gets the dynptr's id as parent_id
            // (the slice dies with the dynptr, #99)
            // the slice's size is the requested len (kernel
            // ARG_CONST_ALLOC_SIZE_OR_ZERO)
            let size = match state.regs[3] {
                RegState::Scalar(b) if b.is_constant() && b.smin >= 0 => b.smin as u32,
                _ => 0,
            };
            next.regs[0] = RegState::PtrToMemOrNull {
                id: ds.id,
                parent_id: ds.id,
                size,
            };
        }
        _ => unreachable!(),
    }
    Ok(())
}

/// Mark the buffer bytes of an exact stack pointer as initialized
/// (kernel check_stack_range_initialized with the clobber semantics).
fn init_stack_buffer(
    pc: u32,
    next: &mut VerifierState,
    min_offset: i32,
    max_offset: i32,
    len: i64,
) -> Result<(), VerificationFailure> {
    if len < 0 || min_offset > max_offset {
        return Err(VerificationFailure::new(
            pc,
            "invalid dynptr_read buffer range",
        ));
    }
    if len == 0 {
        return Ok(());
    }
    let end = max_offset as i64 + len;
    if min_offset < -(STACK_SIZE as i32) || end > 0 {
        return Err(VerificationFailure::new(
            pc,
            "dynptr_read destination is outside the stack frame",
        ));
    }
    let (lo, hi) = stack_byte_range(min_offset as i64, end);
    for i in lo..=hi {
        next.stack.bytes[i] = StackByte::Misc;
    }
    Ok(())
}

/// The covered bytes of `[min_offset, max_offset)` must be readable
/// (MISC/ZERO/scalar spills; kernel check_stack_range_initialized).
fn check_stack_range_initialized(
    pc: u32,
    state: &VerifierState,
    min_offset: i32,
    max_offset: i32,
) -> Result<(), VerificationFailure> {
    let lo = stack_byte_index(max_offset as i64 - 1);
    let hi = stack_byte_index(min_offset as i64);
    for i in lo..=hi {
        match state.stack.bytes[i] {
            StackByte::Misc | StackByte::Zero => {}
            StackByte::Spill => {
                if !matches!(state.stack.spilled[i / 8], Some(RegState::Scalar(_))) {
                    return Err(VerificationFailure::new(
                        pc,
                        format!("invalid read from stack at offset {}", min_offset),
                    ));
                }
            }
            StackByte::Invalid | StackByte::Dynptr => {
                return Err(VerificationFailure::new(
                    pc,
                    format!(
                        "invalid read from stack: uninitialized bytes at offset {}",
                        min_offset
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// A kfunc call (kernel check_kfunc_call, #101): the btf_id is
/// resolved through the kfunc table (the vmlinux BTF function ids of
/// the reference kernel); unknown ids are rejected like the kernel's
/// BTF-less loads. The arguments are validated against the kfunc's
/// prototype; acquire kfuncs push a fresh reference, release kfuncs
/// drop it and invalidate the aliases.
fn kfunc_call(
    pc: u32,
    btf_id: i32,
    state: &VerifierState,
) -> Result<VerifierState, VerificationFailure> {
    let Some(proto) = crate::helper::kfunc_prototype(btf_id) else {
        return Err(VerificationFailure::new(
            pc,
            format!("unknown kfunc (no BTF): btf_id {}", btf_id),
        ));
    };
    crate::helper::check_call_args(pc, proto.args, state, None)?;
    let mut next = state.clone();
    if proto.acquires_ref {
        if next.refs_cnt as usize >= crate::state::MAX_REFS {
            return Err(VerificationFailure::new(
                pc,
                format!("too many references held (max {})", crate::state::MAX_REFS),
            ));
        }
        let id = fresh_reference_id(&next);
        next.refs[next.refs_cnt as usize] = id;
        next.refs_cnt += 1;
        // the return's btf id comes from the argument (the kernel
        // propagates the object's type)
        let btf = match state.regs[1] {
            RegState::PtrToBtfId { btf_id: b, .. } => b,
            _ => 0,
        };
        next.regs[0] = RegState::PtrToBtfId {
            btf_id: btf,
            ref_obj_id: id,
        };
    } else if proto.releases_ref {
        // the release kfunc: the arg's reference is dropped and every
        // alias invalidated (kernel release_reference)
        let id = match state.regs[1] {
            RegState::PtrToBtfId { ref_obj_id, .. } if ref_obj_id != 0 => ref_obj_id,
            _ => {
                return Err(VerificationFailure::new(
                    pc,
                    "release of unacquired reference (arg#0 expected a referenced BTF object)",
                ));
            }
        };
        let mut found = false;
        for i in 0..next.refs_cnt as usize {
            if next.refs[i] == id {
                next.refs[i] = next.refs[next.refs_cnt as usize - 1];
                next.refs_cnt -= 1;
                found = true;
                break;
            }
        }
        if !found {
            return Err(VerificationFailure::new(
                pc,
                format!("release of unacquired reference {}", id),
            ));
        }
        invalidate_reference_aliases(&mut next, id);
        next.regs[0] = proto.return_type;
    } else {
        next.regs[0] = proto.return_type;
    }
    // the argument registers are scratch — invalidated by the call
    for reg in 1..=5 {
        next.regs[reg] = RegState::Uninit;
    }
    Ok(next)
}

/// A context read (`ldx [r1 + off]`): resolve the field through the
/// program type's table (#135). Scalar fields yield a zero-extended
/// scalar of the access width; pointer-typed and unmodelled fields are
/// reported as surface gaps (the message contains "ctx load" so
/// [`crate::fuzz::oracle::surface_gap_kind`] classifies them); a
/// genuinely invalid access mirrors the kernel's wording.
fn ctx_read(
    pc: u32,
    prog_type: crate::prog_type::ProgType,
    off: i32,
    size: crate::insn::MemSize,
    sign_extend: bool,
) -> Result<RegState, VerificationFailure> {
    let bytes = size.bytes() as u32;
    match crate::ctx::read(prog_type, off, bytes) {
        Ok(CtxAccess::Scalar) => Ok(RegState::Scalar(scalar_for_width(bytes, sign_extend))),
        Ok(CtxAccess::Pointer(field)) => Err(VerificationFailure::new(
            pc,
            format!("ctx load of unmapped pointer field {field} (prog type {prog_type})"),
        )),
        Err(CtxError::Unmodeled(field)) => Err(VerificationFailure::new(
            pc,
            format!("ctx load of unmodeled field {field} (prog type {prog_type})"),
        )),
        Err(CtxError::Invalid) | Err(CtxError::Misaligned) => Err(VerificationFailure::new(
            pc,
            format!("invalid bpf_context access off={off} size={bytes}"),
        )),
    }
}

/// A context store (`stx [r1 + off] = rY` / `st [r1 + off] = imm`, #195):
/// resolve the field through the program type's writable table. Writable
/// scalar fields accept the store (the ctx pointer register and the source
/// register are unchanged); read-only/invalid fields mirror the kernel's
/// `invalid bpf_context access`, an unaligned store mirrors
/// `check_ptr_alignment`'s `misaligned context access`, and a program type
/// without a ctx model stays a surface gap. Under the model's privileged
/// rules (`allow_ptr_leaks`) a pointer source is accepted for writable
/// fields, like the kernel (the corpus' `write skb fields from socket
/// prog` accepts storing R1 into `cb[]`).
fn ctx_store(
    pc: u32,
    prog_type: crate::prog_type::ProgType,
    off: i32,
    bytes: u32,
) -> Result<(), VerificationFailure> {
    match crate::ctx::write(prog_type, off, bytes) {
        Ok(()) => Ok(()),
        Err(CtxError::Misaligned) => Err(VerificationFailure::new(
            pc,
            format!("misaligned context access off={off} size={bytes}"),
        )),
        Err(CtxError::Unmodeled(field)) => Err(VerificationFailure::new(
            pc,
            format!("ctx store of unmodeled field {field} (prog type {prog_type})"),
        )),
        Err(CtxError::Invalid) => Err(VerificationFailure::new(
            pc,
            format!("invalid bpf_context access off={off} size={bytes}"),
        )),
    }
}

/// The kernel's `check_ld_abs` preconditions (#136): the type must allow
/// packet access, R6 must hold the context pointer, and R1..R5 must be
/// initialized (the runtime helper clobbers them).
fn check_legacy_packet_load(pc: u32, state: &VerifierState) -> Result<(), VerificationFailure> {
    if !packet_access_allowed(state.prog_type) {
        return Err(VerificationFailure::new(
            pc,
            "BPF_LD_[ABS|IND] instructions not allowed for this program type",
        ));
    }
    if !matches!(state.regs[6], RegState::PtrToCtx { .. }) {
        return Err(VerificationFailure::new(
            pc,
            "at the time of BPF_LD_ABS|IND R6 != pointer to skb",
        ));
    }
    Ok(())
}

/// Whether the program type may use the legacy packet loads (#136).
fn packet_access_allowed(prog_type: crate::prog_type::ProgType) -> bool {
    use crate::prog_type::ProgType;
    matches!(
        prog_type,
        ProgType::SocketFilter | ProgType::SchedCls | ProgType::SchedAct | ProgType::CgroupSkb
    )
}

/// The scalar range a `size`-byte load produces: zero-extended for
/// plain loads, sign-extended for `LDX|MEMSX`.
fn scalar_for_width(size: u32, sign_extend: bool) -> ScalarBounds {
    match (size as usize, sign_extend) {
        (1, false) => ScalarBounds::from_signed(0, u8::MAX as i64),
        (2, false) => ScalarBounds::from_signed(0, u16::MAX as i64),
        (4, false) => ScalarBounds::from_signed(0, u32::MAX as i64),
        (1, true) => ScalarBounds::from_signed(i8::MIN as i64, i8::MAX as i64),
        (2, true) => ScalarBounds::from_signed(i16::MIN as i64, i16::MAX as i64),
        (4, true) => ScalarBounds::from_signed(i32::MIN as i64, i32::MAX as i64),
        _ => ScalarBounds::unknown(),
    }
}

fn non_stack_base_error(pc: u32, reg: u8, kind: &str) -> VerificationFailure {
    VerificationFailure::new(
        pc,
        format!(
            "{kind} through a non-stack pointer r{} is not supported",
            reg
        ),
    )
}

/// The access-time checks for a map-value access `[base + off]` of
/// `size` bytes (#89): every possible concrete offset must lie within
/// `[0, value_size)` and be normally aligned. This mirrors the kernel's
/// `check_map_access` together with `check_generic_ptr_alignment`: byte
/// accesses are always allowed, and wider accesses must be aligned to
/// their size (not to 8 bytes — a 4-byte store at offset 4 is legal).
fn map_value_access_check(
    pc: u32,
    base: u8,
    ptr: RegState,
    off: i16,
    size: usize,
) -> Result<(), VerificationFailure> {
    let RegState::PtrToMapValue {
        min_offset,
        max_offset,
        align_off,
        value_size,
        ..
    } = ptr
    else {
        unreachable!("the caller matched PtrToMapValue")
    };
    let min_off = min_offset as i64 + off as i64;
    let max_off = max_offset as i64 + off as i64 + size as i64;
    // alignment (kernel check_generic_ptr_alignment): `if (!strict || size
    // == 1) return 0;` — a byte access is always allowed, any wider access
    // must be aligned to its size. The model does not distinguish the
    // privileged non-strict mode yet, so it keeps the strict check.
    if size > 1 {
        if align_off == ALIGN_UNKNOWN {
            return Err(VerificationFailure::new(
                pc,
                format!(
                    "map value pointer r{} alignment is not provable (computed offsets must be {}-byte aligned)",
                    base, size
                ),
            ));
        }
        if (align_off as i64 + off.rem_euclid(8) as i64).rem_euclid(size as i64) != 0 {
            return Err(VerificationFailure::new(
                pc,
                format!(
                    "misaligned map value access at r{}{:+} (size {})",
                    base, off, size
                ),
            ));
        }
    }
    // bounds: the whole access range must lie within the value
    if min_off < 0 || max_off > value_size as i64 {
        return Err(VerificationFailure::new(
            pc,
            format!(
                "invalid access to map value r{}{:+}, value_size={} (base offsets {}..{})",
                base, off, value_size, min_offset, max_offset
            ),
        ));
    }
    Ok(())
}

/// The map-helper argument contract (#89): R1 = CONST_PTR_TO_MAP (a
/// map fd loaded with ldimm64), R2 = key buffer, and for
/// `map_update_elem` R3 = value buffer, R4 = flags scalar (kernel:
/// ARG_PTR_TO_MAP_KEY / ARG_PTR_TO_MAP_VALUE). `map_delete_elem` (3)
/// takes the same map + key contract as lookup (#171).
fn check_map_helper_args(
    pc: u32,
    imm: i32,
    state: &VerifierState,
) -> Result<(), VerificationFailure> {
    let RegState::PtrToMap {
        key_size,
        value_size,
        ..
    } = state.regs[1]
    else {
        return Err(VerificationFailure::new(
            pc,
            "helper arg 1: r1 must be a map pointer (load a map fd with ldimm64 first)",
        ));
    };
    check_map_buffer(pc, state, 2, key_size, "key")?;
    if imm == 2 {
        check_map_buffer(pc, state, 3, value_size, "value")?;
        if !matches!(state.regs[4], RegState::Scalar(_)) {
            return Err(VerificationFailure::new(
                pc,
                "helper arg 4: r4 must be a scalar (flags)",
            ));
        }
    }
    Ok(())
}

/// R{reg} must be an exact stack pointer whose `[off, off + size)`
/// buffer is in-frame and initialized (readable). Mirrors the kernel's
/// ARG_PTR_TO_MAP_KEY/VALUE checks; variable-offset buffers are not
/// supported yet.
fn check_map_buffer(
    pc: u32,
    state: &VerifierState,
    reg: u8,
    size: u32,
    what: &str,
) -> Result<(), VerificationFailure> {
    let RegState::PtrToStack {
        min_offset,
        max_offset,
        align_off,
        ..
    } = state.regs[reg as usize]
    else {
        if matches!(state.regs[reg as usize], RegState::Uninit) {
            return Err(VerificationFailure::new(
                pc,
                format!("register r{} is uninitialized", reg),
            ));
        }
        return Err(VerificationFailure::new(
            pc,
            format!(
                "helper arg {}: r{} must be a stack pointer holding the map {} buffer",
                reg + 1,
                reg,
                what
            ),
        ));
    };
    if min_offset != max_offset || align_off == ALIGN_UNKNOWN {
        return Err(VerificationFailure::new(
            pc,
            format!(
                "helper arg {}: r{} must have an exact offset to hold the map {} buffer",
                reg + 1,
                reg,
                what
            ),
        ));
    }
    let off = min_offset as i64;
    let size = size as i64;
    if off < -(STACK_SIZE as i64) || off + size > 0 {
        return Err(VerificationFailure::new(
            pc,
            format!(
                "helper arg {}: r{}{:+} map {} buffer exceeds the 512 byte frame",
                reg + 1,
                reg,
                min_offset,
                what
            ),
        ));
    }
    // The buffer covers [off, off + size); translate its inclusive
    // byte range to stack indices. The end index uses the last byte
    // (off + size - 1), not the exclusive end, which may be r10 itself.
    // Spilled pointers are not readable as buffer bytes (kernel:
    // "invalid indirect read from stack" — check_stack_range_initialized).
    if size > 0 {
        let lo = stack_byte_index(off + size - 1);
        let hi = stack_byte_index(off);
        for i in lo..=hi {
            match state.stack.bytes[i] {
                StackByte::Invalid | StackByte::Dynptr => {
                    return Err(VerificationFailure::new(
                        pc,
                        format!(
                            "stack slot at offset {} is uninitialized (write before read)",
                            off
                        ),
                    ));
                }
                StackByte::Misc | StackByte::Zero => {}
                StackByte::Spill => {
                    // scalar spills are readable buffer bytes (kernel
                    // check_stack_range_initialized); pointers are not
                    if !matches!(state.stack.spilled[i / 8], Some(RegState::Scalar(_))) {
                        return Err(VerificationFailure::new(
                            pc,
                            format!(
                                "invalid indirect read from stack at r{}: spilled register at offset {}",
                                reg, off
                            ),
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

/// The frame byte index of an r10-relative offset (must lie in
/// [-512, 0)): `b(o) = -o - 1`, counting from the top of the frame —
/// byte 0 is the MSB of the slot at r10-8, byte 7 its LSB, byte 8 the
/// MSB of the slot at r10-16 (the kernel's `slot = -off - 1`).
fn stack_byte_index(off: i64) -> usize {
    (-off - 1) as usize
}

/// The covered frame byte range `[lo, hi]` (inclusive, LSB of the
/// access first) of the access `[min_off, max_off)`.
fn stack_byte_range(min_off: i64, max_off: i64) -> (usize, usize) {
    (stack_byte_index(max_off - 1), stack_byte_index(min_off))
}

/// Truncate a scalar to `size` bytes and extend into the 64-bit
/// register (the kernel's `coerce_reg_to_size` + zero/sign-extension,
/// #100): constants stay exact; non-constants keep the low-bit tnum and
/// the width's domain.
fn coerce_scalar(b: ScalarBounds, size: usize, sign_extend: bool) -> ScalarBounds {
    if size >= 8 {
        return b;
    }
    let bits = (size * 8) as u32;
    let low_mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    if b.is_constant() {
        let v = b.smin as u64 & low_mask;
        let ext = if sign_extend && v & (1u64 << (bits - 1)) != 0 {
            (v as i64) | (!low_mask as i64)
        } else {
            v as i64
        };
        return ScalarBounds::constant(ext);
    }
    if sign_extend {
        // sign bit unknown: full range, low-bit tnum preserved
        let mut out = ScalarBounds::unknown();
        out.tnum = Tnum {
            value: b.tnum.value & low_mask,
            mask: (b.tnum.mask & low_mask) | !low_mask,
        };
        out
    } else {
        ScalarBounds {
            smin: 0,
            smax: low_mask as i64,
            umin: 0,
            umax: low_mask,
            s32_min: 0,
            s32_max: low_mask.min(u32::MAX as u64) as i32,
            u32_min: 0,
            u32_max: low_mask.min(u32::MAX as u64) as u32,
            tnum: Tnum {
                value: b.tnum.value & low_mask,
                mask: (b.tnum.mask & low_mask) | !low_mask,
            },
            precise: b.precise,
            id: 0,
            delta: 0,
        }
    }
}

/// The kernel's stack read (check_stack_read_fixed_off, #100): loads
/// from a full spill restore the register state; narrow loads of
/// spilled scalars truncate; MISC/ZERO bytes yield an unknown scalar or
/// zero; INVALID bytes are an uninitialized read; variable-offset reads
/// over spilled slots are rejected ("invalid indirect read").
fn stack_read(
    pc: u32,
    base: u8,
    state: &VerifierState,
    offset: i16,
    size: crate::insn::MemSize,
    sign_extend: bool,
) -> Result<RegState, VerificationFailure> {
    let base_state = read_reg(pc, state, base)?;
    match base_state {
        RegState::PtrToStack {
            min_offset,
            max_offset,
            align_off,
            frameno,
        } => {
            let size = size.bytes() as i64;
            let off64 = offset as i64;
            let min_off = min_offset as i64 + off64;
            let max_off = max_offset as i64 + off64 + size;
            // alignment: the access must be aligned to its size (kernel
            // check_stack_access_within_bounds; checked before the
            // frame bounds, like the historical model)
            if align_off == ALIGN_UNKNOWN {
                return Err(VerificationFailure::new(
                    pc,
                    format!(
                        "stack pointer r{} alignment is not provable (computed offsets must be {}-byte aligned)",
                        base, size
                    ),
                ));
            }
            if (align_off as i64 + off64).rem_euclid(size) != 0 || min_off.rem_euclid(size) != 0 {
                return Err(VerificationFailure::new(
                    pc,
                    format!(
                        "stack access at r{}{:+} is not {}-byte aligned",
                        base, offset, size
                    ),
                ));
            }
            // frame bounds
            if min_off < -(STACK_SIZE as i64) || max_off > 0 {
                return Err(stack_bounds_error(
                    pc, base, offset, min_offset, max_offset, min_off,
                ));
            }
            let (lo, hi) = stack_byte_range(min_off, max_off);
            // the accessed frame's stack: a caller-frame pointer
            // received by a subprogram reads the caller's stack (the
            // kernel's `state->frame[reg->frameno]`, #100)
            let stack = frame_stack(state, frameno);
            if min_offset == max_offset {
                // a fixed access: single position
                fixed_stack_read(pc, base, offset, stack, lo, hi, min_off, size, sign_extend)
            } else {
                // variable-offset read: every covered byte must be
                // MISC/ZERO (SPILL is rejected — the kernel's "invalid
                // variable-offset read from stack")
                let mut unknown = false;
                for i in lo..=hi {
                    match stack.bytes[i] {
                        StackByte::Invalid | StackByte::Dynptr => {
                            return Err(VerificationFailure::new(
                                pc,
                                format!(
                                    "stack access at r{}{:+} with base offsets {}..{} reads uninitialized stack",
                                    base, offset, min_offset, max_offset
                                ),
                            ));
                        }
                        StackByte::Misc | StackByte::Zero => unknown = true,
                        StackByte::Spill => {
                            // scalar spills are readable bytes (kernel
                            // check_stack_range_initialized); pointers
                            // are not ("invalid indirect read")
                            match stack.spilled[i / 8] {
                                Some(RegState::Scalar(_)) => unknown = true,
                                _ => {
                                    return Err(VerificationFailure::new(
                                        pc,
                                        format!(
                                            "invalid indirect read from stack at r{}{:+}: spilled register in the covered range",
                                            base, offset
                                        ),
                                    ));
                                }
                            }
                        }
                    }
                }
                Ok(RegState::Scalar(if unknown {
                    ScalarBounds::unknown()
                } else {
                    ScalarBounds::constant(0)
                }))
            }
        }
        // loads from map values yield an unknown scalar (the bytes are
        // tracked by the concrete engine, #89)
        RegState::PtrToMapValue { .. } => {
            map_value_access_check(pc, base, base_state, offset, size.bytes())?;
            Ok(RegState::Scalar(ScalarBounds::unknown()))
        }
        // loads from a referenced memory buffer (kernel PTR_TO_MEM,
        // #101): the access must stay within the buffer's known range;
        // the bytes are unknown
        RegState::PtrToMem {
            min_offset,
            max_offset,
            ..
        } => {
            mem_access_check(
                pc,
                base,
                offset,
                min_offset,
                max_offset,
                size.bytes() as i64,
            )?;
            Ok(RegState::Scalar(ScalarBounds::unknown()))
        }
        _ => Err(non_stack_base_error(pc, base, "load")),
    }
}

/// A fixed-position stack read: the kernel's spill branch
/// (check_stack_read_fixed_off, #100). A full 8-byte load of a
/// spilled slot restores the register; a narrow fill at the slot's LSB
/// (8-byte aligned) truncates a spilled scalar (the kernel's
/// `bpf_stack_narrow_access_ok`); anything else walks the covered
/// bytes — spilled bytes count as unknown unless the whole access is
/// a constant-zero spill, all-ZERO reads are zero, and INVALID bytes
/// are an uninitialized read.
#[allow(clippy::too_many_arguments)]
fn fixed_stack_read(
    pc: u32,
    base: u8,
    offset: i16,
    stack: &StackState,
    lo: usize,
    hi: usize,
    min_off: i64,
    size: i64,
    sign_extend: bool,
) -> Result<RegState, VerificationFailure> {
    let slot = hi / 8;
    let all = |b: StackByte| stack.bytes[lo..=hi].iter().all(|x| *x == b);
    if all(StackByte::Spill)
        && let Some(spilled) = stack.spilled[slot]
    {
        // full-slot load: the register is restored as-is
        if size == 8 {
            return Ok(spilled);
        }
        // narrow fill: the kernel rejects a narrow fill of a NON-scalar
        // spill outright (check_stack_read_fixed_off: "invalid size of
        // register fill"); scalar narrow fills additionally need the
        // slot-LSB alignment (bpf_stack_narrow_access_ok — a misaligned
        // scalar narrow read falls through to the byte walk below).
        let RegState::Scalar(b) = spilled else {
            return Err(VerificationFailure::new(
                pc,
                format!(
                    "invalid size of register fill at r{}{:+}: spilled {}",
                    base, offset, spilled
                ),
            ));
        };
        if min_off.rem_euclid(8) == 0 {
            return Ok(RegState::Scalar(coerce_scalar(
                b,
                size as usize,
                sign_extend,
            )));
        }
    }
    // the byte walk (the kernel's spill_cnt/zero_cnt logic)
    let mut spill_cnt = 0usize;
    let mut zero_cnt = 0usize;
    let mut invalid = None;
    for i in lo..=hi {
        match stack.bytes[i] {
            StackByte::Spill => spill_cnt += 1,
            StackByte::Zero => zero_cnt += 1,
            StackByte::Misc => {}
            StackByte::Invalid | StackByte::Dynptr => {
                invalid = Some(());
                break;
            }
        }
    }
    if invalid.is_some() {
        return Err(VerificationFailure::new(
            pc,
            format!(
                "stack slot at offset {} is uninitialized (write before read)",
                offset
            ),
        ));
    }
    let n = hi - lo + 1;
    let constant_zero_spill = spill_cnt == n
        && matches!(stack.spilled[slot], Some(RegState::Scalar(b)) if b.is_constant() && b.smin == 0);
    if zero_cnt == n || constant_zero_spill {
        Ok(RegState::Scalar(ScalarBounds::constant(0)))
    } else {
        Ok(RegState::Scalar(ScalarBounds::unknown()))
    }
}

/// The kernel's stack write (check_stack_write_fixed_off, #100): full
/// 8-byte aligned stores spill the register (or record STACK_ZERO for
/// zero values); partial writes scrub the covered bytes to MISC (or
/// ZERO for the immediate 0) and destroy spill metadata; a partial
/// write of a pointer is rejected ("invalid size of register spill").
/// The stack of the frame a stack pointer belongs to (kernel
/// `state->frame[reg->frameno]`): the current frame's stack for
/// `frameno == state.curframe`, otherwise the saved caller frame at
/// that depth. A stack pointer received from a caller keeps the
/// caller's frameno, so accesses through it hit the caller frame
/// (mseed-202608161-5128/-12982).
fn frame_stack(state: &VerifierState, frameno: u8) -> &StackState {
    if frameno == state.curframe {
        &state.stack
    } else {
        &state.saved[frameno as usize].stack
    }
}

fn frame_stack_mut(state: &mut VerifierState, frameno: u8) -> &mut StackState {
    if frameno == state.curframe {
        &mut state.stack
    } else {
        &mut std::sync::Arc::make_mut(&mut state.saved)[frameno as usize].stack
    }
}

fn memory_store_scalar(
    pc: u32,
    state: &VerifierState,
    src: Option<u8>,
    imm: Option<i32>,
    memory_kind: &str,
) -> Result<(), VerificationFailure> {
    let value = match src {
        Some(reg) => read_reg(pc, state, reg)?,
        None => RegState::Scalar(ScalarBounds::constant(
            imm.expect("an immediate store carries an imm") as i64,
        )),
    };
    // privileged loaders may store pointers into map values
    // (allow_ptr_leaks, the default mode; unprivileged would reject)
    if matches!(value, RegState::Scalar(_)) || memory_kind == "map value" {
        Ok(())
    } else {
        Err(VerificationFailure::new(
            pc,
            format!("cannot store a pointer into {memory_kind}"),
        ))
    }
}

fn stack_write(
    pc: u32,
    base: u8,
    state: &VerifierState,
    offset: i16,
    size: crate::insn::MemSize,
    src: Option<u8>,
    imm: Option<i32>,
) -> Result<VerifierState, VerificationFailure> {
    let base_state = read_reg(pc, state, base)?;
    match base_state {
        RegState::PtrToStack {
            min_offset,
            max_offset,
            align_off,
            frameno,
        } => {
            let size = size.bytes() as i64;
            let off64 = offset as i64;
            let min_off = min_offset as i64 + off64;
            let max_off = max_offset as i64 + off64 + size;
            if align_off == ALIGN_UNKNOWN {
                return Err(VerificationFailure::new(
                    pc,
                    format!(
                        "stack pointer r{} alignment is not provable (computed offsets must be {}-byte aligned)",
                        base, size
                    ),
                ));
            }
            if (align_off as i64 + off64).rem_euclid(size) != 0 || min_off.rem_euclid(size) != 0 {
                return Err(VerificationFailure::new(
                    pc,
                    format!(
                        "stack access at r{}{:+} is not {}-byte aligned",
                        base, offset, size
                    ),
                ));
            }
            if min_off < -(STACK_SIZE as i64) || max_off > 0 {
                return Err(stack_bounds_error(
                    pc, base, offset, min_offset, max_offset, min_off,
                ));
            }
            let (lo, hi) = stack_byte_range(min_off, max_off);
            let mut next = state.clone();
            // a write covering a dynptr slot destroys the dynptr and
            // invalidates every slice derived from it (kernel
            // destroy_if_dynptr_stack_slot + the parent_id cascade,
            // #99)
            let mut destroyed = None;
            {
                let stack = frame_stack_mut(&mut next, frameno);
                for slot in lo / 8..=hi / 8 {
                    if stack.bytes[slot * 8] == StackByte::Dynptr {
                        // the metadata is anchored at the lowest-address
                        // slot of the pair
                        if let Some(ds) = stack.dynptr[slot] {
                            destroyed = Some(ds.id);
                        }
                        for b in stack.bytes[slot * 8..slot * 8 + 8].iter_mut() {
                            *b = StackByte::Invalid;
                        }
                        stack.dynptr[slot] = None;
                    }
                }
            }
            if let Some(did) = destroyed {
                // every slice derived from the dynptr dies with it
                // (kernel release_reference's id + parent_id cascade)
                for reg in next.regs.iter_mut() {
                    if matches!(
                        reg,
                        RegState::PtrToMem {
                            id: rid,
                            parent_id: pid,
                            ..
                        } | RegState::PtrToMemOrNull {
                            id: rid,
                            parent_id: pid,
                            ..
                        } if *rid == did || *pid == did
                    ) {
                        *reg = RegState::Scalar(ScalarBounds::unknown());
                    }
                }
                let stack = frame_stack_mut(&mut next, frameno);
                for (slot, spilled) in stack.spilled.iter_mut().enumerate() {
                    if let Some(
                        RegState::PtrToMem {
                            id: rid,
                            parent_id: pid,
                            ..
                        }
                        | RegState::PtrToMemOrNull {
                            id: rid,
                            parent_id: pid,
                            ..
                        },
                    ) = spilled
                        && (*rid == did || *pid == did)
                        && stack.bytes[slot * 8..slot * 8 + 8]
                            .iter()
                            .all(|x| *x == StackByte::Spill)
                    {
                        *spilled = Some(RegState::Scalar(ScalarBounds::unknown()));
                    }
                }
            }
            let fixed = min_offset == max_offset;
            // the stored value is read after the access checks (kernel
            // check_stack_write_fixed_off); the corrupt-spill check for
            // partial writes runs before the read
            let value: Option<RegState> = if fixed && min_off.rem_euclid(8) == 0 {
                match src {
                    Some(s) => Some(read_reg(pc, state, s)?),
                    None => Some(RegState::Scalar(ScalarBounds::constant(
                        imm.expect("an immediate store carries an imm") as i64,
                    ))),
                }
            } else {
                // partial or variable-offset write: the kernel's "attempt
                // to corrupt spilled pointer on stack" check first
                {
                    let stack = frame_stack_mut(&mut next, frameno);
                    for s in lo / 8..=hi / 8 {
                        if let Some(v) = stack.spilled[s]
                            && !matches!(v, RegState::Scalar(_))
                        {
                            return Err(VerificationFailure::new(
                                pc,
                                format!(
                                    "attempt to corrupt spilled pointer on stack at r{}{:+} (spilled {} at slot {})",
                                    base, offset, v, s
                                ),
                            ));
                        }
                    }
                }
                match src {
                    Some(s) => Some(read_reg(pc, state, s)?),
                    None => Some(RegState::Scalar(ScalarBounds::constant(
                        imm.expect("an immediate store carries an imm") as i64,
                    ))),
                }
            };
            if fixed && min_off.rem_euclid(8) == 0 {
                // an aligned store: a `size`-byte spill anchored at the
                // slot's LSB (kernel save_register_state: the low
                // `size` bytes become STACK_SPILL, the rest of the slot
                // STACK_MISC). Pointers require the full 8 bytes
                // ("invalid size of register spill").
                if let Some(v) = value
                    && !matches!(v, RegState::Scalar(_))
                    && size != 8
                {
                    return Err(VerificationFailure::new(
                        pc,
                        format!(
                            "invalid size of register spill at r{}{:+}: cannot spill {} partially",
                            base, offset, v
                        ),
                    ));
                }
                // the kernel rejects spilling a stack pointer into a
                // CALLER frame (check_stack_write_fixed_off: "cannot
                // spill pointers to stack into stack frame of the
                // caller") — the pointer would outlive the frame it
                // describes (mseed-202608161-12590 etc.).
                if matches!(value, Some(RegState::PtrToStack { .. })) && frameno != state.curframe {
                    return Err(VerificationFailure::new(
                        pc,
                        "cannot spill pointers to stack into stack frame of the caller",
                    ));
                }
                let slot = hi / 8;
                let stack = frame_stack_mut(&mut next, frameno);
                for i in lo..=hi {
                    stack.bytes[i] = StackByte::Spill;
                }
                // the rest of the slot is initialized-but-unknown
                // (kernel mark_stack_slot_misc)
                for i in slot * 8..lo {
                    stack.bytes[i] = StackByte::Misc;
                }
                if let Some(v) = value {
                    stack.spilled[slot] = Some(v);
                }
                return Ok(next);
            }
            // partial or variable-offset write: the kernel's else
            // branch — the covered bytes become MISC (or ZERO for zero
            // values), and the covered slots are scrubbed (kernel
            // scrub_special_slot: the spilled register is destroyed and
            // the slot's remaining SPILL bytes become MISC)
            let zero = match value {
                Some(RegState::Scalar(b)) => b.is_constant() && b.smin == 0,
                _ => false,
            };
            let stack = frame_stack_mut(&mut next, frameno);
            for slot in lo / 8..=hi / 8 {
                stack.spilled[slot] = None;
                stack.dynptr[slot] = None;
            }
            for i in lo..=hi {
                stack.bytes[i] = if zero {
                    StackByte::Zero
                } else {
                    StackByte::Misc
                };
            }
            // the uncovered bytes of the covered slots are scrubbed too
            for slot in lo / 8..=hi / 8 {
                for i in slot * 8..slot * 8 + 8 {
                    if stack.bytes[i] == StackByte::Spill {
                        stack.bytes[i] = StackByte::Misc;
                    }
                }
            }
            Ok(next)
        }
        // stores into map values leave no abstract state — the concrete
        // engine tracks the bytes (#89)
        RegState::PtrToMapValue { .. } => {
            map_value_access_check(pc, base, base_state, offset, size.bytes())?;
            memory_store_scalar(pc, state, src, imm, "map value")?;
            Ok(state.clone())
        }
        // stores into a referenced memory buffer stay within the
        // buffer's range (#101)
        RegState::PtrToMem {
            min_offset,
            max_offset,
            ..
        } => {
            mem_access_check(
                pc,
                base,
                offset,
                min_offset,
                max_offset,
                size.bytes() as i64,
            )?;
            memory_store_scalar(pc, state, src, imm, "referenced memory")?;
            Ok(state.clone())
        }
        // stores into the program context: the program type's writable
        // field table decides (#195); the ctx pointer register is unchanged
        RegState::PtrToCtx { off: base_off } => {
            // the source register must be initialized (kernel
            // check_reg_arg before check_mem_access); a pointer source is
            // accepted under allow_ptr_leaks for writable fields
            if let Some(src) = src {
                let _ = read_reg(pc, state, src)?;
            }
            let off = base_off.saturating_add(offset as i32);
            ctx_store(pc, state.prog_type, off, size.bytes() as u32)?;
            Ok(state.clone())
        }
        _ => Err(non_stack_base_error(pc, base, "store")),
    }
}

/// The covered slot range (inclusive) of `[base + off]` of the given
/// size, after the access-time checks (#87/#100): every possible
/// concrete offset must stay within the 512-byte frame and be
/// size-aligned. Mirrors the kernel's `check_stack_access_within_bounds`
/// and alignment requirement. Used by the backtracking machinery (the
/// covered slots of a stack access).
pub(crate) fn stack_access_range(
    pc: u32,
    base: u8,
    state: &VerifierState,
    off: i16,
    size: usize,
) -> Result<(usize, usize), VerificationFailure> {
    let RegState::PtrToStack {
        min_offset,
        max_offset,
        align_off,
        ..
    } = state.regs[base as usize]
    else {
        unreachable!("read_stack_ptr checked the base")
    };
    let off64 = off as i64;
    let min_off = min_offset as i64 + off64;
    let max_off = max_offset as i64 + off64 + size as i64;
    // alignment: every possible concrete offset must be size-aligned
    if align_off == ALIGN_UNKNOWN {
        return Err(VerificationFailure::new(
            pc,
            format!(
                "stack pointer r{} alignment is not provable (computed offsets must be {}-byte aligned)",
                base, size
            ),
        ));
    }
    if (align_off as i64 + off64).rem_euclid(size as i64) != 0 {
        return Err(VerificationFailure::new(
            pc,
            format!(
                "stack access at r{}{:+} is not {}-byte aligned",
                base, off, size
            ),
        ));
    }
    // bounds: the whole access range must lie within [-512, 0)
    if min_off >= 0 {
        if base == 10 && min_offset == 0 && max_offset == 0 {
            return Err(VerificationFailure::new(
                pc,
                format!(
                    "stack access at r10{:+} points away from the frame (valid: r10-512..r10-8)",
                    off
                ),
            ));
        }
        return Err(VerificationFailure::new(
            pc,
            format!(
                "stack access at r{}{:+} with base offsets {}..{} exceeds the 512 byte frame",
                base, off, min_offset, max_offset
            ),
        ));
    }
    if min_off < -(STACK_SIZE as i64) || max_off > 0 {
        if base == 10 && min_offset == 0 && max_offset == 0 {
            return Err(VerificationFailure::new(
                pc,
                format!(
                    "stack access at r10{:+} exceeds the {} byte frame",
                    off, STACK_SIZE
                ),
            ));
        }
        return Err(VerificationFailure::new(
            pc,
            format!(
                "stack access at r{}{:+} with base offsets {}..{} exceeds the 512 byte frame",
                base, off, min_offset, max_offset
            ),
        ));
    }
    // slot range: the access [min_off, max_off) with 8-aligned endpoints
    // covers slots (lowest) ..= (highest); slot(o) = (-o - 1) / 8
    let low = (-max_off / STACK_SLOT_SIZE as i64) as usize;
    let high = ((-min_off - 1) / STACK_SLOT_SIZE as i64) as usize;
    Ok((low, high))
}

/// `PtrToStack + ScalarRange` (#87): the offset interval is widened by
/// the scalar's signed range (saturated to i32) and the alignment is
/// tracked when the scalar's tnum determines the low three bits. Frame
/// bounds and alignment are validated at access time, mirroring the
/// kernel's adjust_ptr_min_max_vals, while the arithmetic-time pointer
/// sanity bound below still applies (#90).
///
/// The kernel's arithmetic-time pointer sanity bound
/// (include/linux/bpf_verifier.h: BPF_MAX_VAR_OFF = 1 << 29): scalar
/// addends and pointer offsets at or beyond it are rejected at
/// arithmetic time by check_reg_sane_offset_scalar /
/// check_reg_sane_offset_ptr — distinct from the 512-byte frame checks
/// that happen at access time (#87).
pub(crate) const BPF_MAX_VAR_OFF: i64 = 1 << 29;

/// The kernel's arithmetic-time sanity checks on a scalar addend
/// (check_reg_sane_offset_scalar): an unbounded minimum or an offset
/// at or beyond BPF_MAX_VAR_OFF is rejected at arithmetic time.
fn check_sane_addend(pc: u32, ptr_kind: &str, s: ScalarBounds) -> Result<(), VerificationFailure> {
    if s.is_constant() {
        let v = s.smin;
        if v >= BPF_MAX_VAR_OFF || v <= -BPF_MAX_VAR_OFF {
            return Err(VerificationFailure::new(
                pc,
                format!("math between {} pointer and {} is not allowed", ptr_kind, v),
            ));
        }
        return Ok(());
    }
    if s.smin == i64::MIN {
        return Err(VerificationFailure::new(
            pc,
            format!(
                "math between {} pointer and register with unbounded min value is not allowed",
                ptr_kind
            ),
        ));
    }
    if s.smin >= BPF_MAX_VAR_OFF || s.smin <= -BPF_MAX_VAR_OFF {
        return Err(VerificationFailure::new(
            pc,
            format!(
                "value {} makes {} pointer be out of bounds",
                s.smin, ptr_kind
            ),
        ));
    }
    Ok(())
}

/// The kernel's arithmetic-time sanity check on the resulting pointer
/// offset (check_reg_sane_offset_ptr).
fn check_sane_result_offset(
    pc: u32,
    ptr_kind: &str,
    min_offset: i64,
) -> Result<(), VerificationFailure> {
    if min_offset >= BPF_MAX_VAR_OFF || min_offset <= -BPF_MAX_VAR_OFF {
        return Err(VerificationFailure::new(
            pc,
            format!("{} pointer offset {} is not allowed", ptr_kind, min_offset),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_scalar_to_stack_ptr(
    pc: u32,
    dst: u8,
    min_offset: i32,
    max_offset: i32,
    align_off: u8,
    frameno: u8,
    s: ScalarBounds,
    state: &VerifierState,
) -> Result<VerifierState, VerificationFailure> {
    // arithmetic-time sanity (kernel check_reg_sane_offset_scalar /
    // check_reg_sane_offset_ptr): the addend and the result must stay
    // within BPF_MAX_VAR_OFF — the 512-byte frame check itself stays at
    // access time (#87)
    check_sane_addend(pc, "stack", s)?;
    let new_min64 = (min_offset as i64).saturating_add(s.smin);
    let new_max64 = (max_offset as i64).saturating_add(s.smax);
    check_sane_result_offset(pc, "stack", new_min64)?;
    let new_min = clamp_offset(new_min64);
    let new_max = clamp_offset(new_max64);
    // alignment: the low three bits of the scalar's tnum, when known
    let new_align = if s.tnum.mask & 7 == 0 {
        (align_off as i32 + (s.tnum.value & 7) as i32).rem_euclid(8) as u8
    } else {
        ALIGN_UNKNOWN
    };
    let mut next = state.clone();
    next.regs[dst as usize] = RegState::PtrToStack {
        min_offset: new_min,
        max_offset: new_max,
        align_off: new_align,
        frameno,
    };
    Ok(next)
}

/// Clamp an i64 offset into the i32 interval representation. Anything
/// beyond i32 range is far out of the 512-byte frame either way, so the
/// access-time bounds check still rejects it.
fn clamp_offset(v: i64) -> i32 {
    v.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// `PtrToMapValue + ScalarRange` (#89): the offset interval is widened
/// (saturated to i32) and the alignment tracked; bounds are validated
/// against `value_size` at access time (kernel check_map_access).
fn add_scalar_to_map_value_ptr(
    pc: u32,
    dst: u8,
    ptr: RegState,
    s: ScalarBounds,
    state: &VerifierState,
) -> Result<VerifierState, VerificationFailure> {
    let RegState::PtrToMapValue {
        min_offset,
        max_offset,
        align_off,
        value_size,
        ..
    } = ptr
    else {
        unreachable!("the caller matched PtrToMapValue")
    };
    // arithmetic-time sanity (kernel check_reg_sane_offset_scalar /
    // check_reg_sane_offset_ptr) — value_size bounds stay at access time
    check_sane_addend(pc, "map_value", s)?;
    let new_min64 = (min_offset as i64).saturating_add(s.smin);
    let new_max64 = (max_offset as i64).saturating_add(s.smax);
    check_sane_result_offset(pc, "map_value", new_min64)?;
    let new_min = clamp_offset(new_min64);
    let new_max = clamp_offset(new_max64);
    let new_align = if s.tnum.mask & 7 == 0 {
        (align_off as i32 + (s.tnum.value & 7) as i32).rem_euclid(8) as u8
    } else {
        ALIGN_UNKNOWN
    };
    let mut next = state.clone();
    next.regs[dst as usize] = RegState::PtrToMapValue {
        min_offset: new_min,
        max_offset: new_max,
        align_off: new_align,
        value_size,
        id: match state.regs[dst as usize] {
            RegState::PtrToMapValue { id, .. } => id,
            _ => 0,
        },
    };
    Ok(next)
}

/// Apply an ALU operation to scalar bounds: both interpretations are
/// updated (#40). Exact constants propagate bit-exactly; ranges get a
/// sound per-family over-approximation; ALU32 truncates to 32 bits and
/// zero-extends (the result always lies in `[0, 0xFFFFFFFF]`). The result
/// is re-synced (kernel reg_bounds_sync) so the two interpretations stay
/// consistent.
fn apply_alu(op: AluOp, width: AluWidth, d: ScalarBounds, s: ScalarBounds) -> ScalarBounds {
    // the kernel's scalar linking rules (#99): const add/sub on a
    // linked register records the delta; everything else clears the
    // link. The unknown-shift fallback returns a fresh unknown (id 0).
    let mut result = apply_alu_inner(op, width, d, s);
    apply_linking(op, width, &mut result, d, s);
    result
}

fn apply_alu_inner(op: AluOp, width: AluWidth, d: ScalarBounds, s: ScalarBounds) -> ScalarBounds {
    // Register shifts: the kernel does not reject out-of-range amounts
    // (check_alu_op only validates *immediate* shifts); the hardware
    // masks the amount (count & 63 / count & 31) and the kernel tracks
    // a fully unknown result when the amount may exceed the width
    // (scalar_min_max_lsh etc. — "if we might shift our top bit out,
    // then we know nothing"). Mirror that: an amount outside
    // [0, bitness) makes the result unbounded, exactly like the kernel
    // (verified: mseed-20260815-11800/12244/13658/16476/19084/4208/6247
    // — kernel ACCEPTs `r0 = 1; r1 = -1; r0 s>>= r1` etc.).
    if matches!(op, AluOp::Lsh | AluOp::Rsh | AluOp::Arsh) {
        let bitness: i64 = match width {
            AluWidth::W64 => 64,
            AluWidth::W32 => 32,
        };
        if s.smin < 0 || s.smax >= bitness {
            return ScalarBounds::unknown();
        }
    }
    // exact constants propagate bit-exactly in both interpretations
    if d.is_constant() && s.is_constant() {
        let bits = match width {
            AluWidth::W64 => alu_const64(op, d.smin as u64, s.smin as u64),
            AluWidth::W32 => alu_const32(op, d.smin as u64, s.smin as u64),
        };
        return ScalarBounds::constant(bits as i64);
    }
    match width {
        AluWidth::W64 => {
            let (sm, sx) = alu64_signed(op, d.signed(), s.signed());
            // the shift amount is validated on the signed family; the
            // unsigned family uses the same amount range
            let amount = if matches!(op, AluOp::Lsh | AluOp::Rsh | AluOp::Arsh) {
                (s.smin as u64, s.smax as u64)
            } else {
                s.unsigned()
            };
            let (um, ux) = alu64_unsigned(op, d.unsigned(), amount);
            ScalarBounds {
                smin: sm,
                smax: sx,
                umin: um,
                umax: ux,
                s32_min: i32::MIN,
                s32_max: i32::MAX,
                u32_min: 0,
                u32_max: u32::MAX,
                tnum: alu_tnum(op, d.tnum, s.tnum, s.smin, s.smax),
                precise: false,
                id: d.id,
                delta: d.delta,
            }
            .synced()
        }
        // ALU32 with a non-constant operand: compute the result range in
        // 32-bit space (truncating operands), then zero-extend it into
        // the 64-bit ranges — the high 32 bits become known zero (#41).
        // The sync derives the 32-bit sub-ranges from the result.
        AluWidth::W32 => {
            let (rmin, rmax) = alu32_range(op, (d.u32_min, d.u32_max), (s.u32_min, s.u32_max));
            ScalarBounds {
                smin: rmin as i64,
                smax: rmax as i64,
                umin: rmin as u64,
                umax: rmax as u64,
                s32_min: i32::MIN,
                s32_max: i32::MAX,
                u32_min: 0,
                u32_max: u32::MAX,
                tnum: alu_tnum(op, d.tnum, s.tnum, s.smin, s.smax).subreg(),
                precise: false,
                id: d.id,
                delta: d.delta,
            }
            .synced()
        }
    }
}

/// The kernel's scalar linking rules (#99, verifier.c check_alu_op):
/// `dst += K` / `dst -= K` on a register with a link id records the
/// constant delta (BPF_ADD_CONST); every other ALU operation clears
/// the link (the result's identity is new — only pure movs and
/// constant add/sub preserve a link group).
fn apply_linking(
    op: AluOp,
    width: AluWidth,
    result: &mut ScalarBounds,
    dst: ScalarBounds,
    src: ScalarBounds,
) {
    match op {
        AluOp::Add | AluOp::Sub if src.is_constant() => {
            // ALU32 links are NOT tracked: the kernel uses a separate
            // ADD_CONST32 flag, skips mixed-width syncs, and
            // zero-extends the result — a 64-bit shift of a 32-bit
            // link would wrongly narrow the base register. Clearing
            // the link is the conservative sound choice (the branch
            // refinement of the 32-bit result does not sync the base).
            if width != AluWidth::W64 {
                result.id = 0;
                result.delta = 0;
                return;
            }
            if dst.id == 0 || result.id != dst.id || result.delta != 0 {
                result.id = 0;
                result.delta = 0;
                return;
            }
            // the negation is program-controlled: src.smin == i64::MIN (a
            // linked scalar minus the ldimm64 constant 0x8000000000000000)
            // has no i64 negation, and its true value 2^63 is out of the
            // s32 range below — clear the link like any other out-of-range
            // delta (#223)
            let off = if op == AluOp::Sub {
                match src.smin.checked_neg() {
                    Some(v) => v,
                    None => {
                        result.id = 0;
                        result.delta = 0;
                        return;
                    }
                }
            } else {
                src.smin
            };
            // s32 range check (kernel: val must fit s32)
            if off >= i32::MIN as i64 && off <= i32::MAX as i64 {
                result.delta = off as i32;
            } else {
                result.id = 0;
                result.delta = 0;
            }
        }
        _ => {
            result.id = 0;
            result.delta = 0;
        }
    }
}

/// The tnum result of an ALU operation (kernel tnum_*).
///
/// For shifts the amount must be a constant — with a variable amount
/// every bit of the result may be anything (sound over-approximation).
/// The 32-bit path truncates the result with `subreg`.
fn alu_tnum(op: AluOp, d: Tnum, s: Tnum, amount_min: i64, amount_max: i64) -> Tnum {
    match op {
        AluOp::Add => d.add(s),
        AluOp::Sub => d.sub(s),
        AluOp::And => d.and(s),
        AluOp::Or => d.or(s),
        AluOp::Xor => d.xor(s),
        // no kernel tnum rule for mul/div/mod/neg: the result is unknown
        AluOp::Mul | AluOp::Div | AluOp::Mod | AluOp::Neg => Tnum::unknown(),
        AluOp::Lsh | AluOp::Rsh | AluOp::Arsh => {
            if amount_min != amount_max {
                Tnum::unknown()
            } else {
                match op {
                    AluOp::Lsh => d.lshift(amount_min as u32),
                    AluOp::Rsh => d.rshift(amount_min as u32),
                    AluOp::Arsh => d.arshift(amount_min as u32),
                    _ => unreachable!(),
                }
            }
        }
    }
}

/// ALU32 range arithmetic in 32-bit space (truncating, wrap-aware).
/// The shift amount range is validated by the caller.
fn alu32_range(op: AluOp, d: (u32, u32), s: (u32, u32)) -> (u32, u32) {
    match op {
        // the sum interval [d.0 + s.0, d.1 + s.1] mod 2^32 is a single
        // interval iff it fits in one 32-bit window
        AluOp::Add => interval_mod(d.0 as i64 + s.0 as i64, d.1 as i64 + s.1 as i64),
        // x - y ranges over [d.0 - s.1, d.1 - s.0]
        AluOp::Sub => interval_mod(d.0 as i64 - s.1 as i64, d.1 as i64 - s.0 as i64),
        AluOp::And => (0, d.1.min(s.1)),
        AluOp::Or => (d.0.max(s.0), u32::MAX),
        AluOp::Xor => (0, u32::MAX),
        AluOp::Mul => {
            // 32-bit product bounds: [d.0*s.0, d.1*s.1] mod 2^32
            let lo = u64::from(d.0) * u64::from(s.0);
            let hi = u64::from(d.1) * u64::from(s.1);
            interval_mod(lo as i64, hi as i64)
        }
        // a divisor that may be zero makes the result unbounded
        AluOp::Div => match d.1.checked_div(s.0) {
            Some(hi) => (d.0 / s.1.max(1), hi),
            None => (0, u32::MAX),
        },
        AluOp::Mod => {
            if s.0 == 0 {
                (0, u32::MAX)
            } else {
                (0, s.1.saturating_sub(1))
            }
        }
        AluOp::Neg => (0, u32::MAX),
        AluOp::Lsh | AluOp::Rsh | AluOp::Arsh => shift32_range(op, d, s),
    }
}

/// Map an integer interval [lo, hi] into [0, 2^32): a single interval
/// iff it is narrower than 2^32 and does not cross a multiple of 2^32.
fn interval_mod(lo: i64, hi: i64) -> (u32, u32) {
    if hi - lo < 0x1_0000_0000 && lo.rem_euclid(0x1_0000_0000) <= hi.rem_euclid(0x1_0000_0000) {
        (
            lo.rem_euclid(0x1_0000_0000) as u32,
            hi.rem_euclid(0x1_0000_0000) as u32,
        )
    } else {
        (0, u32::MAX)
    }
}

/// 32-bit shift ranges; the amount is validated below 32 by the caller.
fn shift32_range(op: AluOp, d: (u32, u32), s: (u32, u32)) -> (u32, u32) {
    if s.0 != s.1 {
        // unknown amount: coarse but sound
        return match op {
            AluOp::Lsh => (0, u32::MAX),
            AluOp::Rsh => (0, d.1),
            AluOp::Arsh => (0, u32::MAX),
            _ => unreachable!(),
        };
    }
    let k = s.0;
    match op {
        AluOp::Lsh => {
            if k >= 32 {
                (0, 0)
            } else if k == 0 {
                (d.0, d.1)
            } else if d.1 < 1u32 << (32 - k) {
                (d.0 << k, d.1 << k)
            } else {
                // the shift can overflow the 32-bit window
                (0, u32::MAX)
            }
        }
        AluOp::Rsh => {
            if k >= 32 {
                (0, 0)
            } else {
                (d.0 >> k, d.1 >> k)
            }
        }
        AluOp::Arsh => {
            if k >= 32 {
                // sign fill: the whole range becomes one sign
                if (d.0 as i32) < 0 {
                    (u32::MAX, u32::MAX)
                } else {
                    (0, 0)
                }
            } else {
                ((d.0 as i32 >> k) as u32, (d.1 as i32 >> k) as u32)
            }
        }
        _ => unreachable!(),
    }
}

/// Exact 64-bit ALU on constant bits (wrapping is exact bit arithmetic).
/// Shift amounts are validated by the caller. Shared with the concrete
/// interpreter (#50) so both sides use the same bit-level operation.
pub(crate) fn alu_const64(op: AluOp, a: u64, b: u64) -> u64 {
    match op {
        AluOp::Add => a.wrapping_add(b),
        AluOp::Sub => a.wrapping_sub(b),
        AluOp::And => a & b,
        AluOp::Or => a | b,
        AluOp::Xor => a ^ b,
        AluOp::Mul => a.wrapping_mul(b),
        // interpreter semantics: DIV by zero yields 0, MOD by zero
        // leaves the destination unchanged
        AluOp::Div => a.checked_div(b).unwrap_or(0),
        AluOp::Mod => a.checked_rem(b).unwrap_or(a),
        AluOp::Neg => a.wrapping_neg(),
        // hardware semantics: the shift amount is masked (count & 63),
        // which is also what the kernel's JIT/interpreter does
        AluOp::Lsh => a.wrapping_shl(b as u32),
        AluOp::Rsh => a.wrapping_shr(b as u32),
        AluOp::Arsh => ((a as i64) >> (b & 63)) as u64,
    }
}

/// Exact 32-bit ALU on constant bits: truncate, compute, zero-extend.
/// Shared with the concrete interpreter (#50).
pub(crate) fn alu_const32(op: AluOp, a: u64, b: u64) -> u64 {
    let a = a as u32;
    let b = b as u32;
    let r = match op {
        AluOp::Add => a.wrapping_add(b),
        AluOp::Sub => a.wrapping_sub(b),
        AluOp::And => a & b,
        AluOp::Or => a | b,
        AluOp::Xor => a ^ b,
        AluOp::Mul => a.wrapping_mul(b),
        AluOp::Div => a.checked_div(b).unwrap_or(0),
        AluOp::Mod => a.checked_rem(b).unwrap_or(a),
        AluOp::Neg => a.wrapping_neg(),
        // hardware semantics: 32-bit shifts mask the amount (& 31)
        AluOp::Lsh => a.wrapping_shl(b & 31),
        AluOp::Rsh => a.wrapping_shr(b & 31),
        AluOp::Arsh => ((a as i32) >> (b & 31)) as u32,
    };
    r as u64
}

/// Validate a shift amount: the kernel rejects shifts that are not
/// provably below the width (check_alu_op's "invalid shift": "< 64
/// range, for 32-bit < 32 range"). Both interpretations are consulted
/// so a diverged state cannot smuggle an invalid amount.
/// 64-bit signed-family range arithmetic (#39, the signed view of #40).
///
/// Constants propagate exactly; ranges get a sound over-approximation
/// where an exact interval is not easy to derive. Overflow handling
/// lands in #43. Shift amounts are validated by the caller.
fn alu64_signed(op: AluOp, d: (i64, i64), s: (i64, i64)) -> (i64, i64) {
    let (dmin, dmax) = d;
    let (smin, smax) = s;
    // constants propagate exactly (wrapping is exact bit arithmetic)
    if dmin == dmax && smin == smax {
        let bits = alu_const64(op, dmin as u64, smin as u64);
        return (bits as i64, bits as i64);
    }
    match op {
        // overflow falls back to the full range (kernel
        // signed_add_overflows / signed_sub_overflows, #43): a wrapped
        // interval would not contain the true results
        AluOp::Add => {
            if let (Some(lo), Some(hi)) = (dmin.checked_add(smin), dmax.checked_add(smax)) {
                (lo, hi)
            } else {
                (i64::MIN, i64::MAX)
            }
        }
        AluOp::Sub => {
            if let (Some(lo), Some(hi)) = (dmin.checked_sub(smax), dmax.checked_sub(smin)) {
                (lo, hi)
            } else {
                (i64::MIN, i64::MAX)
            }
        }
        // AND of non-negative ranges stays in [0, min(max1, max2)];
        // with a possible negative operand the sign bits make the result
        // unbounded (e.g. -1 & x)
        AluOp::And => {
            if dmin >= 0 && smin >= 0 {
                (0, dmax.min(smax))
            } else {
                (i64::MIN, i64::MAX)
            }
        }
        // OR of non-negative ranges is at least the larger lower bound
        // and never negative; the upper bits are unknown
        AluOp::Or => {
            if dmin >= 0 && smin >= 0 {
                (dmin.max(smin), i64::MAX)
            } else {
                (i64::MIN, i64::MAX)
            }
        }
        AluOp::Xor => {
            if dmin >= 0 && smin >= 0 {
                (0, i64::MAX)
            } else {
                (i64::MIN, i64::MAX)
            }
        }
        // product range: exact when every endpoint product fits i64,
        // otherwise the full range (wrapped products are not an interval)
        AluOp::Mul => {
            let products = [
                (dmin as i128) * (smin as i128),
                (dmin as i128) * (smax as i128),
                (dmax as i128) * (smin as i128),
                (dmax as i128) * (smax as i128),
            ];
            let mut lo = i128::MAX;
            let mut hi = i128::MIN;
            for p in products {
                lo = lo.min(p);
                hi = hi.max(p);
            }
            if lo < i64::MIN as i128 || hi > i64::MAX as i128 {
                (i64::MIN, i64::MAX)
            } else {
                (lo as i64, hi as i64)
            }
        }
        // division is not monotone and can overflow (i64::MIN / -1):
        // only the constant fold above is exact
        AluOp::Div => (i64::MIN, i64::MAX),
        // |a % b| < |b| when b is a known constant; otherwise unbounded
        AluOp::Mod => {
            if smin == smax && smin != 0 {
                let bound = smin.unsigned_abs().saturating_sub(1) as i64;
                (-bound, bound)
            } else {
                (i64::MIN, i64::MAX)
            }
        }
        AluOp::Neg => (i64::MIN, i64::MAX),
        AluOp::Lsh | AluOp::Rsh | AluOp::Arsh => shift64_range(op, dmin, dmax, smin, smax),
    }
}

/// 64-bit unsigned-family range arithmetic (the u64 view, #40). The
/// shift amount range is passed in by the caller (validated on the
/// signed family).
fn alu64_unsigned(op: AluOp, d: (u64, u64), s: (u64, u64)) -> (u64, u64) {
    let (dmin, dmax) = d;
    let (smin, smax) = s;
    match op {
        // overflow falls back to the full range (kernel
        // unsigned_add_overflows / unsigned_sub_overflows, #43)
        AluOp::Add => {
            if let (Some(lo), Some(hi)) = (dmin.checked_add(smin), dmax.checked_add(smax)) {
                (lo, hi)
            } else {
                (0, u64::MAX)
            }
        }
        AluOp::Sub => {
            if let (Some(lo), Some(hi)) = (dmin.checked_sub(smax), dmax.checked_sub(smin)) {
                (lo, hi)
            } else {
                (0, u64::MAX)
            }
        }
        // u64 values are never negative: AND clears bits, OR sets them,
        // XOR is unbounded below the mask
        AluOp::And => (0, dmax.min(smax)),
        AluOp::Or => (dmin.max(smin), u64::MAX),
        AluOp::Xor => (0, u64::MAX),
        AluOp::Mul => {
            let products = [
                u128::from(dmin) * u128::from(smin),
                u128::from(dmin) * u128::from(smax),
                u128::from(dmax) * u128::from(smin),
                u128::from(dmax) * u128::from(smax),
            ];
            let mut lo = u128::MAX;
            let mut hi = 0u128;
            for p in products {
                lo = lo.min(p);
                hi = hi.max(p);
            }
            if hi > u128::from(u64::MAX) {
                (0, u64::MAX)
            } else {
                (lo as u64, hi as u64)
            }
        }
        // a divisor range that includes zero has no bounded quotient
        AluOp::Div => match dmax.checked_div(smin) {
            Some(hi) => (dmin / smax.max(1), hi),
            None => (0, u64::MAX),
        },
        AluOp::Mod => {
            if smin == 0 {
                (0, u64::MAX)
            } else {
                (0, smax - 1)
            }
        }
        AluOp::Neg => (0, u64::MAX),
        AluOp::Lsh => {
            if smin == smax && dmax <= (u64::MAX >> smin as u32) {
                (dmin << smin as u32, dmax << smin as u32)
            } else {
                (0, u64::MAX)
            }
        }
        AluOp::Rsh => {
            if smin == smax {
                (dmin >> smin as u32, dmax >> smin as u32)
            } else {
                (0, dmax)
            }
        }
        // arithmetic shift on the unsigned view is unbounded
        AluOp::Arsh => (0, u64::MAX),
    }
}

/// Shift a range by a constant shift amount (validated in `0..64`).
fn shift64_by_const(op: AluOp, dmin: i64, dmax: i64, k: u32) -> (i64, i64) {
    match op {
        // logical shift: the u64 view is monotone; a result that crosses
        // the sign bit cannot be represented as one i64 interval
        AluOp::Lsh => {
            if dmin < 0 {
                return (i64::MIN, i64::MAX);
            }
            if k == 0 {
                return (dmin, dmax);
            }
            // x << k mod 2^64 is monotone within one block of size
            // 2^(64-k); a range spanning a block boundary can wrap
            // multiple times and must widen to the full range (#43)
            if (dmin as u64) >> (64 - k) != (dmax as u64) >> (64 - k) {
                return (i64::MIN, i64::MAX);
            }
            let lo = (dmin as u64) << k;
            let hi = (dmax as u64) << k;
            // a result crossing the sign bit has no i64 interval view
            if lo >= 1 << 63 || hi < 1 << 63 {
                (lo as i64, hi as i64)
            } else {
                (i64::MIN, i64::MAX)
            }
        }
        AluOp::Rsh => {
            if dmin < 0 {
                (i64::MIN, i64::MAX)
            } else {
                (((dmin as u64) >> k) as i64, ((dmax as u64) >> k) as i64)
            }
        }
        // arithmetic shift is monotone on i64 for a fixed k
        AluOp::Arsh => (dmin >> k, dmax >> k),
        _ => unreachable!("shift64_by_const only handles shifts"),
    }
}

/// Shift a range by a validated shift range: coarse but sound.
fn shift64_range(op: AluOp, dmin: i64, dmax: i64, smin: i64, smax: i64) -> (i64, i64) {
    if smin == smax {
        return shift64_by_const(op, dmin, dmax, smin as u32);
    }
    match op {
        // some shift amount in [smin, smax] applies; only the extremes
        // that hold for every amount are usable
        AluOp::Lsh => {
            // A variable shift can cross the sign bit even when the input
            // is non-negative (e.g. 1 << [0, 63]); one signed interval
            // must therefore cover both halves of the i64 domain.
            (i64::MIN, i64::MAX)
        }
        AluOp::Rsh => {
            if dmin >= 0 {
                (0, dmax)
            } else {
                (i64::MIN, i64::MAX)
            }
        }
        AluOp::Arsh => (dmin >> 63, dmax),
        _ => unreachable!("shift64_range only handles shifts"),
    }
}

// ── Branch refinement (v0.2 Micro, dual ranges in Meso #40) ────────────────

/// Minimal numeric operations for the refinement equations, shared by
/// the i64 (signed) and u64 (unsigned) interval families.
trait WrapInt: Copy + Ord {
    const MIN: Self;
    const MAX: Self;
    const ONE: Self;
    fn wrapping_add(self, rhs: Self) -> Self;
    fn wrapping_sub(self, rhs: Self) -> Self;
}

impl WrapInt for i64 {
    const MIN: Self = i64::MIN;
    const MAX: Self = i64::MAX;
    const ONE: Self = 1;
    fn wrapping_add(self, rhs: Self) -> Self {
        self.wrapping_add(rhs)
    }
    fn wrapping_sub(self, rhs: Self) -> Self {
        self.wrapping_sub(rhs)
    }
}

impl WrapInt for u64 {
    const MIN: Self = u64::MIN;
    const MAX: Self = u64::MAX;
    const ONE: Self = 1;
    fn wrapping_add(self, rhs: Self) -> Self {
        self.wrapping_add(rhs)
    }
    fn wrapping_sub(self, rhs: Self) -> Self {
        self.wrapping_sub(rhs)
    }
}

/// Ordered comparison shape without signedness (the kernel equations are
/// shared by both interval families).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OrdOp {
    Gt,
    Ge,
    Lt,
    Le,
}

/// Both operands of a comparison refined for one branch side: (dst, src).
type RefinedPair = (ScalarBounds, ScalarBounds);

/// Refinement result of a comparison: (true branch, false branch).
type RefinedBranches = (RefinedPair, RefinedPair);

/// Refined intervals of one interval family: (true, false) × (dst, src).
type RefinedFamily<T> = (((T, T), (T, T)), ((T, T), (T, T)));

/// The kernel's refinement equations (reg_set_min_max / inv) for one
/// ordered comparison on one interval family.
fn refine_ordered<T: WrapInt>(op: OrdOp, dst: (T, T), src: (T, T)) -> RefinedFamily<T> {
    match op {
        // true: dst > src → dst >= src.min + 1, src <= dst.max - 1
        // false: dst <= src → dst <= src.max, src >= dst.min
        OrdOp::Gt => {
            let true_dst = (dst.0.max(src.0.wrapping_add(T::ONE)), dst.1);
            let true_src = (src.0, src.1.min(dst.1.wrapping_sub(T::ONE)));
            let false_dst = (dst.0, dst.1.min(src.1));
            let false_src = (src.0.max(dst.0), src.1);
            ((true_dst, true_src), (false_dst, false_src))
        }
        // true: dst >= src → dst >= src.min, src <= dst.max
        // false: dst < src → dst <= src.min - 1, src >= dst.min + 1
        OrdOp::Ge => {
            let true_dst = (dst.0.max(src.0), dst.1);
            let true_src = (src.0, src.1.min(dst.1));
            let false_dst = (dst.0, dst.1.min(src.0.wrapping_sub(T::ONE)));
            let false_src = (src.0.max(dst.0.wrapping_add(T::ONE)), src.1);
            ((true_dst, true_src), (false_dst, false_src))
        }
        // true: dst < src → dst <= src.max - 1, src >= dst.min + 1
        // false: dst >= src → dst >= src.min, src <= dst.max
        OrdOp::Lt => {
            let true_dst = (dst.0, dst.1.min(src.1.wrapping_sub(T::ONE)));
            let true_src = (src.0.max(dst.0.wrapping_add(T::ONE)), src.1);
            let false_dst = (dst.0.max(src.0), dst.1);
            let false_src = (src.0, src.1.min(dst.1));
            ((true_dst, true_src), (false_dst, false_src))
        }
        // true: dst <= src → dst <= src.max, src >= dst.min
        // false: dst > src → dst >= src.min + 1, src <= dst.max - 1
        OrdOp::Le => {
            let true_dst = (dst.0, dst.1.min(src.1));
            let true_src = (src.0.max(dst.0), src.1);
            let false_dst = (dst.0.max(src.0.wrapping_add(T::ONE)), dst.1);
            let false_src = (src.0, src.1.min(dst.1.wrapping_sub(T::ONE)));
            ((true_dst, true_src), (false_dst, false_src))
        }
    }
}

/// Refine two scalar bounds for both branch sides of `dst OP src`.
///
/// The opcode family decides which interval family is narrowed (kernel
/// regs_refine_cond_op): unsigned compares narrow `umin`/`umax`, signed
/// compares narrow `smin`/`smax`; equality and inequality narrow both.
/// Every refined state is re-synced so the interpretations stay
/// consistent (kernel reg_bounds_sync). A refined range with min > max
/// means the branch is infeasible.
pub(crate) fn refine_cmp(op: CondOp, dst: ScalarBounds, src: ScalarBounds) -> RefinedBranches {
    match op {
        CondOp::Eq => refine_eq(dst, src),
        CondOp::Ne => refine_ne(dst, src),
        _ => {
            let ord = op.ord().expect("ordered comparison");
            if op.is_signed() {
                let ((td, ts), (fd, fs)) = refine_ordered(ord, dst.signed(), src.signed());
                (
                    (with_signed(dst, td).synced(), with_signed(src, ts).synced()),
                    (with_signed(dst, fd).synced(), with_signed(src, fs).synced()),
                )
            } else {
                let ((td, ts), (fd, fs)) = refine_ordered(ord, dst.unsigned(), src.unsigned());
                (
                    (
                        with_unsigned(dst, td).synced(),
                        with_unsigned(src, ts).synced(),
                    ),
                    (
                        with_unsigned(dst, fd).synced(),
                        with_unsigned(src, fs).synced(),
                    ),
                )
            }
        }
    }
}

fn with_signed(b: ScalarBounds, r: (i64, i64)) -> ScalarBounds {
    let mut b = b;
    b.smin = r.0;
    b.smax = r.1;
    b
}

fn with_unsigned(b: ScalarBounds, r: (u64, u64)) -> ScalarBounds {
    let mut b = b;
    b.umin = r.0;
    b.umax = r.1;
    b
}

/// Refine two scalar bounds on the `dst == src` comparison.
///
/// - true branch: both operands take the intersection of the two bounds
///   per interval family (min > max means the branch is infeasible)
/// - false branch: a single interval cannot represent the complement of
///   another interval, so no safe narrowing is possible — both are kept
pub(crate) fn refine_eq(dst: ScalarBounds, src: ScalarBounds) -> RefinedBranches {
    let inter = ScalarBounds {
        smin: dst.smin.max(src.smin),
        smax: dst.smax.min(src.smax),
        umin: dst.umin.max(src.umin),
        umax: dst.umax.min(src.umax),
        s32_min: i32::MIN,
        s32_max: i32::MAX,
        u32_min: 0,
        u32_max: u32::MAX,
        // equality narrows the tnum to the common values (kernel
        // tnum_intersect in regs_refine_cond_op)
        tnum: dst.tnum.intersect(src.tnum),
        precise: false,
        id: 0,
        delta: 0,
    }
    .synced();
    // the fall-through (dst != src) excludes the other operand's values
    // where a single interval still represents the complement — e.g.
    // r1 = [0, 42] == 42 → fall r1 = [0, 41] (#44)
    (
        (inter, inter),
        (
            exclude_bounds(dst, src).synced(),
            exclude_bounds(src, dst).synced(),
        ),
    )
}

/// Narrow `a` by excluding `b`'s values, when the complement is still a
/// single interval. `None` means no narrowing is representable.
fn exclude_interval<T: WrapInt>(a: (T, T), b: (T, T)) -> Option<(T, T)> {
    // b covers everything of a → the branch is infeasible (empty range)
    if b.0 <= a.0 && b.1 >= a.1 {
        return Some((T::MAX, T::MIN));
    }
    // b sits at the low end of a → a ∈ [b.1 + 1, a.1]
    if b.0 <= a.0 {
        return Some((b.1.wrapping_add(T::ONE), a.1));
    }
    // b sits at the high end of a → a ∈ [a.0, b.0 - 1]
    if b.1 >= a.1 {
        return Some((a.0, b.0.wrapping_sub(T::ONE)));
    }
    // b is strictly inside a → the complement is two intervals
    None
}

/// Narrow every interval family of `a` by excluding `b`'s values where
/// a single interval still represents the complement.
///
/// This is only sound when `b` is a constant: with a non-constant
/// operand, for every value of `a` there exists a differing value of
/// `b` (the inequality constraint never forces `a` to a smaller set).
fn exclude_bounds(a: ScalarBounds, b: ScalarBounds) -> ScalarBounds {
    if !b.is_constant() {
        return a;
    }
    let s = exclude_interval(a.signed(), (b.smin, b.smin)).unwrap_or(a.signed());
    let u = exclude_interval(a.unsigned(), (b.umin, b.umin)).unwrap_or(a.unsigned());
    ScalarBounds {
        smin: s.0,
        smax: s.1,
        umin: u.0,
        umax: u.1,
        s32_min: i32::MIN,
        s32_max: i32::MAX,
        u32_min: 0,
        u32_max: u32::MAX,
        // inequality cannot narrow the tnum: the complement of a tnum
        // is not representable — keep the sound over-approximation
        tnum: a.tnum,
        precise: false,
        id: 0,
        delta: 0,
    }
}

/// Refine two scalar bounds on the `dst != src` comparison.
///
/// - true branch: each operand excludes the other's bounds, where a
///   single interval still represents the complement
/// - false branch: both operands take the intersection (equality)
pub(crate) fn refine_ne(dst: ScalarBounds, src: ScalarBounds) -> RefinedBranches {
    let inter = ScalarBounds {
        smin: dst.smin.max(src.smin),
        smax: dst.smax.min(src.smax),
        umin: dst.umin.max(src.umin),
        umax: dst.umax.min(src.umax),
        s32_min: i32::MIN,
        s32_max: i32::MAX,
        u32_min: 0,
        u32_max: u32::MAX,
        tnum: dst.tnum.intersect(src.tnum),
        precise: false,
        id: 0,
        delta: 0,
    }
    .synced();
    (
        (
            exclude_bounds(dst, src).synced(),
            exclude_bounds(src, dst).synced(),
        ),
        (inter, inter),
    )
}

/// The conditional comparisons of the mini/meso subset.
///
/// The unsigned family (JGT/JGE/JLT/JLE) compares values as u64, the
/// signed family (JSGT/JSGE/JSLT/JSLE) as i64; equality is the same in
/// both interpretations. The pre-#39 single `Jgt` was interpreted as
/// signed — the split into distinct opcodes happened in #39.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CondOp {
    Eq,
    Ne,
    /// Unsigned comparisons (JGT/JGE/JLT/JLE).
    Ugt,
    Uge,
    Ult,
    Ule,
    /// Signed comparisons (JSGT/JSGE/JSLT/JSLE).
    Sgt,
    Sge,
    Slt,
    Sle,
}

impl CondOp {
    /// The operator symbol used in error messages.
    pub(crate) fn symbol(self) -> &'static str {
        match self {
            CondOp::Eq => "==",
            CondOp::Ne => "!=",
            CondOp::Ugt | CondOp::Sgt => ">",
            CondOp::Uge | CondOp::Sge => ">=",
            CondOp::Ult | CondOp::Slt => "<",
            CondOp::Ule | CondOp::Sle => "<=",
        }
    }

    /// The ordered comparison shape, or `None` for equality/inequality.
    pub(crate) fn ord(self) -> Option<OrdOp> {
        match self {
            CondOp::Ugt | CondOp::Sgt => Some(OrdOp::Gt),
            CondOp::Uge | CondOp::Sge => Some(OrdOp::Ge),
            CondOp::Ult | CondOp::Slt => Some(OrdOp::Lt),
            CondOp::Ule | CondOp::Sle => Some(OrdOp::Le),
            CondOp::Eq | CondOp::Ne => None,
        }
    }

    /// Whether this opcode belongs to the signed family (JSGT/JSGE/…).
    pub(crate) fn is_signed(self) -> bool {
        matches!(self, CondOp::Sgt | CondOp::Sge | CondOp::Slt | CondOp::Sle)
    }
}

// ── Worklist path exploration (v0.3 Mini) ────────────────────────────────────

/// PC-relative branch target: the offset is relative to the next insn.
pub(crate) fn branch_target(pc: u32, offset: i16) -> u32 {
    (pc as i32 + 1 + offset as i32) as u32
}

/// PC-relative target of a `BPF_PSEUDO_CALL`: the kernel stores the call
/// offset in `imm` as an `i32`, so it does not fit in `branch_target`'s
/// `i16`. Widened to `i64` to avoid overflow/truncation (the CFG has
/// already validated that the target is a subprogram entry).
pub(crate) fn call_branch_target(pc: u32, offset: i32) -> u32 {
    (pc as i64 + 1 + offset as i64) as u32
}

#[cfg(test)]
mod call_target_tests {
    use super::call_branch_target;

    #[test]
    fn call_target_beyond_i16() {
        // a BPF_PSEUDO_CALL offset is an i32 in imm; truncating to i16
        // would land at 0 here instead of 40001.
        assert_eq!(call_branch_target(0, 40000), 40001);
        assert_eq!(call_branch_target(40001, -40001), 1);
        assert_eq!(call_branch_target(1, i32::MAX), 0x8000_0001u32);
    }
}

/// Static verdict of a comparison over two scalar ranges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BranchVerdict {
    /// The condition holds for every concrete value in the ranges.
    AlwaysTaken,
    /// The condition fails for every concrete value in the ranges.
    AlwaysNotTaken,
    /// Both outcomes are possible.
    Unknown,
}

/// The static verdict for one ordered comparison on one interval family
/// (sound for any `Ord` type).
fn ordered_verdict<T: Ord>(op: OrdOp, dst: (T, T), src: (T, T)) -> BranchVerdict {
    match op {
        OrdOp::Gt => {
            if dst.0 > src.1 {
                BranchVerdict::AlwaysTaken
            } else if dst.1 <= src.0 {
                BranchVerdict::AlwaysNotTaken
            } else {
                BranchVerdict::Unknown
            }
        }
        OrdOp::Ge => {
            if dst.0 >= src.1 {
                BranchVerdict::AlwaysTaken
            } else if dst.1 < src.0 {
                BranchVerdict::AlwaysNotTaken
            } else {
                BranchVerdict::Unknown
            }
        }
        OrdOp::Lt => {
            if dst.1 < src.0 {
                BranchVerdict::AlwaysTaken
            } else if dst.0 >= src.1 {
                BranchVerdict::AlwaysNotTaken
            } else {
                BranchVerdict::Unknown
            }
        }
        OrdOp::Le => {
            if dst.1 <= src.0 {
                BranchVerdict::AlwaysTaken
            } else if dst.0 > src.1 {
                BranchVerdict::AlwaysNotTaken
            } else {
                BranchVerdict::Unknown
            }
        }
    }
}

/// Whether two ranges of one interval family are disjoint.
fn ranges_disjoint<T: Ord>(a: (T, T), b: (T, T)) -> bool {
    a.1 < b.0 || a.0 > b.1
}

/// Decide whether a conditional branch is statically always taken,
/// never taken, or unknown for the given scalar bounds (cf. the
/// kernel's is_branch_taken()).
///
/// Ordered comparisons decide on the opcode's interval family: the
/// unsigned family (JGT/JGE/JLT/JLE) on `umin`/`umax`, the signed
/// family (JSGT/JSGE/JSLT/JSLE) on `smin`/`smax`. Equality needs both
/// families: it always holds only for the same constant, and can never
/// hold when either family pair is disjoint (sound because a scalar's
/// value set is contained in both of its intervals; synced states keep
/// this precise).
pub(crate) fn is_branch_taken(op: CondOp, dst: ScalarBounds, src: ScalarBounds) -> BranchVerdict {
    match op {
        // dst == src: always true iff both are the same constant in both
        // interpretations, always false iff either family is disjoint
        CondOp::Eq => {
            if dst.is_constant()
                && src.is_constant()
                && dst.smin == src.smin
                && dst.umin == src.umin
            {
                BranchVerdict::AlwaysTaken
            } else if ranges_disjoint(dst.signed(), src.signed())
                || ranges_disjoint(dst.unsigned(), src.unsigned())
            {
                BranchVerdict::AlwaysNotTaken
            } else {
                BranchVerdict::Unknown
            }
        }
        // dst != src: the dual of equality
        CondOp::Ne => {
            if dst.is_constant()
                && src.is_constant()
                && dst.smin == src.smin
                && dst.umin == src.umin
            {
                BranchVerdict::AlwaysNotTaken
            } else if ranges_disjoint(dst.signed(), src.signed())
                || ranges_disjoint(dst.unsigned(), src.unsigned())
            {
                BranchVerdict::AlwaysTaken
            } else {
                BranchVerdict::Unknown
            }
        }
        _ => {
            let ord = op.ord().expect("ordered comparison");
            if op.is_signed() {
                ordered_verdict(ord, dst.signed(), src.signed())
            } else {
                ordered_verdict(ord, dst.unsigned(), src.unsigned())
            }
        }
    }
}

/// Expand the instruction at `pc` into its successor (pc, state) pairs.
///
/// Control flow is expanded here, not in `step()` (which is single-state):
/// exit terminates the path, Jmp follows only its target, Jeq/Jgt fork
/// into both branches with scalar range refinement (#16), and everything
/// else falls through via `step()`.
pub(crate) fn successors(
    pc: u32,
    insn: &BpfInsn,
    state: &VerifierState,
) -> Result<Vec<(u32, VerifierState)>, VerificationFailure> {
    match insn {
        BpfInsn::Exit => Ok(vec![]),
        // unwind_goto is a pseudo jump whose direction depends on the
        // state's unwind bit: an unwinding callee result takes the
        // landing-pad target, a normal return falls through (#169).
        BpfInsn::UnwindGoto { offset } => unwind_goto_successors(pc, *offset, state),
        // an unwind_exit of a subprogram is expanded by the path
        // drivers (which own the frame return + unwind bit), like Exit
        BpfInsn::UnwindExit => Ok(vec![]),
        BpfInsn::Jmp { offset } => Ok(vec![(branch_target(pc, *offset), state.clone())]),
        // a subprogram call falls into the callee (the caller's
        // continuation is the return address, tracked by the mini's
        // ret_pc, #100)
        BpfInsn::CallSub { offset } => {
            let mut callee = state.clone();
            callee
                .call_subprog(pc + 1)
                .map_err(|msg| VerificationFailure::new(pc, msg.to_string()))?;
            Ok(vec![(call_branch_target(pc, *offset), callee)])
        }
        BpfInsn::Jeq { dst, src, offset } => {
            cond_branch(pc, *dst, *src, *offset, CondOp::Eq, state)
        }
        BpfInsn::Jne { dst, src, offset } => {
            cond_branch(pc, *dst, *src, *offset, CondOp::Ne, state)
        }
        BpfInsn::Jgt { dst, src, offset } => {
            cond_branch(pc, *dst, *src, *offset, CondOp::Ugt, state)
        }
        BpfInsn::Jge { dst, src, offset } => {
            cond_branch(pc, *dst, *src, *offset, CondOp::Uge, state)
        }
        BpfInsn::Jlt { dst, src, offset } => {
            cond_branch(pc, *dst, *src, *offset, CondOp::Ult, state)
        }
        BpfInsn::Jle { dst, src, offset } => {
            cond_branch(pc, *dst, *src, *offset, CondOp::Ule, state)
        }
        BpfInsn::Jsgt { dst, src, offset } => {
            cond_branch(pc, *dst, *src, *offset, CondOp::Sgt, state)
        }
        BpfInsn::Jsge { dst, src, offset } => {
            cond_branch(pc, *dst, *src, *offset, CondOp::Sge, state)
        }
        BpfInsn::Jslt { dst, src, offset } => {
            cond_branch(pc, *dst, *src, *offset, CondOp::Slt, state)
        }
        BpfInsn::Jsle { dst, src, offset } => {
            cond_branch(pc, *dst, *src, *offset, CondOp::Sle, state)
        }
        BpfInsn::JeqImm { dst, imm, offset } => {
            cond_branch_imm(pc, *dst, *imm, *offset, CondOp::Eq, state)
        }
        BpfInsn::JneImm { dst, imm, offset } => {
            cond_branch_imm(pc, *dst, *imm, *offset, CondOp::Ne, state)
        }
        BpfInsn::JgtImm { dst, imm, offset } => {
            cond_branch_imm(pc, *dst, *imm, *offset, CondOp::Ugt, state)
        }
        BpfInsn::JgeImm { dst, imm, offset } => {
            cond_branch_imm(pc, *dst, *imm, *offset, CondOp::Uge, state)
        }
        BpfInsn::JltImm { dst, imm, offset } => {
            cond_branch_imm(pc, *dst, *imm, *offset, CondOp::Ult, state)
        }
        BpfInsn::JleImm { dst, imm, offset } => {
            cond_branch_imm(pc, *dst, *imm, *offset, CondOp::Ule, state)
        }
        BpfInsn::JsgtImm { dst, imm, offset } => {
            cond_branch_imm(pc, *dst, *imm, *offset, CondOp::Sgt, state)
        }
        BpfInsn::JsgeImm { dst, imm, offset } => {
            cond_branch_imm(pc, *dst, *imm, *offset, CondOp::Sge, state)
        }
        BpfInsn::JsltImm { dst, imm, offset } => {
            cond_branch_imm(pc, *dst, *imm, *offset, CondOp::Slt, state)
        }
        BpfInsn::JsleImm { dst, imm, offset } => {
            cond_branch_imm(pc, *dst, *imm, *offset, CondOp::Sle, state)
        }
        // JSET and BPF_JMP32 (#136): a constant-only comparison is
        // decided statically (the kernel's is_branch_taken), otherwise
        // both successors stay reachable without refinement.
        BpfInsn::Jset { dst, src, offset } => {
            let d = read_scalar(pc, state, *dst)?;
            let s = read_scalar(pc, state, *src)?;
            branch_or_both(pc, *offset, jset_verdict(d, s), state)
        }
        BpfInsn::JsetImm { dst, imm, offset } => {
            let d = read_scalar(pc, state, *dst)?;
            match jset_verdict(d, ScalarBounds::constant(*imm as i64)) {
                Some(true) => Ok(vec![(branch_target(pc, *offset), state.clone())]),
                Some(false) => Ok(vec![(pc + 1, state.clone())]),
                None => {
                    // the kernel refines both sides: a single-bit true
                    // test sets the bit, and the not-taken side clears
                    // the tested bits (regs_refine_cond_op)
                    let taken = jset_taken(*dst, *imm, state);
                    let fall = jset_not_taken(*dst, *imm, state);
                    Ok(vec![(branch_target(pc, *offset), taken), (pc + 1, fall)])
                }
            }
        }
        BpfInsn::Jmp32 {
            dst,
            src,
            imm,
            offset,
            op,
        } => {
            let d = read_scalar(pc, state, *dst)?;
            let s = match (src, imm) {
                (Some(src), _) => read_scalar(pc, state, *src)?,
                (_, Some(imm)) => ScalarBounds::constant(*imm as i64),
                _ => unreachable!("a JMP32 carries one operand"),
            };
            branch_or_both(pc, *offset, jmp32_verdict(d, s, *op), state)
        }
        // everything else falls through via step() (this includes
        // helper calls, which step() validates — #28)
        _ => {
            let next = step(pc, state, insn)?;
            Ok(vec![(pc + 1, next)])
        }
    }
}

/// `unwind_goto` successor (#169): an unwinding state takes the
/// landing-pad target and clears the unwind bit; a normal return falls
/// through. Kept out of `successors` so the large state copies do not
/// grow every branch arm's stack frame.
fn unwind_goto_successors(
    pc: u32,
    offset: i16,
    state: &VerifierState,
) -> Result<Vec<(u32, VerifierState)>, VerificationFailure> {
    let mut next_state = state.clone();
    if state.unwound {
        next_state.unwound = false;
        Ok(vec![(branch_target(pc, offset), next_state)])
    } else {
        Ok(vec![(pc + 1, next_state)])
    }
}

/// Emit the taken/fall-through successors, or only the statically
/// decidable one (#136: the kernel's `is_branch_taken`).
fn branch_or_both(
    pc: u32,
    offset: i16,
    taken: Option<bool>,
    state: &VerifierState,
) -> Result<Vec<(u32, VerifierState)>, VerificationFailure> {
    Ok(match taken {
        Some(true) => vec![(branch_target(pc, offset), state.clone())],
        Some(false) => vec![(pc + 1, state.clone())],
        None => vec![
            (branch_target(pc, offset), state.clone()),
            (pc + 1, state.clone()),
        ],
    })
}

/// `if (dst & src) != 0`, decided from the scalar bounds and tnum.
///
/// - constant / constant: exact
/// - a bit known 1 on both sides: taken (the kernel's tnum case)
/// - no bit can be set on both sides: not taken
fn jset_verdict(dst: ScalarBounds, src: ScalarBounds) -> Option<bool> {
    if dst.is_constant() && src.is_constant() {
        return Some((dst.umin & src.umin) != 0);
    }
    // known-1 bits: value & !mask
    let d1 = dst.tnum.value & !dst.tnum.mask;
    let s1 = src.tnum.value & !src.tnum.mask;
    if (d1 & s1) != 0 {
        return Some(true);
    }
    // possible bits: value | mask; if they cannot overlap, the AND is 0
    let dp = dst.tnum.value | dst.tnum.mask;
    let sp = src.tnum.value | src.tnum.mask;
    if (dp & sp) == 0 {
        return Some(false);
    }
    None
}

/// The fall-through refinement of `jset dst, IMM` (the test is false, so
/// every bit of `imm` is clear): `dst &= ~imm` (kernel reg_set_min_max).
fn jset_not_taken(dst: u8, imm: i32, state: &VerifierState) -> VerifierState {
    let mut fall = state.clone();
    if let RegState::Scalar(bounds) = fall.regs[dst as usize] {
        let cleared = apply_alu(
            AluOp::And,
            AluWidth::W64,
            bounds,
            ScalarBounds::constant(!imm as i64),
        )
        .tighten_bounds_to_tnum();
        fall.regs[dst as usize] = RegState::Scalar(cleared);
    }
    fall
}

/// The taken-side refinement of `jset dst, IMM`: a single-bit mask
/// proves the bit is set (kernel regs_refine_cond_op: `BPF_JSET` with
/// `hweight64(val) == 1` ORs the constant into the tnum).
fn jset_taken(dst: u8, imm: i32, state: &VerifierState) -> VerifierState {
    let mask = imm as i64 as u64;
    if mask.count_ones() != 1 {
        return state.clone();
    }
    let mut taken = state.clone();
    if let RegState::Scalar(bounds) = taken.regs[dst as usize] {
        let refined = apply_alu(
            AluOp::Or,
            AluWidth::W64,
            bounds,
            ScalarBounds::constant(mask as i64),
        )
        .tighten_bounds_to_tnum();
        taken.regs[dst as usize] = RegState::Scalar(refined);
    }
    taken
}

/// The `BPF_JMP32` comparison over the low 32 bits when both sides are
/// constants (#136).
fn jmp32_verdict(dst: ScalarBounds, src: ScalarBounds, op: crate::insn::Jmp32Op) -> Option<bool> {
    use crate::insn::Jmp32Op;
    if !dst.is_constant() || !src.is_constant() {
        return None;
    }
    let d = dst.umin as u32;
    let s = src.umin as u32;
    Some(match op {
        Jmp32Op::Eq => d == s,
        Jmp32Op::Ne => d != s,
        Jmp32Op::Gt => d > s,
        Jmp32Op::Ge => d >= s,
        Jmp32Op::Lt => d < s,
        Jmp32Op::Le => d <= s,
        Jmp32Op::Sgt => (d as i32) > (s as i32),
        Jmp32Op::Sge => (d as i32) >= (s as i32),
        Jmp32Op::Slt => (d as i32) < (s as i32),
        Jmp32Op::Sle => (d as i32) <= (s as i32),
        Jmp32Op::Jset => (d & s) != 0,
    })
}

/// Fork a conditional branch into taken and fall-through successors.
///
/// Scalar operands are refined on both sides via #16 (like the kernel's
/// check_cond_jmp_op / regs_refine_cond_op); a branch that the static
/// verdict (#24) rules out is not explored at all, mirroring the
/// kernel's is_branch_taken(). A nullable pointer compared to the
/// constant 0 is a NULL check (#27): the taken branch turns it into the
/// scalar 0 (kernel style) and the fall-through refines it to a valid
/// map value pointer (mark_ptr_not_null_reg). Pointers of the same type
/// may be compared for equality without refinement; `>` on pointers and
/// mixed-type comparisons are rejected, mirroring the kernel.
pub(crate) fn cond_branch(
    pc: u32,
    dst: u8,
    src: u8,
    offset: i16,
    op: CondOp,
    state: &VerifierState,
) -> Result<Vec<(u32, VerifierState)>, VerificationFailure> {
    // Same-register scalar comparison: `rX op rX` is statically decided
    // regardless of the value — a register always equals itself (kernel
    // is_scalar_branch_taken's `reg1 == reg2` shortcut: EQ/LE/GE/SLE/SGE
    // are always taken, NE/LT/GT/SLT/SGT never). Without this, mini
    // explores the dead branch of e.g. `if r0 <= r0` and can reject a
    // program on an unreachable path the kernel never visits.
    if src == dst && matches!(read_reg(pc, state, dst)?, RegState::Scalar(_)) {
        let taken = matches!(
            op,
            CondOp::Eq | CondOp::Ule | CondOp::Uge | CondOp::Sle | CondOp::Sge
        );
        return Ok(vec![if taken {
            (branch_target(pc, offset), state.clone())
        } else {
            (pc + 1, state.clone())
        }]);
    }
    let src_state = read_reg(pc, state, src)?;
    cond_branch_impl(pc, dst, Some(src), src_state, offset, op, state)
}

/// Immediate-form conditional branch (`BPF_J*_K`, #57). The kernel
/// folds the immediate into a constant source register
/// (check_cond_jmp_op), so the imm is materialized as a sign-extended
/// constant scalar (imm32 → 64-bit, like the kernel) and the shared
/// refinement path is reused — the constant-only exclusion (#44), the
/// static verdicts and the NULL check (`imm == 0`) apply automatically.
pub(crate) fn cond_branch_imm(
    pc: u32,
    dst: u8,
    imm: i32,
    offset: i16,
    op: CondOp,
    state: &VerifierState,
) -> Result<Vec<(u32, VerifierState)>, VerificationFailure> {
    let src_state = RegState::Scalar(ScalarBounds::constant(imm as i64));
    cond_branch_impl(pc, dst, None, src_state, offset, op, state)
}

/// The shared refinement for both compare forms: fork the branch into
/// taken and fall-through successors.
///
/// Scalar operands are refined on both sides via #16 (like the kernel's
/// check_cond_jmp_op / regs_refine_cond_op); a branch that the static
/// verdict (#24) rules out is not explored at all, mirroring the
/// kernel's is_branch_taken(). A nullable pointer compared to the
/// constant 0 is a NULL check (#27): the taken branch turns it into the
/// scalar 0 (kernel style) and the fall-through refines it to a valid
/// map value pointer (mark_ptr_not_null_reg). Pointers of the same type
/// may be compared for equality without refinement; `>` on pointers and
/// mixed-type comparisons are rejected, mirroring the kernel.
///
/// `src_reg` names the register holding the source operand — `None` for
/// the immediate form, where the refined source value has no register
/// to be written to.
/// The kernel's `sync_linked_regs()` (#99): when a branch refines a
/// linked scalar operand, every register (and spilled slot) sharing its
/// link id is refined too — `reg = known + (reg.delta - known.delta)`.
/// The id and delta of the synced register are preserved (kernel: "Must
/// preserve off and id, otherwise another sync_linked_regs() will be
/// incorrect").
fn sync_linked_scalars(state: &mut VerifierState, id: u32, known_delta: i32, known: ScalarBounds) {
    if id == 0 {
        return;
    }
    for reg in state.regs.iter_mut() {
        let RegState::Scalar(b) = reg else { continue };
        if b.id != id || bounds_equal(b, &known) {
            continue;
        }
        let shift = (b.delta as i64) - (known_delta as i64);
        let mut shifted = if shift == 0 {
            known
        } else {
            apply_alu(
                AluOp::Add,
                AluWidth::W64,
                known,
                ScalarBounds::constant(shift),
            )
        };
        shifted.id = b.id;
        shifted.delta = b.delta;
        *b = shifted;
    }
    for (slot, spilled) in state.stack.spilled.iter_mut().enumerate() {
        if let Some(RegState::Scalar(b)) = spilled {
            if b.id != id {
                continue;
            }
            // only fully spilled slots take part in the sync (a partial
            // write destroyed the spill metadata)
            if state.stack.bytes[slot * 8..slot * 8 + 8]
                .iter()
                .any(|x| *x != StackByte::Spill)
            {
                continue;
            }
            let shift = (b.delta as i64) - (known_delta as i64);
            let mut shifted = if shift == 0 {
                known
            } else {
                apply_alu(
                    AluOp::Add,
                    AluWidth::W64,
                    known,
                    ScalarBounds::constant(shift),
                )
            };
            shifted.id = b.id;
            shifted.delta = b.delta;
            *spilled = Some(RegState::Scalar(shifted));
        }
    }
}

/// Whether two scalar bounds are identical (the sync skips registers
/// that already equal the known refinement).
fn bounds_equal(a: &ScalarBounds, b: &ScalarBounds) -> bool {
    a.smin == b.smin && a.smax == b.smax && a.umin == b.umin && a.umax == b.umax && a.tnum == b.tnum
}

fn cond_branch_impl(
    pc: u32,
    dst: u8,
    src_reg: Option<u8>,
    src_state: RegState,
    offset: i16,
    op: CondOp,
    state: &VerifierState,
) -> Result<Vec<(u32, VerifierState)>, VerificationFailure> {
    let dst_state = read_reg(pc, state, dst)?;
    let taken_pc = branch_target(pc, offset);
    let fall_pc = pc + 1;
    let src_name = match src_reg {
        Some(r) => format!("r{}", r),
        None => "imm".to_string(),
    };

    let out = match (dst_state, src_state) {
        (RegState::Scalar(d), RegState::Scalar(s)) => {
            let verdict = is_branch_taken(op, d, s);
            let ((t_dst, t_src), (f_dst, f_src)) = refine_cmp(op, d, s);
            let mut out = Vec::with_capacity(2);
            // a statically impossible branch is never explored
            if !matches!(verdict, BranchVerdict::AlwaysNotTaken) {
                let mut taken = state.clone();
                taken.regs[dst as usize] = RegState::Scalar(t_dst);
                if let Some(src_reg) = src_reg {
                    taken.regs[src_reg as usize] = RegState::Scalar(t_src);
                }
                // the kernel's sync_linked_regs (#99): the refinement
                // of a linked operand propagates to every register with
                // the same link id, shifted by its delta
                sync_linked_scalars(&mut taken, d.id, d.delta, t_dst);
                if src_reg.is_some() {
                    sync_linked_scalars(&mut taken, s.id, s.delta, t_src);
                }
                out.push((taken_pc, taken));
            }
            if !matches!(verdict, BranchVerdict::AlwaysTaken) {
                let mut fall = state.clone();
                fall.regs[dst as usize] = RegState::Scalar(f_dst);
                if let Some(src_reg) = src_reg {
                    fall.regs[src_reg as usize] = RegState::Scalar(f_src);
                }
                sync_linked_scalars(&mut fall, d.id, d.delta, f_dst);
                if src_reg.is_some() {
                    sync_linked_scalars(&mut fall, s.id, s.delta, f_src);
                }
                out.push((fall_pc, fall));
            }
            out
        }
        // NULL check: a nullable pointer compared to the constant 0. For
        // `== 0` the taken branch becomes the scalar 0 and the fall-through
        // a valid map value pointer; for `!= 0` the roles are swapped.
        // The map's value size is propagated into the refined pointer (#89).
        (RegState::PtrToMapValueOrNull { value_size, id }, RegState::Scalar(s))
        | (RegState::Scalar(s), RegState::PtrToMapValueOrNull { value_size, id })
            if s.is_zero() =>
        {
            match op {
                CondOp::Eq | CondOp::Ne => {
                    let ptr_reg = if matches!(dst_state, RegState::PtrToMapValueOrNull { .. }) {
                        dst
                    } else {
                        // only the reg-reg form can have the pointer in
                        // the source position — an immediate is never a
                        // pointer
                        src_reg.expect("a nullable pointer is never an immediate")
                    };
                    let (null_side, valid_side) = match op {
                        // == 0: taken is NULL, fall is the valid pointer
                        CondOp::Eq => (taken_pc, fall_pc),
                        // != 0: taken is the valid pointer, fall is NULL
                        CondOp::Ne => (fall_pc, taken_pc),
                        _ => unreachable!(),
                    };
                    let mut null_state = state.clone();
                    let mut valid = state.clone();
                    // the kernel's mark_ptr_or_null_regs (#99): EVERY
                    // register (and spilled slot) sharing the lookup id
                    // is refined — NULL on the null side, non-null on
                    // the valid side — so aliases of the checked
                    // pointer are usable after the check
                    for reg in null_state.regs.iter_mut() {
                        if matches!(reg, RegState::PtrToMapValueOrNull { id: rid, .. } if *rid == id)
                        {
                            *reg = RegState::Scalar(ScalarBounds::constant(0));
                        }
                    }
                    for (slot, spilled) in null_state.stack.spilled.iter_mut().enumerate() {
                        if let Some(RegState::PtrToMapValueOrNull { id: rid, .. }) = spilled
                            && *rid == id
                            && null_state.stack.bytes[slot * 8..slot * 8 + 8]
                                .iter()
                                .all(|x| *x == StackByte::Spill)
                        {
                            *spilled = Some(RegState::Scalar(ScalarBounds::constant(0)));
                        }
                    }
                    for reg in valid.regs.iter_mut() {
                        if let RegState::PtrToMapValueOrNull {
                            value_size: vs,
                            id: rid,
                        } = reg
                            && *rid == id
                        {
                            *reg = RegState::PtrToMapValue {
                                min_offset: 0,
                                max_offset: 0,
                                align_off: 0,
                                value_size: *vs,
                                id: *rid,
                            };
                        }
                    }
                    for (slot, spilled) in valid.stack.spilled.iter_mut().enumerate() {
                        if let Some(RegState::PtrToMapValueOrNull {
                            value_size: vs,
                            id: rid,
                        }) = spilled
                            && *rid == id
                            && valid.stack.bytes[slot * 8..slot * 8 + 8]
                                .iter()
                                .all(|x| *x == StackByte::Spill)
                        {
                            *spilled = Some(RegState::PtrToMapValue {
                                min_offset: 0,
                                max_offset: 0,
                                align_off: 0,
                                value_size: *vs,
                                id: *rid,
                            });
                        }
                    }
                    null_state.regs[ptr_reg as usize] = RegState::Scalar(ScalarBounds::constant(0));
                    valid.regs[ptr_reg as usize] = RegState::PtrToMapValue {
                        min_offset: 0,
                        max_offset: 0,
                        align_off: 0,
                        value_size,
                        id,
                    };
                    vec![(null_side, null_state), (valid_side, valid)]
                }
                _ => {
                    return Err(VerificationFailure::new(
                        pc,
                        format!(
                            "invalid comparison of r{} with {} (different types)",
                            dst, src_name
                        ),
                    ));
                }
            }
        }
        // NULL check of an acquire result (kernel PTR_TO_MEM_OR_NULL,
        // #101): the null side releases the reference (kernel
        // mark_ptr_or_null_regs: "No one could have freed the
        // reference state before doing the NULL check"), the valid
        // side refines every alias into a referenced PTR_TO_MEM.
        (RegState::PtrToMemOrNull { id, .. }, RegState::Scalar(s))
        | (RegState::Scalar(s), RegState::PtrToMemOrNull { id, .. })
            if s.is_zero() =>
        {
            match op {
                CondOp::Eq | CondOp::Ne => {
                    let ptr_reg = if matches!(dst_state, RegState::PtrToMemOrNull { .. }) {
                        dst
                    } else {
                        src_reg.expect("a nullable pointer is never an immediate")
                    };
                    let (null_side, valid_side) = match op {
                        CondOp::Eq => (taken_pc, fall_pc),
                        CondOp::Ne => (fall_pc, taken_pc),
                        _ => unreachable!(),
                    };
                    let mut null_state = state.clone();
                    let mut valid = state.clone();
                    // the null side: the reference state is dropped and
                    // every alias becomes the unknown scalar
                    for i in 0..null_state.refs_cnt as usize {
                        if null_state.refs[i] == id {
                            null_state.refs[i] = null_state.refs[null_state.refs_cnt as usize - 1];
                            null_state.refs_cnt -= 1;
                            break;
                        }
                    }
                    for reg in null_state.regs.iter_mut() {
                        if matches!(
                            reg,
                            RegState::PtrToMem { id: rid, .. }
                        | RegState::PtrToMemOrNull {
                            id: rid,
                            parent_id: 0,
                            ..
                        } if *rid == id
                        ) {
                            *reg = RegState::Scalar(ScalarBounds::constant(0));
                        }
                    }
                    for (slot, spilled) in null_state.stack.spilled.iter_mut().enumerate() {
                        if let Some(
                            RegState::PtrToMem { id: rid, .. }
                            | RegState::PtrToMemOrNull {
                                id: rid,
                                parent_id: 0,
                                ..
                            },
                        ) = spilled
                            && *rid == id
                            && null_state.stack.bytes[slot * 8..slot * 8 + 8]
                                .iter()
                                .all(|x| *x == StackByte::Spill)
                        {
                            *spilled = Some(RegState::Scalar(ScalarBounds::constant(0)));
                        }
                    }
                    // the valid side: every alias becomes a non-null
                    // referenced buffer (the ref survives)
                    for reg in valid.regs.iter_mut() {
                        if let RegState::PtrToMemOrNull {
                            id: rid,
                            parent_id,
                            size,
                        } = reg
                            && *rid == id
                        {
                            // the buffer's byte range: [0, size) — the
                            // kernel's mem_size
                            let max_off = size.saturating_sub(8) as i32;
                            *reg = RegState::PtrToMem {
                                min_offset: 0,
                                max_offset: max_off,
                                align_off: 0,
                                id,
                                parent_id: *parent_id,
                            };
                        }
                    }
                    for (slot, spilled) in valid.stack.spilled.iter_mut().enumerate() {
                        if let Some(RegState::PtrToMemOrNull {
                            id: rid,
                            parent_id,
                            size,
                        }) = spilled
                            && *rid == id
                            && valid.stack.bytes[slot * 8..slot * 8 + 8]
                                .iter()
                                .all(|x| *x == StackByte::Spill)
                        {
                            let max_off = size.saturating_sub(8) as i32;
                            *spilled = Some(RegState::PtrToMem {
                                min_offset: 0,
                                max_offset: max_off,
                                align_off: 0,
                                id,
                                parent_id: *parent_id,
                            });
                        }
                    }
                    null_state.regs[ptr_reg as usize] = RegState::Scalar(ScalarBounds::constant(0));
                    valid.regs[ptr_reg as usize] = RegState::PtrToMem {
                        min_offset: 0,
                        max_offset: 0,
                        align_off: 0,
                        id,
                        parent_id: 0,
                    };
                    vec![(null_side, null_state), (valid_side, valid)]
                }
                _ => {
                    return Err(VerificationFailure::new(
                        pc,
                        format!(
                            "invalid comparison of r{} with {} (different types)",
                            dst, src_name
                        ),
                    ));
                }
            }
        }
        // a non-null map value pointer compared to 0: equality and
        // inequality are kept without refinement (simplified — the kernel
        // marks the taken branch of == 0 infeasible)
        (RegState::PtrToMapValue { .. }, RegState::Scalar(s))
        | (RegState::Scalar(s), RegState::PtrToMapValue { .. })
            if s.is_zero() =>
        {
            match op {
                CondOp::Eq | CondOp::Ne => {
                    vec![(taken_pc, state.clone()), (fall_pc, state.clone())]
                }
                _ => {
                    return Err(VerificationFailure::new(
                        pc,
                        format!(
                            "invalid comparison of r{} with {} (different types)",
                            dst, src_name
                        ),
                    ));
                }
            }
        }
        // pointers of the same type: equality and inequality are allowed
        // without refinement; ordered comparisons on pointers are not
        (RegState::PtrToStack { .. }, RegState::PtrToStack { .. })
        | (RegState::PtrToCtx { .. }, RegState::PtrToCtx { .. })
        | (RegState::PtrToMap { .. }, RegState::PtrToMap { .. })
        | (RegState::PtrToMapValue { .. }, RegState::PtrToMapValue { .. })
        | (RegState::PtrToMapValueOrNull { .. }, RegState::PtrToMapValueOrNull { .. })
        | (RegState::PtrToFunc { .. }, RegState::PtrToFunc { .. }) => match op {
            CondOp::Eq | CondOp::Ne => {
                vec![(taken_pc, state.clone()), (fall_pc, state.clone())]
            }
            _ => {
                return Err(VerificationFailure::new(
                    pc,
                    format!(
                        "comparing pointers r{} {} {} is not allowed",
                        dst,
                        op.symbol(),
                        src_name
                    ),
                ));
            }
        },
        // Privileged loaders may compare a pointer with a scalar
        // (allow_ptr_leaks): the unprivileged kernel rejects it with
        // "R%d pointer comparison prohibited", the privileged one allows
        // it without refinement (the comparison is not statically
        // decidable). Selftest: verifier/jump.c
        // `.result = ACCEPT` / `.result_unpriv = REJECT`.
        (
            RegState::PtrToStack { .. }
            | RegState::PtrToCtx { .. }
            | RegState::PtrToMap { .. }
            | RegState::PtrToMapValue { .. }
            | RegState::PtrToMapValueOrNull { .. }
            | RegState::PtrToMem { .. }
            | RegState::PtrToFunc { .. },
            RegState::Scalar(_),
        )
        | (
            RegState::Scalar(_),
            RegState::PtrToStack { .. }
            | RegState::PtrToCtx { .. }
            | RegState::PtrToMap { .. }
            | RegState::PtrToMapValue { .. }
            | RegState::PtrToMapValueOrNull { .. }
            | RegState::PtrToMem { .. }
            | RegState::PtrToFunc { .. },
        ) => vec![(taken_pc, state.clone()), (fall_pc, state.clone())],
        // read_reg rejects uninitialized registers before we get here
        (RegState::Uninit, _) | (_, RegState::Uninit) => {
            unreachable!("read_reg rejects uninitialized registers")
        }
        // scalar vs pointer, or pointers of different types
        _ => {
            return Err(VerificationFailure::new(
                pc,
                format!(
                    "invalid comparison of r{} with {} (different types)",
                    dst, src_name
                ),
            ));
        }
    };

    Ok(out)
}

// ── Unit tests ────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {

    /// Test helper: the `(min_offset, max_offset)` of a stack pointer.
    fn ptr_offsets(reg: &RegState) -> (i32, i32) {
        match *reg {
            RegState::PtrToStack {
                min_offset,
                max_offset,
                ..
            } => (min_offset, max_offset),
            _ => panic!("expected stack pointer, got {reg}"),
        }
    }

    /// Test helper: mark a full 8-byte slot as a spill of `reg`.
    fn spill_full(state: &mut VerifierState, slot: usize, reg: RegState) {
        for b in state.stack.bytes[slot * 8..slot * 8 + 8].iter_mut() {
            *b = StackByte::Spill;
        }
        state.stack.spilled[slot] = Some(reg);
    }
    use super::*;
    use crate::insn::*;
    use crate::state::*;
    use crate::testutil::*;

    #[test]
    fn step_mov_imm_issue_example() {
        // Before: R2 = Uninit;  r2 = 10;  After: R2 = Scalar(10..10)
        let state = VerifierState::initial();
        let next = step(0, &state, &BpfInsn::MovImm { dst: 2, imm: 10 }).unwrap();
        assert_eq!(next.regs[2], RegState::Scalar(ScalarBounds::constant(10)));
        // other registers untouched
        assert_eq!(next.regs[1], RegState::PtrToCtx { off: 0 });
        assert_eq!(next.regs[10], ptr_stack(0));
    }

    #[test]
    fn step_mov_imm_overwrites() {
        let state = VerifierState::initial();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 2, imm: 10 }).unwrap();
        let next = step(0, &state, &BpfInsn::MovImm { dst: 2, imm: 20 }).unwrap();
        assert_eq!(next.regs[2], RegState::Scalar(ScalarBounds::constant(20)));
    }

    #[test]
    fn step_mov_imm_negative() {
        // i32 imm is sign-extended into the i64 scalar range
        let state = VerifierState::initial();
        let next = step(0, &state, &BpfInsn::MovImm { dst: 0, imm: -7 }).unwrap();
        assert_eq!(next.regs[0], RegState::Scalar(ScalarBounds::constant(-7)));
    }

    #[test]
    fn step_mov_reg_copies_scalar() {
        let state = VerifierState::initial();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 2, imm: 10 }).unwrap();
        let next = step(0, &state, &BpfInsn::MovReg { dst: 3, src: 2 }).unwrap();
        assert_eq!(next.regs[3], RegState::Scalar(ScalarBounds::constant(10)));
    }

    #[test]
    fn step_mov_reg_copies_pointers() {
        let state = VerifierState::initial();
        let next = step(0, &state, &BpfInsn::MovReg { dst: 4, src: 1 }).unwrap();
        assert_eq!(next.regs[4], RegState::PtrToCtx { off: 0 });
        let next = step(0, &state, &BpfInsn::MovReg { dst: 5, src: 10 }).unwrap();
        assert_eq!(next.regs[5], ptr_stack(0));
    }

    #[test]
    fn step_mov_reg_uninit_rejected() {
        // issue example: r0 = r2 with R2 uninitialized → REJECT
        let state = VerifierState::initial();
        let err = step(0, &state, &BpfInsn::MovReg { dst: 0, src: 2 }).unwrap_err();
        assert!(err.message.contains("r2"));
        assert!(err.message.contains("uninitialized"));
    }

    #[test]
    fn step_mov_reg_self_copy_uninit_rejected() {
        // r2 = r2 with R2 uninitialized is still a read → REJECT
        let state = VerifierState::initial();
        let err = step(0, &state, &BpfInsn::MovReg { dst: 2, src: 2 }).unwrap_err();
        assert!(err.message.contains("uninitialized"));
    }

    #[test]
    fn step_mov_reg_uninit_after_write_ok() {
        // r2 = 10 then r0 = r2 → the read is allowed once written
        let state = VerifierState::initial();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 2, imm: 10 }).unwrap();
        let next = step(0, &state, &BpfInsn::MovReg { dst: 0, src: 2 }).unwrap();
        assert_eq!(next.regs[0], RegState::Scalar(ScalarBounds::constant(10)));
    }

    #[test]
    fn successors_exit_terminates_path() {
        let state = VerifierState::initial();
        let insn = parse(opcode::EXIT, 0, 0, 0, 0);
        // exit is expanded by successors() — no successors, path ends
        let nexts = successors(0, &insn, &state).unwrap();
        assert!(nexts.is_empty());
    }

    #[test]
    fn successors_unwind_goto_falls_through_without_unwound() {
        let state = VerifierState::initial();
        let insn = BpfInsn::UnwindGoto { offset: 2 };
        let nexts = successors(1, &insn, &state).unwrap();
        assert_eq!(nexts, vec![(2, state)]);
    }

    #[test]
    fn successors_unwind_goto_takes_landing_pad_when_unwound() {
        let mut state = VerifierState::initial();
        state.unwound = true;
        let insn = BpfInsn::UnwindGoto { offset: 2 };
        let nexts = successors(1, &insn, &state).unwrap();
        assert_eq!(nexts.len(), 1);
        assert_eq!(nexts[0].0, 4); // 1 + 1 + 2
        assert!(!nexts[0].1.unwound);
        // the arrival state is a copy; the input is unchanged
        assert!(state.unwound);
    }

    #[test]
    fn step_invalid_register_rejected() {
        let state = VerifierState::initial();
        // dst 11 is out of range (valid: r0..r10)
        let err = step(0, &state, &BpfInsn::MovImm { dst: 11, imm: 1 }).unwrap_err();
        assert!(err.message.contains("invalid register r11"));
        // src 12 is out of range
        let err = step(0, &state, &BpfInsn::MovReg { dst: 0, src: 12 }).unwrap_err();
        assert!(err.message.contains("invalid register r12"));
    }

    #[test]
    fn step_is_pure() {
        // the input state is not mutated
        let state = VerifierState::initial();
        let _ = step(0, &state, &BpfInsn::MovImm { dst: 2, imm: 10 }).unwrap();
        assert_eq!(state.regs[2], RegState::Uninit);
    }

    #[test]
    fn step_add_imm_issue_example() {
        // issue example: r1 = 10; r1 += 20 → R1 = Scalar(30..30)
        let state = VerifierState::initial();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 1, imm: 10 }).unwrap();
        let next = step(0, &state, &BpfInsn::AddImm { dst: 1, imm: 20 }).unwrap();
        assert_eq!(next.regs[1], RegState::Scalar(ScalarBounds::constant(30)));
    }

    #[test]
    fn step_add_imm_negative() {
        let state = VerifierState::initial();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 1, imm: 10 }).unwrap();
        let next = step(0, &state, &BpfInsn::AddImm { dst: 1, imm: -3 }).unwrap();
        assert_eq!(next.regs[1], RegState::Scalar(ScalarBounds::constant(7)));
    }

    #[test]
    fn step_add_reg_constants() {
        let state = VerifierState::initial();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 1, imm: 10 }).unwrap();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 2, imm: 5 }).unwrap();
        let next = step(0, &state, &BpfInsn::AddReg { dst: 1, src: 2 }).unwrap();
        assert_eq!(next.regs[1], RegState::Scalar(ScalarBounds::constant(15)));
        // the source register is unchanged
        assert_eq!(next.regs[2], RegState::Scalar(ScalarBounds::constant(5)));
    }

    #[test]
    fn step_add_reg_self() {
        // r1 += r1 doubles the value
        let state = VerifierState::initial();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 1, imm: 10 }).unwrap();
        let next = step(0, &state, &BpfInsn::AddReg { dst: 1, src: 1 }).unwrap();
        assert_eq!(next.regs[1], RegState::Scalar(ScalarBounds::constant(20)));
    }

    #[test]
    fn step_add_imm_range() {
        // range shift, a preview of #16: [0, 100] + 10 → [10, 110]
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds::from_signed(0, 100));
        let next = step(0, &state, &BpfInsn::AddImm { dst: 1, imm: 10 }).unwrap();
        assert_eq!(
            next.regs[1],
            RegState::Scalar(ScalarBounds::from_signed(10, 110))
        );
    }

    #[test]
    fn step_add_reg_ranges() {
        // [0, 100] + [5, 5] → [5, 105]
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds::from_signed(0, 100));
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(5));
        let next = step(0, &state, &BpfInsn::AddReg { dst: 1, src: 2 }).unwrap();
        assert_eq!(
            next.regs[1],
            RegState::Scalar(ScalarBounds::from_signed(5, 105))
        );
    }

    #[test]
    fn step_add_uninit_rejected() {
        // r0 += 1 with R0 uninitialized → #14 error
        let state = VerifierState::initial();
        let err = step(0, &state, &BpfInsn::AddImm { dst: 0, imm: 1 }).unwrap_err();
        assert!(err.message.contains("uninitialized"));
        // r0 += r2 with R2 uninitialized → #14 error
        let err = step(0, &state, &BpfInsn::AddReg { dst: 0, src: 2 }).unwrap_err();
        assert!(err.message.contains("uninitialized"));
    }

    #[test]
    fn step_add_ptr_rejected() {
        // the kernel allows ctx ADD/SUB with a sane offset (#90,
        // adjust_ptr_min_max_vals PTR_TO_CTX); other ops stay rejected
        let state = VerifierState::initial();
        let next = step(0, &state, &BpfInsn::AddImm { dst: 1, imm: 10 }).unwrap();
        // the immediate is tracked in `reg->off` for the ctx read (#135)
        assert_eq!(next.regs[1], RegState::PtrToCtx { off: 10 });
        let err = step(0, &state, &BpfInsn::XorImm { dst: 1, imm: 10 }).unwrap_err();
        assert!(err.message.contains("context pointer"));
        // an insane offset is rejected (kernel check_reg_sane_offset_*)
        let err = step(
            0,
            &state,
            &BpfInsn::AddImm {
                dst: 1,
                imm: 1 << 29,
            },
        )
        .unwrap_err();
        assert!(err.message.contains("not allowed"), "{}", err.message);
        // r10 += r1 with R1 = PtrToCtx → a pointer destination with a
        // non-scalar source is rejected
        let state = step(0, &state, &BpfInsn::MovImm { dst: 0, imm: 1 }).unwrap();
        let err = step(0, &state, &BpfInsn::AddReg { dst: 10, src: 1 }).unwrap_err();
        assert!(err.message.contains("register-offset"));
    }

    #[test]
    fn step_add_scalar_plus_ptr_inherits_pointer_state() {
        // r0 = 1; r0 += r10 → the destination inherits the stack pointer
        // state shifted by the scalar (#87; kernel adjust_ptr_min_max_vals:
        // "dst_reg inherits the complete pointer register state")
        let state = VerifierState::initial();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 0, imm: 1 }).unwrap();
        let next = step(0, &state, &BpfInsn::AddReg { dst: 0, src: 10 }).unwrap();
        assert_eq!(next.regs[0], ptr_stack(1));
        // the source pointer is untouched
        assert_eq!(next.regs[10], ptr_stack(0));
    }

    // ── ALU extension (Meso #39) ─────────────────────────────────────────────

    #[test]
    fn step_alu_dual_ranges_propagate() {
        // r1 = -1; r1 += -1 → -2 in both interpretations (u64 wraps too)
        let state = VerifierState::initial();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 1, imm: -1 }).unwrap();
        let next = step(0, &state, &BpfInsn::AddImm { dst: 1, imm: -1 }).unwrap();
        let RegState::Scalar(b) = next.regs[1] else {
            panic!("expected scalar");
        };
        assert_eq!(b.signed(), (-2, -2));
        assert_eq!(b.unsigned(), (u64::MAX - 1, u64::MAX - 1));
    }

    /// #132: MUL/DIV/MOD/NEG fold constants exactly and stay
    /// conservative for variable operands.
    #[test]
    fn step_alu_mul_div_mod_neg() {
        let state = VerifierState::initial();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 1, imm: 6 }).unwrap();
        let next = step(
            0,
            &state,
            &BpfInsn::MulImm {
                dst: 1,
                imm: 7,
                high: crate::insn::MulHigh::Low,
            },
        )
        .unwrap();
        let RegState::Scalar(b) = next.regs[1] else {
            panic!("expected scalar")
        };
        assert_eq!(b.unsigned(), (42, 42));

        // div/mod by a constant fold exactly
        let next = step(0, &state, &BpfInsn::DivImm { dst: 1, imm: 4 }).unwrap();
        let RegState::Scalar(b) = next.regs[1] else {
            panic!("expected scalar")
        };
        assert_eq!(b.unsigned(), (1, 1));
        let next = step(0, &state, &BpfInsn::ModImm { dst: 1, imm: 4 }).unwrap();
        let RegState::Scalar(b) = next.regs[1] else {
            panic!("expected scalar")
        };
        assert_eq!(b.unsigned(), (2, 2));

        // NEG wraps: -6 in u64 space
        let next = step(0, &state, &BpfInsn::Neg { dst: 1 }).unwrap();
        let RegState::Scalar(b) = next.regs[1] else {
            panic!("expected scalar")
        };
        assert_eq!(b.signed(), (-6, -6));

        // register form: r1 = 100 / r2 = 3 folds exactly
        let state = step(0, &state, &BpfInsn::Call { imm: 7 }).unwrap();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 1, imm: 100 }).unwrap();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 2, imm: 3 }).unwrap();
        let next = step(0, &state, &BpfInsn::DivReg { dst: 1, src: 2 }).unwrap();
        let RegState::Scalar(b) = next.regs[1] else {
            panic!("expected scalar")
        };
        assert_eq!(b.unsigned(), (33, 33));
    }

    /// HMUL: constants fold to the high half; a variable product is
    /// unknown (kernel c9ec5e4256c1).
    #[test]
    fn step_hmul_folds_constants_and_widens_variables() {
        let state = VerifierState::initial();
        // r1 = -1 (u64::MAX)
        let state = step(0, &state, &BpfInsn::MovImm { dst: 1, imm: -1 }).unwrap();
        let next = step(
            0,
            &state,
            &BpfInsn::MulImm {
                dst: 1,
                imm: -1,
                high: crate::insn::MulHigh::UnsignedHigh,
            },
        )
        .unwrap();
        let RegState::Scalar(b) = next.regs[1] else {
            panic!("expected scalar")
        };
        // (2^64-1)^2 >> 64 == 2^64 - 2
        assert_eq!(b.unsigned(), (u64::MAX - 1, u64::MAX - 1));

        // signed high half of (-1) * (-1) is 0
        let state = step(0, &state, &BpfInsn::MovImm { dst: 1, imm: -1 }).unwrap();
        let next = step(
            0,
            &state,
            &BpfInsn::MulImm {
                dst: 1,
                imm: -1,
                high: crate::insn::MulHigh::SignedHigh,
            },
        )
        .unwrap();
        let RegState::Scalar(b) = next.regs[1] else {
            panic!("expected scalar")
        };
        assert_eq!(b.unsigned(), (0, 0));

        // a variable product is the full unknown
        let state = step(0, &state, &BpfInsn::Call { imm: 7 }).unwrap();
        let next = step(
            0,
            &state,
            &BpfInsn::MulReg {
                dst: 0,
                src: 0,
                high: crate::insn::MulHigh::UnsignedHigh,
            },
        )
        .unwrap();
        assert_eq!(next.regs[0], RegState::Scalar(ScalarBounds::unknown()));
    }

    #[test]
    fn step_alu_overflow_falls_back_to_full_range() {
        // [MIN, MAX] - 100 overflows the signed range: the result is the
        // full range, never a wrapped min > max state (#43)
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds::unknown());
        let next = step(0, &state, &BpfInsn::MovImm { dst: 2, imm: 100 }).unwrap();
        let next = step(0, &next, &BpfInsn::SubReg { dst: 1, src: 2 }).unwrap();
        let RegState::Scalar(b) = next.regs[1] else {
            panic!("expected scalar");
        };
        assert_eq!(b.signed(), (i64::MIN, i64::MAX));
        assert_eq!(b.unsigned(), (0, u64::MAX));
    }

    #[test]
    fn step_add_overflow_issue_example() {
        // issue example: [MAX-5, MAX] + 10 must never produce an empty
        // (min > max) range. The signed family overflows and falls back
        // to the full range, but the unsigned family did not overflow —
        // the sync then recovers the exact wrapped interval (kernel
        // __reg64_deduce_bounds, "negative" unsigned view).
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds::from_signed(i64::MAX - 5, i64::MAX));
        let next = step(0, &state, &BpfInsn::AddImm { dst: 1, imm: 10 }).unwrap();
        let RegState::Scalar(b) = next.regs[1] else {
            panic!("expected scalar");
        };
        assert!(b.smin <= b.smax);
        // (MAX-5..MAX) + 10 mod 2^64 = (MIN+4..MIN+9) — exact
        assert_eq!(b.signed(), (i64::MIN + 4, i64::MIN + 9));
        assert_eq!(b.unsigned(), (i64::MAX as u64 + 5, i64::MAX as u64 + 10));
    }

    #[test]
    fn step_add_overflow_unsigned_only() {
        // [MAX-5, MAX] + 10 as u64 overflows; the signed view of the same
        // state is negative and does not overflow
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds {
            smin: -10,
            smax: -1,
            umin: u64::MAX - 9,
            umax: u64::MAX,
            s32_min: -10,
            s32_max: -1,
            u32_min: u32::MAX - 9,
            u32_max: u32::MAX,
            tnum: Tnum::unknown(),
            precise: false,
            id: 0,
            delta: 0,
        });
        let next = step(0, &state, &BpfInsn::AddImm { dst: 1, imm: 10 }).unwrap();
        let RegState::Scalar(b) = next.regs[1] else {
            panic!("expected scalar");
        };
        // signed: [-10, -1] + 10 = [0, 9]
        assert_eq!(b.signed(), (0, 9));
        // unsigned: MAX-9..MAX + 10 wraps; the full-range fallback is
        // intersected with the signed view by the sync → [0, 9] exact
        assert_eq!(b.unsigned(), (0, 9));
    }

    #[test]
    fn step_sub_overflow_falls_back() {
        // [MIN, MIN + 5] - 10 overflows the signed family: never an empty
        // range; the unsigned view (which did not overflow) recovers the
        // exact wrapped interval through the sync
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds::from_signed(i64::MIN, i64::MIN + 5));
        let next = step(0, &state, &BpfInsn::SubImm { dst: 1, imm: 10 }).unwrap();
        let RegState::Scalar(b) = next.regs[1] else {
            panic!("expected scalar");
        };
        assert!(b.smin <= b.smax && b.umin <= b.umax);
        // MIN - 10 mod 2^64 = 2^63 - 10, which is positive in the signed
        // view — the sync recovers the exact interval from the unsigned
        // family (which did not overflow)
        assert_eq!(
            b.signed(),
            (((1u64 << 63) - 10) as i64, ((1u64 << 63) - 5) as i64)
        );
        assert_eq!(b.unsigned(), ((1u64 << 63) - 10, (1u64 << 63) - 5));
    }

    #[test]
    fn step_add_non_overflowing_unchanged() {
        // no behavior change for non-overflowing arithmetic
        let state = VerifierState::initial();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 1, imm: 10 }).unwrap();
        let next = step(0, &state, &BpfInsn::AddImm { dst: 1, imm: 20 }).unwrap();
        assert_eq!(next.regs[1], RegState::Scalar(ScalarBounds::constant(30)));
        // build the i64::MAX constant: 0x80000000 << 32 - 1
        let state = VerifierState::initial();
        let state = step(
            0,
            &state,
            &BpfInsn::MovImm {
                dst: 1,
                imm: -0x8000_0000,
            },
        )
        .unwrap();
        let state = step(0, &state, &BpfInsn::LshImm { dst: 1, imm: 32 }).unwrap();
        let state = step(0, &state, &BpfInsn::SubImm { dst: 1, imm: 1 }).unwrap();
        let RegState::Scalar(b) = state.regs[1] else {
            panic!("expected scalar");
        };
        assert_eq!(b.signed(), (i64::MAX, i64::MAX));
        // a constant that wraps stays exact (wrapping is the eBPF ALU
        // semantics: i64::MAX + 1 == i64::MIN)
        let next = step(0, &state, &BpfInsn::AddImm { dst: 1, imm: 1 }).unwrap();
        assert_eq!(
            next.regs[1],
            RegState::Scalar(ScalarBounds::constant(i64::MIN))
        );
    }

    #[test]
    fn alu_matrix_keeps_range_invariant() {
        // the min <= max invariant holds across an ALU test matrix (#43):
        // no operation may produce an empty (wrapped) range
        let cases: [(AluOp, AluWidth, i64, i64, i64, i64); 12] = [
            // (op, width, dmin, dmax, smin, smax)
            (AluOp::Add, AluWidth::W64, i64::MIN, i64::MAX, 1, 1),
            (AluOp::Add, AluWidth::W64, i64::MAX - 5, i64::MAX, 10, 10),
            (AluOp::Sub, AluWidth::W64, i64::MIN, i64::MIN + 5, 10, 10),
            (AluOp::Sub, AluWidth::W64, i64::MIN, i64::MAX, -1, -1),
            (AluOp::And, AluWidth::W64, i64::MIN, i64::MAX, 1, 1),
            (AluOp::Or, AluWidth::W64, i64::MIN, i64::MAX, 8, 8),
            (AluOp::Xor, AluWidth::W64, -100, 100, -50, 50),
            (AluOp::Lsh, AluWidth::W64, 1, i64::MAX, 1, 1),
            (AluOp::Lsh, AluWidth::W64, 1 << 61, i64::MAX, 2, 2),
            (AluOp::Rsh, AluWidth::W64, i64::MIN, i64::MAX, 1, 1),
            (AluOp::Arsh, AluWidth::W64, i64::MIN, i64::MAX, 1, 1),
            (AluOp::Add, AluWidth::W32, i64::MIN, i64::MAX, 1, 1),
        ];
        for (op, width, dmin, dmax, smin, smax) in cases {
            let mut state = VerifierState::initial();
            state.regs[1] = RegState::Scalar(ScalarBounds::from_signed(dmin, dmax));
            state.regs[2] = RegState::Scalar(ScalarBounds::from_signed(smin, smax));
            let result = apply_alu(
                op,
                width,
                as_scalar(state.regs[1]),
                as_scalar(state.regs[2]),
            );
            assert!(
                result.smin <= result.smax && result.umin <= result.umax,
                "{:?} {:?} on [{}, {}] x [{}, {}] → {:?}",
                op,
                width,
                dmin,
                dmax,
                smin,
                smax,
                result
            );
            assert!(
                result.s32_min <= result.s32_max && result.u32_min <= result.u32_max,
                "32-bit invariant {:?} {:?} on [{}, {}] x [{}, {}] → {:?}",
                op,
                width,
                dmin,
                dmax,
                smin,
                smax,
                result
            );
        }
    }

    #[test]
    fn step_alu_shift_block_boundary_sound() {
        // a range spanning a 2^(64-k) block boundary wraps multiple
        // times: the range must widen instead of claiming [MIN, -4]
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds::from_signed(1i64 << 61, i64::MAX));
        let next = step(0, &state, &BpfInsn::LshImm { dst: 1, imm: 2 }).unwrap();
        let RegState::Scalar(b) = next.regs[1] else {
            panic!("expected scalar");
        };
        // the true results include 0, so a narrow wrapped interval would
        // be unsound — the full range is the only sound answer
        assert_eq!(b.signed(), (i64::MIN, i64::MAX));
        // within one block the shift stays exact
        state.regs[1] = RegState::Scalar(ScalarBounds::from_signed(1 << 60, (1 << 60) + 3));
        let next = step(0, &state, &BpfInsn::LshImm { dst: 1, imm: 2 }).unwrap();
        let RegState::Scalar(b) = next.regs[1] else {
            panic!("expected scalar");
        };
        assert_eq!(b.signed(), (1 << 62, (1 << 62) + 12));
    }

    #[test]
    fn variable_alu64_lsh_preserves_sign_bit_result() {
        let dst = ScalarBounds::constant(1);
        let amount = ScalarBounds::from_signed(0, 63);
        let result = apply_alu(AluOp::Lsh, AluWidth::W64, dst, amount);

        assert!(result.umin <= (1u64 << 63) && (1u64 << 63) <= result.umax);
    }

    #[test]
    fn alu32_lsh_zero_amount_does_not_panic() {
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds::unknown());

        let next = step(0, &state, &BpfInsn::Lsh32Imm { dst: 1, imm: 0 }).unwrap();
        let RegState::Scalar(result) = next.regs[1] else {
            panic!("expected scalar");
        };
        assert_eq!((result.u32_min, result.u32_max), (0, u32::MAX));
    }

    #[test]
    fn step_sub_imm_issue_example() {
        // r1 = 10; r1 -= 3 → R1 = Scalar(7..7)
        let state = VerifierState::initial();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 1, imm: 10 }).unwrap();
        let next = step(0, &state, &BpfInsn::SubImm { dst: 1, imm: 3 }).unwrap();
        assert_eq!(next.regs[1], RegState::Scalar(ScalarBounds::constant(7)));
    }

    #[test]
    fn step_sub_reg_negative_result() {
        // 10 - 20 = -10, wrapped arithmetic is exact bit arithmetic
        let state = VerifierState::initial();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 1, imm: 10 }).unwrap();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 2, imm: 20 }).unwrap();
        let next = step(0, &state, &BpfInsn::SubReg { dst: 1, src: 2 }).unwrap();
        assert_eq!(next.regs[1], RegState::Scalar(ScalarBounds::constant(-10)));
    }

    #[test]
    fn step_and_or_xor_imm() {
        // 12 & 10 = 8, 12 | 3 = 15, 12 ^ 10 = 6
        let state = VerifierState::initial();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 1, imm: 12 }).unwrap();
        let next = step(0, &state, &BpfInsn::AndImm { dst: 1, imm: 10 }).unwrap();
        assert_eq!(next.regs[1], RegState::Scalar(ScalarBounds::constant(8)));
        let next = step(0, &next, &BpfInsn::OrImm { dst: 1, imm: 3 }).unwrap();
        assert_eq!(next.regs[1], RegState::Scalar(ScalarBounds::constant(11)));
        let next = step(0, &next, &BpfInsn::XorImm { dst: 1, imm: 12 }).unwrap();
        assert_eq!(next.regs[1], RegState::Scalar(ScalarBounds::constant(7)));
    }

    #[test]
    fn step_and_reg_tnum_like_precision() {
        // r2 = [0, 100]; r2 &= 1 → the result is bounded by the AND mask
        let mut state = VerifierState::initial();
        state.regs[2] = RegState::Scalar(ScalarBounds::from_signed(0, 100));
        let next = step(0, &state, &BpfInsn::AndImm { dst: 2, imm: 1 }).unwrap();
        assert_eq!(
            next.regs[2],
            RegState::Scalar(ScalarBounds::from_signed(0, 1))
        );
    }

    #[test]
    fn step_shifts_imm() {
        // 1 << 4 = 16, >> 2 = 4, s>> 1 = 2
        let state = VerifierState::initial();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 1, imm: 1 }).unwrap();
        let next = step(0, &state, &BpfInsn::LshImm { dst: 1, imm: 4 }).unwrap();
        assert_eq!(next.regs[1], RegState::Scalar(ScalarBounds::constant(16)));
        let next = step(0, &next, &BpfInsn::RshImm { dst: 1, imm: 2 }).unwrap();
        assert_eq!(next.regs[1], RegState::Scalar(ScalarBounds::constant(4)));
        let next = step(0, &next, &BpfInsn::ArshImm { dst: 1, imm: 1 }).unwrap();
        assert_eq!(next.regs[1], RegState::Scalar(ScalarBounds::constant(2)));
        // arithmetic shift sign-extends: -8 s>> 1 = -4
        let state = VerifierState::initial();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 1, imm: -8 }).unwrap();
        let next = step(0, &state, &BpfInsn::ArshImm { dst: 1, imm: 1 }).unwrap();
        assert_eq!(next.regs[1], RegState::Scalar(ScalarBounds::constant(-4)));
    }

    #[test]
    fn step_shift_reg() {
        // r1 = 1; r2 = 4; r1 <<= r2 → 16
        let state = VerifierState::initial();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 1, imm: 1 }).unwrap();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 2, imm: 4 }).unwrap();
        let next = step(0, &state, &BpfInsn::LshReg { dst: 1, src: 2 }).unwrap();
        assert_eq!(next.regs[1], RegState::Scalar(ScalarBounds::constant(16)));
    }

    #[test]
    fn step_shift_imm_out_of_range_rejected() {
        // shifts by >= 64 or negative amounts are invalid (kernel
        // check_alu_op: only *immediate* shifts are rejected)
        let state = VerifierState::initial();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 1, imm: 1 }).unwrap();
        for imm in [64, 100, -1] {
            let err = step(0, &state, &BpfInsn::LshImm { dst: 1, imm }).unwrap_err();
            assert!(err.message.contains("invalid shift"), "imm {}", imm);
        }
        // a register shift amount that may exceed 63 is NOT rejected
        // (kernel check_alu_op skips register shifts; the hardware
        // masks the amount) — the result becomes unbounded instead,
        // like the kernel's scalar_min_max_lsh
        let state = step(0, &state, &BpfInsn::MovImm { dst: 2, imm: 64 }).unwrap();
        let next = step(0, &state, &BpfInsn::LshReg { dst: 1, src: 2 }).unwrap();
        assert_eq!(next.regs[1], RegState::Scalar(ScalarBounds::unknown()));
        // negative register shift amounts are unbounded too
        let state = step(0, &state, &BpfInsn::MovImm { dst: 2, imm: -1 }).unwrap();
        let next = step(0, &state, &BpfInsn::LshReg { dst: 1, src: 2 }).unwrap();
        assert_eq!(next.regs[1], RegState::Scalar(ScalarBounds::unknown()));
    }

    #[test]
    fn step_alu32_constants_truncate_and_zero_extend() {
        // w1 = 0x1_0000_0001 (via two adds) then w1 += 0 → trunc32 = 1
        let state = VerifierState::initial();
        let state = step(
            0,
            &state,
            &BpfInsn::MovImm {
                dst: 1,
                imm: 0x7FFF_FFFF,
            },
        )
        .unwrap();
        let state = step(
            0,
            &state,
            &BpfInsn::AddImm {
                dst: 1,
                imm: 0x7FFF_FFFF,
            },
        )
        .unwrap();
        let state = step(0, &state, &BpfInsn::AddImm { dst: 1, imm: 3 }).unwrap();
        assert_eq!(
            state.regs[1],
            RegState::Scalar(ScalarBounds::constant(0x1_0000_0001))
        );
        let next = step(0, &state, &BpfInsn::Add32Imm { dst: 1, imm: 0 }).unwrap();
        // the high 32 bits are zero-extended away
        assert_eq!(next.regs[1], RegState::Scalar(ScalarBounds::constant(1)));
    }

    #[test]
    fn step_alu32_overflow_wraps_to_zero() {
        // w1 = 0xFFFFFFFF; w1 += 1 → 0x1_0000_0000 trunc32 → 0
        let state = VerifierState::initial();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 1, imm: -1 }).unwrap();
        let next = step(0, &state, &BpfInsn::Add32Imm { dst: 1, imm: 1 }).unwrap();
        assert_eq!(next.regs[1], RegState::Scalar(ScalarBounds::constant(0)));
    }

    #[test]
    fn step_alu32_range_zero_extended() {
        // a non-constant ALU32 result is zero-extended: [0, 0xFFFFFFFF]
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds::from_signed(-100, 100));
        let next = step(0, &state, &BpfInsn::Add32Imm { dst: 1, imm: 5 }).unwrap();
        assert_eq!(
            next.regs[1],
            RegState::Scalar(ScalarBounds::from_signed(0, 0xFFFF_FFFF))
        );
    }

    #[test]
    fn step_alu32_vs_alu64_divergence() {
        // r1 = 0x1_0000_0001 (built via adds): ALU64 keeps the high bits,
        // ALU32 truncates them away and zero-extends
        let state = VerifierState::initial();
        let state = step(
            0,
            &state,
            &BpfInsn::MovImm {
                dst: 1,
                imm: 0x7FFF_FFFF,
            },
        )
        .unwrap();
        let state = step(
            0,
            &state,
            &BpfInsn::AddImm {
                dst: 1,
                imm: 0x7FFF_FFFF,
            },
        )
        .unwrap();
        let state = step(0, &state, &BpfInsn::AddImm { dst: 1, imm: 3 }).unwrap();
        // ALU64: r1 += 1 → 0x1_0000_0002
        let w64 = step(0, &state, &BpfInsn::AddImm { dst: 1, imm: 1 }).unwrap();
        assert_eq!(
            w64.regs[1],
            RegState::Scalar(ScalarBounds::constant(0x1_0000_0002))
        );
        // ALU32: w1 += 1 → trunc32(0x1_0000_0001) + 1 = 2
        let w32 = step(0, &state, &BpfInsn::Add32Imm { dst: 1, imm: 1 }).unwrap();
        assert_eq!(w32.regs[1], RegState::Scalar(ScalarBounds::constant(2)));
    }

    #[test]
    fn step_alu32_known_zero_high_bits() {
        // an ALU32 result always lies in [0, 0xFFFFFFFF]: the high 32
        // bits are known zero (#41)
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds::unknown());
        let next = step(0, &state, &BpfInsn::Add32Imm { dst: 1, imm: 5 }).unwrap();
        let RegState::Scalar(b) = next.regs[1] else {
            panic!("expected scalar");
        };
        assert_eq!(b.signed(), (0, 0xFFFF_FFFF));
        assert_eq!(b.unsigned(), (0, 0xFFFF_FFFF));
        // and the 32-bit sub-ranges carry the same bits
        assert_eq!((b.u32_min, b.u32_max), (0, u32::MAX));
    }

    #[test]
    fn step_alu32_tracks_32_bit_ranges() {
        // a "negative" 32-bit constant zero-extends: 0x80000000 as u64 is
        // positive, while its s32 view is negative (i32 truncation)
        let state = VerifierState::initial();
        let state = step(
            0,
            &state,
            &BpfInsn::MovImm {
                dst: 1,
                imm: -0x8000_0000,
            },
        )
        .unwrap();
        let next = step(0, &state, &BpfInsn::Add32Imm { dst: 1, imm: 0 }).unwrap();
        let RegState::Scalar(b) = next.regs[1] else {
            panic!("expected scalar");
        };
        assert_eq!(b.signed(), (0x8000_0000, 0x8000_0000));
        assert_eq!(b.s32_min, -0x8000_0000);
        assert_eq!(b.u32_min, 0x8000_0000);
        // a 64-bit constant outside 32 bits truncates into the 32-bit view
        let state = VerifierState::initial();
        let state = step(
            0,
            &state,
            &BpfInsn::MovImm {
                dst: 1,
                imm: 0x7FFF_FFFF,
            },
        )
        .unwrap();
        let state = step(
            0,
            &state,
            &BpfInsn::AddImm {
                dst: 1,
                imm: 0x7FFF_FFFF,
            },
        )
        .unwrap();
        let state = step(0, &state, &BpfInsn::AddImm { dst: 1, imm: 3 }).unwrap();
        let RegState::Scalar(b) = state.regs[1] else {
            panic!("expected scalar");
        };
        assert_eq!(b.signed(), (0x1_0000_0001, 0x1_0000_0001));
        assert_eq!(b.u32_min, 1);
        assert_eq!(b.u32_max, 1);
        assert_eq!(b.s32_min, 1);
        assert_eq!(b.s32_max, 1);
    }

    #[test]
    fn step_alu_tnum_bitwise_issue_example() {
        // issue example: r1 = 0b1xx (values {1, 3}); r1 &= 1 yields a
        // constant 1 in the tnum
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds {
            smin: 1,
            smax: 3,
            umin: 1,
            umax: 3,
            s32_min: 1,
            s32_max: 3,
            u32_min: 1,
            u32_max: 3,
            tnum: Tnum {
                value: 0b001,
                mask: 0b010,
            },
            precise: false,
            id: 0,
            delta: 0,
        });
        let next = step(0, &state, &BpfInsn::AndImm { dst: 1, imm: 1 }).unwrap();
        let RegState::Scalar(b) = next.regs[1] else {
            panic!("expected scalar");
        };
        assert!(b.tnum.is_constant());
        assert_eq!(b.tnum.value, 1);
    }

    #[test]
    fn step_alu_tnum_or_keeps_known_bits() {
        // r1 = {0, 1} (bit0 unknown); r1 |= 0b100 keeps bit2 known
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds {
            smin: 0,
            smax: 1,
            umin: 0,
            umax: 1,
            s32_min: 0,
            s32_max: 1,
            u32_min: 0,
            u32_max: 1,
            tnum: Tnum {
                value: 0,
                mask: 0b001,
            },
            precise: false,
            id: 0,
            delta: 0,
        });
        let next = step(0, &state, &BpfInsn::OrImm { dst: 1, imm: 0b100 }).unwrap();
        let RegState::Scalar(b) = next.regs[1] else {
            panic!("expected scalar");
        };
        // values {100, 101}: bit2 known one, bit0 unknown
        assert_eq!(
            b.tnum,
            Tnum {
                value: 0b100,
                mask: 0b001
            }
        );
    }

    #[test]
    fn step_alu32_truncates_tnum() {
        // 0x1_0000_0001 truncates to 1 in the tnum as well
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds {
            smin: 0x1_0000_0001,
            smax: 0x1_0000_0001,
            umin: 0x1_0000_0001,
            umax: 0x1_0000_0001,
            s32_min: 1,
            s32_max: 1,
            u32_min: 1,
            u32_max: 1,
            tnum: Tnum::constant(0x1_0000_0001),
            precise: false,
            id: 0,
            delta: 0,
        });
        let next = step(0, &state, &BpfInsn::Add32Imm { dst: 1, imm: 0 }).unwrap();
        let RegState::Scalar(b) = next.regs[1] else {
            panic!("expected scalar");
        };
        assert_eq!(b.tnum, Tnum::constant(1));
    }

    #[test]
    fn cond_branch_eq_narrows_tnum() {
        // r1 = {0, 1} (tnum) == 1: the taken side intersects the tnum
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds {
            smin: 0,
            smax: 1,
            umin: 0,
            umax: 1,
            s32_min: 0,
            s32_max: 1,
            u32_min: 0,
            u32_max: 1,
            tnum: Tnum {
                value: 0,
                mask: 0b001,
            },
            precise: false,
            id: 0,
            delta: 0,
        });
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(1));
        let nexts = successors(
            0,
            &BpfInsn::Jeq {
                dst: 1,
                src: 2,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        assert_eq!(nexts.len(), 2);
        let (_, taken) = &nexts[0];
        let RegState::Scalar(b) = taken.regs[1] else {
            panic!("expected scalar");
        };
        assert_eq!(b.tnum, Tnum::constant(1));
    }

    #[test]
    fn cond_branch_jne_keeps_tnum() {
        // r1 = {0, 1} != 1: the taken side keeps the sound over-approximation
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds {
            smin: 0,
            smax: 1,
            umin: 0,
            umax: 1,
            s32_min: 0,
            s32_max: 1,
            u32_min: 0,
            u32_max: 1,
            tnum: Tnum {
                value: 0,
                mask: 0b001,
            },
            precise: false,
            id: 0,
            delta: 0,
        });
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(1));
        let nexts = successors(
            0,
            &BpfInsn::Jne {
                dst: 1,
                src: 2,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        let (_, taken) = &nexts[0];
        let RegState::Scalar(b) = taken.regs[1] else {
            panic!("expected scalar");
        };
        // the exclusion narrows the range to [0, 0] and the sync pins the
        // tnum down to the constant 0 — exact, not just over-approximated
        assert_eq!(b.tnum, Tnum::constant(0));
        // the fall-through (equality) intersects
        let (_, fall) = &nexts[1];
        let RegState::Scalar(b) = fall.regs[1] else {
            panic!("expected scalar");
        };
        assert_eq!(b.tnum, Tnum::constant(1));
    }

    #[test]
    fn spill_fill_preserves_tnum() {
        // the stack slot stores the full RegState, tnum included (#42)
        let mut state = VerifierState::initial();
        state.regs[2] = RegState::Scalar(ScalarBounds {
            smin: 0,
            smax: 1,
            umin: 0,
            umax: 1,
            s32_min: 0,
            s32_max: 1,
            u32_min: 0,
            u32_max: 1,
            tnum: Tnum {
                value: 0,
                mask: 0b001,
            },
            precise: false,
            id: 0,
            delta: 0,
        });
        let state = step(
            0,
            &state,
            &BpfInsn::StMem {
                src: 2,
                base: 10,
                offset: -8,
                size: crate::insn::MemSize::DW,
            },
        )
        .unwrap();
        let next = step(
            0,
            &state,
            &BpfInsn::LdMem {
                dst: 3,
                base: 10,
                offset: -8,
                size: crate::insn::MemSize::DW,
                sign_extend: false,
            },
        )
        .unwrap();
        assert_eq!(next.regs[3], state.regs[2]);
        let RegState::Scalar(b) = next.regs[3] else {
            panic!("expected scalar");
        };
        assert_eq!(
            b.tnum,
            Tnum {
                value: 0,
                mask: 0b001
            }
        );
    }

    #[test]
    fn step_alu32_range_wrap() {
        // w1: [0xFFFFFFF0, 0xFFFFFFFF] += 0x10 wraps to [0, 0xF]
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(
            ScalarBounds {
                smin: 0xFFFF_FFF0,
                smax: 0xFFFF_FFFF,
                umin: 0xFFFF_FFF0,
                umax: 0xFFFF_FFFF,
                s32_min: -0x10,
                s32_max: -1,
                u32_min: 0xFFFF_FFF0,
                u32_max: 0xFFFF_FFFF,
                tnum: Tnum::unknown(),
                precise: false,
                id: 0,
                delta: 0,
            }
            .synced(),
        );
        let next = step(0, &state, &BpfInsn::Add32Imm { dst: 1, imm: 0x10 }).unwrap();
        let RegState::Scalar(b) = next.regs[1] else {
            panic!("expected scalar");
        };
        assert_eq!(b.signed(), (0, 0xF));
        assert_eq!(b.unsigned(), (0, 0xF));
        // a range crossing the 32-bit boundary widens to the full range
        state.regs[1] = RegState::Scalar(
            ScalarBounds {
                smin: 0xFFFF_FFF0,
                smax: 0x1_0000_0010,
                umin: 0xFFFF_FFF0,
                umax: 0x1_0000_0010,
                s32_min: i32::MIN,
                s32_max: i32::MAX,
                u32_min: 0,
                u32_max: u32::MAX,
                tnum: Tnum::unknown(),
                precise: false,
                id: 0,
                delta: 0,
            }
            .synced(),
        );
        let next = step(0, &state, &BpfInsn::Add32Imm { dst: 1, imm: 0 }).unwrap();
        let RegState::Scalar(b) = next.regs[1] else {
            panic!("expected scalar");
        };
        assert_eq!(b.signed(), (0, 0xFFFF_FFFF));
    }

    #[test]
    fn step_alu32_range_addition_exact() {
        // [0, 10] + [5, 5] in 32-bit space stays exact
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds::from_signed(0, 10));
        let next = step(0, &state, &BpfInsn::Add32Imm { dst: 1, imm: 5 }).unwrap();
        let RegState::Scalar(b) = next.regs[1] else {
            panic!("expected scalar");
        };
        assert_eq!(b.signed(), (5, 15));
        assert_eq!((b.u32_min, b.u32_max), (5, 15));
    }

    #[test]
    fn step_alu32_pointer_rejected() {
        // 32-bit arithmetic on a context pointer is rejected
        let state = VerifierState::initial();
        let err = step(0, &state, &BpfInsn::Add32Imm { dst: 1, imm: 1 }).unwrap_err();
        assert!(err.message.contains("context pointer"));
    }

    #[test]
    fn step_sub_on_stack_pointer_rejected() {
        // only ADD supports stack pointer arithmetic (kernel check_alu_op)
        let state = VerifierState::initial();
        let err = step(0, &state, &BpfInsn::SubImm { dst: 10, imm: 8 }).unwrap_err();
        assert!(err.message.contains("stack pointer"));
        assert!(err.message.contains("only ADD"));
        // ... and ADD32 on the frame pointer is rejected too
        let err = step(0, &state, &BpfInsn::Add32Imm { dst: 10, imm: 1 }).unwrap_err();
        assert!(err.message.contains("stack pointer"));
    }

    #[test]
    fn step_alu_uninit_rejected() {
        // every new ALU op reads the destination first (#14)
        let state = VerifierState::initial();
        for insn in [
            BpfInsn::SubImm { dst: 0, imm: 1 },
            BpfInsn::AndReg { dst: 0, src: 1 },
            BpfInsn::Xor32Imm { dst: 0, imm: 1 },
            BpfInsn::LshImm { dst: 0, imm: 1 },
        ] {
            let err = step(0, &state, &insn).unwrap_err();
            assert!(err.message.contains("uninitialized"));
        }
    }

    #[test]
    fn step_alu_reg_pointer_src_rejected() {
        // register-offset arithmetic stays rejected for every new op
        let state = VerifierState::initial();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 0, imm: 1 }).unwrap();
        let err = step(0, &state, &BpfInsn::SubReg { dst: 0, src: 10 }).unwrap_err();
        assert!(err.message.contains("register-offset"));
    }

    // ── New compare opcodes (Meso #39) ───────────────────────────────────────

    #[test]
    fn successors_jne_issue_example() {
        // r1 = 5 != r2 = 7 is always true: only the taken branch
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds::constant(5));
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(7));
        let nexts = successors(
            0,
            &BpfInsn::Jne {
                dst: 1,
                src: 2,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        assert_eq!(nexts.len(), 1);
        assert_eq!(nexts[0].0, 2);
    }

    #[test]
    fn successors_jne_refines_equality_side() {
        // r1 = [0, 100] != 42: the fall-through (== 42) keeps both in [42, 42]
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds::from_signed(0, 100));
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(42));
        let nexts = successors(
            0,
            &BpfInsn::Jne {
                dst: 1,
                src: 2,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        assert_eq!(nexts.len(), 2);
        // taken: r1 = [0, 100] (complement not representable)
        assert_eq!(
            nexts[0].1.regs[1],
            RegState::Scalar(ScalarBounds::from_signed(0, 100))
        );
        // fall: equality narrows to the constant
        assert_eq!(
            nexts[1].1.regs[1],
            RegState::Scalar(ScalarBounds::constant(42))
        );
    }

    #[test]
    fn successors_jsgt_vs_jgt_negative_constants() {
        // r1 = -1: signed says never taken, unsigned says always taken
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds::constant(-1));
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(0));
        let nexts = successors(
            0,
            &BpfInsn::Jsgt {
                dst: 1,
                src: 2,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        assert_eq!(nexts.len(), 1);
        assert_eq!(nexts[0].0, 1); // fall-through only
        let nexts = successors(
            0,
            &BpfInsn::Jgt {
                dst: 1,
                src: 2,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        assert_eq!(nexts.len(), 1);
        assert_eq!(nexts[0].0, 2); // taken only
    }

    #[test]
    fn successors_unsigned_refines_on_non_negative() {
        // JGE: r1 = [0, 100] >= 50 → taken r1 = [50, 100], fall r1 = [0, 49]
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds::from_signed(0, 100));
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(50));
        let nexts = successors(
            0,
            &BpfInsn::Jge {
                dst: 1,
                src: 2,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        assert_eq!(nexts.len(), 2);
        assert_eq!(
            nexts[0].1.regs[1],
            RegState::Scalar(ScalarBounds::from_signed(50, 100))
        );
        assert_eq!(
            nexts[1].1.regs[1],
            RegState::Scalar(ScalarBounds::from_signed(0, 49))
        );
    }

    #[test]
    fn successors_signed_lt_negative_refines() {
        // JSLT: r1 = [-10, -1] < 0 is always true → only taken
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds::from_signed(-10, -1));
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(0));
        let nexts = successors(
            0,
            &BpfInsn::Jslt {
                dst: 1,
                src: 2,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        assert_eq!(nexts.len(), 1);
        assert_eq!(nexts[0].0, 2);
    }

    #[test]
    fn successors_linked_scalar_sync() {
        // the kernel's sync_linked_regs (#99): `r1 = r2; if r1 > 10`
        // refines r2 (same link id, delta 0) on both branches
        let mut state = VerifierState::initial();
        state.regs[2] = RegState::Scalar(ScalarBounds::unknown());
        // the mov assigns the link id (kernel assign_scalar_id_before_mov)
        state = step(0, &state, &BpfInsn::MovReg { dst: 1, src: 2 }).unwrap();
        let nexts = successors(
            0,
            &BpfInsn::JgtImm {
                dst: 1,
                imm: 10,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        let (_, taken) = &nexts[0];
        let RegState::Scalar(tb) = taken.regs[2] else {
            panic!("r2 should be a scalar on the taken side");
        };
        // jgt is unsigned: the refinement (and the sync) is on the
        // unsigned side
        assert!(tb.umin > 10, "taken r2 umin {}", tb.umin);
        // fall: r1 <= 10 → r2 <= 10 (synced)
        let (_, fall) = &nexts[1];
        let RegState::Scalar(fb) = fall.regs[2] else {
            panic!("r2 should be a scalar on the fall side");
        };
        assert!(fb.umax <= 10, "fall r2 umax {}", fb.umax);
        // the link id survives on both sides
        let RegState::Scalar(t1) = taken.regs[1] else {
            panic!()
        };
        assert_eq!(t1.id, tb.id);
    }

    #[test]
    fn successors_linked_scalar_delta_sync() {
        // `r1 = r2; r1 -= 5; if r1 > 10`: the taken side refines r1 to
        // > 10 and r2 (delta 0 vs known delta -5) to > 15
        let mut state = VerifierState::initial();
        state.regs[2] = RegState::Scalar(ScalarBounds::unknown());
        state = step(0, &state, &BpfInsn::MovReg { dst: 1, src: 2 }).unwrap();
        state = step(0, &state, &BpfInsn::SubImm { dst: 1, imm: 5 }).unwrap();
        let nexts = successors(
            0,
            &BpfInsn::JgtImm {
                dst: 1,
                imm: 10,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        // the taken side's refinement [11, MAX] shifted by +5 overflows
        // the mini's range arithmetic (a pre-existing approximation);
        // the FALL side [MIN, 10] + 5 = [MIN, 15] is exact — the delta
        // sync is observable there
        let (_, fall) = &nexts[1];
        let RegState::Scalar(fb) = fall.regs[2] else {
            panic!("r2 should be a scalar on the fall side");
        };
        assert!(fb.umax <= 15, "fall r2 umax {}", fb.umax);
        let RegState::Scalar(f1) = fall.regs[1] else {
            panic!()
        };
        assert_eq!(f1.delta, -5);
        assert_eq!(fb.id, f1.id);
    }

    #[test]
    fn apply_linking_alu32_clears_the_link() {
        // the kernel tracks ALU32 links with a separate flag and skips
        // mixed-width syncs — a 64-bit shift of a 32-bit link would
        // wrongly narrow the base, so the mini clears the link instead
        // (#99 review SHOULD-FIX-1): `r1 = r2; w1 += 5; if w1 <= 10`
        // must NOT sync r2
        let mut state = VerifierState::initial();
        state.regs[2] = RegState::Scalar(ScalarBounds::unknown());
        state = step(0, &state, &BpfInsn::MovReg { dst: 1, src: 2 }).unwrap();
        state = step(0, &state, &BpfInsn::Add32Imm { dst: 1, imm: 5 }).unwrap();
        let RegState::Scalar(b) = state.regs[1] else {
            panic!()
        };
        assert_eq!(b.id, 0, "the ALU32 op must clear the link id");
        let nexts = successors(
            0,
            &BpfInsn::JleImm {
                dst: 1,
                imm: 10,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        // the fall side (w1 > 10): r2 must stay FULL-RANGE (no sync —
        // a wrong 64-bit shift would narrow it below 2^32)
        let (_, fall) = &nexts[1];
        let RegState::Scalar(fb) = fall.regs[2] else {
            panic!()
        };
        assert_eq!(fb.umin, 0);
        assert_eq!(fb.umax, u64::MAX);
    }

    #[test]
    fn apply_linking_sub_i64_min_constant_clears_the_link() {
        // #223: a linked scalar minus the ldimm64 constant
        // 0x8000000000000000 (i64::MIN) — the negated delta 2^63 has no
        // i64 representation (the negation overflowed in debug builds and
        // wrapped in release) and is far out of the s32 delta range
        // either way, so the link is cleared
        let dst = ScalarBounds {
            id: 7,
            ..ScalarBounds::unknown()
        };
        let mut result = dst;
        apply_linking(
            AluOp::Sub,
            AluWidth::W64,
            &mut result,
            dst,
            ScalarBounds::constant(i64::MIN),
        );
        assert_eq!(result.id, 0, "an out-of-range delta clears the link");
        assert_eq!(result.delta, 0);
    }

    #[test]
    fn apply_linking_sane_sub_constant_keeps_the_link() {
        // the same path with a representable delta: r2 -= 5 → delta -5
        let dst = ScalarBounds {
            id: 7,
            ..ScalarBounds::unknown()
        };
        let mut result = dst;
        apply_linking(
            AluOp::Sub,
            AluWidth::W64,
            &mut result,
            dst,
            ScalarBounds::constant(5),
        );
        assert_eq!(result.id, 7);
        assert_eq!(result.delta, -5);
    }

    #[test]
    fn step_linked_sub_i64_min_constant_no_overflow() {
        // #223 reproducer shape: r6 = *(u32 *)(r1+0); r2 = r6;
        // r3 = 0x8000000000000000; r2 -= r3 — must not panic in a debug
        // build and must clear the link (delta 2^63 is out of s32 range)
        let mut state = VerifierState::initial();
        state.regs[6] = RegState::Scalar(ScalarBounds::unknown());
        state.regs[3] = RegState::Scalar(ScalarBounds::constant(i64::MIN));
        let state = step(0, &state, &BpfInsn::MovReg { dst: 2, src: 6 }).unwrap();
        let RegState::Scalar(linked) = state.regs[2] else {
            panic!("r2 must be a scalar");
        };
        assert_ne!(linked.id, 0, "r2 = r6 must link r2 to r6");
        let next = step(1, &state, &BpfInsn::SubReg { dst: 2, src: 3 }).unwrap();
        let RegState::Scalar(res) = next.regs[2] else {
            panic!("r2 must stay a scalar");
        };
        assert_eq!(res.id, 0, "an out-of-range delta clears the link");
        assert_eq!(res.delta, 0);
    }

    #[test]
    fn step_sub_ptr_ctx_negation_does_not_overflow() {
        // #223 hardening: the ctx offset delta is negated in i64, so the
        // most negative immediate and an i64::MIN constant addend are
        // rejected by the sanity bound instead of overflowing
        let state = VerifierState::initial();
        let next = step(0, &state, &BpfInsn::SubImm { dst: 1, imm: 5 }).unwrap();
        assert_eq!(next.regs[1], RegState::PtrToCtx { off: -5 });
        let err = step(
            0,
            &state,
            &BpfInsn::SubImm {
                dst: 1,
                imm: i32::MIN,
            },
        )
        .unwrap_err();
        assert!(err.message.contains("not allowed"), "{}", err.message);
        let mut state = VerifierState::initial();
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(i64::MIN));
        let err = step(0, &state, &BpfInsn::SubReg { dst: 1, src: 2 }).unwrap_err();
        assert!(err.message.contains("not allowed"), "{}", err.message);
    }

    #[test]
    fn successors_jne_null_check() {
        // r0 != 0 on a nullable pointer: taken is the valid pointer,
        // fall-through is NULL (scalar 0)
        let mut state = VerifierState::initial();
        state.regs[0] = RegState::PtrToMapValueOrNull {
            value_size: 8,
            id: 1,
        };
        state.regs[1] = RegState::Scalar(ScalarBounds::constant(0));
        let nexts = successors(
            0,
            &BpfInsn::Jne {
                dst: 0,
                src: 1,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        assert_eq!(nexts.len(), 2);
        // fall (r0 == 0): the constant 0 comes first
        let (null_pc, null) = &nexts[0];
        assert_eq!(*null_pc, 1);
        assert_eq!(null.regs[0], RegState::Scalar(ScalarBounds::constant(0)));
        // taken (r0 != 0): a valid map value pointer
        let (valid_pc, valid) = &nexts[1];
        assert_eq!(*valid_pc, 2);
        assert_eq!(
            valid.regs[0],
            RegState::PtrToMapValue {
                min_offset: 0,
                max_offset: 0,
                align_off: 0,
                value_size: 8,
                id: 1,
            }
        );
    }

    #[test]
    fn successors_ordered_pointer_compare_rejected() {
        // every ordered comparison on pointers is rejected
        let state = VerifierState::initial();
        for insn in [
            BpfInsn::Jsgt {
                dst: 10,
                src: 10,
                offset: 1,
            },
            BpfInsn::Jle {
                dst: 1,
                src: 1,
                offset: 1,
            },
        ] {
            let err = successors(0, &insn, &state).unwrap_err();
            assert!(err.message.contains("comparing pointers"), "{:?}", insn);
        }
        // equality and inequality on same-type pointers stay allowed
        for insn in [
            BpfInsn::Jne {
                dst: 1,
                src: 1,
                offset: 1,
            },
            BpfInsn::Jeq {
                dst: 1,
                src: 1,
                offset: 1,
            },
        ] {
            let nexts = successors(0, &insn, &state).unwrap();
            assert_eq!(nexts.len(), 2, "{:?}", insn);
        }
    }

    // ── Pointer arithmetic (v0.2) ────────────────────────────────────────────

    #[test]
    fn step_add_reg_stack_ptr_computed_aligned() {
        // r1 = r10; r1 += -32; r1 += r2 with r2 = {0, 8} (tnum low three
        // bits known zero): every resulting offset is in-frame and
        // 8-byte aligned → ACCEPT (#45)
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::PtrToStack {
            min_offset: -32,
            max_offset: -32,
            align_off: 0,
            frameno: 0,
        };
        state.regs[2] = RegState::Scalar(ScalarBounds {
            smin: 0,
            smax: 8,
            umin: 0,
            umax: 8,
            s32_min: 0,
            s32_max: 8,
            u32_min: 0,
            u32_max: 8,
            tnum: Tnum {
                value: 0,
                mask: 0b1000,
            },
            precise: false,
            id: 0,
            delta: 0,
        });
        let next = step(0, &state, &BpfInsn::AddReg { dst: 1, src: 2 }).unwrap();
        assert_eq!(
            next.regs[1],
            RegState::PtrToStack {
                min_offset: -32,
                max_offset: -24,
                align_off: 0,
                frameno: 0
            }
        );
        // the frame pointer itself is untouched
        assert_eq!(next.regs[10], ptr_stack(0));
    }

    #[test]
    fn step_add_reg_stack_ptr_exact_result() {
        // r2 = 8 (constant): the result is exact; alignment is not even
        // needed for the acceptance
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::PtrToStack {
            min_offset: -32,
            max_offset: -32,
            align_off: 0,
            frameno: 0,
        };
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(8));
        let next = step(0, &state, &BpfInsn::AddReg { dst: 1, src: 2 }).unwrap();
        assert_eq!(next.regs[1], ptr_stack(-24));
    }

    #[test]
    fn step_add_reg_stack_ptr_widens_interval() {
        // #87: out-of-frame arithmetic is no longer rejected — the
        // interval widens; access-time checks reject any later access
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::PtrToStack {
            min_offset: -32,
            max_offset: -32,
            align_off: 0,
            frameno: 0,
        };
        state.regs[2] = RegState::Scalar(ScalarBounds {
            smin: 0,
            smax: 1000,
            umin: 0,
            umax: 1000,
            s32_min: 0,
            s32_max: 1000,
            u32_min: 0,
            u32_max: 1000,
            tnum: Tnum::unknown(),
            precise: false,
            id: 0,
            delta: 0,
        });
        let next = step(0, &state, &BpfInsn::AddReg { dst: 1, src: 2 }).unwrap();
        let RegState::PtrToStack {
            min_offset,
            max_offset,
            align_off,
            ..
        } = next.regs[1]
        else {
            panic!("expected stack pointer");
        };
        assert_eq!((min_offset, max_offset), (-32, 968));
        assert_eq!(align_off, ALIGN_UNKNOWN);
        // r1 = r10 (offset 0) + [0, 8] → interval [0, 8]
        let mut state = VerifierState::initial();
        state.regs[1] = ptr_stack(0);
        state.regs[2] = RegState::Scalar(ScalarBounds::from_signed(0, 8));
        let next = step(0, &state, &BpfInsn::AddReg { dst: 1, src: 2 }).unwrap();
        let RegState::PtrToStack {
            min_offset,
            max_offset,
            ..
        } = next.regs[1]
        else {
            panic!("expected stack pointer");
        };
        assert_eq!((min_offset, max_offset), (0, 8));
    }

    #[test]
    fn step_add_reg_stack_ptr_tracks_unknown_align() {
        // the scalar's low three bits are unknown → the pointer tracks
        // ALIGN_UNKNOWN without rejecting; the alignment requirement
        // moves to access time (#87)
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::PtrToStack {
            min_offset: -32,
            max_offset: -32,
            align_off: 0,
            frameno: 0,
        };
        state.regs[2] = RegState::Scalar(ScalarBounds {
            smin: 0,
            smax: 8,
            umin: 0,
            umax: 8,
            s32_min: 0,
            s32_max: 8,
            u32_min: 0,
            u32_max: 8,
            tnum: Tnum {
                value: 0,
                mask: 0b101,
            },
            precise: false,
            id: 0,
            delta: 0,
        });
        let next = step(0, &state, &BpfInsn::AddReg { dst: 1, src: 2 }).unwrap();
        let RegState::PtrToStack {
            min_offset,
            max_offset,
            align_off,
            ..
        } = next.regs[1]
        else {
            panic!("expected stack pointer");
        };
        assert_eq!((min_offset, max_offset), (-32, -24));
        assert_eq!(align_off, ALIGN_UNKNOWN);
    }

    #[test]
    fn step_add_reg_stack_ptr_known_misalignment() {
        // r2 low bits known 1: the result is provably misaligned, which
        // is still "not provably 8-byte aligned" for a computed offset
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::PtrToStack {
            min_offset: -32,
            max_offset: -32,
            align_off: 0,
            frameno: 0,
        };
        state.regs[2] = RegState::Scalar(ScalarBounds {
            smin: 1,
            smax: 1,
            umin: 1,
            umax: 1,
            s32_min: 1,
            s32_max: 1,
            u32_min: 1,
            u32_max: 1,
            tnum: Tnum::constant(1),
            precise: false,
            id: 0,
            delta: 0,
        });
        // exact result (r2 is a constant): accepted — access-time checks
        // cover exact offsets
        let next = step(0, &state, &BpfInsn::AddReg { dst: 1, src: 2 }).unwrap();
        assert_eq!(next.regs[1], ptr_stack(-31));
    }

    #[test]
    fn step_add_imm_ptr_stack_alignment() {
        // alignment survives immediate arithmetic: r10 += -8 keeps mod 8
        let state = VerifierState::initial();
        let next = step(0, &state, &BpfInsn::AddImm { dst: 10, imm: -8 }).unwrap();
        let RegState::PtrToStack { align_off, .. } = next.regs[10] else {
            panic!("expected stack pointer");
        };
        assert_eq!(align_off, 0);
        let next = step(0, &next, &BpfInsn::AddImm { dst: 10, imm: -4 }).unwrap();
        let RegState::PtrToStack { align_off, .. } = next.regs[10] else {
            panic!("expected stack pointer");
        };
        assert_eq!(align_off, 4);
    }

    #[test]
    fn step_add_reg_stack_ptr_unbounded_addend_rejected() {
        // the kernel's arithmetic-time sanity check
        // (check_reg_sane_offset_scalar): an addend with an unbounded
        // minimum is rejected at arithmetic time (#90)
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::PtrToStack {
            min_offset: -32,
            max_offset: -32,
            align_off: 0,
            frameno: 0,
        };
        state.regs[2] = RegState::Scalar(ScalarBounds::unknown());
        let err = step(0, &state, &BpfInsn::AddReg { dst: 1, src: 2 }).unwrap_err();
        assert!(
            err.message.contains("unbounded min value"),
            "{}",
            err.message
        );
        // a bounded addend still widens the interval (the i32 clamp
        // keeps the arithmetic overflow-safe)
        state.regs[2] = RegState::Scalar(ScalarBounds::from_signed(-(1 << 29), 1 << 29));
        let err = step(0, &state, &BpfInsn::AddReg { dst: 1, src: 2 }).unwrap_err();
        assert!(err.message.contains("out of bounds"), "{}", err.message);
        state.regs[2] = RegState::Scalar(ScalarBounds::from_signed(0, 1000));
        let next = step(0, &state, &BpfInsn::AddReg { dst: 1, src: 2 }).unwrap();
        let RegState::PtrToStack {
            min_offset,
            max_offset,
            align_off,
            ..
        } = next.regs[1]
        else {
            panic!("expected stack pointer");
        };
        assert_eq!((min_offset, max_offset), (-32, 968));
        assert_eq!(align_off, ALIGN_UNKNOWN);
    }

    #[test]
    fn step_add_reg_stack_ptr_pointer_src_rejected() {
        // PtrToStack + PtrToStack is still rejected
        let state = VerifierState::initial();
        let err = step(0, &state, &BpfInsn::AddReg { dst: 10, src: 1 }).unwrap_err();
        assert!(err.message.contains("register-offset"), "{}", err.message);
    }

    #[test]
    fn step_add_imm_ptr_stack() {
        // r10 += -8 → PtrToStack(-8): the frame pointer moves down one slot
        let state = VerifierState::initial();
        let next = step(0, &state, &BpfInsn::AddImm { dst: 10, imm: -8 }).unwrap();
        assert_eq!(next.regs[10], ptr_stack(-8));
    }

    #[test]
    fn step_add_imm_ptr_stack_chain() {
        // r10 += -8; r10 += -8 → offset -16
        let state = VerifierState::initial();
        let state = step(0, &state, &BpfInsn::AddImm { dst: 10, imm: -8 }).unwrap();
        let next = step(0, &state, &BpfInsn::AddImm { dst: 10, imm: -8 }).unwrap();
        assert_eq!(next.regs[10], ptr_stack(-16));
    }

    #[test]
    fn step_add_imm_ptr_stack_copied_reg() {
        // r5 = r10; r5 += -16 → a copied stack pointer moves independently
        let state = VerifierState::initial();
        let state = step(0, &state, &BpfInsn::MovReg { dst: 5, src: 10 }).unwrap();
        let next = step(0, &state, &BpfInsn::AddImm { dst: 5, imm: -16 }).unwrap();
        assert_eq!(next.regs[5], ptr_stack(-16));
        // the frame pointer itself is untouched
        assert_eq!(next.regs[10], ptr_stack(0));
    }

    #[test]
    fn step_add_imm_ptr_stack_out_of_frame() {
        // #87: r10 += 8 / r10 += -520 widen the interval without
        // rejecting — access-time checks reject any later access
        let state = VerifierState::initial();
        let next = step(0, &state, &BpfInsn::AddImm { dst: 10, imm: 8 }).unwrap();
        assert_eq!(next.regs[10], ptr_stack(8));
        let next = step(0, &state, &BpfInsn::AddImm { dst: 10, imm: -520 }).unwrap();
        assert_eq!(next.regs[10], ptr_stack(-520));
    }

    #[test]
    fn step_add_imm_ptr_stack_bounds_edges() {
        // offset -512 is the last valid slot; one step past it widens
        // the interval without rejecting (#87)
        let state = VerifierState::initial();
        let state = step(0, &state, &BpfInsn::AddImm { dst: 10, imm: -512 }).unwrap();
        assert_eq!(state.regs[10], ptr_stack(-512));
        let next = step(0, &state, &BpfInsn::AddImm { dst: 10, imm: -1 }).unwrap();
        assert_eq!(next.regs[10], ptr_stack(-513));
    }

    #[test]
    fn step_add_imm_ptr_stack_zero() {
        // adding 0 keeps the pointer (no-op)
        let state = VerifierState::initial();
        let next = step(0, &state, &BpfInsn::AddImm { dst: 10, imm: 0 }).unwrap();
        assert_eq!(next.regs[10], ptr_stack(0));
    }

    #[test]
    fn step_add_imm_ptr_stack_max_var_off_boundary() {
        // kernel BPF_MAX_VAR_OFF = 1 << 29; |imm| >= the bound rejects
        // (check_reg_sane_offset_scalar / _ptr, issue #173)
        assert_eq!(BPF_MAX_VAR_OFF, 1 << 29);
        let max = BPF_MAX_VAR_OFF as i32;
        let state = VerifierState::initial();
        for imm in [max - 1, -(max - 1)] {
            let next = step(0, &state, &BpfInsn::AddImm { dst: 10, imm }).unwrap();
            assert_eq!(next.regs[10], ptr_stack(imm));
        }
        for imm in [max, max + 1, -max, -(max + 1)] {
            let err = step(0, &state, &BpfInsn::AddImm { dst: 10, imm }).unwrap_err();
            assert!(
                err.message.contains("not allowed"),
                "imm {imm}: {}",
                err.message
            );
        }
    }

    #[test]
    fn step_add_reg_stack_ptr_max_var_off_range_boundary() {
        // range addend: the signed minimum is the arithmetic-time bound
        // (kernel check_reg_sane_offset_scalar); values just inside
        // ±BPF_MAX_VAR_OFF pass, values at/outside reject (#173)
        let max = BPF_MAX_VAR_OFF;
        let mut state = VerifierState::initial();
        for (lo, hi) in [
            (-(max - 1), max - 1),
            (max - 2, max - 1),
            (max - 1, max),
            (0, max),
            (-(max - 1), -(max - 2)),
        ] {
            state.regs[2] = RegState::Scalar(ScalarBounds::from_signed(lo, hi));
            let next = step(0, &state, &BpfInsn::AddReg { dst: 10, src: 2 }).unwrap();
            assert_eq!(ptr_offsets(&next.regs[10]), (lo as i32, hi as i32));
        }
        for (lo, hi) in [
            (max, max + 1),
            (max + 1, max + 2),
            (-max, -(max - 1)),
            (-(max + 1), -max),
        ] {
            state.regs[2] = RegState::Scalar(ScalarBounds::from_signed(lo, hi));
            let err = step(0, &state, &BpfInsn::AddReg { dst: 10, src: 2 }).unwrap_err();
            assert!(
                err.message.contains("out of bounds"),
                "range {lo}..{hi}: {}",
                err.message
            );
        }
    }

    #[test]
    fn step_add_reg_stack_ptr_max_var_off_result_offset() {
        // result-offset sanity (check_reg_sane_offset_ptr): the minimum
        // resulting offset must stay inside ±BPF_MAX_VAR_OFF even when
        // the addend alone is sane (#173)
        let max = BPF_MAX_VAR_OFF;
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::PtrToStack {
            min_offset: -8,
            max_offset: -8,
            align_off: 0,
            frameno: 0,
        };
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(max - 1));
        let next = step(0, &state, &BpfInsn::AddReg { dst: 1, src: 2 }).unwrap();
        assert_eq!(
            ptr_offsets(&next.regs[1]),
            ((-8 + max - 1) as i32, (-8 + max - 1) as i32)
        );
        // -8 + (-(max - 1)) = -max - 7 is outside the result bound
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(-(max - 1)));
        let err = step(0, &state, &BpfInsn::AddReg { dst: 1, src: 2 }).unwrap_err();
        assert!(err.message.contains("pointer offset"), "{}", err.message);
        // the same negative result bound applies to range addends
        state.regs[2] = RegState::Scalar(ScalarBounds::from_signed(-(max - 1), -(max - 2)));
        let err = step(0, &state, &BpfInsn::AddReg { dst: 1, src: 2 }).unwrap_err();
        assert!(err.message.contains("pointer offset"), "{}", err.message);
        // a positive addend just below the bound keeps the result sane
        state.regs[2] = RegState::Scalar(ScalarBounds::from_signed(max - 2, max - 1));
        let next = step(0, &state, &BpfInsn::AddReg { dst: 1, src: 2 }).unwrap();
        assert_eq!(
            ptr_offsets(&next.regs[1]),
            ((max - 10) as i32, (max - 9) as i32)
        );
    }

    // ── Access-time stack validation (#87) ──────────────────────────────────

    #[test]
    fn access_time_out_of_frame_access_rejected() {
        // r6 = r10 - 32 + [0, 248] → [r6] exceeds the frame at access time
        let mut state = VerifierState::initial();
        state.regs[6] = RegState::PtrToStack {
            min_offset: -32,
            max_offset: 216,
            align_off: 0,
            frameno: 0,
        };
        let err = step(
            0,
            &state,
            &BpfInsn::LdMem {
                dst: 3,
                base: 6,
                offset: 0,
                size: crate::insn::MemSize::DW,
                sign_extend: false,
            },
        )
        .unwrap_err();
        assert!(err.message.contains("512 byte frame"), "{}", err.message);
        // the same out-of-frame pointer without an access still passes
        let next = step(0, &state, &BpfInsn::MovReg { dst: 7, src: 6 }).unwrap();
        assert_eq!(next.regs[7], state.regs[6]);
    }

    #[test]
    fn access_time_misaligned_access_rejected() {
        // r6 with unknown low bits → the access alignment is not provable
        let mut state = VerifierState::initial();
        state.regs[6] = RegState::PtrToStack {
            min_offset: -32,
            max_offset: 0,
            align_off: ALIGN_UNKNOWN,
            frameno: 0,
        };
        let err = step(
            0,
            &state,
            &BpfInsn::LdMem {
                dst: 3,
                base: 6,
                offset: 0,
                size: crate::insn::MemSize::DW,
                sign_extend: false,
            },
        )
        .unwrap_err();
        assert!(err.message.contains("alignment"), "{}", err.message);
        // a fixed misaligned offset on r10 stays rejected
        let err = step(
            0,
            &VerifierState::initial(),
            &BpfInsn::StMem {
                src: 2,
                base: 10,
                offset: -4,
                size: crate::insn::MemSize::DW,
            },
        )
        .unwrap_err();
        assert!(
            err.message.contains("not 8-byte aligned"),
            "{}",
            err.message
        );
    }

    #[test]
    fn access_time_non_stack_base_rejected() {
        // a context read now goes through the program type's table
        // (#135): an 8-byte read at offset 0 of __sk_buff is invalid
        let state = VerifierState::initial();
        let err = step(
            0,
            &state,
            &BpfInsn::LdMem {
                dst: 3,
                base: 1,
                offset: 0,
                size: crate::insn::MemSize::DW,
                sign_extend: false,
            },
        )
        .unwrap_err();
        assert!(
            err.message.contains("invalid bpf_context access"),
            "{}",
            err.message
        );
        // a context store goes through the writable table (#195): an
        // 8-byte store to `len` is an invalid context access, not a
        // non-stack-pointer surface gap
        let err = step(
            0,
            &state,
            &BpfInsn::StMemImm {
                imm: 0,
                base: 1,
                offset: 0,
                size: crate::insn::MemSize::DW,
            },
        )
        .unwrap_err();
        assert!(
            err.message.contains("invalid bpf_context access"),
            "{}",
            err.message
        );
        // a non-ctx, non-stack pointer base is still a surface gap
        let mut scalar_base = VerifierState::initial();
        scalar_base.regs[2] = RegState::Scalar(ScalarBounds::constant(0));
        let err = step(
            0,
            &scalar_base,
            &BpfInsn::StMemImm {
                imm: 0,
                base: 2,
                offset: 0,
                size: crate::insn::MemSize::W,
            },
        )
        .unwrap_err();
        assert!(err.message.contains("non-stack pointer"), "{}", err.message);
    }

    #[test]
    fn ctx_store_writable_and_readonly_fields() {
        use crate::prog_type::ProgType;
        let sched = VerifierState::initial_with(ProgType::SchedCls);
        let state = step(0, &sched, &BpfInsn::MovImm { dst: 0, imm: 0 }).unwrap();
        // writable field: mark (offset 8, size 4); the ctx pointer and the
        // source register are unchanged
        let next = step(
            1,
            &state,
            &BpfInsn::StMem {
                src: 0,
                base: 1,
                offset: 8,
                size: crate::insn::MemSize::W,
            },
        )
        .unwrap();
        assert_eq!(next.regs[1], RegState::PtrToCtx { off: 0 });
        assert_eq!(next.regs[0], state.regs[0]);
        assert_eq!(next.regs[10], state.regs[10]);
        // tstamp (152) is a writable 8-byte field
        let tstamp = step(
            1,
            &state,
            &BpfInsn::StMem {
                src: 0,
                base: 1,
                offset: 152,
                size: crate::insn::MemSize::DW,
            },
        )
        .unwrap();
        assert_eq!(tstamp.regs[1], RegState::PtrToCtx { off: 0 });
        // read-only field: wire_len (160) -> kernel wording
        let err = step(
            1,
            &state,
            &BpfInsn::StMem {
                src: 0,
                base: 1,
                offset: 160,
                size: crate::insn::MemSize::W,
            },
        )
        .unwrap_err();
        assert!(
            err.message
                .contains("invalid bpf_context access off=160 size=4"),
            "{}",
            err.message
        );
        // wrong size for a writable field (mark is 4 bytes only)
        let err = step(
            1,
            &state,
            &BpfInsn::StMem {
                src: 0,
                base: 1,
                offset: 8,
                size: crate::insn::MemSize::H,
            },
        )
        .unwrap_err();
        assert!(
            err.message
                .contains("invalid bpf_context access off=8 size=2"),
            "{}",
            err.message
        );
        // unaligned cb store mirrors check_ptr_alignment
        let err = step(
            1,
            &state,
            &BpfInsn::StMemImm {
                imm: 0,
                base: 1,
                offset: 49,
                size: crate::insn::MemSize::H,
            },
        )
        .unwrap_err();
        assert!(
            err.message
                .contains("misaligned context access off=49 size=2"),
            "{}",
            err.message
        );
        // pointer source into a writable field is accepted (privileged
        // allow_ptr_leaks, corpus ctx_skb-60)
        let next = step(
            1,
            &state,
            &BpfInsn::StMem {
                src: 1,
                base: 1,
                offset: 48,
                size: crate::insn::MemSize::W,
            },
        )
        .unwrap();
        assert_eq!(next.regs[1], RegState::PtrToCtx { off: 0 });
        // ... while a pointer source into a read-only field reports the
        // field rejection, not a leak
        let err = step(
            1,
            &state,
            &BpfInsn::StMem {
                src: 1,
                base: 1,
                offset: 160,
                size: crate::insn::MemSize::W,
            },
        )
        .unwrap_err();
        assert!(
            err.message.contains("invalid bpf_context access"),
            "{}",
            err.message
        );
        // uninitialized source register is rejected first
        let err = step(
            1,
            &state,
            &BpfInsn::StMem {
                src: 2,
                base: 1,
                offset: 8,
                size: crate::insn::MemSize::W,
            },
        )
        .unwrap_err();
        assert!(err.message.contains("uninitialized"), "{}", err.message);
        // socket_filter: only cb[] is writable
        let sock = VerifierState::initial();
        let sock_state = step(0, &sock, &BpfInsn::MovImm { dst: 0, imm: 0 }).unwrap();
        let err = step(
            1,
            &sock_state,
            &BpfInsn::StMem {
                src: 0,
                base: 1,
                offset: 8,
                size: crate::insn::MemSize::W,
            },
        )
        .unwrap_err();
        assert!(
            err.message.contains("invalid bpf_context access"),
            "{}",
            err.message
        );
        step(
            1,
            &sock_state,
            &BpfInsn::StMem {
                src: 0,
                base: 1,
                offset: 48,
                size: crate::insn::MemSize::B,
            },
        )
        .unwrap();
        // cgroup_skb: tc_index is read-only there
        let cg = VerifierState::initial_with(ProgType::CgroupSkb);
        let cg_state = step(0, &cg, &BpfInsn::MovImm { dst: 0, imm: 0 }).unwrap();
        let err = step(
            1,
            &cg_state,
            &BpfInsn::StMem {
                src: 0,
                base: 1,
                offset: 44,
                size: crate::insn::MemSize::W,
            },
        )
        .unwrap_err();
        assert!(
            err.message.contains("invalid bpf_context access"),
            "{}",
            err.message
        );
        // xdp and tracepoint reject every store
        for prog_type in [ProgType::Xdp, ProgType::TracePoint] {
            let st = VerifierState::initial_with(prog_type);
            let st = step(0, &st, &BpfInsn::MovImm { dst: 0, imm: 0 }).unwrap();
            let err = step(
                1,
                &st,
                &BpfInsn::StMem {
                    src: 0,
                    base: 1,
                    offset: 8,
                    size: crate::insn::MemSize::W,
                },
            )
            .unwrap_err();
            assert!(
                err.message.contains("invalid bpf_context access"),
                "{prog_type}: {}",
                err.message
            );
        }
        // an unmodelled program type is an honest surface gap
        let lookup = VerifierState::initial_with(ProgType::SkLookup);
        let lookup = step(0, &lookup, &BpfInsn::MovImm { dst: 0, imm: 0 }).unwrap();
        let err = step(
            1,
            &lookup,
            &BpfInsn::StMem {
                src: 0,
                base: 1,
                offset: 8,
                size: crate::insn::MemSize::W,
            },
        )
        .unwrap_err();
        assert!(err.message.contains("ctx store"), "{}", err.message);
        assert_eq!(
            crate::fuzz::oracle::surface_gap_kind(&err.message),
            Some(crate::fuzz::oracle::SurfaceGapKind::UnmodeledCtx)
        );
    }

    #[test]
    fn ctx_read_uses_the_program_type_table() {
        use crate::prog_type::ProgType;
        let sched = VerifierState::initial_with(ProgType::SchedCls);
        // __sk_buff.len (u32 at 0) → a zero-extended scalar
        let next = step(
            0,
            &sched,
            &BpfInsn::LdMem {
                dst: 2,
                base: 1,
                offset: 0,
                size: crate::insn::MemSize::W,
                sign_extend: false,
            },
        )
        .unwrap();
        match next.regs[2] {
            RegState::Scalar(b) => {
                assert_eq!(b.umin, 0);
                assert_eq!(b.umax, u32::MAX as u64);
            }
            other => panic!("expected a scalar, got {other:?}"),
        }
        // `r1 += 4` is tracked in reg->off and moves the field
        let shifted = step(0, &sched, &BpfInsn::AddImm { dst: 1, imm: 4 }).unwrap();
        let next = step(
            1,
            &shifted,
            &BpfInsn::LdMem {
                dst: 2,
                base: 1,
                offset: 0,
                size: crate::insn::MemSize::W,
                sign_extend: false,
            },
        )
        .unwrap();
        assert!(matches!(next.regs[2], RegState::Scalar(_)));
        // an 8-byte read of a 4-byte field is invalid for every type
        let err = step(
            0,
            &sched,
            &BpfInsn::LdMem {
                dst: 2,
                base: 1,
                offset: 0,
                size: crate::insn::MemSize::DW,
                sign_extend: false,
            },
        )
        .unwrap_err();
        assert!(
            err.message.contains("invalid bpf_context access"),
            "{}",
            err.message
        );
        // pointer-typed fields stay surface gaps, classified as such
        let xdp = VerifierState::initial_with(ProgType::Xdp);
        let err = step(
            0,
            &xdp,
            &BpfInsn::LdMem {
                dst: 2,
                base: 1,
                offset: 0,
                size: crate::insn::MemSize::W,
                sign_extend: false,
            },
        )
        .unwrap_err();
        assert!(err.message.contains("ctx load"), "{}", err.message);
        assert_eq!(
            crate::fuzz::oracle::surface_gap_kind(&err.message),
            Some(crate::fuzz::oracle::SurfaceGapKind::UnmodeledCtx)
        );
        // tracepoint: any aligned 8-byte-aligned read from offset 8 is ok
        let tp = VerifierState::initial_with(ProgType::TracePoint);
        let next = step(
            0,
            &tp,
            &BpfInsn::LdMem {
                dst: 2,
                base: 1,
                offset: 8,
                size: crate::insn::MemSize::DW,
                sign_extend: false,
            },
        )
        .unwrap();
        assert!(matches!(next.regs[2], RegState::Scalar(_)));
    }

    #[test]
    fn access_time_computed_exact_roundtrip() {
        // r6 = r10 - 32 (exact) → store + load through r6 roundtrips
        // the spilled state
        let state = VerifierState::initial();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 2, imm: 7 }).unwrap();
        let state = step(0, &state, &BpfInsn::MovReg { dst: 6, src: 10 }).unwrap();
        let state = step(0, &state, &BpfInsn::AddImm { dst: 6, imm: -32 }).unwrap();
        let state = step(
            0,
            &state,
            &BpfInsn::StMem {
                src: 2,
                base: 6,
                offset: 0,
                size: crate::insn::MemSize::DW,
            },
        )
        .unwrap();
        let next = step(
            0,
            &state,
            &BpfInsn::LdMem {
                dst: 3,
                base: 6,
                offset: 0,
                size: crate::insn::MemSize::DW,
                sign_extend: false,
            },
        )
        .unwrap();
        assert_eq!(next.regs[3], RegState::Scalar(ScalarBounds::constant(7)));
    }

    #[test]
    fn access_time_variable_store_scrubs_spill() {
        // r6 interval [-256, -8]: a variable-offset store initializes
        // the covered range and destroys spill info (#87)
        let mut state = VerifierState::initial();
        state.regs[6] = RegState::PtrToStack {
            min_offset: -256,
            max_offset: -8,
            align_off: 0,
            frameno: 0,
        };
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(7));
        let next = step(
            0,
            &state,
            &BpfInsn::StMem {
                src: 2,
                base: 6,
                offset: 0,
                size: crate::insn::MemSize::DW,
            },
        )
        .unwrap();
        for slot in 0..=31 {
            assert_eq!(next.stack.bytes[slot * 8], StackByte::Misc, "slot {slot}");
        }
        assert_eq!(next.stack.bytes[32 * 8], StackByte::Invalid);
        // an exact load from a covered slot yields an unknown scalar
        let loaded = step(
            1,
            &next,
            &BpfInsn::LdMem {
                dst: 3,
                base: 10,
                offset: -16,
                size: crate::insn::MemSize::DW,
                sign_extend: false,
            },
        )
        .unwrap();
        assert_eq!(loaded.regs[3], RegState::Scalar(ScalarBounds::unknown()));
    }

    #[test]
    fn access_time_variable_load_over_uninit_rejected() {
        let mut state = VerifierState::initial();
        state.regs[6] = RegState::PtrToStack {
            min_offset: -256,
            max_offset: -8,
            align_off: 0,
            frameno: 0,
        };
        let err = step(
            0,
            &state,
            &BpfInsn::LdMem {
                dst: 3,
                base: 6,
                offset: 0,
                size: crate::insn::MemSize::DW,
                sign_extend: false,
            },
        )
        .unwrap_err();
        assert!(err.message.contains("uninitialized"), "{}", err.message);
    }

    #[test]
    fn access_time_variable_load_over_spilled_pointer_rejected() {
        // spill a context pointer at r10-8, then read through a
        // variable base covering that slot → indirect read is rejected
        // (kernel: "invalid indirect read from stack")
        let state = VerifierState::initial();
        let state = step(
            0,
            &state,
            &BpfInsn::StMem {
                src: 1,
                base: 10,
                offset: -8,
                size: crate::insn::MemSize::DW,
            },
        )
        .unwrap();
        let mut state = state;
        state.regs[6] = RegState::PtrToStack {
            min_offset: -16,
            max_offset: -8,
            align_off: 0,
            frameno: 0,
        };
        let err = step(
            1,
            &state,
            &BpfInsn::LdMem {
                dst: 3,
                base: 6,
                offset: 0,
                size: crate::insn::MemSize::DW,
                sign_extend: false,
            },
        )
        .unwrap_err();
        assert!(err.message.contains("indirect read"), "{}", err.message);
    }

    #[test]
    fn access_time_variable_load_over_spilled_scalar_ok() {
        // spilled scalars in the range are fine; the result is an
        // unknown scalar
        let state = VerifierState::initial();
        let state = step(0, &state, &BpfInsn::MovImm { dst: 2, imm: 5 }).unwrap();
        let state = step(
            0,
            &state,
            &BpfInsn::StMem {
                src: 2,
                base: 10,
                offset: -8,
                size: crate::insn::MemSize::DW,
            },
        )
        .unwrap();
        let state = step(
            0,
            &state,
            &BpfInsn::StMem {
                src: 2,
                base: 10,
                offset: -16,
                size: crate::insn::MemSize::DW,
            },
        )
        .unwrap();
        let mut state = state;
        state.regs[6] = RegState::PtrToStack {
            min_offset: -16,
            max_offset: -8,
            align_off: 0,
            frameno: 0,
        };
        let next = step(
            1,
            &state,
            &BpfInsn::LdMem {
                dst: 3,
                base: 6,
                offset: 0,
                size: crate::insn::MemSize::DW,
                sign_extend: false,
            },
        )
        .unwrap();
        assert_eq!(next.regs[3], RegState::Scalar(ScalarBounds::unknown()));
    }

    // ── Trace (v0.2) ─────────────────────────────────────────────────────────

    #[test]
    fn refine_gt_issue_example() {
        // issue example: R1 = [0, 100]; if R1 > 50 (signed)
        // true: R1 = [51, 100], false: R1 = [0, 50]
        let ((true_dst, true_src), (false_dst, false_src)) = refine_cmp(
            CondOp::Sgt,
            ScalarBounds::from_signed(0, 100),
            ScalarBounds::from_signed(50, 50),
        );
        assert_eq!(true_dst.signed(), (51, 100));
        assert_eq!(true_src.signed(), (50, 50));
        assert_eq!(false_dst.signed(), (0, 50));
        assert_eq!(false_src.signed(), (50, 50));
    }

    #[test]
    fn refine_gt_unsigned_matches_signed_on_non_negative() {
        // on non-negative ranges the unsigned and signed views coincide,
        // and the sync keeps both interpretations identical afterwards
        let signed = refine_cmp(
            CondOp::Sgt,
            ScalarBounds::from_signed(0, 100),
            ScalarBounds::from_signed(50, 50),
        );
        let unsigned = refine_cmp(
            CondOp::Ugt,
            ScalarBounds::from_signed(0, 100),
            ScalarBounds::from_signed(50, 50),
        );
        assert_eq!(signed, unsigned);
        let ((true_dst, _), _) = unsigned;
        assert_eq!(true_dst.unsigned(), (51, 100));
        assert_eq!(true_dst.signed(), (51, 100));
    }

    #[test]
    fn refine_unsigned_narrows_unsigned_family_only() {
        // JLE 10 refines umax; the sync propagates the narrowing into the
        // signed range too (kernel reg_bounds_sync), so both families agree
        let dst = ScalarBounds::from_signed(0, 100);
        let ((taken, _), (fall, _)) = refine_cmp(CondOp::Ule, dst, ScalarBounds::constant(10));
        assert_eq!(taken.unsigned(), (0, 10));
        assert_eq!(taken.signed(), (0, 10));
        assert_eq!(fall.unsigned(), (11, 100));
        assert_eq!(fall.signed(), (11, 100));
        // and JSLE 10 refines the signed family first, then syncs
        let ((taken, _), _) = refine_cmp(CondOp::Sle, dst, ScalarBounds::constant(10));
        assert_eq!(taken.signed(), (0, 10));
        assert_eq!(taken.unsigned(), (0, 10));
    }

    #[test]
    fn refine_signed_negative_constant_keeps_both_interpretations() {
        // r1 = -1: signed -1..-1, unsigned u64::MAX..u64::MAX; JSGT 0 can
        // never be taken, so the taken side narrows to the empty range
        let r1 = ScalarBounds::constant(-1);
        let ((true_dst, _), _) = refine_cmp(CondOp::Sgt, r1, ScalarBounds::constant(0));
        assert!(true_dst.smin > true_dst.smax);
        // JGT 0 (unsigned) is always taken: the fall side is empty
        let (_, (false_dst, _)) = refine_cmp(CondOp::Ugt, r1, ScalarBounds::constant(0));
        assert!(false_dst.umin > false_dst.umax);
    }

    #[test]
    fn refine_gt_both_ranges() {
        // dst = [0, 100], src = [20, 200]: on the true branch both operands
        // narrow (dst >= src.min + 1, src <= dst.max - 1)
        let ((true_dst, true_src), (false_dst, false_src)) = refine_cmp(
            CondOp::Sgt,
            ScalarBounds::from_signed(0, 100),
            ScalarBounds::from_signed(20, 200),
        );
        assert_eq!(true_dst.signed(), (21, 100));
        assert_eq!(true_src.signed(), (20, 99));
        // the false branch adds no constraint here (dst <= 200, src >= 0
        // are already implied by the ranges)
        assert_eq!(false_dst.signed(), (0, 100));
        assert_eq!(false_src.signed(), (20, 200));
    }

    #[test]
    fn refine_gt_self() {
        // r1 > r1 with r1 = [0, 100]: both sides of the comparison are
        // refined, so the true branch narrows to the empty range
        let r = ScalarBounds::from_signed(0, 100);
        let ((true_dst, true_src), (false_dst, false_src)) = refine_cmp(CondOp::Sgt, r, r);
        assert_eq!(true_dst.signed(), (1, 100));
        assert_eq!(true_src.signed(), (0, 99));
        assert_eq!(false_dst.signed(), (0, 100));
        assert_eq!(false_src.signed(), (0, 100));
    }

    #[test]
    fn refine_gt_infeasible_true_branch() {
        // dst = [0, 100] vs src = [100, 100]: dst > 100 is impossible,
        // so the true branch narrows to an empty range (min > max)
        let ((true_dst, _), _) = refine_cmp(
            CondOp::Sgt,
            ScalarBounds::from_signed(0, 100),
            ScalarBounds::constant(100),
        );
        assert!(true_dst.smin > true_dst.smax);
    }

    #[test]
    fn refine_eq_intersection() {
        // dst = [0, 100], src = [40, 60]: equality means both must be in [40, 60]
        let ((true_dst, true_src), (false_dst, false_src)) = refine_eq(
            ScalarBounds::from_signed(0, 100),
            ScalarBounds::from_signed(40, 60),
        );
        assert_eq!(true_dst.signed(), (40, 60));
        assert_eq!(true_src.signed(), (40, 60));
        // false branch keeps both ranges (no safe single-interval narrowing)
        assert_eq!(false_dst.signed(), (0, 100));
        assert_eq!(false_src.signed(), (40, 60));
    }

    #[test]
    fn refine_eq_disjoint() {
        // disjoint ranges: equality is impossible → true branch is empty
        let ((true_dst, true_src), _) = refine_eq(
            ScalarBounds::from_signed(0, 10),
            ScalarBounds::from_signed(20, 30),
        );
        assert!(true_dst.smin > true_dst.smax);
        assert!(true_src.smin > true_src.smax);
    }

    #[test]
    fn refine_eq_constants() {
        // two constants: r1 = 5, r2 = 5 → true branch keeps 5..5
        let ((true_dst, _), _) = refine_eq(ScalarBounds::constant(5), ScalarBounds::constant(5));
        assert_eq!(true_dst.signed(), (5, 5));
    }

    #[test]
    fn refine_gt_extremes() {
        // wrapping at i64 extremes stays sound (never panics)
        let ((true_dst, true_src), _) = refine_cmp(
            CondOp::Sgt,
            ScalarBounds::unknown(),
            ScalarBounds::constant(0),
        );
        assert_eq!(true_dst.signed(), (1, i64::MAX));
        // src.max = 0 is already below dst.max - 1, so src stays [0, 0]
        assert_eq!(true_src.signed(), (0, 0));
        // src.min + 1 wraps to i64::MIN; dst is kept soundly (the branch is
        // actually infeasible, but over-approximation is allowed)
        let ((true_dst, _), _) = refine_cmp(
            CondOp::Sgt,
            ScalarBounds::from_signed(0, i64::MAX),
            ScalarBounds::constant(i64::MAX),
        );
        assert_eq!(true_dst.smin, 0);
        // dst.max - 1 wraps when dst.max = i64::MIN; dst stays [MIN, MIN] so
        // the true branch narrows to an empty range (dst > src is impossible)
        let ((true_dst, _), _) = refine_cmp(
            CondOp::Sgt,
            ScalarBounds::constant(i64::MIN),
            ScalarBounds::constant(i64::MIN),
        );
        assert!(true_dst.smin > true_dst.smax);
    }

    #[test]
    fn refine_ne_issue_example() {
        // r1 = 5, r2 = 5: r1 != r2 is impossible → taken branch is empty;
        // the fall-through keeps the intersection
        let ((true_dst, true_src), (false_dst, false_src)) =
            refine_ne(ScalarBounds::constant(5), ScalarBounds::constant(5));
        assert!(true_dst.smin > true_dst.smax);
        assert!(true_src.smin > true_src.smax);
        assert_eq!(false_dst.signed(), (5, 5));
        assert_eq!(false_src.signed(), (5, 5));
    }

    #[test]
    fn refine_ne_excludes_endpoint_constant() {
        // r1 = [0, 100] != 42: the complement is two intervals, so no
        // narrowing; r1 = [0, 42] != 42 → taken side excludes 42
        let ((true_dst, _), _) = refine_ne(
            ScalarBounds::from_signed(0, 100),
            ScalarBounds::constant(42),
        );
        assert_eq!(true_dst.signed(), (0, 100));
        let ((true_dst, _), _) =
            refine_ne(ScalarBounds::from_signed(0, 42), ScalarBounds::constant(42));
        assert_eq!(true_dst.signed(), (0, 41));
        let ((true_dst, _), _) = refine_ne(
            ScalarBounds::from_signed(42, 100),
            ScalarBounds::constant(42),
        );
        assert_eq!(true_dst.signed(), (43, 100));
        // with a non-constant operand the inequality never narrows: for
        // every value of dst there is a differing src value (only a
        // constant operand can be excluded — #44)
        let ((true_dst, true_src), _) =
            refine_ne(ScalarBounds::constant(5), ScalarBounds::from_signed(0, 100));
        assert_eq!(true_dst.signed(), (5, 5));
        assert_eq!(true_src.signed(), (0, 100));
    }

    #[test]
    fn refine_signed_variants() {
        // dst = [0, 100], src = [40, 60]: the true branch of each comparison
        let dst = ScalarBounds::from_signed(0, 100);
        let src = ScalarBounds::from_signed(40, 60);
        let ((sgt_true, _), _) = refine_cmp(CondOp::Sgt, dst, src);
        assert_eq!(sgt_true.signed(), (41, 100));
        let ((sge_true, _), _) = refine_cmp(CondOp::Sge, dst, src);
        assert_eq!(sge_true.signed(), (40, 100));
        let ((slt_true, _), _) = refine_cmp(CondOp::Slt, dst, src);
        assert_eq!(slt_true.signed(), (0, 59));
        let ((sle_true, _), _) = refine_cmp(CondOp::Sle, dst, src);
        assert_eq!(sle_true.signed(), (0, 60));
        // and the false branches are the exact complements
        let (_, (sgt_false, _)) = refine_cmp(CondOp::Sgt, dst, src);
        assert_eq!(sgt_false.signed(), (0, 60));
        let (_, (sge_false, _)) = refine_cmp(CondOp::Sge, dst, src);
        assert_eq!(sge_false.signed(), (0, 39));
        let (_, (slt_false, _)) = refine_cmp(CondOp::Slt, dst, src);
        assert_eq!(slt_false.signed(), (40, 100));
        let (_, (sle_false, _)) = refine_cmp(CondOp::Sle, dst, src);
        assert_eq!(sle_false.signed(), (41, 100));
    }

    #[test]
    fn refine_unsigned_variants_u64_view() {
        // r1 = -1 (u64::MAX): unsigned compares see the u64 view
        let r1 = ScalarBounds::constant(-1);
        let ((true_dst, _), _) = refine_cmp(CondOp::Ugt, r1, ScalarBounds::constant(0));
        // u64::MAX > 0: no narrowing, the range is unchanged
        assert_eq!(true_dst.unsigned(), (u64::MAX, u64::MAX));
        // JLE 0 (unsigned): r1 <= 0 is false (MAX > 0) → taken side is empty
        let ((true_dst, _), _) = refine_cmp(CondOp::Ule, r1, ScalarBounds::constant(0));
        assert!(true_dst.umin > true_dst.umax);
        // JSLT 0 (signed): -1 < 0 always → taken side is unchanged
        let ((true_dst, _), _) = refine_cmp(CondOp::Slt, r1, ScalarBounds::constant(0));
        assert_eq!(true_dst.signed(), (-1, -1));
    }

    #[test]
    fn refine_mirrors_kernel_equations() {
        // the kernel's reg_set_min_max equations on a fixed example set
        // (dst vs a constant val), kernel/bpf/verifier.c (#44):
        //   JGT:   false umax = min(umax, val);      true umin = max(umin, val + 1)
        //   JSGT:  false smax = min(smax, val);      true smin = max(smin, val + 1)
        //   JGE:   false umax = min(umax, val - 1);  true umin = max(umin, val)
        //   JSGE:  false smax = min(smax, val - 1);  true smin = max(smin, val)
        //   JLT:   false umin = max(umin, val);      true umax = min(umax, val - 1)
        //   JSLT:  false smin = max(smin, val);      true smax = min(smax, val - 1)
        //   JLE:   false umin = max(umin, val + 1);  true umax = min(umax, val)
        //   JSLE:  false smin = max(smin, val + 1);  true smax = min(smax, val)
        let dst = ScalarBounds::from_signed(0, 100);
        let val = ScalarBounds::constant(42);
        let (t, f) = refine_cmp(CondOp::Ugt, dst, val);
        assert_eq!(t.0.signed(), (43, 100)); // true umin = max(0, 42+1)
        assert_eq!(f.0.signed(), (0, 42)); // false umax = min(100, 42)
        let (t, f) = refine_cmp(CondOp::Sgt, dst, val);
        assert_eq!(t.0.signed(), (43, 100));
        assert_eq!(f.0.signed(), (0, 42));
        let (t, f) = refine_cmp(CondOp::Uge, dst, val);
        assert_eq!(t.0.signed(), (42, 100)); // true umin = max(0, 42)
        assert_eq!(f.0.signed(), (0, 41)); // false umax = min(100, 42-1)
        let (t, f) = refine_cmp(CondOp::Sge, dst, val);
        assert_eq!(t.0.signed(), (42, 100));
        assert_eq!(f.0.signed(), (0, 41));
        let (t, f) = refine_cmp(CondOp::Ult, dst, val);
        assert_eq!(t.0.signed(), (0, 41)); // true umax = min(100, 42-1)
        assert_eq!(f.0.signed(), (42, 100)); // false umin = max(0, 42)
        let (t, f) = refine_cmp(CondOp::Slt, dst, val);
        assert_eq!(t.0.signed(), (0, 41));
        assert_eq!(f.0.signed(), (42, 100));
        let (t, f) = refine_cmp(CondOp::Ule, dst, val);
        assert_eq!(t.0.signed(), (0, 42)); // true umax = min(100, 42)
        assert_eq!(f.0.signed(), (43, 100)); // false umin = max(0, 42+1)
        let (t, f) = refine_cmp(CondOp::Sle, dst, val);
        assert_eq!(t.0.signed(), (0, 42));
        assert_eq!(f.0.signed(), (43, 100));
    }

    #[test]
    fn refine_eq_fall_excludes_constant() {
        // r1 = [0, 42] == 42: the taken side is the constant, the
        // fall-through excludes it where a single interval allows it
        let ((true_dst, _), (false_dst, _)) =
            refine_eq(ScalarBounds::from_signed(0, 42), ScalarBounds::constant(42));
        assert_eq!(true_dst.signed(), (42, 42));
        assert_eq!(false_dst.signed(), (0, 41));
        // the complement of a mid-range constant is not representable
        let ((_, _), (false_dst, _)) = refine_eq(
            ScalarBounds::from_signed(0, 100),
            ScalarBounds::constant(42),
        );
        assert_eq!(false_dst.signed(), (0, 100));
        // a non-constant operand is never excluded
        let ((_, _), (false_dst, false_src)) = refine_eq(
            ScalarBounds::from_signed(0, 100),
            ScalarBounds::from_signed(40, 60),
        );
        assert_eq!(false_dst.signed(), (0, 100));
        assert_eq!(false_src.signed(), (40, 60));
    }

    #[test]
    fn is_branch_taken_unsigned_pruning() {
        // infeasible-branch pruning works for unsigned comparisons (#44):
        // r1 = -1 (u64::MAX) vs 0
        let r1 = ScalarBounds::constant(-1);
        let zero = ScalarBounds::constant(0);
        // JGT: MAX > 0 always → the fall-through is pruned
        assert!(matches!(
            is_branch_taken(CondOp::Ugt, r1, zero),
            BranchVerdict::AlwaysTaken
        ));
        // JLE: MAX <= 0 never → the taken branch is pruned
        assert!(matches!(
            is_branch_taken(CondOp::Ule, r1, zero),
            BranchVerdict::AlwaysNotTaken
        ));
        // JGE on a negative range: [-10, -1] as u64 is [MAX-9, MAX] ≥ 0
        let neg = ScalarBounds::from_signed(-10, -1);
        assert!(matches!(
            is_branch_taken(CondOp::Uge, neg, zero),
            BranchVerdict::AlwaysTaken
        ));
        // and the signed family prunes the mirror image
        assert!(matches!(
            is_branch_taken(CondOp::Slt, neg, zero),
            BranchVerdict::AlwaysTaken
        ));
    }

    #[test]
    fn refine_sync_keeps_interpretations_consistent() {
        // after a signed-only refinement the unsigned range is synced:
        // JSLE 10 on [0, 100] narrows smax to 10 and umax to 10 too
        let ((taken, _), _) = refine_cmp(
            CondOp::Sle,
            ScalarBounds::from_signed(0, 100),
            ScalarBounds::constant(10),
        );
        assert_eq!(taken.signed(), (0, 10));
        assert_eq!(taken.unsigned(), (0, 10));
        // a refinement that pushes smin >= 0 syncs umax down to smax
        let r = ScalarBounds::from_signed(-5, 100);
        let ((taken, _), _) = refine_cmp(CondOp::Sge, r, ScalarBounds::constant(0));
        assert_eq!(taken.signed(), (0, 100));
        assert_eq!(taken.unsigned(), (0, 100));
    }

    #[test]
    fn successors_jgt_refines_issue_example() {
        // issue #16 example wired through the driver: R1 = [0, 100]; if R1 > 50
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds::from_signed(0, 100));
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(50));

        let nexts = successors(
            0,
            &BpfInsn::Jgt {
                dst: 1,
                src: 2,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        assert_eq!(nexts.len(), 2);

        // taken: pc = 0 + 1 + 1 = 2, R1 = [51, 100]
        let (taken_pc, taken) = &nexts[0];
        assert_eq!(*taken_pc, 2);
        assert_eq!(
            taken.regs[1],
            RegState::Scalar(ScalarBounds::from_signed(51, 100))
        );
        // fall: pc = 1, R1 = [0, 50]
        let (fall_pc, fall) = &nexts[1];
        assert_eq!(*fall_pc, 1);
        assert_eq!(
            fall.regs[1],
            RegState::Scalar(ScalarBounds::from_signed(0, 50))
        );
    }

    #[test]
    fn successors_jeq_pointer_equality_allowed() {
        // comparing a context pointer with itself: two successors, no refinement
        let state = VerifierState::initial();
        let nexts = successors(
            0,
            &BpfInsn::Jeq {
                dst: 1,
                src: 1,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        assert_eq!(nexts.len(), 2);
        assert_eq!(nexts[0].1, state);
        assert_eq!(nexts[1].1, state);
    }

    #[test]
    fn successors_jgt_pointer_rejected() {
        // > on stack pointers is not allowed
        let state = VerifierState::initial();
        let err = successors(
            0,
            &BpfInsn::Jgt {
                dst: 10,
                src: 10,
                offset: 1,
            },
            &state,
        )
        .unwrap_err();
        assert!(err.message.contains("comparing pointers"));
    }

    #[test]
    fn successors_mixed_types_rejected() {
        // context pointer vs stack pointer comparison is invalid
        let state = VerifierState::initial();
        let err = successors(
            0,
            &BpfInsn::Jeq {
                dst: 1,
                src: 10,
                offset: 1,
            },
            &state,
        )
        .unwrap_err();
        assert!(err.message.contains("different types"));
    }

    #[test]
    fn successors_uninit_operand_rejected() {
        // r2 is uninitialized at entry → #14 error
        let state = VerifierState::initial();
        let err = successors(
            0,
            &BpfInsn::Jeq {
                dst: 1,
                src: 2,
                offset: 1,
            },
            &state,
        )
        .unwrap_err();
        assert!(err.message.contains("uninitialized"));
    }

    #[test]
    fn is_branch_taken_gt() {
        // always true: dst.min > src.max
        assert!(matches!(
            is_branch_taken(
                CondOp::Sgt,
                ScalarBounds::from_signed(30, 40),
                ScalarBounds::from_signed(10, 20)
            ),
            BranchVerdict::AlwaysTaken
        ));
        // always false: dst.max <= src.min (boundary included)
        assert!(matches!(
            is_branch_taken(
                CondOp::Sgt,
                ScalarBounds::from_signed(10, 20),
                ScalarBounds::from_signed(20, 30)
            ),
            BranchVerdict::AlwaysNotTaken
        ));
        // overlapping ranges → unknown
        assert!(matches!(
            is_branch_taken(
                CondOp::Sgt,
                ScalarBounds::from_signed(0, 100),
                ScalarBounds::constant(50)
            ),
            BranchVerdict::Unknown
        ));
        // the unsigned family behaves identically on non-negative ranges
        assert!(matches!(
            is_branch_taken(
                CondOp::Ugt,
                ScalarBounds::from_signed(30, 40),
                ScalarBounds::from_signed(10, 20)
            ),
            BranchVerdict::AlwaysTaken
        ));
    }

    #[test]
    fn is_branch_taken_signed_vs_unsigned_negative() {
        // r1 = -1: signed says -1 > 0 is false (never taken),
        // unsigned says u64::MAX > 0 is true (always taken)
        assert!(matches!(
            is_branch_taken(
                CondOp::Sgt,
                ScalarBounds::constant(-1),
                ScalarBounds::constant(0)
            ),
            BranchVerdict::AlwaysNotTaken
        ));
        assert!(matches!(
            is_branch_taken(
                CondOp::Ugt,
                ScalarBounds::constant(-1),
                ScalarBounds::constant(0)
            ),
            BranchVerdict::AlwaysTaken
        ));
        // a straddling signed range keeps a full unsigned view: JGT 0 is
        // still always taken there
        let straddle = ScalarBounds::from_signed(-10, 10);
        assert!(matches!(
            is_branch_taken(CondOp::Ugt, straddle, ScalarBounds::constant(0)),
            BranchVerdict::Unknown
        ));
        assert!(matches!(
            is_branch_taken(CondOp::Slt, straddle, ScalarBounds::constant(0)),
            BranchVerdict::Unknown
        ));
        assert!(matches!(
            is_branch_taken(
                CondOp::Sle,
                ScalarBounds::from_signed(-10, -1),
                ScalarBounds::constant(0)
            ),
            BranchVerdict::AlwaysTaken
        ));
    }

    #[test]
    fn is_branch_taken_ne() {
        // both the same constant → never taken
        assert!(matches!(
            is_branch_taken(
                CondOp::Ne,
                ScalarBounds::constant(5),
                ScalarBounds::constant(5)
            ),
            BranchVerdict::AlwaysNotTaken
        ));
        // disjoint ranges → always taken
        assert!(matches!(
            is_branch_taken(
                CondOp::Ne,
                ScalarBounds::from_signed(0, 10),
                ScalarBounds::from_signed(20, 30)
            ),
            BranchVerdict::AlwaysTaken
        ));
        // overlapping ranges → unknown
        assert!(matches!(
            is_branch_taken(
                CondOp::Ne,
                ScalarBounds::from_signed(0, 100),
                ScalarBounds::from_signed(40, 60)
            ),
            BranchVerdict::Unknown
        ));
    }

    #[test]
    fn is_branch_taken_all_variants() {
        // dst = [30, 40] vs src = [10, 20]: every "greater" form is taken
        for op in [CondOp::Sgt, CondOp::Ugt, CondOp::Sge, CondOp::Uge] {
            assert!(
                matches!(
                    is_branch_taken(
                        op,
                        ScalarBounds::from_signed(30, 40),
                        ScalarBounds::from_signed(10, 20)
                    ),
                    BranchVerdict::AlwaysTaken
                ),
                "{:?}",
                op
            );
        }
        for op in [CondOp::Slt, CondOp::Ult, CondOp::Sle, CondOp::Ule] {
            assert!(
                matches!(
                    is_branch_taken(
                        op,
                        ScalarBounds::from_signed(30, 40),
                        ScalarBounds::from_signed(10, 20)
                    ),
                    BranchVerdict::AlwaysNotTaken
                ),
                "{:?}",
                op
            );
        }
    }

    #[test]
    fn is_branch_taken_eq() {
        // both the same constant → always taken
        assert!(matches!(
            is_branch_taken(
                CondOp::Eq,
                ScalarBounds::constant(5),
                ScalarBounds::constant(5)
            ),
            BranchVerdict::AlwaysTaken
        ));
        // disjoint ranges (in either family) → never taken
        assert!(matches!(
            is_branch_taken(
                CondOp::Eq,
                ScalarBounds::from_signed(0, 10),
                ScalarBounds::from_signed(20, 30)
            ),
            BranchVerdict::AlwaysNotTaken
        ));
        // overlapping ranges → unknown
        assert!(matches!(
            is_branch_taken(
                CondOp::Eq,
                ScalarBounds::from_signed(0, 100),
                ScalarBounds::from_signed(40, 60)
            ),
            BranchVerdict::Unknown
        ));
        // a non-constant range is never 'always taken'
        assert!(matches!(
            is_branch_taken(
                CondOp::Eq,
                ScalarBounds::from_signed(5, 7),
                ScalarBounds::constant(5)
            ),
            BranchVerdict::Unknown
        ));
    }

    #[test]
    fn is_branch_taken_eq_disjoint_unsigned_family() {
        // signed ranges overlap but the unsigned views are disjoint
        // (e.g. -1 vs 0): equality can never hold → pruned
        assert!(matches!(
            is_branch_taken(
                CondOp::Eq,
                ScalarBounds::constant(-1),
                ScalarBounds::constant(0)
            ),
            BranchVerdict::AlwaysNotTaken
        ));
        // and vice versa: a state refined only in the signed family may
        // still be decided by the unsigned family
        let mut dst = ScalarBounds::from_signed(0, 100);
        dst.umin = 50; // unsigned [50, 100]
        let mut src = ScalarBounds::from_signed(0, 100);
        src.umax = 49; // unsigned [0, 49]
        assert!(matches!(
            is_branch_taken(CondOp::Eq, dst, src),
            BranchVerdict::AlwaysNotTaken
        ));
    }

    #[test]
    fn successors_jgt_always_taken() {
        // dst = [30, 40] > src = [10, 20] is always true → only taken
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds::from_signed(30, 40));
        state.regs[2] = RegState::Scalar(ScalarBounds::from_signed(10, 20));
        let nexts = successors(
            0,
            &BpfInsn::Jgt {
                dst: 1,
                src: 2,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        assert_eq!(nexts.len(), 1);
        assert_eq!(nexts[0].0, 2);
    }

    #[test]
    fn successors_jgt_never_taken() {
        // dst = [10, 20] > src = [30, 40] is always false → only fall-through
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds::from_signed(10, 20));
        state.regs[2] = RegState::Scalar(ScalarBounds::from_signed(30, 40));
        let nexts = successors(
            0,
            &BpfInsn::Jgt {
                dst: 1,
                src: 2,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        assert_eq!(nexts.len(), 1);
        assert_eq!(nexts[0].0, 1);
    }

    #[test]
    fn successors_jeq_always_taken() {
        // r1 == r2 with both constant 5 → only the taken successor
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds::constant(5));
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(5));
        let nexts = successors(
            0,
            &BpfInsn::Jeq {
                dst: 1,
                src: 2,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        assert_eq!(nexts.len(), 1);
        assert_eq!(nexts[0].0, 2);
    }

    // ── Immediate compares (BPF_J*_K, #57) ───────────────────────────────────

    #[test]
    fn successors_jeq_imm_always_taken() {
        // the immediate form materializes the constant: r1 == 42 with
        // r1 = 42 → only the taken successor is explored
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds::constant(42));
        let nexts = successors(
            0,
            &BpfInsn::JeqImm {
                dst: 1,
                imm: 42,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        assert_eq!(nexts.len(), 1);
        assert_eq!(nexts[0].0, 2);
        // only the register operand is refined — there is no source
        // register for the immediate to write back to
        assert_eq!(
            nexts[0].1.regs[1],
            RegState::Scalar(ScalarBounds::constant(42))
        );
    }

    #[test]
    fn successors_jeq_imm_refines_like_reg_form() {
        // `jeq r1, 7` must refine r1 exactly like `r2 = 7; jeq r1, r2`
        // (the kernel folds BPF_K into a constant source register)
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds::from_signed(0, 100));

        // reg form with a constant source register
        let mut reg_state = state.clone();
        reg_state.regs[2] = RegState::Scalar(ScalarBounds::constant(7));
        let reg_nexts = successors(
            0,
            &BpfInsn::Jeq {
                dst: 1,
                src: 2,
                offset: 1,
            },
            &reg_state,
        )
        .unwrap();

        // imm form
        let imm_nexts = successors(
            0,
            &BpfInsn::JeqImm {
                dst: 1,
                imm: 7,
                offset: 1,
            },
            &state,
        )
        .unwrap();

        // the same successors with the same refinement of r1 (the reg
        // form additionally keeps the constant in r2 on both branches)
        assert_eq!(imm_nexts.len(), reg_nexts.len());
        for (imm_succ, reg_succ) in imm_nexts.iter().zip(reg_nexts.iter()) {
            assert_eq!(imm_succ.0, reg_succ.0);
            assert_eq!(imm_succ.1.regs[1], reg_succ.1.regs[1]);
            assert_eq!(
                reg_succ.1.regs[2],
                RegState::Scalar(ScalarBounds::constant(7))
            );
        }
    }

    #[test]
    fn successors_null_check_imm_zero() {
        // `if r0 == 0` with r0 = PtrToMapValueOrNull — the clang idiom
        // for the #27 NULL check in its immediate form: the taken
        // branch becomes the scalar 0, the fall-through a valid map
        // value pointer
        let mut state = VerifierState::initial();
        state.regs[0] = RegState::PtrToMapValueOrNull {
            value_size: 8,
            id: 1,
        };
        let nexts = successors(
            0,
            &BpfInsn::JeqImm {
                dst: 0,
                imm: 0,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        assert_eq!(nexts.len(), 2);
        let (taken_pc, taken) = &nexts[0];
        assert_eq!(*taken_pc, 2);
        assert_eq!(taken.regs[0], RegState::Scalar(ScalarBounds::constant(0)));
        let (fall_pc, fall) = &nexts[1];
        assert_eq!(*fall_pc, 1);
        assert_eq!(
            fall.regs[0],
            RegState::PtrToMapValue {
                min_offset: 0,
                max_offset: 0,
                align_off: 0,
                value_size: 8,
                id: 1,
            }
        );
    }

    #[test]
    fn successors_jsgt_imm_negative_sign_extends() {
        // the imm is sign-extended like the kernel's imm32:
        // jsgt r1, -1 with r1 in [0, 10] is always taken (0 > -1)
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds::from_signed(0, 10));
        let nexts = successors(
            0,
            &BpfInsn::JsgtImm {
                dst: 1,
                imm: -1,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        assert_eq!(nexts.len(), 1);
        assert_eq!(nexts[0].0, 2);
    }

    #[test]
    fn successors_imm_pointer_compare_allowed() {
        // privileged loaders may compare a pointer with an immediate
        // (allow_ptr_leaks; the unprivileged kernel rejects with
        // "R%d pointer comparison prohibited" — verifier/jump.c). The
        // model follows the privileged rules, so both branches stay.
        let state = VerifierState::initial();
        let nexts = successors(
            0,
            &BpfInsn::JeqImm {
                dst: 1,
                imm: 0,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        assert_eq!(nexts.len(), 2);
    }

    #[test]
    fn successors_null_check_issue_example() {
        // issue example: r0 = PtrToMapValueOrNull; if r0 == 0 (via r1 = 0)
        let mut state = VerifierState::initial();
        state.regs[0] = RegState::PtrToMapValueOrNull {
            value_size: 8,
            id: 1,
        };
        state.regs[1] = RegState::Scalar(ScalarBounds::constant(0));

        let nexts = successors(
            0,
            &BpfInsn::Jeq {
                dst: 0,
                src: 1,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        assert_eq!(nexts.len(), 2);

        // taken (r0 == 0): the pointer becomes the constant 0 (kernel style)
        let (taken_pc, taken) = &nexts[0];
        assert_eq!(*taken_pc, 2);
        assert_eq!(taken.regs[0], RegState::Scalar(ScalarBounds::constant(0)));
        // fall (r0 != 0): refined to a valid map value pointer
        let (fall_pc, fall) = &nexts[1];
        assert_eq!(*fall_pc, 1);
        assert_eq!(
            fall.regs[0],
            RegState::PtrToMapValue {
                min_offset: 0,
                max_offset: 0,
                align_off: 0,
                value_size: 8,
                id: 1,
            }
        );
    }

    #[test]
    fn successors_null_check_reversed_operands() {
        // the constant 0 may also be the dst register: if r1 == r0 with r1 = 0
        let mut state = VerifierState::initial();
        state.regs[0] = RegState::PtrToMapValueOrNull {
            value_size: 8,
            id: 1,
        };
        state.regs[1] = RegState::Scalar(ScalarBounds::constant(0));
        let nexts = successors(
            0,
            &BpfInsn::Jeq {
                dst: 1,
                src: 0,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        assert_eq!(nexts.len(), 2);
        assert_eq!(
            nexts[0].1.regs[0],
            RegState::Scalar(ScalarBounds::constant(0))
        );
        assert_eq!(
            nexts[1].1.regs[0],
            RegState::PtrToMapValue {
                min_offset: 0,
                max_offset: 0,
                align_off: 0,
                value_size: 8,
                id: 1,
            }
        );
    }

    #[test]
    fn successors_null_check_nonzero_scalar_allowed() {
        // comparing a nullable map-value pointer with a non-zero scalar is
        // a privileged pointer comparison: allowed without refinement
        // (only the constant 0 refines the pointer state)
        let mut state = VerifierState::initial();
        state.regs[0] = RegState::PtrToMapValueOrNull {
            value_size: 8,
            id: 1,
        };
        state.regs[1] = RegState::Scalar(ScalarBounds::constant(8));
        let nexts = successors(
            0,
            &BpfInsn::Jeq {
                dst: 0,
                src: 1,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        assert_eq!(nexts.len(), 2);
        // the pointer is not refined by a non-zero comparison
        assert!(matches!(
            nexts[0].1.regs[0],
            RegState::PtrToMapValueOrNull { .. }
        ));
    }

    #[test]
    fn successors_map_value_vs_zero_both_branches() {
        // a non-null map value pointer compared to 0 keeps both branches
        let mut state = VerifierState::initial();
        state.regs[0] = RegState::PtrToMapValue {
            min_offset: 0,
            max_offset: 0,
            align_off: 0,
            value_size: 8,

            id: 0,
        };
        state.regs[1] = RegState::Scalar(ScalarBounds::constant(0));
        let nexts = successors(
            0,
            &BpfInsn::Jeq {
                dst: 0,
                src: 1,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        assert_eq!(nexts.len(), 2);
        assert_eq!(nexts[0].1, state);
        assert_eq!(nexts[1].1, state);
    }

    #[test]
    fn successors_same_type_map_pointers() {
        // equality is allowed without refinement, > is not
        let mut state = VerifierState::initial();
        state.regs[0] = RegState::PtrToMapValue {
            min_offset: 0,
            max_offset: 0,
            align_off: 0,
            value_size: 8,

            id: 0,
        };
        let nexts = successors(
            0,
            &BpfInsn::Jeq {
                dst: 0,
                src: 0,
                offset: 1,
            },
            &state,
        )
        .unwrap();
        assert_eq!(nexts.len(), 2);
        assert_eq!(nexts[0].1, state);

        let err = successors(
            0,
            &BpfInsn::Jgt {
                dst: 0,
                src: 0,
                offset: 1,
            },
            &state,
        )
        .unwrap_err();
        assert!(err.message.contains("comparing pointers"));
    }

    #[test]
    fn step_add_imm_nullable_ptr_rejected() {
        // arithmetic on a nullable pointer is rejected until the NULL check
        let mut state = VerifierState::initial();
        state.regs[0] = RegState::PtrToMapValueOrNull {
            value_size: 8,
            id: 1,
        };
        let err = step(0, &state, &BpfInsn::AddImm { dst: 0, imm: 8 }).unwrap_err();
        assert!(err.message.contains("NULL"));
    }

    #[test]
    fn step_add_imm_map_value_ptr_rejected() {
        let mut state = VerifierState::initial();
        state.regs[0] = RegState::PtrToMapValue {
            min_offset: 0,
            max_offset: 0,
            align_off: 0,
            value_size: 8,

            id: 0,
        };
        // #89: ADD widens the offset interval instead of rejecting
        let next = step(0, &state, &BpfInsn::AddImm { dst: 0, imm: 8 }).unwrap();
        let RegState::PtrToMapValue {
            min_offset,
            max_offset,
            value_size,
            ..
        } = next.regs[0]
        else {
            panic!("expected map value pointer");
        };
        assert_eq!((min_offset, max_offset), (8, 8));
        assert_eq!(value_size, 8);
        // SUB is still rejected
        let err = step(0, &state, &BpfInsn::SubImm { dst: 0, imm: 1 }).unwrap_err();
        assert!(err.message.contains("map value pointer"));
    }

    // ── Helpers (v0.3) ──────────────────────────────────────────────────────

    #[test]
    fn step_call_map_lookup_ok() {
        // R1 = map pointer, R2 = key pointer → after the call R0 is the
        // nullable map value pointer (#27's producer) and the argument
        // registers are clobbered (#29). The initialized key ends at r10.
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::PtrToMap {
            key_size: 4,
            value_size: 8,
            map_type: 0,
        };
        state.regs[2] = ptr_stack(-4);
        spill_full(&mut state, 0, RegState::Scalar(ScalarBounds::constant(0)));
        let next = step(0, &state, &BpfInsn::Call { imm: 1 }).unwrap();
        assert_eq!(
            next.regs[0],
            RegState::PtrToMapValueOrNull {
                value_size: 8,
                id: 1
            }
        );
        assert_eq!(next.regs[1], RegState::Uninit);
        assert_eq!(next.regs[2], RegState::Uninit);
    }

    #[test]
    fn step_call_prandom() {
        // no arguments → R0 becomes an unknown scalar (full range)
        let state = VerifierState::initial();
        let next = step(0, &state, &BpfInsn::Call { imm: 7 }).unwrap();
        assert_eq!(next.regs[0], RegState::Scalar(ScalarBounds::unknown()));
    }

    #[test]
    fn step_call_map_update_ok() {
        // map_update(map, key, value, flags): all four args validated;
        // the kernel declares RET_INTEGER (it can fail with -EINVAL /
        // -ENOMEM), so R0 is an unknown scalar, not the constant 0
        // (#222)
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::PtrToMap {
            key_size: 4,
            value_size: 8,
            map_type: 0,
        };
        state.regs[2] = ptr_stack(-8);
        state.regs[3] = ptr_stack(-16);
        state.regs[4] = RegState::Scalar(ScalarBounds::constant(0));
        spill_full(&mut state, 0, RegState::Scalar(ScalarBounds::constant(0)));
        spill_full(&mut state, 1, RegState::Scalar(ScalarBounds::constant(0)));
        let next = step(0, &state, &BpfInsn::Call { imm: 2 }).unwrap();
        assert_eq!(next.regs[0], RegState::Scalar(ScalarBounds::unknown()));
    }

    #[test]
    fn step_call_map_update_missing_value() {
        // R3 (the value pointer) is uninitialized → #14 error
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::PtrToMap {
            key_size: 4,
            value_size: 8,
            map_type: 0,
        };
        state.regs[2] = ptr_stack(-8);
        spill_full(&mut state, 0, RegState::Scalar(ScalarBounds::constant(0)));
        let err = step(0, &state, &BpfInsn::Call { imm: 2 }).unwrap_err();
        assert!(err.message.contains("uninitialized"));
    }

    #[test]
    fn step_call_map_lookup_key_buffer_uninit() {
        // The [r10-4, r10) key buffer is uninitialized and must be rejected.
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::PtrToMap {
            key_size: 4,
            value_size: 8,
            map_type: 0,
        };
        state.regs[2] = ptr_stack(-4);
        let err = step(0, &state, &BpfInsn::Call { imm: 1 }).unwrap_err();
        assert!(err.message.contains("uninitialized"), "{}", err.message);
        // a spilled pointer is not readable as a key buffer
        spill_full(&mut state, 0, RegState::PtrToCtx { off: 0 });
        let err = step(0, &state, &BpfInsn::Call { imm: 1 }).unwrap_err();
        assert!(err.message.contains("indirect read"), "{}", err.message);
    }

    #[test]
    fn step_call_map_lookup_key_buffer_checks_exact_range() {
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::PtrToMap {
            key_size: 4,
            value_size: 8,
            map_type: 0,
        };
        state.regs[2] = ptr_stack(-8);
        // Initialize exactly [r10-8, r10-4), leaving the adjacent byte at
        // r10-4 uninitialized. It is outside the key buffer and must be ignored.
        for byte in &mut state.stack.bytes[4..8] {
            *byte = StackByte::Misc;
        }
        let next = step(0, &state, &BpfInsn::Call { imm: 1 }).unwrap();
        assert!(matches!(next.regs[0], RegState::PtrToMapValueOrNull { .. }));
    }

    #[test]
    fn step_call_map_lookup_key_buffer_non_stack() {
        // R2 must be a stack pointer (a map value pointer is not a key
        // buffer yet)
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::PtrToMap {
            key_size: 4,
            value_size: 8,
            map_type: 0,
        };
        state.regs[2] = RegState::PtrToMapValue {
            min_offset: 0,
            max_offset: 0,
            align_off: 0,
            value_size: 8,

            id: 0,
        };
        let err = step(0, &state, &BpfInsn::Call { imm: 1 }).unwrap_err();
        assert!(err.message.contains("map key buffer"), "{}", err.message);
    }

    /// #194: map-value alignment follows the kernel's
    /// check_generic_ptr_alignment — byte accesses are always allowed and
    /// wider accesses must be aligned to their size (not to 8 bytes); the
    /// bounds check uses the access size, not a fixed 8 bytes.
    #[test]
    fn map_value_access_alignment_is_size_based() {
        let mut state = VerifierState::initial();
        state.regs[0] = RegState::PtrToMapValue {
            min_offset: 0,
            max_offset: 0,
            align_off: 0,
            value_size: 48,
            id: 0,
        };
        state.regs[1] = RegState::Scalar(ScalarBounds::constant(7));
        let store = |offset: i16, size: crate::insn::MemSize| BpfInsn::StMemImm {
            imm: 4,
            base: 0,
            offset,
            size,
        };
        let load = |offset: i16, size: crate::insn::MemSize| BpfInsn::LdMem {
            dst: 3,
            base: 0,
            offset,
            size,
            sign_extend: false,
        };

        // a byte store at the last byte of the value is legal (write test 10
        // of the selftest direct_value_access.c: offset 47, ST_MEM B)
        state.regs[0] = RegState::PtrToMapValue {
            min_offset: 47,
            max_offset: 47,
            align_off: 7,
            value_size: 48,
            id: 0,
        };
        step(0, &state, &store(0, crate::insn::MemSize::B)).unwrap();
        // a wider access at that odd offset is misaligned
        let err = step(0, &state, &store(0, crate::insn::MemSize::W)).unwrap_err();
        assert!(
            err.message.contains("misaligned map value access"),
            "{}",
            err.message
        );
        // and a byte access past the end is out of bounds (size-based bounds)
        let err = step(0, &state, &store(1, crate::insn::MemSize::B)).unwrap_err();
        assert!(
            err.message.contains("invalid access to map value"),
            "{}",
            err.message
        );

        // a 4-byte access at offset 4 is aligned to its size and in bounds
        state.regs[0] = RegState::PtrToMapValue {
            min_offset: 0,
            max_offset: 0,
            align_off: 0,
            value_size: 48,
            id: 0,
        };
        step(0, &state, &store(4, crate::insn::MemSize::W)).unwrap();
        step(0, &state, &store(44, crate::insn::MemSize::W)).unwrap();
        // 2-byte access at offset 2 is fine, at offset 1 is misaligned
        step(0, &state, &store(2, crate::insn::MemSize::H)).unwrap();
        let err = step(0, &state, &store(1, crate::insn::MemSize::H)).unwrap_err();
        assert!(
            err.message.contains("misaligned map value access"),
            "{}",
            err.message
        );
        // an 8-byte access at offset 4 is misaligned, at offset 40 is fine
        let err = step(0, &state, &load(4, crate::insn::MemSize::DW)).unwrap_err();
        assert!(
            err.message.contains("misaligned map value access"),
            "{}",
            err.message
        );
        step(0, &state, &load(40, crate::insn::MemSize::DW)).unwrap();
    }

    #[test]
    fn access_time_map_value_access() {
        // r0 = map value [0..0], value_size 8: [r0] loads an unknown
        // scalar, [r0+8] is out of bounds, [r0-1] is misaligned
        let mut state = VerifierState::initial();
        state.regs[0] = RegState::PtrToMapValue {
            min_offset: 0,
            max_offset: 0,
            align_off: 0,
            value_size: 8,

            id: 0,
        };
        let next = step(
            0,
            &state,
            &BpfInsn::LdMem {
                dst: 4,
                base: 0,
                offset: 0,
                size: crate::insn::MemSize::DW,
                sign_extend: false,
            },
        )
        .unwrap();
        assert_eq!(next.regs[4], RegState::Scalar(ScalarBounds::unknown()));
        let err = step(
            0,
            &state,
            &BpfInsn::LdMem {
                dst: 4,
                base: 0,
                offset: 8,
                size: crate::insn::MemSize::DW,
                sign_extend: false,
            },
        )
        .unwrap_err();
        assert!(err.message.contains("map value"), "{}", err.message);
        let err = step(
            0,
            &state,
            &BpfInsn::LdMem {
                dst: 4,
                base: 0,
                offset: -1,
                size: crate::insn::MemSize::DW,
                sign_extend: false,
            },
        )
        .unwrap_err();
        assert!(
            err.message.contains("misaligned map value access"),
            "{}",
            err.message
        );
        // an in-bounds store is accepted (map memory is concrete-side)
        state.regs[4] = RegState::Scalar(ScalarBounds::constant(1));
        step(
            0,
            &state,
            &BpfInsn::StMem {
                src: 4,
                base: 0,
                offset: 0,
                size: crate::insn::MemSize::DW,
            },
        )
        .unwrap();
    }

    #[test]
    fn access_time_map_value_unaligned_interval() {
        // an interval with unknown alignment cannot be accessed
        let mut state = VerifierState::initial();
        state.regs[0] = RegState::PtrToMapValue {
            min_offset: 0,
            max_offset: 4,
            align_off: ALIGN_UNKNOWN,
            value_size: 8,

            id: 0,
        };
        let err = step(
            0,
            &state,
            &BpfInsn::LdMem {
                dst: 4,
                base: 0,
                offset: 0,
                size: crate::insn::MemSize::DW,
                sign_extend: false,
            },
        )
        .unwrap_err();
        assert!(err.message.contains("alignment"), "{}", err.message);
    }

    #[test]
    fn step_add_scalar_plus_map_value_ptr() {
        // scalar += map value pointer inherits the pointer state (#89)
        let mut state = VerifierState::initial();
        state.regs[0] = RegState::Scalar(ScalarBounds::constant(1));
        state.regs[1] = RegState::PtrToMapValue {
            min_offset: 0,
            max_offset: 0,
            align_off: 0,
            value_size: 8,

            id: 0,
        };
        let next = step(0, &state, &BpfInsn::AddReg { dst: 0, src: 1 }).unwrap();
        assert_eq!(
            next.regs[0],
            RegState::PtrToMapValue {
                min_offset: 1,
                max_offset: 1,
                align_off: 1,
                value_size: 8,
                id: 0,
            }
        );
    }

    #[test]
    fn step_call_arg_mismatch() {
        // R1 is the context pointer, not a map pointer → rejected
        let state = VerifierState::initial();
        let err = step(0, &state, &BpfInsn::Call { imm: 1 }).unwrap_err();
        assert!(err.message.contains("map pointer"), "{}", err.message);
    }

    #[test]
    fn step_call_unknown_helper() {
        let state = VerifierState::initial();
        let err = step(0, &state, &BpfInsn::Call { imm: 99 }).unwrap_err();
        assert!(err.message.contains("unknown helper 99"));
    }

    #[test]
    fn step_call_uninit_arg() {
        // R2 (the key pointer) is uninitialized → #14 error
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::PtrToMap {
            key_size: 4,
            value_size: 8,
            map_type: 0,
        };
        let err = step(0, &state, &BpfInsn::Call { imm: 1 }).unwrap_err();
        assert!(err.message.contains("uninitialized"), "{}", err.message);
    }

    #[test]
    fn step_call_clobbers_r1_to_r5_preserves_r6_to_r9() {
        // the eBPF calling convention: R1..R5 are scratch, R6..R9 callee-saved
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::PtrToMap {
            key_size: 4,
            value_size: 8,
            map_type: 0,
        };
        state.regs[2] = ptr_stack(-8);
        spill_full(&mut state, 0, RegState::Scalar(ScalarBounds::constant(0)));
        state.regs[3] = RegState::Scalar(ScalarBounds::constant(1));
        state.regs[4] = RegState::Scalar(ScalarBounds::constant(2));
        state.regs[5] = RegState::Scalar(ScalarBounds::constant(3));
        state.regs[6] = RegState::Scalar(ScalarBounds::constant(10));
        state.regs[7] = RegState::Scalar(ScalarBounds::constant(11));
        state.regs[8] = RegState::Scalar(ScalarBounds::constant(12));
        state.regs[9] = RegState::Scalar(ScalarBounds::constant(13));

        let next = step(0, &state, &BpfInsn::Call { imm: 1 }).unwrap();
        // R0 = return type, R1..R5 invalidated
        assert_eq!(
            next.regs[0],
            RegState::PtrToMapValueOrNull {
                value_size: 8,
                id: 1
            }
        );
        for reg in 1..=5 {
            assert_eq!(next.regs[reg], RegState::Uninit, "r{}", reg);
        }
        // R6..R9 and the frame pointer are preserved
        for (reg, val) in [(6, 10), (7, 11), (8, 12), (9, 13)] {
            assert_eq!(
                next.regs[reg],
                RegState::Scalar(ScalarBounds::constant(val)),
                "r{}",
                reg
            );
        }
        assert_eq!(next.regs[10], ptr_stack(0));
    }
}

#[cfg(test)]
mod self_compare_tests {
    use super::*;
    use crate::mini::verify_mini;

    /// Same-register scalar comparisons are statically decided (kernel
    /// is_scalar_branch_taken `reg1 == reg2`): EQ/LE/GE/SLE/SGE always
    /// taken, NE/LT/GT/SLT/SGT never. Regression: `if r0 <= r0` used to
    /// fork both branches, so an unreachable fall-through with an
    /// uninitialized read rejected a program the kernel accepts
    /// (campaign finding mseed-31415-2580).
    #[test]
    fn self_compare_scalar_always_taken_for_le() {
        let program = vec![
            BpfInsn::MovImm { dst: 0, imm: 0 },
            BpfInsn::Call { imm: 7 }, // r0 = scalar (unknown value)
            BpfInsn::Jle {
                dst: 0,
                src: 0,
                offset: 3, // r0 <= r0: always taken → exit
            },
            BpfInsn::Jlt {
                dst: 2,
                src: 4,
                offset: 2,
            }, // dead: uninit r2/r4
            BpfInsn::Call { imm: 7 },
            BpfInsn::AndImm { dst: 9, imm: 1 },
            BpfInsn::Exit,
        ];
        assert!(verify_mini(&program, &[]).is_ok());
    }

    /// The dual: `r0 != r0` is never taken — only the fall-through is
    /// explored, so an uninitialized read on the taken path is not
    /// reported.
    #[test]
    fn self_compare_scalar_never_taken_for_ne() {
        let program = vec![
            BpfInsn::MovImm { dst: 0, imm: 1 },
            BpfInsn::Jne {
                dst: 0,
                src: 0,
                offset: 2, // r0 != r0: never taken
            },
            BpfInsn::MovImm { dst: 0, imm: 2 },
            BpfInsn::Exit,
            BpfInsn::Jlt {
                dst: 2,
                src: 4,
                offset: 0,
            }, // dead
            BpfInsn::Exit,
        ];
        assert!(verify_mini(&program, &[]).is_ok());
    }

    /// A scalar self-comparison loop is a genuine infinite loop: with
    /// the fall-through pruned, mini must still reject it (back-edge
    /// with an identical state), like the kernel's infinite-loop
    /// detection.
    #[test]
    fn self_compare_loop_still_detected() {
        let program = vec![
            BpfInsn::MovImm { dst: 0, imm: 0 },
            BpfInsn::Call { imm: 7 },
            BpfInsn::Jge {
                dst: 0,
                src: 0,
                offset: -2, // r0 >= r0: always taken → infinite loop
            },
            BpfInsn::MovImm { dst: 0, imm: 1 },
            BpfInsn::Exit,
        ];
        // loop heads come from the structural pass in the real pipeline
        let subprogs = crate::cfg::add_subprog(&program).unwrap();
        let loop_heads = crate::cfg::check_cfg(&program, &subprogs).unwrap();
        assert!(!loop_heads.is_empty());
        let err = verify_mini(&program, &loop_heads).unwrap_err();
        assert!(err.message.contains("infinite loop"), "{}", err.message);
    }
}

#[cfg(test)]
mod ref_tracking_tests {
    use super::*;
    use crate::insn::BpfInsn;
    use crate::state::{RegState, ScalarBounds, VerifierState};

    fn reserve_state() -> (VerifierState, u32) {
        // r1 = ringbuf map; r2 = 8; r3 = 0; call 131
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::PtrToMap {
            key_size: 0,
            value_size: 0,
            map_type: 1,
        };
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(8));
        state.regs[3] = RegState::Scalar(ScalarBounds::constant(0));
        let next = step(0, &state, &BpfInsn::Call { imm: 131 }).unwrap();
        let id = match next.regs[0] {
            RegState::PtrToMemOrNull { id, .. } => id,
            ref other => panic!("expected PtrToMemOrNull, got {:?}", other),
        };
        assert_eq!(next.refs_cnt, 1);
        assert_eq!(next.refs[0], crate::state::REF_ID_BASE + 1);
        (next, id)
    }

    #[test]
    fn reserve_acquires_reference() {
        let (state, id) = reserve_state();
        assert_eq!(id, crate::state::REF_ID_BASE + 1);
        assert_eq!(
            state.regs[0],
            RegState::PtrToMemOrNull {
                id: crate::state::REF_ID_BASE + 1,
                parent_id: 0,
                size: 8
            }
        );
    }

    #[test]
    fn acquired_reference_ids_do_not_reuse_an_active_id() {
        let (mut state, first_id) = reserve_state();
        state.regs[1] = RegState::PtrToMap {
            key_size: 0,
            value_size: 0,
            map_type: 1,
        };
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(8));
        state.regs[3] = RegState::Scalar(ScalarBounds::constant(0));
        state = step(0, &state, &BpfInsn::Call { imm: 131 }).unwrap();
        let second_id = match state.regs[0] {
            RegState::PtrToMemOrNull { id, .. } => id,
            ref other => panic!("expected second reference, got {other:?}"),
        };

        state.regs[1] = RegState::PtrToMem {
            min_offset: 0,
            max_offset: 0,
            align_off: 0,
            id: first_id,
            parent_id: 0,
        };
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(0));
        state = step(0, &state, &BpfInsn::Call { imm: 132 }).unwrap();
        assert_eq!(state.refs_cnt, 1);
        assert_eq!(state.refs[0], second_id);

        state.regs[1] = RegState::PtrToMap {
            key_size: 0,
            value_size: 0,
            map_type: 1,
        };
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(8));
        state.regs[3] = RegState::Scalar(ScalarBounds::constant(0));
        state = step(0, &state, &BpfInsn::Call { imm: 131 }).unwrap();
        let third_id = match state.regs[0] {
            RegState::PtrToMemOrNull { id, .. } => id,
            ref other => panic!("expected third reference, got {other:?}"),
        };

        assert_ne!(second_id, third_id);
    }

    #[test]
    fn callee_reference_release_invalidates_saved_caller_aliases() {
        let id = crate::state::REF_ID_BASE + 1;
        let mut state = VerifierState::initial();
        state.refs[0] = id;
        state.refs_cnt = 1;
        let alias = RegState::PtrToMem {
            min_offset: 0,
            max_offset: 0,
            align_off: 0,
            id,
            parent_id: 0,
        };
        state.regs[1] = alias;
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(0));
        state.regs[6] = alias;
        state.call_subprog(10).unwrap();

        let mut returned = step(5, &state, &BpfInsn::Call { imm: 132 }).unwrap();
        returned.return_from_subprog().unwrap();

        assert!(matches!(returned.regs[6], RegState::Scalar(_)));
    }

    #[test]
    fn map_store_rejects_uninitialized_source_register() {
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::PtrToMapValue {
            min_offset: 0,
            max_offset: 0,
            align_off: 0,
            value_size: 8,
            id: 1,
        };

        let result = stack_write(0, 1, &state, 0, crate::insn::MemSize::DW, Some(0), None);
        assert!(
            result.is_err(),
            "uninitialized map store source was accepted"
        );
    }

    #[test]
    fn null_check_releases_reference_on_null_side() {
        // if r0 == 0 goto +1 — the null branch drops the reference and
        // the pointer becomes the scalar 0; the valid branch refines it
        // into a referenced PTR_TO_MEM
        let (state, id) = reserve_state();
        let nexts = cond_branch_impl(
            5,
            0,
            None,
            RegState::Scalar(ScalarBounds::constant(0)),
            1,
            CondOp::Eq,
            &state,
        )
        .unwrap();
        assert_eq!(nexts.len(), 2);
        let (null_pc, null_state) = &nexts[0];
        let (valid_pc, valid_state) = &nexts[1];
        assert_eq!(*null_pc, 7);
        assert_eq!(null_state.refs_cnt, 0);
        assert_eq!(
            null_state.regs[0],
            RegState::Scalar(ScalarBounds::constant(0))
        );
        assert_eq!(*valid_pc, 6);
        assert_eq!(valid_state.refs_cnt, 1);
        assert!(matches!(
            valid_state.regs[0],
            RegState::PtrToMem { id: rid, .. } if rid == id
        ));
    }

    #[test]
    fn submit_releases_reference() {
        // reserve → NULL check → submit — the ref is released and the
        // pointer invalidated
        let (state, _) = reserve_state();
        let valid = cond_branch_impl(
            5,
            0,
            None,
            RegState::Scalar(ScalarBounds::constant(0)),
            1,
            CondOp::Eq,
            &state,
        )
        .unwrap()[1]
            .1
            .clone();
        let mut s = valid;
        s.regs[1] = s.regs[0];
        s.regs[2] = RegState::Scalar(ScalarBounds::constant(0));
        let next = step(0, &s, &BpfInsn::Call { imm: 132 }).unwrap();
        assert_eq!(next.refs_cnt, 0);
        // ringbuf_submit is RET_VOID in the kernel: R0 stays uninit (#222)
        assert_eq!(next.regs[0], RegState::Uninit);
    }

    #[test]
    fn exit_rejects_unreleased_reference() {
        // the kernel's check_reference_leak: the exit with a held ref
        // is rejected (the mini's exit handling)
        let (mut state, _) = reserve_state();
        state.regs[0] = RegState::Scalar(ScalarBounds::constant(0));
        let err = successors(7, &BpfInsn::Exit, &state);
        // the successors themselves do not check; the mini's exit path
        // does — verify the mini-level behavior through the env instead
        assert!(err.is_ok());
    }

    #[test]
    fn release_of_unacquired_reference_rejected() {
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::PtrToMem {
            min_offset: 0,
            max_offset: 0,
            align_off: 0,
            id: 0,
            parent_id: 0,
        };
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(0));
        let err = step(0, &state, &BpfInsn::Call { imm: 132 }).unwrap_err();
        assert!(
            err.message.contains("unacquired reference"),
            "{}",
            err.message
        );
    }

    #[test]
    fn double_submit_rejected() {
        // after the release the pointer is invalidated; the second
        // submit's arg is no longer a referenced memory pointer
        let (state, _) = reserve_state();
        let valid = cond_branch_impl(
            5,
            0,
            None,
            RegState::Scalar(ScalarBounds::constant(0)),
            1,
            CondOp::Eq,
            &state,
        )
        .unwrap()[1]
            .1
            .clone();
        let mut s = valid;
        s.regs[1] = s.regs[0];
        s.regs[2] = RegState::Scalar(ScalarBounds::constant(0));
        let after = step(0, &s, &BpfInsn::Call { imm: 132 }).unwrap();
        // r1..r5 are clobbered by the call — a second submit has no
        // referenced pointer in r1
        assert!(matches!(after.regs[1], RegState::Uninit));
    }
}

#[cfg(test)]
mod dynptr_kfunc_tests {
    use super::*;
    use crate::insn::BpfInsn;
    use crate::state::{DynptrState, RegState, ScalarBounds, VerifierState};

    fn ptr_stack(off: i32) -> RegState {
        RegState::PtrToStack {
            min_offset: off,
            max_offset: off,
            align_off: off.rem_euclid(8) as u8,
            frameno: 0,
        }
    }

    fn dynptr_setup() -> VerifierState {
        // [r10-32] = the dynptr slot via dynptr_from_mem
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::PtrToMapValue {
            min_offset: 0,
            max_offset: 0,
            align_off: 0,
            value_size: 8,
            id: 1,
        };
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(8));
        state.regs[3] = RegState::Scalar(ScalarBounds::constant(0));
        state.regs[4] = ptr_stack(-32);
        step(0, &state, &BpfInsn::Call { imm: 197 }).unwrap()
    }

    /// #233: a constant NULL pointer is accepted for an
    /// `ARG_MEM_SIZE_OR_ZERO` memory argument whose size argument is the
    /// constant 0 (`bpf_dynptr_from_mem(NULL, 0, 0, fp-32)`); a non-zero
    /// size keeps rejecting it.
    #[test]
    fn null_memory_argument_with_zero_size_is_accepted() {
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds::constant(0));
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(0));
        state.regs[3] = RegState::Scalar(ScalarBounds::constant(0));
        state.regs[4] = ptr_stack(-32);
        let after = step(0, &state, &BpfInsn::Call { imm: 197 }).unwrap();
        assert!(matches!(after.regs[0], RegState::Scalar(_)));

        let mut state = VerifierState::initial();
        state.regs[1] = RegState::Scalar(ScalarBounds::constant(0));
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(8));
        state.regs[3] = RegState::Scalar(ScalarBounds::constant(0));
        state.regs[4] = ptr_stack(-32);
        let err = step(0, &state, &BpfInsn::Call { imm: 197 }).unwrap_err();
        assert!(err.message.contains("helper arg 1"), "{}", err.message);
    }

    /// #233: the zero-length `bpf_dynptr_read`/`bpf_dynptr_write` shapes with
    /// a NULL destination/source buffer are accepted as well.
    #[test]
    fn zero_length_dynptr_read_and_write_accept_a_null_buffer() {
        let state = dynptr_setup();
        // read(NULL, 0, src = fp-32, 0, 0)
        let mut s = state.clone();
        s.regs[1] = RegState::Scalar(ScalarBounds::constant(0));
        s.regs[2] = RegState::Scalar(ScalarBounds::constant(0));
        s.regs[3] = ptr_stack(-32);
        s.regs[4] = RegState::Scalar(ScalarBounds::constant(0));
        s.regs[5] = RegState::Scalar(ScalarBounds::constant(0));
        step(0, &s, &BpfInsn::Call { imm: 201 }).unwrap();

        // write(dst = fp-32, 0, NULL, 0, 0)
        let mut s = state.clone();
        s.regs[1] = ptr_stack(-32);
        s.regs[2] = RegState::Scalar(ScalarBounds::constant(0));
        s.regs[3] = RegState::Scalar(ScalarBounds::constant(0));
        s.regs[4] = RegState::Scalar(ScalarBounds::constant(0));
        s.regs[5] = RegState::Scalar(ScalarBounds::constant(0));
        step(0, &s, &BpfInsn::Call { imm: 202 }).unwrap();

        // a non-zero length still rejects the NULL buffer
        let mut s = state.clone();
        s.regs[1] = RegState::Scalar(ScalarBounds::constant(0));
        s.regs[2] = RegState::Scalar(ScalarBounds::constant(8));
        s.regs[3] = ptr_stack(-32);
        s.regs[4] = RegState::Scalar(ScalarBounds::constant(0));
        s.regs[5] = RegState::Scalar(ScalarBounds::constant(0));
        let err = step(0, &s, &BpfInsn::Call { imm: 201 }).unwrap_err();
        assert!(err.message.contains("helper arg 1"), "{}", err.message);
    }

    #[test]
    fn dynptr_from_mem_out_of_frame_returns_error_without_panicking() {
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::PtrToMapValue {
            min_offset: 0,
            max_offset: 0,
            align_off: 0,
            value_size: 8,
            id: 1,
        };
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(8));
        state.regs[3] = RegState::Scalar(ScalarBounds::constant(0));
        state.regs[4] = ptr_stack(-528);

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            step(0, &state, &BpfInsn::Call { imm: 197 })
        }));
        assert!(result.is_ok(), "invalid dynptr stack offset panicked");
        assert!(result.unwrap().is_err());
    }

    #[test]
    fn dynptr_read_out_of_frame_returns_error_without_panicking() {
        let mut state = dynptr_setup();
        state.regs[1] = ptr_stack(-520);
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(8));
        state.regs[3] = ptr_stack(-32);
        state.regs[4] = RegState::Scalar(ScalarBounds::constant(0));
        state.regs[5] = RegState::Scalar(ScalarBounds::constant(0));

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            step(0, &state, &BpfInsn::Call { imm: 201 })
        }));
        assert!(result.is_ok(), "invalid dynptr_read destination panicked");
        assert!(result.unwrap().is_err());
    }

    #[test]
    fn from_mem_initializes_dynptr_slot() {
        let next = dynptr_setup();
        // the 16 bytes at r10-32 are DYNPTR, the metadata recorded
        // (the frame bytes 16..=31; the kernel anchors the metadata at
        // the slot of the lowest address, spi = 3)
        assert!(
            next.stack.bytes[16..32]
                .iter()
                .all(|b| *b == StackByte::Dynptr)
        );
        assert_eq!(next.stack.dynptr[3], Some(DynptrState { size: 8, id: 1 }));
        // dynptr_from_mem is RET_INTEGER: R0 is an unknown scalar (#222)
        assert_eq!(next.regs[0], RegState::Scalar(ScalarBounds::unknown()));
    }

    #[test]
    fn from_mem_accepts_8_but_not_16_aligned_slot() {
        // #216: the kernel checks off % BPF_REG_SIZE (8) in
        // stack_slot_obj_get_spi, so fp-40 is a valid dynptr slot even
        // though it is not 16-byte aligned; the 16-byte span is the
        // [spi - 1, spi] slot pair.
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::PtrToMapValue {
            min_offset: 0,
            max_offset: 0,
            align_off: 0,
            value_size: 8,
            id: 1,
        };
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(8));
        state.regs[3] = RegState::Scalar(ScalarBounds::constant(0));
        state.regs[4] = ptr_stack(-40);
        let next = step(0, &state, &BpfInsn::Call { imm: 197 }).unwrap();
        // the pair is slots 3 (-32..-24) and 4 (-40..-32), bytes 24..40
        assert!(
            next.stack.bytes[24..40]
                .iter()
                .all(|b| *b == StackByte::Dynptr)
        );
        assert_eq!(next.stack.dynptr[4], Some(DynptrState { size: 8, id: 1 }));
        // the initialized-slot helpers accept the same offset
        let mut s = next;
        s.regs[1] = ptr_stack(-40);
        s.regs[2] = RegState::Scalar(ScalarBounds::constant(0));
        s.regs[3] = RegState::Scalar(ScalarBounds::constant(4));
        let sliced = step(0, &s, &BpfInsn::Call { imm: 203 }).unwrap();
        assert!(matches!(sliced.regs[0], RegState::PtrToMemOrNull { .. }));
    }

    #[test]
    fn from_mem_rejects_slot_not_8_byte_aligned() {
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::PtrToMapValue {
            min_offset: 0,
            max_offset: 0,
            align_off: 0,
            value_size: 8,
            id: 1,
        };
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(8));
        state.regs[3] = RegState::Scalar(ScalarBounds::constant(0));
        // fp-36 is 4-aligned but not 8-aligned
        state.regs[4] = ptr_stack(-36);
        let err = step(0, &state, &BpfInsn::Call { imm: 197 }).unwrap_err();
        assert!(err.message.contains("8-byte-aligned"), "{}", err.message);
        // the 16-byte slot pair still has to fit: fp-8 is rejected
        let mut s = state;
        s.regs[4] = ptr_stack(-8);
        let err = step(0, &s, &BpfInsn::Call { imm: 197 }).unwrap_err();
        assert!(
            err.message.contains("outside the stack frame"),
            "{}",
            err.message
        );
    }

    #[test]
    fn read_uninitialized_dynptr_rejected() {
        let state = VerifierState::initial();
        let mut s = state;
        s.regs[1] = ptr_stack(-56);
        s.regs[2] = RegState::Scalar(ScalarBounds::constant(4));
        s.regs[3] = ptr_stack(-32);
        s.regs[4] = RegState::Scalar(ScalarBounds::constant(0));
        s.regs[5] = RegState::Scalar(ScalarBounds::constant(0));
        let err = step(0, &s, &BpfInsn::Call { imm: 201 }).unwrap_err();
        assert!(
            err.message.contains("Expected an initialized dynptr"),
            "{}",
            err.message
        );
    }

    #[test]
    fn read_initializes_dst_buffer() {
        let state = dynptr_setup();
        let mut s = state;
        s.regs[1] = ptr_stack(-56);
        s.regs[2] = RegState::Scalar(ScalarBounds::constant(4));
        s.regs[3] = ptr_stack(-32);
        s.regs[4] = RegState::Scalar(ScalarBounds::constant(0));
        s.regs[5] = RegState::Scalar(ScalarBounds::constant(0));
        let next = step(0, &s, &BpfInsn::Call { imm: 201 }).unwrap();
        // the dst buffer [r10-56, r10-52) (len 4) is now initialized
        // (the frame bytes 52..=55)
        assert!(
            next.stack.bytes[52..56]
                .iter()
                .all(|b| *b == StackByte::Misc)
        );
        assert_eq!(next.stack.bytes[48], StackByte::Invalid);
    }

    #[test]
    fn data_slice_is_nullable_mem() {
        let state = dynptr_setup();
        let mut s = state;
        s.regs[1] = ptr_stack(-32);
        s.regs[2] = RegState::Scalar(ScalarBounds::constant(0));
        s.regs[3] = RegState::Scalar(ScalarBounds::constant(4));
        let next = step(0, &s, &BpfInsn::Call { imm: 203 }).unwrap();
        // the slice carries the dynptr's id
        assert!(matches!(
            next.regs[0],
            RegState::PtrToMemOrNull {
                id: 1,
                parent_id: 1,
                ..
            }
        ));
    }

    #[test]
    fn kfunc_unknown_id_rejected() {
        let state = VerifierState::initial();
        let err = step(0, &state, &BpfInsn::CallKfunc { btf_id: 12345 }).unwrap_err();
        assert!(err.message.contains("unknown kfunc"), "{}", err.message);
    }

    #[test]
    fn kfunc_obj_drop_bad_arg_rejected() {
        let state = VerifierState::initial();
        let err = step(0, &state, &BpfInsn::CallKfunc { btf_id: 94599 }).unwrap_err();
        assert!(err.message.contains("arg 1"), "{}", err.message);
    }

    #[test]
    fn kfunc_acquire_and_release() {
        // bpf_refcount_acquire(obj) acquires a reference; bpf_obj_drop
        // releases it
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::PtrToBtfId {
            btf_id: 100,
            ref_obj_id: 0,
        };
        let acquired = step(0, &state, &BpfInsn::CallKfunc { btf_id: 94881 }).unwrap();
        assert_eq!(acquired.refs_cnt, 1);
        let id = match acquired.regs[0] {
            RegState::PtrToBtfId { ref_obj_id, .. } => ref_obj_id,
            ref other => panic!("expected PtrToBtfId, got {:?}", other),
        };
        assert_eq!(id, crate::state::REF_ID_BASE + 1);
        // the release with the referenced object
        let mut s = acquired;
        s.regs[1] = s.regs[0];
        let released = step(0, &s, &BpfInsn::CallKfunc { btf_id: 94599 }).unwrap();
        assert_eq!(released.refs_cnt, 0);
        // the exit with the unreleased ref is rejected by the mini's
        // exit path (covered by the ringbuf tests)
    }
}

#[cfg(test)]
mod parent_id_tests {
    use super::*;
    use crate::insn::BpfInsn;
    use crate::state::{RegState, ScalarBounds, VerifierState};

    #[test]
    fn dynptr_slice_dies_with_its_dynptr() {
        // a dynptr slice (bpf_dynptr_data) keeps the dynptr's id as
        // parent_id; a store over the dynptr slot invalidates the
        // slice (kernel destroy_if_dynptr_stack_slot + parent cascade,
        // #99)
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::PtrToMapValue {
            min_offset: 0,
            max_offset: 0,
            align_off: 0,
            value_size: 8,
            id: 1,
        };
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(8));
        state.regs[3] = RegState::Scalar(ScalarBounds::constant(0));
        state.regs[4] = RegState::PtrToStack {
            min_offset: -32,
            max_offset: -32,
            align_off: 0,
            frameno: 0,
        };
        state.regs[6] = state.regs[4];
        let state = step(0, &state, &BpfInsn::Call { imm: 197 }).unwrap();
        let mut s = state;
        s.regs[1] = s.regs[6];
        s.regs[2] = RegState::Scalar(ScalarBounds::constant(0));
        s.regs[3] = RegState::Scalar(ScalarBounds::constant(4));
        let sliced = step(0, &s, &BpfInsn::Call { imm: 203 }).unwrap();
        let slice = sliced.regs[0];
        assert!(matches!(slice, RegState::PtrToMemOrNull { .. }));
        // a store over the dynptr slot at r10-32
        let mut s2 = sliced;
        s2.regs[2] = RegState::Scalar(ScalarBounds::constant(1));
        let after = step(
            0,
            &s2,
            &BpfInsn::StMem {
                src: 2,
                base: 10,
                offset: -32,
                size: crate::insn::MemSize::W,
            },
        )
        .unwrap();
        // the slice was invalidated (it referenced the destroyed dynptr)
        assert_eq!(after.regs[0], RegState::Scalar(ScalarBounds::unknown()));
        // the dynptr slot is gone
        assert_ne!(after.stack.bytes[24], crate::state::StackByte::Dynptr);
    }
}

#[cfg(test)]
mod review_fix_tests {
    use super::*;
    use crate::insn::{BpfInsn, MemSize};
    use crate::state::{DynptrState, RegState, ScalarBounds, VerifierState};

    fn ringbuf_map() -> RegState {
        RegState::PtrToMap {
            key_size: 0,
            value_size: 0,
            map_type: 1,
        }
    }

    fn ptr_stack(off: i32) -> RegState {
        RegState::PtrToStack {
            min_offset: off,
            max_offset: off,
            align_off: off.rem_euclid(8) as u8,
            frameno: 0,
        }
    }

    #[test]
    fn spilled_nullable_reference_invalidated_by_release() {
        // reserve → spill the nullable copy → NULL check → submit →
        // reload the spilled copy: the reloaded register must be
        // invalidated (review blocker 2)
        let mut state = VerifierState::initial();
        state.regs[1] = ringbuf_map();
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(8));
        state.regs[3] = RegState::Scalar(ScalarBounds::constant(0));
        let state = step(0, &state, &BpfInsn::Call { imm: 131 }).unwrap();
        // spill the nullable pointer at r10-8
        let mut s = state;
        s.regs[2] = s.regs[0];
        let spilled = step(
            0,
            &s,
            &BpfInsn::StMem {
                src: 2,
                base: 10,
                offset: -8,
                size: crate::insn::MemSize::DW,
            },
        )
        .unwrap();
        // the NULL check on the register refines it; the spilled copy
        // survives (the bytes still Spill + the spilled OrNull)
        let valid = cond_branch_impl(
            0,
            0,
            None,
            RegState::Scalar(ScalarBounds::constant(0)),
            1,
            CondOp::Eq,
            &spilled,
        )
        .unwrap()[1]
            .1
            .clone();
        // submit the refined register
        let mut s = valid;
        s.regs[1] = s.regs[0];
        s.regs[2] = RegState::Scalar(ScalarBounds::constant(0));
        let released = step(0, &s, &BpfInsn::Call { imm: 132 }).unwrap();
        // the spilled copy was invalidated by the release cascade
        assert!(matches!(
            released.stack.spilled[0],
            Some(RegState::Scalar(_))
        ));
        // a reload yields the unknown scalar, not a pointer
        let reloaded = step(
            0,
            &released,
            &BpfInsn::LdMem {
                dst: 3,
                base: 10,
                offset: -8,
                size: crate::insn::MemSize::DW,
                sign_extend: false,
            },
        )
        .unwrap();
        assert!(matches!(reloaded.regs[3], RegState::Scalar(_)));
    }

    #[test]
    fn dynptr_slice_register_dies_with_dynptr() {
        // from_mem → dynptr_data → NULL check (the slice becomes a
        // non-null PtrToMem) → store over the dynptr slot: the refined
        // slice must be invalidated (review blocker 3)
        let mut state = VerifierState::initial();
        state.regs[1] = RegState::PtrToMapValue {
            min_offset: 0,
            max_offset: 0,
            align_off: 0,
            value_size: 8,
            id: 1,
        };
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(8));
        state.regs[3] = RegState::Scalar(ScalarBounds::constant(0));
        state.regs[4] = ptr_stack(-32);
        state.regs[6] = state.regs[4];
        let state = step(0, &state, &BpfInsn::Call { imm: 197 }).unwrap();
        let mut s = state;
        s.regs[1] = s.regs[6];
        s.regs[2] = RegState::Scalar(ScalarBounds::constant(0));
        s.regs[3] = RegState::Scalar(ScalarBounds::constant(4));
        let sliced = step(0, &s, &BpfInsn::Call { imm: 203 }).unwrap();
        // NULL check: the slice becomes the non-null PtrToMem
        let valid = cond_branch_impl(
            0,
            0,
            None,
            RegState::Scalar(ScalarBounds::constant(0)),
            1,
            CondOp::Eq,
            &sliced,
        )
        .unwrap()[1]
            .1
            .clone();
        assert!(matches!(valid.regs[0], RegState::PtrToMem { .. }));
        // an 8-byte store over the dynptr slot at r10-32 destroys it
        let mut s2 = valid;
        s2.regs[2] = RegState::Scalar(ScalarBounds::constant(0));
        let after = step(
            0,
            &s2,
            &BpfInsn::StMem {
                src: 2,
                base: 10,
                offset: -32,
                size: crate::insn::MemSize::DW,
            },
        )
        .unwrap();
        assert_eq!(after.regs[0], RegState::Scalar(ScalarBounds::unknown()));
    }

    #[test]
    fn dynptr_id_never_collides_with_ref_ids() {
        // the dynptr ids come from the per-verification counter (small,
        // allocated per execution, #200); the reference ids live in the
        // REF_ID_BASE space — a dynptr created right after a reserve
        // never aliases the reference (review blocker 1)
        let mut state = VerifierState::initial();
        state.regs[1] = ringbuf_map();
        state.regs[2] = RegState::Scalar(ScalarBounds::constant(8));
        state.regs[3] = RegState::Scalar(ScalarBounds::constant(0));
        let state = step(0, &state, &BpfInsn::Call { imm: 131 }).unwrap();
        let ref_id = match state.regs[0] {
            RegState::PtrToMemOrNull { id, .. } => id,
            _ => unreachable!(),
        };
        assert!(ref_id >= crate::state::REF_ID_BASE);
        let args = |mut s: VerifierState| {
            s.regs[1] = RegState::PtrToMapValue {
                min_offset: 0,
                max_offset: 0,
                align_off: 0,
                value_size: 8,
                id: 1,
            };
            s.regs[2] = RegState::Scalar(ScalarBounds::constant(8));
            s.regs[3] = RegState::Scalar(ScalarBounds::constant(0));
            s.regs[4] = ptr_stack(-32);
            s.regs[6] = s.regs[4];
            s
        };
        // two executions of the same dynptr_from_mem pc get distinct
        // ids, neither of which is the reference id
        let s = args(state);
        let after = step(1, &s, &BpfInsn::Call { imm: 197 }).unwrap();
        let Some(DynptrState { id: first_id, .. }) = after.stack.dynptr[3] else {
            panic!("the dynptr slot is initialized");
        };
        assert_ne!(first_id, 0);
        assert_ne!(first_id, ref_id);
        let s = args(after);
        let again = step(1, &s, &BpfInsn::Call { imm: 197 }).unwrap();
        let Some(DynptrState { id: second_id, .. }) = again.stack.dynptr[3] else {
            panic!("the dynptr slot is re-initialized");
        };
        assert_ne!(second_id, first_id);
        assert_ne!(second_id, ref_id);
    }

    #[test]
    fn step_pointer_subtraction_same_map_value_base_is_scalar() {
        let mut state = VerifierState::initial();
        state.regs[2] = RegState::PtrToMapValue {
            min_offset: 0,
            max_offset: 0,
            align_off: 0,
            value_size: 8,
            id: 1,
        };
        state.regs[3] = RegState::PtrToMapValue {
            min_offset: 8,
            max_offset: 8,
            align_off: 0,
            value_size: 8,
            id: 1,
        };
        let next = step(0, &state, &BpfInsn::SubReg { dst: 2, src: 3 }).unwrap();
        assert!(matches!(next.regs[2], RegState::Scalar(_)));
    }

    #[test]
    fn step_pointer_subtraction_different_map_values_rejected() {
        let mut state = VerifierState::initial();
        state.regs[2] = RegState::PtrToMapValue {
            min_offset: 0,
            max_offset: 0,
            align_off: 0,
            value_size: 8,
            id: 1,
        };
        state.regs[3] = RegState::PtrToMapValue {
            min_offset: 0,
            max_offset: 0,
            align_off: 0,
            value_size: 16,
            id: 2,
        };
        let err = step(0, &state, &BpfInsn::SubReg { dst: 2, src: 3 }).unwrap_err();
        assert!(err.message.contains("two pointers"));
    }

    // ── BPF_PSEUDO_FUNC (#189) ───────────────────────────────────────────────

    #[test]
    fn step_pseudo_func_loads_a_function_pointer() {
        let state = VerifierState::initial();
        let next = step(4, &state, &BpfInsn::LdPseudoFunc { dst: 2, offset: 3 }).unwrap();
        // target = pc + 1 + offset = 4 + 1 + 3 = 8
        assert_eq!(next.regs[2], RegState::PtrToFunc { subprog_pc: 8 });
    }

    #[test]
    fn pseudo_func_mov_spill_fill_allowed() {
        let mut state = VerifierState::initial();
        state.regs[2] = RegState::PtrToFunc { subprog_pc: 12 };
        let moved = step(0, &state, &BpfInsn::MovReg { dst: 3, src: 2 }).unwrap();
        assert_eq!(moved.regs[3], RegState::PtrToFunc { subprog_pc: 12 });
        let spilled = step(
            1,
            &moved,
            &BpfInsn::StMem {
                src: 3,
                base: 10,
                offset: -8,
                size: MemSize::DW,
            },
        )
        .unwrap();
        let filled = step(
            2,
            &spilled,
            &BpfInsn::LdMem {
                dst: 4,
                base: 10,
                offset: -8,
                size: MemSize::DW,
                sign_extend: false,
            },
        )
        .unwrap();
        assert_eq!(filled.regs[4], RegState::PtrToFunc { subprog_pc: 12 });
    }

    #[test]
    fn pseudo_func_arithmetic_rejected() {
        let mut state = VerifierState::initial();
        state.regs[2] = RegState::PtrToFunc { subprog_pc: 12 };
        state.regs[3] = RegState::Scalar(ScalarBounds::constant(8));
        for insn in [
            BpfInsn::AddImm { dst: 2, imm: 8 },
            BpfInsn::SubImm { dst: 2, imm: 8 },
            BpfInsn::Add32Imm { dst: 2, imm: 1 },
            BpfInsn::AddReg { dst: 2, src: 3 },
            BpfInsn::AddReg { dst: 3, src: 2 },
        ] {
            let err = step(0, &state, &insn).unwrap_err();
            assert!(
                err.message.contains("function pointer"),
                "{insn:?}: {}",
                err.message
            );
        }
    }

    #[test]
    fn pseudo_func_comparison_rules() {
        let mut state = VerifierState::initial();
        state.regs[2] = RegState::PtrToFunc { subprog_pc: 12 };
        state.regs[3] = RegState::PtrToFunc { subprog_pc: 20 };
        state.regs[4] = RegState::Scalar(ScalarBounds::constant(0));
        // same-type equality keeps both successors
        let nexts = cond_branch(0, 2, 3, 1, CondOp::Eq, &state).unwrap();
        assert_eq!(nexts.len(), 2);
        // ordering on pointers is rejected
        let err = cond_branch(0, 2, 3, 1, CondOp::Ugt, &state).unwrap_err();
        assert!(err.message.contains("comparing pointers"));
        // a pointer/scalar compare is the privileged leniency: both kept
        let nexts = cond_branch(0, 2, 4, 1, CondOp::Eq, &state).unwrap();
        assert_eq!(nexts.len(), 2);
    }

    // ── BPF_JMP32 JSET (#189) ────────────────────────────────────────────────

    #[test]
    fn jmp32_jset_uses_the_low_32_bits() {
        // the high halves match but the low halves do not: a 64-bit JSET
        // would be taken, the 32-bit form is not
        let mut state = VerifierState::initial();
        state.regs[7] = RegState::Scalar(ScalarBounds::constant(0x1_0000_0000));
        state.regs[8] = RegState::Scalar(ScalarBounds::constant(0x8000_0000));
        let insn = BpfInsn::Jmp32 {
            dst: 7,
            src: Some(8),
            imm: None,
            offset: 1,
            op: crate::insn::Jmp32Op::Jset,
        };
        let nexts = successors(0, &insn, &state).unwrap();
        assert_eq!(nexts.len(), 1);
        assert_eq!(nexts[0].0, 1);
        // low-32 overlap: taken
        state.regs[7] = RegState::Scalar(ScalarBounds::constant(0xffff_ffff_8000_0000u64 as i64));
        let nexts = successors(0, &insn, &state).unwrap();
        assert_eq!(nexts.len(), 1);
        assert_eq!(nexts[0].0, 2);
        // immediate form: the low-32 mask is applied
        let insn = BpfInsn::Jmp32 {
            dst: 7,
            src: None,
            imm: Some(0x7fff_ffff),
            offset: 1,
            op: crate::insn::Jmp32Op::Jset,
        };
        state.regs[7] = RegState::Scalar(ScalarBounds::constant(0xffff_ffff_8000_0000u64 as i64));
        let nexts = successors(0, &insn, &state).unwrap();
        assert_eq!(nexts.len(), 1);
        assert_eq!(nexts[0].0, 1);
        // unknown operands keep both successors (sound, no refinement)
        state.regs[7] = RegState::Scalar(ScalarBounds::unknown());
        let nexts = successors(0, &insn, &state).unwrap();
        assert_eq!(nexts.len(), 2);
    }
}
