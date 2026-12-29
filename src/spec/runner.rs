// ── ProgSpec runner: path exploration + safety checks (issue #112) ──────────

//! The independent safety-spec verifier (SpecCheck style, SOSP '25).
//! Walks every path of the program with dynamic-type values (u64
//! intervals + pointer kinds) and enforces the safety invariants:
//!
//! - SP1 control-flow safety: bounded exploration, no unbounded loops
//!   (a revisited identical state prunes the path; non-converging
//!   loops hit the state budget)
//! - SP2 memory safety: in-bounds, aligned, initialized accesses;
//!   NULL-checked nullable pointers; no narrow fills of spilled
//!   pointers; no partial writes over spills
//! - SP3 resource safety: every acquired reference is released before
//!   exit
//!
//! Deliberately NOT a clone of mini: a single wrapping u64 interval
//! instead of mini's four ranges + tnum, a visited-set loop handler
//! instead of kernel-style checkpoints/pruning, and its own helper
//! table ([`super::helper`]).

use std::collections::HashMap;

use crate::env::MapInfo;
use crate::insn::{BpfInsn, MemSize};
use crate::tnum::Tnum;

use super::helper::{SpecArg, SpecRet, dynptr_slots_of, spec_helper};
use super::state::{SPEC_SLOTS, SPEC_STACK_SIZE, SpecFrame, SpecStack, SpecState, Spill};
use super::value::{
    SpecValue, as_signed, range32, rng_add, rng_and, rng_arsh, rng_lsh, rng_mul, rng_or, rng_rsh,
    rng_sub, rng_xor,
};
use crate::helper::mem_size_or_zero_args;

/// The kernel's `bpf_register_is_null`: a scalar known to be the constant 0.
fn is_const_zero(v: SpecValue) -> bool {
    matches!(v, SpecValue::Scalar { lo: 0, hi: 0, .. })
}

/// A safety violation — the spec's rejection reason (displayed in the
/// verdict report).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecFailure {
    pub pc: u32,
    pub message: String,
}

impl SpecFailure {
    pub(crate) fn new(pc: u32, message: impl Into<String>) -> Self {
        Self {
            pc,
            message: message.into(),
        }
    }
}

/// The spec verdict on one program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpecVerdict {
    /// Every explored path satisfied the safety invariants (bounded
    /// evidence, like the concrete side — not a proof).
    Accept,
    /// A safety violation was found.
    Reject(SpecFailure),
    /// The program uses a surface the spec does not model (unknown
    /// helper, unsupported instruction) — a non-finding.
    Inconclusive,
}

/// Exploration limits for the spec runner.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SpecLimits {
    pub(crate) max_states: usize,
    pub(crate) max_steps: usize,
    /// The modeled kernel `nr_cpu_ids` (#203): bounds the
    /// `bpf_get_smp_processor_id` (helper 8) return to
    /// `[0, nr_cpu_ids - 1]`.
    pub(crate) nr_cpu_ids: u32,
}

impl Default for SpecLimits {
    fn default() -> Self {
        Self {
            max_states: 8192,
            max_steps: 200_000,
            nr_cpu_ids: crate::env::DEFAULT_NR_CPU_IDS,
        }
    }
}

/// The exact value of a spec scalar, when its interval is a point.
fn spec_const(v: SpecValue) -> Option<u64> {
    match v {
        SpecValue::Scalar { lo, hi, .. } if lo == hi => Some(lo),
        _ => None,
    }
}

/// The kernel's arithmetic-time sanity bound (include/linux/bpf_verifier.h,
/// check_reg_sane_offset_*).
const BPF_MAX_VAR_OFF: i64 = 1 << 29;

/// Verify one program with the safety spec (socket_filter context).
pub fn verify_spec(program: &[BpfInsn], maps: &HashMap<u32, MapInfo>) -> SpecVerdict {
    verify_spec_with(program, maps, crate::prog_type::ProgType::SocketFilter)
}

/// [`verify_spec`] with the program type that selects the context model
/// (#135).
pub fn verify_spec_with(
    program: &[BpfInsn],
    maps: &HashMap<u32, MapInfo>,
    prog_type: crate::prog_type::ProgType,
) -> SpecVerdict {
    verify_spec_limited(program, maps, &SpecLimits::default(), prog_type)
}

/// [`verify_spec_with`] with the modeled kernel `nr_cpu_ids` (#203):
/// bounds the `bpf_get_smp_processor_id` (helper 8) return to
/// `[0, nr_cpu_ids - 1]`.
pub fn verify_spec_with_cpus(
    program: &[BpfInsn],
    maps: &HashMap<u32, MapInfo>,
    prog_type: crate::prog_type::ProgType,
    nr_cpu_ids: u32,
) -> SpecVerdict {
    let limits = SpecLimits {
        nr_cpu_ids: nr_cpu_ids.max(1),
        ..SpecLimits::default()
    };
    verify_spec_limited(program, maps, &limits, prog_type)
}

pub(crate) fn verify_spec_limited(
    program: &[BpfInsn],
    maps: &HashMap<u32, MapInfo>,
    limits: &SpecLimits,
    prog_type: crate::prog_type::ProgType,
) -> SpecVerdict {
    let loop_heads = compute_loop_heads(program);
    let mut runner = SpecRunner {
        program,
        maps,
        visited: HashMap::new(),
        loop_heads,
        next_ref_id: 0x4000_0000,
        aux_ptr_types: vec![None; program.len()],
        limits: *limits,
        prog_type,
        nr_cpu_ids: limits.nr_cpu_ids.max(1),
    };
    runner.run()
}

/// Pointer-type identity recorded per memory instruction (mirrors the
/// kernel's `save_aux_ptr_type` / `reg_type_mismatch_ok`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpecAuxPtrKind {
    Stack,
    Ctx,
    Map,
    MapValue,
    MapValueOrNull,
    Mem,
    MemOrNull,
    Func,
}

impl SpecAuxPtrKind {
    fn allows_mismatch(self) -> bool {
        !matches!(self, SpecAuxPtrKind::Ctx)
    }
}

fn spec_ptr_kind(v: SpecValue) -> Option<SpecAuxPtrKind> {
    match v {
        SpecValue::PtrToStack { .. } => Some(SpecAuxPtrKind::Stack),
        SpecValue::PtrToCtx { .. } => Some(SpecAuxPtrKind::Ctx),
        SpecValue::PtrToMap { .. } => Some(SpecAuxPtrKind::Map),
        SpecValue::PtrToMapValue { .. } => Some(SpecAuxPtrKind::MapValue),
        SpecValue::PtrToMapValueOrNull { .. } => Some(SpecAuxPtrKind::MapValueOrNull),
        SpecValue::PtrToMem { .. } => Some(SpecAuxPtrKind::Mem),
        SpecValue::PtrToMemOrNull { .. } => Some(SpecAuxPtrKind::MemOrNull),
        SpecValue::PtrToFunc { .. } => Some(SpecAuxPtrKind::Func),
        SpecValue::Scalar { .. } | SpecValue::Uninit => None,
    }
}

struct SpecRunner<'a> {
    program: &'a [BpfInsn],
    maps: &'a HashMap<u32, MapInfo>,
    /// (pc, state) pairs already explored — an identical revisit on a
    /// loop head is an infinite loop (kernel is_state_visited EXACT),
    /// elsewhere it prunes the path.
    visited: HashMap<(u32, SpecState), ()>,
    /// Back-edge targets: the pc of every jump whose target is
    /// strictly below the jump (kernel loop heads).
    loop_heads: Vec<u32>,
    /// Per-pc memory-access pointer type (kernel
    /// `insn_aux_data[pc].ptr_type`, `save_aux_ptr_type`): the same
    /// insn may not mix incompatible pointer types across paths.
    aux_ptr_types: Vec<Option<SpecAuxPtrKind>>,
    next_ref_id: u32,
    limits: SpecLimits,
    /// The program type of the run (#135): selects the ctx model.
    prog_type: crate::prog_type::ProgType,
    /// The modeled kernel `nr_cpu_ids` (#203).
    nr_cpu_ids: u32,
}

/// One worklist item.
struct WorkItem {
    pc: u32,
    state: SpecState,
}

impl<'a> SpecRunner<'a> {
    fn failure(&self, pc: u32, msg: impl Into<String>) -> SpecVerdict {
        SpecVerdict::Reject(SpecFailure::new(pc, msg))
    }

    fn note_ptr_type(&mut self, pc: u32, kind: Option<SpecAuxPtrKind>) -> Option<SpecVerdict> {
        let kind = kind?;
        let prev = self.aux_ptr_types[pc as usize];
        match prev {
            None => {
                self.aux_ptr_types[pc as usize] = Some(kind);
                None
            }
            Some(prev) if prev == kind => None,
            Some(prev) if prev.allows_mismatch() && kind.allows_mismatch() => None,
            Some(_) => Some(self.failure(pc, "same insn cannot be used with different pointers")),
        }
    }

    fn run(&mut self) -> SpecVerdict {
        if let Some(violation) = crate::cfg::unwind_placement_violation(self.program) {
            return self.failure(violation.pc(), violation.message());
        }
        let mut worklist: Vec<WorkItem> = vec![WorkItem {
            pc: 0,
            state: SpecState::initial(),
        }];
        let mut steps = 0usize;

        while let Some(item) = worklist.pop() {
            steps += 1;
            if steps > self.limits.max_steps {
                return self.failure(item.pc, "spec exploration budget exceeded (max_steps)");
            }
            if self.visited.len() > self.limits.max_states {
                return self.failure(
                    item.pc,
                    "spec state budget exceeded (max_states — the program may not converge)",
                );
            }
            let Some(insn) = self.program.get(item.pc as usize) else {
                return self.failure(item.pc, "pc out of program range");
            };
            // convergence: an identical (pc, state) was already
            // explored — on a loop head that is an infinite loop
            // (kernel is_state_visited: states_maybe_looping EXACT →
            // "infinite loop detected"), elsewhere the path reached a
            // fixpoint and is pruned
            if self.visited.contains_key(&(item.pc, item.state)) {
                if self.loop_heads.contains(&item.pc) {
                    return self.failure(item.pc, "infinite loop detected");
                }
                continue;
            }
            self.visited.insert((item.pc, item.state), ());

            let pc = item.pc;
            let mut state = item.state;

            // An unwinding state may only run an unwind_goto; at any
            // other instruction the current frame unwinds in turn to
            // its caller (#169). In the main program the implicit
            // landing pad ends the path like an exit.
            if state.unwound && !matches!(*insn, BpfInsn::UnwindGoto { .. }) {
                match state.reg(0) {
                    SpecValue::Uninit => {
                        return self.failure(pc, "R0 is uninitialized at exit");
                    }
                    v if v.is_pointer() => {
                        return self.failure(pc, "R0 is not a scalar value at exit");
                    }
                    _ => {}
                }
                if state.refs_cnt > 0 {
                    return self.failure(
                        pc,
                        format!("unreleased reference id={} at exit", state.refs[0]),
                    );
                }
                if caller_exists(state.saved) {
                    let return_pc = state.cur.ret_pc;
                    let return_value = state.cur.regs[0];
                    let mut state_has_caller = state;
                    let mut caller = pop_frame(&mut state_has_caller.saved).unwrap();
                    caller.regs[0] = return_value;
                    for r in 1..=5 {
                        caller.regs[r] = SpecValue::Uninit;
                    }
                    state_has_caller.cur = caller;
                    state_has_caller.unwound = true;
                    self.push(&mut worklist, return_pc, state_has_caller);
                }
                continue;
            }

            match *insn {
                // ── mov ──────────────────────────────────────────────
                BpfInsn::MovImm { dst, imm } => {
                    state.set_reg(dst, SpecValue::const_scalar(imm as u64));
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::MovReg { dst, src } => {
                    let v = state.reg(src);
                    if v == SpecValue::Uninit {
                        return self.failure(
                            pc,
                            format!("register r{src} is uninitialized (read by mov)"),
                        );
                    }
                    state.set_reg(dst, v);
                    self.push(&mut worklist, pc + 1, state);
                }
                // ALU32 MOV (#136): zero-extended 32-bit value
                BpfInsn::Mov32Imm { dst, imm } => {
                    state.set_reg(dst, SpecValue::const_scalar(imm as u32 as u64));
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::Mov32Reg { dst, src } => {
                    let v = state.reg(src);
                    match v {
                        SpecValue::Uninit => {
                            return self.failure(
                                pc,
                                format!("register r{src} is uninitialized (read by mov)"),
                            );
                        }
                        SpecValue::Scalar { lo, hi, tnum } => {
                            state.set_reg(
                                dst,
                                SpecValue::scalar_with_tnum(
                                    lo & 0xffff_ffff,
                                    hi.min(0xffff_ffff),
                                    tnum.subreg(),
                                ),
                            );
                        }
                        other => {
                            return self
                                .failure(pc, format!("32-bit mov from a non-scalar {other:?}"));
                        }
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                // legacy packet loads (#136): r0 = scalar of the width
                BpfInsn::LdAbs { .. } => {
                    if self.prog_type.ctx_model().is_none()
                        || !matches!(
                            self.prog_type,
                            crate::prog_type::ProgType::SocketFilter
                                | crate::prog_type::ProgType::SchedCls
                                | crate::prog_type::ProgType::SchedAct
                                | crate::prog_type::ProgType::CgroupSkb
                        )
                    {
                        return self
                            .failure(pc, "BPF_LD ABS/IND is not allowed for this program type");
                    }
                    state.set_reg(0, SpecValue::unknown_scalar());
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::LdInd { src, .. } => {
                    if self.prog_type.ctx_model().is_none()
                        || !matches!(
                            self.prog_type,
                            crate::prog_type::ProgType::SocketFilter
                                | crate::prog_type::ProgType::SchedCls
                                | crate::prog_type::ProgType::SchedAct
                                | crate::prog_type::ProgType::CgroupSkb
                        )
                    {
                        return self
                            .failure(pc, "BPF_LD ABS/IND is not allowed for this program type");
                    }
                    if state.reg(src) == SpecValue::Uninit {
                        return self.failure(
                            pc,
                            format!("register r{src} is uninitialized (read by ldind)"),
                        );
                    }
                    state.set_reg(0, SpecValue::unknown_scalar());
                    self.push(&mut worklist, pc + 1, state);
                }

                // ── ALU64 ────────────────────────────────────────────
                BpfInsn::AddImm { dst, imm } => {
                    if let Err(v) = self.alu64(&mut state, pc, dst, Op::Add, Rhs::Imm(imm)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::AddReg { dst, src } => {
                    if let Err(v) = self.alu64(&mut state, pc, dst, Op::Add, Rhs::Reg(src)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::SubImm { dst, imm } => {
                    if let Err(v) = self.alu64(&mut state, pc, dst, Op::Sub, Rhs::Imm(imm)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::SubReg { dst, src } => {
                    if let Err(v) = self.alu64(&mut state, pc, dst, Op::Sub, Rhs::Reg(src)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::AndImm { dst, imm } => {
                    if let Err(v) = self.alu64(&mut state, pc, dst, Op::And, Rhs::Imm(imm)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::AndReg { dst, src } => {
                    if let Err(v) = self.alu64(&mut state, pc, dst, Op::And, Rhs::Reg(src)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::OrImm { dst, imm } => {
                    if let Err(v) = self.alu64(&mut state, pc, dst, Op::Or, Rhs::Imm(imm)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::OrReg { dst, src } => {
                    if let Err(v) = self.alu64(&mut state, pc, dst, Op::Or, Rhs::Reg(src)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::XorImm { dst, imm } => {
                    if let Err(v) = self.alu64(&mut state, pc, dst, Op::Xor, Rhs::Imm(imm)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::XorReg { dst, src } => {
                    if let Err(v) = self.alu64(&mut state, pc, dst, Op::Xor, Rhs::Reg(src)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::LshImm { dst, imm } => {
                    if let Err(v) = self.alu64(&mut state, pc, dst, Op::Lsh, Rhs::Imm(imm)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::LshReg { dst, src } => {
                    if let Err(v) = self.alu64(&mut state, pc, dst, Op::Lsh, Rhs::Reg(src)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::RshImm { dst, imm } => {
                    if let Err(v) = self.alu64(&mut state, pc, dst, Op::Rsh, Rhs::Imm(imm)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::RshReg { dst, src } => {
                    if let Err(v) = self.alu64(&mut state, pc, dst, Op::Rsh, Rhs::Reg(src)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::ArshImm { dst, imm } => {
                    if let Err(v) = self.alu64(&mut state, pc, dst, Op::Arsh, Rhs::Imm(imm)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::ArshReg { dst, src } => {
                    if let Err(v) = self.alu64(&mut state, pc, dst, Op::Arsh, Rhs::Reg(src)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }

                // ── ALU32 ────────────────────────────────────────────
                BpfInsn::Add32Imm { dst, imm } => {
                    if let Err(v) = self.alu32(&mut state, pc, dst, Op::Add, Rhs::Imm(imm)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::Add32Reg { dst, src } => {
                    if let Err(v) = self.alu32(&mut state, pc, dst, Op::Add, Rhs::Reg(src)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::Sub32Imm { dst, imm } => {
                    if let Err(v) = self.alu32(&mut state, pc, dst, Op::Sub, Rhs::Imm(imm)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::Sub32Reg { dst, src } => {
                    if let Err(v) = self.alu32(&mut state, pc, dst, Op::Sub, Rhs::Reg(src)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::And32Imm { dst, imm } => {
                    if let Err(v) = self.alu32(&mut state, pc, dst, Op::And, Rhs::Imm(imm)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::And32Reg { dst, src } => {
                    if let Err(v) = self.alu32(&mut state, pc, dst, Op::And, Rhs::Reg(src)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::Or32Imm { dst, imm } => {
                    if let Err(v) = self.alu32(&mut state, pc, dst, Op::Or, Rhs::Imm(imm)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::Or32Reg { dst, src } => {
                    if let Err(v) = self.alu32(&mut state, pc, dst, Op::Or, Rhs::Reg(src)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::Xor32Imm { dst, imm } => {
                    if let Err(v) = self.alu32(&mut state, pc, dst, Op::Xor, Rhs::Imm(imm)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::Xor32Reg { dst, src } => {
                    if let Err(v) = self.alu32(&mut state, pc, dst, Op::Xor, Rhs::Reg(src)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::Lsh32Imm { dst, imm } => {
                    if let Err(v) = self.alu32(&mut state, pc, dst, Op::Lsh, Rhs::Imm(imm)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::Lsh32Reg { dst, src } => {
                    if let Err(v) = self.alu32(&mut state, pc, dst, Op::Lsh, Rhs::Reg(src)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::Rsh32Imm { dst, imm } => {
                    if let Err(v) = self.alu32(&mut state, pc, dst, Op::Rsh, Rhs::Imm(imm)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::Rsh32Reg { dst, src } => {
                    if let Err(v) = self.alu32(&mut state, pc, dst, Op::Rsh, Rhs::Reg(src)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::Arsh32Imm { dst, imm } => {
                    if let Err(v) = self.alu32(&mut state, pc, dst, Op::Arsh, Rhs::Imm(imm)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::Arsh32Reg { dst, src } => {
                    if let Err(v) = self.alu32(&mut state, pc, dst, Op::Arsh, Rhs::Reg(src)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                // ── MUL / DIV / MOD / NEG (#132) ─────────────────────
                BpfInsn::MulImm { dst, imm, high } => {
                    if let Err(v) = self.alu64(&mut state, pc, dst, Op::Mul, Rhs::Imm(imm)) {
                        return v;
                    }
                    if high != crate::insn::MulHigh::Low {
                        // HMUL: constants fold exactly; a variable product
                        // is unknown to the kernel, so the spec widens it
                        // to the full scalar range
                        state.set_reg(dst, SpecValue::unknown_scalar());
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::MulReg { dst, src, high } => {
                    if let Err(v) = self.alu64(&mut state, pc, dst, Op::Mul, Rhs::Reg(src)) {
                        return v;
                    }
                    if high != crate::insn::MulHigh::Low {
                        state.set_reg(dst, SpecValue::unknown_scalar());
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::DivImm { dst, imm } => {
                    if let Err(v) = self.alu64(&mut state, pc, dst, Op::Div, Rhs::Imm(imm)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::DivReg { dst, src } => {
                    if let Err(v) = self.alu64(&mut state, pc, dst, Op::Div, Rhs::Reg(src)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::ModImm { dst, imm } => {
                    if let Err(v) = self.alu64(&mut state, pc, dst, Op::Mod, Rhs::Imm(imm)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::ModReg { dst, src } => {
                    if let Err(v) = self.alu64(&mut state, pc, dst, Op::Mod, Rhs::Reg(src)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::Neg { dst } => {
                    if let Err(v) = self.alu64(&mut state, pc, dst, Op::Neg, Rhs::Imm(0)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::Mul32Imm { dst, imm } => {
                    if let Err(v) = self.alu32(&mut state, pc, dst, Op::Mul, Rhs::Imm(imm)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::Mul32Reg { dst, src } => {
                    if let Err(v) = self.alu32(&mut state, pc, dst, Op::Mul, Rhs::Reg(src)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::Div32Imm { dst, imm } => {
                    if let Err(v) = self.alu32(&mut state, pc, dst, Op::Div, Rhs::Imm(imm)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::Div32Reg { dst, src } => {
                    if let Err(v) = self.alu32(&mut state, pc, dst, Op::Div, Rhs::Reg(src)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::Mod32Imm { dst, imm } => {
                    if let Err(v) = self.alu32(&mut state, pc, dst, Op::Mod, Rhs::Imm(imm)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::Mod32Reg { dst, src } => {
                    if let Err(v) = self.alu32(&mut state, pc, dst, Op::Mod, Rhs::Reg(src)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                BpfInsn::Neg32 { dst } => {
                    if let Err(v) = self.alu32(&mut state, pc, dst, Op::Neg, Rhs::Imm(0)) {
                        return v;
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                // ── memory ───────────────────────────────────────────
                BpfInsn::LdMem {
                    dst,
                    base,
                    offset,
                    size,
                    sign_extend,
                } => {
                    if let Some(v) = self.note_ptr_type(pc, spec_ptr_kind(state.reg(base))) {
                        return v;
                    }
                    match self.load(&mut state, pc, base, offset as i64, size, sign_extend) {
                        Ok(v) => {
                            state.set_reg(dst, v);
                            self.push(&mut worklist, pc + 1, state);
                        }
                        Err(v) => return v,
                    }
                }
                BpfInsn::StMem {
                    src,
                    base,
                    offset,
                    size,
                } => {
                    if let Some(v) = self.note_ptr_type(pc, spec_ptr_kind(state.reg(base))) {
                        return v;
                    }
                    let value = state.reg(src);
                    match self.store(&mut state, pc, base, offset as i64, size, value) {
                        Ok(()) => self.push(&mut worklist, pc + 1, state),
                        Err(v) => return v,
                    }
                }
                BpfInsn::StMemImm {
                    imm,
                    base,
                    offset,
                    size,
                } => {
                    if let Some(v) = self.note_ptr_type(pc, spec_ptr_kind(state.reg(base))) {
                        return v;
                    }
                    let v = SpecValue::const_scalar(imm as u64);
                    match self.store(&mut state, pc, base, offset as i64, size, v) {
                        Ok(()) => self.push(&mut worklist, pc + 1, state),
                        Err(v) => return v,
                    }
                }

                // ── ldimm64 ──────────────────────────────────────────
                BpfInsn::LdImm64 { dst, imm } => {
                    state.set_reg(dst, SpecValue::const_scalar(imm));
                    self.push(&mut worklist, pc + 2, state);
                }
                BpfInsn::LdMapFd { dst, fd, .. } => {
                    let info = self.maps.get(&fd);
                    state.set_reg(
                        dst,
                        SpecValue::PtrToMap {
                            key_size: info.map(|m| m.key_size).unwrap_or(0),
                            value_size: info.map(|m| m.value_size).unwrap_or(0),
                            map_type: match info.map(|m| m.map_type) {
                                Some(crate::env::MapType::Ringbuf) => 1,
                                _ => 0,
                            },
                        },
                    );
                    self.push(&mut worklist, pc + 2, state);
                }
                BpfInsn::LdMapValue {
                    dst, fd, offset, ..
                } => {
                    let size = self.maps.get(&fd).map(|m| m.value_size).unwrap_or(0);
                    state.set_reg(
                        dst,
                        SpecValue::PtrToMapValue {
                            lo: offset as i64,
                            hi: offset as i64,
                            size,
                        },
                    );
                    self.push(&mut worklist, pc + 2, state);
                }
                // BPF_PSEUDO_FUNC: the address of a static subprogram
                // (kernel PTR_TO_FUNC). The spec does not follow the
                // reference: the callback body's argument contract comes
                // from the helper, which is outside the spec's surface.
                // Mov/spill/fill are allowed, arithmetic and R0 at exit
                // are rejected (mirroring the mini model).
                BpfInsn::LdPseudoFunc { dst, offset } => {
                    let target = pc as i64 + 1 + offset as i64;
                    if target < 0 || target as usize >= self.program.len() {
                        return self.failure(pc, "callback target is out of the program");
                    }
                    // kernel check_ld_imm: the main program is not a
                    // valid callback (pseudo_func__000)
                    if target == 0 {
                        return self.failure(pc, "callback function cannot be the main program");
                    }
                    state.set_reg(
                        dst,
                        SpecValue::PtrToFunc {
                            subprog_pc: target as u32,
                        },
                    );
                    self.push(&mut worklist, pc + 2, state);
                }
                BpfInsn::LdImm64Second { .. } => {
                    return self.failure(pc, "jump into the middle of ldimm64 insn");
                }

                // ── control flow ─────────────────────────────────────
                BpfInsn::Jmp { offset } => {
                    self.push(&mut worklist, branch_target(pc, offset), state);
                }
                // STX|ATOMIC (#133): stack slot or map value, aligned;
                // the memory becomes unknown and a fetch leaves the old
                // value in r0
                BpfInsn::Atomic {
                    dst,
                    src,
                    offset,
                    size,
                    fetch,
                    op,
                } => {
                    let bytes = size_bytes(size) as i64;
                    let offset = offset as i64;
                    if offset % bytes != 0 {
                        return self.failure(pc, "misaligned atomic access");
                    }
                    if let Some(v) = self.note_ptr_type(pc, spec_ptr_kind(state.reg(dst))) {
                        return v;
                    }
                    if state.reg(src) == SpecValue::Uninit {
                        return self.failure(pc, "atomic operand is uninitialized");
                    }
                    let mut old = SpecValue::unknown_scalar();
                    match state.reg(dst) {
                        SpecValue::PtrToStack { lo, hi, frameno } => {
                            let start = lo.saturating_add(offset);
                            let end = hi.saturating_add(offset).saturating_add(bytes);
                            if let Err(v) = self.check_stack_range(pc, start, end, bytes) {
                                return v;
                            }
                            let Some(frame_stack) = state.frame_stack_mut(frameno) else {
                                return self.failure(pc, "atomic access through an inactive frame");
                            };
                            // a full-slot spill gives the old value (the
                            // kernel propagates it, e.g. atomic_bounds)
                            if bytes == 8
                                && lo == hi
                                && let Some(slot) = slot_of(SPEC_STACK_SIZE as i64 + start)
                                && let Some(spill) = frame_stack.spill[slot]
                            {
                                old = match spill {
                                    Spill::Scalar { lo, hi, tnum } => {
                                        SpecValue::scalar_with_tnum(lo, hi, tnum)
                                    }
                                    Spill::Ptr(p) => p,
                                };
                            }
                            for idx in
                                (SPEC_STACK_SIZE as i64 + start)..(SPEC_STACK_SIZE as i64 + end)
                            {
                                frame_stack.init[idx as usize] = true;
                            }
                            for slot in (SPEC_STACK_SIZE as i64 + start) / 8
                                ..((SPEC_STACK_SIZE as i64 + end - 1) / 8 + 1)
                            {
                                frame_stack.spill[slot as usize] = None;
                            }
                        }
                        SpecValue::PtrToMapValue { lo, hi, size: v } => {
                            let start = lo.saturating_add(offset);
                            let end = hi.saturating_add(offset).saturating_add(bytes);
                            if let Err(v) = self.check_map_range(pc, start, end, v as i64, bytes) {
                                return v;
                            }
                        }
                        _ => {
                            return self
                                .failure(pc, "atomic access through a non-atomic-able pointer");
                        }
                    }
                    if op == crate::insn::AtomicOp::Cmpxchg {
                        state.set_reg(0, old);
                    } else if fetch {
                        state.set_reg(src, old);
                    }
                    self.push(&mut worklist, pc + 1, state);
                }
                // JSET / JMP32 (#136): decided like the kernel's
                // is_branch_taken (known-one bits in the tnum, or no
                // possible overlap); otherwise the branches carry the
                // kernel's bit refinement: a single-bit true test sets
                // the bit, and the false branch clears the tested bits
                BpfInsn::Jset { dst, src, offset } => {
                    let d = state.reg(dst);
                    let s = state.reg(src);
                    if d == SpecValue::Uninit || s == SpecValue::Uninit {
                        return self.failure(pc, "uninitialized register read by jset");
                    }
                    match jset_verdict_spec(d, s) {
                        Some(true) => {
                            self.push(&mut worklist, branch_target(pc, offset), state);
                        }
                        Some(false) => {
                            self.push(&mut worklist, pc + 1, state);
                        }
                        None => {
                            let (td, ts) = refine_jset_taken(d, s);
                            let mut t = state;
                            t.set_reg(dst, td);
                            t.set_reg(src, ts);
                            self.push(&mut worklist, branch_target(pc, offset), t);
                            let (fd, fs) = refine_jset_not_taken(d, s);
                            let mut f = state;
                            f.set_reg(dst, fd);
                            f.set_reg(src, fs);
                            self.push(&mut worklist, pc + 1, f);
                        }
                    }
                }
                BpfInsn::JsetImm { dst, imm, offset } => {
                    let d = state.reg(dst);
                    if d == SpecValue::Uninit {
                        return self.failure(pc, "uninitialized register read by jset");
                    }
                    let mask = imm as i64 as u64;
                    let s = SpecValue::const_scalar(mask);
                    match jset_verdict_spec(d, s) {
                        Some(true) => {
                            self.push(&mut worklist, branch_target(pc, offset), state);
                        }
                        Some(false) => {
                            self.push(&mut worklist, pc + 1, state);
                        }
                        None => {
                            let (td, _) = refine_jset_taken(d, s);
                            let mut t = state;
                            t.set_reg(dst, td);
                            self.push(&mut worklist, branch_target(pc, offset), t);
                            let (fd, _) = refine_jset_not_taken(d, s);
                            let mut f = state;
                            f.set_reg(dst, fd);
                            self.push(&mut worklist, pc + 1, f);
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
                    let d = state.reg(dst);
                    let s = match (src, imm) {
                        (Some(src), _) => state.reg(src),
                        (_, Some(imm)) => SpecValue::const_scalar(imm as u32 as u64),
                        _ => SpecValue::Uninit,
                    };
                    if d == SpecValue::Uninit || s == SpecValue::Uninit {
                        return self.failure(pc, "uninitialized register read by a 32-bit jump");
                    }
                    match (spec_const(d), spec_const(s)) {
                        (Some(d), Some(s)) => {
                            let (d, s) = (d as u32, s as u32);
                            use crate::insn::Jmp32Op;
                            let taken = match op {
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
                            };
                            let target = if taken {
                                branch_target(pc, offset)
                            } else {
                                pc + 1
                            };
                            self.push(&mut worklist, target, state);
                        }
                        _ => {
                            self.push(&mut worklist, branch_target(pc, offset), state);
                            self.push(&mut worklist, pc + 1, state);
                        }
                    }
                }
                BpfInsn::Jeq { dst, src, offset } => {
                    let _verdict = self.branch(
                        &mut worklist,
                        pc,
                        state,
                        dst,
                        Cmp::Eq,
                        state.reg(src),
                        offset,
                        dst == src,
                    );
                    if _verdict != SpecVerdict::Accept {
                        return _verdict;
                    }
                }
                BpfInsn::Jne { dst, src, offset } => {
                    let _verdict = self.branch(
                        &mut worklist,
                        pc,
                        state,
                        dst,
                        Cmp::Ne,
                        state.reg(src),
                        offset,
                        dst == src,
                    );
                    if _verdict != SpecVerdict::Accept {
                        return _verdict;
                    }
                }
                BpfInsn::Jgt { dst, src, offset } => {
                    let _verdict = self.branch(
                        &mut worklist,
                        pc,
                        state,
                        dst,
                        Cmp::Gt,
                        state.reg(src),
                        offset,
                        dst == src,
                    );
                    if _verdict != SpecVerdict::Accept {
                        return _verdict;
                    }
                }
                BpfInsn::Jge { dst, src, offset } => {
                    let _verdict = self.branch(
                        &mut worklist,
                        pc,
                        state,
                        dst,
                        Cmp::Ge,
                        state.reg(src),
                        offset,
                        dst == src,
                    );
                    if _verdict != SpecVerdict::Accept {
                        return _verdict;
                    }
                }
                BpfInsn::Jlt { dst, src, offset } => {
                    let _verdict = self.branch(
                        &mut worklist,
                        pc,
                        state,
                        dst,
                        Cmp::Lt,
                        state.reg(src),
                        offset,
                        dst == src,
                    );
                    if _verdict != SpecVerdict::Accept {
                        return _verdict;
                    }
                }
                BpfInsn::Jle { dst, src, offset } => {
                    let _verdict = self.branch(
                        &mut worklist,
                        pc,
                        state,
                        dst,
                        Cmp::Le,
                        state.reg(src),
                        offset,
                        dst == src,
                    );
                    if _verdict != SpecVerdict::Accept {
                        return _verdict;
                    }
                }
                BpfInsn::Jsgt { dst, src, offset } => {
                    let _verdict = self.branch_signed(
                        &mut worklist,
                        pc,
                        state,
                        dst,
                        Cmp::Gt,
                        state.reg(src),
                        offset,
                        dst == src,
                    );
                    if _verdict != SpecVerdict::Accept {
                        return _verdict;
                    }
                }
                BpfInsn::Jsge { dst, src, offset } => {
                    let _verdict = self.branch_signed(
                        &mut worklist,
                        pc,
                        state,
                        dst,
                        Cmp::Ge,
                        state.reg(src),
                        offset,
                        dst == src,
                    );
                    if _verdict != SpecVerdict::Accept {
                        return _verdict;
                    }
                }
                BpfInsn::Jslt { dst, src, offset } => {
                    let _verdict = self.branch_signed(
                        &mut worklist,
                        pc,
                        state,
                        dst,
                        Cmp::Lt,
                        state.reg(src),
                        offset,
                        dst == src,
                    );
                    if _verdict != SpecVerdict::Accept {
                        return _verdict;
                    }
                }
                BpfInsn::Jsle { dst, src, offset } => {
                    let _verdict = self.branch_signed(
                        &mut worklist,
                        pc,
                        state,
                        dst,
                        Cmp::Le,
                        state.reg(src),
                        offset,
                        dst == src,
                    );
                    if _verdict != SpecVerdict::Accept {
                        return _verdict;
                    }
                }
                BpfInsn::JeqImm { dst, imm, offset } => {
                    let _verdict = self.branch(
                        &mut worklist,
                        pc,
                        state,
                        dst,
                        Cmp::Eq,
                        SpecValue::const_scalar(imm as u64),
                        offset,
                        false,
                    );
                    if _verdict != SpecVerdict::Accept {
                        return _verdict;
                    }
                }
                BpfInsn::JneImm { dst, imm, offset } => {
                    let _verdict = self.branch(
                        &mut worklist,
                        pc,
                        state,
                        dst,
                        Cmp::Ne,
                        SpecValue::const_scalar(imm as u64),
                        offset,
                        false,
                    );
                    if _verdict != SpecVerdict::Accept {
                        return _verdict;
                    }
                }
                BpfInsn::JgtImm { dst, imm, offset } => {
                    let _verdict = self.branch(
                        &mut worklist,
                        pc,
                        state,
                        dst,
                        Cmp::Gt,
                        SpecValue::const_scalar(imm as u64),
                        offset,
                        false,
                    );
                    if _verdict != SpecVerdict::Accept {
                        return _verdict;
                    }
                }
                BpfInsn::JgeImm { dst, imm, offset } => {
                    let _verdict = self.branch(
                        &mut worklist,
                        pc,
                        state,
                        dst,
                        Cmp::Ge,
                        SpecValue::const_scalar(imm as u64),
                        offset,
                        false,
                    );
                    if _verdict != SpecVerdict::Accept {
                        return _verdict;
                    }
                }
                BpfInsn::JltImm { dst, imm, offset } => {
                    let _verdict = self.branch(
                        &mut worklist,
                        pc,
                        state,
                        dst,
                        Cmp::Lt,
                        SpecValue::const_scalar(imm as u64),
                        offset,
                        false,
                    );
                    if _verdict != SpecVerdict::Accept {
                        return _verdict;
                    }
                }
                BpfInsn::JleImm { dst, imm, offset } => {
                    let _verdict = self.branch(
                        &mut worklist,
                        pc,
                        state,
                        dst,
                        Cmp::Le,
                        SpecValue::const_scalar(imm as u64),
                        offset,
                        false,
                    );
                    if _verdict != SpecVerdict::Accept {
                        return _verdict;
                    }
                }
                BpfInsn::JsgtImm { dst, imm, offset } => {
                    let _verdict = self.branch_signed(
                        &mut worklist,
                        pc,
                        state,
                        dst,
                        Cmp::Gt,
                        SpecValue::const_scalar(imm as u64),
                        offset,
                        false,
                    );
                    if _verdict != SpecVerdict::Accept {
                        return _verdict;
                    }
                }
                BpfInsn::JsgeImm { dst, imm, offset } => {
                    let _verdict = self.branch_signed(
                        &mut worklist,
                        pc,
                        state,
                        dst,
                        Cmp::Ge,
                        SpecValue::const_scalar(imm as u64),
                        offset,
                        false,
                    );
                    if _verdict != SpecVerdict::Accept {
                        return _verdict;
                    }
                }
                BpfInsn::JsltImm { dst, imm, offset } => {
                    let _verdict = self.branch_signed(
                        &mut worklist,
                        pc,
                        state,
                        dst,
                        Cmp::Lt,
                        SpecValue::const_scalar(imm as u64),
                        offset,
                        false,
                    );
                    if _verdict != SpecVerdict::Accept {
                        return _verdict;
                    }
                }
                BpfInsn::JsleImm { dst, imm, offset } => {
                    let _verdict = self.branch_signed(
                        &mut worklist,
                        pc,
                        state,
                        dst,
                        Cmp::Le,
                        SpecValue::const_scalar(imm as u64),
                        offset,
                        false,
                    );
                    if _verdict != SpecVerdict::Accept {
                        return _verdict;
                    }
                }

                // ── calls ────────────────────────────────────────────
                BpfInsn::Call { imm } => match self.helper_call(&mut state, pc, imm) {
                    Ok(()) => self.push(&mut worklist, pc + 1, state),
                    Err(v) => return v,
                },
                BpfInsn::CallSub { offset } => {
                    let target = (pc as i64 + 1 + offset as i64) as u32;
                    // the kernel call convention: the callee receives
                    // R1..R5 as arguments, R6..R9 survive (callee-
                    // saved); the caller frame keeps everything and is
                    // restored at the return
                    let caller = SpecFrame {
                        regs: state.cur.regs,
                        stack: state.cur.stack,
                        ret_pc: state.cur.ret_pc,
                    };
                    match push_frame(&mut state.saved, caller) {
                        Ok(()) => {
                            let next_frame = state.curframe + 1;
                            let mut callee = SpecFrame::callee(next_frame);
                            callee.ret_pc = pc + 1;
                            for r in 1..=5 {
                                callee.regs[r] = state.cur.regs[r];
                            }
                            for r in 6..=9 {
                                callee.regs[r] = state.cur.regs[r];
                            }
                            state.cur = callee;
                            state.curframe = next_frame;
                            self.push(&mut worklist, target, state);
                        }
                        Err(_) => return self.failure(pc, "call depth exceeded (max call frames)"),
                    }
                }
                BpfInsn::CallKfunc { btf_id } => {
                    return self.failure(
                        pc,
                        format!("calling kernel function (btf id {btf_id}) is not allowed"),
                    );
                }
                BpfInsn::UnwindGoto { offset } => {
                    if state.unwound {
                        state.unwound = false;
                        self.push(&mut worklist, branch_target(pc, offset), state);
                    } else {
                        self.push(&mut worklist, pc + 1, state);
                    }
                }
                BpfInsn::Exit | BpfInsn::UnwindExit => {
                    let unwinds = matches!(*insn, BpfInsn::UnwindExit);
                    if caller_exists(state.saved) {
                        // A returned stack pointer is hidden from the caller
                        // (kernel hide_returned_stack_ptrs): the caller's R0
                        // becomes not-init, so a caller that reads it fails
                        // like the kernel's "R0 !read_ok" (#228).
                        let return_value = match state.cur.regs[0] {
                            SpecValue::PtrToStack { .. } => SpecValue::Uninit,
                            other => other,
                        };
                        let return_pc = state.cur.ret_pc;
                        let mut caller = pop_frame(&mut state.saved).unwrap();
                        caller.regs[0] = return_value;
                        for r in 1..=5 {
                            caller.regs[r] = SpecValue::Uninit;
                        }
                        state.curframe = state.curframe.saturating_sub(1);
                        state.cur = caller;
                        state.unwound |= unwinds;
                        self.push(&mut worklist, return_pc, state);
                    } else {
                        // Main exit: R0 must be a scalar (kernel
                        // check_return_code) and every acquired
                        // reference must be released (SP3)
                        match state.reg(0) {
                            SpecValue::Uninit => {
                                return self.failure(pc, "R0 is uninitialized at exit");
                            }
                            v if v.is_pointer() => {
                                return self.failure(pc, "R0 is not a scalar value at exit");
                            }
                            _ => {}
                        }
                        if state.refs_cnt > 0 {
                            return self.failure(
                                pc,
                                format!("unreleased reference id={} at exit", state.refs[0]),
                            );
                        }
                        continue;
                    }
                }
            }
        }
        SpecVerdict::Accept
    }

    // ── dispatch helpers ─────────────────────────────────────────────

    fn push(&self, worklist: &mut Vec<WorkItem>, pc: u32, state: SpecState) {
        worklist.push(WorkItem { pc, state });
    }

    fn alu64(
        &self,
        state: &mut SpecState,
        pc: u32,
        dst: u8,
        op: Op,
        rhs: Rhs,
    ) -> Result<(), SpecVerdict> {
        let d = state.reg(dst);
        if d == SpecValue::Uninit {
            return Err(self.failure(pc, format!("register r{dst} is uninitialized (ALU)")));
        }
        let r = match rhs {
            Rhs::Imm(imm) => SpecValue::const_scalar(imm as u64),
            Rhs::Reg(src) => {
                let v = state.reg(src);
                if v == SpecValue::Uninit {
                    return Err(self.failure(pc, format!("register r{src} is uninitialized (ALU)")));
                }
                v
            }
        };
        // pointer arithmetic path: const/scalar add or subtract onto a
        // valid pointer base, and scalar += pointer with the result
        // becoming a pointer — all allowed by the kernel's
        // check_alu_op → adjust_reg_min_max_vals
        if d.is_pointer() {
            if op == Op::Add && r.is_scalar() {
                return self.ptr_add(state, pc, dst, r);
            }
            if op == Op::Sub {
                if r.is_pointer() {
                    // pointer subtraction is legal when both operands
                    // share the same base/object (kernel
                    // adjust_reg_min_max_vals: privileged pointer
                    // subtraction yields an arbitrary scalar); check the
                    // spec's provenance metadata before widening
                    let same_base = match (d, r) {
                        (
                            SpecValue::PtrToMapValue { size: ds, .. },
                            SpecValue::PtrToMapValue { size: rs, .. },
                        ) => ds == rs,
                        (
                            SpecValue::PtrToStack { frameno: df, .. },
                            SpecValue::PtrToStack { frameno: rf, .. },
                        ) => df == rf,
                        (SpecValue::PtrToCtx { .. }, SpecValue::PtrToCtx { .. }) => true,
                        _ => false,
                    };
                    if same_base {
                        state.set_reg(dst, SpecValue::unknown_scalar());
                        return Ok(());
                    }
                    return Err(self.failure(pc, "math between two pointers is not allowed (SUB)"));
                }
                // ptr -= scalar is legal for non-stack pointer bases
                // (kernel adjust_ptr_min_max_vals BPF_SUB negates the
                // addend). Subtraction from the STACK pointer itself
                // (R10) is prohibited by the kernel — the stack frame
                // grows DOWN from R10 and moving R10 breaks spill
                // tracking. The spec models the base pointer as a
                // PtrToStack with a non-zero offset; a bare R10 base is
                // PtrToStack{0,0} before any add. Since the spec loses
                // the R10-vs-derived distinction, follow the kernel's
                // observable rule: stack-pointer subtraction is refused
                // when the base is R10 itself, allowed otherwise. The
                // spec's PtrToStack offsets are always derived (R10
                // moves are only expressible through arithmetic), so a
                // ptr -= scalar on a PtrToStack is a refused fp move
                // only when the pointer IS R10 (lo == hi == 0). Any
                // other PtrToStack has already moved off R10 by an add.
                let is_stack = matches!(state.reg(dst), SpecValue::PtrToStack { .. });
                let is_r10 = matches!(state.reg(dst), SpecValue::PtrToStack { lo: 0, hi: 0, .. });
                if is_stack && is_r10 {
                    return Err(self.failure(pc, "subtraction from stack pointer is not allowed"));
                }
                // ptr -= scalar is legal (kernel: ptr + scalar with the
                // addend negated). Reuse ptr_add with the negated range.
                return self.ptr_add(state, pc, dst, negate_scalar(r));
            }
            return Err(self.failure(
                pc,
                "arithmetic on a pointer with a non-ADD operation is not allowed",
            ));
        }
        if r.is_pointer() {
            // scalar += pointer is legal — the result is a pointer (the
            // kernel swaps the operands: adjust_ptr_min_max_vals on the
            // pointer with the scalar as the addend). Only ADD is
            // allowed; every other op on pointer+scalar is rejected.
            if op == Op::Add {
                if d == SpecValue::Uninit {
                    return Err(self.failure(pc, "register is uninitialized"));
                }
                // The scalar dst becomes a pointer over the SAME base
                // as the source pointer, shifted by the scalar's range
                // (kernel: dst gets the pointer type + the combined
                // offsets). The spec has no base-tagged pointer for
                // map/ctx outside PtrTo*, so only the stack-pointer
                // case is precisely modeled: rX += r10 yields a
                // PtrToStack offset by the scalar range. Other bases
                // (r10-derived or unknown) conservatively yield the
                // source pointer refined by nothing — approximated by
                // copying the source pointer with the scalar range
                // folded where the shape allows it.
                return self.scalar_plus_pointer(state, pc, dst, r, d);
            }
            return Err(self.failure(
                pc,
                "arithmetic between a scalar and a pointer is not allowed",
            ));
        }
        let rd = d.as_scalar().unwrap();
        let rs = r.as_scalar().unwrap();
        let out = alu_range(op, rd, rs);
        let tnum = spec_alu_tnum(
            op,
            d.scalar_tnum().unwrap_or_else(Tnum::unknown),
            r.scalar_tnum().unwrap_or_else(Tnum::unknown),
            rs,
            false,
        )
        .intersect(Tnum::from_range(out.0, out.1));
        state.set_reg(dst, SpecValue::scalar_with_tnum(out.0, out.1, tnum));
        Ok(())
    }

    fn alu32(
        &self,
        state: &mut SpecState,
        pc: u32,
        dst: u8,
        op: Op,
        rhs: Rhs,
    ) -> Result<(), SpecVerdict> {
        let d = state.reg(dst);
        if d == SpecValue::Uninit {
            return Err(self.failure(pc, format!("register r{dst} is uninitialized (ALU32)")));
        }
        if d.is_pointer() {
            return Err(self.failure(pc, "32-bit arithmetic on a pointer is not allowed"));
        }
        let r = match rhs {
            Rhs::Imm(imm) => SpecValue::const_scalar(imm as u64),
            Rhs::Reg(src) => {
                let v = state.reg(src);
                if v == SpecValue::Uninit {
                    return Err(
                        self.failure(pc, format!("register r{src} is uninitialized (ALU32)"))
                    );
                }
                if v.is_pointer() {
                    return Err(self.failure(pc, "32-bit arithmetic on a pointer is not allowed"));
                }
                v
            }
        };
        let (d32, s32) = (
            range32(d.as_scalar().unwrap()),
            range32(r.as_scalar().unwrap()),
        );
        // ALU32: compute in 32-bit space; the result is zero-extended.
        // The 32-bit intervals must WRAP at 2^32 (kernel: a 32-bit add
        // of 1 to 0xffffffff yields 0). alu_range operates on 64-bit
        // intervals, so compute in 64-bit space from the exact 32-bit
        // bounds and fold the carry: a single-interval result that
        // exceeds 2^32-1 means the operands' 32-bit images wrapped —
        // conservatively widen to the full 32-bit range (sound; exact
        // for constants via rng_const folding below).
        let out = alu_range(op, d32, s32);
        let out = if out.1 <= u32::MAX as u64 {
            out
        } else if op == Op::Add || op == Op::Sub {
            // wrapping add/sub in 32 bits: [0, 2^32-1] unless both
            // bounds are constants, which rng_const folds exactly
            if out.0 == out.1 {
                let wrapped = (out.0 as u32) as u64;
                (wrapped, wrapped)
            } else {
                (0, u32::MAX as u64)
            }
        } else {
            out
        };
        let tnum = spec_alu_tnum(
            op,
            d.scalar_tnum().unwrap_or_else(Tnum::unknown),
            r.scalar_tnum().unwrap_or_else(Tnum::unknown),
            r.as_scalar().unwrap(),
            true,
        )
        .intersect(Tnum::from_range(out.0, out.1));
        state.set_reg(dst, SpecValue::scalar_with_tnum(out.0, out.1, tnum));
        Ok(())
    }

    /// The kernel's arithmetic-time sanity check on the resulting pointer
    /// offset (check_reg_sane_offset_ptr): mirror the same scalar-minimum
    /// bound used by mini's check_sane_result_offset.
    fn check_sane_result_offset(
        &self,
        pc: u32,
        ptr_kind: &str,
        min_offset: i64,
    ) -> Result<(), SpecVerdict> {
        if min_offset >= BPF_MAX_VAR_OFF || min_offset <= -BPF_MAX_VAR_OFF {
            return Err(self.failure(
                pc,
                format!("{ptr_kind} pointer offset {min_offset} is not allowed"),
            ));
        }
        Ok(())
    }

    /// The kernel's arithmetic-time pointer sanity checks
    /// (check_reg_sane_offset_scalar, BPF_MAX_VAR_OFF): a huge or
    /// unbounded addend makes the pointer escape the safe range.
    /// `scalar += pointer` (kernel: legal, the result is a pointer —
    /// adjust_ptr_min_max_vals is called with the operands swapped).
    /// The dst register becomes a pointer over the same base as the
    /// source pointer, offset by the scalar's range. The spec tracks
    /// offsets precisely for stack pointers (rX += r10 → PtrToStack,
    /// the dominant fuzzer shape via mseed-...-94327); any other base
    /// kind copies the source pointer shape (its offset interval is
    /// widened by the scalar range where the shape carries one).
    fn scalar_plus_pointer(
        &self,
        state: &mut SpecState,
        pc: u32,
        dst: u8,
        ptr: SpecValue,
        scalar: SpecValue,
    ) -> Result<(), SpecVerdict> {
        let (slo, shi) = match scalar.as_scalar().and_then(as_signed) {
            Some(s) => s,
            None => {
                return Err(self.failure(
                    pc,
                    "register with unbounded min value is not allowed as an addend",
                ));
            }
        };
        // sane addend range (mirrors ptr_add's own check, kernel
        // check_reg_sane_offset_scalar: the signed minimum bounds the
        // offset and constants carry the same minimum at both ends)
        if slo <= -BPF_MAX_VAR_OFF || slo == i64::MIN || slo >= BPF_MAX_VAR_OFF {
            return Err(self.failure(
                pc,
                format!("value {slo}..{shi} makes pointer be out of bounds"),
            ));
        }
        let shifted = |lo: i64, hi: i64| (lo.saturating_add(slo), hi.saturating_add(shi));
        let result = match ptr {
            SpecValue::PtrToStack { lo, hi, frameno } => {
                let (lo, hi) = shifted(lo, hi);
                self.check_sane_result_offset(pc, "stack", lo)?;
                SpecValue::PtrToStack { lo, hi, frameno }
            }
            SpecValue::PtrToMapValue { lo, hi, size } => {
                let (lo, hi) = shifted(lo, hi);
                self.check_sane_result_offset(pc, "map_value", lo)?;
                SpecValue::PtrToMapValue { lo, hi, size }
            }
            // bases the spec models without an offset interval: the
            // scalar addend may move the pointer, which the spec cannot
            // track — stay conservative and reject (the kernel only
            // accepts these when the addend is provably in range; the
            // fuzzer rarely relies on them)
            other => {
                return Err(self.failure(
                    pc,
                    format!("scalar += pointer on {other:?} is not tracked by the spec"),
                ));
            }
        };
        state.set_reg(dst, result);
        Ok(())
    }

    fn ptr_add(
        &self,
        state: &mut SpecState,
        pc: u32,
        dst: u8,
        addend: SpecValue,
    ) -> Result<(), SpecVerdict> {
        let a = addend.as_scalar().unwrap();
        // sane addend check (kernel check_reg_sane_offset_scalar): the
        // scalar's signed minimum must fit the safe pointer-offset range
        // [-BPF_MAX_VAR_OFF, BPF_MAX_VAR_OFF] (a constant is its own
        // minimum, so both ends are still checked for constants)
        let (slo, shi) = match as_signed(a) {
            Some(s) => s,
            None => {
                return Err(self.failure(
                    pc,
                    "register with unbounded min value is not allowed as an addend",
                ));
            }
        };
        if slo <= -BPF_MAX_VAR_OFF || slo == i64::MIN || slo >= BPF_MAX_VAR_OFF {
            return Err(self.failure(
                pc,
                format!("value {slo}..{shi} makes pointer be out of bounds"),
            ));
        }
        match state.reg(dst) {
            SpecValue::PtrToStack { lo, hi, frameno } => {
                let new_lo = lo.saturating_add(slo);
                self.check_sane_result_offset(pc, "stack", new_lo)?;
                state.set_reg(
                    dst,
                    SpecValue::PtrToStack {
                        lo: new_lo,
                        hi: hi.saturating_add(shi),
                        frameno,
                    },
                );
                Ok(())
            }
            SpecValue::PtrToMapValue { lo, hi, size } => {
                let new_lo = lo.saturating_add(slo);
                self.check_sane_result_offset(pc, "map_value", new_lo)?;
                state.set_reg(
                    dst,
                    SpecValue::PtrToMapValue {
                        lo: new_lo,
                        hi: hi.saturating_add(shi),
                        size,
                    },
                );
                Ok(())
            }
            SpecValue::PtrToCtx { off } => {
                // ctx += K with a bounded const is allowed and tracked in
                // `reg->off`; variable addends are refused (the kernel's
                // BPF_ADD on ctx requires a constant, #135)
                if let Some((slo, shi)) = as_signed(a)
                    && slo == shi
                {
                    state.set_reg(
                        dst,
                        SpecValue::PtrToCtx {
                            off: off.saturating_add(slo),
                        },
                    );
                    Ok(())
                } else {
                    Err(self.failure(
                        pc,
                        "arithmetic on a context pointer with a variable addend is not allowed",
                    ))
                }
            }
            other => Err(self.failure(pc, format!("arithmetic on {other:?} is not allowed"))),
        }
    }

    fn helper_call(&mut self, state: &mut SpecState, pc: u32, id: i32) -> Result<(), SpecVerdict> {
        let Some(proto) = spec_helper(id) else {
            // a helper the spec does not model: the program is outside
            // the spec's surface — a non-finding, not a safety
            // violation (the oracle treats Inconclusive as "classic
            // three-axis rules only", #113)
            return Err(SpecVerdict::Inconclusive);
        };
        for (i, arg) in proto.args.iter().enumerate() {
            let reg = (i + 1) as u8;
            let v = state.reg(reg);
            self.check_arg(state, pc, i, reg, *arg, v, id)?;
        }
        // stack-writing helpers: dynptr_from_mem writes the dynptr
        // slot in R4; dynptr_read writes R1's buffer — both BEFORE the
        // call-clobber (they read the pre-call registers)
        if id == 197
            && let SpecValue::PtrToStack { lo, hi, frameno } = state.reg(4)
            && lo == hi
        {
            let (s1, s2) = dynptr_slots_of(lo).ok_or_else(|| {
                SpecVerdict::Reject(SpecFailure::new(pc, "dynptr slot out of frame"))
            })?;
            if let Some(stack) = state.frame_stack_mut(frameno) {
                stack.dynptr[s1] = true;
                stack.dynptr[s2] = true;
                mark_range_init(stack, lo, 16);
            }
        }
        if id == 201
            && let SpecValue::PtrToStack { lo, hi, frameno } = state.reg(1)
            && lo == hi
        {
            let len = match state.reg(2) {
                SpecValue::Scalar { lo, hi, .. } if lo == hi => lo as i64,
                _ => return Err(self.failure(pc, "dynptr_read length is not a constant")),
            };
            // the dst buffer must be fully inside the frame (SP2)
            if lo < -(SPEC_STACK_SIZE as i64) || lo + len > 0 {
                return Err(self.failure(pc, "dynptr_read dst buffer out of the frame"));
            }
            if let Some(stack) = state.frame_stack_mut(frameno) {
                mark_range_init(stack, lo, len);
            }
        }
        // ringbuf submit/discard releases the R1 reference (kernel
        // ARG_PTR_TO_MEM | OBJ_RELEASE)
        if matches!(id, 132 | 133)
            && let SpecValue::PtrToMem { id: ref_id, .. } = state.reg(1)
            && !state.release_ref(ref_id)
        {
            return Err(self.failure(pc, format!("release of unacquired reference id={ref_id}")));
        }
        match proto.ret {
            SpecRet::Uninit => state.set_reg(0, SpecValue::Uninit),
            SpecRet::UnknownScalar => state.set_reg(0, SpecValue::unknown_scalar()),
            SpecRet::UnknownU32 => {
                state.set_reg(0, SpecValue::scalar_range(0, u32::MAX as u64));
            }
            SpecRet::CpuId => {
                state.set_reg(
                    0,
                    SpecValue::scalar_range(0, u64::from(self.nr_cpu_ids.saturating_sub(1))),
                );
            }
            SpecRet::MapValueOrNull => {
                let size = match state.reg(1) {
                    SpecValue::PtrToMap { value_size, .. } => value_size,
                    _ => 0,
                };
                self.next_ref_id += 1;
                state.set_reg(
                    0,
                    SpecValue::PtrToMapValueOrNull {
                        size,
                        id: self.next_ref_id,
                    },
                );
            }
            SpecRet::MemOrNull => {
                self.next_ref_id += 1;
                let id = self.next_ref_id;
                let size = match state.reg(2) {
                    SpecValue::Scalar { lo, hi, .. } if lo == hi => lo as u32,
                    _ => 0,
                };
                state.set_reg(0, SpecValue::PtrToMemOrNull { size, id });
                state.acquire_ref(id).map_err(|e| self.failure(pc, e))?;
            }
        }
        // the kernel call convention: R1..R5 are clobbered
        for r in 1..=5 {
            state.set_reg(r, SpecValue::Uninit);
        }
        // a helper call unprotects spilled pointer slots: the kernel
        // re-types the spilled register to a scalar (bpf-next
        // empirical — partial writes and narrow fills over a spill
        // are accepted after any helper call). The spec mirrors that:
        // the spilled pointer becomes an unknown scalar spill, so
        // later partial writes no longer trip the corruption rule.
        for slot in state.cur.stack.spill.iter_mut() {
            if matches!(slot, Some(Spill::Ptr(_))) {
                *slot = Some(Spill::Scalar {
                    lo: 0,
                    hi: u64::MAX,
                    tnum: Tnum::unknown(),
                });
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)] // the arg contract signature
    fn check_arg(
        &self,
        state: &SpecState,
        pc: u32,
        arg_idx: usize,
        reg: u8,
        expected: SpecArg,
        actual: SpecValue,
        id: i32,
    ) -> Result<(), SpecVerdict> {
        let ok = match expected {
            SpecArg::PtrToMap => matches!(actual, SpecValue::PtrToMap { .. }),
            SpecArg::PtrToStack => matches!(actual, SpecValue::PtrToStack { .. }),
            SpecArg::PtrToStackInit { size } => {
                if let SpecValue::PtrToStack { lo, hi, frameno } = actual
                    && lo == hi
                {
                    // determine the required size from the map metadata
                    // of the map pointer in R1: map_update's arg3 is
                    // the VALUE buffer (value_size), everything else
                    // keyed is the KEY buffer (key_size)
                    let n = if size == 0 {
                        match (id, arg_idx, state.reg(1)) {
                            (2, 2, SpecValue::PtrToMap { value_size, .. }) => value_size,
                            (1..=3, _, SpecValue::PtrToMap { key_size, .. }) => key_size,
                            _ => 0,
                        }
                    } else {
                        size
                    };
                    let abs = SPEC_STACK_SIZE as i64 + lo;
                    state.frame_stack(frameno).is_some_and(|stack| {
                        (0..(n as i64)).all(|i| {
                            let idx = abs + i;
                            idx >= 0 && (idx as usize) < SPEC_STACK_SIZE && stack.init[idx as usize]
                        })
                    })
                } else {
                    false
                }
            }
            SpecArg::Scalar => actual.is_scalar(),
            SpecArg::PtrToMapValue => matches!(actual, SpecValue::PtrToMapValue { .. }),
            SpecArg::PtrToMem => matches!(actual, SpecValue::PtrToMem { .. }),
            SpecArg::PtrToDynptr => {
                if let SpecValue::PtrToStack {
                    lo, hi, frameno, ..
                } = actual
                    && lo == hi
                {
                    state.frame_stack(frameno).is_some_and(|stack| {
                        matches!(dynptr_slots_of(lo), Some((s1, s2)) if stack.dynptr[s1] && stack.dynptr[s2])
                    })
                } else {
                    false
                }
            }
            SpecArg::PtrToDynptrW => {
                // the write target: the slot must be in frame (the
                // runner marks the slot initialized after the call)
                if let SpecValue::PtrToStack { lo, hi, .. } = actual
                    && lo == hi
                {
                    dynptr_slots_of(lo).is_some()
                } else {
                    false
                }
            }
        };
        if ok {
            return Ok(());
        }
        // The kernel's `check_helper_mem_access` default branch accepts a
        // constant NULL pointer for an `ARG_MEM_SIZE_OR_ZERO` memory argument
        // whose size argument is the constant 0 (#233).
        if let Some((mem_arg, size_arg)) = mem_size_or_zero_args(id)
            && mem_arg == arg_idx
            && matches!(
                expected,
                SpecArg::PtrToStack | SpecArg::PtrToMem | SpecArg::PtrToMapValue
            )
            && is_const_zero(actual)
            && is_const_zero(state.reg((size_arg + 1) as u8))
        {
            return Ok(());
        }
        Err(self.failure(
            pc,
            format!("R{reg} type mismatch for helper argument {expected:?}"),
        ))
    }

    // ── memory access ─────────────────────────────────────────────────

    #[allow(clippy::too_many_arguments)] // the access signature (base, off, size, value)
    fn store(
        &self,
        state: &mut SpecState,
        pc: u32,
        base: u8,
        off: i64,
        size: MemSize,
        value: SpecValue,
    ) -> Result<(), SpecVerdict> {
        let base_v = state.reg(base);
        let bytes = size_bytes(size);
        match base_v {
            SpecValue::PtrToStack { lo, hi, frameno } => {
                let start = lo.saturating_add(off);
                let end = hi.saturating_add(off).saturating_add(bytes as i64);
                self.check_stack_range(pc, start, end, bytes as i64)?;
                // kernel check_stack_write_fixed_off: writing a stack
                // pointer into a caller frame is rejected ("cannot
                // spill pointers to stack into stack frame of the
                // caller")
                if frameno != state.curframe && matches!(value, SpecValue::PtrToStack { .. }) {
                    return Err(self.failure(
                        pc,
                        "cannot spill pointers to stack into stack frame of the caller",
                    ));
                }
                let Some(frame_stack) = state.frame_stack_mut(frameno) else {
                    return Err(self.failure(pc, "stack access through an inactive frame"));
                };
                // a full 8-byte spill or a plain byte write
                if bytes == 8 && lo == hi {
                    let slot = slot_of(SPEC_STACK_SIZE as i64 + start).ok_or_else(|| {
                        SpecVerdict::Reject(SpecFailure::new(pc, "stack slot out of the frame"))
                    })?;
                    let spill = match value {
                        SpecValue::Scalar { lo, hi, tnum } => Spill::Scalar { lo, hi, tnum },
                        other => Spill::Ptr(other),
                    };
                    // a spill over an existing spill replaces it
                    frame_stack.spill[slot] = Some(spill);
                    mark_range_init(frame_stack, start, 8);
                    // the spilled scalar's bytes must land in the byte
                    // array: a narrow (sub-dword) load from a spilled
                    // slot reads through the bytes, not the spill (the
                    // kernel's STACK_SPILL slot also carries the raw
                    // bytes). Writing only the spill left every byte
                    // zero, so `ldxb` of a spilled 0x…80 read 0 and
                    // downstream branches refined the wrong state
                    // (mseed-202608263555-76710).
                    if let SpecValue::Scalar { lo, hi, .. } = value
                        && lo == hi
                    {
                        let abs = SPEC_STACK_SIZE as i64 + start;
                        for i in 0..8 {
                            frame_stack.bytes[(abs + i) as usize] = (lo >> (8 * i as u32)) as u8;
                        }
                    }
                    return Ok(());
                }
                // narrow write over a spilled slot refuses pointer
                // corruption
                if lo == hi {
                    let abs = SPEC_STACK_SIZE as i64 + start;
                    // the slot containing the written bytes (floor — a
                    // 4-byte write may touch the upper half of a slot)
                    let slot = (abs / 8) as usize;
                    if slot >= SPEC_SLOTS {
                        return Err(self.failure(pc, "stack slot out of the frame"));
                    }
                    if matches!(frame_stack.spill[slot], Some(Spill::Ptr(_))) {
                        return Err(
                            self.failure(pc, "attempt to corrupt spilled pointer (narrow write)")
                        );
                    }
                    let had_spill = frame_stack.spill[slot].is_some();
                    // A partial write changes the bytes but no longer
                    // represents the previous full-width spill value.
                    frame_stack.spill[slot] = None;
                    // the privileged kernel rule: a 4-byte store to the
                    // LSB half of an empty slot initializes the slot's
                    // other half as unknown (save_register_state marks
                    // the remainder MISC) — a later read of the other
                    // half is then initialized (partial_kill_read)
                    if bytes == 4 && start.rem_euclid(8) == 0 && !had_spill {
                        for i in 4..8 {
                            let idx = abs + i;
                            frame_stack.init[idx as usize] = true;
                            frame_stack.bytes[idx as usize] = 0;
                        }
                    }
                } else {
                    // variable-offset write: initialize every covered
                    // byte; a write touching a spilled slot is refused
                    // (kernel: "invalid indirect write to spilled
                    // value")
                    let first = (SPEC_STACK_SIZE as i64 + start) / 8;
                    let last = (SPEC_STACK_SIZE as i64 + end - 1) / 8;
                    for slot in first..=last {
                        if frame_stack
                            .spill
                            .get(slot as usize)
                            .is_some_and(|s| s.is_some())
                        {
                            return Err(self.failure(pc, "invalid indirect write to spilled value"));
                        }
                    }
                    for idx in (SPEC_STACK_SIZE as i64 + start).max(0)
                        ..(SPEC_STACK_SIZE as i64 + end).min(SPEC_STACK_SIZE as i64)
                    {
                        frame_stack.init[idx as usize] = true;
                        frame_stack.bytes[idx as usize] = 0;
                    }
                    return Ok(());
                }
                for i in 0..bytes {
                    let idx = SPEC_STACK_SIZE as i64 + start + i as i64;
                    let b = match value {
                        SpecValue::Scalar { lo, hi, .. } if lo == hi => {
                            (lo >> (8 * i as u32)) as u8
                        }
                        _ => 0,
                    };
                    frame_stack.init[idx as usize] = true;
                    frame_stack.bytes[idx as usize] = b;
                }
                Ok(())
            }
            SpecValue::PtrToCtx { off: base_off } => {
                // context store through the program type's writable table
                // (#195); the ctx pointer register is unchanged
                if matches!(value, SpecValue::Uninit) {
                    return Err(self.failure(pc, "register is uninitialized (context store)"));
                }
                let total = base_off.saturating_add(off);
                let total = i32::try_from(total)
                    .map_err(|_| self.failure(pc, "context access with an out-of-range offset"))?;
                match crate::ctx::write(self.prog_type, total, bytes as u32) {
                    Ok(()) => Ok(()),
                    Err(crate::ctx::CtxError::Misaligned) => Err(self.failure(
                        pc,
                        format!("misaligned context access off={total} size={bytes}"),
                    )),
                    Err(crate::ctx::CtxError::Unmodeled(field)) => Err(self.failure(
                        pc,
                        format!(
                            "ctx store of unmodeled field {} (prog type {})",
                            field, self.prog_type
                        ),
                    )),
                    Err(crate::ctx::CtxError::Invalid) => Err(self.failure(
                        pc,
                        format!("invalid bpf_context access off={total} size={bytes}"),
                    )),
                }
            }
            SpecValue::PtrToMapValue {
                lo,
                hi,
                size: v_size,
            } => {
                let start = lo.saturating_add(off);
                let end = hi.saturating_add(off).saturating_add(bytes as i64);
                self.check_map_range(pc, start, end, v_size as i64, bytes as i64)?;
                Ok(())
            }
            SpecValue::PtrToMem {
                lo,
                hi,
                size: m_size,
                ..
            } => {
                let start = lo.saturating_add(off);
                let end = hi.saturating_add(off).saturating_add(bytes as i64);
                self.check_map_range(pc, start, end, m_size as i64, bytes as i64)?;
                Ok(())
            }
            SpecValue::PtrToMapValueOrNull { .. } => Err(self.failure(
                pc,
                "invalid mem access of a map value pointer (NULL not yet refined)",
            )),
            _ => Err(self.failure(pc, "invalid mem access (non-pointer base)")),
        }
    }

    #[allow(clippy::too_many_arguments)] // the access signature (base, off, size, sign)
    fn load(
        &self,
        state: &mut SpecState,
        pc: u32,
        base: u8,
        off: i64,
        size: MemSize,
        sign_extend: bool,
    ) -> Result<SpecValue, SpecVerdict> {
        let base_v = state.reg(base);
        let bytes = size_bytes(size);
        match base_v {
            SpecValue::PtrToStack { lo, hi, frameno } => {
                let start = lo.saturating_add(off);
                let end = hi.saturating_add(off).saturating_add(bytes as i64);
                self.check_stack_range(pc, start, end, bytes as i64)?;
                let Some(frame_stack) = state.frame_stack(frameno) else {
                    return Err(self.failure(pc, "stack access through an inactive frame"));
                };
                if lo != hi {
                    // variable-offset stack read: EVERY byte any access
                    // could touch (the full [start, end) interval) must
                    // be initialized and free of spilled values
                    // (kernel: "invalid indirect read from stack ...
                    // spilled")
                    let first = (SPEC_STACK_SIZE as i64 + start).max(0);
                    let last = (SPEC_STACK_SIZE as i64 + end).min(SPEC_STACK_SIZE as i64);
                    for idx in first..last {
                        if !frame_stack.init[idx as usize] {
                            return Err(self.failure(
                                pc,
                                "variable-offset stack read over uninitialized bytes",
                            ));
                        }
                    }
                    for slot in first / 8..(last - 1) / 8 + 1 {
                        if frame_stack
                            .spill
                            .get(slot as usize)
                            .is_some_and(|s| s.is_some())
                        {
                            return Err(self.failure(
                                pc,
                                "invalid indirect read from stack over a spilled value",
                            ));
                        }
                    }
                    return Ok(SpecValue::unknown_scalar());
                }
                // exact spill fill
                if bytes == 8
                    && let Some(slot) = slot_of(SPEC_STACK_SIZE as i64 + start)
                    && let Some(spill) = frame_stack.spill[slot]
                {
                    return Ok(match spill {
                        Spill::Scalar { lo, hi, tnum } => SpecValue::scalar_with_tnum(lo, hi, tnum),
                        Spill::Ptr(p) => p,
                    });
                }
                // narrow fill of a spilled pointer — rejected
                if bytes < 8
                    && let Some(slot) = slot_of(SPEC_STACK_SIZE as i64 + start)
                    && matches!(frame_stack.spill[slot], Some(Spill::Ptr(_)))
                {
                    return Err(self.failure(
                        pc,
                        "narrow fill of a spilled pointer from stack (invalid read)",
                    ));
                }
                // byte-level init + value composition
                let mut v = 0u64;
                for i in 0..bytes {
                    let idx = SPEC_STACK_SIZE as i64 + start + i as i64;
                    if !frame_stack.init[idx as usize] {
                        return Err(self.failure(pc, "stack read of uninitialized bytes"));
                    }
                    v |= (frame_stack.bytes[idx as usize] as u64) << (8 * i as u32);
                }
                let v = apply_sign(v, bytes, sign_extend);
                Ok(SpecValue::const_scalar(v))
            }
            SpecValue::PtrToCtx { off: base_off } => {
                // context read through the program type's table (#135)
                let total = base_off.saturating_add(off);
                let total = i32::try_from(total)
                    .map_err(|_| self.failure(pc, "context access with an out-of-range offset"))?;
                match crate::ctx::read(self.prog_type, total, bytes as u32) {
                    Ok(crate::ctx::CtxAccess::Scalar) => Ok(if sign_extend {
                        SpecValue::unknown_scalar()
                    } else {
                        SpecValue::scalar_range(0, width_max(bytes))
                    }),
                    Ok(crate::ctx::CtxAccess::Pointer(field)) => Err(self.failure(
                        pc,
                        format!(
                            "ctx load of unmapped pointer field {} (prog type {})",
                            field, self.prog_type
                        ),
                    )),
                    Err(crate::ctx::CtxError::Unmodeled(field)) => Err(self.failure(
                        pc,
                        format!(
                            "ctx load of unmodeled field {} (prog type {})",
                            field, self.prog_type
                        ),
                    )),
                    Err(crate::ctx::CtxError::Invalid) | Err(crate::ctx::CtxError::Misaligned) => {
                        Err(self.failure(
                            pc,
                            format!("invalid bpf_context access off={total} size={bytes}"),
                        ))
                    }
                }
            }
            SpecValue::PtrToMapValue {
                lo,
                hi,
                size: v_size,
            } => {
                let start = lo.saturating_add(off);
                let end = hi.saturating_add(off).saturating_add(bytes as i64);
                self.check_map_range(pc, start, end, v_size as i64, bytes as i64)?;
                // map value memory is initialized by definition
                Ok(SpecValue::unknown_scalar())
            }
            SpecValue::PtrToMem {
                lo,
                hi,
                size: m_size,
                ..
            } => {
                let start = lo.saturating_add(off);
                let end = hi.saturating_add(off).saturating_add(bytes as i64);
                self.check_map_range(pc, start, end, m_size as i64, bytes as i64)?;
                Ok(SpecValue::unknown_scalar())
            }
            SpecValue::PtrToMapValueOrNull { .. } => Err(self.failure(
                pc,
                "invalid mem access of a map value pointer (NULL not yet refined)",
            )),
            SpecValue::Uninit => Err(self.failure(pc, "invalid mem access (uninitialized base)")),
            _ => Err(self.failure(pc, "invalid mem access (non-pointer base)")),
        }
    }

    /// SP2 stack range: in-frame bounds; size-alignment for widths >= 4
    /// (8-byte accesses 8-aligned, 4-byte accesses 4-aligned); the
    /// alignment applies to a variable offset only when every possible
    /// start point is on the grid.
    fn check_stack_range(
        &self,
        pc: u32,
        start: i64,
        end: i64,
        size: i64,
    ) -> Result<(), SpecVerdict> {
        if start < -(SPEC_STACK_SIZE as i64) || end > 0 {
            return Err(self.failure(pc, format!("invalid stack access (off {start}..{end})")));
        }
        if size >= 4 && !aligned_across(start, end - size, size) {
            return Err(self.failure(
                pc,
                format!("misaligned stack access (off {start}, size {size})"),
            ));
        }
        Ok(())
    }

    fn check_map_range(
        &self,
        pc: u32,
        start: i64,
        end: i64,
        bound: i64,
        size: i64,
    ) -> Result<(), SpecVerdict> {
        if start < 0 || end > bound {
            return Err(self.failure(
                pc,
                format!("invalid access to map value (off {start}..{end}, bound {bound})"),
            ));
        }
        if size >= 4 && !aligned_across(start, end - size, size) {
            return Err(self.failure(pc, format!("misaligned access (off {start}, size {size})")));
        }
        Ok(())
    }

    // ── control flow ───────────────────────────────────────────────────

    #[allow(clippy::too_many_arguments)] // the compare signature (dst, cmp, src, off)
    fn branch(
        &self,
        worklist: &mut Vec<WorkItem>,
        pc: u32,
        state: SpecState,
        dst: u8,
        cmp: Cmp,
        src: SpecValue,
        offset: i16,
        same_reg: bool,
    ) -> SpecVerdict {
        let target = branch_target(pc, offset);
        let d = state.cur.regs[dst as usize];
        if d.is_pointer() || src.is_pointer() {
            return self.pointer_branch(worklist, pc, state, dst, cmp, src, target);
        }
        let Some((dlo, dhi)) = d.as_scalar() else {
            return self.failure(pc, "comparison on an uninitialized register");
        };
        // rX <op> rX compares a register with itself: the two sides are
        // the SAME value, not independent intervals. Only the exactly
        // true outcomes survive (rX<rX and rX>rX are dead, rX<=rX,
        // rX>=rX and rX==rX are always true, rX!=rX is dead). Treating
        // the sides independently spawned phantom taken paths
        // (mseed-202608263552-66434: `jlt r0,r0` kept a taken path whose
        // successor read r1 as an uninitialized register).
        if same_reg {
            let (taken, fall) = self_compare_refine(cmp);
            return self.emit_refined(worklist, state, dst, taken, fall, target, pc + 1);
        }
        let Some((slo, shi)) = src.as_scalar() else {
            return self.failure(pc, "comparison against an uninitialized register");
        };
        let (taken, fall) = unsigned_cmp_refine((dlo, dhi), (slo, shi), cmp);
        self.emit_refined(worklist, state, dst, taken, fall, target, pc + 1)
    }

    #[allow(clippy::too_many_arguments)] // the compare signature (dst, cmp, src, off)
    fn branch_signed(
        &self,
        worklist: &mut Vec<WorkItem>,
        pc: u32,
        state: SpecState,
        dst: u8,
        cmp: Cmp,
        src: SpecValue,
        offset: i16,
        same_reg: bool,
    ) -> SpecVerdict {
        let target = branch_target(pc, offset);
        let d = state.cur.regs[dst as usize];
        if d.is_pointer() || src.is_pointer() {
            return self.failure(pc, "signed comparison on pointers is not allowed");
        }
        let Some((dlo, dhi)) = d.as_scalar() else {
            return self.failure(pc, "signed comparison on an uninitialized register");
        };
        if same_reg {
            let (taken, fall) = self_compare_refine(cmp);
            return self.emit_refined(worklist, state, dst, taken, fall, target, pc + 1);
        }
        let Some((slo, shi)) = src.as_scalar() else {
            return self.failure(pc, "signed comparison against an uninitialized register");
        };
        let (taken, fall) = signed_cmp_refine((dlo, dhi), (slo, shi), cmp);
        self.emit_refined(worklist, state, dst, taken, fall, target, pc + 1)
    }

    /// Push the refined branch successors; an empty interval list
    /// means the outcome is infeasible.
    #[allow(clippy::too_many_arguments)] // the refined successor lists
    fn emit_refined(
        &self,
        worklist: &mut Vec<WorkItem>,
        state: SpecState,
        dst: u8,
        taken: Vec<(u64, u64)>,
        fall: Vec<(u64, u64)>,
        target: u32,
        fall_pc: u32,
    ) -> SpecVerdict {
        let base = state.reg(dst);
        for r in taken {
            let mut st = state;
            st.cur.regs[dst as usize] = base.refine_scalar(r.0, r.1);
            self.push(worklist, target, st);
        }
        for r in fall {
            let mut st = state;
            st.cur.regs[dst as usize] = base.refine_scalar(r.0, r.1);
            self.push(worklist, fall_pc, st);
        }
        SpecVerdict::Accept
    }

    /// Equality / NULL checks on pointers: refines nullable pointers
    /// (and releases the reference on the null side — kernel
    /// mark_ptr_or_null_regs) and refuses ordering compares.
    #[allow(clippy::too_many_arguments)] // the pointer compare signature
    fn pointer_branch(
        &self,
        worklist: &mut Vec<WorkItem>,
        pc: u32,
        state: SpecState,
        dst: u8,
        cmp: Cmp,
        src: SpecValue,
        target: u32,
    ) -> SpecVerdict {
        let d = state.cur.regs[dst as usize];
        match (d, src) {
            (SpecValue::PtrToMapValueOrNull { size, id }, SpecValue::Scalar { lo, hi, .. })
                if lo == 0 && hi == 0 =>
            {
                let mut t = state;
                let mut f = state;
                // kernel mark_ptr_or_null_regs: every register holding
                // the same id is refined together (alias refinement)
                match cmp {
                    Cmp::Eq => {
                        for reg in t.cur.regs.iter_mut() {
                            if matches!(reg, SpecValue::PtrToMapValueOrNull { id: rid, .. } if *rid == id)
                            {
                                *reg = SpecValue::const_scalar(0);
                            }
                        }
                        for reg in f.cur.regs.iter_mut() {
                            if matches!(reg, SpecValue::PtrToMapValueOrNull { id: rid, .. } if *rid == id)
                            {
                                *reg = SpecValue::PtrToMapValue { lo: 0, hi: 0, size };
                            }
                        }
                    }
                    Cmp::Ne => {
                        for reg in f.cur.regs.iter_mut() {
                            if matches!(reg, SpecValue::PtrToMapValueOrNull { id: rid, .. } if *rid == id)
                            {
                                *reg = SpecValue::const_scalar(0);
                            }
                        }
                        for reg in t.cur.regs.iter_mut() {
                            if matches!(reg, SpecValue::PtrToMapValueOrNull { id: rid, .. } if *rid == id)
                            {
                                *reg = SpecValue::PtrToMapValue { lo: 0, hi: 0, size };
                            }
                        }
                    }
                    _ => {
                        return self.failure(
                            pc,
                            "ordering comparison on a nullable pointer is not allowed",
                        );
                    }
                }
                self.push(worklist, target, t);
                self.push(worklist, pc + 1, f);
                SpecVerdict::Accept
            }
            (SpecValue::PtrToMemOrNull { size, id }, SpecValue::Scalar { lo, hi, .. })
                if lo == 0 && hi == 0 =>
            {
                let mut t = state;
                let mut f = state;
                // the reference is released on the null side (kernel
                // mark_ptr_or_null_regs) and lives on the non-null side
                match cmp {
                    Cmp::Eq => {
                        t.cur.regs[dst as usize] = SpecValue::const_scalar(0);
                        let _ = t.release_ref(id);
                        f.cur.regs[dst as usize] = SpecValue::PtrToMem {
                            lo: 0,
                            hi: 0,
                            size,
                            id,
                        };
                    }
                    Cmp::Ne => {
                        f.cur.regs[dst as usize] = SpecValue::const_scalar(0);
                        let _ = f.release_ref(id);
                        t.cur.regs[dst as usize] = SpecValue::PtrToMem {
                            lo: 0,
                            hi: 0,
                            size,
                            id,
                        };
                    }
                    _ => {
                        return self.failure(
                            pc,
                            "ordering comparison on a nullable mem pointer is not allowed",
                        );
                    }
                }
                self.push(worklist, target, t);
                self.push(worklist, pc + 1, f);
                SpecVerdict::Accept
            }
            (d, s)
                if matches!(d, SpecValue::PtrToStack { .. } | SpecValue::PtrToCtx { .. })
                    && matches!(s, SpecValue::PtrToStack { .. } | SpecValue::PtrToCtx { .. }) =>
            {
                match cmp {
                    Cmp::Eq => self.push(worklist, target, state),
                    Cmp::Ne => self.push(worklist, pc + 1, state),
                    _ => return self.failure(pc, "ordering comparison of pointers is not allowed"),
                }
                SpecVerdict::Accept
            }
            // two function references: equality/inequality only (kernel
            // check_cond_jmp_op; ordering on pointers is prohibited)
            (SpecValue::PtrToFunc { .. }, SpecValue::PtrToFunc { .. }) => {
                match cmp {
                    Cmp::Eq | Cmp::Ne => {
                        self.push(worklist, target, state);
                        self.push(worklist, pc + 1, state);
                    }
                    _ => return self.failure(pc, "ordering comparison of pointers is not allowed"),
                }
                SpecVerdict::Accept
            }
            // A pointer compared with an arbitrary scalar is allowed for
            // privileged loaders (allow_ptr_leaks); the unprivileged
            // kernel rejects it with "R%d pointer comparison prohibited"
            // (verifier/jump.c, #143). No refinement: the comparison is
            // not statically decidable.
            (d, s) if (d.is_pointer() && s.is_scalar()) || (d.is_scalar() && s.is_pointer()) => {
                self.push(worklist, target, state);
                self.push(worklist, pc + 1, state);
                SpecVerdict::Accept
            }
            // comparing a pointer to a non-null scalar or a different
            // kind: refuse (kernel "same type check failed")
            _ => self.failure(pc, "comparing different pointer kinds is not allowed"),
        }
    }
}

// ── free functions ──────────────────────────────────────────────────────────

type Range2 = (u64, u64);

/// The unrefined full u64 interval.
const FULL: Range2 = (0, u64::MAX);

/// One comparison operator, normalized to `dst CMP src`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cmp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// The refinement for `rX <op> rX`: a register compared with itself.
/// Only the exactly-true outcomes survive — the interval is unchanged
/// on the surviving path (no refinement is possible from a tautology).
fn self_compare_refine(cmp: Cmp) -> (Vec<Range2>, Vec<Range2>) {
    match cmp {
        Cmp::Eq | Cmp::Le | Cmp::Ge => (vec![FULL], vec![]),
        Cmp::Ne | Cmp::Lt | Cmp::Gt => (vec![], vec![FULL]),
    }
}

/// Negate a scalar interval with wrapping semantics: `[lo,hi]` becomes
/// `[-hi, -lo]` in the signed view. Used for `ptr -= scalar`.
fn negate_scalar(v: SpecValue) -> SpecValue {
    let (lo, hi) = match v.as_scalar() {
        Some(r) => r,
        None => return v,
    };
    let (slo, shi) = match as_signed((lo, hi)) {
        Some(s) => s,
        None => return SpecValue::unknown_scalar(),
    };
    let (nlo, nhi) = (shi.wrapping_neg(), slo.wrapping_neg());
    SpecValue::scalar_range(nlo as u64, nhi as u64)
}

fn unsigned_cmp_refine(d: Range2, s: Range2, cmp: Cmp) -> (Vec<Range2>, Vec<Range2>) {
    let take = |d: Range2, s: Range2, cmp: Cmp| -> Vec<Range2> {
        match cmp {
            Cmp::Eq => {
                let lo = d.0.max(s.0);
                let hi = d.1.min(s.1);
                if lo <= hi { vec![(lo, hi)] } else { vec![] }
            }
            Cmp::Ne => {
                // dst != src: infeasible when src covers every dst
                // value; otherwise exclude the src interval from dst
                // (splitting into two intervals when src pokes into
                // the middle)
                if s.0 <= d.0 && s.1 >= d.1 {
                    vec![]
                } else {
                    let mut out = Vec::new();
                    if s.0 > d.0 {
                        out.push((d.0, d.1.min(s.0 - 1)));
                    }
                    if s.1 < d.1 {
                        // clamp to dst: when src lies entirely below
                        // dst (s.1 < d.0) the whole dst range survives
                        // and the interval must not be widened below
                        // d.0 (#241)
                        out.push(((s.1 + 1).max(d.0), d.1));
                    }
                    out
                }
            }
            Cmp::Lt => {
                // dst < src is infeasible only when src is exactly 0
                // (s.1 == 0 implies s.0 == 0, so the s.1 - 1 below
                // cannot underflow). A src interval that merely
                // *starts* at 0 (e.g. a byte loaded from the packet,
                // [0, 255]) still admits dst < src for dst values up
                // to s.1 - 1 (#236).
                if s.1 == 0 || d.0 > s.1 {
                    vec![]
                } else {
                    let hi = d.1.min(s.1 - 1);
                    if d.0 <= hi { vec![(d.0, hi)] } else { vec![] }
                }
            }
            Cmp::Le => {
                if d.0 > s.1 {
                    vec![]
                } else {
                    vec![(d.0, d.1.min(s.1))]
                }
            }
            Cmp::Gt => {
                if s.0 == u64::MAX || d.1 <= s.0 {
                    vec![]
                } else {
                    vec![(d.0.max(s.0 + 1), d.1)]
                }
            }
            Cmp::Ge => {
                if d.1 < s.0 {
                    vec![]
                } else {
                    vec![(d.0.max(s.0), d.1)]
                }
            }
        }
    };
    (take(d, s, cmp), take(d, s, negate(cmp)))
}

fn signed_cmp_refine(d: Range2, s: Range2, cmp: Cmp) -> (Vec<Range2>, Vec<Range2>) {
    // map both ranges into the SIGNED i64 view; if either straddles
    // the sign bit the branch stays unrefined (both outcomes open)
    let Some((dlo, dhi)) = as_signed(d) else {
        return (vec![d], vec![d]);
    };
    let Some((slo, shi)) = as_signed(s) else {
        return (vec![d], vec![d]);
    };
    let take = |dlo: i64, dhi: i64, slo: i64, shi: i64, cmp: Cmp| -> Vec<Range2> {
        match cmp {
            Cmp::Eq => {
                let lo = dlo.max(slo);
                let hi = dhi.min(shi);
                if lo <= hi {
                    vec![(lo as u64, hi as u64)]
                } else {
                    vec![]
                }
            }
            Cmp::Ne => {
                // dst != src in the signed view: infeasible when src
                // covers dst; otherwise exclude the src interval
                if slo <= dlo && shi >= dhi {
                    vec![]
                } else {
                    let mut out = Vec::new();
                    if slo > dlo {
                        out.push((dlo as u64, dhi.min(slo - 1) as u64));
                    }
                    if shi < dhi {
                        // clamp to dst (signed view): a src interval
                        // entirely below dst leaves the whole dst range
                        // intact, never widening it (#241)
                        out.push(((shi + 1).max(dlo) as u64, dhi as u64));
                    }
                    out
                }
            }
            Cmp::Lt => {
                if dlo > shi || shi == i64::MIN {
                    vec![]
                } else {
                    let hi = dhi.min(shi - 1);
                    if dlo <= hi {
                        vec![(dlo as u64, hi as u64)]
                    } else {
                        vec![]
                    }
                }
            }
            Cmp::Le => {
                if dlo > shi {
                    vec![]
                } else {
                    vec![(dlo as u64, dhi.min(shi) as u64)]
                }
            }
            Cmp::Gt => {
                if dhi <= slo || slo == i64::MAX {
                    vec![]
                } else {
                    vec![(dlo.max(slo + 1) as u64, dhi as u64)]
                }
            }
            Cmp::Ge => {
                if dhi < slo {
                    vec![]
                } else {
                    vec![(dlo.max(slo) as u64, dhi as u64)]
                }
            }
        }
    };
    (
        take(dlo, dhi, slo, shi, cmp),
        take(dlo, dhi, slo, shi, negate(cmp)),
    )
}

fn negate(cmp: Cmp) -> Cmp {
    match cmp {
        Cmp::Eq => Cmp::Ne,
        Cmp::Ne => Cmp::Eq,
        Cmp::Lt => Cmp::Ge,
        Cmp::Ge => Cmp::Lt,
        Cmp::Gt => Cmp::Le,
        Cmp::Le => Cmp::Gt,
    }
}

/// Whether every point in `[lo, hi]` (the access start interval) is on
/// the `align` grid.
fn aligned_across(lo: i64, hi: i64, align: i64) -> bool {
    if lo == hi {
        return lo.rem_euclid(align) == 0;
    }
    lo.rem_euclid(align) == 0 && hi.rem_euclid(align) == 0 && ((hi - lo) % align == 0)
}

fn mark_range_init(stack: &mut SpecStack, off: i64, len: i64) {
    let base = SPEC_STACK_SIZE as i64 + off;
    for i in base.max(0)..(base + len).min(SPEC_STACK_SIZE as i64) {
        stack.init[i as usize] = true;
    }
}

fn slot_of(abs: i64) -> Option<usize> {
    if abs >= 0 && abs % 8 == 0 && abs + 8 <= SPEC_STACK_SIZE as i64 {
        Some(abs as usize / 8)
    } else {
        None
    }
}

/// The largest unsigned value a plain load of `bytes` bytes yields.
fn width_max(bytes: usize) -> u64 {
    if bytes >= 8 {
        u64::MAX
    } else {
        (1u64 << (bytes * 8)) - 1
    }
}

fn size_bytes(size: MemSize) -> usize {
    match size {
        MemSize::B => 1,
        MemSize::H => 2,
        MemSize::W => 4,
        MemSize::DW => 8,
    }
}

fn branch_target(pc: u32, offset: i16) -> u32 {
    (pc as i64 + 1 + offset as i64) as u32
}

fn apply_sign(v: u64, bytes: usize, sign_extend: bool) -> u64 {
    if !sign_extend {
        return v;
    }
    match bytes {
        1 => (v as i8) as u64,
        2 => (v as i16) as u64,
        4 => (v as i32) as u64,
        _ => v,
    }
}

fn push_frame(saved: &mut [Option<SpecFrame>; 7], frame: SpecFrame) -> Result<(), ()> {
    let slot = saved.iter().position(|f| f.is_none()).ok_or(())?;
    saved[slot] = Some(frame);
    Ok(())
}

fn pop_frame(saved: &mut [Option<SpecFrame>; 7]) -> Option<SpecFrame> {
    let slot = saved.iter().rposition(|f| f.is_some())?;
    saved[slot].take()
}

fn caller_exists(saved: [Option<SpecFrame>; 7]) -> bool {
    saved.iter().any(|f| f.is_some())
}

/// The tnum companion of [`alu_range`]: mirrors the kernel's bit-level
/// transfer functions for the supported operators. The result is
/// intersected with `Tnum::from_range` of the interval result by the
/// caller, so an unmodelled operator (or an unrepresentable shift
/// amount) degrades to the interval bound instead of losing soundness.
fn spec_alu_tnum(op: Op, d: Tnum, s: Tnum, s_range: Range2, width32: bool) -> Tnum {
    let (op_d, op_s) = if width32 {
        (d.subreg(), s.subreg())
    } else {
        (d, s)
    };
    let raw = match op {
        Op::Add => op_d.add(op_s),
        Op::Sub => op_d.sub(op_s),
        Op::And => op_d.and(op_s),
        Op::Or => op_d.or(op_s),
        Op::Xor => op_d.xor(op_s),
        Op::Lsh if s_range.0 == s_range.1 && s_range.0 < if width32 { 32 } else { 64 } => {
            op_d.lshift(s_range.0 as u32)
        }
        Op::Rsh if s_range.0 == s_range.1 && s_range.0 < if width32 { 32 } else { 64 } => {
            op_d.rshift(s_range.0 as u32)
        }
        Op::Arsh if !width32 && s_range.0 == s_range.1 && s_range.0 < 64 => {
            op_d.arshift(s_range.0 as u32)
        }
        // mul/div/mod/neg and variable shifts have no tnum rule in the
        // spec; the interval-result intersection below still applies
        _ => Tnum::unknown(),
    };
    if width32 { raw.subreg() } else { raw }
}

/// Decide `(dst & src) != 0` from the spec scalars' tnum and constant
/// values (the kernel's `is_branch_taken` JSET case).
fn jset_verdict_spec(d: SpecValue, s: SpecValue) -> Option<bool> {
    if let (Some(dc), Some(sc)) = (spec_const(d), spec_const(s)) {
        return Some((dc & sc) != 0);
    }
    let (Some(dt), Some(st)) = (d.scalar_tnum(), s.scalar_tnum()) else {
        return None;
    };
    // a bit known 1 on both sides forces the AND nonzero
    if (dt.value & !dt.mask) & (st.value & !st.mask) != 0 {
        return Some(true);
    }
    // no bit can be 1 on both sides: the AND is always zero
    if ((dt.value | dt.mask) & (st.value | st.mask)) == 0 {
        return Some(false);
    }
    None
}

/// Refine both scalar operands on the taken side of `dst & src != 0`
/// (kernel `regs_refine_cond_op` `BPF_JSET`): only a single-bit constant
/// mask lets the verifier learn a definite bit.
fn refine_jset_taken(d: SpecValue, s: SpecValue) -> (SpecValue, SpecValue) {
    if let Some(mask) = spec_const(s)
        && mask.count_ones() == 1
    {
        return (set_tnum_bits(d, mask), s);
    }
    if let Some(mask) = spec_const(d)
        && mask.count_ones() == 1
    {
        return (d, set_tnum_bits(s, mask));
    }
    (d, s)
}

/// Refine both scalar operands on the false side of `dst & src != 0`:
/// every bit of the constant mask is zero (kernel `BPF_JSET | BPF_X`).
fn refine_jset_not_taken(d: SpecValue, s: SpecValue) -> (SpecValue, SpecValue) {
    if let Some(mask) = spec_const(s) {
        return (clear_tnum_bits(d, mask), s);
    }
    if let Some(mask) = spec_const(d) {
        return (d, clear_tnum_bits(s, mask));
    }
    (d, s)
}

fn set_tnum_bits(v: SpecValue, bits: u64) -> SpecValue {
    let SpecValue::Scalar { lo, hi, tnum } = v else {
        return v;
    };
    let tnum = tnum.or(Tnum::constant(bits));
    SpecValue::scalar_with_tnum(lo, hi, tnum)
}

fn clear_tnum_bits(v: SpecValue, bits: u64) -> SpecValue {
    let SpecValue::Scalar { lo, hi, tnum } = v else {
        return v;
    };
    let tnum = tnum.and(Tnum::constant(!bits));
    SpecValue::scalar_with_tnum(lo, hi, tnum)
}

/// Sound interval ALU over wrapping u64 (32-bit inputs are already
/// truncated — the result is zero-extended).
fn alu_range(op: Op, d: Range2, s: Range2) -> Range2 {
    // constant × constant folds exactly (the kernel's tnum algebra
    // knows the same): without this, `r2 = 12; r2 &= 10; jslt r2,4`
    // keeps the dead taken path alive and the spec walks code the
    // kernel eliminates (mseed-202608263552-88394/88489)
    if d.0 == d.1 && s.0 == s.1 {
        let (a, b) = (d.0, s.0);
        let folded = match op {
            Op::Add => a.wrapping_add(b),
            Op::Sub => a.wrapping_sub(b),
            Op::And => a & b,
            Op::Or => a | b,
            Op::Xor => a ^ b,
            Op::Mul => a.wrapping_mul(b),
            Op::Div => a.checked_div(b).unwrap_or(0),
            Op::Mod => a.checked_rem(b).unwrap_or(a),
            Op::Neg => a.wrapping_neg(),
            Op::Lsh => {
                if b >= 64 {
                    0
                } else {
                    a.wrapping_shl(b as u32)
                }
            }
            Op::Rsh => {
                if b >= 64 {
                    0
                } else {
                    a.wrapping_shr(b as u32)
                }
            }
            Op::Arsh => {
                if b >= 64 {
                    ((a as i64) >> 63) as u64
                } else {
                    ((a as i64).wrapping_shr(b as u32)) as u64
                }
            }
        };
        return (folded, folded);
    }
    match op {
        Op::Add => rng_add(d, s),
        Op::Sub => rng_sub(d, s),
        Op::And => rng_and(d, s),
        Op::Or => rng_or(d, s),
        Op::Xor => rng_xor(d, s),
        Op::Lsh => {
            // a non-constant amount, or one that may reach the width,
            // makes the result unbounded — exactly like the kernel's
            // scalar_min_max_lsh ("if we might shift our top bit out,
            // then we know nothing"; mseed-20260815-* empirical)
            if s.0 != s.1 || s.0 >= 64 {
                (0, u64::MAX)
            } else {
                rng_lsh(d, s.0 as u32)
            }
        }
        Op::Rsh => {
            if s.0 != s.1 || s.0 >= 64 {
                (0, u64::MAX)
            } else {
                rng_rsh(d, s.0 as u32)
            }
        }
        Op::Arsh => {
            if s.0 != s.1 || s.0 >= 64 {
                (0, u64::MAX)
            } else {
                rng_arsh(d, s.0 as u32)
            }
        }
        Op::Mul => rng_mul(d, s),
        // a divisor that may be zero has no bounded quotient
        Op::Div => match d.1.checked_div(s.0) {
            Some(hi) => (d.0 / s.1.max(1), hi),
            None => (0, u64::MAX),
        },
        Op::Mod => {
            if s.0 == 0 {
                (0, u64::MAX)
            } else {
                (0, s.1 - 1)
            }
        }
        Op::Neg => (0, u64::MAX),
    }
}

/// Every pc that is the target of a backward jump (a back edge) — the
/// kernel's loop heads (verifier.c: "insn_idx is the loop head").
fn compute_loop_heads(program: &[BpfInsn]) -> Vec<u32> {
    let mut heads: Vec<u32> = Vec::new();
    for (i, insn) in program.iter().enumerate() {
        let pc = i as u32;
        let target = match insn {
            BpfInsn::Jmp { offset } => branch_target(pc, *offset),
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
            | BpfInsn::UnwindGoto { offset } => branch_target(pc, *offset),
            _ => continue,
        };
        if target <= pc && !heads.contains(&target) {
            heads.push(target);
        }
    }
    heads
}

/// The ALU op view of the runner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    Add,
    Sub,
    And,
    Or,
    Xor,
    Lsh,
    Rsh,
    Arsh,
    #[allow(dead_code)] // exercised by issue #115 (SMT translation)
    Mul,
    Div,
    Mod,
    Neg,
}

#[derive(Debug, Clone, Copy)]
enum Rhs {
    Imm(i32),
    Reg(u8),
}

// ── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::insn::opcode;
    use crate::testutil::{insn_bytes, prog_bytes};
    use std::collections::HashMap;

    fn run(insns: &[[u8; 8]]) -> SpecVerdict {
        let bytes: Vec<u8> = insns.iter().flatten().copied().collect();
        let program = crate::insn::decode_program(&bytes).expect("decode");
        verify_spec(&program, &HashMap::new())
    }

    fn reject_contains(insns: &[[u8; 8]], needle: &str) -> bool {
        match run(insns) {
            SpecVerdict::Reject(f) => f.message.contains(needle),
            _ => false,
        }
    }

    fn spec_runner<'a>(program: &'a [BpfInsn], maps: &'a HashMap<u32, MapInfo>) -> SpecRunner<'a> {
        SpecRunner {
            program,
            maps,
            visited: HashMap::new(),
            loop_heads: Vec::new(),
            aux_ptr_types: vec![None; program.len()],
            next_ref_id: 0x4000_0000,
            limits: SpecLimits::default(),
            prog_type: crate::prog_type::ProgType::SocketFilter,
            nr_cpu_ids: crate::env::DEFAULT_NR_CPU_IDS,
        }
    }

    fn signed_range(lo: i64, hi: i64) -> SpecValue {
        SpecValue::Scalar {
            lo: lo as u64,
            hi: hi as u64,
            tnum: crate::tnum::Tnum::from_range(lo as u64, hi as u64),
        }
    }

    // ── BPF_MAX_VAR_OFF boundary regressions (#173) ─────────────────────

    #[test]
    fn spec_max_var_off_constant_boundary() {
        // kernel BPF_MAX_VAR_OFF = 1 << 29: |const addend| >= the bound
        // rejects at arithmetic time, just below accepts
        assert_eq!(BPF_MAX_VAR_OFF, 1 << 29);
        let max = BPF_MAX_VAR_OFF as i32;
        for (imm, accept) in [
            (max - 1, true),
            (-(max - 1), true),
            (max, false),
            (max + 1, false),
            (-max, false),
            (-(max + 1), false),
        ] {
            let insns = [
                insn_bytes(opcode::MOV_REG, 6, 10, 0, 0),
                insn_bytes(opcode::ADD_IMM, 6, 0, 0, imm),
                insn_bytes(opcode::MOV_IMM, 0, 0, 0, 1),
                insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            ];
            let verdict = run(&insns);
            assert_eq!(
                matches!(verdict, SpecVerdict::Accept),
                accept,
                "imm {imm}: {verdict:?}"
            );
        }
    }

    #[test]
    fn spec_max_var_off_range_boundary() {
        // range addends: the signed minimum bounds the arithmetic-time
        // check (kernel check_reg_sane_offset_scalar); the addend path
        // and scalar += pointer share the same check (#173)
        let max = BPF_MAX_VAR_OFF;
        let program: [BpfInsn; 0] = [];
        let maps = HashMap::new();
        let runner = spec_runner(&program, &maps);
        let cases = [
            (max - 2, max - 1, true),
            (max - 1, max, true),
            (0, max, true),
            (-(max - 1), -(max - 2), true),
            (max, max + 1, false),
            (max + 1, max + 2, false),
            (-max, -(max - 1), false),
            (-(max + 1), -max, false),
        ];
        for (lo, hi, accept) in cases {
            let addend = signed_range(lo, hi);
            let mut ptr_state = SpecState::initial();
            ptr_state.set_reg(
                6,
                SpecValue::PtrToStack {
                    lo: 0,
                    hi: 0,
                    frameno: 0,
                },
            );
            let result = runner.ptr_add(&mut ptr_state, 0, 6, addend);
            assert_eq!(
                result.is_ok(),
                accept,
                "ptr_add range {lo}..{hi}: {result:?}"
            );
            if accept {
                assert_eq!(
                    ptr_state.reg(6),
                    SpecValue::PtrToStack { lo, hi, frameno: 0 },
                    "ptr_add range {lo}..{hi}"
                );
            } else if let Err(SpecVerdict::Reject(f)) = result {
                assert!(
                    f.message.contains("out of bounds"),
                    "ptr_add range {lo}..{hi}: {}",
                    f.message
                );
            }

            let mut scalar_state = SpecState::initial();
            let result = runner.scalar_plus_pointer(
                &mut scalar_state,
                0,
                6,
                SpecValue::PtrToStack {
                    lo: 0,
                    hi: 0,
                    frameno: 0,
                },
                addend,
            );
            assert_eq!(
                result.is_ok(),
                accept,
                "scalar += pointer range {lo}..{hi}: {result:?}"
            );
            if accept {
                assert_eq!(
                    scalar_state.reg(6),
                    SpecValue::PtrToStack { lo, hi, frameno: 0 },
                    "scalar += pointer range {lo}..{hi}"
                );
            }
        }
        // an unbounded/unsplittable interval stays rejected
        let mut state = SpecState::initial();
        state.set_reg(
            6,
            SpecValue::PtrToStack {
                lo: 0,
                hi: 0,
                frameno: 0,
            },
        );
        let result = runner.ptr_add(&mut state, 0, 6, SpecValue::unknown_scalar());
        assert!(
            matches!(result, Err(SpecVerdict::Reject(ref f)) if f.message.contains("unbounded min")),
            "{result:?}"
        );
    }

    #[test]
    fn spec_max_var_off_result_offset_boundary() {
        // check_reg_sane_offset_ptr: the minimum resulting pointer
        // offset must stay inside ±BPF_MAX_VAR_OFF even when the addend
        // alone is sane (#173)
        let max = BPF_MAX_VAR_OFF;
        let program: [BpfInsn; 0] = [];
        let maps = HashMap::new();
        let runner = spec_runner(&program, &maps);
        for (lo, hi, accept) in [
            (max - 2, max - 1, true),
            (max - 1, max - 1, true),
            (-(max - 1), -(max - 1), false),
            (-(max - 1), -(max - 2), false),
        ] {
            let mut state = SpecState::initial();
            state.set_reg(
                6,
                SpecValue::PtrToStack {
                    lo: -8,
                    hi: -8,
                    frameno: 0,
                },
            );
            let result = runner.ptr_add(&mut state, 0, 6, signed_range(lo, hi));
            assert_eq!(result.is_ok(), accept, "range {lo}..{hi}: {result:?}");
            if accept {
                assert_eq!(
                    state.reg(6),
                    SpecValue::PtrToStack {
                        lo: lo - 8,
                        hi: hi - 8,
                        frameno: 0,
                    }
                );
            } else if let Err(SpecVerdict::Reject(f)) = result {
                assert!(
                    f.message.contains("pointer offset"),
                    "range {lo}..{hi}: {}",
                    f.message
                );
            }

            let mut map_state = SpecState::initial();
            map_state.set_reg(
                6,
                SpecValue::PtrToMapValue {
                    lo: -8,
                    hi: -8,
                    size: 64,
                },
            );
            let result = runner.ptr_add(&mut map_state, 0, 6, signed_range(lo, hi));
            assert_eq!(result.is_ok(), accept, "map range {lo}..{hi}: {result:?}");
            if !accept && let Err(SpecVerdict::Reject(f)) = result {
                assert!(f.message.contains("map_value pointer offset"));
            }
        }
        // scalar += pointer applies the same result-offset bound
        let mut state = SpecState::initial();
        let result = runner.scalar_plus_pointer(
            &mut state,
            0,
            6,
            SpecValue::PtrToStack {
                lo: -8,
                hi: -8,
                frameno: 0,
            },
            signed_range(-(max - 1), -(max - 1)),
        );
        assert!(
            matches!(result, Err(SpecVerdict::Reject(ref f)) if f.message.contains("pointer offset")),
            "{result:?}"
        );
    }

    #[test]
    fn spec_and_mini_agree_at_max_var_off_constant_boundary() {
        // focused consistency fixture: both oracles give the same
        // verdict for constants just below/at/above ±BPF_MAX_VAR_OFF
        let max = BPF_MAX_VAR_OFF as i32;
        for imm in [max - 1, -(max - 1), max, max + 1, -max, -(max + 1)] {
            let insns = [
                insn_bytes(opcode::MOV_REG, 6, 10, 0, 0),
                insn_bytes(opcode::ADD_IMM, 6, 0, 0, imm),
                insn_bytes(opcode::MOV_IMM, 0, 0, 0, 1),
                insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            ];
            let spec_accept = matches!(run(&insns), SpecVerdict::Accept);
            let bytes: Vec<u8> = insns.iter().flatten().copied().collect();
            let program = crate::insn::decode_program(&bytes).expect("decode");
            let mini_accept = crate::mini::verify_mini(&program, &[]).is_ok();
            assert_eq!(spec_accept, mini_accept, "imm {imm}");
        }
    }

    // ── regression: spec false rejects measured against the bpf-next
    // guest (7.2.0-rc6-gf79066c78402) during the 20260826-145450
    // parallel campaign triage. Each program below was REJECTed by the
    // spec while mini, concrete, and the REAL KERNEL all agreed ACCEPT.
    // The spec verdicts must be ACCEPT.

    /// S-1: `ptr -= scalar` is legal kernel-side (the addend is
    /// negated); the spec used to refuse every pointer subtraction.
    #[test]
    fn spec_ptr_sub_scalar_accepted() {
        let v = run(&[
            insn_bytes(opcode::MOV_IMM, 2, 0, 0, 10),
            insn_bytes(opcode::SUB_IMM, 1, 0, 0, 3), // r1 -= 3 (ctx)
            insn_bytes(opcode::MOV_REG, 0, 2, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ]);
        assert!(matches!(v, SpecVerdict::Accept), "S-1: {v:?}");
    }

    /// S-1b: subtraction from R10 itself is still refused (the kernel
    /// rejects "subtraction from stack pointer").
    #[test]
    fn spec_stack_pointer_sub_rejected() {
        let v = run(&[
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),
            insn_bytes(opcode::MOV_REG, 6, 10, 0, 0), // r6 = r10
            insn_bytes(opcode::SUB_IMM, 6, 0, 0, 4),  // r6 -= 4
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ]);
        assert!(
            matches!(v, SpecVerdict::Reject(_)),
            "S-1b: fp -= scalar must stay rejected: {v:?}"
        );
    }

    /// S-2: `scalar += pointer` is legal — the result is a pointer
    /// (kernel swaps the operands in adjust_ptr_min_max_vals).
    #[test]
    fn spec_scalar_plus_pointer_accepted() {
        let v = run(&[
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 1),
            insn_bytes(opcode::MOV_IMM, 3, 0, 0, -4),
            insn_bytes(opcode::ADD_REG, 3, 10, 0, 0), // r3 += r10
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ]);
        assert!(matches!(v, SpecVerdict::Accept), "S-2: {v:?}");
    }

    /// S-3: ALU32 wraps at 32 bits: (u32)(-1 + 1) == 0, so a branch on
    /// the zero-extended result must take the constant path (the
    /// kernel folds `jeq r0,0` after `w2 += 1`).
    #[test]
    fn spec_alu32_wraps_like_kernel() {
        let v = run(&[
            insn_bytes(opcode::MOV_IMM, 2, 0, 0, -1),
            insn_bytes(opcode::ADD32_IMM, 2, 0, 0, 1), // w2 += 1 → 0
            insn_bytes(opcode::MOV_REG, 0, 2, 0, 0),
            insn_bytes(opcode::JEQ_IMM, 0, 0, 1, 0), // taken → skip call
            insn_bytes(opcode::CALL, 0, 0, 0, 132),  // ringbuf_submit(r1=ctx) — invalid
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ]);
        assert!(matches!(v, SpecVerdict::Accept), "S-3: {v:?}");
    }

    /// S-4: constant × constant bitwise ops fold exactly; the dead
    /// branch of `jslt` after `r2 &= 10` must be pruned like the
    /// kernel's tnum algebra does.
    #[test]
    fn spec_const_bitwise_folds_exactly() {
        let v = run(&[
            insn_bytes(opcode::MOV_IMM, 2, 0, 0, 12),
            insn_bytes(opcode::AND_IMM, 2, 0, 0, 10), // r2 = 8
            insn_bytes(opcode::JSLT_IMM, 2, 0, 2, 4), // 8 < 4: never taken
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),  // fall: r0 = 0
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0), // dead taken path
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ]);
        assert!(matches!(v, SpecVerdict::Accept), "S-4: {v:?}");
    }

    /// S-5: `jlt r0, r0` compares a register with itself — the taken
    /// path is dead and the fall-through must not refine r1 away.
    #[test]
    fn spec_self_compare_refines_correctly() {
        let v = run(&[
            insn_bytes(opcode::CALL, 0, 0, 0, 7),
            insn_bytes(opcode::ADD_IMM, 0, 0, 0, 1_000_000_000),
            insn_bytes(opcode::JSLT, 0, 0, 1, 0), // r0 < r0: dead
            insn_bytes(opcode::MOV_IMM, 1, 0, 0, 0),
            insn_bytes(opcode::JEQ, 0, 1, 1, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ]);
        assert!(matches!(v, SpecVerdict::Accept), "S-5: {v:?}");
    }

    /// Spill bytes: a narrow load from a spilled slot reads the
    /// spilled value's bytes — storing r2 = 0x80 then `ldxb` must
    /// yield -128 (not 0), so the downstream signed branches take the
    /// kernel's path and the uninitialized r6 arithmetic stays dead.
    #[test]
    fn spec_spill_bytes_visible_to_narrow_loads() {
        let v = run(&[
            insn_bytes(opcode::MOV_IMM, 2, 0, 0, 128),
            insn_bytes(opcode::ST_STACK, 10, 2, -8, 0), // *(u64*)(r10-8) = r2
            insn_bytes(0x91, 0, 10, -8, 0),             // r0 = *(s8*)(r10-8)
            insn_bytes(opcode::MOV_REG, 2, 0, 0, 0),
            insn_bytes(opcode::MOV_IMM, 3, 0, 0, 255),
            insn_bytes(opcode::JSLT, 2, 3, 1, 0), // -128 < 255: taken
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            insn_bytes(opcode::MOV_IMM, 4, 0, 0, 0),
            insn_bytes(opcode::JSGE, 2, 4, 1, 0), // -128 >= 0: dead
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            insn_bytes(opcode::AND_IMM, 2, 0, 0, 8),
            insn_bytes(opcode::ADD_REG, 6, 2, 0, 0), // r6 += r2 (r6 uninit!)
            insn_bytes(opcode::LD_STACK, 0, 6, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ]);
        assert!(
            matches!(v, SpecVerdict::Accept),
            "spill bytes: dead r6 path must stay dead: {v:?}"
        );
    }

    /// The unsigned refinement never drops a feasible outcome and
    /// never emits an inverted interval.
    #[test]
    fn refine_unsigned_correctness() {
        // equality: taken = intersection, fall = exclusion split
        let (t, f) = unsigned_cmp_refine((0, 100), (42, 42), Cmp::Eq);
        assert_eq!(t, vec![(42, 42)]);
        assert_eq!(f, vec![(0, 41), (43, 100)]);
        // constant outside the interval: never taken
        let (t, _f) = unsigned_cmp_refine((0, 100), (200, 200), Cmp::Eq);
        assert!(t.is_empty());
        // Lt at the boundary: no inverted interval
        let (t, _f) = unsigned_cmp_refine((100, 100), (100, 100), Cmp::Lt);
        assert!(t.is_empty(), "100 < 100 is infeasible: {t:?}");
        let (t, _f) = unsigned_cmp_refine((5, 10), (10, 10), Cmp::Lt);
        assert_eq!(t, vec![(5, 9)]);
        // Lt with a src interval that starts at 0: the taken branch is
        // feasible (src is not the constant 0) — regression for #236
        let (t, _f) = unsigned_cmp_refine((0, 255), (0, 255), Cmp::Lt);
        assert_eq!(t, vec![(0, 254)]);
        // Lt against the constant 0 is the only infeasible case
        let (t, _f) = unsigned_cmp_refine((0, 255), (0, 0), Cmp::Lt);
        assert!(t.is_empty(), "dst < 0 is infeasible: {t:?}");
        // Gt
        let (t, _f) = unsigned_cmp_refine((0, 100), (10, 10), Cmp::Gt);
        assert_eq!(t, vec![(11, 100)]);
        // Ne against a covering range is infeasible
        let (t, _f) = unsigned_cmp_refine((5, 5), (0, 10), Cmp::Ne);
        assert!(t.is_empty());
        // Ne with src strictly below dst: the taken branch keeps the
        // whole dst range and must NOT be widened below d.0 (#241)
        let (t, f) = unsigned_cmp_refine((10, 10), (0, 7), Cmp::Ne);
        assert_eq!(t, vec![(10, 10)], "taken must stay inside dst: {t:?}");
        assert!(f.is_empty(), "10 == [0,7] is infeasible: {f:?}");
        // Ne with src strictly above dst: same, mirrored
        let (t, f) = unsigned_cmp_refine((0, 7), (10, 10), Cmp::Ne);
        assert_eq!(t, vec![(0, 7)], "taken must stay inside dst: {t:?}");
        assert!(f.is_empty(), "7 == 10 is infeasible: {f:?}");
        // Ne with src in the middle of dst: exclusion split, both
        // halves inside dst
        let (t, f) = unsigned_cmp_refine((0, 10), (5, 7), Cmp::Ne);
        assert_eq!(t, vec![(0, 4), (8, 10)]);
        assert_eq!(f, vec![(5, 7)]);
        // Ne with a partially overlapping src: only the non-overlapping
        // tail of dst survives
        let (t, _f) = unsigned_cmp_refine((0, 10), (8, 20), Cmp::Ne);
        assert_eq!(t, vec![(0, 7)]);
        // invariant: every Ne-taken interval is a subset of dst
        for d in [(0, 0), (0, 10), (10, 10), (5, 9)] {
            for src in [(0, 0), (0, 7), (5, 5), (5, 7), (8, 20), (10, 10), (11, 12)] {
                for (lo, hi) in unsigned_cmp_refine(d, src, Cmp::Ne).0 {
                    assert!(
                        lo <= hi,
                        "inverted interval {:?} for {:?} vs {:?}",
                        (lo, hi),
                        d,
                        src
                    );
                    assert!(
                        d.0 <= lo && hi <= d.1,
                        "Ne taken {:?} escapes dst {:?} (src {:?})",
                        (lo, hi),
                        d,
                        src
                    );
                }
            }
        }
    }

    /// The signed refinement compares in the i64 domain, including
    /// mixed-sign cases (jslt with a positive constant on a negative
    /// range is always taken).
    #[test]
    fn refine_signed_correctness() {
        let neg = (u64::MAX as i64).wrapping_sub(99) as u64; // -100
        let e = u64::MAX; // -1
        let minus50 = (u64::MAX as i64).wrapping_sub(49) as u64; // -50
        // [-100,-1] jslt -50: taken = [-100,-51], fall = [-50,-1]
        let (t, f) = signed_cmp_refine((neg, e), (minus50, minus50), Cmp::Lt);
        assert_eq!(t, vec![(neg, minus50 - 1)]);
        assert_eq!(f, vec![(minus50, e)]);
        // [-100,-1] jslt 100: always taken
        let (t, f) = signed_cmp_refine((neg, e), (100, 100), Cmp::Lt);
        assert_eq!(t, vec![(neg, e)]);
        assert!(f.is_empty());
        // a straddling range cannot refine (both outcomes stay open)
        let (t, f) = signed_cmp_refine((0, u64::MAX), (100, 100), Cmp::Lt);
        assert_eq!(t, vec![(0, u64::MAX)]);
        assert_eq!(f, vec![(0, u64::MAX)]);
        // boundary: -1 jsgt 0 is never taken
        let (t, _f) = signed_cmp_refine((e, e), (0, 0), Cmp::Gt);
        assert!(t.is_empty());
        // signed Ne with src below dst: the taken branch keeps the
        // whole dst range instead of widening below dlo (#241)
        let (t, f) = signed_cmp_refine((10, 10), (0, 7), Cmp::Ne);
        assert_eq!(t, vec![(10, 10)], "taken must stay inside dst: {t:?}");
        assert!(f.is_empty());
        // signed Ne with a negative src below a positive dst
        let (t, _f) = signed_cmp_refine((10, 10), (neg, e), Cmp::Ne);
        assert_eq!(t, vec![(10, 10)], "taken must stay inside dst: {t:?}");
        // invariant: signed Ne-taken intervals stay inside dst
        for d in [(0u64, 0u64), (0, 10), (10, 10), (5, 9), (e, e)] {
            for src in [
                (0u64, 0u64),
                (0, 7),
                (5, 5),
                (5, 7),
                (8, 20),
                (10, 10),
                (neg, e),
            ] {
                for (lo, hi) in signed_cmp_refine(d, src, Cmp::Ne).0 {
                    assert!(
                        lo <= hi,
                        "inverted interval {:?} for {:?} vs {:?}",
                        (lo, hi),
                        d,
                        src
                    );
                    assert!(
                        d.0 <= lo && hi <= d.1,
                        "signed Ne taken {:?} escapes dst {:?} (src {:?})",
                        (lo, hi),
                        d,
                        src
                    );
                }
            }
        }
    }

    /// Regression for #241: a jne with a constant dst that lies above
    /// the src range must not widen the dst range on the taken side,
    /// otherwise the later jlt r2, 10 keeps a phantom taken path to
    /// the uninitialized exit at pc 9 and the spec rejects a program
    /// the kernel accepts.
    #[test]
    fn spec_jne_taken_disjoint_src_does_not_widen_dst() {
        let insns = [
            insn_bytes(0x71, 6, 1, 0, 0), // r6 = *(u8 *)(r1 + 0) -> [0,255]
            insn_bytes(opcode::AND_IMM, 6, 0, 0, 7), // r6 &= 7 -> [0,7]
            insn_bytes(opcode::MOV_IMM, 2, 0, 0, 10), // r2 = 10
            insn_bytes(opcode::JNE, 2, 6, 2, 0), // jne r2, r6, +2 -> pc 6
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            insn_bytes(opcode::JLT_IMM, 2, 0, 2, 10), // jlt r2, 10, +2 -> pc 9
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0), // r0 uninitialized
        ];
        let v = run(&insns);
        assert!(
            matches!(v, SpecVerdict::Accept),
            "#241: kernel-accepted program must not be rejected: {v:?}"
        );
    }

    /// Regression for #241, in the shape that actually exposes the
    /// widening: scalar_with_tnum clamps lo/hi to the tnum, so a
    /// constant dst hides the bug. Here the dst range is [10,25] with
    /// an unknown tnum (/ 16 has no tnum rule), so the un-clamped Ne
    /// taken interval (8, 25) really does widen the range to [8,25]
    /// and the jlt r6, 10 at pc 8 keeps a phantom taken path to the
    /// uninitialized exit at pc 11.
    #[test]
    fn spec_jne_taken_widening_exposed_with_loose_tnum() {
        let insns = [
            insn_bytes(0x71, 6, 1, 0, 0), // r6 = *(u8 *)(r1 + 0) -> [0,255]
            insn_bytes(opcode::DIV_IMM, 6, 0, 0, 16), // r6 /= 16 -> [0,15]
            insn_bytes(opcode::ADD_IMM, 6, 0, 0, 10), // r6 += 10 -> [10,25]
            insn_bytes(0x71, 7, 1, 1, 0), // r7 = *(u8 *)(r1 + 1) -> [0,255]
            insn_bytes(opcode::AND_IMM, 7, 0, 0, 7), // r7 &= 7 -> [0,7]
            insn_bytes(opcode::JNE, 6, 7, 2, 0), // jne r6, r7, +2 -> pc 8 (always taken)
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            insn_bytes(opcode::JLT_IMM, 6, 0, 2, 10), // jlt r6, 10, +2 -> pc 11 (never taken)
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0), // r0 uninitialized
        ];
        let v = run(&insns);
        assert!(
            matches!(v, SpecVerdict::Accept),
            "#241: kernel-accepted program must not be rejected: {v:?}"
        );
    }

    /// A BPF-to-BPF call returns the callee's R0 to the caller
    /// (regression for the review finding: the R0 was dropped).
    #[test]
    fn spec_subprog_returns_r0() {
        // r1 = 5; call sub @2; r0 = r0; exit; r0 = r1; r0 += 1; exit
        let insns = [
            insn_bytes(0xb7, 1, 0, 0, 5),
            insn_bytes(0x85, 0, 1, 0, 2), // BPF_PSEUDO_CALL (src_reg=1)
            insn_bytes(0xbf, 0, 0, 0, 0),
            insn_bytes(0x95, 0, 0, 0, 0),
            insn_bytes(0xbf, 0, 1, 0, 0),
            insn_bytes(0x07, 0, 0, 0, 1),
            insn_bytes(0x95, 0, 0, 0, 0),
        ];
        assert_eq!(run(&insns), SpecVerdict::Accept);
        // the callee's R0 is really 6: without the return-value
        // transfer, r0 = r0 at pc2 would reject on uninitialized r0
    }

    #[test]
    fn subprog_return_value_reaches_the_callsite() {
        let insns = [
            insn_bytes(0xb7, 1, 0, 0, 5),
            insn_bytes(0x85, 0, 1, 0, 5), // call subprogram at pc 7
            insn_bytes(0x15, 0, 0, 2, 6), // returned 6 takes the unsafe path
            insn_bytes(0xb7, 0, 0, 0, 0),
            insn_bytes(0x95, 0, 0, 0, 0),
            insn_bytes(0xbf, 0, 3, 0, 0), // uninitialized source
            insn_bytes(0x95, 0, 0, 0, 0),
            insn_bytes(0xbf, 0, 1, 0, 0),
            insn_bytes(0x07, 0, 0, 0, 1),
            insn_bytes(0x95, 0, 0, 0, 0),
        ];

        assert!(matches!(run(&insns), SpecVerdict::Reject(_)));
    }

    #[test]
    fn narrow_stack_write_invalidates_stale_scalar_spill() {
        let insns = [
            insn_bytes(0xb7, 1, 0, 0, 0),
            insn_bytes(0x7b, 10, 1, -8, 0), // full-width spill of zero
            insn_bytes(0xb7, 2, 0, 0, 1),
            insn_bytes(0x63, 10, 2, -8, 0), // overwrite low 32 bits with 1
            insn_bytes(0x79, 0, 10, -8, 0), // load the updated 64-bit value
            insn_bytes(0x15, 0, 0, 2, 1),   // value 1 takes the unsafe path
            insn_bytes(0xb7, 0, 0, 0, 0),
            insn_bytes(0x95, 0, 0, 0, 0),
            insn_bytes(0xbf, 0, 3, 0, 0), // uninitialized source
            insn_bytes(0x95, 0, 0, 0, 0),
        ];

        assert!(matches!(run(&insns), SpecVerdict::Reject(_)));
    }

    #[test]
    fn spec_accepts_minimal_exit() {
        let insns = [insn_bytes(0xb7, 0, 0, 0, 42), insn_bytes(0x95, 0, 0, 0, 0)];
        assert_eq!(run(&insns), SpecVerdict::Accept);
    }

    #[test]
    fn spec_rejects_uninit_read() {
        // r0 = r2 (uninit); exit
        let insns = [insn_bytes(0xbf, 0, 2, 0, 0), insn_bytes(0x95, 0, 0, 0, 0)];
        assert!(matches!(run(&insns), SpecVerdict::Reject(_)));
    }

    #[test]
    fn spec_rejects_uninit_stack_read() {
        // r0 = *(u64 *)(r10 - 8); exit
        let insns = [insn_bytes(0x79, 0, 10, -8, 0), insn_bytes(0x95, 0, 0, 0, 0)];
        assert!(matches!(run(&insns), SpecVerdict::Reject(_)));
    }

    #[test]
    fn spec_accepts_stack_roundtrip() {
        // r2 = 10; [r10-8] = r2; r0 = [r10-8]; exit
        let insns = [
            insn_bytes(0xb7, 2, 0, 0, 10),
            insn_bytes(0x7b, 10, 2, -8, 0),
            insn_bytes(0x79, 0, 10, -8, 0),
            insn_bytes(0x95, 0, 0, 0, 0),
        ];
        assert_eq!(run(&insns), SpecVerdict::Accept);
    }

    /// Regression for #236: the spec dropped the feasible taken branch
    /// of an unsigned jlt when the src interval starts at 0, so a
    /// 6-instruction socket filter whose taken path exits with an
    /// uninitialized r0 was accepted.
    #[test]
    fn spec_jlt_with_byte_src_range_starting_at_zero() {
        // 0: r6 = *(u8 *)(r1 + 0)   ; r6 in [0,255]
        // 1: r7 = *(u8 *)(r1 + 1)   ; r7 in [0,255]
        // 2: if r6 < r7 goto +2     ; taken path jumps to pc 5
        // 3: r0 = 0
        // 4: exit                   ; fall-through: safe
        // 5: exit                   ; taken path: r0 uninitialized
        let insns = [
            insn_bytes(0x71, 6, 1, 0, 0),
            insn_bytes(0x71, 7, 1, 1, 0),
            insn_bytes(0xad, 6, 7, 2, 0),
            insn_bytes(0xb7, 0, 0, 0, 0),
            insn_bytes(0x95, 0, 0, 0, 0),
            insn_bytes(0x95, 0, 0, 0, 0),
        ];
        assert!(
            reject_contains(&insns, "R0 is uninitialized at exit"),
            "taken branch must be explored: {:?}",
            run(&insns)
        );
        // sanity: the same program with the taken path made safe is
        // accepted (the refinement still prunes the infeasible case)
        let safe = [
            insn_bytes(0x71, 6, 1, 0, 0),
            insn_bytes(0x71, 7, 1, 1, 0),
            insn_bytes(0xad, 6, 7, 2, 0),
            insn_bytes(0xb7, 0, 0, 0, 0),
            insn_bytes(0x95, 0, 0, 0, 0),
            insn_bytes(0xb7, 0, 0, 0, 0),
            insn_bytes(0x95, 0, 0, 0, 0),
        ];
        assert_eq!(run(&safe), SpecVerdict::Accept);
    }

    #[test]
    fn spec_branch_prunes_infeasible() {
        // r1 = 5; r2 = 7; jne r1, r2, +2; r0 = 0; exit; r0 = 1; exit
        let insns = [
            insn_bytes(0xb7, 1, 0, 0, 5),
            insn_bytes(0xb7, 2, 0, 0, 7),
            insn_bytes(0x5d, 1, 2, 2, 0),
            insn_bytes(0xb7, 0, 0, 0, 0),
            insn_bytes(0x95, 0, 0, 0, 0),
            insn_bytes(0xb7, 0, 0, 0, 1),
            insn_bytes(0x95, 0, 0, 0, 0),
        ];
        assert_eq!(run(&insns), SpecVerdict::Accept);
    }

    #[test]
    fn spec_rejects_stack_ptr_arith() {
        // r10 += 8; exit — R0 never set
        let insns = [insn_bytes(0x07, 10, 0, 0, 8), insn_bytes(0x95, 0, 0, 0, 0)];
        assert!(matches!(run(&insns), SpecVerdict::Reject(_)));
    }

    #[test]
    fn spec_bounded_loop_accepts() {
        // r0=0; r2=100; r1=0; r1+=1; jlt r1,r2,-2; exit
        let insns = [
            insn_bytes(0xb7, 0, 0, 0, 0),
            insn_bytes(0xb7, 2, 0, 0, 100),
            insn_bytes(0xb7, 1, 0, 0, 0),
            insn_bytes(0x07, 1, 0, 0, 1),
            insn_bytes(0xad, 1, 2, -2, 0),
            insn_bytes(0x95, 0, 0, 0, 0),
        ];
        assert_eq!(run(&insns), SpecVerdict::Accept);
    }

    #[test]
    fn spec_non_converging_loop_rejects() {
        // r0=0; r1=0; r1+=1; jeq r1,r1,-2; exit
        let insns = [
            insn_bytes(0xb7, 0, 0, 0, 0),
            insn_bytes(0xb7, 1, 0, 0, 0),
            insn_bytes(0x07, 1, 0, 0, 1),
            insn_bytes(0x1d, 1, 1, -2, 0),
            insn_bytes(0x95, 0, 0, 0, 0),
        ];
        assert!(matches!(run(&insns), SpecVerdict::Reject(_)));
    }

    #[test]
    fn spec_rejects_invalid_shift() {
        // r2 = 1; r2 <<= 64; exit
        let insns = [
            insn_bytes(0xb7, 2, 0, 0, 1),
            insn_bytes(0x67, 2, 0, 0, 64),
            insn_bytes(0x95, 0, 0, 0, 0),
        ];
        assert!(matches!(run(&insns), SpecVerdict::Reject(_)));
    }

    #[test]
    fn spec_misaligned_8b_stack_write_rejects() {
        // r2 = 1; [r10-4] = r2 (8B store at -4) → misaligned
        let insns = [
            insn_bytes(0xb7, 2, 0, 0, 1),
            insn_bytes(0x7b, 10, 2, -4, 0),
            insn_bytes(0x95, 0, 0, 0, 0),
        ];
        assert!(matches!(run(&insns), SpecVerdict::Reject(_)));
    }

    #[test]
    fn spec_rejects_exit_with_uninit_r0() {
        let insns = [insn_bytes(0x95, 0, 0, 0, 0)];
        assert!(reject_contains(&insns, "R0 is uninitialized"));
    }

    #[test]
    fn spec_narrow_read_of_uninit_rejects() {
        // r0 = (u32)[r10-8]; exit (narrow_read_uninit)
        let insns = [insn_bytes(0x61, 0, 10, -8, 0), insn_bytes(0x95, 0, 0, 0, 0)];
        assert!(matches!(run(&insns), SpecVerdict::Reject(_)));
    }

    #[test]
    fn spec_st_imm_zero_accepts() {
        // [r10-8] = 0; r0 = [r10-8]; exit
        let insns = [
            insn_bytes(0x7a, 10, 0, -8, 0),
            insn_bytes(0x79, 0, 10, -8, 0),
            insn_bytes(0x95, 0, 0, 0, 0),
        ];
        assert_eq!(run(&insns), SpecVerdict::Accept);
    }

    #[test]
    fn spec_alu32_zero_extend() {
        // r2 = -2147483648; w2 += 0; r2 += 1; r0 = r2; exit
        let insns = [
            insn_bytes(0xb7, 2, 0, 0, -2147483648i32),
            insn_bytes(0x04, 2, 0, 0, 0),
            insn_bytes(0x07, 2, 0, 0, 1),
            insn_bytes(0xbf, 0, 2, 0, 0),
            insn_bytes(0x95, 0, 0, 0, 0),
        ];
        assert_eq!(run(&insns), SpecVerdict::Accept);
    }

    /// The safety spec must accept the whole accept corpus and reject
    /// the whole reject corpus (issue #112's done condition). The
    /// per-fixture verdicts are printed for the documented verdict
    /// report (docs/spec-verdict-report.md).
    #[test]
    fn spec_corpus_accept_all() {
        let dir = std::path::Path::new("tests/programs/accept");
        let mut count = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if !path.is_file() || path.extension().is_some() {
                continue;
            }
            let mut env = crate::env::BpfVerifierEnv::new();
            env.setup_prog(path.to_str().unwrap().to_string()).unwrap();
            let program = env.program_insns().to_vec();
            let verdict = verify_spec(&program, &env.maps);
            assert!(
                matches!(verdict, SpecVerdict::Accept),
                "spec rejected accept program {:?}: {verdict:?}",
                path
            );
            count += 1;
        }
        assert_eq!(
            count, 56,
            "expected the full accept corpus (64 files minus 8 .maps sidecars)"
        );
    }

    #[test]
    fn spec_corpus_reject_all() {
        let dir = std::path::Path::new("tests/programs/reject");
        let mut count = 0;
        let mut accepted: Vec<String> = Vec::new();
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if !path.is_file() || path.extension().is_some() {
                continue;
            }
            let mut env = crate::env::BpfVerifierEnv::new();
            env.setup_prog(path.to_str().unwrap().to_string()).unwrap();
            let program = env.program_insns().to_vec();
            let verdict = verify_spec(&program, &env.maps);
            if !matches!(verdict, SpecVerdict::Reject(_)) {
                accepted.push(format!(
                    "{} → {:?}",
                    path.file_stem().unwrap().to_str().unwrap(),
                    verdict
                ));
            }
            assert!(
                matches!(verdict, SpecVerdict::Reject(_)),
                "spec accepted reject program {:?}: {verdict:?}",
                path
            );
            count += 1;
        }
        assert_eq!(
            count, 51,
            "expected the full reject corpus (58 files minus 7 .maps sidecars); accepted: {accepted:#?}"
        );
    }

    fn run_with_cpus(insns: &[[u8; 8]], nr_cpu_ids: u32) -> SpecVerdict {
        let bytes: Vec<u8> = insns.iter().flatten().copied().collect();
        let program = crate::insn::decode_program(&bytes).expect("decode");
        verify_spec_with_cpus(
            &program,
            &HashMap::new(),
            crate::prog_type::ProgType::SocketFilter,
            nr_cpu_ids,
        )
    }

    #[test]
    fn spec_smp_processor_id_bounds_and_branch_pruning() {
        // 0: call 8; 1: if r0 == 0 goto +1; 2: r0 = *(u64 *)(r0 + 0);
        // 3: exit. The helper return is [0, nr_cpu_ids - 1] (#203): on
        // one CPU r0 == 0 is statically taken, so the scalar
        // dereference at pc 2 is pruned (Accept); on four CPUs the
        // non-zero branch survives and the dereference is rejected.
        let insns = [
            insn_bytes(0x85, 0, 0, 0, 8),
            insn_bytes(0x15, 0, 0, 1, 0),
            insn_bytes(0x79, 0, 0, 0, 0),
            insn_bytes(0x95, 0, 0, 0, 0),
        ];
        assert_eq!(run_with_cpus(&insns, 1), SpecVerdict::Accept);
        assert!(matches!(run_with_cpus(&insns, 4), SpecVerdict::Reject(_)));
    }

    #[test]
    fn spec_helper_unknown_is_inconclusive() {
        // call 999; exit — an unmodeled helper is a non-finding
        let insns = [insn_bytes(0x85, 0, 0, 0, 999), insn_bytes(0x95, 0, 0, 0, 0)];
        assert_eq!(run(&insns), SpecVerdict::Inconclusive);
    }

    // ── unwind_goto / unwind_exit (#169) ─────────────────────────────────────

    #[test]
    fn spec_accepts_unwind_call_goto_exit() {
        // 0: call sub @6; 1: unwind_goto @4; 2: r0=7; 3: exit;
        // 4: r0=42; 5: exit; 6: r0=5; 7: unwind_exit
        let insns = [
            insn_bytes(0x85, 0, 1, 0, 5),
            insn_bytes(0xe5, 0, 1, 2, 0),
            insn_bytes(0xb7, 0, 0, 0, 7),
            insn_bytes(0x95, 0, 0, 0, 0),
            insn_bytes(0xb7, 0, 0, 0, 42),
            insn_bytes(0x95, 0, 0, 0, 0),
            insn_bytes(0xb7, 0, 0, 0, 5),
            insn_bytes(0x95, 0, 1, 0, 0),
        ];
        assert_eq!(run(&insns), SpecVerdict::Accept);
    }

    #[test]
    fn spec_accepts_unwind_goto_fallthrough() {
        // the callee uses ordinary exit: unwind_goto falls through
        let insns = [
            insn_bytes(0x85, 0, 1, 0, 5),
            insn_bytes(0xe5, 0, 1, 2, 0),
            insn_bytes(0xb7, 0, 0, 0, 7),
            insn_bytes(0x95, 0, 0, 0, 0),
            insn_bytes(0xb7, 0, 0, 0, 42),
            insn_bytes(0x95, 0, 0, 0, 0),
            insn_bytes(0xb7, 0, 0, 0, 5),
            insn_bytes(0x95, 0, 0, 0, 0),
        ];
        assert_eq!(run(&insns), SpecVerdict::Accept);
    }

    #[test]
    fn spec_accepts_unwind_exit_in_main() {
        let insns = [insn_bytes(0xb7, 0, 0, 0, 3), insn_bytes(0x95, 0, 1, 0, 0)];
        assert_eq!(run(&insns), SpecVerdict::Accept);
    }

    #[test]
    fn spec_accepts_unwind_propagation_without_goto() {
        let insns = [
            insn_bytes(0x85, 0, 1, 0, 1),
            insn_bytes(0x95, 0, 0, 0, 0),
            insn_bytes(0xb7, 0, 0, 0, 5),
            insn_bytes(0x95, 0, 1, 0, 0),
        ];
        assert_eq!(run(&insns), SpecVerdict::Accept);
    }

    #[test]
    fn spec_rejects_unwind_goto_placement() {
        let insns = [
            insn_bytes(0xb7, 0, 0, 0, 0),
            insn_bytes(0xe5, 0, 1, 0, 0),
            insn_bytes(0x95, 0, 0, 0, 0),
        ];
        assert!(reject_contains(&insns, "unwind_goto at insn 1"));
        let insns = [
            insn_bytes(0x05, 0, 0, 1, 0), // 0: jmp -> 2 (unwind_goto)
            insn_bytes(0x85, 0, 1, 0, 1), // 1: call sub @3
            insn_bytes(0xe5, 0, 1, 0, 0),
            insn_bytes(0x95, 0, 0, 0, 0),
            insn_bytes(0x95, 0, 1, 0, 0),
        ];
        assert!(reject_contains(&insns, "jump to unwind_goto at insn 2"));
    }

    #[test]
    fn spec_jset_constant_false_skips_dead_path() {
        // r0=0; r1=0; jset r1, 1 -> dead path reads uninit stack; fallthrough exits.
        // The constant-false JSET must be decided without exploring the dead path (#172).
        let v = run(&[
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),
            insn_bytes(opcode::MOV_IMM, 1, 0, 0, 0),
            insn_bytes(opcode::JSET_IMM, 1, 0, 1, 1),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            insn_bytes(opcode::LD_STACK, 0, 10, -8, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ]);
        assert!(matches!(v, SpecVerdict::Accept), "jset dead path: {v:?}");
    }

    #[test]
    fn spec_pointer_difference_accepted() {
        // r2 = r1; r1 -= r2; r0 = 1; exit — same-base pointer difference (#172)
        let v = run(&[
            insn_bytes(opcode::MOV_REG, 2, 1, 0, 0),
            insn_bytes(opcode::SUB_REG, 1, 2, 0, 0),
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 1),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ]);
        assert!(matches!(v, SpecVerdict::Accept), "ptr diff: {v:?}");
    }

    // ── BPF_PSEUDO_FUNC / BPF_JMP32 JSET (#189) ──────────────────────────────

    #[test]
    fn spec_pseudo_func_mov_spill_fill_accepts() {
        // 0: r2 = func_ref +8 (target 9); 1: second slot;
        // 2: r3 = r2; 3: [r10-8] = r3; 4: r4 = [r10-8]; 5: r0 = 0;
        // 6: if r4 == r2 goto +1; 7: exit; 8: exit;
        // 9: r0 = 1; 10: exit
        let v = run(&[
            insn_bytes(opcode::LD_IMM64, 2, opcode::PSEUDO_FUNC, 0, 8),
            insn_bytes(0x00, 0, 0, 0, 0),
            insn_bytes(opcode::MOV_REG, 3, 2, 0, 0),
            insn_bytes(0x7b, 10, 3, -8, 0),
            insn_bytes(0x79, 4, 10, -8, 0),
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),
            insn_bytes(opcode::JEQ, 4, 2, 1, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 1),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ]);
        assert!(matches!(v, SpecVerdict::Accept), "pseudo func: {v:?}");
    }

    #[test]
    fn spec_pseudo_func_in_r0_rejected() {
        let insns = [
            insn_bytes(opcode::LD_IMM64, 0, opcode::PSEUDO_FUNC, 0, 2),
            insn_bytes(0x00, 0, 0, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 1),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];
        assert!(reject_contains(&insns, "R0 is not a scalar value at exit"));
    }

    #[test]
    fn spec_pseudo_func_callback_to_main_rejected() {
        // kernel check_ld_imm: "callback function cannot be the main
        // program" (pseudo_func__000)
        let insns = [
            insn_bytes(opcode::LD_IMM64, 2, opcode::PSEUDO_FUNC, 0, -1),
            insn_bytes(0x00, 0, 0, 0, 0),
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];
        assert!(reject_contains(
            &insns,
            "callback function cannot be the main program"
        ));
    }

    #[test]
    fn spec_jmp32_jset_uses_the_low_32_bits() {
        // r7 = r8 = 0x8000_0000_0000_0000: the 64-bit JSET is taken to
        // the JMP32 JSET, which tests the low 32 bits (zero) and falls
        // through to r0 = 2
        let v = run(&[
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),
            insn_bytes(opcode::LD_IMM64, 7, 0, 0, 0),
            insn_bytes(0x00, 0, 0, 0, i32::MIN),
            insn_bytes(opcode::LD_IMM64, 8, 0, 0, 0),
            insn_bytes(0x00, 0, 0, 0, i32::MIN),
            insn_bytes(opcode::JSET, 7, 8, 1, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            insn_bytes(opcode::JMP32_JSET, 7, 8, 1, 0),
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 2),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ]);
        assert!(matches!(v, SpecVerdict::Accept), "jmp32 jset: {v:?}");
    }

    /// #233: a constant NULL pointer is accepted for the
    /// `ARG_MEM_SIZE_OR_ZERO` memory arguments when the paired size argument
    /// is the constant 0; a non-zero size keeps rejecting it.
    #[test]
    fn spec_null_buffer_with_zero_size_is_accepted() {
        let program: [BpfInsn; 0] = [];
        let maps = HashMap::new();
        let mut runner = spec_runner(&program, &maps);

        // dynptr_from_mem(NULL, 0, 0, fp-16)
        let mut state = SpecState::initial();
        state.set_reg(1, SpecValue::const_scalar(0));
        state.set_reg(2, SpecValue::const_scalar(0));
        state.set_reg(3, SpecValue::const_scalar(0));
        state.set_reg(
            4,
            SpecValue::PtrToStack {
                lo: -16,
                hi: -16,
                frameno: 0,
            },
        );
        runner.helper_call(&mut state, 0, 197).unwrap();

        // dynptr_read(NULL, 0, src = fp-16, 0, 0)
        state.set_reg(1, SpecValue::const_scalar(0));
        state.set_reg(2, SpecValue::const_scalar(0));
        state.set_reg(
            3,
            SpecValue::PtrToStack {
                lo: -16,
                hi: -16,
                frameno: 0,
            },
        );
        state.set_reg(4, SpecValue::const_scalar(0));
        state.set_reg(5, SpecValue::const_scalar(0));
        runner.helper_call(&mut state, 0, 201).unwrap();

        // dynptr_write(dst = fp-16, 0, NULL, 0, 0)
        state.set_reg(
            1,
            SpecValue::PtrToStack {
                lo: -16,
                hi: -16,
                frameno: 0,
            },
        );
        state.set_reg(2, SpecValue::const_scalar(0));
        state.set_reg(3, SpecValue::const_scalar(0));
        state.set_reg(4, SpecValue::const_scalar(0));
        state.set_reg(5, SpecValue::const_scalar(0));
        runner.helper_call(&mut state, 0, 202).unwrap();

        // NULL with a non-zero size still rejects
        let mut state = SpecState::initial();
        state.set_reg(1, SpecValue::const_scalar(0));
        state.set_reg(2, SpecValue::const_scalar(8));
        state.set_reg(3, SpecValue::const_scalar(0));
        state.set_reg(
            4,
            SpecValue::PtrToStack {
                lo: -16,
                hi: -16,
                frameno: 0,
            },
        );
        let err = runner.helper_call(&mut state, 0, 197).unwrap_err();
        assert!(
            matches!(err, SpecVerdict::Reject(ref f) if f.message.contains("type mismatch")),
            "{err:?}"
        );
    }

    #[test]
    fn spec_dynptr_from_mem_slot_is_8_byte_aligned() {
        // #216: the kernel stack_slot_obj_get_spi accepts an 8-byte
        // aligned slot (fp-40) and rejects a slot that is not 8-byte
        // aligned (fp-36).
        let program: [BpfInsn; 0] = [];
        let maps = HashMap::new();
        let mut runner = spec_runner(&program, &maps);
        let mut state = SpecState::initial();
        state.set_reg(
            1,
            SpecValue::PtrToMapValue {
                lo: 0,
                hi: 0,
                size: 8,
            },
        );
        state.set_reg(2, SpecValue::const_scalar(8));
        state.set_reg(3, SpecValue::const_scalar(0));
        state.set_reg(
            4,
            SpecValue::PtrToStack {
                lo: -40,
                hi: -40,
                frameno: 0,
            },
        );
        runner.helper_call(&mut state, 0, 197).unwrap();
        // slots 59 (bytes 472..480) and 60 (480..488) hold the dynptr
        assert!(state.cur.stack.dynptr[59]);
        assert!(state.cur.stack.dynptr[60]);
        assert!(state.cur.stack.init[472..488].iter().all(|i| *i));

        // a 16-aligned slot is still accepted
        let mut state = SpecState::initial();
        state.set_reg(
            1,
            SpecValue::PtrToMapValue {
                lo: 0,
                hi: 0,
                size: 8,
            },
        );
        state.set_reg(2, SpecValue::const_scalar(8));
        state.set_reg(3, SpecValue::const_scalar(0));
        state.set_reg(
            4,
            SpecValue::PtrToStack {
                lo: -32,
                hi: -32,
                frameno: 0,
            },
        );
        runner.helper_call(&mut state, 0, 197).unwrap();
        assert!(state.cur.stack.dynptr[60]);
        assert!(state.cur.stack.dynptr[61]);

        // fp-36 is not 8-byte aligned: rejected
        let mut state = SpecState::initial();
        state.set_reg(
            1,
            SpecValue::PtrToMapValue {
                lo: 0,
                hi: 0,
                size: 8,
            },
        );
        state.set_reg(2, SpecValue::const_scalar(8));
        state.set_reg(3, SpecValue::const_scalar(0));
        state.set_reg(
            4,
            SpecValue::PtrToStack {
                lo: -36,
                hi: -36,
                frameno: 0,
            },
        );
        let err = runner.helper_call(&mut state, 0, 197).unwrap_err();
        assert!(
            matches!(err, SpecVerdict::Reject(ref f) if f.message.contains("type mismatch")),
            "{err:?}"
        );
    }

    #[test]
    fn spec_ctx_store_writable_and_readonly() {
        use crate::prog_type::ProgType;
        // socket_filter: cb[0] (offset 48) is writable
        let accept = [
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),
            insn_bytes(0x63, 1, 0, 48, 0), // *(u32 *)(r1 + 48) = r0
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];
        assert!(matches!(run(&accept), SpecVerdict::Accept));
        // mark (offset 8) is read-only for socket_filter
        let reject = [
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),
            insn_bytes(0x63, 1, 0, 8, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];
        assert!(reject_contains(
            &reject,
            "invalid bpf_context access off=8 size=4"
        ));
        // unaligned cb store: check_ptr_alignment wording
        let misaligned = [
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),
            insn_bytes(0x6b, 1, 0, 49, 0), // *(u16 *)(r1 + 49) = r0
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];
        assert!(reject_contains(
            &misaligned,
            "misaligned context access off=49 size=2"
        ));
        // uninitialized source register
        let uninit = [
            insn_bytes(0x63, 1, 2, 48, 0), // src r2 uninitialized
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];
        assert!(reject_contains(&uninit, "uninitialized"));
        // sched_cls: mark write accepted
        let sched_bytes = prog_bytes(&[
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),
            insn_bytes(0x63, 1, 0, 8, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ]);
        let program = crate::insn::decode_program(&sched_bytes).unwrap();
        assert!(matches!(
            verify_spec_with(&program, &HashMap::new(), ProgType::SchedCls),
            SpecVerdict::Accept
        ));
        // xdp and tracepoint reject every store
        for prog_type in [ProgType::Xdp, ProgType::TracePoint] {
            let program = crate::insn::decode_program(&sched_bytes).unwrap();
            assert!(matches!(
                verify_spec_with(&program, &HashMap::new(), prog_type),
                SpecVerdict::Reject(_)
            ));
        }
    }

    /// Issue #228: `fp_in_r0` — `r1 = 0; call sub (+2); r0 = 0; exit;
    /// sub: r0 = r10; exit`. The kernel ACCEPTs it: hide_returned_stack_ptrs
    /// hides the returned stack pointer from the caller.
    #[test]
    fn spec_hides_a_returned_stack_pointer_from_the_caller() {
        let insns = [
            insn_bytes(opcode::MOV_IMM, 1, 0, 0, 0),
            insn_bytes(opcode::CALL, 0, 1, 0, 2),
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            insn_bytes(opcode::MOV_REG, 0, 10, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];
        assert!(
            matches!(run(&insns), SpecVerdict::Accept),
            "{:?}",
            run(&insns)
        );
    }

    /// Issue #228: `fp_in_r0_bad` — the caller reads R0 after the call.
    /// Kernel: REJECT "the caller cannot read the stack pointer in R0" /
    /// "R0 !read_ok".
    #[test]
    fn spec_caller_reading_the_returned_stack_pointer_is_rejected() {
        let insns = [
            insn_bytes(opcode::MOV_IMM, 1, 0, 0, 0),
            insn_bytes(opcode::CALL, 0, 1, 0, 3),
            insn_bytes(opcode::MOV_REG, 0, 0, 0, 0),
            insn_bytes(opcode::MOV_IMM, 0, 0, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
            insn_bytes(opcode::MOV_REG, 0, 10, 0, 0),
            insn_bytes(opcode::EXIT, 0, 0, 0, 0),
        ];
        assert!(
            reject_contains(&insns, "r0 is uninitialized"),
            "{:?}",
            run(&insns)
        );
    }
}
