// ── Concrete execution state model (v0.5 Concrete, #49) ─────────────────────

//! Concrete counterpart of the abstract [`VerifierState`]: the same program
//! executed with real values, so the abstract state can be checked to
//! always cover the concrete results (Phase 2).
//!
//! The containment test mirrors [`crate::mini::reg_subsumes`] (abstract ⊇
//! abstract) with the direction reversed: does the abstract state contain
//! this actual value? Since #50 the concrete side is type-aware — a scalar
//! holding the same bits as a stack address is not a stack pointer.

use std::collections::HashMap;

use crate::env::MapInfo;
use crate::exec::{
    AluOp, AluWidth, CondOp, alu_const32, alu_const64, branch_target, call_branch_target,
};
use crate::helper::{
    ArgType, HelperPrototype, HelperReturn, helper_prototype, mem_size_or_zero_args,
};
use crate::insn::{BpfInsn, disassemble};
use crate::liveness::{Liveness, analyze};
use crate::state::{
    ALIGN_UNKNOWN, NUM_REGS, RegState, STACK_SIZE, STACK_SLOTS, ScalarBounds, StackByte,
    VerifierState,
};
use crate::tnum::Tnum;

/// Fixed virtual address of the stack frame base (R10), arbitrary but
/// disjoint from every other address class. The 512-byte frame spans
/// `STACK_BASE - 512 .. STACK_BASE`.
pub(crate) const STACK_BASE: u64 = 0x1000;

/// Fixed virtual address of the program context (R1 at entry).
pub(crate) const CTX_BASE: u64 = 0x2000;

/// Concrete map memory (#89): bytes are keyed by map identity, array
/// element, and byte offset. Keeping identity separate from offset avoids
/// address-window collisions between large maps. Byte granularity lets
/// narrow accesses at natural offsets (B/H/W/DW) work like the kernel.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct MapMem {
    pub(crate) cells: HashMap<(u32, u64, i64), u8>,
}

impl MapMem {
    /// Read `size` bytes (≤ 8) little-endian starting at `addr`,
    /// zero-extending unwritten bytes.
    fn read(&self, addr: (u32, u64, i64), size: usize) -> u64 {
        let mut value = 0u64;
        for i in 0..size {
            let byte = self
                .cells
                .get(&(addr.0, addr.1, addr.2 + i as i64))
                .copied()
                .unwrap_or(0);
            value |= (byte as u64) << (8 * i);
        }
        value
    }

    /// Write the low `size` bytes (≤ 8) of `value` little-endian
    /// starting at `addr`.
    fn write(&mut self, addr: (u32, u64, i64), size: usize, value: u64) {
        for i in 0..size {
            self.cells.insert(
                (addr.0, addr.1, addr.2 + i as i64),
                (value >> (8 * i)) as u8,
            );
        }
    }
}

/// A concrete register value, with the pointer-ness the abstract side
/// tracks as a type. The kind is preserved by register moves and stack
/// spill/fill, so pointer arithmetic is rejected like the abstract
/// rejects it (#20).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ConcreteValue {
    Scalar(u64),
    /// Pointer into the stack frame: `addr = STACK_BASE + offset`, the
    /// concrete counterpart of `RegState::PtrToStack`. `frameno` is the
    /// absolute depth of the owning frame (the concrete counterpart of
    /// `PtrToStack::frameno`, #100): a subprogram that receives the
    /// caller's stack pointer keeps the caller's depth, so accesses
    /// through it hit the caller frame's stack.
    StackPtr {
        addr: u64,
        frameno: u8,
    },
    /// The context pointer, the concrete counterpart of `RegState::PtrToCtx`.
    CtxPtr(u64),
    /// A map object or one of its values (#89). `index: None` denotes
    /// the map object passed to helpers; `Some(index)` denotes a value
    /// pointer. The identity, element, and intra-value offset stay
    /// separate so maps cannot overlap in the concrete model.
    /// NULL is `Scalar(0)` — matching the abstract null refinement.
    MapPtr {
        fd: u32,
        index: Option<u64>,
        offset: i64,
    },
    /// A referenced memory buffer (#101): the concrete counterpart of
    /// `PtrToMem` / `PtrToMemOrNull`. NULL is `Scalar(0)`.
    MemPtr(u64),
    /// A static subprogram address (kernel PTR_TO_FUNC): the concrete
    /// counterpart of `PtrToFunc`, carrying the referenced subprogram
    /// entry pc. Never executed: the callback body is only reachable
    /// through a helper's callback contract, which is not modelled.
    FuncPtr {
        subprog_pc: u32,
    },
}

impl ConcreteValue {
    /// The raw 64-bit value (pointers carry their address).
    pub(crate) fn bits(self) -> u64 {
        match self {
            ConcreteValue::Scalar(v) => v,
            ConcreteValue::StackPtr { addr: v, .. } => v,
            ConcreteValue::CtxPtr(v) => v,
            ConcreteValue::MapPtr { fd, index, offset } => {
                ((fd as u64) << 32) ^ index.unwrap_or(0).rotate_left(11) ^ offset as u64
            }
            ConcreteValue::MemPtr(v) => v,
            ConcreteValue::FuncPtr { subprog_pc } => 0xF000_0000u64 + subprog_pc as u64,
        }
    }
}

/// Concrete register/stack state: `None` = uninitialized, mirroring the
/// abstract `RegState::Uninit` / `StackSlot::Uninit` slots 1:1.
///
/// `Option<ConcreteValue>` keeps the correspondence exact: a concrete
/// value where the abstract side is uninitialized is an immediate
/// coverage violation (#52), so no value is ever invented for an
/// uninitialized register.
/// One concrete verifier frame (registers + stack), #100.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ConcreteFrame {
    pub(crate) regs: [Option<ConcreteValue>; NUM_REGS],
    pub(crate) stack: [Option<ConcreteValue>; STACK_SLOTS],
    pub(crate) ret_pc: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ConcreteState {
    pub(crate) regs: [Option<ConcreteValue>; NUM_REGS],
    /// One slot per 8-byte cell of the 512-byte frame, like the abstract
    /// `StackState`.
    pub(crate) stack: [Option<ConcreteValue>; STACK_SLOTS],
    /// The caller frames of active BPF-to-BPF calls (#100), mirroring
    /// the abstract `VerifierState::saved` + `curframe`.
    pub(crate) saved: [Option<ConcreteFrame>; crate::state::MAX_CALL_FRAMES - 1],
    pub(crate) curframe: u8,
    pub(crate) ret_pc: u32,
    /// The program type of the run (#135): selects the context model.
    pub(crate) prog_type: crate::prog_type::ProgType,
    /// The modeled kernel `nr_cpu_ids` (#203): bounds the
    /// `bpf_get_smp_processor_id` (helper 8) return seeds to
    /// `[0, nr_cpu_ids - 1]`.
    pub(crate) nr_cpu_ids: u32,
    /// The preceding call's callee left through unwind_exit (#169);
    /// mirrors `VerifierState::unwound`.
    pub(crate) unwound: bool,
}

/// Clean a concrete state with its pc's liveness masks, mirroring the
/// abstract side's `clean_state` (issue #97): registers and stack slots
/// that are dead before `pc` are dropped, so the abstract↔concrete
/// coverage containment holds after both sides clean their recorded
/// states the same way. The frame pointer R10 is never cleaned (like
/// the abstract side).
fn clean_concrete_state(state: &mut ConcreteState, pc: u32, liveness: &Liveness) {
    let live_regs = liveness.live_regs_before(pc);
    for r in 0..NUM_REGS {
        if r != 10 && live_regs & (1 << r) == 0 {
            state.regs[r] = None;
        }
    }
    let live_stack = liveness.live_stack_before(pc);
    for i in 0..STACK_SLOTS {
        if live_stack & (1 << i) == 0 {
            state.stack[i] = None;
        }
    }
}

impl ConcreteState {
    /// Initial state at program entry, mirroring the abstract
    /// `initial_reg_state()`: R1 = context pointer, R10 = frame pointer,
    /// everything else (registers and stack) uninitialized. Argument
    /// seeds arrive with helper-call modeling (#51), not at entry.
    #[cfg_attr(not(test), allow(dead_code))] // tests build the default state
    pub(crate) fn initial() -> Self {
        Self::initial_with(crate::prog_type::ProgType::SocketFilter)
    }

    /// [`Self::initial`] for a specific program type (#135).
    pub(crate) fn initial_with(prog_type: crate::prog_type::ProgType) -> Self {
        Self::initial_with_env(prog_type, crate::env::DEFAULT_NR_CPU_IDS)
    }

    /// [`Self::initial_with`] with the modeled kernel `nr_cpu_ids`
    /// (#203).
    pub(crate) fn initial_with_env(prog_type: crate::prog_type::ProgType, nr_cpu_ids: u32) -> Self {
        let mut regs = [None; NUM_REGS];
        regs[1] = Some(ConcreteValue::CtxPtr(CTX_BASE));
        regs[10] = Some(ConcreteValue::StackPtr {
            addr: STACK_BASE,
            frameno: 0,
        });
        Self {
            regs,
            stack: [None; STACK_SLOTS],
            saved: [None; crate::state::MAX_CALL_FRAMES - 1],
            curframe: 0,
            ret_pc: 0,
            prog_type,
            nr_cpu_ids: nr_cpu_ids.max(1),
            unwound: false,
        }
    }

    /// Enter a subprogram call (#100): save the current frame, set up
    /// the callee frame with R1..R5 as the arguments.
    pub(crate) fn call_subprog(&mut self, return_pc: u32) -> Result<(), ConcreteFailure> {
        if self.curframe as usize >= crate::state::MAX_CALL_FRAMES - 1 {
            return Err(ConcreteFailure::InternalError { pc: 0 });
        }
        self.saved[self.curframe as usize] = Some(ConcreteFrame {
            regs: self.regs,
            stack: self.stack,
            ret_pc: self.ret_pc,
        });
        let args = self.regs[1..=5].to_vec();
        self.curframe += 1;
        self.regs = [None; NUM_REGS];
        self.stack = [None; STACK_SLOTS];
        for (i, v) in args.into_iter().enumerate() {
            self.regs[1 + i] = v;
        }
        // R10 belongs to the callee's own frame (the concrete
        // counterpart of the abstract call_subprog frameno init)
        self.regs[10] = Some(ConcreteValue::StackPtr {
            addr: STACK_BASE,
            frameno: self.curframe,
        });
        self.ret_pc = return_pc;
        Ok(())
    }

    /// Return from a subprogram call (#100): restore the caller frame
    /// with the callee's R0.
    pub(crate) fn return_from_subprog(&mut self) -> Option<()> {
        if self.curframe == 0 {
            return None;
        }
        // A returned stack pointer is hidden from the caller (kernel
        // hide_returned_stack_ptrs): the caller's R0 is uninitialized, so
        // a caller that reads it fails like the kernel's "R0 !read_ok"
        // (#228).
        let ret = match self.regs[0] {
            Some(ConcreteValue::StackPtr { .. }) => None,
            other => other,
        };
        self.curframe -= 1;
        let caller = self.saved[self.curframe as usize].take()?;
        self.ret_pc = caller.ret_pc;
        self.regs = caller.regs;
        self.stack = caller.stack;
        self.regs[0] = ret;
        for r in 1..=5 {
            self.regs[r] = None;
        }
        Some(())
    }
}

/// A concrete execution failure, mirroring the abstract REJECT reasons
/// one-to-one (the concrete counterpart of [`crate::error::VerificationFailure`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ConcreteFailure {
    /// Reading a register that was never written (#14).
    UninitializedRead { pc: u32, reg: u8 },
    /// Writing to a register number outside r0..r10.
    InvalidRegister { pc: u32, reg: u8 },
    /// Stack access outside the frame: `offset >= 0` or `< -512` (#19).
    StackOutOfFrame { pc: u32, offset: i32 },
    /// Stack access that is not 8-byte aligned (#19).
    MisalignedStackAccess { pc: u32, offset: i32 },
    /// Reading a stack slot before it was written (#18).
    UninitializedStackRead { pc: u32, offset: i32 },
    /// Arithmetic on a pointer-typed register (#20).
    PointerArithmetic { pc: u32, reg: u8 },
    /// A memory access through a non-stack-pointer base (#87).
    NonStackBase { pc: u32, reg: u8 },
    /// A shift amount outside the accepted range (mirrors the abstract
    /// 0..64 check for both widths, `check_shift_amount`).
    InvalidShiftAmount { pc: u32, amount: u64 },
    /// An unknown helper id (mirrors the abstract "unknown helper").
    UnknownHelper { pc: u32, imm: i32 },
    /// A kfunc call (no BTF support, #101).
    UnsupportedKfunc { pc: u32 },
    /// An unwind pseudo-instruction violates the kernel's placement
    /// rules (#169): mirrors the abstract cfg rejection.
    InvalidUnwind { pc: u32, message: String },
    /// A helper argument that does not match the prototype (mirrors
    /// `check_helper_args`, #28).
    HelperArgMismatch { pc: u32, arg: u8 },
    /// A comparison the abstract rejects: pointer ordering or mixed
    /// pointer/scalar types (mirrors `cond_branch`).
    InvalidComparison { pc: u32, dst: u8, src: u8 },
    /// An immediate-form comparison the abstract rejects: a pointer
    /// compared to an immediate (mirrors `cond_branch_imm`).
    InvalidComparisonImm { pc: u32, dst: u8 },
    /// A memory access outside the map value (mirrors the abstract
    /// "invalid access to map value", #89).
    MapValueOutOfBounds { pc: u32, offset: i64 },
    /// A wider-than-byte map value access that is not aligned to its
    /// size (mirrors the abstract "misaligned map value access", #198).
    MisalignedMapValueAccess { pc: u32, offset: i64, size: u32 },
    /// A context read the model does not represent (a pointer-typed
    /// field such as `__sk_buff.data`); a surface gap (#135).
    CtxReadUnsupported { pc: u32, field: &'static str },
    /// A context access the kernel's `is_valid_access` rejects (#135).
    InvalidCtxAccess { pc: u32, off: i32, size: u32 },
    /// A context store whose offset is not aligned to its size (#195).
    MisalignedCtxAccess { pc: u32, off: i32, size: u32 },
    /// A context store the model cannot represent (program type without a
    /// ctx model); a surface gap (#195).
    CtxStoreUnsupported { pc: u32, field: &'static str },
    /// A helper whose abstract return type has no concrete counterpart
    /// yet (pointer returns). Unreachable for the current corpus —
    /// map_lookup fixtures fail at argument validation.
    UnsupportedHelperReturn { pc: u32, imm: i32 },
    /// A jump target outside the program (defensive: the structural
    /// pass rejects invalid targets before this driver runs).
    InternalError { pc: u32 },
}

impl std::fmt::Display for ConcreteFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UninitializedRead { pc, reg } => {
                write!(f, "at insn {}: register r{} is uninitialized", pc, reg)
            }
            Self::InvalidRegister { pc, reg } => {
                write!(f, "at insn {}: invalid register r{}", pc, reg)
            }
            Self::StackOutOfFrame { pc, offset } => write!(
                f,
                "at insn {}: stack access at r10{:+} is out of the frame",
                pc, offset
            ),
            Self::MisalignedStackAccess { pc, offset } => write!(
                f,
                "at insn {}: stack access at r10{:+} is not 8-byte aligned",
                pc, offset
            ),
            Self::UninitializedStackRead { pc, offset } => write!(
                f,
                "at insn {}: stack slot at r10{:+} is uninitialized (write before read)",
                pc, offset
            ),
            Self::PointerArithmetic { pc, reg } => {
                write!(f, "at insn {}: arithmetic on pointer r{}", pc, reg)
            }
            Self::NonStackBase { pc, reg } => write!(
                f,
                "at insn {}: stack access through a non-stack pointer r{} is not supported",
                pc, reg
            ),
            Self::InvalidShiftAmount { pc, amount } => {
                write!(f, "at insn {}: invalid shift amount {}", pc, amount)
            }
            Self::UnknownHelper { pc, imm } => write!(f, "at insn {}: unknown helper {}", pc, imm),
            Self::UnsupportedKfunc { pc } => {
                write!(f, "at insn {}: unknown kfunc (no BTF support, #101)", pc)
            }
            Self::InvalidUnwind { pc, message } => {
                write!(f, "at insn {}: {}", pc, message)
            }
            Self::HelperArgMismatch { pc, arg } => {
                write!(
                    f,
                    "at insn {}: helper argument r{} has the wrong type",
                    pc, arg
                )
            }
            Self::InvalidComparison { pc, dst, src } => {
                write!(
                    f,
                    "at insn {}: invalid comparison of r{} and r{}",
                    pc, dst, src
                )
            }
            Self::InvalidComparisonImm { pc, dst } => {
                write!(
                    f,
                    "at insn {}: invalid comparison of r{} with an immediate",
                    pc, dst
                )
            }
            Self::CtxReadUnsupported { pc, field } => {
                write!(f, "at insn {}: ctx load of unmapped field {}", pc, field)
            }
            Self::InvalidCtxAccess { pc, off, size } => {
                write!(
                    f,
                    "at insn {}: invalid bpf_context access off={} size={}",
                    pc, off, size
                )
            }
            Self::MisalignedCtxAccess { pc, off, size } => {
                write!(
                    f,
                    "at insn {}: misaligned context access off={} size={}",
                    pc, off, size
                )
            }
            Self::CtxStoreUnsupported { pc, field } => {
                write!(f, "at insn {}: ctx store of unmodeled field {}", pc, field)
            }
            Self::UnsupportedHelperReturn { pc, imm } => {
                write!(
                    f,
                    "at insn {}: helper {} return type has no concrete model",
                    pc, imm
                )
            }
            Self::MapValueOutOfBounds { pc, offset } => write!(
                f,
                "at insn {}: invalid access to map value at offset {}",
                pc, offset
            ),
            Self::MisalignedMapValueAccess { pc, offset, size } => write!(
                f,
                "at insn {}: misaligned map value access at offset {} (size {})",
                pc, offset, size
            ),
            Self::InternalError { pc } => write!(f, "at insn {}: internal error", pc),
        }
    }
}

/// Does the tnum admit the value? The known bits (`!mask`) must match;
/// the unknown bits (`mask`) may be anything (kernel tnum semantics).
fn tnum_contains(t: Tnum, value: u64) -> bool {
    (value & !t.mask) == (t.value & !t.mask)
}

/// The value-level part of `abstract_covers` for scalars: both
/// interpretations plus the tnum must admit the value. The 32-bit views
/// are derived from the 64-bit ones by the sync (#41), so re-checking
/// them is redundant.
fn scalar_covers(bounds: ScalarBounds, value: u64) -> bool {
    // the kernel's imprecise-scalar shortcut, mirrored on the coverage
    // side (states.c regsafe: `if (!rold->precise && exact == NOT_EXACT)
    // return true;`): an imprecise scalar's range is not enforced
    // because precision backtracking (#98) guarantees it never affects
    // a safety decision — any concrete value is covered. This keeps
    // the abstract↔concrete coverage check consistent with the
    // kernel-style state pruning: a path pruned at a checkpoint by the
    // imprecise shortcut is a real concrete execution, but its scalar
    // values cannot matter (mseed-202608161-240: helper-return scalar
    // refined to u:0x1.. on one branch, concrete executes with 0 on
    // the other, kernel accepts both — the abstract accept is sound).
    if !bounds.precise {
        return true;
    }
    (bounds.smin..=bounds.smax).contains(&(value as i64))
        && (bounds.umin..=bounds.umax).contains(&value)
        && tnum_contains(bounds.tnum, value)
}

/// The value-level part of `abstract_covers` for stack pointers: the
/// offset must fall inside the tracked range and match `align_off`
/// (mod 8, #45).
fn stack_ptr_covers(min_offset: i32, max_offset: i32, align_off: u8, value: u64) -> bool {
    let offset = value.wrapping_sub(STACK_BASE) as i64;
    (min_offset as i64..=max_offset as i64).contains(&offset)
        && (align_off == ALIGN_UNKNOWN || offset.rem_euclid(8) as u8 == align_off)
}

/// The value-level part of `abstract_covers` for map value pointers
/// (#89): the per-element offset must be inside the tracked range with a
/// matching alignment.
fn map_value_ptr_covers(min_offset: i32, max_offset: i32, align_off: u8, offset: i64) -> bool {
    (min_offset as i64..=max_offset as i64).contains(&offset)
        && (align_off == ALIGN_UNKNOWN || offset.rem_euclid(8) as u8 == align_off)
}

/// Does the abstract register state contain the concrete value?
///
/// The reverse direction of `reg_subsumes`: the abstract side must be at
/// least as broad as the actual value, never narrower. Type-aware since
/// #50: only matching kinds are compared — scalar bits are not a pointer
/// and a pointer value is not a scalar.
pub(crate) fn abstract_covers(reg: RegState, value: ConcreteValue) -> bool {
    match (reg, value) {
        // a concrete value where the abstract side is uninitialized can
        // never be covered — the abstract side must be initialized too
        (RegState::Uninit, _) => false,
        (RegState::Scalar(bounds), ConcreteValue::Scalar(v)) => scalar_covers(bounds, v),
        (
            RegState::PtrToStack {
                min_offset,
                max_offset,
                align_off,
                ..
            },
            ConcreteValue::StackPtr { addr: v, .. },
        ) => stack_ptr_covers(min_offset, max_offset, align_off, v),
        (RegState::PtrToCtx { off }, ConcreteValue::CtxPtr(v)) => {
            v == CTX_BASE.wrapping_add_signed(off as i64)
        }
        // map pointers (#89): the map object and each value pointer keep
        // their fd/element identity separate from the value-relative offset.
        (RegState::PtrToMap { .. }, ConcreteValue::MapPtr { index: None, .. }) => true,
        (
            RegState::PtrToMapValue {
                min_offset,
                max_offset,
                align_off,
                ..
            },
            ConcreteValue::MapPtr {
                index: Some(_),
                offset,
                ..
            },
        ) => map_value_ptr_covers(min_offset, max_offset, align_off, offset),
        (
            RegState::PtrToMapValueOrNull { value_size, .. },
            ConcreteValue::MapPtr {
                index: Some(_),
                offset,
                ..
            },
        ) => offset >= 0 && (value_size == 0 || offset < value_size as i64),
        (RegState::PtrToMapValueOrNull { .. }, ConcreteValue::Scalar(0)) => true,
        // referenced memory buffers: any non-null buffer address is
        // covered by the abstract pointer (the concrete cannot know
        // the actual address), and NULL is the scalar 0
        (RegState::PtrToMem { .. } | RegState::PtrToMemOrNull { .. }, ConcreteValue::MemPtr(_)) => {
            true
        }
        (RegState::PtrToMem { .. } | RegState::PtrToMemOrNull { .. }, ConcreteValue::Scalar(0)) => {
            true
        }
        // function references: the same callee identity only
        (RegState::PtrToFunc { subprog_pc }, ConcreteValue::FuncPtr { subprog_pc: pc }) => {
            subprog_pc == pc
        }
        // type mismatches are never covered
        (RegState::Scalar(_), _)
        | (RegState::PtrToStack { .. }, _)
        | (RegState::PtrToCtx { .. }, _)
        | (RegState::PtrToMap { .. }, _)
        | (RegState::PtrToMapValue { .. }, _)
        | (RegState::PtrToMapValueOrNull { .. }, _)
        | (RegState::PtrToMem { .. }, _)
        | (RegState::PtrToMemOrNull { .. }, _)
        | (RegState::PtrToBtfId { .. }, _)
        | (RegState::PtrToFunc { .. }, _) => false,
    }
}

/// Does the abstract state cover the whole concrete state — every
/// register and every stack slot?
///
/// Slot-level granularity mirrors the abstract stack (`StackState`):
/// an uninitialized slot pairs with `None`, a spilled register with
/// `Some(value)` plus `abstract_covers` on the spilled state.
pub(crate) fn state_covers(abstract_state: &VerifierState, concrete: &ConcreteState) -> bool {
    abstract_state.unwound == concrete.unwound
        && abstract_state
            .regs
            .iter()
            .zip(&concrete.regs)
            .all(|(abstract_reg, value)| match value {
                None => matches!(abstract_reg, RegState::Uninit),
                Some(value) => abstract_covers(*abstract_reg, *value),
            })
        && concrete
            .stack
            .iter()
            .enumerate()
            .all(|(slot, value)| match value {
                None => abstract_state.stack.bytes[slot * 8..slot * 8 + 8]
                    .iter()
                    .all(|b| matches!(b, StackByte::Invalid | StackByte::Misc | StackByte::Dynptr)),
                Some(value) => {
                    let bytes = &abstract_state.stack.bytes[slot * 8..slot * 8 + 8];
                    bytes.iter().enumerate().all(|(j, b)| match b {
                        StackByte::Misc => true,
                        // a zero-marked byte must hold 0; the abstract
                        // frame byte j is the concrete slot-value byte
                        // 7 - j (little-endian: the LSB at the lowest
                        // address)
                        StackByte::Zero => (value.bits() >> ((7 - j) * 8)) & 0xff == 0,
                        // a spilled register covers the concrete
                        // value: constants byte-exactly (the abstract
                        // frame byte j is the concrete slot-value byte
                        // 7 - j), ranges cover anything
                        StackByte::Spill => match abstract_state.stack.spilled[slot] {
                            Some(RegState::Scalar(b)) if b.is_constant() => {
                                ((value.bits() >> ((7 - j) * 8)) & 0xff)
                                    == (((b.smin as u64) >> ((7 - j) * 8)) & 0xff)
                            }
                            Some(reg) => abstract_covers(reg, *value),
                            None => false,
                        },
                        // never-written bytes are fabricated as zero by
                        // the concrete merge; they are never read (the
                        // abstract rejects every access touching them)
                        StackByte::Invalid => (value.bits() >> ((7 - j) * 8)) & 0xff == 0,
                        // dynptr slots are never concretely covered
                        StackByte::Dynptr => false,
                    })
                }
            })
}

// ── Concrete instruction execution (#50) ────────────────────────────────────

/// Validate a register number used as a write destination.
fn check_concrete_reg(pc: u32, reg: u8) -> Result<(), ConcreteFailure> {
    if reg as usize >= NUM_REGS {
        Err(ConcreteFailure::InvalidRegister { pc, reg })
    } else {
        Ok(())
    }
}

/// Read a register's concrete value; the register must have been written
/// before it is read (#14).
fn read_concrete_reg(
    pc: u32,
    state: &ConcreteState,
    reg: u8,
) -> Result<ConcreteValue, ConcreteFailure> {
    check_concrete_reg(pc, reg)?;
    match state.regs[reg as usize] {
        None => Err(ConcreteFailure::UninitializedRead { pc, reg }),
        Some(value) => Ok(value),
    }
}

/// Map an r10-relative stack access to its slot and in-slot byte
/// offset, mirroring the abstract checks (#100): the access must point
/// into the frame (r10-512..r10-8) and be aligned to its size.
fn concrete_stack_range(
    pc: u32,
    offset: i32,
    size: usize,
) -> Result<(usize, usize), ConcreteFailure> {
    if offset >= 0 || offset < -(STACK_SIZE as i32) {
        return Err(ConcreteFailure::StackOutOfFrame { pc, offset });
    }
    if offset.rem_euclid(size as i32) != 0 {
        return Err(ConcreteFailure::MisalignedStackAccess { pc, offset });
    }
    if offset + size as i32 > 0 {
        return Err(ConcreteFailure::StackOutOfFrame { pc, offset });
    }
    // the kernel's slot = (-off - 1) / 8; the in-slot position of the
    // access's LSB (byte 0 = the lowest address of the slot)
    let b = (-offset - 1) as usize;
    Ok((b / 8, 7 - (b % 8)))
}

/// Merge a partial store into a slot value: the covered bytes are
/// overwritten; the uncovered bytes keep their previous value (or zero
/// on an unwritten slot — covered by the abstract MISC mark).
/// The stack array of the frame a stack pointer belongs to (the
/// concrete counterpart of the abstract `frame_stack`, #100): the
/// current frame's stack for `frameno == state.curframe`, otherwise the
/// saved caller frame at that depth.
fn concrete_frame_stack(
    state: &ConcreteState,
    frameno: u8,
) -> &[Option<ConcreteValue>; STACK_SLOTS] {
    if frameno == state.curframe {
        &state.stack
    } else {
        &state.saved[frameno as usize]
            .as_ref()
            .expect("a stack pointer always targets an active frame")
            .stack
    }
}

fn concrete_frame_stack_mut(
    state: &mut ConcreteState,
    frameno: u8,
) -> &mut [Option<ConcreteValue>; STACK_SLOTS] {
    if frameno == state.curframe {
        &mut state.stack
    } else {
        &mut state.saved[frameno as usize]
            .as_mut()
            .expect("a stack pointer always targets an active frame")
            .stack
    }
}

fn concrete_merge(
    state: &mut ConcreteState,
    frameno: u8,
    slot: usize,
    in_slot: usize,
    size: usize,
    value: ConcreteValue,
) {
    let stack = concrete_frame_stack_mut(state, frameno);
    // a full-slot aligned store preserves the value (and its pointer
    // kind) for the round-trip (#30)
    if in_slot == 0 && size == 8 {
        stack[slot] = Some(value);
        return;
    }
    let bits = size * 8;
    let low_mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let raw = value.bits() & low_mask;
    let existing = stack[slot].map(|v| v.bits()).unwrap_or(0);
    let lo_bit = in_slot * 8;
    let merged = (existing & !(low_mask << lo_bit)) | (raw << lo_bit);
    stack[slot] = Some(ConcreteValue::Scalar(merged));
}

/// Extract the covered bytes of a slot value, zero/sign-extended to 64
/// bits (the concrete mirror of the abstract `coerce_scalar`, #100).
fn concrete_extract(
    value: ConcreteValue,
    in_slot: usize,
    size: usize,
    sign_extend: bool,
) -> ConcreteValue {
    if in_slot == 0 && size == 8 {
        return value;
    }
    let bits = (size * 8) as u32;
    let low_mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let raw = (value.bits() >> (in_slot * 8)) & low_mask;
    let ext = if sign_extend && raw & (1u64 << (bits - 1)) != 0 {
        (raw as i64) | (!low_mask as i64)
    } else {
        raw as i64
    };
    ConcreteValue::Scalar(ext as u64)
}

/// The exact bit-level ALU result for a width: delegates to the same
/// helpers the abstract side uses for constants, so both sides share
/// one operation definition.
fn alu_value(op: AluOp, width: AluWidth, a: u64, b: u64) -> u64 {
    match width {
        AluWidth::W64 => alu_const64(op, a, b),
        AluWidth::W32 => alu_const32(op, a, b),
    }
}

/// The owning frame of a stack pointer value (the concrete counterpart
/// of `PtrToStack::frameno`): which frame's stack an access through
/// `base` touches. 0 is the main program; a pointer received from a
/// caller keeps the caller's depth.
fn stack_ptr_frameno(pc: u32, reg: u8, base: ConcreteValue) -> Result<u8, ConcreteFailure> {
    match base {
        ConcreteValue::StackPtr { frameno, .. } => Ok(frameno),
        _ => Err(ConcreteFailure::NonStackBase { pc, reg }),
    }
}

/// Resolve a memory access `[base + off]` to an r10-relative offset
/// (#87): the base must be a stack pointer; the access-time frame and
/// alignment checks happen in `concrete_stack_slot`.
fn stack_ptr_access_offset(
    pc: u32,
    reg: u8,
    base: ConcreteValue,
    off: i32,
) -> Result<i32, ConcreteFailure> {
    match base {
        ConcreteValue::StackPtr { addr: v, .. } => {
            Ok((v as i64 - STACK_BASE as i64 + off as i64) as i32)
        }
        _ => Err(ConcreteFailure::NonStackBase { pc, reg }),
    }
}

/// The frame-validity check shared by both pointer-ADD paths: the new
/// offset must stay within `r10-512..=r10` (mirrors the abstract
/// `add_scalar_to_stack_ptr` frame check). Overflowing the addition
/// means the offset is certainly out of the frame.
#[allow(dead_code)] // kept for access-time checks (P2); see #87
fn stack_ptr_offset_ok(offset: i64) -> bool {
    (-(STACK_SIZE as i64)..=0).contains(&offset)
}

/// Execute an ALU operation with an immediate operand.
///
/// Mirrors the abstract `alu_imm`: shifts require an amount in 0..64 for
/// both widths; a stack pointer accepts only ADD (which must stay in the
/// frame); every other pointer rejects arithmetic (#20).
/// HMUL concrete semantics: the unsigned/signed high 64 bits of the
/// product, exact for the witness.
fn concrete_hmul(a: u64, b: u64, high: crate::insn::MulHigh) -> u64 {
    match high {
        crate::insn::MulHigh::Low => a.wrapping_mul(b),
        crate::insn::MulHigh::UnsignedHigh => ((u128::from(a) * u128::from(b)) >> 64) as u64,
        crate::insn::MulHigh::SignedHigh => {
            (((a as i64 as i128) * (b as i64 as i128)) >> 64) as u64
        }
    }
}

fn concrete_mul_high(
    pc: u32,
    state: &ConcreteState,
    dst: u8,
    imm: Option<i32>,
    high: &crate::insn::MulHigh,
) -> Result<ConcreteState, ConcreteFailure> {
    let imm = imm.expect("immediate form");
    let value = read_concrete_reg(pc, state, dst)?;
    let ConcreteValue::Scalar(a) = value else {
        return Err(ConcreteFailure::PointerArithmetic { pc, reg: dst });
    };
    let mut next = *state;
    next.regs[dst as usize] = Some(ConcreteValue::Scalar(concrete_hmul(
        a,
        imm as i64 as u64,
        *high,
    )));
    Ok(next)
}

fn concrete_mul_high_reg(
    pc: u32,
    state: &ConcreteState,
    dst: u8,
    src: u8,
    high: crate::insn::MulHigh,
) -> Result<ConcreteState, ConcreteFailure> {
    if high == crate::insn::MulHigh::Low {
        return concrete_alu_reg(pc, state, dst, src, AluOp::Mul, AluWidth::W64);
    }
    let a = read_concrete_reg(pc, state, dst)?;
    let b = read_concrete_reg(pc, state, src)?;
    let (ConcreteValue::Scalar(a), ConcreteValue::Scalar(b)) = (a, b) else {
        return Err(ConcreteFailure::PointerArithmetic { pc, reg: dst });
    };
    let mut next = *state;
    next.regs[dst as usize] = Some(ConcreteValue::Scalar(concrete_hmul(a, b, high)));
    Ok(next)
}

/// BPF_NEG: exact wrapping negation of the witness.
fn concrete_neg(
    pc: u32,
    state: &ConcreteState,
    dst: u8,
    width: AluWidth,
) -> Result<ConcreteState, ConcreteFailure> {
    let value = read_concrete_reg(pc, state, dst)?;
    let ConcreteValue::Scalar(a) = value else {
        return Err(ConcreteFailure::PointerArithmetic { pc, reg: dst });
    };
    let result = match width {
        AluWidth::W64 => alu_const64(AluOp::Neg, a, 0),
        AluWidth::W32 => alu_const32(AluOp::Neg, a, 0),
    };
    let mut next = *state;
    next.regs[dst as usize] = Some(ConcreteValue::Scalar(result));
    Ok(next)
}

fn concrete_alu_imm(
    pc: u32,
    state: &ConcreteState,
    dst: u8,
    imm: i32,
    op: AluOp,
    width: AluWidth,
) -> Result<ConcreteState, ConcreteFailure> {
    check_concrete_reg(pc, dst)?;
    // shifts require an amount below the width (mirror of the abstract
    // alu_imm check — kernel: "< 64 range, for 32-bit < 32 range")
    let bitness: i32 = match width {
        AluWidth::W64 => 64,
        AluWidth::W32 => 32,
    };
    if matches!(op, AluOp::Lsh | AluOp::Rsh | AluOp::Arsh) && !(0..bitness).contains(&imm) {
        return Err(ConcreteFailure::InvalidShiftAmount {
            pc,
            amount: imm as i64 as u64,
        });
    }
    let dst_value = read_concrete_reg(pc, state, dst)?;
    match dst_value {
        ConcreteValue::Scalar(d) => {
            let result = alu_value(op, width, d, imm as i64 as u64);
            let mut next = *state;
            next.regs[dst as usize] = Some(ConcreteValue::Scalar(result));
            Ok(next)
        }
        // stack pointer + immediate: only ADD is allowed (#20); the
        // result offset is exact, frame bounds are validated at access
        // time (#87, mirroring the abstract side and the kernel)
        ConcreteValue::StackPtr { addr: v, frameno } => {
            if op != AluOp::Add || width != AluWidth::W64 {
                return Err(ConcreteFailure::PointerArithmetic { pc, reg: dst });
            }
            let offset = (v as i64 - STACK_BASE as i64).saturating_add(imm as i64);
            let mut next = *state;
            next.regs[dst as usize] = Some(ConcreteValue::StackPtr {
                addr: (STACK_BASE as i64 + offset) as u64,
                frameno,
            });
            Ok(next)
        }
        // map value pointer + immediate: only ADD (the address just
        // moves; bounds are checked at access time, #89)
        ConcreteValue::MapPtr { fd, index, offset } => {
            if op != AluOp::Add || width != AluWidth::W64 {
                return Err(ConcreteFailure::PointerArithmetic { pc, reg: dst });
            }
            let offset = offset
                .checked_add(imm as i64)
                .ok_or(ConcreteFailure::PointerArithmetic { pc, reg: dst })?;
            let mut next = *state;
            next.regs[dst as usize] = Some(ConcreteValue::MapPtr { fd, index, offset });
            Ok(next)
        }
        // context pointer + immediate: ADD/SUB keeps the pointer (the
        // kernel allows ctx arithmetic with a sane offset, #90)
        ConcreteValue::CtxPtr(a) => {
            if !matches!(op, AluOp::Add | AluOp::Sub) || width != AluWidth::W64 {
                return Err(ConcreteFailure::PointerArithmetic { pc, reg: dst });
            }
            // the ctx address carries the fixed offset (`reg->off`, #135)
            let addr = if op == AluOp::Add {
                a.wrapping_add(imm as i64 as u64)
            } else {
                a.wrapping_sub(imm as i64 as u64)
            };
            let mut next = *state;
            next.regs[dst as usize] = Some(ConcreteValue::CtxPtr(addr));
            Ok(next)
        }
        // referenced memory pointers reject arithmetic (the abstract
        // side rejects it first; the concrete mirrors for the
        // exhaustiveness)
        ConcreteValue::MemPtr(_) => Err(ConcreteFailure::PointerArithmetic { pc, reg: dst }),
        // function references reject arithmetic (the abstract side
        // rejects it first; the concrete mirrors for the exhaustiveness)
        ConcreteValue::FuncPtr { .. } => Err(ConcreteFailure::PointerArithmetic { pc, reg: dst }),
    }
}

/// Execute an ALU operation with a register operand.
///
/// Mirrors the abstract `alu_reg`: scalar operands compute the exact
/// bit result; a stack pointer plus a scalar ADD widens the pointer
/// value (exact offset in the concrete world); scalar + stack pointer
/// makes the destination inherit the pointer value. Frame bounds are
/// validated at access time (#87).
fn concrete_alu_reg(
    pc: u32,
    state: &ConcreteState,
    dst: u8,
    src: u8,
    op: AluOp,
    width: AluWidth,
) -> Result<ConcreteState, ConcreteFailure> {
    check_concrete_reg(pc, dst)?;
    let dst_value = read_concrete_reg(pc, state, dst)?;
    let src_value = read_concrete_reg(pc, state, src)?;
    match (dst_value, src_value) {
        (ConcreteValue::Scalar(d), ConcreteValue::Scalar(s)) => {
            // shifts follow the hardware semantics: the amount is
            // masked (count & 63 / count & 31) — the kernel does not
            // reject register shifts and the JIT/interpreter masks
            // the amount (mirrors the abstract apply_alu)
            let result = alu_value(op, width, d, s);
            let mut next = *state;
            next.regs[dst as usize] = Some(ConcreteValue::Scalar(result));
            Ok(next)
        }
        // computed stack pointer arithmetic (#87): only ADD; the exact
        // offset result is computed by wrapping arithmetic — frame
        // bounds are validated at access time
        (ConcreteValue::StackPtr { addr: v, frameno }, ConcreteValue::Scalar(s)) => {
            if op != AluOp::Add || width != AluWidth::W64 {
                return Err(ConcreteFailure::PointerArithmetic { pc, reg: dst });
            }
            let offset = (v as i64)
                .wrapping_sub(STACK_BASE as i64)
                .wrapping_add(s as i64);
            let mut next = *state;
            next.regs[dst as usize] = Some(ConcreteValue::StackPtr {
                addr: (STACK_BASE as i64 + offset) as u64,
                frameno,
            });
            Ok(next)
        }
        // scalar += stack pointer: the destination inherits the pointer
        // value (kernel: "dst_reg inherits the complete pointer register
        // state")
        (ConcreteValue::Scalar(d), ConcreteValue::StackPtr { addr: v, frameno }) => {
            if op != AluOp::Add || width != AluWidth::W64 {
                return Err(ConcreteFailure::PointerArithmetic { pc, reg: dst });
            }
            let offset = (v as i64)
                .wrapping_sub(STACK_BASE as i64)
                .wrapping_add(d as i64);
            let mut next = *state;
            next.regs[dst as usize] = Some(ConcreteValue::StackPtr {
                addr: (STACK_BASE as i64 + offset) as u64,
                frameno,
            });
            Ok(next)
        }
        // pointer subtraction (#172): same-base pointer pairs yield a
        // scalar difference (the concrete counterpart of the abstract
        // arbitrary-scalar result). Map value pointers compare their
        // offset within the same map element; stack pointers their
        // stack offset within the same frame; context pointers their
        // address difference.
        (
            ConcreteValue::MapPtr {
                fd: fd_a,
                index: index_a,
                offset: offset_a,
            },
            ConcreteValue::MapPtr {
                fd: fd_b,
                index: index_b,
                offset: offset_b,
            },
        ) if op == AluOp::Sub && width == AluWidth::W64 && fd_a == fd_b && index_a == index_b => {
            let mut next = *state;
            next.regs[dst as usize] =
                Some(ConcreteValue::Scalar(offset_a.wrapping_sub(offset_b) as u64));
            Ok(next)
        }
        (
            ConcreteValue::StackPtr {
                addr: addr_a,
                frameno: a_frame,
            },
            ConcreteValue::StackPtr {
                addr: addr_b,
                frameno: b_frame,
            },
        ) if op == AluOp::Sub && width == AluWidth::W64 && a_frame == b_frame => {
            let mut next = *state;
            next.regs[dst as usize] = Some(ConcreteValue::Scalar(addr_a.wrapping_sub(addr_b)));
            Ok(next)
        }
        (ConcreteValue::CtxPtr(a), ConcreteValue::CtxPtr(b))
            if op == AluOp::Sub && width == AluWidth::W64 =>
        {
            let mut next = *state;
            next.regs[dst as usize] = Some(ConcreteValue::Scalar(a.wrapping_sub(b)));
            Ok(next)
        }
        // map value pointer + scalar / scalar + map value pointer:
        // only ADD moves the value-relative offset (#89)
        (ConcreteValue::MapPtr { fd, index, offset }, ConcreteValue::Scalar(s))
        | (ConcreteValue::Scalar(s), ConcreteValue::MapPtr { fd, index, offset }) => {
            if op != AluOp::Add || width != AluWidth::W64 {
                return Err(ConcreteFailure::PointerArithmetic { pc, reg: dst });
            }
            let offset = offset
                .checked_add(s as i64)
                .ok_or(ConcreteFailure::PointerArithmetic { pc, reg: dst })?;
            let mut next = *state;
            next.regs[dst as usize] = Some(ConcreteValue::MapPtr { fd, index, offset });
            Ok(next)
        }
        // context pointer + scalar / scalar + context pointer:
        // ADD/SUB keeps (or inherits) the context pointer (#90)
        (ConcreteValue::CtxPtr(a), ConcreteValue::Scalar(s))
        | (ConcreteValue::Scalar(s), ConcreteValue::CtxPtr(a)) => {
            if !matches!(op, AluOp::Add | AluOp::Sub) || width != AluWidth::W64 {
                return Err(ConcreteFailure::PointerArithmetic { pc, reg: dst });
            }
            // the ctx address carries the fixed offset (`reg->off`, #135)
            let addr = if op == AluOp::Add {
                a.wrapping_add(s)
            } else {
                a.wrapping_sub(s)
            };
            let mut next = *state;
            next.regs[dst as usize] = Some(ConcreteValue::CtxPtr(addr));
            Ok(next)
        }
        // every other combination is pointer arithmetic (#20)
        _ => Err(ConcreteFailure::PointerArithmetic { pc, reg: dst }),
    }
}

/// Execute a single instruction on the concrete state, producing the
/// next state — the concrete counterpart of the abstract `step()`.
///
/// Control flow (jumps, compares, exit) and helper calls are expanded by
/// the path explorer (#51) and never reach this function, mirroring the
/// abstract `step()`/`successors()` split.
#[allow(dead_code)] // used by the path explorer (#51); used by tests
pub(crate) fn concrete_step(
    pc: u32,
    state: &ConcreteState,
    insn: &BpfInsn,
) -> Result<ConcreteState, ConcreteFailure> {
    match insn {
        // rX = imm → the sign-extended constant (both interpretations
        // carry the same bits, #40)
        BpfInsn::MovImm { dst, imm } => {
            check_concrete_reg(pc, *dst)?;
            let mut next = *state;
            next.regs[*dst as usize] = Some(ConcreteValue::Scalar(*imm as i64 as u64));
            Ok(next)
        }
        // wX = imm / wX = wY (#136): ALU32 zero-extends into the
        // 64-bit register
        BpfInsn::Mov32Imm { dst, imm } => {
            check_concrete_reg(pc, *dst)?;
            let mut next = *state;
            next.regs[*dst as usize] = Some(ConcreteValue::Scalar(*imm as u32 as u64));
            Ok(next)
        }
        BpfInsn::Mov32Reg { dst, src } => {
            check_concrete_reg(pc, *dst)?;
            let value = read_concrete_reg(pc, state, *src)?;
            let bits = match value {
                ConcreteValue::Scalar(v) => v as u32 as u64,
                // a pointer's low 32 bits are not a valid register value
                _ => return Err(ConcreteFailure::InternalError { pc }),
            };
            let mut next = *state;
            next.regs[*dst as usize] = Some(ConcreteValue::Scalar(bits));
            Ok(next)
        }
        // STX|ATOMIC (#133): the concrete model keeps the address model
        // and uses 0 as the old value (the abstract side does not
        // constrain it); stack bounds/alignment still apply
        BpfInsn::Atomic {
            dst,
            src,
            offset,
            size,
            fetch,
            op,
        } => {
            let base_value = read_concrete_reg(pc, state, *dst)?;
            let _ = read_concrete_reg(pc, state, *src)?;
            if let ConcreteValue::CtxPtr(_) = base_value {
                return Err(ConcreteFailure::InvalidCtxAccess {
                    pc,
                    off: *offset as i32,
                    size: size.bytes() as u32,
                });
            }
            if *offset as i64 % size.bytes() as i64 != 0 {
                return Err(ConcreteFailure::InternalError { pc });
            }
            // stack targets need the usual bounds; map values are
            // zero-initialized memory (the old value is a representative)
            let src_value = read_concrete_reg(pc, state, *src)?;
            let ConcreteValue::Scalar(src_bits) = src_value else {
                return Err(ConcreteFailure::InternalError { pc });
            };
            let mut old_value = ConcreteValue::Scalar(0);
            let mut target: Option<(u8, usize, usize)> = None;
            if matches!(base_value, ConcreteValue::StackPtr { .. }) {
                let frameno = stack_ptr_frameno(pc, *dst, base_value)?;
                let offset = stack_ptr_access_offset(pc, *dst, base_value, *offset as i32)?;
                let (slot, in_slot) = concrete_stack_range(pc, offset, size.bytes())?;
                let stack = concrete_frame_stack(state, frameno);
                let Some(value) = stack[slot] else {
                    return Err(ConcreteFailure::UninitializedStackRead { pc, offset });
                };
                // the fetched old value is only exact for a full-slot
                // 8-byte access (the abstract side keeps it unknown for
                // 32-bit accesses)
                if size.bytes() == 8 && in_slot == 0 {
                    old_value = value;
                }
                target = Some((frameno, slot, in_slot));
            }
            // the RMW operates on the raw memory bits; a spilled
            // pointer's address bits are a valid scalar operand for the
            // concrete arithmetic, while the abstract memory becomes an
            // unknown scalar
            let old_bits = old_value.bits();
            let new_bits = match op {
                crate::insn::AtomicOp::Add => old_bits.wrapping_add(src_bits),
                crate::insn::AtomicOp::Or => old_bits | src_bits,
                crate::insn::AtomicOp::And => old_bits & src_bits,
                crate::insn::AtomicOp::Xor => old_bits ^ src_bits,
                crate::insn::AtomicOp::Xchg => src_bits,
                crate::insn::AtomicOp::Cmpxchg => {
                    if old_bits
                        == read_concrete_reg(pc, state, 0).map_or(0, |v| match v {
                            ConcreteValue::Scalar(v) => v,
                            _ => 0,
                        })
                    {
                        src_bits
                    } else {
                        old_bits
                    }
                }
            };
            let mut next = *state;
            if let Some((frameno, slot, in_slot)) = target {
                // the abstract side widens the whole accessed slot to an
                // unknown scalar (STACK_MISC) regardless of the old
                // value's pointer kind; mirror that in the concrete
                // stack so a later load is a scalar rather than keeping
                // a stale pointer kind (issue #172)
                if size.bytes() == 8 && in_slot == 0 {
                    let stack = concrete_frame_stack_mut(&mut next, frameno);
                    stack[slot] = Some(ConcreteValue::Scalar(new_bits));
                } else {
                    concrete_merge(
                        &mut next,
                        frameno,
                        slot,
                        in_slot,
                        size.bytes(),
                        ConcreteValue::Scalar(new_bits),
                    );
                }
            }
            if *op == crate::insn::AtomicOp::Cmpxchg {
                next.regs[0] = Some(old_value);
            } else if *fetch {
                next.regs[*src as usize] = Some(old_value);
            }
            Ok(next)
        }
        // legacy packet loads (#136): r0 gets the (bounds-checked at
        // run time) packet bytes; the concrete model has no packet, so
        // the value is the unknown representative 0
        BpfInsn::LdAbs { .. } => {
            let mut next = *state;
            next.regs[0] = Some(ConcreteValue::Scalar(0));
            Ok(next)
        }
        BpfInsn::LdInd { src, .. } => {
            let _ = read_concrete_reg(pc, state, *src)?;
            let mut next = *state;
            next.regs[0] = Some(ConcreteValue::Scalar(0));
            Ok(next)
        }
        // rX = rY → copy the value and its pointer kind; the source must
        // have been written before it is read (#14)
        BpfInsn::MovReg { dst, src } => {
            check_concrete_reg(pc, *dst)?;
            let value = read_concrete_reg(pc, state, *src)?;
            let mut next = *state;
            next.regs[*dst as usize] = Some(value);
            Ok(next)
        }
        // branches are expanded by the path explorer (#51, #136)
        BpfInsn::Jset { .. } | BpfInsn::JsetImm { .. } | BpfInsn::Jmp32 { .. } => {
            Err(ConcreteFailure::InternalError { pc })
        }
        // terminal, control flow and helper calls are expanded by the
        // path explorer (#51); reaching them here is a driver bug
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
        | BpfInsn::JsleImm { .. }
        | BpfInsn::Call { .. }
        | BpfInsn::CallSub { .. }
        | BpfInsn::CallKfunc { .. } => {
            unreachable!(
                "exit, control flow and calls are expanded by the explorer (#51), not concrete_step()"
            )
        }
        // ALU64
        BpfInsn::AddImm { dst, imm } => {
            concrete_alu_imm(pc, state, *dst, *imm, AluOp::Add, AluWidth::W64)
        }
        BpfInsn::AddReg { dst, src } => {
            concrete_alu_reg(pc, state, *dst, *src, AluOp::Add, AluWidth::W64)
        }
        BpfInsn::SubImm { dst, imm } => {
            concrete_alu_imm(pc, state, *dst, *imm, AluOp::Sub, AluWidth::W64)
        }
        BpfInsn::SubReg { dst, src } => {
            concrete_alu_reg(pc, state, *dst, *src, AluOp::Sub, AluWidth::W64)
        }
        BpfInsn::AndImm { dst, imm } => {
            concrete_alu_imm(pc, state, *dst, *imm, AluOp::And, AluWidth::W64)
        }
        BpfInsn::AndReg { dst, src } => {
            concrete_alu_reg(pc, state, *dst, *src, AluOp::And, AluWidth::W64)
        }
        BpfInsn::OrImm { dst, imm } => {
            concrete_alu_imm(pc, state, *dst, *imm, AluOp::Or, AluWidth::W64)
        }
        BpfInsn::OrReg { dst, src } => {
            concrete_alu_reg(pc, state, *dst, *src, AluOp::Or, AluWidth::W64)
        }
        BpfInsn::XorImm { dst, imm } => {
            concrete_alu_imm(pc, state, *dst, *imm, AluOp::Xor, AluWidth::W64)
        }
        BpfInsn::XorReg { dst, src } => {
            concrete_alu_reg(pc, state, *dst, *src, AluOp::Xor, AluWidth::W64)
        }
        BpfInsn::LshImm { dst, imm } => {
            concrete_alu_imm(pc, state, *dst, *imm, AluOp::Lsh, AluWidth::W64)
        }
        BpfInsn::LshReg { dst, src } => {
            concrete_alu_reg(pc, state, *dst, *src, AluOp::Lsh, AluWidth::W64)
        }
        BpfInsn::RshImm { dst, imm } => {
            concrete_alu_imm(pc, state, *dst, *imm, AluOp::Rsh, AluWidth::W64)
        }
        BpfInsn::RshReg { dst, src } => {
            concrete_alu_reg(pc, state, *dst, *src, AluOp::Rsh, AluWidth::W64)
        }
        BpfInsn::ArshImm { dst, imm } => {
            concrete_alu_imm(pc, state, *dst, *imm, AluOp::Arsh, AluWidth::W64)
        }
        BpfInsn::ArshReg { dst, src } => {
            concrete_alu_reg(pc, state, *dst, *src, AluOp::Arsh, AluWidth::W64)
        }
        // ALU32 (#39): the same operations, truncating and zero-extending
        BpfInsn::Add32Imm { dst, imm } => {
            concrete_alu_imm(pc, state, *dst, *imm, AluOp::Add, AluWidth::W32)
        }
        BpfInsn::Add32Reg { dst, src } => {
            concrete_alu_reg(pc, state, *dst, *src, AluOp::Add, AluWidth::W32)
        }
        BpfInsn::Sub32Imm { dst, imm } => {
            concrete_alu_imm(pc, state, *dst, *imm, AluOp::Sub, AluWidth::W32)
        }
        BpfInsn::Sub32Reg { dst, src } => {
            concrete_alu_reg(pc, state, *dst, *src, AluOp::Sub, AluWidth::W32)
        }
        BpfInsn::And32Imm { dst, imm } => {
            concrete_alu_imm(pc, state, *dst, *imm, AluOp::And, AluWidth::W32)
        }
        BpfInsn::And32Reg { dst, src } => {
            concrete_alu_reg(pc, state, *dst, *src, AluOp::And, AluWidth::W32)
        }
        BpfInsn::Or32Imm { dst, imm } => {
            concrete_alu_imm(pc, state, *dst, *imm, AluOp::Or, AluWidth::W32)
        }
        BpfInsn::Or32Reg { dst, src } => {
            concrete_alu_reg(pc, state, *dst, *src, AluOp::Or, AluWidth::W32)
        }
        BpfInsn::Xor32Imm { dst, imm } => {
            concrete_alu_imm(pc, state, *dst, *imm, AluOp::Xor, AluWidth::W32)
        }
        BpfInsn::Xor32Reg { dst, src } => {
            concrete_alu_reg(pc, state, *dst, *src, AluOp::Xor, AluWidth::W32)
        }
        BpfInsn::Lsh32Imm { dst, imm } => {
            concrete_alu_imm(pc, state, *dst, *imm, AluOp::Lsh, AluWidth::W32)
        }
        BpfInsn::Lsh32Reg { dst, src } => {
            concrete_alu_reg(pc, state, *dst, *src, AluOp::Lsh, AluWidth::W32)
        }
        BpfInsn::Rsh32Imm { dst, imm } => {
            concrete_alu_imm(pc, state, *dst, *imm, AluOp::Rsh, AluWidth::W32)
        }
        BpfInsn::Rsh32Reg { dst, src } => {
            concrete_alu_reg(pc, state, *dst, *src, AluOp::Rsh, AluWidth::W32)
        }
        BpfInsn::Arsh32Imm { dst, imm } => {
            concrete_alu_imm(pc, state, *dst, *imm, AluOp::Arsh, AluWidth::W32)
        }
        BpfInsn::Arsh32Reg { dst, src } => {
            concrete_alu_reg(pc, state, *dst, *src, AluOp::Arsh, AluWidth::W32)
        }
        // ALU64 MUL with the HMUL selector (#132): exact high half
        BpfInsn::MulImm { dst, imm, high } => concrete_mul_high(pc, state, *dst, Some(*imm), high),
        BpfInsn::MulReg { dst, src, high } => concrete_mul_high_reg(pc, state, *dst, *src, *high),
        BpfInsn::DivImm { dst, imm } => {
            concrete_alu_imm(pc, state, *dst, *imm, AluOp::Div, AluWidth::W64)
        }
        BpfInsn::DivReg { dst, src } => {
            concrete_alu_reg(pc, state, *dst, *src, AluOp::Div, AluWidth::W64)
        }
        BpfInsn::ModImm { dst, imm } => {
            concrete_alu_imm(pc, state, *dst, *imm, AluOp::Mod, AluWidth::W64)
        }
        BpfInsn::ModReg { dst, src } => {
            concrete_alu_reg(pc, state, *dst, *src, AluOp::Mod, AluWidth::W64)
        }
        BpfInsn::Neg { dst } => concrete_neg(pc, state, *dst, AluWidth::W64),
        BpfInsn::Mul32Imm { dst, imm } => {
            concrete_alu_imm(pc, state, *dst, *imm, AluOp::Mul, AluWidth::W32)
        }
        BpfInsn::Mul32Reg { dst, src } => {
            concrete_alu_reg(pc, state, *dst, *src, AluOp::Mul, AluWidth::W32)
        }
        BpfInsn::Div32Imm { dst, imm } => {
            concrete_alu_imm(pc, state, *dst, *imm, AluOp::Div, AluWidth::W32)
        }
        BpfInsn::Div32Reg { dst, src } => {
            concrete_alu_reg(pc, state, *dst, *src, AluOp::Div, AluWidth::W32)
        }
        BpfInsn::Mod32Imm { dst, imm } => {
            concrete_alu_imm(pc, state, *dst, *imm, AluOp::Mod, AluWidth::W32)
        }
        BpfInsn::Mod32Reg { dst, src } => {
            concrete_alu_reg(pc, state, *dst, *src, AluOp::Mod, AluWidth::W32)
        }
        BpfInsn::Neg32 { dst } => concrete_neg(pc, state, *dst, AluWidth::W32),
        // ldimm64 (#89): a plain 64-bit constant
        BpfInsn::LdImm64 { dst, imm } => {
            check_concrete_reg(pc, *dst)?;
            let mut next = *state;
            next.regs[*dst as usize] = Some(ConcreteValue::Scalar(*imm));
            Ok(next)
        }
        // BPF_PSEUDO_MAP_FD / BPF_PSEUDO_MAP_VALUE (#89): a map pointer
        // at the fd's region base, a map value pointer at base + offset
        BpfInsn::LdMapFd { dst, fd, .. } => {
            check_concrete_reg(pc, *dst)?;
            let mut next = *state;
            next.regs[*dst as usize] = Some(ConcreteValue::MapPtr {
                fd: *fd,
                index: None,
                offset: 0,
            });
            Ok(next)
        }
        BpfInsn::LdMapValue {
            dst, fd, offset, ..
        } => {
            check_concrete_reg(pc, *dst)?;
            let mut next = *state;
            next.regs[*dst as usize] = Some(ConcreteValue::MapPtr {
                fd: *fd,
                index: Some(0),
                offset: *offset as i64,
            });
            Ok(next)
        }
        // BPF_PSEUDO_FUNC: the concrete counterpart of the abstract
        // PtrToFunc (the callee identity only)
        BpfInsn::LdPseudoFunc { dst, offset } => {
            check_concrete_reg(pc, *dst)?;
            let target = crate::cfg::call_target(pc, *offset);
            if !(0..=u32::MAX as i64).contains(&target) {
                return Err(ConcreteFailure::InternalError { pc });
            }
            let mut next = *state;
            next.regs[*dst as usize] = Some(ConcreteValue::FuncPtr {
                subprog_pc: target as u32,
            });
            Ok(next)
        }
        // the second slot of an ldimm64 is transparent
        BpfInsn::LdImm64Second { .. } => Ok(*state),
        // [base + off] = rY → spill the value and its pointer kind
        // (#30); the base must be a stack pointer and the access is
        // validated at access time (#87)
        BpfInsn::StMem {
            src,
            base,
            offset,
            size,
        } => {
            let base_value = read_concrete_reg(pc, state, *base)?;
            // a context store: the program type's writable table decides
            // (#195); the source register is read (initialization) and the
            // ctx pointer register is unchanged
            if let ConcreteValue::CtxPtr(addr) = base_value {
                let _ = read_concrete_reg(pc, state, *src)?;
                let off = (addr.wrapping_sub(CTX_BASE) as i64 + *offset as i64) as i32;
                return match crate::ctx::write(state.prog_type, off, size.bytes() as u32) {
                    Ok(()) => Ok(*state),
                    Err(crate::ctx::CtxError::Misaligned) => {
                        Err(ConcreteFailure::MisalignedCtxAccess {
                            pc,
                            off,
                            size: size.bytes() as u32,
                        })
                    }
                    Err(crate::ctx::CtxError::Invalid) => Err(ConcreteFailure::InvalidCtxAccess {
                        pc,
                        off,
                        size: size.bytes() as u32,
                    }),
                    Err(crate::ctx::CtxError::Unmodeled(field)) => {
                        Err(ConcreteFailure::CtxStoreUnsupported { pc, field })
                    }
                };
            }
            let frameno = stack_ptr_frameno(pc, *base, base_value)?;
            let offset = stack_ptr_access_offset(pc, *base, base_value, *offset as i32)?;
            let (slot, in_slot) = concrete_stack_range(pc, offset, size.bytes())?;
            // A privileged kernel allows spilling an uninitialized
            // register (verifier/jump.c: `.result = ACCEPT`): the covered
            // bytes stay uninitialized, so the slot becomes unknown here
            // and a later load from it is still an error (#158).
            let Some(value) = state.regs[*src as usize] else {
                let mut next = *state;
                let stack = concrete_frame_stack_mut(&mut next, frameno);
                stack[slot] = None;
                return Ok(next);
            };
            let mut next = *state;
            concrete_merge(&mut next, frameno, slot, in_slot, size.bytes(), value);
            Ok(next)
        }
        // [base + off] = imm → store an immediate (#100)
        BpfInsn::StMemImm {
            imm,
            base,
            offset,
            size,
        } => {
            let base_value = read_concrete_reg(pc, state, *base)?;
            if let ConcreteValue::CtxPtr(addr) = base_value {
                let off = (addr.wrapping_sub(CTX_BASE) as i64 + *offset as i64) as i32;
                return match crate::ctx::write(state.prog_type, off, size.bytes() as u32) {
                    Ok(()) => Ok(*state),
                    Err(crate::ctx::CtxError::Misaligned) => {
                        Err(ConcreteFailure::MisalignedCtxAccess {
                            pc,
                            off,
                            size: size.bytes() as u32,
                        })
                    }
                    Err(crate::ctx::CtxError::Invalid) => Err(ConcreteFailure::InvalidCtxAccess {
                        pc,
                        off,
                        size: size.bytes() as u32,
                    }),
                    Err(crate::ctx::CtxError::Unmodeled(field)) => {
                        Err(ConcreteFailure::CtxStoreUnsupported { pc, field })
                    }
                };
            }
            let frameno = stack_ptr_frameno(pc, *base, base_value)?;
            let offset = stack_ptr_access_offset(pc, *base, base_value, *offset as i32)?;
            let (slot, in_slot) = concrete_stack_range(pc, offset, size.bytes())?;
            let mut next = *state;
            concrete_merge(
                &mut next,
                frameno,
                slot,
                in_slot,
                size.bytes(),
                ConcreteValue::Scalar(*imm as i64 as u64),
            );
            Ok(next)
        }
        // rX = [base + off] → load the covered bytes; a slot must have
        // been written before it is read (write-before-read, #18). The
        // value and its pointer kind are restored for full-slot loads
        // (#30); partial loads extract and extend (#100).
        BpfInsn::LdMem {
            dst,
            base,
            offset,
            size,
            sign_extend,
        } => {
            check_concrete_reg(pc, *dst)?;
            let base_value = read_concrete_reg(pc, state, *base)?;
            // a context read: the program type's table decides (#135)
            if let ConcreteValue::CtxPtr(addr) = base_value {
                let off = (addr.wrapping_sub(CTX_BASE) as i64 + *offset as i64) as i32;
                return match crate::ctx::read(state.prog_type, off, size.bytes() as u32) {
                    Ok(crate::ctx::CtxAccess::Scalar) => {
                        let mut next = *state;
                        // the concrete value of a ctx field is unknown;
                        // zero is a valid representative inside the
                        // abstract interval
                        next.regs[*dst as usize] = Some(ConcreteValue::Scalar(0));
                        Ok(next)
                    }
                    Ok(crate::ctx::CtxAccess::Pointer(field))
                    | Err(crate::ctx::CtxError::Unmodeled(field)) => {
                        Err(ConcreteFailure::CtxReadUnsupported { pc, field })
                    }
                    Err(crate::ctx::CtxError::Invalid) | Err(crate::ctx::CtxError::Misaligned) => {
                        Err(ConcreteFailure::InvalidCtxAccess {
                            pc,
                            off,
                            size: size.bytes() as u32,
                        })
                    }
                };
            }
            let frameno = stack_ptr_frameno(pc, *base, base_value)?;
            let offset = stack_ptr_access_offset(pc, *base, base_value, *offset as i32)?;
            let (slot, in_slot) = concrete_stack_range(pc, offset, size.bytes())?;
            let stack = concrete_frame_stack(state, frameno);
            let value = match stack[slot] {
                None => {
                    return Err(ConcreteFailure::UninitializedStackRead { pc, offset });
                }
                Some(value) => value,
            };
            let mut next = *state;
            next.regs[*dst as usize] =
                Some(concrete_extract(value, in_slot, size.bytes(), *sign_extend));
            Ok(next)
        }
    }
}

// ── Concrete path exploration (#51) ────────────────────────────────────────

/// Exploration bounds, mirroring `VerifierLimits` (#32/#46). Exceeding
/// any of them marks the run inconclusive — concrete exploration cannot
/// prove non-termination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ConcreteLimits {
    /// Maximum number of distinct (pc, state) pairs analyzed.
    pub(crate) max_states: usize,
    /// Maximum number of worklist steps (states popped).
    pub(crate) max_steps: usize,
    /// Maximum number of distinct re-visits of one loop head: a head
    /// that keeps producing new states is not converging. Mirrors the
    /// abstract loop budget, so accepted programs terminate before it.
    pub(crate) max_loop_iterations: usize,
    /// The program type of the run (#135): selects the context model.
    pub(crate) prog_type: crate::prog_type::ProgType,
    /// The modeled kernel `nr_cpu_ids` (#203): bounds the
    /// `bpf_get_smp_processor_id` (helper 8) return to
    /// `[0, nr_cpu_ids - 1]`.
    pub(crate) nr_cpu_ids: u32,
}

impl Default for ConcreteLimits {
    fn default() -> Self {
        Self {
            max_states: 1024,
            max_steps: 100_000,
            max_loop_iterations: 256,
            prog_type: crate::prog_type::ProgType::SocketFilter,
            nr_cpu_ids: crate::env::DEFAULT_NR_CPU_IDS,
        }
    }
}

/// The state at a reached `exit` (the exit pc plus the full state,
/// including `R0`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ConcreteOutcome {
    pub(crate) pc: u32,
    pub(crate) state: ConcreteState,
}

/// The result of a concrete exploration: every distinct visited state
/// (in visit order, for the coverage checker #52) plus the exit
/// outcomes. `inconclusive` means an exploration budget was hit — the
/// run proves nothing (non-terminating loop candidate). `no_exit`
/// means the exploration finished without reaching any exit and
/// without a budget hit — every path is a deduplicated (non-
/// converging) loop, i.e. the program never terminates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ConcreteRun {
    pub(crate) visited: Vec<(u32, ConcreteState)>,
    pub(crate) outcomes: Vec<ConcreteOutcome>,
    pub(crate) inconclusive: bool,
    pub(crate) no_exit: bool,
}

/// Explore a program with the default limits (no maps). `loop_heads`
/// are the targets of back edges from the structural pass.
#[cfg_attr(not(test), allow(dead_code))] // used by tests
pub(crate) fn run_concrete(
    program: &[BpfInsn],
    loop_heads: &[u32],
) -> Result<ConcreteRun, ConcreteFailure> {
    run_concrete_with_limits(program, loop_heads, &ConcreteLimits::default())
}

/// `run_concrete` with explicit exploration limits (no maps).
///
/// Mirrors `verify_mini_with_limits`: a worklist of `(pc, state)` pairs,
/// processed LIFO. Concrete states are exact, so deduplication is state
/// equality (the abstract side uses subsumption); a deterministic loop
/// converges by reaching its exit, and a loop that never converges hits
/// the loop-head budget → inconclusive.
#[cfg_attr(not(test), allow(dead_code))] // used by tests
pub(crate) fn run_concrete_with_limits(
    program: &[BpfInsn],
    loop_heads: &[u32],
    limits: &ConcreteLimits,
) -> Result<ConcreteRun, ConcreteFailure> {
    run_concrete_with_maps(program, loop_heads, limits, &HashMap::new())
}

/// `run_concrete_with_limits` with the map registry (#89). Map values
/// live in a per-run memory; ARRAY values are zero-initialized.
///
/// The recorded visited states are cleaned with their pc's liveness
/// masks (like the abstract side's coverage states, #97): dead
/// registers and dead stack slots are dropped, so the abstract↔concrete
/// coverage containment holds after the abstract side started cleaning
/// its stored states the same way.
pub(crate) fn run_concrete_with_maps(
    program: &[BpfInsn],
    loop_heads: &[u32],
    limits: &ConcreteLimits,
    maps: &HashMap<u32, MapInfo>,
) -> Result<ConcreteRun, ConcreteFailure> {
    if let Some(violation) = crate::cfg::unwind_placement_violation(program) {
        return Err(ConcreteFailure::InvalidUnwind {
            pc: violation.pc(),
            message: violation.message(),
        });
    }
    let liveness = analyze(program);
    let mut mem = MapMem::default();
    let mut worklist = vec![(
        0u32,
        ConcreteState::initial_with_env(limits.prog_type, limits.nr_cpu_ids),
    )];
    // states already visited at each pc, for exact-state deduplication
    let mut visited: HashMap<u32, Vec<ConcreteState>> = HashMap::new();
    // visit order of the distinct states — the input of #52 (cleaned
    // with the pc's liveness, mirroring the abstract coverage states)
    let mut visited_order: Vec<(u32, ConcreteState)> = Vec::new();
    // distinct re-visits per loop head (#46): exceeding the budget means
    // the loop never converges → inconclusive (concrete cannot prove
    // non-termination, so this is not a REJECT)
    let mut loop_iters: HashMap<u32, usize> = HashMap::new();
    let mut outcomes: Vec<ConcreteOutcome> = Vec::new();
    let mut steps = 0usize;
    let mut explored = 0usize;

    while let Some((pc, state)) = worklist.pop() {
        // worklist bound: every pop counts, even skipped ones
        steps += 1;
        if steps > limits.max_steps {
            return Ok(ConcreteRun {
                visited: visited_order,
                outcomes,
                inconclusive: true,
                no_exit: false,
            });
        }

        // skip states already visited at this pc (exact equality)
        let seen = visited.entry(pc).or_default();
        if seen.contains(&state) {
            continue;
        }
        seen.push(state);
        // record the state cleaned with its pc's liveness (the abstract
        // side records its coverage states the same way, #97)
        let mut cleaned = state;
        clean_concrete_state(&mut cleaned, pc, &liveness);
        visited_order.push((pc, cleaned));

        // loop-head budget: a head that keeps producing new states is
        // not converging
        if loop_heads.contains(&pc) {
            let iters = loop_iters.entry(pc).or_insert(0);
            *iters += 1;
            if *iters > limits.max_loop_iterations {
                return Ok(ConcreteRun {
                    visited: visited_order,
                    outcomes,
                    inconclusive: true,
                    no_exit: false,
                });
            }
        }
        explored += 1;
        if explored > limits.max_states {
            return Ok(ConcreteRun {
                visited: visited_order,
                outcomes,
                inconclusive: true,
                no_exit: false,
            });
        }

        let insn = program
            .get(pc as usize)
            .ok_or(ConcreteFailure::InternalError { pc })?;

        // An unwinding state may only run an unwind_goto; elsewhere
        // the frame unwinds in turn (#169). In the main program the
        // implicit landing pad ends the path like an exit.
        if state.unwound && !matches!(insn, BpfInsn::UnwindGoto { .. }) {
            if state.curframe > 0 {
                let return_pc = state.ret_pc;
                let mut returned = state;
                returned.return_from_subprog();
                returned.unwound = true;
                worklist.push((return_pc, returned));
                continue;
            }
            read_concrete_reg(pc, &state, 0)
                .map_err(|_| ConcreteFailure::UninitializedRead { pc, reg: 0 })?;
            if !outcomes.iter().any(|o| o.state == state) {
                outcomes.push(ConcreteOutcome { pc, state });
            }
            continue;
        }

        // A subprogram's exit returns to the caller (#100); an
        // unwind_exit marks the caller state as unwound (#169). The
        // outermost exit ends the path (R0 must hold a valid value
        // there — mirror of the abstract "r0 is uninitialized at
        // exit"). Like the kernel (process_bpf_exit_full), a NESTED
        // exit runs no R0 init check — only the outermost exit
        // requires R0 (mseed-202608161-1098: subprog never writes R0,
        // kernel accepts). A returned stack pointer is not rejected either:
        // hide_returned_stack_ptrs hides it from the caller, which
        // `return_from_subprog` models as an uninitialized R0 (#228).
        let is_exit = matches!(insn, BpfInsn::Exit | BpfInsn::UnwindExit);
        if is_exit {
            if state.curframe > 0 {
                let return_pc = state.ret_pc;
                let mut returned = state;
                returned.return_from_subprog();
                if matches!(insn, BpfInsn::UnwindExit) {
                    returned.unwound = true;
                }
                worklist.push((return_pc, returned));
                continue;
            }
            read_concrete_reg(pc, &state, 0)
                .map_err(|_| ConcreteFailure::UninitializedRead { pc, reg: 0 })?;
            // deduplicate identical exit states (e.g. converging seeds)
            if !outcomes.iter().any(|o| o.state == state) {
                outcomes.push(ConcreteOutcome { pc, state });
            }
            continue;
        }

        for (next_pc, next_state) in concrete_successors(pc, insn, &state, maps, &mut mem)? {
            worklist.push((next_pc, next_state));
        }
    }
    // The worklist is empty: every path either exited or converged into
    // a deduplicated loop. With no exit outcome the program never
    // terminates (the kernel rejects such programs as infinite loops).
    let no_exit = outcomes.is_empty();
    Ok(ConcreteRun {
        visited: visited_order,
        outcomes,
        inconclusive: false,
        no_exit,
    })
}

/// Expand the successors of one instruction, mirroring the abstract
/// `successors()`: terminal, jumps and compares are expanded here;
/// everything else falls through via `concrete_step`. Map-value
/// accesses and map helpers need the registry and the map memory, so
/// they are expanded here too (#89).
fn concrete_successors(
    pc: u32,
    insn: &BpfInsn,
    state: &ConcreteState,
    maps: &HashMap<u32, MapInfo>,
    mem: &mut MapMem,
) -> Result<Vec<(u32, ConcreteState)>, ConcreteFailure> {
    match insn {
        // a subprogram's exit returns to the caller (#100)
        BpfInsn::Exit => {
            if state.curframe == 0 {
                Ok(vec![])
            } else {
                let mut returned = *state;
                returned.return_from_subprog();
                Ok(vec![(pc + 1, returned)])
            }
        }
        // an unwind_exit is expanded by the explorer like Exit (the
        // frame return and unwind bit live there)
        BpfInsn::UnwindExit => Ok(vec![]),
        BpfInsn::UnwindGoto { offset } => {
            if state.unwound {
                let mut cleared = *state;
                cleared.unwound = false;
                Ok(vec![(branch_target(pc, *offset), cleared)])
            } else {
                Ok(vec![(pc + 1, *state)])
            }
        }
        BpfInsn::CallSub { offset } => {
            let mut callee = *state;
            callee.call_subprog(pc + 1)?;
            Ok(vec![(call_branch_target(pc, *offset), callee)])
        }
        BpfInsn::CallKfunc { .. } => Err(ConcreteFailure::UnsupportedKfunc { pc }),
        BpfInsn::Jmp { offset } => Ok(vec![(branch_target(pc, *offset), *state)]),
        BpfInsn::Jeq { dst, src, offset } => {
            concrete_cond(pc, *dst, *src, *offset, CondOp::Eq, state)
        }
        BpfInsn::Jne { dst, src, offset } => {
            concrete_cond(pc, *dst, *src, *offset, CondOp::Ne, state)
        }
        BpfInsn::Jgt { dst, src, offset } => {
            concrete_cond(pc, *dst, *src, *offset, CondOp::Ugt, state)
        }
        BpfInsn::Jge { dst, src, offset } => {
            concrete_cond(pc, *dst, *src, *offset, CondOp::Uge, state)
        }
        BpfInsn::Jlt { dst, src, offset } => {
            concrete_cond(pc, *dst, *src, *offset, CondOp::Ult, state)
        }
        BpfInsn::Jle { dst, src, offset } => {
            concrete_cond(pc, *dst, *src, *offset, CondOp::Ule, state)
        }
        BpfInsn::Jsgt { dst, src, offset } => {
            concrete_cond(pc, *dst, *src, *offset, CondOp::Sgt, state)
        }
        BpfInsn::Jsge { dst, src, offset } => {
            concrete_cond(pc, *dst, *src, *offset, CondOp::Sge, state)
        }
        BpfInsn::Jslt { dst, src, offset } => {
            concrete_cond(pc, *dst, *src, *offset, CondOp::Slt, state)
        }
        BpfInsn::Jsle { dst, src, offset } => {
            concrete_cond(pc, *dst, *src, *offset, CondOp::Sle, state)
        }
        BpfInsn::JeqImm { dst, imm, offset } => {
            concrete_cond_imm(pc, *dst, *imm, *offset, CondOp::Eq, state)
        }
        BpfInsn::JneImm { dst, imm, offset } => {
            concrete_cond_imm(pc, *dst, *imm, *offset, CondOp::Ne, state)
        }
        BpfInsn::JgtImm { dst, imm, offset } => {
            concrete_cond_imm(pc, *dst, *imm, *offset, CondOp::Ugt, state)
        }
        BpfInsn::JgeImm { dst, imm, offset } => {
            concrete_cond_imm(pc, *dst, *imm, *offset, CondOp::Uge, state)
        }
        BpfInsn::JltImm { dst, imm, offset } => {
            concrete_cond_imm(pc, *dst, *imm, *offset, CondOp::Ult, state)
        }
        BpfInsn::JleImm { dst, imm, offset } => {
            concrete_cond_imm(pc, *dst, *imm, *offset, CondOp::Ule, state)
        }
        BpfInsn::JsgtImm { dst, imm, offset } => {
            concrete_cond_imm(pc, *dst, *imm, *offset, CondOp::Sgt, state)
        }
        BpfInsn::JsgeImm { dst, imm, offset } => {
            concrete_cond_imm(pc, *dst, *imm, *offset, CondOp::Sge, state)
        }
        BpfInsn::JsltImm { dst, imm, offset } => {
            concrete_cond_imm(pc, *dst, *imm, *offset, CondOp::Slt, state)
        }
        BpfInsn::JsleImm { dst, imm, offset } => {
            concrete_cond_imm(pc, *dst, *imm, *offset, CondOp::Sle, state)
        }
        // JSET / BPF_JMP32 (#136): exact on concrete values
        BpfInsn::Jset { dst, src, offset } => {
            let d = read_concrete_reg(pc, state, *dst)?;
            let s = read_concrete_reg(pc, state, *src)?;
            let (ConcreteValue::Scalar(d), ConcreteValue::Scalar(s)) = (d, s) else {
                return Err(ConcreteFailure::InvalidComparison {
                    pc,
                    dst: *dst,
                    src: *src,
                });
            };
            Ok(vec![if (d & s) != 0 {
                (branch_target(pc, *offset), *state)
            } else {
                (pc + 1, *state)
            }])
        }
        BpfInsn::JsetImm { dst, imm, offset } => {
            let d = read_concrete_reg(pc, state, *dst)?;
            let ConcreteValue::Scalar(d) = d else {
                return Err(ConcreteFailure::InvalidComparisonImm { pc, dst: *dst });
            };
            Ok(vec![if (d & (*imm as i64 as u64)) != 0 {
                (branch_target(pc, *offset), *state)
            } else {
                (pc + 1, *state)
            }])
        }
        BpfInsn::Jmp32 {
            dst,
            src,
            imm,
            offset,
            op,
        } => {
            let d = read_concrete_reg(pc, state, *dst)?;
            let ConcreteValue::Scalar(d) = d else {
                return Err(ConcreteFailure::InvalidComparisonImm { pc, dst: *dst });
            };
            let s = match (src, imm) {
                (Some(src), _) => {
                    let v = read_concrete_reg(pc, state, *src)?;
                    let ConcreteValue::Scalar(v) = v else {
                        return Err(ConcreteFailure::InvalidComparison {
                            pc,
                            dst: *dst,
                            src: *src,
                        });
                    };
                    v as u32
                }
                (_, Some(imm)) => *imm as u32,
                _ => unreachable!("a JMP32 carries one operand"),
            };
            let d = d as u32;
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
            Ok(vec![if taken {
                (branch_target(pc, *offset), *state)
            } else {
                (pc + 1, *state)
            }])
        }
        BpfInsn::Call { imm } => {
            if matches!(*imm, 1..=3) {
                concrete_map_call(pc, *imm, state, maps, mem)
            } else {
                concrete_call(pc, *imm, state)
            }
        }
        // ldimm64 map forms and map-value accesses (the state decides
        // whether a base is a map pointer)
        BpfInsn::LdMapFd { dst, fd, .. } => {
            let mut next = *state;
            next.regs[*dst as usize] = Some(ConcreteValue::MapPtr {
                fd: *fd,
                index: None,
                offset: 0,
            });
            Ok(vec![(pc + 1, next)])
        }
        BpfInsn::LdMapValue {
            dst, fd, offset, ..
        } => {
            let mut next = *state;
            next.regs[*dst as usize] = Some(ConcreteValue::MapPtr {
                fd: *fd,
                index: Some(0),
                offset: *offset as i64,
            });
            Ok(vec![(pc + 1, next)])
        }
        BpfInsn::LdMem {
            dst,
            base,
            offset,
            size,
            sign_extend,
        } => {
            if let Some(ConcreteValue::MapPtr { .. }) = state.regs[*base as usize] {
                concrete_map_access(
                    pc,
                    MapAccess::Load {
                        dst: *dst,
                        sign_extend: *sign_extend,
                    },
                    *base,
                    *offset,
                    size.bytes(),
                    state,
                    maps,
                    mem,
                )
            } else {
                Ok(vec![(pc + 1, concrete_step(pc, state, insn)?)])
            }
        }
        BpfInsn::StMem {
            src,
            base,
            offset,
            size,
        } => {
            if let Some(ConcreteValue::MapPtr { .. }) = state.regs[*base as usize] {
                concrete_map_access(
                    pc,
                    MapAccess::Store { src: *src },
                    *base,
                    *offset,
                    size.bytes(),
                    state,
                    maps,
                    mem,
                )
            } else {
                Ok(vec![(pc + 1, concrete_step(pc, state, insn)?)])
            }
        }
        BpfInsn::StMemImm {
            imm,
            base,
            offset,
            size,
        } => {
            if let Some(ConcreteValue::MapPtr { .. }) = state.regs[*base as usize] {
                concrete_map_access(
                    pc,
                    MapAccess::StoreImm { imm: *imm },
                    *base,
                    *offset,
                    size.bytes(),
                    state,
                    maps,
                    mem,
                )
            } else {
                Ok(vec![(pc + 1, concrete_step(pc, state, insn)?)])
            }
        }
        // everything else falls through via concrete_step()
        _ => Ok(vec![(pc + 1, concrete_step(pc, state, insn)?)]),
    }
}

/// Evaluate a conditional branch on the exact concrete values.
///
/// Deterministic: exactly one successor is produced, the taken or the
/// fall-through side. Same-kind pointers may be compared for equality
/// only; pointer ordering and mixed-type comparisons are rejected,
/// mirroring the abstract `cond_branch`.
fn concrete_cond(
    pc: u32,
    dst: u8,
    src: u8,
    offset: i16,
    op: CondOp,
    state: &ConcreteState,
) -> Result<Vec<(u32, ConcreteState)>, ConcreteFailure> {
    let dst_value = read_concrete_reg(pc, state, dst)?;
    let src_value = read_concrete_reg(pc, state, src)?;
    let taken = match (dst_value, src_value) {
        (ConcreteValue::Scalar(d), ConcreteValue::Scalar(s)) => match op {
            CondOp::Eq => d == s,
            CondOp::Ne => d != s,
            CondOp::Ugt => d > s,
            CondOp::Uge => d >= s,
            CondOp::Ult => d < s,
            CondOp::Ule => d <= s,
            CondOp::Sgt => (d as i64) > (s as i64),
            CondOp::Sge => (d as i64) >= (s as i64),
            CondOp::Slt => (d as i64) < (s as i64),
            CondOp::Sle => (d as i64) <= (s as i64),
        },
        // same-kind pointers: equality comparisons only
        (ConcreteValue::StackPtr { addr: d, .. }, ConcreteValue::StackPtr { addr: s, .. })
        | (ConcreteValue::CtxPtr(d), ConcreteValue::CtxPtr(s))
        | (ConcreteValue::MemPtr(d), ConcreteValue::MemPtr(s)) => match op {
            CondOp::Eq => d == s,
            CondOp::Ne => d != s,
            _ => return Err(ConcreteFailure::InvalidComparison { pc, dst, src }),
        },
        (ConcreteValue::FuncPtr { subprog_pc: d }, ConcreteValue::FuncPtr { subprog_pc: s }) => {
            match op {
                CondOp::Eq => d == s,
                CondOp::Ne => d != s,
                _ => return Err(ConcreteFailure::InvalidComparison { pc, dst, src }),
            }
        }
        (a @ ConcreteValue::MapPtr { .. }, b @ ConcreteValue::MapPtr { .. }) => match op {
            CondOp::Eq => a == b,
            CondOp::Ne => a != b,
            _ => return Err(ConcreteFailure::InvalidComparison { pc, dst, src }),
        },
        // a NULL map value / mem pointer is the scalar 0 (the abstract
        // null refinement) — equality against 0 is decidable
        (ConcreteValue::MapPtr { .. }, ConcreteValue::Scalar(0))
        | (ConcreteValue::Scalar(0), ConcreteValue::MapPtr { .. })
        | (ConcreteValue::MemPtr(_), ConcreteValue::Scalar(0))
        | (ConcreteValue::Scalar(0), ConcreteValue::MemPtr(_)) => match op {
            CondOp::Eq => false,
            CondOp::Ne => true,
            _ => return Err(ConcreteFailure::InvalidComparison { pc, dst, src }),
        },
        // a pointer compared with a scalar (or two different pointer
        // kinds) is a privileged comparison — the kernel allows it for
        // loaders with allow_ptr_leaks and rejects it unprivileged with
        // "R%d pointer comparison prohibited" (verifier/jump.c). The
        // witness execution compares the model addresses (bits), which
        // keeps the branch deterministic; it is evidence, not a proof.
        (d, s) => {
            let (a, b) = (d.bits(), s.bits());
            match op {
                CondOp::Eq => a == b,
                CondOp::Ne => a != b,
                CondOp::Ugt => a > b,
                CondOp::Uge => a >= b,
                CondOp::Ult => a < b,
                CondOp::Ule => a <= b,
                CondOp::Sgt => (a as i64) > (b as i64),
                CondOp::Sge => (a as i64) >= (b as i64),
                CondOp::Slt => (a as i64) < (b as i64),
                CondOp::Sle => (a as i64) <= (b as i64),
            }
        }
    };
    let next_pc = if taken {
        branch_target(pc, offset)
    } else {
        pc + 1
    };
    Ok(vec![(next_pc, *state)])
}

/// Evaluate an immediate-form conditional branch (`BPF_J*_K`, #57) on
/// the exact concrete values: deterministic, exactly one successor.
/// The immediate is sign-extended to 64 bits, like the kernel's imm32
/// materialization of the constant source register.
fn concrete_cond_imm(
    pc: u32,
    dst: u8,
    imm: i32,
    offset: i16,
    op: CondOp,
    state: &ConcreteState,
) -> Result<Vec<(u32, ConcreteState)>, ConcreteFailure> {
    let dst_value = read_concrete_reg(pc, state, dst)?;
    let s = imm as i64 as u64;
    let taken = match dst_value {
        ConcreteValue::Scalar(d) => match op {
            CondOp::Eq => d == s,
            CondOp::Ne => d != s,
            CondOp::Ugt => d > s,
            CondOp::Uge => d >= s,
            CondOp::Ult => d < s,
            CondOp::Ule => d <= s,
            CondOp::Sgt => (d as i64) > (imm as i64),
            CondOp::Sge => (d as i64) >= (imm as i64),
            CondOp::Slt => (d as i64) < (imm as i64),
            CondOp::Sle => (d as i64) <= (imm as i64),
        },
        // a NULL map value / mem pointer is the scalar 0 — equality
        // against the constant 0 is decidable (#89, #101); other
        // pointer/immediate comparisons are never comparable
        ConcreteValue::MapPtr { .. } | ConcreteValue::MemPtr(_) if imm == 0 => match op {
            CondOp::Eq => false,
            CondOp::Ne => true,
            _ => return Err(ConcreteFailure::InvalidComparisonImm { pc, dst }),
        },
        // a pointer compared to an immediate is a privileged
        // comparison (allow_ptr_leaks): compare the model address, the
        // unprivileged kernel rejects it with "R%d pointer comparison
        // prohibited" (#143, #158)
        other => {
            let a = other.bits();
            match op {
                CondOp::Eq => a == s,
                CondOp::Ne => a != s,
                CondOp::Ugt => a > s,
                CondOp::Uge => a >= s,
                CondOp::Ult => a < s,
                CondOp::Ule => a <= s,
                CondOp::Sgt => (a as i64) > (imm as i64),
                CondOp::Sge => (a as i64) >= (imm as i64),
                CondOp::Slt => (a as i64) < (imm as i64),
                CondOp::Sle => (a as i64) <= (imm as i64),
            }
        }
    };
    let next_pc = if taken {
        branch_target(pc, offset)
    } else {
        pc + 1
    };
    Ok(vec![(next_pc, *state)])
}

/// Model a helper call: validate the arguments, clobber R1..R5, and
/// fork over the return seeds (the concrete counterpart of the abstract
/// return range).
fn concrete_call(
    pc: u32,
    imm: i32,
    state: &ConcreteState,
) -> Result<Vec<(u32, ConcreteState)>, ConcreteFailure> {
    // the immediate is the helper id (kernel convention); BPF-to-BPF
    // calls are rejected at decode time (issue #56)
    let helper = helper_prototype(imm).ok_or(ConcreteFailure::UnknownHelper { pc, imm })?;
    check_concrete_helper_args(pc, imm, helper, state)?;
    // argument registers are scratch — invalidated by the call (mirror
    // of the abstract step() Call)
    let mut base = *state;
    for reg in 1..=5 {
        base.regs[reg] = None;
    }
    let seeds = helper_return_seeds(pc, imm, helper.return_type, state.nr_cpu_ids)?;
    Ok(seeds
        .into_iter()
        .map(|seed| {
            let mut next = base;
            next.regs[0] = seed;
            (pc + 1, next)
        })
        .collect())
}

/// Validate R1..R5 against the helper's argument types, mirroring
/// `check_helper_args` (#28) on the concrete kinds. `PtrToMap` has no
/// concrete counterpart yet, so no actual kind can match it.
fn check_concrete_helper_args(
    pc: u32,
    id: i32,
    helper: &HelperPrototype,
    state: &ConcreteState,
) -> Result<(), ConcreteFailure> {
    for (i, expected) in helper.args.iter().enumerate() {
        let reg = (i + 1) as u8; // R1..R5
        let actual = read_concrete_reg(pc, state, reg)?;
        let ok = matches!(
            (expected, actual),
            (ArgType::PtrToStack, ConcreteValue::StackPtr { .. })
                | (ArgType::Scalar, ConcreteValue::Scalar(_))
                | (ArgType::PtrToMap, ConcreteValue::MapPtr { index: None, .. })
                | (ArgType::PtrToMem, ConcreteValue::MemPtr(_))
                | (ArgType::PtrToDynptr, ConcreteValue::StackPtr { .. })
                | (
                    ArgType::PtrToMapValue,
                    ConcreteValue::MapPtr { index: Some(_), .. }
                )
        );
        if ok {
            continue;
        }
        // The kernel's `check_helper_mem_access` default branch accepts a
        // constant NULL pointer for an `ARG_MEM_SIZE_OR_ZERO` memory argument
        // whose size argument is the constant 0 (#233).
        if let Some((mem_arg, size_arg)) = mem_size_or_zero_args(id)
            && mem_arg == i
            && matches!(
                expected,
                ArgType::PtrToStack | ArgType::PtrToMem | ArgType::PtrToMapValue
            )
            && matches!(actual, ConcreteValue::Scalar(0))
            && matches!(state.regs[size_arg + 1], Some(ConcreteValue::Scalar(0)))
        {
            continue;
        }
        return Err(ConcreteFailure::HelperArgMismatch { pc, arg: reg });
    }
    Ok(())
}

/// Model a map helper call (#89): `map_lookup_elem` forks over the
/// value pointer / NULL (the key's concrete value selects the entry;
/// out-of-range keys yield NULL), `map_update_elem` writes the value
/// buffer into the map memory and returns 0, and `map_delete_elem`
/// (#171) validates the map/key arguments and forks over the default
/// unknown-scalar return seeds (kernel RET_INTEGER; only ARRAY maps
/// exist in the concrete map model, so there is no per-entry state to
/// remove).
fn concrete_map_call(
    pc: u32,
    imm: i32,
    state: &ConcreteState,
    maps: &HashMap<u32, MapInfo>,
    mem: &mut MapMem,
) -> Result<Vec<(u32, ConcreteState)>, ConcreteFailure> {
    // R1 must name a registered map object, not a map-value pointer.
    let Some(ConcreteValue::MapPtr {
        fd,
        index: None,
        offset: 0,
    }) = state.regs[1]
    else {
        return Err(ConcreteFailure::HelperArgMismatch { pc, arg: 1 });
    };
    let Some(info) = maps.get(&fd) else {
        return Err(ConcreteFailure::HelperArgMismatch { pc, arg: 1 });
    };
    // the key buffer: R2 = stack pointer with key_size readable bytes
    let key = concrete_map_buffer(pc, state, 2, info.key_size, "key")?;
    // argument registers are scratch (mirror of concrete_call)
    let mut base_state = *state;
    for reg in 1..=5 {
        base_state.regs[reg] = None;
    }
    let index = key;
    match imm {
        // map_lookup_elem: value pointer / NULL fork
        1 => {
            let seeds = if index < info.max_entries as u64 {
                vec![
                    ConcreteValue::MapPtr {
                        fd,
                        index: Some(index),
                        offset: 0,
                    },
                    ConcreteValue::Scalar(0), // NULL
                ]
            } else {
                vec![ConcreteValue::Scalar(0)] // out-of-range key → NULL
            };
            Ok(seeds
                .into_iter()
                .map(|seed| {
                    let mut next = base_state;
                    next.regs[0] = Some(seed);
                    (pc + 1, next)
                })
                .collect())
        }
        // map_update_elem: write the value buffer into the map memory
        2 => {
            if index < info.max_entries as u64 {
                let value = concrete_map_buffer(pc, state, 3, info.value_size, "value")?;
                if !matches!(state.regs[4], Some(ConcreteValue::Scalar(_))) {
                    return Err(ConcreteFailure::HelperArgMismatch { pc, arg: 4 });
                }
                mem.write((fd, index, 0), info.value_size as usize, value);
            }
            // map_update_elem: RET_INTEGER (it can fail), so the
            // default unknown-scalar seeds (#222)
            let helper = helper_prototype(imm).expect("map_update_elem is in the helper table");
            let seeds = helper_return_seeds(pc, imm, helper.return_type, state.nr_cpu_ids)?;
            Ok(seeds
                .into_iter()
                .map(|seed| {
                    let mut next = base_state;
                    next.regs[0] = seed;
                    (pc + 1, next)
                })
                .collect())
        }
        // map_delete_elem: RET_INTEGER, modeled as the default
        // unknown-scalar seeds
        3 => {
            let helper = helper_prototype(imm).expect("map_delete_elem is in the helper table");
            let seeds = helper_return_seeds(pc, imm, helper.return_type, state.nr_cpu_ids)?;
            Ok(seeds
                .into_iter()
                .map(|seed| {
                    let mut next = base_state;
                    next.regs[0] = seed;
                    (pc + 1, next)
                })
                .collect())
        }
        _ => unreachable!("the caller routes 1|2|3 only"),
    }
}

/// Read a stack buffer of `size` bytes into a u64 (key/value sizes ≤ 8
/// — one cell). The register must be an aligned stack pointer with an
/// initialized scalar cell (spilled pointers are not readable as
/// buffer bytes, mirroring the abstract check).
fn concrete_map_buffer(
    pc: u32,
    state: &ConcreteState,
    reg: u8,
    size: u32,
    _what: &str,
) -> Result<u64, ConcreteFailure> {
    let Some(ConcreteValue::StackPtr { addr, frameno }) = state.regs[reg as usize] else {
        return Err(ConcreteFailure::HelperArgMismatch { pc, arg: reg });
    };
    if size > 8 {
        return Err(ConcreteFailure::UnsupportedHelperReturn { pc, imm: 0 });
    }
    let offset = (addr as i64 - STACK_BASE as i64) as i32;
    let (slot, in_slot) = concrete_stack_range(pc, offset, size as usize)?;
    match concrete_frame_stack(state, frameno)[slot] {
        None => Err(ConcreteFailure::UninitializedStackRead { pc, offset }),
        Some(value) => match concrete_extract(value, in_slot, size as usize, false) {
            ConcreteValue::Scalar(v) => Ok(v),
            _ => Err(ConcreteFailure::PointerArithmetic { pc, reg }),
        },
    }
}

/// A load, a register store, or an immediate store through a map value
/// pointer (#89, #198).
enum MapAccess {
    Load { dst: u8, sign_extend: bool },
    Store { src: u8 },
    StoreImm { imm: i32 },
}

/// A memory access through a map value pointer (#89): bounds against
/// `value_size`, natural alignment for the access size (#198, matching
/// the abstract `map_value_access_check`), and the read/write on the
/// byte-granular concrete map memory.
#[allow(clippy::too_many_arguments)] // the access signature (base, off, size, state, maps, mem)
fn concrete_map_access(
    pc: u32,
    access: MapAccess,
    base: u8,
    off: i16,
    size: usize,
    state: &ConcreteState,
    maps: &HashMap<u32, MapInfo>,
    mem: &mut MapMem,
) -> Result<Vec<(u32, ConcreteState)>, ConcreteFailure> {
    let Some(ConcreteValue::MapPtr {
        fd,
        index: Some(index),
        offset: base_offset,
    }) = state.regs[base as usize]
    else {
        return Err(ConcreteFailure::HelperArgMismatch { pc, arg: base });
    };
    let Some(info) = maps.get(&fd) else {
        return Err(ConcreteFailure::HelperArgMismatch { pc, arg: base });
    };
    let Some(offset) = base_offset.checked_add(off as i64) else {
        return Err(ConcreteFailure::MapValueOutOfBounds {
            pc,
            offset: i64::MIN,
        });
    };
    if offset < 0
        || offset
            .checked_add(size as i64)
            .is_none_or(|end| end > info.value_size as i64)
    {
        return Err(ConcreteFailure::MapValueOutOfBounds { pc, offset });
    }
    // A 1-byte access is always allowed; wider accesses must be aligned
    // to their size (the kernel's check_generic_ptr_alignment).
    if size > 1 && offset.rem_euclid(size as i64) != 0 {
        return Err(ConcreteFailure::MisalignedMapValueAccess {
            pc,
            offset,
            size: size as u32,
        });
    }
    let addr = (fd, index, offset);
    let mut next = *state;
    match access {
        MapAccess::Store { src } => {
            let value = read_concrete_reg(pc, state, src)?;
            // privileged loaders may store pointers into map values
            // (allow_ptr_leaks); the bytes keep the address bits
            let v = match value {
                ConcreteValue::Scalar(v) => v,
                other => other.bits(),
            };
            mem.write(addr, size, v);
            Ok(vec![(pc + 1, next)])
        }
        MapAccess::StoreImm { imm } => {
            mem.write(addr, size, imm as i64 as u64);
            Ok(vec![(pc + 1, next)])
        }
        MapAccess::Load { dst, sign_extend } => {
            let raw = mem.read(addr, size);
            let ConcreteValue::Scalar(value) =
                concrete_extract(ConcreteValue::Scalar(raw), 0, size, sign_extend)
            else {
                unreachable!("concrete_extract always yields a scalar")
            };
            next.regs[dst as usize] = Some(ConcreteValue::Scalar(value));
            Ok(vec![(pc + 1, next)])
        }
    }
}

/// The return seeds for a helper call, derived from the abstract return
/// type: a constant return gets exactly the constant, an unknown scalar
/// gets the default boundary seeds (always covered by the abstract full
/// range), a RET_VOID helper leaves R0 uninitialized (a single `None`
/// seed, #222), and the CPU id helper (helper 8) gets seeds inside its
/// `[0, nr_cpu_ids - 1]` range (#203). Seed selection for other narrow
/// scalar ranges is a follow-up.
fn helper_return_seeds(
    pc: u32,
    imm: i32,
    return_type: HelperReturn,
    nr_cpu_ids: u32,
) -> Result<Vec<Option<ConcreteValue>>, ConcreteFailure> {
    match return_type {
        HelperReturn::Fixed(RegState::Scalar(bounds)) if bounds.is_constant() => {
            Ok(vec![Some(ConcreteValue::Scalar(bounds.smin as u64))])
        }
        HelperReturn::Fixed(RegState::Scalar(_)) => Ok([0, 1, u64::MAX]
            .into_iter()
            .map(|v| Some(ConcreteValue::Scalar(v)))
            .collect()),
        // RET_VOID (ringbuf_submit / ringbuf_discard): R0 is
        // uninitialized after the call (#222)
        HelperReturn::Uninit => Ok(vec![None]),
        // bpf_get_smp_processor_id: [0, nr_cpu_ids - 1] (kernel
        // reg_set_urange64). With one CPU the single seed is 0, which
        // makes an `if r0 == 0` branch statically taken (#203).
        HelperReturn::CpuId => {
            let max = u64::from(nr_cpu_ids.saturating_sub(1));
            let mut seeds = vec![0u64];
            if max >= 1 {
                seeds.push(1);
            }
            if max >= 2 {
                seeds.push(max);
            }
            Ok(seeds
                .into_iter()
                .map(|v| Some(ConcreteValue::Scalar(v)))
                .collect())
        }
        // acquire results: a concrete buffer address (NULL is the
        // scalar 0, matching the abstract null refinement, #101)
        HelperReturn::Fixed(RegState::PtrToMemOrNull { .. } | RegState::PtrToMem { .. }) => {
            Ok(vec![Some(ConcreteValue::MemPtr(0x5000))])
        }
        // pointer returns have no concrete address class yet; reaching
        // this is a model gap, not a fake value
        _ => Err(ConcreteFailure::UnsupportedHelperReturn { pc, imm }),
    }
}

/// The concrete side's own verdict on a program (v0.7, #68): what the
/// concrete interpreter actually found, independent of the abstract
/// verdict. This is the fuzzer oracle's witness axis — a concrete
/// failure is a genuine unsafe witness, a clean run is bounded evidence
/// (one seed per value set, a budget per path), not a proof. `Safe`/
/// `Unsafe` feed the classification matrix, `Inconclusive` is a
/// non-finding.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum ConcreteVerdict {
    /// The concrete run executed the program without failures and the
    /// abstract states covered every visited state.
    #[default]
    Safe,
    /// The concrete run failed (rejected programs) or the abstract
    /// states failed to cover it (violations / unexpected failure on
    /// accepted programs).
    Unsafe,
    /// The concrete run hit an exploration budget — no verdict.
    Inconclusive,
}

/// The concrete-side report of the last verification (v0.5, #53): what
/// the concrete interpreter found next to the verdict. The verdict
/// itself is unchanged — an unsoundness is a verifier/model bug, not a
/// program failure, so it is reported instead of flipping ACCEPT/REJECT.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ConcreteReport {
    /// Coverage violations on accepted programs (#52): `NotCovered` is
    /// unsoundness, `AbstractMissedPc` a precision candidate.
    pub(crate) violations: Vec<CoverageViolation>,
    /// The concrete run hit an exploration budget (non-termination
    /// candidate). Only reachable on rejected programs — accepted
    /// programs terminate within the concrete budget (mirrors the
    /// abstract loop budget).
    pub(crate) inconclusive: bool,
    /// The concrete exploration finished without reaching any exit:
    /// every path converges into a deduplicated loop, so the program
    /// never terminates. On accepted programs this is a model bug
    /// (mini missed the loop); on rejected programs it confirms the
    /// rejection.
    pub(crate) no_exit: bool,
    /// The concrete interpreter failed although the abstract verifier
    /// accepted the program — a model discrepancy.
    pub(crate) unexpected_failure: Option<ConcreteFailure>,
    /// Rejected programs: informational cross-check of the concrete
    /// run ("also fails" / "precision candidate" / "inconclusive").
    pub(crate) reject_note: Option<String>,
    /// The structural concrete verdict (v0.7, #68) — the machine-
    /// readable counterpart of the reject note, set by `env::verify()`.
    pub(crate) verdict: ConcreteVerdict,
}

// ── Abstract↔concrete coverage checker (#52) ────────────────────────────────

/// The classification of a coverage violation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CoverageKind {
    /// The concrete execution reached a pc the abstract exploration
    /// never visited: the abstract missed a reachable path — a
    /// precision candidate (warning, not a soundness failure).
    AbstractMissedPc,
    /// The abstract visited the pc, but no abstract state there covers
    /// the concrete state: the abstract under-approximates the actual
    /// execution — unsoundness.
    NotCovered,
}

/// One abstract↔concrete mismatch found by [`check_coverage`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CoverageViolation {
    pub(crate) pc: u32,
    pub(crate) kind: CoverageKind,
    /// The concrete state the abstract side fails to cover.
    pub(crate) concrete: ConcreteState,
    /// The abstract states analyzed at this pc (empty for
    /// `AbstractMissedPc`).
    pub(crate) abstract_states: Vec<VerifierState>,
}

/// Check that every concrete visited state is covered by at least one
/// abstract state at the same pc — the Phase 2 soundness question.
///
/// Exit states are part of `run.visited` (#51), so the R0-at-exit rule
/// is checked through the same path. On an inconclusive run the
/// violations found in the explored prefix are still real; the pipeline
/// (#53) treats the inconclusive flag itself as a warning.
pub(crate) fn check_coverage(
    abstract_states: &HashMap<u32, Vec<VerifierState>>,
    run: &ConcreteRun,
) -> Vec<CoverageViolation> {
    let mut violations = Vec::new();
    for (pc, concrete) in &run.visited {
        match abstract_states.get(pc) {
            None => violations.push(CoverageViolation {
                pc: *pc,
                kind: CoverageKind::AbstractMissedPc,
                concrete: *concrete,
                abstract_states: Vec::new(),
            }),
            Some(candidates) => {
                if !candidates
                    .iter()
                    .any(|abstract_state| state_covers(abstract_state, concrete))
                {
                    violations.push(CoverageViolation {
                        pc: *pc,
                        kind: CoverageKind::NotCovered,
                        concrete: *concrete,
                        abstract_states: candidates.clone(),
                    });
                }
            }
        }
    }
    violations
}

/// Render one concrete value in the trace style.
fn render_concrete_value(value: &ConcreteValue) -> String {
    match value {
        ConcreteValue::Scalar(v) => format!("Scalar({})", v),
        ConcreteValue::StackPtr { addr: v, .. } => format!("StackPtr({:#x})", v),
        ConcreteValue::CtxPtr(v) => format!("CtxPtr({:#x})", v),
        ConcreteValue::MapPtr { fd, index, offset } => {
            format!("MapPtr(fd={fd}, index={index:?}, offset={offset})")
        }
        ConcreteValue::MemPtr(v) => format!("MemPtr({:#x})", v),
        ConcreteValue::FuncPtr { subprog_pc } => format!("FuncPtr({subprog_pc})"),
    }
}

/// Render the initialized registers and stack slots of a concrete state.
fn render_concrete_state(state: &ConcreteState) -> String {
    let mut out = String::new();
    for (i, reg) in state.regs.iter().enumerate() {
        if let Some(value) = reg {
            out.push_str(&format!("    R{} = {}\n", i, render_concrete_value(value)));
        }
    }
    for (i, slot) in state.stack.iter().enumerate() {
        if let Some(value) = slot {
            out.push_str(&format!(
                "    [r10-{}] = {}\n",
                (i + 1) * 8,
                render_concrete_value(value)
            ));
        }
    }
    out
}

/// Render a coverage report in the trace style: pc, disassembled
/// instruction, concrete values, and the candidate abstract states.
pub(crate) fn render_coverage_report(
    violations: &[CoverageViolation],
    program: &[BpfInsn],
) -> String {
    let mut out = String::new();
    for violation in violations {
        let insn = program
            .get(violation.pc as usize)
            .map(disassemble)
            .unwrap_or_else(|| "<out of range>".to_string());
        let kind = match violation.kind {
            CoverageKind::AbstractMissedPc => {
                "ABSTRACT MISSED PC (precision candidate — the abstract never explored this pc)"
            }
            CoverageKind::NotCovered => {
                "NOT COVERED (unsound — no abstract state at this pc contains the concrete state)"
            }
        };
        out.push_str(&format!(
            "coverage violation at insn {} [{}]\n  {}: {}\n",
            violation.pc, kind, violation.pc, insn
        ));
        out.push_str("  concrete:\n");
        out.push_str(&render_concrete_state(&violation.concrete));
        if !violation.abstract_states.is_empty() {
            out.push_str("  abstract candidates:\n");
            for abstract_state in &violation.abstract_states {
                for (i, reg) in abstract_state.regs.iter().enumerate() {
                    if *reg != RegState::Uninit {
                        out.push_str(&format!("    R{} = {}\n", i, reg));
                    }
                }
            }
        }
        out.push('\n');
    }
    out
}

// ── Unit tests ────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::insn::MemSize;
    use crate::state::ScalarBounds;
    use crate::state_eq::clean_state;

    // ── concrete state model (#49) ──────────────────────────────────────

    #[test]
    fn initial_mirrors_abstract() {
        let state = ConcreteState::initial();
        // R1 = context, R10 = frame pointer, everything else uninitialized
        assert_eq!(state.regs[1], Some(ConcreteValue::CtxPtr(CTX_BASE)));
        assert_eq!(
            state.regs[10],
            Some(ConcreteValue::StackPtr {
                addr: STACK_BASE,
                frameno: 0
            })
        );
        assert!(state.regs[0..1].iter().all(|r| r.is_none()));
        assert!(state.regs[2..=9].iter().all(|r| r.is_none()));
        assert!(state.stack.iter().all(|s| s.is_none()));
    }

    #[test]
    fn scalar_constant_covers_exact() {
        let mut bounds = ScalarBounds::constant(42);
        bounds.precise = true;
        let reg = RegState::Scalar(bounds);
        assert!(abstract_covers(reg, ConcreteValue::Scalar(42)));
        assert!(!abstract_covers(reg, ConcreteValue::Scalar(43)));
        assert!(!abstract_covers(reg, ConcreteValue::Scalar(41)));
    }

    #[test]
    fn scalar_range_boundaries() {
        // signed range -10..=10: both interpretations cover it, tnum unknown
        let mut bounds = ScalarBounds::from_signed(-10, 10);
        bounds.precise = true;
        let reg = RegState::Scalar(bounds);
        assert!(abstract_covers(reg, ConcreteValue::Scalar(10)));
        assert!(abstract_covers(reg, ConcreteValue::Scalar(0)));
        assert!(abstract_covers(
            reg,
            ConcreteValue::Scalar(10_u64.wrapping_neg())
        )); // -10
        // just outside the signed range
        assert!(!abstract_covers(reg, ConcreteValue::Scalar(11)));
        assert!(!abstract_covers(
            reg,
            ConcreteValue::Scalar(11_u64.wrapping_neg())
        )); // -11
    }

    #[test]
    fn scalar_unsigned_signed_split() {
        // a range straddling zero has no single u64 interval: the
        // unsigned side is the full range, so only the signed side
        // discriminates (and both sides must pass — #40)
        let mut bounds = ScalarBounds::from_signed(-10, 10);
        bounds.precise = true;
        let reg = RegState::Scalar(bounds);
        // u64::MAX = -1 signed: inside the signed range and unsigned range
        assert!(abstract_covers(reg, ConcreteValue::Scalar(u64::MAX)));
        // 11: unsigned pass, signed fail → not covered
        assert!(!abstract_covers(reg, ConcreteValue::Scalar(11)));
    }

    #[test]
    fn scalar_tnum_bit_mismatch() {
        // wide range with a constant tnum: only the tnum discriminates
        let mut bounds = ScalarBounds::from_signed(0, 15);
        bounds.tnum = Tnum::constant(0b1010);
        bounds.precise = true;
        let reg = RegState::Scalar(bounds);
        assert!(abstract_covers(reg, ConcreteValue::Scalar(0b1010)));
        // same range, wrong known bit
        assert!(!abstract_covers(reg, ConcreteValue::Scalar(0b1110)));
    }

    #[test]
    fn ptr_stack_offset_and_range() {
        // exact offset 0: only the frame base itself
        let reg = RegState::PtrToStack {
            min_offset: 0,
            max_offset: 0,
            align_off: 0,
            frameno: 0,
        };
        assert!(abstract_covers(
            reg,
            ConcreteValue::StackPtr {
                addr: STACK_BASE,
                frameno: 0
            }
        ));
        assert!(!abstract_covers(
            reg,
            ConcreteValue::StackPtr {
                addr: STACK_BASE - 8,
                frameno: 0
            }
        ));

        // computed offset range -16..=-8 (#45): boundary values only
        let reg = RegState::PtrToStack {
            min_offset: -16,
            max_offset: -8,
            align_off: 0,
            frameno: 0,
        };
        assert!(abstract_covers(
            reg,
            ConcreteValue::StackPtr {
                addr: STACK_BASE - 16,
                frameno: 0
            }
        ));
        assert!(abstract_covers(
            reg,
            ConcreteValue::StackPtr {
                addr: STACK_BASE - 8,
                frameno: 0
            }
        ));
        assert!(!abstract_covers(
            reg,
            ConcreteValue::StackPtr {
                addr: STACK_BASE - 7,
                frameno: 0
            }
        ));
        assert!(!abstract_covers(
            reg,
            ConcreteValue::StackPtr {
                addr: STACK_BASE - 17,
                frameno: 0
            }
        ));
    }

    #[test]
    fn ptr_stack_alignment() {
        // offset in range but misaligned: align_off = 0 rejects mod-8 ≠ 0
        let reg = RegState::PtrToStack {
            min_offset: -16,
            max_offset: -8,
            align_off: 0,
            frameno: 0,
        };
        assert!(abstract_covers(
            reg,
            ConcreteValue::StackPtr {
                addr: STACK_BASE - 16,
                frameno: 0
            }
        ));
        assert!(!abstract_covers(
            reg,
            ConcreteValue::StackPtr {
                addr: STACK_BASE - 15,
                frameno: 0
            }
        ));

        // unknown alignment accepts any offset in range (#45)
        let reg = RegState::PtrToStack {
            min_offset: -16,
            max_offset: -8,
            align_off: ALIGN_UNKNOWN,
            frameno: 0,
        };
        assert!(abstract_covers(
            reg,
            ConcreteValue::StackPtr {
                addr: STACK_BASE - 15,
                frameno: 0
            }
        ));
    }

    #[test]
    fn ptr_ctx_exact_address() {
        assert!(abstract_covers(
            RegState::PtrToCtx { off: 0 },
            ConcreteValue::CtxPtr(CTX_BASE)
        ));
        assert!(!abstract_covers(
            RegState::PtrToCtx { off: 0 },
            ConcreteValue::CtxPtr(CTX_BASE + 1)
        ));
        assert!(!abstract_covers(
            RegState::PtrToCtx { off: 0 },
            ConcreteValue::CtxPtr(STACK_BASE)
        ));
    }

    #[test]
    fn uninit_never_covers_value() {
        for value in [
            ConcreteValue::Scalar(0),
            ConcreteValue::StackPtr {
                addr: 0,
                frameno: 0,
            },
            ConcreteValue::CtxPtr(0),
        ] {
            assert!(!abstract_covers(RegState::Uninit, value));
        }
    }

    #[test]
    fn map_ptr_family_not_covered() {
        // map pointers cover no concrete class other than the map
        // family (and NULL for the nullable form)
        let regs = [
            RegState::PtrToMap {
                key_size: 4,
                value_size: 8,
                map_type: 0,
            },
            RegState::PtrToMapValue {
                min_offset: 0,
                max_offset: 0,
                align_off: 0,
                value_size: 8,
                id: 0,
            },
            RegState::PtrToMapValueOrNull {
                value_size: 8,
                id: 0,
            },
        ];
        for reg in regs {
            for value in [
                ConcreteValue::Scalar(1),
                ConcreteValue::StackPtr {
                    addr: 0,
                    frameno: 0,
                },
                ConcreteValue::CtxPtr(0),
            ] {
                assert!(!abstract_covers(reg, value));
            }
        }
        // the nullable form covers the NULL scalar 0 (#89)
        assert!(abstract_covers(
            RegState::PtrToMapValueOrNull {
                value_size: 8,
                id: 0
            },
            ConcreteValue::Scalar(0)
        ));
    }

    #[test]
    fn map_ptr_family_covered() {
        // map object/value identity is distinct from the per-value offset;
        // nullable pointers additionally cover NULL.
        assert!(abstract_covers(
            RegState::PtrToMap {
                key_size: 4,
                value_size: 8,
                map_type: 0,
            },
            ConcreteValue::MapPtr {
                fd: 1,
                index: None,
                offset: 0,
            }
        ));
        assert!(abstract_covers(
            RegState::PtrToMapValue {
                min_offset: 0,
                max_offset: 0,
                align_off: 0,
                value_size: 8,
                id: 0,
            },
            ConcreteValue::MapPtr {
                fd: 1,
                index: Some(0),
                offset: 0,
            }
        ));
        assert!(!abstract_covers(
            RegState::PtrToMapValue {
                min_offset: 0,
                max_offset: 0,
                align_off: 0,
                value_size: 8,
                id: 0,
            },
            ConcreteValue::MapPtr {
                fd: 1,
                index: Some(0),
                offset: 8,
            }
        ));
        assert!(abstract_covers(
            RegState::PtrToMapValueOrNull {
                value_size: 8,
                id: 0
            },
            ConcreteValue::MapPtr {
                fd: 1,
                index: Some(32),
                offset: 0,
            }
        ));
    }

    #[test]
    fn scalar_bits_do_not_cover_pointer() {
        // the same bits as a stack address are not a stack pointer
        let reg = RegState::PtrToStack {
            min_offset: 0,
            max_offset: 0,
            align_off: 0,
            frameno: 0,
        };
        assert!(!abstract_covers(reg, ConcreteValue::Scalar(STACK_BASE)));
        assert!(!abstract_covers(
            RegState::PtrToCtx { off: 0 },
            ConcreteValue::Scalar(CTX_BASE)
        ));
    }

    #[test]
    fn pointer_kind_does_not_cover_scalar() {
        // a pointer value is not a scalar, whatever its bits
        let reg = RegState::Scalar(ScalarBounds::constant(STACK_BASE as i64));
        assert!(!abstract_covers(
            reg,
            ConcreteValue::StackPtr {
                addr: STACK_BASE,
                frameno: 0
            }
        ));
    }

    #[test]
    fn state_covers_initial_pair() {
        // the abstract initial state covers the concrete initial state
        assert!(state_covers(
            &VerifierState::initial(),
            &ConcreteState::initial()
        ));
    }

    #[test]
    fn state_covers_initialized_slot() {
        // a variable-offset store marks abstract slots Initialized;
        // they cover both an untouched (None) and a written (Some)
        // concrete slot (#87)
        let mut abstract_state = VerifierState::initial();
        for b in abstract_state.stack.bytes[24..32].iter_mut() {
            *b = StackByte::Misc;
        }
        let mut concrete = ConcreteState::initial();
        assert!(state_covers(&abstract_state, &concrete));
        concrete.stack[3] = Some(ConcreteValue::Scalar(0));
        assert!(state_covers(&abstract_state, &concrete));
        concrete.stack[3] = Some(ConcreteValue::StackPtr {
            addr: STACK_BASE - 24,
            frameno: 0,
        });
        assert!(state_covers(&abstract_state, &concrete));
    }

    #[test]
    fn state_covers_register_mismatch() {
        // concrete R0 = 0 where the abstract side is uninitialized
        let mut concrete = ConcreteState::initial();
        concrete.regs[0] = Some(ConcreteValue::Scalar(0));
        assert!(!state_covers(&VerifierState::initial(), &concrete));
    }

    #[test]
    fn state_covers_kind_mismatch() {
        // abstract PtrToStack vs concrete scalar with the same bits
        let mut abstract_state = VerifierState::initial();
        abstract_state.regs[0] = RegState::PtrToStack {
            min_offset: 0,
            max_offset: 0,
            align_off: 0,
            frameno: 0,
        };
        let mut concrete = ConcreteState::initial();
        concrete.regs[0] = Some(ConcreteValue::Scalar(STACK_BASE));
        assert!(!state_covers(&abstract_state, &concrete));
        // the proper stack pointer kind is covered
        concrete.regs[0] = Some(ConcreteValue::StackPtr {
            addr: STACK_BASE,
            frameno: 0,
        });
        assert!(state_covers(&abstract_state, &concrete));
    }

    #[test]
    fn state_covers_stack_roundtrip() {
        // abstract: slot 0 spilled with the constant 42 (a stack
        // store/load round-trip, #30); concrete: the same slot holds 42
        let mut abstract_state = VerifierState::initial();
        for b in abstract_state.stack.bytes[0..8].iter_mut() {
            *b = StackByte::Spill;
        }
        abstract_state.stack.spilled[0] = Some(RegState::Scalar(ScalarBounds::constant(42)));
        let mut concrete = ConcreteState::initial();
        concrete.stack[0] = Some(ConcreteValue::Scalar(42));

        assert!(state_covers(&abstract_state, &concrete));

        // wrong value in the slot
        concrete.stack[0] = Some(ConcreteValue::Scalar(43));
        assert!(!state_covers(&abstract_state, &concrete));

        // abstract spilled but concrete uninitialized
        concrete.stack[0] = None;
        assert!(!state_covers(&abstract_state, &concrete));

        // abstract uninitialized but concrete holds a value
        let abstract_state = VerifierState::initial();
        concrete.stack[0] = Some(ConcreteValue::Scalar(42));
        assert!(!state_covers(&abstract_state, &concrete));
    }

    // ── concrete instruction execution (#50) ────────────────────────────

    /// Run a straight-line program from the initial state and return the
    /// final state, failing on any ConcreteFailure.
    fn run(program: &[BpfInsn]) -> ConcreteState {
        let mut state = ConcreteState::initial();
        for (pc, insn) in program.iter().enumerate() {
            state = concrete_step(pc as u32, &state, insn).expect("concrete step failed");
        }
        state
    }

    // ── map model (#89) ──────────────────────────────────────────────────

    fn map_env() -> HashMap<u32, MapInfo> {
        HashMap::from([(1, MapInfo::array_default())])
    }

    #[test]
    fn concrete_map_lookup_null_check_load() {
        // r1 = map_fd(1); r2 = r10; r2 += -8; r3 = 0; [r10-8] = r3;
        // call 1; if r0 == 0 goto +2; r4 = [r0]; r0 = 1; exit; exit
        let program = [
            BpfInsn::LdMapFd {
                dst: 1,
                fd: 1,
                key_size: 4,
                value_size: 8,
                map_type: 0,
            },
            BpfInsn::LdImm64Second { imm_hi: 0 },
            BpfInsn::MovReg { dst: 2, src: 10 },
            BpfInsn::AddImm { dst: 2, imm: -8 },
            BpfInsn::MovImm { dst: 3, imm: 0 },
            BpfInsn::StMem {
                src: 3,
                base: 10,
                offset: -8,
                size: crate::insn::MemSize::DW,
            },
            BpfInsn::Call { imm: 1 },
            BpfInsn::JeqImm {
                dst: 0,
                imm: 0,
                offset: 2,
            },
            BpfInsn::LdMem {
                dst: 4,
                base: 0,
                offset: 0,
                size: crate::insn::MemSize::DW,
                sign_extend: false,
            },
            BpfInsn::MovImm { dst: 0, imm: 1 },
            BpfInsn::Exit,
            BpfInsn::Exit,
        ];
        let run = run_concrete_with_maps(&program, &[], &ConcreteLimits::default(), &map_env())
            .expect("concrete run");
        assert!(!run.inconclusive);
        // both the non-null path (exit with r0 = 1) and the null path
        // (exit with r0 = 0) terminate
        assert_eq!(run.outcomes.len(), 2);
        for outcome in &run.outcomes {
            let Some(ConcreteValue::Scalar(v)) = outcome.state.regs[0] else {
                panic!("exit r0 must be a scalar");
            };
            assert!(v == 0 || v == 1);
        }
    }

    #[test]
    fn concrete_map_value_store_load_roundtrip() {
        // ... call 1; if r0 == 0 goto +4; r4 = 42; [r0] = r4;
        // r4 = [r0]; r0 = r4; exit; exit
        let program = [
            BpfInsn::LdMapFd {
                dst: 1,
                fd: 1,
                key_size: 4,
                value_size: 8,
                map_type: 0,
            },
            BpfInsn::LdImm64Second { imm_hi: 0 },
            BpfInsn::MovReg { dst: 2, src: 10 },
            BpfInsn::AddImm { dst: 2, imm: -8 },
            BpfInsn::MovImm { dst: 3, imm: 0 },
            BpfInsn::StMem {
                src: 3,
                base: 10,
                offset: -8,
                size: crate::insn::MemSize::DW,
            },
            BpfInsn::Call { imm: 1 },
            BpfInsn::JeqImm {
                dst: 0,
                imm: 0,
                offset: 4,
            },
            BpfInsn::MovImm { dst: 4, imm: 42 },
            BpfInsn::StMem {
                src: 4,
                base: 0,
                offset: 0,
                size: crate::insn::MemSize::DW,
            },
            BpfInsn::LdMem {
                dst: 4,
                base: 0,
                offset: 0,
                size: crate::insn::MemSize::DW,
                sign_extend: false,
            },
            BpfInsn::MovReg { dst: 0, src: 4 },
            BpfInsn::Exit,
            BpfInsn::Exit,
        ];
        let run = run_concrete_with_maps(&program, &[], &ConcreteLimits::default(), &map_env())
            .expect("concrete run");
        // the non-null path reads back the stored 42
        assert!(
            run.outcomes
                .iter()
                .any(|o| { matches!(o.state.regs[0], Some(ConcreteValue::Scalar(42))) })
        );
    }

    #[test]
    fn concrete_map_value_out_of_bounds() {
        // r0 = map value fd 1 + 8 → [r0] exceeds value_size 8
        let state = ConcreteState::initial();
        let mut state = state;
        state.regs[0] = Some(ConcreteValue::MapPtr {
            fd: 1,
            index: Some(0),
            offset: 8,
        });
        let maps = map_env();
        let mut mem = MapMem::default();
        let err = concrete_map_access(
            0,
            MapAccess::Load {
                dst: 4,
                sign_extend: false,
            },
            0,
            0,
            8,
            &state,
            &maps,
            &mut mem,
        )
        .unwrap_err();
        assert!(
            matches!(err, ConcreteFailure::MapValueOutOfBounds { .. }),
            "{err}"
        );
    }

    #[test]
    fn large_map_elements_keep_their_map_identity() {
        let state = ConcreteState::initial();
        let mut state = state;
        state.regs[0] = Some(ConcreteValue::MapPtr {
            fd: 1,
            index: Some(32),
            offset: 0,
        });
        let maps = HashMap::from([(
            1,
            MapInfo {
                key_size: 4,
                value_size: 8,
                max_entries: 33,
                ..MapInfo::default()
            },
        )]);
        let mut mem = MapMem::default();

        assert!(
            concrete_map_access(
                0,
                MapAccess::Load {
                    dst: 4,
                    sign_extend: false,
                },
                0,
                0,
                8,
                &state,
                &maps,
                &mut mem,
            )
            .is_ok()
        );
    }

    #[test]
    fn map_pointer_below_value_base_returns_error_without_panicking() {
        let state = ConcreteState::initial();
        let mut state = state;
        state.regs[0] = Some(ConcreteValue::MapPtr {
            fd: 1,
            index: Some(0),
            offset: -1,
        });
        let maps = map_env();
        let mut mem = MapMem::default();

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            concrete_map_access(
                0,
                MapAccess::Load {
                    dst: 4,
                    sign_extend: false,
                },
                0,
                0,
                8,
                &state,
                &maps,
                &mut mem,
            )
        }));
        assert!(result.is_ok(), "out-of-region map access panicked");
        assert!(result.unwrap().is_err());
    }

    fn map_env_48() -> HashMap<u32, MapInfo> {
        HashMap::from([(
            1,
            MapInfo {
                key_size: 4,
                value_size: 48,
                max_entries: 1,
                ..MapInfo::default()
            },
        )])
    }

    #[test]
    fn concrete_map_value_narrow_store_load_roundtrip() {
        // direct map value pointers with B/H/W/DW accesses at the end of
        // a 48-byte array value (#198, selftest write tests 9/10)
        let cases: &[(MemSize, i16, i32, u64)] = &[
            (MemSize::B, 47, 0xab, 0xab),
            (MemSize::H, 46, 0x1234, 0x1234),
            (MemSize::W, 44, 0x1234_5678, 0x1234_5678),
            (MemSize::DW, 40, 0x1122_3344, 0x1122_3344),
        ];
        let maps = map_env_48();
        for &(size, offset, imm, expected) in cases {
            let program = [
                BpfInsn::LdMapValue {
                    dst: 1,
                    fd: 1,
                    offset: 0,
                    key_size: 4,
                    value_size: 48,
                },
                BpfInsn::LdImm64Second { imm_hi: 0 },
                BpfInsn::MovImm { dst: 2, imm },
                BpfInsn::StMem {
                    src: 2,
                    base: 1,
                    offset,
                    size,
                },
                BpfInsn::LdMem {
                    dst: 3,
                    base: 1,
                    offset,
                    size,
                    sign_extend: false,
                },
                BpfInsn::MovReg { dst: 0, src: 3 },
                BpfInsn::Exit,
            ];
            let run = run_concrete_with_maps(&program, &[], &ConcreteLimits::default(), &maps)
                .expect("concrete run");
            assert_eq!(run.outcomes.len(), 1, "{size:?} at offset {offset}");
            assert_eq!(
                run.outcomes[0].state.regs[0],
                Some(ConcreteValue::Scalar(expected)),
                "{size:?} at offset {offset}"
            );
        }
    }

    #[test]
    fn concrete_map_value_store_imm_accepted() {
        // ST_MEM DW imm at offset 0 through a direct map value pointer
        // (selftest write test 1 shape, #198)
        let program = [
            BpfInsn::LdMapValue {
                dst: 1,
                fd: 1,
                offset: 0,
                key_size: 4,
                value_size: 48,
            },
            BpfInsn::LdImm64Second { imm_hi: 0 },
            BpfInsn::StMemImm {
                imm: 4242,
                base: 1,
                offset: 0,
                size: MemSize::DW,
            },
            BpfInsn::LdMem {
                dst: 0,
                base: 1,
                offset: 0,
                size: MemSize::DW,
                sign_extend: false,
            },
            BpfInsn::Exit,
        ];
        let run = run_concrete_with_maps(&program, &[], &ConcreteLimits::default(), &map_env_48())
            .expect("concrete run");
        assert!(!run.inconclusive);
        assert_eq!(run.outcomes.len(), 1);
        assert_eq!(
            run.outcomes[0].state.regs[0],
            Some(ConcreteValue::Scalar(4242))
        );
    }

    #[test]
    fn concrete_map_value_byte_past_end_rejected() {
        let mut state = ConcreteState::initial();
        state.regs[0] = Some(ConcreteValue::MapPtr {
            fd: 1,
            index: Some(0),
            offset: 0,
        });
        let maps = map_env_48();
        let mut mem = MapMem::default();
        let err = concrete_map_access(
            0,
            MapAccess::StoreImm { imm: 1 },
            0,
            48,
            1,
            &state,
            &maps,
            &mut mem,
        )
        .unwrap_err();
        assert!(
            matches!(err, ConcreteFailure::MapValueOutOfBounds { .. }),
            "{err}"
        );
    }

    #[test]
    fn concrete_map_value_misaligned_word_rejected() {
        let mut state = ConcreteState::initial();
        state.regs[0] = Some(ConcreteValue::MapPtr {
            fd: 1,
            index: Some(0),
            offset: 0,
        });
        let maps = map_env_48();
        let mut mem = MapMem::default();
        let err = concrete_map_access(
            0,
            MapAccess::Load {
                dst: 4,
                sign_extend: false,
            },
            0,
            1,
            4,
            &state,
            &maps,
            &mut mem,
        )
        .unwrap_err();
        assert_eq!(
            err,
            ConcreteFailure::MisalignedMapValueAccess {
                pc: 0,
                offset: 1,
                size: 4
            }
        );
    }

    #[test]
    fn concrete_map_update_elem_visible_to_direct_load() {
        let program = [
            BpfInsn::LdMapFd {
                dst: 1,
                fd: 1,
                key_size: 4,
                value_size: 4,
                map_type: 0,
            },
            BpfInsn::LdImm64Second { imm_hi: 0 },
            BpfInsn::MovReg { dst: 2, src: 10 },
            BpfInsn::AddImm { dst: 2, imm: -8 },
            BpfInsn::MovImm { dst: 3, imm: 0 },
            BpfInsn::StMem {
                src: 3,
                base: 10,
                offset: -8,
                size: MemSize::W,
            },
            BpfInsn::MovReg { dst: 3, src: 10 },
            BpfInsn::AddImm { dst: 3, imm: -16 },
            BpfInsn::MovImm {
                dst: 4,
                imm: 0xaa_bbccdd_u32 as i32,
            },
            BpfInsn::StMem {
                src: 4,
                base: 10,
                offset: -16,
                size: MemSize::W,
            },
            BpfInsn::MovImm { dst: 4, imm: 0 },
            BpfInsn::Call { imm: 2 },
            BpfInsn::LdMapValue {
                dst: 1,
                fd: 1,
                offset: 0,
                key_size: 4,
                value_size: 4,
            },
            BpfInsn::LdImm64Second { imm_hi: 0 },
            BpfInsn::LdMem {
                dst: 0,
                base: 1,
                offset: 0,
                size: MemSize::W,
                sign_extend: false,
            },
            BpfInsn::Exit,
        ];
        let maps = HashMap::from([(
            1,
            MapInfo {
                key_size: 4,
                value_size: 4,
                max_entries: 1,
                ..MapInfo::default()
            },
        )]);
        let run = run_concrete_with_maps(&program, &[], &ConcreteLimits::default(), &maps)
            .expect("concrete run");
        assert_eq!(run.outcomes.len(), 1);
        assert_eq!(
            run.outcomes[0].state.regs[0],
            Some(ConcreteValue::Scalar(0xaa_bbccdd))
        );
    }

    #[test]
    fn mov_imm_constant() {
        let state = run(&[BpfInsn::MovImm { dst: 2, imm: 42 }]);
        assert_eq!(state.regs[2], Some(ConcreteValue::Scalar(42)));
        // negative immediates sign-extend to 64 bits (#40)
        let state = run(&[BpfInsn::MovImm { dst: 2, imm: -1 }]);
        assert_eq!(state.regs[2], Some(ConcreteValue::Scalar(u64::MAX)));
    }

    #[test]
    fn mov_reg_copies_value_and_kind() {
        // scalar copy
        let state = run(&[
            BpfInsn::MovImm { dst: 2, imm: 42 },
            BpfInsn::MovReg { dst: 3, src: 2 },
        ]);
        assert_eq!(state.regs[3], Some(ConcreteValue::Scalar(42)));
        // pointer kind copy (ctx)
        let state = run(&[BpfInsn::MovReg { dst: 2, src: 1 }]);
        assert_eq!(state.regs[2], Some(ConcreteValue::CtxPtr(CTX_BASE)));
        // pointer kind copy (stack)
        let state = run(&[BpfInsn::MovReg { dst: 2, src: 10 }]);
        assert_eq!(
            state.regs[2],
            Some(ConcreteValue::StackPtr {
                addr: STACK_BASE,
                frameno: 0
            })
        );
    }

    #[test]
    fn mov_reg_uninit_rejected() {
        let err = concrete_step(
            0,
            &ConcreteState::initial(),
            &BpfInsn::MovReg { dst: 2, src: 3 },
        )
        .unwrap_err();
        assert_eq!(err, ConcreteFailure::UninitializedRead { pc: 0, reg: 3 });
    }

    #[test]
    fn alu64_constants_all_ops() {
        let cases: &[(&str, Vec<BpfInsn>, u64)] = &[
            (
                "add",
                vec![
                    BpfInsn::MovImm { dst: 2, imm: 10 },
                    BpfInsn::AddImm { dst: 2, imm: 5 },
                ],
                15,
            ),
            (
                "sub",
                vec![
                    BpfInsn::MovImm { dst: 2, imm: 10 },
                    BpfInsn::SubImm { dst: 2, imm: 3 },
                ],
                7,
            ),
            (
                "and",
                vec![
                    BpfInsn::MovImm {
                        dst: 2,
                        imm: 0b1100,
                    },
                    BpfInsn::AndImm {
                        dst: 2,
                        imm: 0b1010,
                    },
                ],
                0b1000,
            ),
            (
                "or",
                vec![
                    BpfInsn::MovImm {
                        dst: 2,
                        imm: 0b1100,
                    },
                    BpfInsn::OrImm {
                        dst: 2,
                        imm: 0b1010,
                    },
                ],
                0b1110,
            ),
            (
                "xor",
                vec![
                    BpfInsn::MovImm {
                        dst: 2,
                        imm: 0b1100,
                    },
                    BpfInsn::XorImm {
                        dst: 2,
                        imm: 0b1010,
                    },
                ],
                0b0110,
            ),
            (
                "lsh",
                vec![
                    BpfInsn::MovImm {
                        dst: 2,
                        imm: 0xFFFF,
                    },
                    BpfInsn::LshImm { dst: 2, imm: 4 },
                ],
                0xFFFF0,
            ),
            (
                "rsh",
                vec![
                    BpfInsn::MovImm {
                        dst: 2,
                        imm: 0xFFFF0,
                    },
                    BpfInsn::RshImm { dst: 2, imm: 4 },
                ],
                0xFFFF,
            ),
            (
                "arsh",
                vec![
                    BpfInsn::MovImm { dst: 2, imm: -8 },
                    BpfInsn::ArshImm { dst: 2, imm: 1 },
                ],
                0xFFFF_FFFF_FFFF_FFFC, // -4
            ),
            (
                "add_reg",
                vec![
                    BpfInsn::MovImm { dst: 2, imm: 10 },
                    BpfInsn::MovImm { dst: 3, imm: 5 },
                    BpfInsn::AddReg { dst: 2, src: 3 },
                ],
                15,
            ),
            (
                "arsh_reg",
                vec![
                    BpfInsn::MovImm { dst: 2, imm: -8 },
                    BpfInsn::MovImm { dst: 3, imm: 2 },
                    BpfInsn::ArshReg { dst: 2, src: 3 },
                ],
                0xFFFF_FFFF_FFFF_FFFE, // -2
            ),
        ];
        for (name, program, expected) in cases {
            assert_eq!(
                run(program).regs[2],
                Some(ConcreteValue::Scalar(*expected)),
                "op {}: result mismatch",
                name
            );
        }
    }

    #[test]
    fn alu64_overflow_wraps() {
        // u64::MAX + 1 wraps to 0
        let state = run(&[
            BpfInsn::MovImm { dst: 2, imm: -1 },
            BpfInsn::AddImm { dst: 2, imm: 1 },
        ]);
        assert_eq!(state.regs[2], Some(ConcreteValue::Scalar(0)));
        // 0 - 1 wraps to u64::MAX
        let state = run(&[
            BpfInsn::MovImm { dst: 2, imm: 0 },
            BpfInsn::SubImm { dst: 2, imm: 1 },
        ]);
        assert_eq!(state.regs[2], Some(ConcreteValue::Scalar(u64::MAX)));
    }

    #[test]
    fn alu32_truncate_zero_extend() {
        // 0x1_0000_0001 truncated to 32 bits is 1; +1 = 2, zero-extended
        let state = run(&[
            BpfInsn::MovImm { dst: 2, imm: 1 },
            BpfInsn::LshImm { dst: 2, imm: 32 },
            BpfInsn::AddImm { dst: 2, imm: 1 }, // r2 = 0x1_0000_0001
            BpfInsn::Add32Imm { dst: 2, imm: 1 },
        ]);
        assert_eq!(state.regs[2], Some(ConcreteValue::Scalar(2)));
        // 0xFFFF_FFFF + 1 (32-bit) wraps to 0
        let state = run(&[
            BpfInsn::MovImm { dst: 2, imm: -1 },
            BpfInsn::Add32Imm { dst: 2, imm: 1 },
        ]);
        assert_eq!(state.regs[2], Some(ConcreteValue::Scalar(0)));
    }

    #[test]
    fn alu32_imm_shift_large_rejected() {
        // kernel parity (review fix): ALU32 shifts require an amount
        // below 32, while ALU64 accepts the same amount (0..64)
        let err = concrete_step(
            1,
            &ConcreteState::initial(),
            &BpfInsn::Lsh32Imm { dst: 2, imm: 40 },
        )
        .unwrap_err();
        assert_eq!(
            err,
            ConcreteFailure::InvalidShiftAmount { pc: 1, amount: 40 }
        );
        // the same amount is valid for ALU64
        let state = run(&[
            BpfInsn::MovImm { dst: 2, imm: 1 },
            BpfInsn::LshImm { dst: 2, imm: 40 },
        ]);
        assert_eq!(state.regs[2], Some(ConcreteValue::Scalar(1 << 40)));
    }

    #[test]
    fn alu32_reg_shift_large_masked() {
        // ALU32 register shifts follow the hardware semantics: the
        // amount is masked (& 31) — the kernel does not reject them
        // (w2 = 1; w3 = 40; w2 <<= w3 → 40 & 31 = 8 → 256)
        let state = run(&[
            BpfInsn::MovImm { dst: 2, imm: 1 },
            BpfInsn::MovImm { dst: 3, imm: 40 },
        ]);
        let next = concrete_step(2, &state, &BpfInsn::Lsh32Reg { dst: 2, src: 3 }).unwrap();
        assert_eq!(next.regs[2], Some(ConcreteValue::Scalar(256)));
    }

    #[test]
    fn alu_imm_shift_invalid() {
        let err = concrete_step(
            1,
            &ConcreteState::initial(),
            &BpfInsn::LshImm { dst: 2, imm: 64 },
        )
        .unwrap_err();
        assert_eq!(
            err,
            ConcreteFailure::InvalidShiftAmount { pc: 1, amount: 64 }
        );
        let err = concrete_step(
            1,
            &ConcreteState::initial(),
            &BpfInsn::LshImm { dst: 2, imm: -1 },
        )
        .unwrap_err();
        assert_eq!(
            err,
            ConcreteFailure::InvalidShiftAmount {
                pc: 1,
                amount: u64::MAX
            }
        );
    }

    #[test]
    fn alu_reg_shift_amount_masked() {
        // register shifts mask the amount like the hardware (& 63):
        // r2 = 1; r3 = 64; r2 <<= r3 → 64 & 63 = 0 → 1
        let state = run(&[
            BpfInsn::MovImm { dst: 2, imm: 1 },
            BpfInsn::MovImm { dst: 3, imm: 64 },
        ]);
        let next = concrete_step(2, &state, &BpfInsn::LshReg { dst: 2, src: 3 }).unwrap();
        assert_eq!(next.regs[2], Some(ConcreteValue::Scalar(1)));
        // negative amounts wrap: r3 = -1 → 1 << 63 (0x8000_0000_0000_0000)
        let state = run(&[
            BpfInsn::MovImm { dst: 2, imm: 1 },
            BpfInsn::MovImm { dst: 3, imm: -1 },
        ]);
        let next = concrete_step(2, &state, &BpfInsn::LshReg { dst: 2, src: 3 }).unwrap();
        assert_eq!(next.regs[2], Some(ConcreteValue::Scalar(1 << 63)));
    }

    #[test]
    fn alu_uninit_operand_rejected() {
        // destination uninitialized
        let err = concrete_step(
            0,
            &ConcreteState::initial(),
            &BpfInsn::AddImm { dst: 2, imm: 1 },
        )
        .unwrap_err();
        assert_eq!(err, ConcreteFailure::UninitializedRead { pc: 0, reg: 2 });
        // source uninitialized
        let state = run(&[BpfInsn::MovImm { dst: 2, imm: 1 }]);
        let err = concrete_step(1, &state, &BpfInsn::AddReg { dst: 2, src: 3 }).unwrap_err();
        assert_eq!(err, ConcreteFailure::UninitializedRead { pc: 1, reg: 3 });
    }

    #[test]
    fn alu_on_pointer_rejected() {
        // SUB on a stack pointer is not allowed (only ADD, #20)
        let err = concrete_step(
            0,
            &ConcreteState::initial(),
            &BpfInsn::SubImm { dst: 10, imm: 8 },
        )
        .unwrap_err();
        assert_eq!(err, ConcreteFailure::PointerArithmetic { pc: 0, reg: 10 });
        // immediate arithmetic on the context pointer is allowed for
        // ADD/SUB (mirror of the abstract, #90); other ops stay rejected
        let next = concrete_step(
            0,
            &ConcreteState::initial(),
            &BpfInsn::AddImm { dst: 1, imm: 8 },
        )
        .unwrap();
        // the ctx address carries the fixed offset (#135)
        assert_eq!(next.regs[1], Some(ConcreteValue::CtxPtr(CTX_BASE + 8)));
        let err = concrete_step(
            0,
            &ConcreteState::initial(),
            &BpfInsn::XorImm { dst: 1, imm: 8 },
        )
        .unwrap_err();
        assert_eq!(err, ConcreteFailure::PointerArithmetic { pc: 0, reg: 1 });
        // register ADD on the context pointer is allowed (mirror of
        // the abstract, #90); SUB keeps it too, other ops stay rejected
        let state = run(&[BpfInsn::MovImm { dst: 2, imm: 8 }]);
        let next = concrete_step(1, &state, &BpfInsn::AddReg { dst: 1, src: 2 }).unwrap();
        assert_eq!(next.regs[1], Some(ConcreteValue::CtxPtr(CTX_BASE + 8)));
        let err = concrete_step(1, &state, &BpfInsn::XorReg { dst: 1, src: 2 }).unwrap_err();
        assert_eq!(err, ConcreteFailure::PointerArithmetic { pc: 1, reg: 1 });
        // stack pointer + stack pointer
        let err = concrete_step(
            0,
            &ConcreteState::initial(),
            &BpfInsn::AddReg { dst: 10, src: 10 },
        )
        .unwrap_err();
        assert_eq!(err, ConcreteFailure::PointerArithmetic { pc: 0, reg: 10 });
    }

    #[test]
    fn stack_ptr_add_imm_ok() {
        let state = run(&[BpfInsn::AddImm { dst: 10, imm: -8 }]);
        assert_eq!(
            state.regs[10],
            Some(ConcreteValue::StackPtr {
                addr: STACK_BASE - 8,
                frameno: 0
            })
        );
    }

    #[test]
    fn stack_ptr_add_imm_widens_without_frame_check() {
        // #87: arithmetic no longer rejects out-of-frame results — the
        // concrete pointer value just moves; access-time checks reject
        // any later out-of-frame access
        let state = run(&[BpfInsn::AddImm { dst: 10, imm: 100 }]);
        assert_eq!(
            state.regs[10],
            Some(ConcreteValue::StackPtr {
                addr: STACK_BASE + 100,
                frameno: 0
            })
        );
        let state = run(&[BpfInsn::AddImm { dst: 10, imm: -520 }]);
        assert_eq!(
            state.regs[10],
            Some(ConcreteValue::StackPtr {
                addr: STACK_BASE - 520,
                frameno: 0
            })
        );
    }

    #[test]
    fn stack_ptr_add_reg_computed() {
        // computed pointer arithmetic (#87): scalar ADD widens the
        // pointer value without a frame check at arithmetic time
        let state = run(&[
            BpfInsn::MovImm { dst: 2, imm: -8 },
            BpfInsn::AddReg { dst: 10, src: 2 },
        ]);
        assert_eq!(
            state.regs[10],
            Some(ConcreteValue::StackPtr {
                addr: STACK_BASE - 8,
                frameno: 0
            })
        );
        // out-of-frame scalar ADD is fine at arithmetic time
        let state = run(&[BpfInsn::MovImm { dst: 2, imm: 8 }]);
        let next = concrete_step(1, &state, &BpfInsn::AddReg { dst: 10, src: 2 }).unwrap();
        assert_eq!(
            next.regs[10],
            Some(ConcreteValue::StackPtr {
                addr: STACK_BASE + 8,
                frameno: 0
            })
        );
    }

    #[test]
    fn stack_roundtrip_preserves_kind() {
        // scalar round-trip
        let state = run(&[
            BpfInsn::MovImm { dst: 2, imm: 42 },
            BpfInsn::StMem {
                src: 2,
                base: 10,
                offset: -8,
                size: crate::insn::MemSize::DW,
            },
            BpfInsn::LdMem {
                dst: 0,
                base: 10,
                offset: -8,
                size: crate::insn::MemSize::DW,
                sign_extend: false,
            },
        ]);
        assert_eq!(state.regs[0], Some(ConcreteValue::Scalar(42)));
        // pointer round-trip: the kind survives spill/fill (#30)
        let state = run(&[
            BpfInsn::AddImm { dst: 10, imm: -8 },
            BpfInsn::StMem {
                src: 10,
                base: 10,
                offset: -16,
                size: crate::insn::MemSize::DW,
            },
            BpfInsn::LdMem {
                dst: 0,
                base: 10,
                offset: -16,
                size: crate::insn::MemSize::DW,
                sign_extend: false,
            },
        ]);
        assert_eq!(
            state.regs[0],
            Some(ConcreteValue::StackPtr {
                addr: STACK_BASE - 8,
                frameno: 0
            })
        );
    }

    #[test]
    fn stack_uninit_read_rejected() {
        let err = concrete_step(
            0,
            &ConcreteState::initial(),
            &BpfInsn::LdMem {
                dst: 0,
                base: 10,
                offset: -8,
                size: crate::insn::MemSize::DW,
                sign_extend: false,
            },
        )
        .unwrap_err();
        assert_eq!(
            err,
            ConcreteFailure::UninitializedStackRead { pc: 0, offset: -8 }
        );
        // spilling an uninitialized register is allowed for a
        // privileged loader (verifier/jump.c): the slot stays
        // uninitialized, so a later load still fails (#158)
        let next = concrete_step(
            0,
            &ConcreteState::initial(),
            &BpfInsn::StMem {
                src: 3,
                base: 10,
                offset: -8,
                size: crate::insn::MemSize::DW,
            },
        )
        .unwrap();
        assert_eq!(next.stack[63], None);
        let err = concrete_step(
            0,
            &next,
            &BpfInsn::LdMem {
                dst: 0,
                base: 10,
                offset: -8,
                size: crate::insn::MemSize::DW,
                sign_extend: false,
            },
        )
        .unwrap_err();
        assert_eq!(
            err,
            ConcreteFailure::UninitializedStackRead { pc: 0, offset: -8 }
        );
    }

    #[test]
    fn stack_offset_checks() {
        // offset pointing away from the frame
        let err = concrete_step(
            0,
            &ConcreteState::initial(),
            &BpfInsn::StMem {
                src: 1,
                base: 10,
                offset: 0,
                size: crate::insn::MemSize::DW,
            },
        )
        .unwrap_err();
        assert_eq!(err, ConcreteFailure::StackOutOfFrame { pc: 0, offset: 0 });
        // offset beyond the frame
        let err = concrete_step(
            0,
            &ConcreteState::initial(),
            &BpfInsn::StMem {
                src: 1,
                base: 10,
                offset: -520,
                size: crate::insn::MemSize::DW,
            },
        )
        .unwrap_err();
        assert_eq!(
            err,
            ConcreteFailure::StackOutOfFrame {
                pc: 0,
                offset: -520
            }
        );
        // misaligned offset
        let err = concrete_step(
            0,
            &ConcreteState::initial(),
            &BpfInsn::StMem {
                src: 1,
                base: 10,
                offset: -7,
                size: crate::insn::MemSize::DW,
            },
        )
        .unwrap_err();
        assert_eq!(
            err,
            ConcreteFailure::MisalignedStackAccess { pc: 0, offset: -7 }
        );
    }

    #[test]
    fn invalid_register_rejected() {
        let err = concrete_step(
            0,
            &ConcreteState::initial(),
            &BpfInsn::MovImm { dst: 11, imm: 1 },
        )
        .unwrap_err();
        assert_eq!(err, ConcreteFailure::InvalidRegister { pc: 0, reg: 11 });
    }

    // ── concrete path exploration (#51) ──────────────────────────────────

    #[test]
    fn run_straight_line_outcome() {
        let program = [BpfInsn::MovImm { dst: 0, imm: 42 }, BpfInsn::Exit];
        let run = run_concrete(&program, &[]).unwrap();
        assert!(!run.inconclusive);
        assert_eq!(run.outcomes.len(), 1);
        assert_eq!(run.outcomes[0].pc, 1);
        assert_eq!(
            run.outcomes[0].state.regs[0],
            Some(ConcreteValue::Scalar(42))
        );
        assert_eq!(run.visited.len(), 2); // pc 0 and pc 1 (exit)
    }

    #[test]
    fn run_deterministic_branch_taken() {
        // r0 = 5 > r1 = 3 → taken, skipping r0 = 0
        let program = vec![
            BpfInsn::MovImm { dst: 0, imm: 5 },
            BpfInsn::MovImm { dst: 1, imm: 3 },
            BpfInsn::Jgt {
                dst: 0,
                src: 1,
                offset: 1,
            },
            BpfInsn::MovImm { dst: 0, imm: 0 },
            BpfInsn::Exit,
        ];
        let run = run_concrete(&program, &[]).unwrap();
        assert_eq!(run.outcomes.len(), 1);
        assert_eq!(
            run.outcomes[0].state.regs[0],
            Some(ConcreteValue::Scalar(5))
        );
    }

    #[test]
    fn run_deterministic_branch_fall() {
        // r0 = 2 is not > r1 = 3 → fall-through executes r0 = 0
        let program = vec![
            BpfInsn::MovImm { dst: 0, imm: 2 },
            BpfInsn::MovImm { dst: 1, imm: 3 },
            BpfInsn::Jgt {
                dst: 0,
                src: 1,
                offset: 1,
            },
            BpfInsn::MovImm { dst: 0, imm: 0 },
            BpfInsn::Exit,
        ];
        let run = run_concrete(&program, &[]).unwrap();
        assert_eq!(run.outcomes.len(), 1);
        assert_eq!(
            run.outcomes[0].state.regs[0],
            Some(ConcreteValue::Scalar(0))
        );
    }

    #[test]
    fn run_branch_only_visits_taken_side() {
        // taken jump skips pc 3 and pc 4 — they must not appear in visited
        let program = vec![
            BpfInsn::MovImm { dst: 0, imm: 5 },
            BpfInsn::MovImm { dst: 1, imm: 3 },
            BpfInsn::Jgt {
                dst: 0,
                src: 1,
                offset: 2,
            },
            BpfInsn::MovImm { dst: 0, imm: 0 },
            BpfInsn::MovImm { dst: 0, imm: 9 },
            BpfInsn::Exit,
        ];
        let run = run_concrete(&program, &[]).unwrap();
        assert_eq!(
            run.outcomes[0].state.regs[0],
            Some(ConcreteValue::Scalar(5))
        );
        assert!(!run.visited.iter().any(|(pc, _)| *pc == 3));
        assert!(!run.visited.iter().any(|(pc, _)| *pc == 4));
    }

    #[test]
    fn run_bounded_loop_terminates() {
        // #46-style loop: r0 accumulates 100 iterations
        let program = vec![
            BpfInsn::MovImm { dst: 0, imm: 0 },
            BpfInsn::MovImm { dst: 1, imm: 0 },
            BpfInsn::MovImm { dst: 2, imm: 100 },
            BpfInsn::AddImm { dst: 0, imm: 1 }, // pc 3 = loop head
            BpfInsn::AddImm { dst: 1, imm: 1 },
            BpfInsn::Jlt {
                dst: 1,
                src: 2,
                offset: -3,
            },
            BpfInsn::Exit,
        ];
        let run = run_concrete(&program, &[3]).unwrap();
        assert!(!run.inconclusive);
        assert_eq!(run.outcomes.len(), 1);
        assert_eq!(
            run.outcomes[0].state.regs[0],
            Some(ConcreteValue::Scalar(100))
        );
    }

    #[test]
    fn run_non_terminating_loop_inconclusive() {
        // r0 += 1; goto -2 — the state at the loop head changes forever
        let program = vec![
            BpfInsn::MovImm { dst: 0, imm: 0 },
            BpfInsn::AddImm { dst: 0, imm: 1 },
            BpfInsn::Jmp { offset: -2 },
        ];
        let run = run_concrete(&program, &[1]).unwrap();
        assert!(run.inconclusive);
    }

    #[test]
    fn run_helper_seed_fork() {
        // get_prandom_u32 (7): unknown scalar → default seeds
        let program = vec![BpfInsn::Call { imm: 7 }, BpfInsn::Exit];
        let run = run_concrete(&program, &[]).unwrap();
        assert!(!run.inconclusive);
        let mut r0s: Vec<Option<ConcreteValue>> =
            run.outcomes.iter().map(|o| o.state.regs[0]).collect();
        r0s.sort_by_key(|r| match r {
            Some(ConcreteValue::Scalar(v)) => *v,
            _ => u64::MAX,
        });
        assert_eq!(r0s.len(), 3);
        assert_eq!(r0s[0], Some(ConcreteValue::Scalar(0)));
        assert_eq!(r0s[1], Some(ConcreteValue::Scalar(1)));
        assert_eq!(r0s[2], Some(ConcreteValue::Scalar(u64::MAX)));
    }

    #[test]
    fn run_base_helper_seed_fork() {
        // the no-argument base helpers (5, 8, 14, 15, 42, 80, 118,
        // 125, 160, 208) fork over the same default seeds as
        // get_prandom_u32 (7) — mirrors the abstract unknown-scalar
        // return (mseed-52555-5091 shape, mseed-65537-4391
        // socket-filter set; ids per include/uapi/linux/bpf.h, #171)
        for imm in [5, 14, 15, 42, 80, 118, 125, 160, 208] {
            let program = vec![BpfInsn::Call { imm }, BpfInsn::Exit];
            let run = run_concrete(&program, &[]).unwrap();
            assert!(!run.inconclusive, "helper {imm}");
            let mut r0s: Vec<Option<ConcreteValue>> =
                run.outcomes.iter().map(|o| o.state.regs[0]).collect();
            r0s.sort_by_key(|r| match r {
                Some(ConcreteValue::Scalar(v)) => *v,
                _ => u64::MAX,
            });
            assert_eq!(r0s.len(), 3, "helper {imm}");
            assert_eq!(r0s[0], Some(ConcreteValue::Scalar(0)), "helper {imm}");
            assert_eq!(r0s[1], Some(ConcreteValue::Scalar(1)), "helper {imm}");
            assert_eq!(
                r0s[2],
                Some(ConcreteValue::Scalar(u64::MAX)),
                "helper {imm}"
            );
        }
    }

    #[test]
    fn run_smp_processor_id_seeds_follow_nr_cpu_ids() {
        // helper 8 (bpf_get_smp_processor_id) is bounded to
        // [0, nr_cpu_ids - 1] (#203): one CPU yields the constant 0,
        // four CPUs fork over seeds inside [0, 3].
        let program = vec![BpfInsn::Call { imm: 8 }, BpfInsn::Exit];
        let one = ConcreteLimits {
            nr_cpu_ids: 1,
            ..ConcreteLimits::default()
        };
        let run = run_concrete_with_limits(&program, &[], &one).unwrap();
        assert_eq!(run.outcomes.len(), 1);
        assert_eq!(
            run.outcomes[0].state.regs[0],
            Some(ConcreteValue::Scalar(0))
        );

        let four = ConcreteLimits {
            nr_cpu_ids: 4,
            ..ConcreteLimits::default()
        };
        let run = run_concrete_with_limits(&program, &[], &four).unwrap();
        let mut r0s: Vec<u64> = run
            .outcomes
            .iter()
            .map(|o| match o.state.regs[0] {
                Some(ConcreteValue::Scalar(v)) => v,
                other => panic!("unexpected r0 {other:?}"),
            })
            .collect();
        r0s.sort_unstable();
        r0s.dedup();
        assert_eq!(r0s, vec![0, 1, 3]);

        // with one CPU `if r0 == 0` is statically taken: the
        // fall-through (pc 2) is never visited; with four CPUs both
        // branches are explored
        let branch = vec![
            BpfInsn::Call { imm: 8 },
            BpfInsn::JeqImm {
                dst: 0,
                imm: 0,
                offset: 1,
            },
            BpfInsn::MovImm { dst: 0, imm: 7 },
            BpfInsn::Exit,
        ];
        let run = run_concrete_with_limits(&branch, &[], &one).unwrap();
        assert!(run.visited.iter().all(|(pc, _)| *pc != 2));
        assert_eq!(
            run.outcomes[0].state.regs[0],
            Some(ConcreteValue::Scalar(0))
        );
        let run = run_concrete_with_limits(&branch, &[], &four).unwrap();
        assert!(run.visited.iter().any(|(pc, _)| *pc == 2));
        assert!(
            run.outcomes
                .iter()
                .any(|o| o.state.regs[0] == Some(ConcreteValue::Scalar(7)))
        );
    }

    #[test]
    fn run_helper_call_clobbers_args() {
        let program = vec![
            BpfInsn::MovImm { dst: 2, imm: 5 },
            BpfInsn::Call { imm: 7 },
            BpfInsn::Exit,
        ];
        let run = run_concrete(&program, &[]).unwrap();
        // after the call, R1..R5 are clobbered and R0 holds a seed
        let call_successor = run
            .visited
            .iter()
            .find(|(pc, _)| *pc == 2)
            .expect("call successor visited");
        assert_eq!(call_successor.1.regs[2], None);
        assert!(matches!(
            call_successor.1.regs[0],
            Some(ConcreteValue::Scalar(_))
        ));
    }

    #[test]
    fn run_unknown_helper() {
        let program = vec![BpfInsn::Call { imm: 999 }];
        let err = run_concrete(&program, &[]).unwrap_err();
        assert_eq!(err, ConcreteFailure::UnknownHelper { pc: 0, imm: 999 });
    }

    #[test]
    fn run_helper_arg_mismatch() {
        // map_lookup (1) expects R1 = PtrToMap, but R1 is the context
        // pointer at entry (mirror of the invalid_helper_argument fixture)
        let program = vec![BpfInsn::Call { imm: 1 }];
        let err = run_concrete(&program, &[]).unwrap_err();
        assert_eq!(err, ConcreteFailure::HelperArgMismatch { pc: 0, arg: 1 });
    }

    // ── Immediate compares (BPF_J*_K, #57) ───────────────────────────────────

    #[test]
    fn run_imm_compare_deterministic() {
        // a concrete immediate compare takes exactly one successor:
        // r1 = 5; jeq r1, 5, +1 → taken (the fall-through is never
        // explored)
        let program = vec![
            BpfInsn::MovImm { dst: 0, imm: 1 },
            BpfInsn::MovImm { dst: 1, imm: 5 },
            BpfInsn::JeqImm {
                dst: 1,
                imm: 5,
                offset: 1,
            },
            BpfInsn::Exit, // fall-through (never reached)
            BpfInsn::Exit, // taken target
        ];
        let run = run_concrete(&program, &[]).unwrap();
        assert!(!run.inconclusive);
        assert!(
            run.visited.iter().all(|(pc, _)| *pc != 3),
            "the fall-through must not be explored"
        );
        assert_eq!(run.outcomes.len(), 1);
    }

    #[test]
    fn run_jsgt_imm_negative_sign_extends() {
        // the imm sign-extends to 64 bits like the kernel:
        // r1 = 0; jsgt r1, -1 → 0 > -1 signed → taken
        let program = vec![
            BpfInsn::MovImm { dst: 0, imm: 1 },
            BpfInsn::MovImm { dst: 1, imm: 0 },
            BpfInsn::JsgtImm {
                dst: 1,
                imm: -1,
                offset: 1,
            },
            BpfInsn::Exit,
            BpfInsn::Exit,
        ];
        let run = run_concrete(&program, &[]).unwrap();
        assert!(!run.inconclusive);
        assert!(
            run.visited.iter().all(|(pc, _)| *pc != 3),
            "the fall-through must not be explored"
        );
    }

    #[test]
    fn run_imm_compare_pointer_allowed() {
        // a pointer compared to an immediate is a privileged comparison
        // (allow_ptr_leaks); r1 = CtxPtr at entry, both outcomes land on
        // the exit
        let program = vec![
            BpfInsn::JeqImm {
                dst: 1,
                imm: 0,
                offset: 0,
            },
            BpfInsn::MovImm { dst: 0, imm: 0 },
            BpfInsn::Exit,
        ];
        assert!(run_concrete(&program, &[]).is_ok());
    }

    #[test]
    fn run_pointer_ordering_rejected() {
        // ordering on same-kind pointers (r10 vs r10)
        let program = vec![BpfInsn::Jgt {
            dst: 10,
            src: 10,
            offset: 1,
        }];
        let err = run_concrete(&program, &[]).unwrap_err();
        assert_eq!(
            err,
            ConcreteFailure::InvalidComparison {
                pc: 0,
                dst: 10,
                src: 10
            }
        );
        // mixed pointer/scalar comparison is a privileged comparison
        // (allow_ptr_leaks): the concrete model compares the addresses
        // and runs the program; the unprivileged kernel rejects it
        let program = vec![
            BpfInsn::MovImm { dst: 0, imm: 0 },
            BpfInsn::MovImm { dst: 2, imm: 5 },
            BpfInsn::Jgt {
                dst: 10,
                src: 2,
                offset: 0, // both outcomes land on the exit
            },
            BpfInsn::Exit,
        ];
        assert!(run_concrete(&program, &[]).is_ok());
    }

    #[test]
    fn run_pointer_equality_ok() {
        // r10 == r10 → taken, skipping r0 = 0
        let program = vec![
            BpfInsn::Jeq {
                dst: 10,
                src: 10,
                offset: 1,
            },
            BpfInsn::MovImm { dst: 0, imm: 0 },
            BpfInsn::MovImm { dst: 0, imm: 1 },
            BpfInsn::Exit,
        ];
        let run = run_concrete(&program, &[]).unwrap();
        assert_eq!(
            run.outcomes[0].state.regs[0],
            Some(ConcreteValue::Scalar(1))
        );
    }

    #[test]
    fn run_exit_with_uninit_r0() {
        let program = vec![BpfInsn::Exit];
        let err = run_concrete(&program, &[]).unwrap_err();
        assert_eq!(err, ConcreteFailure::UninitializedRead { pc: 0, reg: 0 });
    }

    #[test]
    fn run_jump_out_of_program_is_internal_error() {
        // defensive: the structural pass rejects this before the driver
        let program = vec![BpfInsn::Jmp { offset: 100 }, BpfInsn::Exit];
        let err = run_concrete(&program, &[]).unwrap_err();
        assert_eq!(err, ConcreteFailure::InternalError { pc: 101 });
    }

    // ── abstract↔concrete coverage checker (#52) ─────────────────────────

    /// The abstract states for `[r0 = 42, exit]`: initial at pc 0, a
    /// state with `r0 = 42` at pc 1 — cleaned with each pc's liveness
    /// masks, exactly like the mini's coverage states (#97).
    fn abstract_states_for_constant_program(r0_at_exit: i64) -> HashMap<u32, Vec<VerifierState>> {
        let program = [BpfInsn::MovImm { dst: 0, imm: 42 }, BpfInsn::Exit];
        let liveness = analyze(&program);
        let mut abstract_states: HashMap<u32, Vec<VerifierState>> = HashMap::new();
        let mut initial = VerifierState::initial();
        clean_state(
            &mut initial,
            liveness.live_regs_before(0),
            liveness.live_stack_before(0),
        );
        abstract_states.insert(0, vec![initial]);
        let mut at_exit = VerifierState::initial();
        let mut bounds = ScalarBounds::constant(r0_at_exit);
        bounds.precise = true; // precise: the coverage test targets the range check
        at_exit.regs[0] = RegState::Scalar(bounds);
        clean_state(
            &mut at_exit,
            liveness.live_regs_before(1),
            liveness.live_stack_before(1),
        );
        abstract_states.insert(1, vec![at_exit]);
        abstract_states
    }

    #[test]
    fn check_coverage_clean_run() {
        let program = [BpfInsn::MovImm { dst: 0, imm: 42 }, BpfInsn::Exit];
        let run = run_concrete(&program, &[]).unwrap();
        let abstract_states = abstract_states_for_constant_program(42);
        assert_eq!(check_coverage(&abstract_states, &run), vec![]);
    }

    #[test]
    fn check_coverage_detects_unsound() {
        // the abstract state at pc 1 covers only 41, not the concrete 42
        let program = [BpfInsn::MovImm { dst: 0, imm: 42 }, BpfInsn::Exit];
        let run = run_concrete(&program, &[]).unwrap();
        let abstract_states = abstract_states_for_constant_program(41);
        let violations = check_coverage(&abstract_states, &run);
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].pc, 1);
        assert_eq!(violations[0].kind, CoverageKind::NotCovered);
        assert_eq!(violations[0].abstract_states.len(), 1);
    }

    #[test]
    fn check_coverage_detects_missing_pc() {
        let program = [BpfInsn::MovImm { dst: 0, imm: 42 }, BpfInsn::Exit];
        let run = run_concrete(&program, &[]).unwrap();
        // pc 1 (exit) is missing from the abstract side (the pc 0 entry
        // is the cleaned initial state, like the mini's coverage map)
        let liveness = analyze(&program);
        let mut initial = VerifierState::initial();
        clean_state(
            &mut initial,
            liveness.live_regs_before(0),
            liveness.live_stack_before(0),
        );
        let mut abstract_states: HashMap<u32, Vec<VerifierState>> = HashMap::new();
        abstract_states.insert(0, vec![initial]);
        let violations = check_coverage(&abstract_states, &run);
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].pc, 1);
        assert_eq!(violations[0].kind, CoverageKind::AbstractMissedPc);
        assert!(violations[0].abstract_states.is_empty());
    }

    #[test]
    fn check_coverage_initial_mismatch() {
        // abstract pc 0 has the WRONG type for a register that is live
        // there (R1 is read by the store), the concrete has the context
        // pointer → NotCovered at pc 0
        let program = [
            BpfInsn::StMem {
                src: 1,
                base: 10,
                offset: -8,
                size: crate::insn::MemSize::DW,
            },
            BpfInsn::MovImm { dst: 0, imm: 42 },
            BpfInsn::Exit,
        ];
        let run = run_concrete(&program, &[]).unwrap();
        let liveness = analyze(&program);
        let mut wrong_initial = VerifierState::initial();
        wrong_initial.regs[1] = RegState::Scalar(ScalarBounds::constant(0));
        clean_state(
            &mut wrong_initial,
            liveness.live_regs_before(0),
            liveness.live_stack_before(0),
        );
        let mut abstract_states: HashMap<u32, Vec<VerifierState>> = HashMap::new();
        abstract_states.insert(0, vec![wrong_initial]);
        let violations = check_coverage(&abstract_states, &run);
        // pc 0 is the intended mismatch; pcs 1-2 are missed (the map
        // only covers pc 0)
        assert_eq!(violations.len(), 3);
        assert_eq!(violations[0].pc, 0);
        assert_eq!(violations[0].kind, CoverageKind::NotCovered);
    }

    #[test]
    fn check_coverage_end_to_end_accept() {
        // a branched program with a helper call: the abstract pass and
        // the concrete run must agree (no violations)
        let program = vec![
            BpfInsn::MovImm { dst: 0, imm: 0 },
            BpfInsn::Call { imm: 7 }, // r0 = prandom (unknown scalar)
            BpfInsn::MovImm { dst: 1, imm: 10 },
            BpfInsn::Jgt {
                dst: 0,
                src: 1,
                offset: 0,
            },
            BpfInsn::Exit,
        ];
        let (_, abstract_states) =
            crate::mini::verify_mini_with_states(&program, &[], &Default::default()).unwrap();
        let run = run_concrete(&program, &[]).unwrap();
        assert!(!run.inconclusive);
        assert_eq!(check_coverage(&abstract_states, &run), vec![]);
    }

    #[test]
    fn render_report_readable() {
        let program = [BpfInsn::MovImm { dst: 0, imm: 42 }, BpfInsn::Exit];
        let run = run_concrete(&program, &[]).unwrap();
        let abstract_states = abstract_states_for_constant_program(41);
        let violations = check_coverage(&abstract_states, &run);
        let report = render_coverage_report(&violations, &program);
        assert!(report.contains("coverage violation at insn 1"));
        assert!(report.contains("NOT COVERED"));
        assert!(report.contains("1: exit")); // disassembled instruction
        assert!(report.contains("Scalar(42)")); // concrete value
        assert!(report.contains("SCALAR(s:41..41")); // abstract candidate
    }

    #[test]
    fn render_report_distinguishes_kinds() {
        // an unsoundness and a precision case must render differently
        let program = [BpfInsn::MovImm { dst: 0, imm: 42 }, BpfInsn::Exit];
        let run = run_concrete(&program, &[]).unwrap();

        let unsound_states = abstract_states_for_constant_program(41);
        let unsound = check_coverage(&unsound_states, &run);
        assert_eq!(unsound.len(), 1);
        let report = render_coverage_report(&unsound, &program);
        assert!(report.contains("NOT COVERED"));
        assert!(!report.contains("ABSTRACT MISSED PC"));

        // precision case: the abstract never visited pc 1 (the pc 0
        // entry is the cleaned initial state)
        let liveness = analyze(&program);
        let mut initial = VerifierState::initial();
        clean_state(
            &mut initial,
            liveness.live_regs_before(0),
            liveness.live_stack_before(0),
        );
        let mut missing: HashMap<u32, Vec<VerifierState>> = HashMap::new();
        missing.insert(0, vec![initial]);
        let precision = check_coverage(&missing, &run);
        assert_eq!(precision.len(), 1);
        assert_eq!(precision[0].kind, CoverageKind::AbstractMissedPc);
        let report = render_coverage_report(&precision, &program);
        assert!(report.contains("ABSTRACT MISSED PC"));
        assert!(!report.contains("NOT COVERED"));
    }
}

#[cfg(test)]
mod no_exit_tests {
    use super::*;
    use crate::insn::BpfInsn;

    /// A deduplicated self-loop never reaches an exit: the run must be
    /// flagged `no_exit` (never terminates) instead of a SAFE outcome.
    /// Regression: the concrete cross-check used to report such
    /// programs as "executes concretely — precision candidate" while
    /// the kernel rejects them as infinite loops.
    #[test]
    fn self_loop_run_is_no_exit() {
        // r0 = 0; r0 = prandom(); if r0 >= r0 goto -2  (always taken)
        // the fall-through (r0 = 1; exit) is unreachable in concrete
        // execution because r0 >= r0 is always true.
        let program = vec![
            BpfInsn::MovImm { dst: 0, imm: 0 },
            BpfInsn::Call { imm: 7 },
            BpfInsn::Jge {
                dst: 0,
                src: 0,
                offset: -2,
            },
            BpfInsn::MovImm { dst: 0, imm: 1 },
            BpfInsn::Exit,
        ];
        let subprogs = crate::cfg::add_subprog(&program).unwrap();
        let loop_heads = crate::cfg::check_cfg(&program, &subprogs).unwrap();
        let run = run_concrete(&program, &loop_heads).unwrap();
        assert!(run.no_exit, "run must be flagged non-terminating");
        assert!(run.outcomes.is_empty());
        assert!(!run.inconclusive);
    }

    /// A terminating program with a real (bounded) loop reaches an exit
    /// and is not flagged.
    #[test]
    fn bounded_loop_reaches_exit() {
        // r2 = 3; loop: r2 -= 1; if r2 > 0 goto -2; r0 = 0; exit
        let program = vec![
            BpfInsn::MovImm { dst: 2, imm: 3 },
            BpfInsn::SubImm { dst: 2, imm: 1 },
            BpfInsn::JgtImm {
                dst: 2,
                imm: 0,
                offset: -2,
            },
            BpfInsn::MovImm { dst: 0, imm: 0 },
            BpfInsn::Exit,
        ];
        let subprogs = crate::cfg::add_subprog(&program).unwrap();
        let loop_heads = crate::cfg::check_cfg(&program, &subprogs).unwrap();
        let run = run_concrete(&program, &loop_heads).unwrap();
        assert!(!run.no_exit, "bounded loop must reach exit");
        assert!(!run.outcomes.is_empty());
    }
}

#[cfg(test)]
mod unwind_tests {
    use super::*;

    fn unwind_program(callee_exit: BpfInsn) -> Vec<BpfInsn> {
        vec![
            BpfInsn::CallSub { offset: 5 },
            BpfInsn::UnwindGoto { offset: 2 },
            BpfInsn::MovImm { dst: 0, imm: 7 },
            BpfInsn::Exit,
            BpfInsn::MovImm { dst: 0, imm: 42 },
            BpfInsn::Exit,
            BpfInsn::MovImm { dst: 0, imm: 5 },
            callee_exit,
        ]
    }

    #[test]
    fn concrete_unwind_goto_takes_landing_pad() {
        let program = unwind_program(BpfInsn::UnwindExit);
        let subprogs = crate::cfg::add_subprog(&program).unwrap();
        let heads = crate::cfg::check_cfg(&program, &subprogs).unwrap();
        let run = run_concrete(&program, &heads).unwrap();
        assert_eq!(run.outcomes.len(), 1);
        assert_eq!(run.outcomes[0].pc, 5);
        assert_eq!(
            run.outcomes[0].state.regs[0],
            Some(ConcreteValue::Scalar(42))
        );
        assert!(!run.inconclusive);
    }

    #[test]
    fn concrete_unwind_goto_falls_through_on_ordinary_exit() {
        let program = unwind_program(BpfInsn::Exit);
        let subprogs = crate::cfg::add_subprog(&program).unwrap();
        let heads = crate::cfg::check_cfg(&program, &subprogs).unwrap();
        let run = run_concrete(&program, &heads).unwrap();
        assert_eq!(run.outcomes.len(), 1);
        assert_eq!(run.outcomes[0].pc, 3);
        assert_eq!(
            run.outcomes[0].state.regs[0],
            Some(ConcreteValue::Scalar(7))
        );
    }

    #[test]
    fn concrete_unwind_propagates_without_unwind_goto() {
        let program = vec![
            BpfInsn::CallSub { offset: 1 },
            BpfInsn::Exit,
            BpfInsn::MovImm { dst: 0, imm: 5 },
            BpfInsn::UnwindExit,
        ];
        let subprogs = crate::cfg::add_subprog(&program).unwrap();
        let heads = crate::cfg::check_cfg(&program, &subprogs).unwrap();
        let run = run_concrete(&program, &heads).unwrap();
        assert_eq!(run.outcomes.len(), 1);
        assert_eq!(run.outcomes[0].pc, 1);
        assert_eq!(
            run.outcomes[0].state.regs[0],
            Some(ConcreteValue::Scalar(5))
        );
        assert!(run.outcomes[0].state.unwound);
    }

    #[test]
    fn concrete_unwind_goto_placement_rejected() {
        let program = vec![
            BpfInsn::MovImm { dst: 0, imm: 0 },
            BpfInsn::UnwindGoto { offset: 0 },
            BpfInsn::Exit,
        ];
        let err = run_concrete(&program, &[]).unwrap_err();
        assert!(
            matches!(err, ConcreteFailure::InvalidUnwind { pc: 1, .. }),
            "{err:?}"
        );
        assert!(err.to_string().contains("unwind_goto"));
    }

    #[test]
    fn ctx_store_writable_and_readonly_fields() {
        use crate::prog_type::ProgType;
        let sched = ConcreteState::initial_with(ProgType::SchedCls);
        let state = concrete_step(0, &sched, &BpfInsn::MovImm { dst: 0, imm: 0 }).unwrap();
        // writable field: mark (offset 8, size 4); the ctx pointer and the
        // source register are unchanged
        let next = concrete_step(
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
        assert_eq!(next.regs[1], Some(ConcreteValue::CtxPtr(CTX_BASE)));
        assert_eq!(next.regs[0], state.regs[0]);
        // immediate store into a writable field
        concrete_step(
            1,
            &state,
            &BpfInsn::StMemImm {
                imm: 1,
                base: 1,
                offset: 8,
                size: crate::insn::MemSize::W,
            },
        )
        .unwrap();
        // read-only field
        let err = concrete_step(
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
        assert_eq!(
            err,
            ConcreteFailure::InvalidCtxAccess {
                pc: 1,
                off: 160,
                size: 4,
            }
        );
        assert!(err.to_string().contains("invalid bpf_context access"));
        // unaligned store
        let err = concrete_step(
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
        assert_eq!(
            err,
            ConcreteFailure::MisalignedCtxAccess {
                pc: 1,
                off: 49,
                size: 2,
            }
        );
        // uninitialized source
        let err = concrete_step(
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
        assert_eq!(err, ConcreteFailure::UninitializedRead { pc: 1, reg: 2 });
        // unmodelled program type is an unsupported surface
        let lookup = ConcreteState::initial_with(ProgType::SkLookup);
        let lookup = concrete_step(0, &lookup, &BpfInsn::MovImm { dst: 0, imm: 0 }).unwrap();
        let err = concrete_step(
            1,
            &lookup,
            &BpfInsn::StMemImm {
                imm: 0,
                base: 1,
                offset: 8,
                size: crate::insn::MemSize::W,
            },
        )
        .unwrap_err();
        assert!(
            matches!(err, ConcreteFailure::CtxStoreUnsupported { .. }),
            "{err:?}"
        );
        assert!(err.to_string().contains("ctx store of unmodeled field"));
    }
}

#[cfg(test)]
mod fp_in_r0_tests {
    use super::*;
    use crate::insn::BpfInsn;

    /// Issue #228: `fp_in_r0` — `r1 = 0; call sub (+2); r0 = 0; exit;
    /// sub: r0 = r10; exit`. The kernel ACCEPTs it: hide_returned_stack_ptrs
    /// hides the returned stack pointer, so the caller overwriting R0 is
    /// legal and the run must reach the main exit.
    #[test]
    fn returned_stack_pointer_overwritten_by_the_caller_runs_clean() {
        let program = vec![
            BpfInsn::MovImm { dst: 1, imm: 0 },  // pc 0
            BpfInsn::CallSub { offset: 2 },      // pc 1 -> pc 4
            BpfInsn::MovImm { dst: 0, imm: 0 },  // pc 2: overwrite R0
            BpfInsn::Exit,                       // pc 3
            BpfInsn::MovReg { dst: 0, src: 10 }, // pc 4: leave R10 in R0
            BpfInsn::Exit,                       // pc 5
        ];
        let subprogs = crate::cfg::add_subprog(&program).unwrap();
        let heads = crate::cfg::check_cfg(&program, &subprogs).unwrap();
        let run = run_concrete(&program, &heads).unwrap();
        assert_eq!(run.outcomes.len(), 1);
        assert_eq!(run.outcomes[0].pc, 3);
        assert_eq!(
            run.outcomes[0].state.regs[0],
            Some(ConcreteValue::Scalar(0))
        );
    }

    /// Issue #228: `fp_in_r0_bad` — the caller reads R0 after the call.
    /// Kernel: REJECT "the caller cannot read the stack pointer in R0" /
    /// "R0 !read_ok".
    #[test]
    fn caller_reading_the_returned_stack_pointer_is_an_uninitialized_read() {
        let program = vec![
            BpfInsn::MovImm { dst: 1, imm: 0 },  // pc 0
            BpfInsn::CallSub { offset: 3 },      // pc 1 -> pc 5
            BpfInsn::MovReg { dst: 0, src: 0 },  // pc 2: read the hidden R0
            BpfInsn::MovImm { dst: 0, imm: 0 },  // pc 3
            BpfInsn::Exit,                       // pc 4
            BpfInsn::MovReg { dst: 0, src: 10 }, // pc 5: leave R10 in R0
            BpfInsn::Exit,                       // pc 6
        ];
        let subprogs = crate::cfg::add_subprog(&program).unwrap();
        let heads = crate::cfg::check_cfg(&program, &subprogs).unwrap();
        let err = run_concrete(&program, &heads).unwrap_err();
        assert!(
            matches!(err, ConcreteFailure::UninitializedRead { pc: 2, reg: 0 }),
            "{err:?}"
        );
    }
}
