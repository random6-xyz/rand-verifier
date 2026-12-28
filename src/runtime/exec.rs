// ── Sanitizing runtime executor ─────────────────────────────────────────────
//!
//! One deterministic execution of decoded eBPF bytecode with byte-granular
//! definedness and explicit pointer provenance. Every memory access is
//! validated before it happens; the first violation is returned with its
//! pc, region, offset, width and value provenance.
//!
//! Surface notes (reviewed, deliberately not modeled here — a program that
//! uses one of them reports [`RuntimeStatus::Unsupported`], never a
//! guessed verdict):
//!
//! - `may_goto` / open-coded iterators: `BPF_JCOND` selector 0 is rejected
//!   at decode time (`src/insn.rs`), so no runtime representation exists.
//!   Open-coded iterator kfuncs (`bpf_iter_*`) are likewise outside the
//!   verified kfunc table; unbounded `may_goto` loops would also need the
//!   verifier's convergence bookkeeping the runtime does not track.
//! - callbacks (`BPF_PSEUDO_FUNC` ldimm64 + `bpf_loop`/`bpf_for_each_map_elem`
//!   function arguments): the decoder does not produce a function pointer
//!   value, so callback helper ids stay unknown helpers (unsupported).
//! - arenas (`BPF_MAP_TYPE_ARENA`, `BPF_ADDR_SPACE_CAST`): no map type or
//!   address-space cast exists in the model.
//! - BTF pointer field access (`check_ptr_to_btf_access`): a BTF object
//!   pointer is only valid as a kfunc argument; dereferencing it is
//!   unsupported (the kernel allows it only for privileged programs —
//!   `allow_ptr_leaks`, CAP_PERFMON/CAP_SYS_ADMIN).
//! - verifier rewrites and speculative sanitization: the runtime executes
//!   the *pre-rewrite* program. The kernel's `bpf_obj_new`→`_impl` rewrite,
//!   the `may_goto`/unwind bookkeeping and the ALU sanitization inserted by
//!   `sanitize_ptr_alu()` change the executed instruction stream/values, so
//!   a model-only violation at a sanitized pointer arithmetic site still
//!   needs the kernel column (or `xlated_prog_insns`) for confirmation.
//! - exceptions: the `unwind_goto`/`unwind_exit` instructions are modeled
//!   (see `step`); `bpf_throw` is a kfunc outside the verified table, so a
//!   throw path is unsupported rather than modeled.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::env::{MapInfo, MapType};
use crate::exec::{AluOp, AluWidth, alu_const32, alu_const64, branch_target};
use crate::helper::{
    ArgType, HelperReturn, KfuncArgKind, KfuncOp, KfuncReturnKind, helper_prototype,
    kfunc_prototype, kfunc_runtime_contract, mem_size_or_zero_args,
};
use crate::insn::{BpfInsn, Jmp32Op, MemSize, MulHigh, disassemble};
use crate::prog_type::ProgType;
use crate::state::{MAX_CALL_FRAMES, NUM_REGS};

/// Upper bound of a JIT stack frame (`MAX_BPF_STACK_JIT = 2048` on
/// bpf-next x86_64); the active bound is `RuntimeConfig::stack_limit`.
const MAX_STACK_SIZE: usize = 2048;

/// Cap on distinct recorded values per (pc, register) to bound loops.
const MAX_REGISTER_OBSERVATIONS: usize = 64;

/// Errno values the dynptr/ringbuf helpers return (`include/uapi/asm-generic/errno-base.h`).
const EINVAL: u64 = -22i64 as u64;
const E2BIG: u64 = -7i64 as u64;

/// Upper bound on a modelled ring buffer's capacity and on a single
/// reservation (#227). The kernel's `RINGBUF_MAX_RECORD_SZ` is `UINT_MAX/4`;
/// the model caps both so map metadata cannot make it allocate unbounded
/// memory.
const RINGBUF_MODEL_CAPACITY: u64 = 1 << 20;

/// `BPF_RINGBUF_HDR_SZ` (`kernel/bpf/ringbuf.c`): every reservation carries an
/// 8-byte header that counts towards the ring's occupancy.
const RINGBUF_HDR_SZ: u64 = 8;

/// `PAGE_SIZE`: the kernel only accepts ring buffers that are a power of two
/// and page aligned (`ringbuf_map_alloc`), so the model never goes below a
/// page.
const RINGBUF_MIN_CAPACITY: u64 = 4096;

/// Per-execution cap on the bytes retained by live ring buffer reservations
/// (#227). Reaching it is a model limitation (`Unsupported`), not a program
/// violation.
const MAX_RINGBUF_RETAINED_BYTES: usize = 8 << 20;

/// `DYNPTR_MAX_SIZE` (`kernel/bpf/helpers.c`): the upper 8 bits of the
/// dynptr size are reserved.
const DYNPTR_MAX_SIZE: u64 = (1 << 24) - 1;

/// `struct __sk_buff` packet pointer fields (`include/uapi/linux/bpf.h`).
const SKB_DATA_OFF: i32 = 76;
const SKB_DATA_END_OFF: i32 = 80;
/// `struct xdp_md` packet pointer fields.
const XDP_DATA_OFF: i32 = 0;
const XDP_DATA_END_OFF: i32 = 4;

/// Namespace tag for BTF object identities carried in the `MapObject`
/// pointer region. `PtrRegion` is the shared report/trace vocabulary and is
/// deliberately not extended for this runtime-only identity; real map fds
/// are small positive integers, so the tagged range is unambiguous.
/// Object pointers are never handed to map helpers or dereferenced (see
/// `load_value`/`store_value`/`map_arg`), which keeps the reuse contained.
const BTF_OBJECT_FD_TAG: u32 = 0xf000_0000;
const BTF_OBJECT_FD_MASK: u32 = 0x0fff_ffff;

/// Bound on the runtime BTF object table (each seeded kptr slot creates at
/// most one object, so the table stays bounded by program size).
const MAX_BTF_OBJECTS: usize = 64;

use super::solve::{MAX_BRANCHES, SymState, SymVal};
use super::{
    BranchConstraint, BranchOp, GapClass, MAX_EXEC_MAP_BYTES, MAX_EXEC_MAP_CELLS,
    MAX_MAP_VALUE_BYTES, Origin, Ptr, PtrRegion, RegObservation, RtValue, RuntimeConfig,
    RuntimeInput, RuntimeOutcome, RuntimeStatus, TraceSummary, Violation,
};

type R<T> = Result<T, ExecError>;

enum ExecError {
    Violation(Violation),
    Unsupported { pc: u32, reason: String },
}

enum Step {
    Next(u32),
    Exit(Option<u64>),
}

#[derive(Clone)]
struct StackFrame {
    bytes: [u8; MAX_STACK_SIZE],
    defined: [bool; MAX_STACK_SIZE],
    /// A full 8-byte aligned slot written with a pointer keeps its
    /// provenance (spill/fill roundtrip).
    slot_ptrs: [Option<Ptr>; MAX_STACK_SIZE / 8],
}

impl StackFrame {
    fn new() -> Self {
        Self {
            bytes: [0u8; MAX_STACK_SIZE],
            defined: [false; MAX_STACK_SIZE],
            slot_ptrs: [None; MAX_STACK_SIZE / 8],
        }
    }
}

#[derive(Clone, Copy)]
struct SavedRegs {
    regs: [Option<RtValue>; NUM_REGS],
    ret_pc: u32,
    unwound: bool,
}

struct MapCell {
    bytes: Vec<u8>,
    defined: Vec<bool>,
}

struct RingSlice {
    bytes: Vec<u8>,
    defined: Vec<bool>,
    released: bool,
    /// Ring map fd this reservation was made on.
    map_fd: u32,
    /// Ring bytes the reservation occupies
    /// (`round_up(size + BPF_RINGBUF_HDR_SZ, 8)`); released with the slice.
    reserved: usize,
}

/// A dynptr over a local memory range. `valid == false` records the empty
/// dynptr a failed `bpf_dynptr_from_mem` leaves behind (`bpf_dynptr_set_null`):
/// later dynptr helpers then return `-EINVAL` instead of a contract violation.
#[derive(Clone, Copy)]
struct DynptrSlot {
    /// Pointer to the start of the dynptr range (a map value, map slice or
    /// stack pointer with its offset).
    target: Ptr,
    len: u32,
    valid: bool,
}

/// Placeholder target of the empty dynptr a constant NULL
/// `bpf_dynptr_from_mem` data pointer leaves behind (#233). The slot is
/// `valid == false`, so the target is never dereferenced; a non-stack region
/// keeps `invalidate_frame_dynptrs` from dropping the slot with its frame.
const NULL_DYNPTR_TARGET: Ptr = Ptr {
    region: PtrRegion::MapValue { fd: 0, index: 0 },
    offset: 0,
    origin: Origin::Const,
};

/// Identity of a dynptr stack slot: (call frame, r10-relative offset).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct DynptrKey {
    frame: u8,
    offset: i64,
}

/// Identity of an issued `bpf_dynptr_data` slice (the `MapSlice` region
/// payload) so the slice can be invalidated with its dynptr.
type SliceKey = (u32, u64, i64, u32);

/// A referenced kernel object (`PTR_TO_BTF_ID`) tracked by the runtime
/// kfunc contracts. `refs` counts the owning references handed out to the
/// program or parked in a map kptr field; `0` means the object was freed.
#[derive(Clone, Copy)]
struct BtfObject {
    refs: u32,
}

/// A kptr field the program exchanged through `bpf_kptr_xchg`. Maps persist
/// across program runs, so a slot may already hold an object before the
/// first exchange; the runtime seeds that initial state from the decision
/// channel of the first call at the slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum KptrKey {
    MapValue { fd: u32, index: u64, off: i64 },
    Stack { frame: u8, off: i64 },
}

struct Memory {
    cells: BTreeMap<(u32, u64), MapCell>,
    /// Bytes held by `cells` (`bytes` + `defined`), charged against
    /// `MAX_EXEC_MAP_BYTES` (#226).
    cell_bytes: usize,
    ring: Vec<RingSlice>,
    /// Occupied bytes per ring map fd (live reservations only, #227).
    ring_occupied: HashMap<u32, usize>,
    dynptrs: HashMap<DynptrKey, DynptrSlot>,
    /// Slices issued from each dynptr slot (invalidated with the slot).
    dynptr_slices: HashMap<DynptrKey, Vec<SliceKey>>,
    /// Slices whose producing dynptr died (a stack overwrite or a callee
    /// frame teardown); any access through them is a lifetime violation.
    invalid_slices: HashSet<SliceKey>,
    kptr_slots: HashMap<KptrKey, Option<u32>>,
    objects: HashMap<u32, BtfObject>,
    next_object: u32,
}

impl Memory {
    fn new() -> Self {
        Self {
            cells: BTreeMap::new(),
            cell_bytes: 0,
            ring: Vec::new(),
            ring_occupied: HashMap::new(),
            dynptrs: HashMap::new(),
            dynptr_slices: HashMap::new(),
            invalid_slices: HashSet::new(),
            kptr_slots: HashMap::new(),
            objects: HashMap::new(),
            next_object: 0,
        }
    }
}

struct Exec<'a> {
    prog: &'a [BpfInsn],
    cfg: &'a RuntimeConfig,
    /// For each top-relative stack slot (`fp-8` is 0), the pcs that load the
    /// whole 8 bytes of it. Only such a load can bring a spilled pointer back
    /// into a register (`bpf_stack_slot_filled`).
    full_slot_loads: Vec<Vec<u32>>,
    input: &'a RuntimeInput,
    regs: [Option<RtValue>; NUM_REGS],
    frames: Vec<StackFrame>,
    saved: Vec<SavedRegs>,
    ret_pc: u32,
    unwound: bool,
    packet: Vec<u8>,
    mem: Memory,
    scalar_cursor: usize,
    decision_cursor: usize,
    helper_scalar_ordinals: HashMap<u32, u32>,
    decision_ordinals: HashMap<u32, u32>,
    visits: HashMap<u32, usize>,
    trace: TraceSummary,
    sym: Option<SymState>,
    call_sym: Option<SymVal>,
    last_decision_sym: Option<SymVal>,
}

/// For each top-relative stack slot (`fp-8` is slot 0, matching
/// `kernel/bpf/liveness.c` `fixed_slot()`), the pcs that load its whole 8
/// bytes relative to `r10` with a statically known offset.
///
/// `bpf_stack_slot_filled()` (kernel/bpf/liveness.c:595) treats only an
/// 8-byte load as bringing a spilled pointer back into a register; a narrow
/// load reads the bytes, not the pointer, so the slot stops being a spilled
/// pointer and a later partial store is not rejected.
fn full_slot_load_pcs(prog: &[BpfInsn], stack_limit: usize) -> Vec<Vec<u32>> {
    let slots = stack_limit / 8;
    let mut out = vec![Vec::new(); slots];
    for (pc, insn) in prog.iter().enumerate() {
        if let BpfInsn::LdMem {
            base: 10,
            offset,
            size,
            ..
        } = insn
            && *size == MemSize::DW
        {
            let off = *offset as i32;
            if off < 0 && off % 8 == 0 && off > -(stack_limit as i32) {
                let top_index = ((-off) as usize - 1) / 8;
                if let Some(slot) = out.get_mut(top_index) {
                    slot.push(pc as u32);
                }
            }
        }
    }
    out
}

/// Run one deterministic execution.
pub(super) fn run(prog: &[BpfInsn], cfg: &RuntimeConfig, input: &RuntimeInput) -> RuntimeOutcome {
    let collect = cfg.record_branch_constraints;
    run_inner(prog, cfg, input, collect).0
}

/// Run one execution while collecting a symbolic path trace (used by the
/// concolic/constraint-guided search even when trace recording is off).
pub(super) fn run_with_symbolic(
    prog: &[BpfInsn],
    cfg: &RuntimeConfig,
    input: &RuntimeInput,
) -> (RuntimeOutcome, Option<super::solve::PathTrace>) {
    run_inner(prog, cfg, input, true)
}

fn run_inner(
    prog: &[BpfInsn],
    cfg: &RuntimeConfig,
    input: &RuntimeInput,
    collect_sym: bool,
) -> (RuntimeOutcome, Option<super::solve::PathTrace>) {
    let mut regs = [None; NUM_REGS];
    regs[1] = Some(RtValue::Ptr(Ptr::new(PtrRegion::Ctx, 0)));
    regs[10] = Some(RtValue::Ptr(Ptr::new(PtrRegion::Stack { frame: 0 }, 0)));
    let full_slot_loads = full_slot_load_pcs(prog, cfg.stack_limit);
    let mut ex = Exec {
        prog,
        cfg,
        full_slot_loads,
        input,
        regs,
        frames: vec![StackFrame::new()],
        saved: Vec::new(),
        ret_pc: 0,
        unwound: false,
        packet: input.packet.clone(),
        mem: Memory::new(),
        scalar_cursor: 0,
        decision_cursor: 0,
        helper_scalar_ordinals: HashMap::new(),
        decision_ordinals: HashMap::new(),
        visits: HashMap::new(),
        trace: TraceSummary::default(),
        sym: collect_sym.then(SymState::new),
        call_sym: None,
        last_decision_sym: None,
    };
    let status = ex.execute();
    if matches!(status, RuntimeStatus::Clean) {
        for (key, cell) in &ex.mem.cells {
            ex.trace.map_writes.insert(*key, cell.bytes.clone());
        }
    }
    let path = ex.sym.take().map(|sym| sym.finish());
    (
        RuntimeOutcome {
            status,
            trace: ex.trace,
        },
        path,
    )
}

fn rtv_parts(value: RtValue) -> (u64, Origin) {
    match value {
        RtValue::Scalar { bits, origin, .. } => (bits, origin),
        RtValue::Ptr(p) => (p.bits(), p.origin),
    }
}

/// A BTF object pointer value: the tagged `MapObject` region carries the
/// runtime object identity.
fn btf_object_ptr(id: u32, origin: Origin) -> RtValue {
    RtValue::Ptr(Ptr {
        region: PtrRegion::MapObject {
            fd: BTF_OBJECT_FD_TAG | (id & BTF_OBJECT_FD_MASK),
        },
        offset: 0,
        origin,
    })
}

/// Decode a runtime BTF object identity from a pointer value (`None` for
/// every genuine map/stack/packet pointer).
fn btf_object_id(ptr: Ptr) -> Option<u32> {
    match ptr.region {
        PtrRegion::MapObject { fd } if fd & BTF_OBJECT_FD_TAG == BTF_OBJECT_FD_TAG => {
            Some(fd & BTF_OBJECT_FD_MASK)
        }
        _ => None,
    }
}

/// A value produced by a kfunc (`Origin::Helper` carrying the BTF id).
fn kfunc_value(bits: u64, btf_id: i32, pc: u32) -> RtValue {
    RtValue::scalar(bits, Origin::Helper { id: btf_id, pc })
}

/// A genuine map object pointer (kernel CONST_PTR_TO_MAP). A BTF object
/// identity shares the `MapObject` region for encoding reasons and is not a
/// map.
fn is_map_object_pointer(value: RtValue) -> bool {
    match value {
        RtValue::Ptr(p) => {
            matches!(p.region, PtrRegion::MapObject { .. }) && btf_object_id(p).is_none()
        }
        RtValue::Scalar { .. } => false,
    }
}

/// A writable local memory buffer for `bpf_dynptr_from_mem`
/// (ARG_PTR_TO_UNINIT_MEM): a map value or the BPF stack.
fn is_dynptr_buffer_pointer(value: RtValue) -> bool {
    matches!(
        value,
        RtValue::Ptr(Ptr {
            region: PtrRegion::MapValue { .. } | PtrRegion::Stack { .. },
            ..
        })
    )
}

fn next_ordinal(map: &mut HashMap<u32, u32>, pc: u32) -> u32 {
    let entry = map.entry(pc).or_insert(0);
    let ordinal = *entry;
    *entry += 1;
    ordinal
}

/// Modelled capacity of a ring buffer map: for `BPF_MAP_TYPE_RINGBUF`
/// `max_entries` is the ring size in bytes. The kernel rejects ring buffers
/// that are not a power of two and not page aligned (`ringbuf_map_alloc`), so
/// the model rounds up to the next power of two, never below a page, and caps
/// the result at `RINGBUF_MODEL_CAPACITY` (#227).
fn ringbuf_capacity(info: &MapInfo) -> u64 {
    (info.max_entries as u64)
        .next_power_of_two()
        .clamp(RINGBUF_MIN_CAPACITY, RINGBUF_MODEL_CAPACITY)
}

fn ptr_region_kind(region: PtrRegion) -> &'static str {
    match region {
        PtrRegion::Stack { .. } => "fp",
        PtrRegion::Ctx => "ctx",
        PtrRegion::MapObject { fd } if fd & BTF_OBJECT_FD_TAG == BTF_OBJECT_FD_TAG => "btf_object",
        PtrRegion::MapObject { .. } => "map_object",
        PtrRegion::MapValue { .. } => "map_value",
        PtrRegion::MapSlice { .. } => "map_slice",
        PtrRegion::Packet => "pkt",
        PtrRegion::Ringbuf { .. } => "ringbuf",
    }
}

/// A packet pointer field of the program type's context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CtxPacketField {
    /// `__sk_buff.data` / `xdp_md.data`: the packet start.
    Data,
    /// `__sk_buff.data_end` / `xdp_md.data_end`: one past the packet.
    DataEnd,
}

/// Resolve a context read to a packet pointer field. Mirrors the kernel's
/// `is_valid_access` rules the runtime understands:
///
/// - `bpf_skb_is_valid_access` (`net/core/filter.c`) for the
///   `struct __sk_buff` types: `data`/`data_end` are only readable with
///   their natural 4-byte width (the `size != size_default` arm rejects
///   everything else);
/// - `xdp_is_valid_access`: `xdp_md.data`/`data_end` are 4-byte fields.
///
/// `data_meta` (`__sk_buff` 140, `xdp_md` 8) and `sk` are pointer-typed as
/// well but have no packet-range meaning the runtime could represent, so
/// they stay unmodeled (the `ctx` table reports the surface gap).
fn ctx_packet_field(prog_type: ProgType, off: i32, size: usize) -> Option<CtxPacketField> {
    if size != 4 {
        return None;
    }
    match prog_type {
        ProgType::SocketFilter | ProgType::SchedCls | ProgType::SchedAct | ProgType::CgroupSkb => {
            match off {
                SKB_DATA_OFF => Some(CtxPacketField::Data),
                SKB_DATA_END_OFF => Some(CtxPacketField::DataEnd),
                _ => None,
            }
        }
        ProgType::Xdp => match off {
            XDP_DATA_OFF => Some(CtxPacketField::Data),
            XDP_DATA_END_OFF => Some(CtxPacketField::DataEnd),
            _ => None,
        },
        _ => None,
    }
}

impl Exec<'_> {
    fn curframe(&self) -> u8 {
        (self.frames.len() - 1) as u8
    }

    /// Snapshot all initialized registers at `pc` into the trace before the
    /// instruction executes (the verifier's pre-state for this pc).
    fn record_register_values(&mut self, pc: u32) {
        for reg in 0..NUM_REGS {
            let Some(value) = self.regs[reg] else {
                continue;
            };
            let obs = match value {
                RtValue::Scalar { defined: false, .. } => RegObservation::Poison,
                RtValue::Scalar { bits, .. } => RegObservation::Scalar(bits),
                RtValue::Ptr(p) => RegObservation::Ptr {
                    kind: ptr_region_kind(p.region).to_string(),
                    offset: p.offset,
                },
            };
            let set = self
                .trace
                .register_values
                .entry((pc, reg as u8))
                .or_default();
            if set.len() < MAX_REGISTER_OBSERVATIONS || set.contains(&obs) {
                set.insert(obs);
            }
        }
    }

    fn execute(&mut self) -> RuntimeStatus {
        let mut pc: u32 = 0;
        let mut prev: Option<u32> = None;
        loop {
            self.trace.steps += 1;
            if self.trace.steps > self.cfg.max_steps {
                return RuntimeStatus::BudgetExceeded;
            }
            let visits = self.visits.entry(pc).or_insert(0);
            *visits += 1;
            if *visits > self.cfg.max_pc_visits {
                return RuntimeStatus::BudgetExceeded;
            }
            let Some(insn) = self.prog.get(pc as usize) else {
                return RuntimeStatus::Unsupported {
                    pc,
                    reason: "pc out of range".to_string(),
                };
            };
            self.trace.pcs.insert(pc);
            if let Some(prev_pc) = prev {
                self.trace.edges.insert((prev_pc, pc));
            }
            if self.cfg.record_register_values {
                self.record_register_values(pc);
            }
            match self.step(pc, insn) {
                Ok(Step::Next(next)) => {
                    prev = Some(pc);
                    // The kernel cleans a state when it is delivered to a
                    // basic-block start (`bpf_flow_deliver()`,
                    // kernel/bpf/flow.c:1402): both successors of a branch, the
                    // caller's return pc after a callee exit, and a subprogram
                    // entry (the log prints `from <br> to <target>` followed by
                    // a state with the dead slots already gone). Straight-line
                    // fall-through keeps the current instance. `next` is the pc
                    // the fresh state instance starts at, and liveness is judged
                    // *before* that instruction, so a reload at `next` itself
                    // counts as a fill (see `clean_dead_stack_slots`).
                    if insn.is_control_flow() {
                        self.clean_dead_stack_slots(next);
                    }
                    pc = next;
                }
                Ok(Step::Exit(retval)) => {
                    self.trace.exit_pc = Some(pc);
                    self.trace.retval = retval;
                    return RuntimeStatus::Clean;
                }
                Err(ExecError::Violation(v)) => return RuntimeStatus::Violation(v),
                Err(ExecError::Unsupported { pc, reason }) => {
                    return RuntimeStatus::Unsupported { pc, reason };
                }
            }
        }
    }

    // ── diagnostics ────────────────────────────────────────────────────────

    #[allow(clippy::too_many_arguments)]
    fn viol(
        &self,
        pc: u32,
        insn: &BpfInsn,
        class: GapClass,
        region: impl Into<String>,
        offset: i64,
        width: u32,
        detail: impl Into<String>,
        origin: Origin,
    ) -> ExecError {
        let mut v = Violation::new(pc, disassemble(insn), class, region, offset, width, detail);
        v = v.with_origin(origin);
        ExecError::Violation(v)
    }

    fn unsupported(&self, pc: u32, reason: impl Into<String>) -> ExecError {
        ExecError::Unsupported {
            pc,
            reason: reason.into(),
        }
    }

    fn check_reg(&self, pc: u32, reg: u8) -> R<()> {
        if (reg as usize) >= NUM_REGS {
            return Err(self.unsupported(pc, format!("invalid register r{reg}")));
        }
        Ok(())
    }

    fn read_reg(&self, pc: u32, insn: &BpfInsn, reg: u8) -> R<RtValue> {
        self.check_reg(pc, reg)?;
        match self.regs[reg as usize] {
            None => Err(self.viol(
                pc,
                insn,
                GapClass::G5,
                "register",
                reg as i64,
                8,
                format!("read of uninitialized register r{reg}"),
                Origin::Unknown,
            )),
            Some(RtValue::Scalar { defined: false, .. }) => Err(self.viol(
                pc,
                insn,
                GapClass::G5,
                "register",
                reg as i64,
                8,
                format!("read of undefined scalar in r{reg}"),
                Origin::Unknown,
            )),
            Some(v) => Ok(v),
        }
    }

    fn read_scalar(&self, pc: u32, insn: &BpfInsn, reg: u8) -> R<(u64, Origin)> {
        match self.read_reg(pc, insn, reg)? {
            RtValue::Scalar { bits, origin, .. } => Ok((bits, origin)),
            RtValue::Ptr(p) => Err(self.viol(
                pc,
                insn,
                GapClass::G3,
                p.region_name(),
                p.offset,
                8,
                format!("scalar operation on pointer r{reg}"),
                p.origin,
            )),
        }
    }

    /// Read an operand as a 64-bit number for operations the kernel classifies
    /// as `to_scalar` under `allow_ptr_leaks` (multiply/high-mul, conditional
    /// compares). Privileged programs may see a pointer's bits as a number;
    /// unprivileged programs get the normal pointer/scalar violation.
    fn read_bits_allow_ptr_leaks(&self, pc: u32, insn: &BpfInsn, reg: u8) -> R<(u64, Origin)> {
        match self.read_reg(pc, insn, reg)? {
            RtValue::Scalar { bits, origin, .. } => Ok((bits, origin)),
            RtValue::Ptr(p) if self.cfg.privileged => Ok((p.bits(), p.origin)),
            RtValue::Ptr(p) => Err(self.viol(
                pc,
                insn,
                GapClass::G3,
                p.region_name(),
                p.offset,
                8,
                format!("scalar operation on pointer r{reg}"),
                p.origin,
            )),
        }
    }

    fn write_reg(&mut self, reg: u8, value: RtValue) {
        self.regs[reg as usize] = Some(value);
        if let Some(sym) = &mut self.sym {
            sym.set_reg(reg, None);
        }
    }

    fn set_sym_reg(&mut self, reg: u8, value: Option<SymVal>) {
        if let Some(sym) = &mut self.sym {
            sym.set_reg(reg, value);
        }
    }

    fn sym_reg(&self, reg: u8) -> Option<SymVal> {
        self.sym.as_ref().and_then(|sym| sym.reg(reg))
    }

    fn sym_const(&self, value: u64) -> Option<SymVal> {
        self.sym.as_ref().map(|_| SymState::constant_value(value))
    }

    fn sym_load(
        &mut self,
        base: RtValue,
        insn_off: i64,
        size: usize,
        sign_extend: bool,
    ) -> Option<SymVal> {
        self.sym.as_ref()?;
        let RtValue::Ptr(p) = base else {
            return None;
        };
        match p.region {
            PtrRegion::Stack { frame } => {
                let off = p.offset + insn_off;
                let b = off + self.cfg.stack_limit as i64;
                if b < 0 {
                    return None;
                }
                self.sym
                    .as_ref()
                    .and_then(|sym| sym.stack_load(frame, b as usize, size, sign_extend))
            }
            PtrRegion::Ctx => {
                let field_off = p.offset + insn_off;
                if field_off < i32::MIN as i64 || field_off > i32::MAX as i64 {
                    return None;
                }
                self.sym
                    .as_mut()
                    .map(|sym| sym.ctx_load(field_off as i32, size))
            }
            PtrRegion::MapValue { fd, index } => {
                let map_off = p.offset + insn_off;
                self.sym
                    .as_mut()
                    .map(|sym| sym.map_load(fd, index, map_off, size, sign_extend))
            }
            PtrRegion::MapSlice {
                fd,
                index,
                base: slice_base,
                ..
            } => {
                let map_off = slice_base + p.offset + insn_off;
                self.sym
                    .as_mut()
                    .map(|sym| sym.map_load(fd, index, map_off, size, sign_extend))
            }
            PtrRegion::Packet => {
                let off = p.offset + insn_off;
                self.sym.as_mut().map(|sym| sym.packet_load(off, size))
            }
            PtrRegion::Ringbuf { .. } | PtrRegion::MapObject { .. } => None,
        }
    }

    fn sym_store(&mut self, base: RtValue, insn_off: i64, size: usize, value: Option<SymVal>) {
        if self.sym.is_none() {
            return;
        }
        let RtValue::Ptr(p) = base else {
            return;
        };
        match p.region {
            PtrRegion::Stack { frame } => {
                let off = p.offset + insn_off;
                let b = off + self.cfg.stack_limit as i64;
                if b >= 0
                    && let Some(sym) = &mut self.sym
                {
                    sym.stack_store(frame, b as usize, size, value.as_ref());
                }
            }
            PtrRegion::MapValue { fd, index } => {
                let map_off = p.offset + insn_off;
                if let Some(sym) = &mut self.sym {
                    sym.map_store(fd, index, map_off, size, value.as_ref());
                }
            }
            PtrRegion::MapSlice {
                fd,
                index,
                base: slice_base,
                ..
            } => {
                let map_off = slice_base + p.offset + insn_off;
                if let Some(sym) = &mut self.sym {
                    sym.map_store(fd, index, map_off, size, value.as_ref());
                }
            }
            PtrRegion::Packet => {
                let off = p.offset + insn_off;
                if let Some(sym) = &mut self.sym {
                    sym.packet_store(off, size, value.as_ref());
                }
            }
            PtrRegion::Ctx | PtrRegion::Ringbuf { .. } | PtrRegion::MapObject { .. } => {}
        }
    }

    fn sym_stack_value(&self, value: RtValue, size: usize) -> Option<SymVal> {
        let sym = self.sym.as_ref()?;
        let RtValue::Ptr(Ptr {
            region: PtrRegion::Stack { frame },
            offset,
            ..
        }) = value
        else {
            return None;
        };
        let b = offset + self.cfg.stack_limit as i64;
        if b < 0 {
            return None;
        }
        sym.stack_bytes(frame, b as usize, size)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_branch(
        &mut self,
        pc: u32,
        op: BranchOp,
        width: u32,
        dst_reg: u8,
        dst_value: u64,
        dst_origin: Origin,
        dst_sym: Option<SymVal>,
        src_reg: Option<u8>,
        src_value: u64,
        src_origin: Origin,
        src_sym: Option<SymVal>,
        taken: bool,
        offset: i16,
    ) {
        if self.sym.is_none() || self.trace.branch_constraints.len() >= MAX_BRANCHES {
            return;
        }
        let target = branch_target(pc, offset);
        let fallthrough = pc + 1;
        let dst_inputs = match &dst_sym {
            Some(sym) => sym.deps.clone(),
            None => super::solve::origin_inputs(dst_origin, width),
        };
        let src_inputs = match &src_sym {
            Some(sym) => sym.deps.clone(),
            None => super::solve::origin_inputs(src_origin, width),
        };
        let meta = BranchConstraint {
            pc,
            op,
            width,
            dst_reg,
            dst_value,
            dst_origin,
            dst_inputs,
            src_reg,
            src_value,
            src_origin,
            src_inputs,
            taken,
            target,
            fallthrough,
        };
        self.trace.branch_constraints.push(meta.clone());
        if let Some(sym) = self.sym.as_mut() {
            sym.record_branch(meta, dst_sym.as_ref(), src_sym.as_ref());
        }
    }

    // ── memory helpers ─────────────────────────────────────────────────────

    /// Materialize the cell for `(fd, index)`. A cell costs `2 * value_size`
    /// bytes (payload + defined bits) and `value_size` is external input, so
    /// the allocation is capped per map and budgeted per execution (#226).
    /// Exceeding either cap is reported as `Unsupported` rather than
    /// allocated or silently clamped (a clamped cell would change the
    /// bounds-check result).
    fn ensure_cell(&mut self, pc: u32, fd: u32, index: u64) -> R<&mut MapCell> {
        if !self.mem.cells.contains_key(&(fd, index)) {
            let vsize = self
                .cfg
                .maps
                .get(&fd)
                .map(|m| m.value_size as usize)
                .unwrap_or(0);
            if vsize > MAX_MAP_VALUE_BYTES {
                return Err(self.unsupported(
                    pc,
                    format!(
                        "map fd {fd} value_size {vsize} exceeds the runtime cap of {MAX_MAP_VALUE_BYTES} bytes"
                    ),
                ));
            }
            let cost = vsize.saturating_mul(2);
            if self.mem.cells.len() >= MAX_EXEC_MAP_CELLS {
                return Err(self.unsupported(
                    pc,
                    format!(
                        "map cell budget exceeded: {} cells materialized (cap {MAX_EXEC_MAP_CELLS})",
                        self.mem.cells.len()
                    ),
                ));
            }
            if self.mem.cell_bytes.saturating_add(cost) > MAX_EXEC_MAP_BYTES {
                return Err(self.unsupported(
                    pc,
                    format!(
                        "map cell byte budget exceeded: {} bytes materialized (cap {MAX_EXEC_MAP_BYTES})",
                        self.mem.cell_bytes
                    ),
                ));
            }
            let mut bytes = vec![0u8; vsize];
            if let Some(src) = self.input.map_values.get(&(fd, index)) {
                let n = src.len().min(vsize);
                bytes[..n].copy_from_slice(&src[..n]);
            }
            let defined = vec![true; vsize];
            self.mem
                .cells
                .insert((fd, index), MapCell { bytes, defined });
            self.mem.cell_bytes += cost;
        }
        Ok(self.mem.cells.get_mut(&(fd, index)).expect("just inserted"))
    }

    #[allow(clippy::too_many_arguments)]
    fn stack_range(
        &self,
        pc: u32,
        insn: &BpfInsn,
        frame: u8,
        off: i64,
        size: usize,
        is_write: bool,
        origin: Origin,
    ) -> R<usize> {
        let limit = self.cfg.stack_limit as i64;
        if off >= 0 || off < -limit || off + size as i64 > 0 {
            let class = if is_write { GapClass::G1 } else { GapClass::G2 };
            return Err(self.viol(
                pc,
                insn,
                class,
                format!("stack[frame={frame}]"),
                off,
                size as u32,
                format!("stack access at r10{off:+} (width {size}) is outside the frame"),
                origin,
            ));
        }
        // An empty range has no alignment to check (`rem_euclid(0)` would
        // panic). No load/store instruction reaches here with size 0, but
        // keep this range helper total for empty ranges (#225).
        if size != 0 && off.rem_euclid(size as i64) != 0 {
            let class = if is_write { GapClass::G1 } else { GapClass::G2 };
            return Err(self.viol(
                pc,
                insn,
                class,
                format!("stack[frame={frame}]"),
                off,
                size as u32,
                format!("misaligned stack access at r10{off:+} (width {size})"),
                origin,
            ));
        }
        if (frame as usize) >= self.frames.len() {
            return Err(self.unsupported(pc, format!("stack pointer to inactive frame {frame}")));
        }
        Ok((off + self.cfg.stack_limit as i64) as usize)
    }

    /// First and last 8-byte stack slot overlapped by the byte range
    /// `[b, b + size)`. A zero-length range covers no byte, so it overlaps no
    /// slot; returning `None` keeps `b + size - 1` from underflowing when
    /// `size == 0` (#225).
    fn stack_slot_range(b: usize, size: usize) -> Option<(usize, usize)> {
        if size == 0 {
            return None;
        }
        Some((b / 8, (b + size - 1) / 8))
    }

    #[allow(clippy::too_many_arguments)]
    fn stack_store(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        frame: u8,
        off: i64,
        size: usize,
        value: RtValue,
        origin: Origin,
    ) -> R<()> {
        let b = self.stack_range(pc, insn, frame, off, size, true, origin)?;
        // An empty store writes nothing; skip the slot math entirely (#225).
        let Some((first, last)) = Self::stack_slot_range(b, size) else {
            return Ok(());
        };
        // unprivileged: a partial write over a slot holding a spilled pointer
        // is rejected (`check_stack_write_fixed_off`); privileged permits it
        // and the slot loses pointer provenance.
        //
        if !self.cfg.privileged
            && size != 8
            && (first..=last).any(|slot| self.frames[frame as usize].slot_ptrs[slot].is_some())
        {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G3,
                format!("stack[frame={frame}]"),
                off,
                size as u32,
                "partial store corrupts a spilled pointer slot",
                origin,
            ));
        }
        match value {
            RtValue::Ptr(p) if size == 8 && b % 8 == 0 => {
                let bits = p.bits().to_le_bytes();
                let frame_mem = &mut self.frames[frame as usize];
                frame_mem.bytes[b..b + 8].copy_from_slice(&bits);
                for d in &mut frame_mem.defined[b..b + 8] {
                    *d = true;
                }
                frame_mem.slot_ptrs[b / 8] = Some(p);
            }
            RtValue::Ptr(p) => {
                if !self.cfg.privileged {
                    return Err(self.viol(
                        pc,
                        insn,
                        GapClass::G3,
                        p.region_name(),
                        p.offset,
                        size as u32,
                        "partial or unaligned store of a pointer value",
                        p.origin,
                    ));
                }
                // privileged (allow_ptr_leaks): the written bytes become a
                // plain scalar (`STACK_MISC`), losing pointer provenance.
                let src = p.bits().to_le_bytes();
                let frame_mem = &mut self.frames[frame as usize];
                frame_mem.bytes[b..b + size].copy_from_slice(&src[..size]);
                for d in &mut frame_mem.defined[b..b + size] {
                    *d = true;
                }
                for slot in first..=last {
                    frame_mem.slot_ptrs[slot] = None;
                }
            }
            RtValue::Scalar { bits, .. } => {
                let src = bits.to_le_bytes();
                let frame_mem = &mut self.frames[frame as usize];
                frame_mem.bytes[b..b + size].copy_from_slice(&src[..size]);
                for d in &mut frame_mem.defined[b..b + size] {
                    *d = true;
                }
                for slot in first..=last {
                    frame_mem.slot_ptrs[slot] = None;
                }
            }
        }
        // A stack write over a dynptr slot ends that dynptr's lifetime
        // (kernel `destroy_if_dynptr_stack_slot`).
        self.invalidate_dynptrs_in_stack_range(frame, b, size);
        Ok(())
    }

    /// Drop spill provenance for stack slots the verifier no longer tracks.
    ///
    /// The kernel cleans a state when it is delivered to an instruction that
    /// starts a basic block (`bpf_flow_deliver()`, kernel/bpf/flow.c:1402, and
    /// `bpf_flow_is_bb_start()`: a branch target, the pc after a call, a
    /// subprogram entry) — never on straight-line fall-through. The log prints
    /// `from <br> to <target>` followed by a state whose dead slot markers are
    /// already gone. `__clean_func_state()` (kernel/bpf/states.c:170-262) then
    /// decides, per 4-byte half slot, whether a future instruction can still
    /// bring the spilled value back into a register. `bpf_stack_slot_filled()`
    /// (kernel/bpf/liveness.c:595) is explicit that only an 8-byte load fills a
    /// pointer: "a load of less than 8 bytes doesn't fill a pointer". A narrow
    /// read keeps the *bytes* live but not the spilled pointer, so
    /// `bpf_is_spilled_reg()` goes false and `check_stack_write_fixed_off()`'s
    /// partial-store check is skipped.
    ///
    /// `pc` is the instruction the cleaned state instance starts at: the branch
    /// target, or the caller's return pc (`call pc + 1`) after a callee exit.
    /// The kernel's liveness query is `FM_LIVE_BEFORE` / `FM_FILL_BEFORE`
    /// ("stack slots that may be read by this insn and its successors",
    /// kernel/bpf/liveness.c:21-27), so it includes the instruction at `pc`
    /// itself: a reload at `pc` keeps the slot alive (`load_pc >= pc`). The
    /// caller frame is judged against its own continuation (`call pc + 1`),
    /// never against the callee entry pc; a caller that reloads the slot right
    /// after the return would otherwise lose the spilled pointer and read it
    /// back as a scalar (a G3 false positive).
    ///
    /// Modeling that distinction is what separates the programs the kernel
    /// rejects from the ones it accepts:
    ///
    /// - `*(u64 *)(r10-64) = r6; *(u32 *)(r10-64) = r0` in one state instance
    ///   (no branch between, nothing reloads the slot as a pointer): REJECT.
    /// - the same store behind a branch, with no 8-byte reload of the slot
    ///   afterwards (only a narrow read or nothing at all): ACCEPT.
    /// - the same store with an 8-byte reload later: REJECT.
    ///
    /// The "later" test is a linear scan over the program rather than a CFG
    /// reachability query: a reload that is textually later but unreachable
    /// keeps the provenance and makes the model stricter than the kernel
    /// (a false positive in this corner, never a false negative).
    fn clean_dead_stack_slots(&mut self, pc: u32) {
        let top = self.cfg.stack_limit / 8;
        let full_loads = self.full_slot_loads.clone();
        let frame_mem = self.frames.last_mut().expect("main frame");
        for slot in 0..frame_mem.slot_ptrs.len() {
            if frame_mem.slot_ptrs[slot].is_none() {
                continue;
            }
            let Some(live_index) = top.checked_sub(slot + 1) else {
                break;
            };
            // `FM_FILL_BEFORE` at `pc` counts the instruction at `pc` itself:
            // the state instance delivered to `pc` is still a spilled pointer
            // when `pc` is the 8-byte reload.
            let refilled = full_loads
                .get(live_index)
                .is_some_and(|pcs| pcs.iter().any(|&load_pc| load_pc >= pc));
            if !refilled {
                frame_mem.slot_ptrs[slot] = None;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn stack_load(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        frame: u8,
        off: i64,
        size: usize,
        sign_extend: bool,
        origin: Origin,
    ) -> R<RtValue> {
        let b = self.stack_range(pc, insn, frame, off, size, false, origin)?;
        // An empty load reads no byte; yield a defined zero scalar without
        // touching the slot arithmetic (#225).
        let Some((first, last)) = Self::stack_slot_range(b, size) else {
            return Ok(RtValue::Scalar {
                bits: 0,
                defined: true,
                origin: Origin::Stack,
            });
        };
        let frame_mem = &self.frames[frame as usize];
        if let Some(i) = (b..b + size).find(|&i| !frame_mem.defined[i]) {
            // privileged loaders allow uninitialized stack reads
            // (allow_uninit_stack): model the residue as an unknown
            // zero scalar instead of a G5 violation
            if !self.cfg.privileged {
                return Err(self.viol(
                    pc,
                    insn,
                    GapClass::G5,
                    format!("stack[frame={frame}]"),
                    i as i64 - self.cfg.stack_limit as i64,
                    1,
                    format!(
                        "read of uninitialized stack byte at r10{:+}",
                        i as i64 - self.cfg.stack_limit as i64
                    ),
                    Origin::Stack,
                ));
            }
        }
        // full aligned 8-byte load of a spilled pointer restores provenance
        if size == 8
            && b % 8 == 0
            && let Some(p) = frame_mem.slot_ptrs[b / 8]
        {
            return Ok(RtValue::Ptr(p));
        }
        // narrow load overlapping a spilled pointer leaks pointer bits. The
        // kernel takes the variable-offset stack read path under allow_ptr_leaks
        // (`check_stack_read_fixed_off` caller: "a part of a pointer is a
        // number") and yields an unknown scalar; unprivileged rejects it.
        if !self.cfg.privileged && (first..=last).any(|slot| frame_mem.slot_ptrs[slot].is_some()) {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G3,
                format!("stack[frame={frame}]"),
                off,
                size as u32,
                "narrow load of a spilled pointer exposes pointer bits as a scalar",
                Origin::Stack,
            ));
        }
        let mut raw: u64 = 0;
        for i in 0..size {
            let byte = if frame_mem.defined[b + i] {
                frame_mem.bytes[b + i]
            } else {
                0
            };
            raw |= (byte as u64) << (8 * i);
        }
        let bits = if sign_extend && size < 8 {
            let shift = 64 - 8 * size;
            (((raw << shift) as i64) >> shift) as u64
        } else {
            raw
        };
        Ok(RtValue::Scalar {
            bits,
            defined: true,
            origin: Origin::Stack,
        })
    }

    fn read_stack_bytes(
        &self,
        pc: u32,
        insn: &BpfInsn,
        value: RtValue,
        size: usize,
        what: &str,
    ) -> R<Vec<u8>> {
        let RtValue::Ptr(Ptr {
            region: PtrRegion::Stack { frame },
            offset,
            ..
        }) = value
        else {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                "helper-arg",
                0,
                size as u32,
                format!("{what}: expected a stack pointer buffer"),
                Origin::Unknown,
            ));
        };
        let limit = self.cfg.stack_limit as i64;
        if offset >= 0 || offset < -limit || offset + size as i64 > 0 {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G2,
                format!("stack[frame={frame}]"),
                offset,
                size as u32,
                format!("{what}: helper buffer access outside the stack frame"),
                Origin::Stack,
            ));
        }
        if (frame as usize) >= self.frames.len() {
            return Err(self.unsupported(pc, format!("{what}: stack pointer to inactive frame")));
        }
        // A zero-length read consumes no stack byte, so the byte loop below is
        // empty and the uninitialized-byte check never fires — matching the
        // kernel's `check_stack_range_initialized` empty-range walk. The
        // bounds check above still runs (#225).
        if size == 0 {
            return Ok(Vec::new());
        }
        let b = (offset + self.cfg.stack_limit as i64) as usize;
        let frame_mem = &self.frames[frame as usize];
        for i in b..b + size {
            if !frame_mem.defined[i] && !self.cfg.privileged {
                return Err(self.viol(
                    pc,
                    insn,
                    GapClass::G5,
                    format!("stack[frame={frame}]"),
                    i as i64 - self.cfg.stack_limit as i64,
                    1,
                    format!("{what}: read of uninitialized stack byte"),
                    Origin::Stack,
                ));
            }
        }
        // privileged (CAP_PERFMON / allow_uninit_stack): uninitialized stack
        // bytes passed to helpers are accepted and read as residue (zero).
        let out = (b..b + size)
            .map(|i| {
                if frame_mem.defined[i] {
                    frame_mem.bytes[i]
                } else {
                    0
                }
            })
            .collect();
        Ok(out)
    }

    fn write_stack_bytes(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        value: RtValue,
        bytes: &[u8],
    ) -> R<()> {
        let RtValue::Ptr(Ptr {
            region: PtrRegion::Stack { frame },
            offset,
            ..
        }) = value
        else {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                "helper-arg",
                0,
                bytes.len() as u32,
                "helper write: expected a stack pointer destination",
                Origin::Unknown,
            ));
        };
        let limit = self.cfg.stack_limit as i64;
        if offset >= 0 || offset < -limit || offset + bytes.len() as i64 > 0 {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G1,
                format!("stack[frame={frame}]"),
                offset,
                bytes.len() as u32,
                "helper write outside the stack frame",
                Origin::Stack,
            ));
        }
        if (frame as usize) >= self.frames.len() {
            return Err(self.unsupported(pc, "helper write to inactive frame"));
        }
        // A zero-length helper write stores nothing, so it must leave every
        // stack slot alone. The kernel's `check_stack_range_initialized`
        // walks `for (i = min_off; i < max_off + access_size; i++)`
        // (kernel/bpf/verifier.c:8345), an empty range when
        // `access_size == 0`: no slot is clobbered to STACK_MISC, no
        // spilled pointer is scrubbed and no dynptr slot is destroyed. The
        // bounds check above still runs, matching
        // `check_stack_access_within_bounds` (off 0 is rejected even for a
        // zero-size access). `stack_slot_range` returns `None` for the empty
        // byte range, so `b + len - 1` never underflows at `b == 0` (#225).
        let b = (offset + self.cfg.stack_limit as i64) as usize;
        let Some((first, last)) = Self::stack_slot_range(b, bytes.len()) else {
            return Ok(());
        };
        let frame_mem = &mut self.frames[frame as usize];
        frame_mem.bytes[b..b + bytes.len()].copy_from_slice(bytes);
        for d in &mut frame_mem.defined[b..b + bytes.len()] {
            *d = true;
        }
        for slot in first..=last {
            frame_mem.slot_ptrs[slot] = None;
        }
        self.invalidate_dynptrs_in_stack_range(frame, b, bytes.len());
        Ok(())
    }

    /// Resolve a map pointer region into (fd, index, map byte offset, valid
    /// range length, region label) for access `insn_off` bytes from the
    /// pointer.
    fn map_resolve(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        ptr: Ptr,
        insn_off: i64,
        size: usize,
        is_write: bool,
    ) -> R<(u32, u64, i64, usize)> {
        let map_fd = match ptr.region {
            PtrRegion::MapValue { fd, .. } | PtrRegion::MapSlice { fd, .. } => fd,
            _ => {
                return Err(self.unsupported(pc, "map access through a non-map pointer"));
            }
        };
        // A slice handed out by `bpf_dynptr_data` dies with its dynptr (a
        // stack overwrite of the slot or a callee frame teardown). The
        // verifier rejects such a program; the runtime keeps the lifetime
        // explicit so a model-only path does not silently succeed.
        if let PtrRegion::MapSlice {
            fd,
            index,
            base,
            len,
        } = ptr.region
            && self.mem.invalid_slices.contains(&(fd, index, base, len))
        {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                format!("map-slice[fd={fd},index={index}]"),
                base + ptr.offset + insn_off,
                size as u32,
                "access through a dynptr slice whose dynptr is no longer live",
                ptr.origin,
            ));
        }
        if !self.cfg.maps.contains_key(&map_fd) {
            return Err(self.unsupported(
                pc,
                format!("map fd {map_fd} has no map metadata in this environment"),
            ));
        }
        let (fd, index, base_off, len, label) = match ptr.region {
            PtrRegion::MapValue { fd, index } => {
                let len = self
                    .cfg
                    .maps
                    .get(&fd)
                    .map(|m| m.value_size as usize)
                    .unwrap_or(0);
                (
                    fd,
                    index,
                    0i64,
                    len,
                    format!("map-value[fd={fd},index={index}]"),
                )
            }
            PtrRegion::MapSlice {
                fd,
                index,
                base,
                len,
            } => (
                fd,
                index,
                base,
                len as usize,
                format!("map-slice[fd={fd},index={index}]"),
            ),
            _ => {
                return Err(self.unsupported(pc, "map access through a non-map pointer"));
            }
        };
        let total = ptr.offset + insn_off;
        let limit = len as i64;
        if total < 0 || total + size as i64 > limit {
            let class = if is_write { GapClass::G1 } else { GapClass::G2 };
            return Err(self.viol(
                pc,
                insn,
                class,
                label,
                total,
                size as u32,
                format!("access outside map value bounds (len={limit})"),
                ptr.origin,
            ));
        }
        let map_off = base_off + total;
        // `rem_euclid(0)` would panic; an empty access has no alignment to
        // check (no load/store instruction reaches here with size 0, #225).
        if size != 0
            && matches!(ptr.region, PtrRegion::MapValue { .. })
            && map_off.rem_euclid(size as i64) != 0
        {
            let class = if is_write { GapClass::G1 } else { GapClass::G2 };
            return Err(self.viol(
                pc,
                insn,
                class,
                label,
                map_off,
                size as u32,
                format!("misaligned map value access (width {size})"),
                ptr.origin,
            ));
        }
        self.trace
            .map_accesses
            .insert((fd, index, map_off, size as u32));
        Ok((fd, index, map_off, size))
    }

    fn map_load(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        ptr: Ptr,
        insn_off: i64,
        size: usize,
        sign_extend: bool,
    ) -> R<RtValue> {
        let (fd, index, map_off, _) = self.map_resolve(pc, insn, ptr, insn_off, size, false)?;
        let (raw, uninit) = {
            let cell = self.ensure_cell(pc, fd, index)?;
            let mut uninit = None;
            for i in 0..size {
                if !cell.defined[map_off as usize + i] {
                    uninit = Some(map_off as usize + i);
                    break;
                }
            }
            let mut raw: u64 = 0;
            if uninit.is_none() {
                for i in 0..size {
                    raw |= (cell.bytes[map_off as usize + i] as u64) << (8 * i);
                }
            }
            (raw, uninit)
        };
        if let Some(i) = uninit {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G5,
                format!("map-value[fd={fd},index={index}]"),
                i as i64,
                1,
                "read of undefined map value byte",
                Origin::Map {
                    fd,
                    index,
                    off: i as i64,
                },
            ));
        }
        let bits = if sign_extend && size < 8 {
            let shift = 64 - 8 * size;
            (((raw << shift) as i64) >> shift) as u64
        } else {
            raw
        };
        Ok(RtValue::Scalar {
            bits,
            defined: true,
            origin: Origin::Map {
                fd,
                index,
                off: map_off,
            },
        })
    }

    fn map_store(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        ptr: Ptr,
        insn_off: i64,
        size: usize,
        value: RtValue,
    ) -> R<()> {
        let (fd, index, map_off, _) = self.map_resolve(pc, insn, ptr, insn_off, size, true)?;
        if let RtValue::Ptr(p) = value {
            if btf_object_id(p).is_some() {
                // A BTF object reference cannot be parked in plain map
                // memory; the kernel only allows it through a map's kptr
                // record field (`bpf_kptr_xchg`), which is modeled there.
                return Err(self.unsupported(
                    pc,
                    "store of a BTF object pointer into map value memory not modeled",
                ));
            }
            if !self.cfg.privileged {
                return Err(self.viol(
                    pc,
                    insn,
                    GapClass::G3,
                    format!("map-value[fd={fd},index={index}]"),
                    map_off,
                    size as u32,
                    "pointer value stored into map memory (pointer leak)",
                    p.origin,
                ));
            }
        }
        let bits = value.bits();
        let src = bits.to_le_bytes();
        let too_big = {
            let cell = self.ensure_cell(pc, fd, index)?;
            if map_off as usize + size > cell.bytes.len() {
                true
            } else {
                cell.bytes[map_off as usize..map_off as usize + size].copy_from_slice(&src[..size]);
                for d in &mut cell.defined[map_off as usize..map_off as usize + size] {
                    *d = true;
                }
                false
            }
        };
        if too_big {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G1,
                format!("map-value[fd={fd},index={index}]"),
                map_off,
                size as u32,
                "store outside map value bounds",
                ptr.origin,
            ));
        }
        Ok(())
    }

    fn ctx_load(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        ptr: Ptr,
        insn_off: i64,
        size: usize,
    ) -> R<RtValue> {
        let field_off_i64 = ptr.offset + insn_off;
        if field_off_i64 < i32::MIN as i64 || field_off_i64 > i32::MAX as i64 {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G2,
                "ctx",
                field_off_i64,
                size as u32,
                "context access offset overflow",
                ptr.origin,
            ));
        }
        let field_off = field_off_i64 as i32;
        // Packet pointer fields turn into PTR_TO_PACKET register values in
        // the kernel; the runtime hands out packet-relative pointers whose
        // offset carries the packet-bounds meaning (`data` = 0,
        // `data_end` = packet length) and whose provenance is the ctx read.
        if let Some(field) = ctx_packet_field(self.cfg.prog_type, field_off, size) {
            self.trace.ctx_reads.insert((field_off, size as u32));
            let offset = match field {
                CtxPacketField::Data => 0,
                CtxPacketField::DataEnd => self.packet.len() as i64,
            };
            return Ok(RtValue::Ptr(Ptr {
                region: PtrRegion::Packet,
                offset,
                origin: Origin::Ctx {
                    off: field_off,
                    size: size as u32,
                },
            }));
        }
        match crate::ctx::read(self.cfg.prog_type, field_off, size as u32) {
            Ok(crate::ctx::CtxAccess::Scalar) => {
                self.trace.ctx_reads.insert((field_off, size as u32));
                let mut raw: u64 = 0;
                for i in 0..size {
                    let idx = field_off as usize + i;
                    let b = self.input.ctx.get(idx).copied().unwrap_or(0);
                    raw |= (b as u64) << (8 * i);
                }
                Ok(RtValue::Scalar {
                    bits: raw,
                    defined: true,
                    origin: Origin::Ctx {
                        off: field_off,
                        size: size as u32,
                    },
                })
            }
            Ok(crate::ctx::CtxAccess::Pointer(field)) => {
                Err(self.unsupported(pc, format!("ctx pointer field {field} not modeled")))
            }
            Err(crate::ctx::CtxError::Unmodeled(field)) => {
                Err(self.unsupported(pc, format!("ctx field {field} not modeled")))
            }
            Err(crate::ctx::CtxError::Invalid) | Err(crate::ctx::CtxError::Misaligned) => Err(self
                .viol(
                    pc,
                    insn,
                    GapClass::G2,
                    "ctx",
                    field_off as i64,
                    size as u32,
                    format!("invalid context access off={field_off} size={size}"),
                    Origin::Ctx {
                        off: field_off,
                        size: size as u32,
                    },
                )),
        }
    }

    /// A context store through the program type's writable table (#195):
    /// writable scalar fields accept a store (the runtime does not keep a
    /// mutable context image), read-only/invalid fields are a violation
    /// with the kernel's wording, and an unmodelled program type is an
    /// honest unsupported surface.
    fn ctx_store(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        ptr: Ptr,
        insn_off: i64,
        size: usize,
        value: RtValue,
    ) -> R<()> {
        let field_off_i64 = ptr.offset + insn_off;
        if field_off_i64 < i32::MIN as i64 || field_off_i64 > i32::MAX as i64 {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G2,
                "ctx",
                field_off_i64,
                size as u32,
                "context access offset overflow",
                ptr.origin,
            ));
        }
        let field_off = field_off_i64 as i32;
        if !self.cfg.privileged && matches!(value, RtValue::Ptr(_)) {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G3,
                "ctx",
                field_off as i64,
                size as u32,
                "pointer leaks addr into ctx",
                ptr.origin,
            ));
        }
        match crate::ctx::write(self.cfg.prog_type, field_off, size as u32) {
            Ok(()) => Ok(()),
            Err(crate::ctx::CtxError::Misaligned) => Err(self.viol(
                pc,
                insn,
                GapClass::G2,
                "ctx",
                field_off as i64,
                size as u32,
                format!("misaligned context access off={field_off} size={size}"),
                Origin::Ctx {
                    off: field_off,
                    size: size as u32,
                },
            )),
            Err(crate::ctx::CtxError::Invalid) => Err(self.viol(
                pc,
                insn,
                GapClass::G2,
                "ctx",
                field_off as i64,
                size as u32,
                format!("invalid bpf_context access off={field_off} size={size}"),
                Origin::Ctx {
                    off: field_off,
                    size: size as u32,
                },
            )),
            Err(crate::ctx::CtxError::Unmodeled(field)) => {
                Err(self.unsupported(pc, format!("ctx store of unmodeled field {field}")))
            }
        }
    }

    fn packet_load(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        ptr: Ptr,
        insn_off: i64,
        size: usize,
    ) -> R<RtValue> {
        let total = ptr.offset + insn_off;
        if total < 0 || total + size as i64 > self.packet.len() as i64 {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G2,
                "packet",
                total,
                size as u32,
                format!(
                    "packet read outside data..data_end (len={})",
                    self.packet.len()
                ),
                ptr.origin,
            ));
        }
        let t = total as usize;
        let mut raw: u64 = 0;
        for i in 0..size {
            raw |= (self.packet[t + i] as u64) << (8 * i);
        }
        self.trace.packet_accesses.insert((total, size as u32));
        Ok(RtValue::Scalar {
            bits: raw,
            defined: true,
            origin: Origin::Packet,
        })
    }

    fn packet_store(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        ptr: Ptr,
        insn_off: i64,
        size: usize,
        value: RtValue,
    ) -> R<()> {
        let total = ptr.offset + insn_off;
        if total < 0 || total + size as i64 > self.packet.len() as i64 {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G1,
                "packet",
                total,
                size as u32,
                format!(
                    "packet write outside data..data_end (len={})",
                    self.packet.len()
                ),
                ptr.origin,
            ));
        }
        let src = value.bits().to_le_bytes();
        let t = total as usize;
        self.packet[t..t + size].copy_from_slice(&src[..size]);
        self.trace.packet_accesses.insert((total, size as u32));
        Ok(())
    }

    fn ring_load(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        ptr: Ptr,
        insn_off: i64,
        size: usize,
    ) -> R<RtValue> {
        let PtrRegion::Ringbuf { id } = ptr.region else {
            unreachable!()
        };
        let Some(slice) = self.mem.ring.get(id as usize) else {
            return Err(self.unsupported(pc, format!("ringbuf slice {id} missing")));
        };
        if slice.released {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                format!("ringbuf[{id}]"),
                ptr.offset + insn_off,
                size as u32,
                "access to a released ringbuf reservation",
                Origin::Helper { id: 132, pc },
            ));
        }
        let total = ptr.offset + insn_off;
        if total < 0 || total + size as i64 > slice.bytes.len() as i64 {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G2,
                format!("ringbuf[{id}]"),
                total,
                size as u32,
                "ringbuf read outside reservation",
                ptr.origin,
            ));
        }
        let slice = &self.mem.ring[id as usize];
        let t = total as usize;
        let mut raw: u64 = 0;
        for i in 0..size {
            raw |= (slice.bytes[t + i] as u64) << (8 * i);
        }
        Ok(RtValue::Scalar {
            bits: raw,
            defined: true,
            origin: Origin::Pointer,
        })
    }

    fn ring_store(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        ptr: Ptr,
        insn_off: i64,
        size: usize,
        value: RtValue,
    ) -> R<()> {
        let PtrRegion::Ringbuf { id } = ptr.region else {
            unreachable!()
        };
        let total = ptr.offset + insn_off;
        {
            let Some(slice) = self.mem.ring.get(id as usize) else {
                return Err(self.unsupported(pc, format!("ringbuf slice {id} missing")));
            };
            if slice.released {
                return Err(self.viol(
                    pc,
                    insn,
                    GapClass::G4,
                    format!("ringbuf[{id}]"),
                    total,
                    size as u32,
                    "write to a released ringbuf reservation",
                    Origin::Helper { id: 132, pc },
                ));
            }
            if total < 0 || total + size as i64 > slice.bytes.len() as i64 {
                return Err(self.viol(
                    pc,
                    insn,
                    GapClass::G1,
                    format!("ringbuf[{id}]"),
                    total,
                    size as u32,
                    "ringbuf write outside reservation",
                    ptr.origin,
                ));
            }
        }
        let src = value.bits().to_le_bytes();
        let slice = &mut self.mem.ring[id as usize];
        let t = total as usize;
        slice.bytes[t..t + size].copy_from_slice(&src[..size]);
        for d in &mut slice.defined[t..t + size] {
            *d = true;
        }
        Ok(())
    }

    fn load_value(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        base: RtValue,
        insn_off: i64,
        size: usize,
        sign_extend: bool,
    ) -> R<RtValue> {
        match base {
            RtValue::Scalar { bits, .. } => {
                if bits == 0 {
                    Err(self.viol(
                        pc,
                        insn,
                        GapClass::G3,
                        "null",
                        0,
                        size as u32,
                        "null pointer dereference",
                        Origin::Unknown,
                    ))
                } else {
                    Err(self.viol(
                        pc,
                        insn,
                        GapClass::G3,
                        "scalar",
                        bits as i64,
                        size as u32,
                        format!("dereference of scalar value 0x{bits:x}"),
                        Origin::Unknown,
                    ))
                }
            }
            RtValue::Ptr(p) => match p.region {
                PtrRegion::Stack { frame } => self.stack_load(
                    pc,
                    insn,
                    frame,
                    p.offset + insn_off,
                    size,
                    sign_extend,
                    p.origin,
                ),
                PtrRegion::Ctx => self.ctx_load(pc, insn, p, insn_off, size),
                PtrRegion::MapValue { .. } | PtrRegion::MapSlice { .. } => {
                    self.map_load(pc, insn, p, insn_off, size, sign_extend)
                }
                PtrRegion::Packet => self.packet_load(pc, insn, p, insn_off, size),
                PtrRegion::Ringbuf { .. } => self.ring_load(pc, insn, p, insn_off, size),
                PtrRegion::MapObject { fd } => {
                    if btf_object_id(p).is_some() {
                        return Err(self.unsupported(
                            pc,
                            "read through a BTF object pointer (field access not modeled)",
                        ));
                    }
                    // Privileged programs may read `struct bpf_map` fields
                    // through a map pointer (`check_ptr_to_map_access` is gated
                    // on allow_ptr_leaks and read-only). Model the field value
                    // as a defined unknown scalar; unprivileged still rejects.
                    if self.cfg.privileged {
                        Ok(RtValue::scalar(0, Origin::Unknown))
                    } else {
                        Err(self.viol(
                            pc,
                            insn,
                            GapClass::G3,
                            format!("map-object[fd={fd}]"),
                            p.offset,
                            size as u32,
                            "dereference of a map object pointer",
                            p.origin,
                        ))
                    }
                }
            },
        }
    }

    fn store_value(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        base: RtValue,
        insn_off: i64,
        size: usize,
        value: RtValue,
    ) -> R<()> {
        match base {
            RtValue::Scalar { bits, .. } => {
                if bits == 0 {
                    Err(self.viol(
                        pc,
                        insn,
                        GapClass::G3,
                        "null",
                        0,
                        size as u32,
                        "store through null pointer",
                        Origin::Unknown,
                    ))
                } else {
                    Err(self.viol(
                        pc,
                        insn,
                        GapClass::G3,
                        "scalar",
                        bits as i64,
                        size as u32,
                        format!("store through scalar value 0x{bits:x}"),
                        Origin::Unknown,
                    ))
                }
            }
            RtValue::Ptr(p) => match p.region {
                PtrRegion::Stack { frame } => {
                    self.stack_store(pc, insn, frame, p.offset + insn_off, size, value, p.origin)
                }
                // Context stores go through the program type's writable
                // field table (#195): writable fields accept, read-only
                // ones reject with the kernel's wording.
                PtrRegion::Ctx => self.ctx_store(pc, insn, p, insn_off, size, value),
                PtrRegion::MapValue { .. } | PtrRegion::MapSlice { .. } => {
                    self.map_store(pc, insn, p, insn_off, size, value)
                }
                PtrRegion::Packet => self.packet_store(pc, insn, p, insn_off, size, value),
                PtrRegion::Ringbuf { .. } => self.ring_store(pc, insn, p, insn_off, size, value),
                PtrRegion::MapObject { fd } => {
                    if btf_object_id(p).is_some() {
                        return Err(self.unsupported(
                            pc,
                            "write through a BTF object pointer (field access not modeled)",
                        ));
                    }
                    Err(self.viol(
                        pc,
                        insn,
                        GapClass::G3,
                        format!("map-object[fd={fd}]"),
                        p.offset,
                        size as u32,
                        "store through a map object pointer",
                        p.origin,
                    ))
                }
            },
        }
    }

    // ── instruction execution ──────────────────────────────────────────────

    fn step(&mut self, pc: u32, insn: &BpfInsn) -> R<Step> {
        // an unwinding state may only run an unwind_goto; elsewhere the
        // frame unwinds in turn
        if self.unwound && !matches!(insn, BpfInsn::UnwindGoto { .. }) {
            if self.frames.len() > 1 {
                let ret_pc = self.ret_pc;
                self.return_from_subprog();
                self.unwound = true;
                return Ok(Step::Next(ret_pc));
            }
            let r0 = self.read_reg(pc, insn, 0)?;
            return Ok(Step::Exit(Some(r0.bits())));
        }

        match insn {
            BpfInsn::MovImm { dst, imm } => {
                self.check_reg(pc, *dst)?;
                let bits = *imm as i64 as u64;
                let sym = self.sym_const(bits);
                self.write_reg(*dst, RtValue::scalar(bits, Origin::Const));
                self.set_sym_reg(*dst, sym);
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::Mov32Imm { dst, imm } => {
                self.check_reg(pc, *dst)?;
                let bits = *imm as u32 as u64;
                let sym = self.sym_const(bits);
                self.write_reg(*dst, RtValue::scalar(bits, Origin::Alu32));
                self.set_sym_reg(*dst, sym);
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::MovReg { dst, src } => {
                self.check_reg(pc, *dst)?;
                let v = self.read_reg(pc, insn, *src)?;
                let sym = self.sym_reg(*src);
                self.write_reg(*dst, v);
                self.set_sym_reg(*dst, sym);
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::Mov32Reg { dst, src } => {
                self.check_reg(pc, *dst)?;
                let v = self.read_reg(pc, insn, *src)?;
                let src_sym = self.sym_reg(*src);
                let sym = match (&src_sym, &self.sym) {
                    (Some(s), Some(st)) => Some(st.mov32(s)),
                    _ => None,
                };
                match v {
                    RtValue::Scalar { bits, .. } => {
                        self.write_reg(*dst, RtValue::scalar(bits as u32 as u64, Origin::Alu32));
                        self.set_sym_reg(*dst, sym);
                        Ok(Step::Next(pc + 1))
                    }
                    RtValue::Ptr(p) => {
                        if self.cfg.privileged {
                            // kernel allow_ptr_leaks: partial copy of a
                            // pointer becomes an unknown scalar
                            self.write_reg(
                                *dst,
                                RtValue::scalar(p.bits() as u32 as u64, Origin::Alu32),
                            );
                            self.set_sym_reg(*dst, sym);
                            Ok(Step::Next(pc + 1))
                        } else {
                            Err(self.viol(
                                pc,
                                insn,
                                GapClass::G3,
                                p.region_name(),
                                p.offset,
                                4,
                                "32-bit move of a pointer truncates provenance into a scalar",
                                p.origin,
                            ))
                        }
                    }
                }
            }
            BpfInsn::LdImm64 { dst, imm } => {
                self.check_reg(pc, *dst)?;
                let sym = self.sym_const(*imm);
                self.write_reg(*dst, RtValue::scalar(*imm, Origin::Const));
                self.set_sym_reg(*dst, sym);
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::LdPseudoFunc { .. } => Err(self.unsupported(
                pc,
                "BPF_PSEUDO_FUNC function references are not supported by the runtime model",
            )),
            BpfInsn::LdImm64Second { .. } => Ok(Step::Next(pc + 1)),
            BpfInsn::LdMapFd { dst, fd, .. } => {
                self.check_reg(pc, *dst)?;
                self.write_reg(
                    *dst,
                    RtValue::Ptr(Ptr::new(PtrRegion::MapObject { fd: *fd }, 0)),
                );
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::LdMapValue {
                dst, fd, offset, ..
            } => {
                self.check_reg(pc, *dst)?;
                self.write_reg(
                    *dst,
                    RtValue::Ptr(Ptr::new(
                        PtrRegion::MapValue { fd: *fd, index: 0 },
                        *offset as i64,
                    )),
                );
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::LdMem {
                dst,
                base,
                offset,
                size,
                sign_extend,
            } => {
                self.check_reg(pc, *dst)?;
                let b = self.read_reg(pc, insn, *base)?;
                let v = self.load_value(pc, insn, b, *offset as i64, size.bytes(), *sign_extend)?;
                let sym = self.sym_load(b, *offset as i64, size.bytes(), *sign_extend);
                self.write_reg(*dst, v);
                self.set_sym_reg(*dst, sym);
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::StMem {
                src,
                base,
                offset,
                size,
            } => {
                let b = self.read_reg(pc, insn, *base)?;
                let v = self.read_reg(pc, insn, *src)?;
                self.store_value(pc, insn, b, *offset as i64, size.bytes(), v)?;
                let sym = if matches!(v, RtValue::Scalar { .. }) {
                    self.sym_reg(*src)
                } else {
                    None
                };
                self.sym_store(b, *offset as i64, size.bytes(), sym);
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::StMemImm {
                imm,
                base,
                offset,
                size,
            } => {
                let b = self.read_reg(pc, insn, *base)?;
                let bits = *imm as i64 as u64;
                let v = RtValue::scalar(bits, Origin::Const);
                self.store_value(pc, insn, b, *offset as i64, size.bytes(), v)?;
                let sym = self.sym_const(bits);
                self.sym_store(b, *offset as i64, size.bytes(), sym);
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::Atomic {
                dst,
                src,
                offset,
                size,
                op,
                fetch,
            } => {
                let b = self.read_reg(pc, insn, *dst)?;
                let s_val = self.read_reg(pc, insn, *src)?;
                let s_bits = match s_val {
                    RtValue::Scalar { bits, .. } => bits,
                    RtValue::Ptr(p) => {
                        if self.cfg.privileged {
                            // allow_ptr_leaks: pointer stored/compared as bits
                            p.bits()
                        } else {
                            return Err(self.viol(
                                pc,
                                insn,
                                GapClass::G3,
                                p.region_name(),
                                p.offset,
                                8,
                                "pointer operand of atomic operation leaks address into memory",
                                p.origin,
                            ));
                        }
                    }
                };
                let comparand = if *op == crate::insn::AtomicOp::Cmpxchg {
                    match self.read_reg(pc, insn, 0)? {
                        RtValue::Scalar { bits, .. } => Some(bits),
                        RtValue::Ptr(p) => {
                            if self.cfg.privileged {
                                Some(p.bits())
                            } else {
                                return Err(self.viol(
                                    pc,
                                    insn,
                                    GapClass::G3,
                                    p.region_name(),
                                    p.offset,
                                    8,
                                    "pointer used as cmpxchg comparand leaks address into memory",
                                    p.origin,
                                ));
                            }
                        }
                    }
                } else {
                    None
                };
                let old = self.load_value(pc, insn, b, *offset as i64, size.bytes(), false)?;
                let old_bits = old.bits();

                // The value written back to memory. `Xchg` and a matching
                // `Cmpxchg` write the source operand as-is (preserving
                // pointer provenance under allow_ptr_leaks); arithmetic ops
                // and a non-matching `Cmpxchg` (which does not write at all)
                // stay scalar.
                let mut write: Option<RtValue> = None;
                match op {
                    crate::insn::AtomicOp::Add => {
                        write = Some(RtValue::scalar(
                            old_bits.wrapping_add(s_bits),
                            Origin::Stack,
                        ))
                    }
                    crate::insn::AtomicOp::Or => {
                        write = Some(RtValue::scalar(old_bits | s_bits, Origin::Stack))
                    }
                    crate::insn::AtomicOp::And => {
                        write = Some(RtValue::scalar(old_bits & s_bits, Origin::Stack))
                    }
                    crate::insn::AtomicOp::Xor => {
                        write = Some(RtValue::scalar(old_bits ^ s_bits, Origin::Stack))
                    }
                    crate::insn::AtomicOp::Xchg => write = Some(s_val),
                    crate::insn::AtomicOp::Cmpxchg => {
                        if Some(old_bits) == comparand {
                            write = Some(s_val);
                        }
                    }
                }
                if let Some(value) = write {
                    self.store_value(pc, insn, b, *offset as i64, size.bytes(), value)?;
                    self.sym_store(b, *offset as i64, size.bytes(), None);
                }
                if *op == crate::insn::AtomicOp::Cmpxchg {
                    self.write_reg(0, old);
                } else if *fetch {
                    let fetched = match old {
                        RtValue::Ptr(_) if self.cfg.privileged => old,
                        _ => RtValue::scalar(old_bits, Origin::Stack),
                    };
                    self.write_reg(*src, fetched);
                }
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::LdAbs { size, imm } => {
                let v = self.legacy_packet_load(*imm as i64, size.bytes());
                let sym = self
                    .sym
                    .as_mut()
                    .map(|sym| sym.packet_load(*imm as i64, size.bytes()));
                self.write_reg(0, v);
                self.set_sym_reg(0, sym);
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::LdInd { src, size, imm } => {
                let (s, _) = self.read_scalar(pc, insn, *src)?;
                let off = *imm as i64 + (s as u32 as i64);
                let v = self.legacy_packet_load(off, size.bytes());
                self.write_reg(0, v);
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::Jmp { offset } => Ok(Step::Next(branch_target(pc, *offset))),
            BpfInsn::Jeq { dst, src, offset } => {
                self.cond_reg(pc, insn, *dst, *src, *offset, CmpOp::Eq)
            }
            BpfInsn::Jne { dst, src, offset } => {
                self.cond_reg(pc, insn, *dst, *src, *offset, CmpOp::Ne)
            }
            BpfInsn::Jgt { dst, src, offset } => {
                self.cond_reg(pc, insn, *dst, *src, *offset, CmpOp::Ugt)
            }
            BpfInsn::Jge { dst, src, offset } => {
                self.cond_reg(pc, insn, *dst, *src, *offset, CmpOp::Uge)
            }
            BpfInsn::Jlt { dst, src, offset } => {
                self.cond_reg(pc, insn, *dst, *src, *offset, CmpOp::Ult)
            }
            BpfInsn::Jle { dst, src, offset } => {
                self.cond_reg(pc, insn, *dst, *src, *offset, CmpOp::Ule)
            }
            BpfInsn::Jsgt { dst, src, offset } => {
                self.cond_reg(pc, insn, *dst, *src, *offset, CmpOp::Sgt)
            }
            BpfInsn::Jsge { dst, src, offset } => {
                self.cond_reg(pc, insn, *dst, *src, *offset, CmpOp::Sge)
            }
            BpfInsn::Jslt { dst, src, offset } => {
                self.cond_reg(pc, insn, *dst, *src, *offset, CmpOp::Slt)
            }
            BpfInsn::Jsle { dst, src, offset } => {
                self.cond_reg(pc, insn, *dst, *src, *offset, CmpOp::Sle)
            }
            BpfInsn::JeqImm { dst, imm, offset } => {
                self.cond_imm(pc, insn, *dst, *imm, *offset, CmpOp::Eq)
            }
            BpfInsn::JneImm { dst, imm, offset } => {
                self.cond_imm(pc, insn, *dst, *imm, *offset, CmpOp::Ne)
            }
            BpfInsn::JgtImm { dst, imm, offset } => {
                self.cond_imm(pc, insn, *dst, *imm, *offset, CmpOp::Ugt)
            }
            BpfInsn::JgeImm { dst, imm, offset } => {
                self.cond_imm(pc, insn, *dst, *imm, *offset, CmpOp::Uge)
            }
            BpfInsn::JltImm { dst, imm, offset } => {
                self.cond_imm(pc, insn, *dst, *imm, *offset, CmpOp::Ult)
            }
            BpfInsn::JleImm { dst, imm, offset } => {
                self.cond_imm(pc, insn, *dst, *imm, *offset, CmpOp::Ule)
            }
            BpfInsn::JsgtImm { dst, imm, offset } => {
                self.cond_imm(pc, insn, *dst, *imm, *offset, CmpOp::Sgt)
            }
            BpfInsn::JsgeImm { dst, imm, offset } => {
                self.cond_imm(pc, insn, *dst, *imm, *offset, CmpOp::Sge)
            }
            BpfInsn::JsltImm { dst, imm, offset } => {
                self.cond_imm(pc, insn, *dst, *imm, *offset, CmpOp::Slt)
            }
            BpfInsn::JsleImm { dst, imm, offset } => {
                self.cond_imm(pc, insn, *dst, *imm, *offset, CmpOp::Sle)
            }
            BpfInsn::Jset { dst, src, offset } => {
                let a = self.read_bits_allow_ptr_leaks(pc, insn, *dst)?;
                let b = self.read_bits_allow_ptr_leaks(pc, insn, *src)?;
                let taken = (a.0 & b.0) != 0;
                if self.sym.is_some() {
                    let a_sym = self.sym_reg(*dst);
                    let b_sym = self.sym_reg(*src);
                    self.record_branch(
                        pc,
                        BranchOp::Set,
                        64,
                        *dst,
                        a.0,
                        a.1,
                        a_sym,
                        Some(*src),
                        b.0,
                        b.1,
                        b_sym,
                        taken,
                        *offset,
                    );
                }
                Ok(Step::Next(if taken {
                    branch_target(pc, *offset)
                } else {
                    pc + 1
                }))
            }
            BpfInsn::JsetImm { dst, imm, offset } => {
                let a = self.read_bits_allow_ptr_leaks(pc, insn, *dst)?;
                let imm_bits = *imm as i64 as u64;
                let taken = (a.0 & imm_bits) != 0;
                if self.sym.is_some() {
                    let a_sym = self.sym_reg(*dst);
                    let b_sym = self.sym_const(imm_bits);
                    self.record_branch(
                        pc,
                        BranchOp::Set,
                        64,
                        *dst,
                        a.0,
                        a.1,
                        a_sym,
                        None,
                        imm_bits,
                        Origin::Const,
                        b_sym,
                        taken,
                        *offset,
                    );
                }
                Ok(Step::Next(if taken {
                    branch_target(pc, *offset)
                } else {
                    pc + 1
                }))
            }
            BpfInsn::Jmp32 {
                dst,
                src,
                imm,
                offset,
                op,
            } => {
                let a = self.read_bits_allow_ptr_leaks(pc, insn, *dst)?;
                let (b, b_origin, b_reg) = match (src, imm) {
                    (Some(src), _) => {
                        let (bits, origin) = self.read_bits_allow_ptr_leaks(pc, insn, *src)?;
                        (bits, origin, Some(*src))
                    }
                    (_, Some(imm)) => (*imm as i64 as u64, Origin::Const, None),
                    _ => unreachable!("Jmp32 carries one operand"),
                };
                let taken = eval_cmp32(*op, a.0 as u32, b as u32);
                if self.sym.is_some() {
                    let a_sym = self.sym_reg(*dst);
                    let b_sym = match b_reg {
                        Some(reg) => self.sym_reg(reg),
                        None => self.sym_const(b),
                    };
                    self.record_branch(
                        pc,
                        jmp32_branch_op(*op),
                        32,
                        *dst,
                        a.0,
                        a.1,
                        a_sym,
                        b_reg,
                        b,
                        b_origin,
                        b_sym,
                        taken,
                        *offset,
                    );
                }
                Ok(Step::Next(if taken {
                    branch_target(pc, *offset)
                } else {
                    pc + 1
                }))
            }
            BpfInsn::Call { imm } => {
                self.call_sym = None;
                self.last_decision_sym = None;
                let result = self.do_call(pc, insn, *imm)?;
                // argument registers are scratch
                for reg in 1..=5 {
                    self.regs[reg] = None;
                    self.set_sym_reg(reg as u8, None);
                }
                let sym = self.call_sym.take();
                self.regs[0] = Some(result);
                self.set_sym_reg(0, sym);
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::CallSub { offset } => {
                let target = pc as i64 + 1 + *offset as i64;
                if target < 0 || target as usize >= self.prog.len() {
                    return Err(self.unsupported(pc, "subprogram call target out of range"));
                }
                if self.frames.len() >= MAX_CALL_FRAMES {
                    return Err(self.unsupported(pc, "maximum subprogram call depth exceeded"));
                }
                let args = [
                    self.regs[1],
                    self.regs[2],
                    self.regs[3],
                    self.regs[4],
                    self.regs[5],
                ];
                self.saved.push(SavedRegs {
                    regs: self.regs,
                    ret_pc: self.ret_pc,
                    unwound: self.unwound,
                });
                self.ret_pc = pc + 1;
                self.frames.push(StackFrame::new());
                let frame = self.curframe();
                self.regs = [None; NUM_REGS];
                for (i, arg) in args.into_iter().enumerate() {
                    self.regs[1 + i] = arg;
                }
                self.regs[10] = Some(RtValue::Ptr(Ptr::new(PtrRegion::Stack { frame }, 0)));
                Ok(Step::Next(target as u32))
            }
            BpfInsn::CallKfunc { btf_id } => {
                self.call_sym = None;
                self.last_decision_sym = None;
                let result = self.do_kfunc(pc, insn, *btf_id)?;
                for reg in 1..=5 {
                    self.regs[reg] = None;
                    self.set_sym_reg(reg as u8, None);
                }
                self.regs[0] = Some(result);
                // kfunc returns are pointers/NULL only — the symbolic axis
                // does not model them (helpers keep their scalar channels).
                self.set_sym_reg(0, None);
                self.last_decision_sym = None;
                Ok(Step::Next(pc + 1))
            }
            BpfInsn::Exit | BpfInsn::UnwindExit => self.do_exit(pc, insn),
            BpfInsn::UnwindGoto { offset } => {
                if self.unwound {
                    self.unwound = false;
                    Ok(Step::Next(branch_target(pc, *offset)))
                } else {
                    Ok(Step::Next(pc + 1))
                }
            }
            BpfInsn::AddImm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Add, AluWidth::W64)
            }
            BpfInsn::SubImm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Sub, AluWidth::W64)
            }
            BpfInsn::AndImm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::And, AluWidth::W64)
            }
            BpfInsn::OrImm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Or, AluWidth::W64)
            }
            BpfInsn::XorImm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Xor, AluWidth::W64)
            }
            BpfInsn::LshImm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Lsh, AluWidth::W64)
            }
            BpfInsn::RshImm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Rsh, AluWidth::W64)
            }
            BpfInsn::ArshImm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Arsh, AluWidth::W64)
            }
            BpfInsn::Add32Imm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Add, AluWidth::W32)
            }
            BpfInsn::Sub32Imm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Sub, AluWidth::W32)
            }
            BpfInsn::And32Imm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::And, AluWidth::W32)
            }
            BpfInsn::Or32Imm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Or, AluWidth::W32)
            }
            BpfInsn::Xor32Imm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Xor, AluWidth::W32)
            }
            BpfInsn::Lsh32Imm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Lsh, AluWidth::W32)
            }
            BpfInsn::Rsh32Imm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Rsh, AluWidth::W32)
            }
            BpfInsn::Arsh32Imm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Arsh, AluWidth::W32)
            }
            BpfInsn::AddReg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Add, AluWidth::W64)
            }
            BpfInsn::SubReg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Sub, AluWidth::W64)
            }
            BpfInsn::AndReg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::And, AluWidth::W64)
            }
            BpfInsn::OrReg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Or, AluWidth::W64)
            }
            BpfInsn::XorReg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Xor, AluWidth::W64)
            }
            BpfInsn::LshReg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Lsh, AluWidth::W64)
            }
            BpfInsn::RshReg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Rsh, AluWidth::W64)
            }
            BpfInsn::ArshReg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Arsh, AluWidth::W64)
            }
            BpfInsn::Add32Reg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Add, AluWidth::W32)
            }
            BpfInsn::Sub32Reg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Sub, AluWidth::W32)
            }
            BpfInsn::And32Reg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::And, AluWidth::W32)
            }
            BpfInsn::Or32Reg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Or, AluWidth::W32)
            }
            BpfInsn::Xor32Reg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Xor, AluWidth::W32)
            }
            BpfInsn::Lsh32Reg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Lsh, AluWidth::W32)
            }
            BpfInsn::Rsh32Reg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Rsh, AluWidth::W32)
            }
            BpfInsn::Arsh32Reg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Arsh, AluWidth::W32)
            }
            BpfInsn::MulImm { dst, imm, high } => {
                self.mul_high(pc, insn, *dst, Some(*imm), None, *high)
            }
            BpfInsn::MulReg { dst, src, high } => {
                self.mul_high(pc, insn, *dst, None, Some(*src), *high)
            }
            BpfInsn::DivImm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Div, AluWidth::W64)
            }
            BpfInsn::ModImm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Mod, AluWidth::W64)
            }
            BpfInsn::DivReg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Div, AluWidth::W64)
            }
            BpfInsn::ModReg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Mod, AluWidth::W64)
            }
            BpfInsn::Mul32Imm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Mul, AluWidth::W32)
            }
            BpfInsn::Mul32Reg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Mul, AluWidth::W32)
            }
            BpfInsn::Div32Imm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Div, AluWidth::W32)
            }
            BpfInsn::Div32Reg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Div, AluWidth::W32)
            }
            BpfInsn::Mod32Imm { dst, imm } => {
                self.alu_imm(pc, insn, *dst, *imm, AluOp::Mod, AluWidth::W32)
            }
            BpfInsn::Mod32Reg { dst, src } => {
                self.alu_reg(pc, insn, *dst, *src, AluOp::Mod, AluWidth::W32)
            }
            BpfInsn::Neg { dst } => self.alu_neg(pc, insn, *dst, AluWidth::W64),
            BpfInsn::Neg32 { dst } => self.alu_neg(pc, insn, *dst, AluWidth::W32),
        }
    }

    fn legacy_packet_load(&mut self, off: i64, size: usize) -> RtValue {
        // legacy LD_ABS/LD_IND are bounds-checked by the kernel helper at
        // runtime (out-of-bounds reads return 0, never a memory fault)
        if off < 0 || off + size as i64 > self.packet.len() as i64 {
            return RtValue::scalar(0, Origin::Packet);
        }
        let t = off as usize;
        let mut raw: u64 = 0;
        for i in 0..size {
            raw |= (self.packet[t + i] as u64) << (8 * i);
        }
        self.trace.packet_accesses.insert((off, size as u32));
        RtValue::scalar(raw, Origin::Packet)
    }

    fn cond_reg(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        dst: u8,
        src: u8,
        offset: i16,
        op: CmpOp,
    ) -> R<Step> {
        let a = self.read_reg(pc, insn, dst)?;
        let b = self.read_reg(pc, insn, src)?;
        // pointer vs scalar comparisons are modeled by their synthetic
        // addresses (the kernel restricts them per privilege rules)
        let (a_bits, a_origin) = rtv_parts(a);
        let (b_bits, b_origin) = rtv_parts(b);
        let taken = eval_cmp64(op, a_bits, b_bits);
        if self.sym.is_some() {
            let a_sym = self.sym_reg(dst);
            let b_sym = self.sym_reg(src);
            self.record_branch(
                pc,
                op.branch_op(),
                64,
                dst,
                a_bits,
                a_origin,
                a_sym,
                Some(src),
                b_bits,
                b_origin,
                b_sym,
                taken,
                offset,
            );
        }
        Ok(Step::Next(if taken {
            branch_target(pc, offset)
        } else {
            pc + 1
        }))
    }

    fn cond_imm(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        dst: u8,
        imm: i32,
        offset: i16,
        op: CmpOp,
    ) -> R<Step> {
        let a = self.read_reg(pc, insn, dst)?;
        let (a_bits, a_origin) = rtv_parts(a);
        let b = imm as i64 as u64;
        // pointer vs 0 is a null check; other pointer/immediate compares
        // use the synthetic address
        let taken = eval_cmp64(op, a_bits, b);
        if self.sym.is_some() {
            let a_sym = self.sym_reg(dst);
            let b_sym = self.sym_const(b);
            self.record_branch(
                pc,
                op.branch_op(),
                64,
                dst,
                a_bits,
                a_origin,
                a_sym,
                None,
                b,
                Origin::Const,
                b_sym,
                taken,
                offset,
            );
        }
        Ok(Step::Next(if taken {
            branch_target(pc, offset)
        } else {
            pc + 1
        }))
    }

    fn do_exit(&mut self, pc: u32, insn: &BpfInsn) -> R<Step> {
        if self.frames.len() > 1 {
            // A nested subprogram exit does not reject a returned stack
            // pointer: the kernel hides it from the caller instead
            // (prepare_func_exit -> hide_returned_stack_ptrs: "the caller
            // cannot read the stack pointer in R%d"). The caller's R0
            // becomes an undefined scalar, so a caller that reads it
            // fails with G5, like the kernel's "R0 !read_ok".
            let ret = hide_returned_stack_ptr(self.regs[0]);
            let ret_pc = self.ret_pc;
            let callee = self.curframe();
            let saved = self.saved.pop().expect("call depth tracked by frames");
            // the callee's dynptrs and slices die with its frame (same
            // rule as `return_from_subprog`)
            self.invalidate_frame_dynptrs(callee);
            self.frames.pop();
            self.regs = saved.regs;
            self.ret_pc = saved.ret_pc;
            self.unwound = saved.unwound;
            if matches!(insn, BpfInsn::UnwindExit) {
                self.unwound = true;
            }
            self.regs[0] = ret;
            for r in 1..=5 {
                self.regs[r] = None;
            }
            return Ok(Step::Next(ret_pc));
        }
        // outermost exit: R0 must be defined. A pointer returned as the
        // program return value is a leak only for unprivileged programs;
        // the privileged verifier allows it (allow_ptr_leaks).
        let r0 = self.read_reg(pc, insn, 0)?;
        if r0.is_ptr() && !self.cfg.privileged {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G3,
                "exit",
                0,
                8,
                "pointer returned as the program return value",
                Origin::Pointer,
            ));
        }
        Ok(Step::Exit(Some(r0.bits())))
    }

    fn return_from_subprog(&mut self) {
        // same rule as the nested exit above: a returned stack pointer is
        // hidden from the caller (kernel hide_returned_stack_ptrs)
        let ret = hide_returned_stack_ptr(self.regs[0]);
        let callee = self.curframe();
        let saved = self.saved.pop().expect("call depth tracked by frames");
        // A callee's dynptrs and the slices they issued die with the frame
        // (kernel: "Invalidate callee-local dynptrs and their slices before
        // the frame goes away").
        self.invalidate_frame_dynptrs(callee);
        self.frames.pop();
        self.regs = saved.regs;
        self.ret_pc = saved.ret_pc;
        self.unwound = saved.unwound;
        self.regs[0] = ret;
        for r in 1..=5 {
            self.regs[r] = None;
        }
    }

    fn alu_imm(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        dst: u8,
        imm: i32,
        op: AluOp,
        width: AluWidth,
    ) -> R<Step> {
        self.check_reg(pc, dst)?;
        let v = self.read_reg(pc, insn, dst)?;
        let old_sym = self.sym_reg(dst);
        match v {
            RtValue::Scalar { bits, origin, .. } => {
                let imm_bits = imm as i64 as u64;
                let result = alu_value(op, width, bits, imm_bits);
                let new_origin = if width == AluWidth::W32 {
                    Origin::Alu32
                } else {
                    origin
                };
                let sym = match (&old_sym, &self.sym) {
                    (Some(a), Some(st)) => {
                        let b = SymState::constant_value(imm_bits);
                        Some(st.alu(op, width, a, &b))
                    }
                    _ => None,
                };
                self.write_reg(dst, RtValue::scalar(result, new_origin));
                self.set_sym_reg(dst, sym);
                Ok(Step::Next(pc + 1))
            }
            RtValue::Ptr(p) => {
                if width == AluWidth::W64 && matches!(op, AluOp::Add | AluOp::Sub) {
                    let delta = imm as i64;
                    let offset = if op == AluOp::Add {
                        p.offset.wrapping_add(delta)
                    } else {
                        p.offset.wrapping_sub(delta)
                    };
                    self.write_reg(dst, RtValue::Ptr(Ptr { offset, ..p }));
                    return Ok(Step::Next(pc + 1));
                }
                if self.cfg.privileged {
                    // allow_ptr_leaks: only 64-bit add/sub keep a pointer;
                    // any other op (and any ALU32 op) makes an unknown scalar
                    let result = alu_value(op, width, p.bits(), imm as i64 as u64);
                    let new_origin = if width == AluWidth::W32 {
                        Origin::Alu32
                    } else {
                        Origin::Unknown
                    };
                    self.write_reg(dst, RtValue::scalar(result, new_origin));
                    return Ok(Step::Next(pc + 1));
                }
                Err(self.viol(
                    pc,
                    insn,
                    GapClass::G3,
                    p.region_name(),
                    p.offset,
                    8,
                    format!("invalid pointer arithmetic ({op:?}) on r{dst}"),
                    p.origin,
                ))
            }
        }
    }

    fn alu_reg(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        dst: u8,
        src: u8,
        op: AluOp,
        width: AluWidth,
    ) -> R<Step> {
        self.check_reg(pc, dst)?;
        let d = self.read_reg(pc, insn, dst)?;
        let s = self.read_reg(pc, insn, src)?;
        let d_sym = self.sym_reg(dst);
        let s_sym = self.sym_reg(src);
        match (d, s) {
            (
                RtValue::Scalar {
                    bits: db,
                    origin: do_origin,
                    ..
                },
                RtValue::Scalar {
                    bits: sb,
                    origin: so_origin,
                    ..
                },
            ) => {
                let result = alu_value(op, width, db, sb);
                let new_origin = if width == AluWidth::W32 {
                    Origin::Alu32
                } else if do_origin == Origin::Const {
                    so_origin
                } else {
                    do_origin
                };
                let sym = match (&d_sym, &s_sym, &self.sym) {
                    (Some(a), Some(b), Some(st)) => Some(st.alu(op, width, a, b)),
                    _ => None,
                };
                self.write_reg(dst, RtValue::scalar(result, new_origin));
                self.set_sym_reg(dst, sym);
                Ok(Step::Next(pc + 1))
            }
            (RtValue::Ptr(p), RtValue::Scalar { bits, origin, .. }) => {
                if width == AluWidth::W64 && matches!(op, AluOp::Add | AluOp::Sub) {
                    let delta = bits as i64;
                    let offset = if op == AluOp::Add {
                        p.offset.wrapping_add(delta)
                    } else {
                        p.offset.wrapping_sub(delta)
                    };
                    let new_origin = if origin == Origin::Alu32 {
                        Origin::Alu32
                    } else {
                        p.origin
                    };
                    self.write_reg(
                        dst,
                        RtValue::Ptr(Ptr {
                            offset,
                            origin: new_origin,
                            ..p
                        }),
                    );
                    return Ok(Step::Next(pc + 1));
                }
                if self.cfg.privileged {
                    let result = alu_value(op, width, p.bits(), bits);
                    let new_origin = if width == AluWidth::W32 {
                        Origin::Alu32
                    } else {
                        Origin::Unknown
                    };
                    self.write_reg(dst, RtValue::scalar(result, new_origin));
                    return Ok(Step::Next(pc + 1));
                }
                Err(self.viol(
                    pc,
                    insn,
                    GapClass::G3,
                    p.region_name(),
                    p.offset,
                    8,
                    format!("invalid pointer arithmetic ({op:?})"),
                    p.origin,
                ))
            }
            (RtValue::Scalar { bits, origin, .. }, RtValue::Ptr(p)) => {
                if width == AluWidth::W64 && op == AluOp::Add {
                    let offset = p.offset.wrapping_add(bits as i64);
                    let new_origin = if origin == Origin::Alu32 {
                        Origin::Alu32
                    } else {
                        p.origin
                    };
                    self.write_reg(
                        dst,
                        RtValue::Ptr(Ptr {
                            offset,
                            origin: new_origin,
                            ..p
                        }),
                    );
                    return Ok(Step::Next(pc + 1));
                }
                // scalar - pointer stays rejected even privileged
                // (`adjust_ptr_min_max_vals` BPF_SUB dst != ptr arm).
                if self.cfg.privileged && !(width == AluWidth::W64 && op == AluOp::Sub) {
                    let result = alu_value(op, width, bits, p.bits());
                    let new_origin = if width == AluWidth::W32 {
                        Origin::Alu32
                    } else {
                        Origin::Unknown
                    };
                    self.write_reg(dst, RtValue::scalar(result, new_origin));
                    return Ok(Step::Next(pc + 1));
                }
                Err(self.viol(
                    pc,
                    insn,
                    GapClass::G3,
                    p.region_name(),
                    p.offset,
                    8,
                    format!("invalid commutative pointer arithmetic ({op:?})"),
                    p.origin,
                ))
            }
            (RtValue::Ptr(a), RtValue::Ptr(b)) => {
                if self.cfg.privileged {
                    // combining two pointers by any ALU op yields an
                    // arbitrary scalar under allow_ptr_leaks
                    let result = alu_value(op, width, a.bits(), b.bits());
                    let new_origin = if width == AluWidth::W32 {
                        Origin::Alu32
                    } else {
                        Origin::Unknown
                    };
                    self.write_reg(dst, RtValue::scalar(result, new_origin));
                    Ok(Step::Next(pc + 1))
                } else {
                    Err(self.viol(
                        pc,
                        insn,
                        GapClass::G3,
                        a.region_name(),
                        a.offset,
                        8,
                        format!("invalid pointer-pointer operation ({op:?})"),
                        a.origin,
                    ))
                }
            }
        }
    }

    fn alu_neg(&mut self, pc: u32, insn: &BpfInsn, dst: u8, width: AluWidth) -> R<Step> {
        self.check_reg(pc, dst)?;
        let v = self.read_reg(pc, insn, dst)?;
        let old_sym = self.sym_reg(dst);
        match v {
            RtValue::Scalar { bits, .. } => {
                let result = alu_value(AluOp::Neg, width, bits, 0);
                let origin = if width == AluWidth::W32 {
                    Origin::Alu32
                } else {
                    Origin::Unknown
                };
                let sym = match (&old_sym, &self.sym) {
                    (Some(a), Some(st)) => {
                        let zero = SymState::constant_value(0);
                        Some(st.alu(AluOp::Neg, width, a, &zero))
                    }
                    _ => None,
                };
                self.write_reg(dst, RtValue::scalar(result, origin));
                self.set_sym_reg(dst, sym);
                Ok(Step::Next(pc + 1))
            }
            RtValue::Ptr(p) => {
                if self.cfg.privileged {
                    let result = alu_value(AluOp::Neg, width, p.bits(), 0);
                    let origin = if width == AluWidth::W32 {
                        Origin::Alu32
                    } else {
                        Origin::Unknown
                    };
                    self.write_reg(dst, RtValue::scalar(result, origin));
                    return Ok(Step::Next(pc + 1));
                }
                Err(self.viol(
                    pc,
                    insn,
                    GapClass::G3,
                    p.region_name(),
                    p.offset,
                    8,
                    "negation of a pointer value",
                    p.origin,
                ))
            }
        }
    }

    fn mul_high(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        dst: u8,
        imm: Option<i32>,
        src: Option<u8>,
        high: MulHigh,
    ) -> R<Step> {
        self.check_reg(pc, dst)?;
        let a_sym = self.sym_reg(dst);
        let b_sym = match (imm, src) {
            (Some(imm), _) => self.sym_const(imm as i64 as u64),
            (_, Some(src)) => self.sym_reg(src),
            _ => None,
        };
        let (a, a_origin) = self.read_bits_allow_ptr_leaks(pc, insn, dst)?;
        let (b, b_origin) = match (imm, src) {
            (Some(imm), _) => (imm as i64 as u64, Origin::Const),
            (_, Some(src)) => self.read_bits_allow_ptr_leaks(pc, insn, src)?,
            _ => unreachable!(),
        };
        let result = match high {
            MulHigh::Low => a.wrapping_mul(b),
            MulHigh::UnsignedHigh => ((u128::from(a) * u128::from(b)) >> 64) as u64,
            MulHigh::SignedHigh => (((a as i64 as i128) * (b as i64 as i128)) >> 64) as u64,
        };
        let origin = if a_origin == Origin::Const {
            b_origin
        } else {
            a_origin
        };
        let sym = match (&a_sym, &b_sym, &self.sym) {
            (Some(x), Some(y), Some(st)) => {
                if high == MulHigh::Low {
                    Some(st.alu(AluOp::Mul, AluWidth::W64, x, y))
                } else {
                    Some(st.mul_high_deps(x, y))
                }
            }
            _ => None,
        };
        self.write_reg(dst, RtValue::scalar(result, origin));
        self.set_sym_reg(dst, sym);
        Ok(Step::Next(pc + 1))
    }

    // ── helper dispatch ────────────────────────────────────────────────────

    fn next_helper_scalar(&mut self, id: i32, pc: u32) -> RtValue {
        let legacy_idx = self.scalar_cursor;
        self.scalar_cursor += 1;
        let ordinal = next_ordinal(&mut self.helper_scalar_ordinals, pc);
        let v = self
            .input
            .resolve_helper_scalar(pc, ordinal, legacy_idx)
            .map(|resolved| resolved.value)
            .unwrap_or(match legacy_idx % 3 {
                0 => 0,
                1 => 1,
                _ => u64::MAX,
            });
        if let Some(sym) = self.sym.as_mut() {
            let sym_val = sym.helper_scalar(pc, ordinal);
            self.call_sym = Some(sym_val);
        }
        RtValue::scalar(v, Origin::Helper { id, pc })
    }

    fn next_decision(&mut self, pc: u32) -> u64 {
        let legacy_idx = self.decision_cursor;
        self.decision_cursor += 1;
        let ordinal = next_ordinal(&mut self.decision_ordinals, pc);
        let v = self
            .input
            .resolve_decision(pc, ordinal, legacy_idx)
            .map(|resolved| resolved.value)
            .unwrap_or(0);
        self.last_decision_sym = self.sym.as_mut().map(|sym| sym.decision(pc, ordinal));
        v
    }

    fn check_arg(&mut self, pc: u32, insn: &BpfInsn, id: i32, expected: ArgType, reg: u8) -> R<()> {
        let v = self.read_reg(pc, insn, reg)?;
        let ok = match expected {
            ArgType::PtrToMap => is_map_object_pointer(v),
            ArgType::PtrToStack => matches!(
                v,
                RtValue::Ptr(Ptr {
                    region: PtrRegion::Stack { .. },
                    ..
                })
            ),
            ArgType::PtrToMapValue => {
                matches!(
                    v,
                    RtValue::Ptr(Ptr {
                        region: PtrRegion::MapValue { .. },
                        ..
                    })
                ) || (id == 197 && is_dynptr_buffer_pointer(v))
            }
            // The kernel's ARG_PTR_TO_MEM family accepts a map value as
            // well; `bpf_dynptr_from_mem` also accepts BPF stack memory
            // (ARG_PTR_TO_UNINIT_MEM, e.g. a stack buffer dynptr).
            ArgType::PtrToMem => matches!(
                v,
                RtValue::Ptr(Ptr {
                    region: PtrRegion::Ringbuf { .. } | PtrRegion::MapSlice { .. },
                    ..
                })
            ),
            ArgType::PtrToDynptr => match v {
                RtValue::Ptr(Ptr {
                    region: PtrRegion::Stack { frame },
                    offset,
                    ..
                }) => {
                    // dynptr_from_mem (197) takes the uninitialized output
                    // slot in R4; the other dynptr helpers require an
                    // already initialized slot
                    (id == 197 && reg == 4)
                        || self.mem.dynptrs.contains_key(&DynptrKey { frame, offset })
                }
                _ => false,
            },
            // Kernel ARG_ANYTHING accepts a pointer under allow_ptr_leaks
            // (`__is_pointer_value` returns false when ptr leaks are allowed);
            // scalar args with size/const constraints still reject it in the
            // kernel, and guest confirmation filters those.
            ArgType::Scalar => {
                matches!(v, RtValue::Scalar { .. })
                    || (self.cfg.privileged && matches!(v, RtValue::Ptr(_)))
            }
            ArgType::PtrToBtf => false,
        };
        if !ok {
            // The kernel's `check_helper_mem_access` default branch accepts a
            // constant NULL pointer for an `ARG_MEM_SIZE_OR_ZERO` memory
            // argument whose size is the constant 0 (#233).
            if self.null_zero_size_mem_arg(id, expected, reg, v) {
                return Ok(());
            }
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                "helper-arg",
                reg as i64,
                8,
                format!("helper {id} argument r{reg} has the wrong runtime type"),
                Origin::Unknown,
            ));
        }
        Ok(())
    }

    /// Whether `reg` holds the constant NULL scalar for a memory argument
    /// whose paired size argument is `ARG_MEM_SIZE_OR_ZERO` and holds the
    /// constant 0 (kernel `check_helper_mem_access`: `zero_size_allowed &&
    /// access_size == 0 && bpf_register_is_null(reg)`, #233).
    fn null_zero_size_mem_arg(&self, id: i32, expected: ArgType, reg: u8, v: RtValue) -> bool {
        let Some((mem_arg, size_arg)) = mem_size_or_zero_args(id) else {
            return false;
        };
        if usize::from(reg) != mem_arg + 1
            || !matches!(
                expected,
                ArgType::PtrToStack | ArgType::PtrToMem | ArgType::PtrToMapValue
            )
            || !matches!(v, RtValue::Scalar { bits: 0, .. })
        {
            return false;
        }
        let size_reg = size_arg + 1;
        size_reg < NUM_REGS
            && matches!(
                self.regs[size_reg],
                Some(RtValue::Scalar {
                    bits: 0,
                    defined: true,
                    ..
                })
            )
    }

    fn map_arg(&mut self, pc: u32, insn: &BpfInsn, id: i32, reg: u8) -> R<(u32, MapInfo)> {
        let v = self.read_reg(pc, insn, reg)?;
        let RtValue::Ptr(
            p @ Ptr {
                region: PtrRegion::MapObject { fd },
                ..
            },
        ) = v
        else {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                "helper-arg",
                reg as i64,
                8,
                format!("helper {id} argument r{reg} is not a map pointer"),
                Origin::Unknown,
            ));
        };
        if btf_object_id(p).is_some() {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                "helper-arg",
                reg as i64,
                8,
                format!("helper {id} argument r{reg} is a BTF object pointer, not a map"),
                p.origin,
            ));
        }
        let Some(info) = self.cfg.maps.get(&fd).copied() else {
            return Err(self.unsupported(pc, format!("unknown map fd {fd}")));
        };
        Ok((fd, info))
    }

    /// `bpf_get_smp_processor_id` (helper 8): the kernel bounds the
    /// return to `[0, nr_cpu_ids - 1]` (#203). With one CPU the return
    /// is the constant 0 and no input channel is consumed (the kernel
    /// proves R0 == 0); otherwise the helper scalar channel is reduced
    /// modulo `nr_cpu_ids`, matching the symbolic axis.
    fn next_cpu_id(&mut self, id: i32, pc: u32) -> RtValue {
        let n = self.cfg.nr_cpu_ids.max(1);
        if n == 1 {
            self.call_sym = self.sym_const(0);
            return RtValue::scalar(0, Origin::Helper { id, pc });
        }
        let legacy_idx = self.scalar_cursor;
        self.scalar_cursor += 1;
        let ordinal = next_ordinal(&mut self.helper_scalar_ordinals, pc);
        let raw = self
            .input
            .resolve_helper_scalar(pc, ordinal, legacy_idx)
            .map(|resolved| resolved.value)
            .unwrap_or(match legacy_idx % 3 {
                0 => 0,
                1 => 1,
                _ => u64::MAX,
            });
        let value = raw % u64::from(n);
        if let Some(sym) = self.sym.as_mut() {
            let sym_val = sym.bounded_helper_scalar(pc, ordinal, n);
            self.call_sym = Some(sym_val);
        }
        RtValue::scalar(value, Origin::Helper { id, pc })
    }

    fn helper_result(
        &mut self,
        pc: u32,
        id: i32,
        proto: &crate::helper::HelperPrototype,
    ) -> R<RtValue> {
        match proto.return_type {
            HelperReturn::Fixed(crate::state::RegState::Scalar(bounds)) if bounds.is_constant() => {
                let value = bounds.smin as u64;
                self.call_sym = self.sym_const(value);
                Ok(RtValue::scalar(value, Origin::Helper { id, pc }))
            }
            HelperReturn::Fixed(crate::state::RegState::Scalar(_)) => {
                Ok(self.next_helper_scalar(id, pc))
            }
            HelperReturn::CpuId => Ok(self.next_cpu_id(id, pc)),
            _ => Err(self.unsupported(pc, format!("helper {id} pointer return not modeled"))),
        }
    }

    fn do_call(&mut self, pc: u32, insn: &BpfInsn, id: i32) -> R<RtValue> {
        self.trace.helper_calls.push((pc, id));
        let Some(proto) = helper_prototype(id) else {
            return Err(self.unsupported(pc, format!("unknown helper {id}")));
        };
        let args: &[ArgType] = proto.args;
        for (i, expected) in args.iter().enumerate() {
            self.check_arg(pc, insn, id, *expected, (i + 1) as u8)?;
        }
        match id {
            1 => self.helper_map_lookup(pc, insn),
            2 => self.helper_map_update(pc, insn),
            3 => self.helper_map_delete(pc, insn),
            131 => self.helper_ringbuf_reserve(pc, insn),
            132 | 133 => self.helper_ringbuf_release(pc, insn, id),
            197 => self.helper_dynptr_from_mem(pc, insn),
            201 => self.helper_dynptr_read(pc, insn),
            202 => self.helper_dynptr_write(pc, insn),
            203 => self.helper_dynptr_data(pc, insn),
            _ => self.helper_result(pc, id, proto),
        }
    }

    // ── kfunc dispatch (BTF-signature contracts) ───────────────────────────

    /// Execute a `BPF_PSEUDO_KFUNC_CALL` through the runtime contract table.
    /// The model covers the reference graph (`bpf_obj_drop`,
    /// `bpf_refcount_acquire`, `bpf_kptr_xchg`) and rejects every other
    /// BTF id as an unsupported surface — the kernel has no way to call an
    /// unverified kfunc either, so this is never a guessed verdict.
    fn do_kfunc(&mut self, pc: u32, insn: &BpfInsn, btf_id: i32) -> R<RtValue> {
        let Some(contract) = kfunc_runtime_contract(btf_id) else {
            return Err(self.unsupported(
                pc,
                format!("kfunc {btf_id} not modeled (no runtime contract)"),
            ));
        };
        if kfunc_prototype(btf_id).is_none() {
            return Err(self.unsupported(
                pc,
                format!("kfunc {btf_id} not modeled (no mini prototype)"),
            ));
        }
        let mut objects: [Option<u32>; 5] = [None; 5];
        let mut dest: Option<KptrKey> = None;
        for (i, kind) in contract.args.iter().enumerate() {
            let reg = (i + 1) as u8;
            match kind {
                KfuncArgKind::BtfObject => {
                    objects[i] = Some(
                        self.kfunc_object_arg(pc, insn, btf_id, reg, false)?
                            .expect("non-null BTF object argument"),
                    )
                }
                KfuncArgKind::BtfObjectOrNull => {
                    objects[i] = self.kfunc_object_arg(pc, insn, btf_id, reg, true)?;
                }
                KfuncArgKind::KptrDest => dest = Some(self.kfunc_kptr_dest(pc, insn, btf_id, reg)?),
            }
        }
        match contract.op {
            KfuncOp::RefDrop => {
                let id = objects[0].expect("the contract checked argument 1");
                self.btf_drop(pc, insn, btf_id, id)?;
                match contract.ret {
                    // RET_VOID: R0 is not initialized (kernel `NOT_INIT`).
                    KfuncReturnKind::Void => Ok(RtValue::Scalar {
                        bits: 0,
                        defined: false,
                        origin: Origin::Helper { id: btf_id, pc },
                    }),
                    KfuncReturnKind::BtfObjectOrNull => {
                        Err(self.unsupported(pc, format!("kfunc {btf_id} return kind not modeled")))
                    }
                }
            }
            KfuncOp::RefAcquire => {
                let id = objects[0].expect("the contract checked argument 1");
                self.btf_acquire(pc, insn, btf_id, id)?;
                Ok(btf_object_ptr(id, Origin::Helper { id: btf_id, pc }))
            }
            KfuncOp::KptrXchg => {
                let dest = dest.expect("the contract checked the destination");
                let previous = self.kptr_xchg(pc, dest, objects[1])?;
                Ok(match previous {
                    Some(id) => btf_object_ptr(id, Origin::Helper { id: btf_id, pc }),
                    None => kfunc_value(0, btf_id, pc),
                })
            }
        }
    }

    /// Read one BTF object argument. `nullable` allows the NULL constant
    /// (kernel `ARG_PTR_TO_BTF_ID_OR_NULL`). A released object is a lifetime
    /// violation, not a surface gap: the kernel's verifier tracks the same
    /// reference and rejects such a program upstream.
    fn kfunc_object_arg(
        &self,
        pc: u32,
        insn: &BpfInsn,
        btf_id: i32,
        reg: u8,
        nullable: bool,
    ) -> R<Option<u32>> {
        let v = self.read_reg(pc, insn, reg)?;
        if let RtValue::Scalar { bits: 0, .. } = v
            && nullable
        {
            return Ok(None);
        }
        let RtValue::Ptr(p) = v else {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                "kfunc-arg",
                reg as i64,
                8,
                format!("kfunc {btf_id} argument r{reg} is not a BTF object pointer"),
                Origin::Unknown,
            ));
        };
        let Some(id) = btf_object_id(p) else {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                "kfunc-arg",
                reg as i64,
                8,
                format!("kfunc {btf_id} argument r{reg} is not a BTF object pointer"),
                p.origin,
            ));
        };
        let Some(object) = self.mem.objects.get(&id) else {
            return Err(
                self.unsupported(pc, format!("BTF object {id} is not in the runtime table"))
            );
        };
        if object.refs == 0 {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                format!("btf-object[{id}]"),
                0,
                8,
                format!(
                    "kfunc {btf_id} argument r{reg} uses a BTF object after its last reference was released"
                ),
                Origin::Helper { id: btf_id, pc },
            ));
        }
        Ok(Some(id))
    }

    /// Validate `bpf_kptr_xchg`'s destination: the pointer to the kptr field
    /// (kernel `ARG_KPTR_XCHG_DEST`), i.e. an aligned 8-byte slot inside a
    /// map value or the BPF stack.
    fn kfunc_kptr_dest(&mut self, pc: u32, insn: &BpfInsn, btf_id: i32, reg: u8) -> R<KptrKey> {
        let v = self.read_reg(pc, insn, reg)?;
        let RtValue::Ptr(p) = v else {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                "kfunc-arg",
                reg as i64,
                8,
                format!("kfunc {btf_id} destination r{reg} is not a pointer to a kptr field"),
                Origin::Unknown,
            ));
        };
        let aligned = p.offset.rem_euclid(8) == 0;
        match p.region {
            PtrRegion::MapValue { fd, index } => {
                let Some(info) = self.cfg.maps.get(&fd).copied() else {
                    return Err(self.unsupported(pc, format!("unknown map fd {fd}")));
                };
                if !aligned || p.offset < 0 || p.offset + 8 > info.value_size as i64 {
                    return Err(self.viol(
                        pc,
                        insn,
                        GapClass::G4,
                        format!("map-value[fd={fd},index={index}]@{}", p.offset),
                        p.offset,
                        8,
                        format!("kfunc {btf_id} kptr destination is not an aligned 8-byte map value slot"),
                        p.origin,
                    ));
                }
                Ok(KptrKey::MapValue {
                    fd,
                    index,
                    off: p.offset,
                })
            }
            PtrRegion::Stack { frame } => {
                let limit = self.cfg.stack_limit as i64;
                if !aligned || p.offset > -8 || p.offset < -limit {
                    return Err(self.viol(
                        pc,
                        insn,
                        GapClass::G4,
                        format!("stack[frame={frame}]@{}", p.offset),
                        p.offset,
                        8,
                        format!(
                            "kfunc {btf_id} kptr destination is not an aligned 8-byte stack slot"
                        ),
                        p.origin,
                    ));
                }
                Ok(KptrKey::Stack {
                    frame,
                    off: p.offset,
                })
            }
            _ => Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                p.region_name(),
                p.offset,
                8,
                format!(
                    "kfunc {btf_id} kptr destination must point into a map value or the BPF stack"
                ),
                p.origin,
            )),
        }
    }

    /// `bpf_obj_drop`: consume one owning reference and free the object when
    /// the last one goes away. A second drop (or any later use) sees zero
    /// live references and is reported by [`Self::kfunc_object_arg`].
    fn btf_drop(&mut self, pc: u32, insn: &BpfInsn, btf_id: i32, id: u32) -> R<()> {
        let Some(object) = self.mem.objects.get_mut(&id) else {
            return Err(
                self.unsupported(pc, format!("BTF object {id} is not in the runtime table"))
            );
        };
        // [`Self::kfunc_object_arg`] already rejects released objects; keep
        // the guard so the refcount itself stays the invariant owner.
        if object.refs == 0 {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                format!("btf-object[{id}]"),
                0,
                8,
                format!("kfunc {btf_id} drops a BTF object with no live reference (double drop)"),
                Origin::Helper { id: btf_id, pc },
            ));
        }
        object.refs -= 1;
        Ok(())
    }

    /// `bpf_refcount_acquire`: add one owning reference to the object.
    fn btf_acquire(&mut self, pc: u32, insn: &BpfInsn, btf_id: i32, id: u32) -> R<()> {
        let Some(object) = self.mem.objects.get_mut(&id) else {
            return Err(
                self.unsupported(pc, format!("BTF object {id} is not in the runtime table"))
            );
        };
        if object.refs == 0 {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                format!("btf-object[{id}]"),
                0,
                8,
                format!(
                    "kfunc {btf_id} acquires a BTF object after its last reference was released"
                ),
                Origin::Helper { id: btf_id, pc },
            ));
        }
        object.refs = object.refs.saturating_add(1);
        Ok(())
    }

    /// Create a referenced runtime BTF object (`bpf_obj_new` is outside the
    /// verified kfunc table; a map kptr field left populated by a previous
    /// program run is the program-visible source).
    fn new_btf_object(&mut self, pc: u32) -> R<u32> {
        if self.mem.objects.len() >= MAX_BTF_OBJECTS {
            return Err(self.unsupported(
                pc,
                format!("more than {MAX_BTF_OBJECTS} BTF objects in one execution"),
            ));
        }
        let id = self.mem.next_object;
        self.mem.next_object += 1;
        self.mem.objects.insert(id, BtfObject { refs: 1 });
        Ok(id)
    }

    /// `bpf_kptr_xchg`: move the argument reference into the kptr slot and
    /// return the object that was stored there (an owning reference handed
    /// back to the program) or NULL. The first exchange at a slot seeds the
    /// slot's initial state from the decision channel (bit 0: the map already
    /// holds a kptr from a previous run), which makes the lifecycle paths
    /// program-visible without inventing a kfunc id.
    fn kptr_xchg(&mut self, pc: u32, key: KptrKey, new_obj: Option<u32>) -> R<Option<u32>> {
        if !self.mem.kptr_slots.contains_key(&key) {
            let decision = self.next_decision(pc);
            let seeded = if decision & 1 != 0 {
                Some(self.new_btf_object(pc)?)
            } else {
                None
            };
            self.mem.kptr_slots.insert(key, seeded);
        }
        Ok(self.mem.kptr_slots.insert(key, new_obj).flatten())
    }

    /// `bpf_map_lookup_elem` (helper 1).
    ///
    /// An ARRAY map is deterministic: `array_map_lookup_elem()`
    /// (kernel/bpf/arraymap.c) returns NULL exactly when
    /// `index >= max_entries`, and the map value otherwise. The kernel
    /// verifier models the same fact: `can_elide_value_nullness()`
    /// (kernel/bpf/verifier.c:13659) accepts ARRAY/PERCPU_ARRAY maps, and
    /// `check_helper_call()` clears `PTR_MAYBE_NULL` from R0 once
    /// `get_max_map_key()` proves the stack key is below `max_entries`
    /// (`env->bpf_capable`).
    ///
    /// So the miss bit of the decision channel must not fabricate a NULL
    /// result for an in-range ARRAY key: no input reaches that path at run
    /// time, and the kernel treats the branch on it as dead code. That is
    /// exactly the bounded loop of issue #205 (`call 1` with
    /// `if r0 == 0 goto pc-2`): the kernel verifies the loop body once with
    /// the header state (R1 = map_ptr) and never re-executes the header with
    /// the helper-clobbered R1..R5, so the runtime's G5 on the back edge was a
    /// false positive. When the key can be out of range (a non-constant key,
    /// or one >= `max_entries`) the NULL result stays reachable and the
    /// kernel itself rejects the same back edge with `R1 !read_ok`.
    ///
    /// The decision channel is still consumed so keyed decision ordinals stay
    /// aligned with the input search; the miss bit only applies to map types
    /// whose lookup may fail for an in-range key (the kernel does not elide
    /// nullness for them either).
    fn helper_map_lookup(&mut self, pc: u32, insn: &BpfInsn) -> R<RtValue> {
        let (fd, info) = self.map_arg(pc, insn, 1, 1)?;
        let key_val = self.read_reg(pc, insn, 2)?;
        let key_bytes =
            self.read_stack_bytes(pc, insn, key_val, info.key_size as usize, "map key")?;
        let index = bytes_to_u64(&key_bytes);
        let key_sym = self.sym_stack_value(key_val, info.key_size as usize);
        let decision = self.next_decision(pc);
        let dsym = self.last_decision_sym.take();
        let elide_nullness = info.map_type == MapType::Array;
        let nonzero_bits = Ptr::new(PtrRegion::MapValue { fd, index }, 0).bits();
        if let Some(sym) = self.sym.as_mut()
            && let Some(d) = dsym.as_ref()
        {
            let result = sym.map_lookup_result(
                d,
                index,
                key_sym.as_ref(),
                info.max_entries as u64,
                nonzero_bits,
                elide_nullness,
            );
            self.call_sym = Some(result);
        }
        let miss = !elide_nullness && decision & 1 != 0;
        if miss || index >= info.max_entries as u64 {
            Ok(RtValue::scalar(0, Origin::Helper { id: 1, pc }))
        } else {
            // ensure the entry exists so the read is recorded
            self.ensure_cell(pc, fd, index)?;
            Ok(RtValue::Ptr(Ptr::new(PtrRegion::MapValue { fd, index }, 0)))
        }
    }

    fn helper_map_update(&mut self, pc: u32, insn: &BpfInsn) -> R<RtValue> {
        let (fd, info) = self.map_arg(pc, insn, 2, 1)?;
        let key_val = self.read_reg(pc, insn, 2)?;
        let key_bytes =
            self.read_stack_bytes(pc, insn, key_val, info.key_size as usize, "map key")?;
        let index = bytes_to_u64(&key_bytes);
        let key_sym = self.sym_stack_value(key_val, info.key_size as usize);
        let value_val = self.read_reg(pc, insn, 3)?;
        let value_bytes =
            self.read_stack_bytes(pc, insn, value_val, info.value_size as usize, "map value")?;
        let value_sym = self.sym_stack_value(value_val, info.value_size as usize);
        let _flags = self.read_bits_allow_ptr_leaks(pc, insn, 4)?;
        let decision = self.next_decision(pc);
        let dsym = self.last_decision_sym.take();
        if let Some(sym) = self.sym.as_mut()
            && let Some(d) = dsym.as_ref()
        {
            let result = sym.map_update_result(
                d,
                index,
                key_sym.as_ref(),
                info.max_entries as u64,
                (-22i64) as u64,
            );
            self.call_sym = Some(result);
        }
        if decision & 1 != 0 || index >= info.max_entries as u64 {
            return Ok(RtValue::scalar(
                (-22i64) as u64,
                Origin::Helper { id: 2, pc },
            ));
        }
        let (n, copied) = {
            let cell = self.ensure_cell(pc, fd, index)?;
            let n = value_bytes.len().min(cell.bytes.len());
            cell.bytes[..n].copy_from_slice(&value_bytes[..n]);
            for d in &mut cell.defined[..n] {
                *d = true;
            }
            (n, cell.bytes.len())
        };
        let _ = copied;
        if let Some(sym) = self.sym.as_mut() {
            sym.map_store(fd, index, 0, n, value_sym.as_ref());
        }
        Ok(RtValue::scalar(0, Origin::Helper { id: 2, pc }))
    }

    fn helper_map_delete(&mut self, pc: u32, insn: &BpfInsn) -> R<RtValue> {
        let (_fd, info) = self.map_arg(pc, insn, 3, 1)?;
        let key_val = self.read_reg(pc, insn, 2)?;
        let _key_bytes =
            self.read_stack_bytes(pc, insn, key_val, info.key_size as usize, "map key")?;
        let _ = self.next_decision(pc);
        self.last_decision_sym = None;
        Ok(self.next_helper_scalar(3, pc))
    }

    fn helper_ringbuf_reserve(&mut self, pc: u32, insn: &BpfInsn) -> R<RtValue> {
        let (fd, info) = self.map_arg(pc, insn, 131, 1)?;
        if info.map_type != crate::env::MapType::Ringbuf {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                format!("map-object[fd={fd}]"),
                0,
                16,
                "ringbuf_reserve called with a non-ringbuf map",
                Origin::Helper { id: 131, pc },
            ));
        }
        let size_sym = self.sym_reg(2);
        let (size, _) = self.read_bits_allow_ptr_leaks(pc, insn, 2)?;
        // `bpf_ringbuf_reserve` (`kernel/bpf/ringbuf.c`): a non-zero flags
        // value returns NULL before any size check.
        let (flags, _) = self.read_bits_allow_ptr_leaks(pc, insn, 3)?;
        let decision = self.next_decision(pc);
        let dsym = self.last_decision_sym.take();
        let nonzero_bits = Ptr::new(PtrRegion::Ringbuf { id: 0 }, 0).bits();
        if let Some(sym) = self.sym.as_mut()
            && let Some(d) = dsym.as_ref()
        {
            let result = sym.ringbuf_reserve_result(d, size, size_sym.as_ref(), nonzero_bits);
            self.call_sym = Some(result);
        }
        // Size 0 is a legal (empty) reservation; only an explicit failure, a
        // size above the model cap or a full ring yields NULL.
        if decision & 1 != 0 || flags != 0 || size > RINGBUF_MODEL_CAPACITY {
            return Ok(RtValue::scalar(0, Origin::Helper { id: 131, pc }));
        }
        // `__bpf_ringbuf_reserve` charges `round_up(size + hdr, 8)` bytes
        // against the ring and fails when that exceeds `rb->mask`
        // (`bpf_ringbuf_has_space`: `new_prod_pos - cons_pos > rb->mask`), so
        // one byte of the ring always stays free (#227).
        let reserved = (size + RINGBUF_HDR_SZ).next_multiple_of(8) as usize;
        let capacity = ringbuf_capacity(&info) as usize;
        let occupied = self.mem.ring_occupied.get(&fd).copied().unwrap_or(0);
        if occupied + reserved > capacity - 1 {
            // A full ring returns NULL; keep the symbolic result in sync.
            self.call_sym = self.sym_const(0);
            return Ok(RtValue::scalar(0, Origin::Helper { id: 131, pc }));
        }
        let retained: usize = self.mem.ring_occupied.values().sum();
        if retained + reserved > MAX_RINGBUF_RETAINED_BYTES {
            return Err(self.unsupported(
                pc,
                format!("ringbuf reservations retain more than {MAX_RINGBUF_RETAINED_BYTES} bytes"),
            ));
        }
        let len = size as usize;
        let id_slice = self.mem.ring.len() as u32;
        *self.mem.ring_occupied.entry(fd).or_insert(0) += reserved;
        self.mem.ring.push(RingSlice {
            bytes: vec![0u8; len],
            defined: vec![true; len],
            released: false,
            map_fd: fd,
            reserved,
        });
        Ok(RtValue::Ptr(Ptr::new(
            PtrRegion::Ringbuf { id: id_slice },
            0,
        )))
    }

    fn helper_ringbuf_release(&mut self, pc: u32, insn: &BpfInsn, id: i32) -> R<RtValue> {
        let v = self.read_reg(pc, insn, 1)?;
        let _flags = self.read_bits_allow_ptr_leaks(pc, insn, 2)?;
        let RtValue::Ptr(Ptr {
            region: PtrRegion::Ringbuf { id: slice_id },
            ..
        }) = v
        else {
            // A dynptr slice (MapSlice) or any other memory pointer is not
            // the reservation handle the release helper expects.
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                "helper-arg",
                1,
                8,
                format!("ringbuf release helper {id} expects a ringbuf reservation"),
                Origin::Helper { id, pc },
            ));
        };
        let Some(slice) = self.mem.ring.get_mut(slice_id as usize) else {
            return Err(self.unsupported(pc, format!("ringbuf slice {slice_id} missing")));
        };
        if slice.released {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                format!("ringbuf[{slice_id}]"),
                0,
                8,
                "double release of a ringbuf reservation",
                Origin::Helper { id, pc },
            ));
        }
        slice.released = true;
        // Submit/discard reclaims the record: drop the payload buffers and
        // the ring bytes the reservation occupied (#227). The slice entry
        // itself stays so a stale pointer still reports access-after-release
        // and a second release still reports a double release.
        slice.bytes = Vec::new();
        slice.defined = Vec::new();
        let (map_fd, reserved) = (slice.map_fd, slice.reserved);
        if let Some(occupied) = self.mem.ring_occupied.get_mut(&map_fd) {
            *occupied = occupied.saturating_sub(reserved);
            if *occupied == 0 {
                self.mem.ring_occupied.remove(&map_fd);
            }
        }
        // RET_VOID: the model keeps the historical zero result (a program
        // that reads R0 afterwards is rejected by the kernel at load time).
        Ok(RtValue::scalar(0, Origin::Helper { id, pc }))
    }

    // ── dynptr state ───────────────────────────────────────────────────────

    /// Resolve the dynptr stack slot in `reg`. A slot without a live dynptr
    /// is a helper-contract violation; a slot holding the empty dynptr of a
    /// failed `bpf_dynptr_from_mem` resolves with `valid == false` and the
    /// helpers return `-EINVAL` (kernel `bpf_dynptr_set_null`).
    fn dynptr_slot(&self, pc: u32, insn: &BpfInsn, reg: u8) -> R<(DynptrKey, DynptrSlot)> {
        let v = self.read_reg(pc, insn, reg)?;
        let RtValue::Ptr(Ptr {
            region: PtrRegion::Stack { frame },
            offset,
            ..
        }) = v
        else {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                "helper-arg",
                reg as i64,
                8,
                "expected a stack pointer to a dynptr slot",
                Origin::Unknown,
            ));
        };
        let key = DynptrKey { frame, offset };
        match self.mem.dynptrs.get(&key) {
            Some(slot) => Ok((key, *slot)),
            None => Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                format!("stack[frame={frame}]"),
                offset,
                16,
                "helper argument is not an initialized dynptr",
                Origin::Unknown,
            )),
        }
    }

    /// Bytes available from a dynptr's start pointer to the end of its
    /// backing region (`ARG_PTR_TO_UNINIT_MEM` bounds).
    fn dynptr_target_capacity(&self, pc: u32, insn: &BpfInsn, target: Ptr) -> R<u64> {
        match target.region {
            PtrRegion::MapValue { fd, index } => {
                let Some(info) = self.cfg.maps.get(&fd).copied() else {
                    return Err(self.unsupported(
                        pc,
                        format!("map fd {fd} has no map metadata in this environment"),
                    ));
                };
                if target.offset < 0 || target.offset > info.value_size as i64 {
                    return Err(self.viol(
                        pc,
                        insn,
                        GapClass::G2,
                        format!("map-value[fd={fd},index={index}]"),
                        target.offset,
                        0,
                        "dynptr_from_mem data pointer outside map value",
                        target.origin,
                    ));
                }
                Ok(info.value_size as u64 - target.offset as u64)
            }
            PtrRegion::Stack { frame } => {
                if (frame as usize) >= self.frames.len() {
                    return Err(self.unsupported(
                        pc,
                        format!("dynptr_from_mem data pointer to inactive stack frame {frame}"),
                    ));
                }
                let limit = self.cfg.stack_limit as i64;
                if target.offset > 0 || target.offset < -limit {
                    return Err(self.viol(
                        pc,
                        insn,
                        GapClass::G2,
                        format!("stack[frame={frame}]"),
                        target.offset,
                        0,
                        "dynptr_from_mem data pointer outside the stack frame",
                        target.origin,
                    ));
                }
                Ok((-target.offset) as u64)
            }
            _ => Err(self.unsupported(pc, "dynptr_from_mem target region not modeled")),
        }
    }

    /// Copy `len` bytes out of the dynptr's backing memory. A stack buffer
    /// handed to `bpf_dynptr_from_mem` may be uninitialized
    /// (`ARG_PTR_TO_UNINIT_MEM`); the helper copies the residue, so undefined
    /// bytes read as zero exactly like the privileged concrete model.
    fn dynptr_read_bytes(
        &mut self,
        pc: u32,
        _insn: &BpfInsn,
        target: Ptr,
        dyn_off: u64,
        len: usize,
    ) -> R<Vec<u8>> {
        match target.region {
            PtrRegion::MapValue { fd, index } => {
                let start = target.offset + dyn_off as i64;
                let cell = self.ensure_cell(pc, fd, index)?;
                if start < 0 || start as usize + len > cell.bytes.len() {
                    return Err(self.unsupported(pc, "dynptr target range outside the map value"));
                }
                let start = start as usize;
                Ok(cell.bytes[start..start + len].to_vec())
            }
            PtrRegion::Stack { frame } => {
                // A dynptr whose target frame has already returned is dead:
                // never index the live frame stack with a stale frame number.
                if (frame as usize) >= self.frames.len() {
                    return Err(self.unsupported(
                        pc,
                        format!("dynptr target stack frame {frame} is no longer active"),
                    ));
                }
                let start = target.offset + self.cfg.stack_limit as i64 + dyn_off as i64;
                if start < 0 || start as usize + len > MAX_STACK_SIZE {
                    return Err(self.unsupported(pc, "dynptr target range outside the stack frame"));
                }
                let start = start as usize;
                let frame_mem = &self.frames[frame as usize];
                Ok((start..start + len)
                    .map(|i| {
                        if frame_mem.defined[i] {
                            frame_mem.bytes[i]
                        } else {
                            0
                        }
                    })
                    .collect())
            }
            _ => Err(self.unsupported(pc, "dynptr target region not modeled")),
        }
    }

    /// Copy `bytes` into the dynptr's backing memory.
    fn dynptr_target_store(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        target: Ptr,
        dyn_off: u64,
        bytes: &[u8],
    ) -> R<()> {
        match target.region {
            PtrRegion::MapValue { fd, index } => {
                let start = target.offset + dyn_off as i64;
                let cell = self.ensure_cell(pc, fd, index)?;
                if start < 0 || start as usize + bytes.len() > cell.bytes.len() {
                    return Err(self.unsupported(pc, "dynptr target range outside the map value"));
                }
                let start = start as usize;
                cell.bytes[start..start + bytes.len()].copy_from_slice(bytes);
                for d in &mut cell.defined[start..start + bytes.len()] {
                    *d = true;
                }
                Ok(())
            }
            PtrRegion::Stack { frame } => {
                let slot = RtValue::Ptr(Ptr {
                    region: PtrRegion::Stack { frame },
                    offset: target.offset + dyn_off as i64,
                    origin: target.origin,
                });
                self.write_stack_bytes(pc, insn, slot, bytes)
            }
            _ => Err(self.unsupported(pc, "dynptr target region not modeled")),
        }
    }

    /// Read a helper memory argument (kernel `ARG_PTR_TO_MEM`): a map value,
    /// a dynptr slice or a stack buffer.
    fn read_helper_mem(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        value: RtValue,
        size: usize,
        what: &str,
    ) -> R<Vec<u8>> {
        // A zero-length read of the constant NULL pointer is kernel-accepted
        // for an `ARG_MEM_SIZE_OR_ZERO` buffer (#233) and touches no byte.
        if size == 0 && matches!(value, RtValue::Scalar { bits: 0, .. }) {
            return Ok(Vec::new());
        }
        let RtValue::Ptr(p) = value else {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                "helper-arg",
                0,
                size as u32,
                format!("{what}: expected a memory buffer"),
                Origin::Unknown,
            ));
        };
        match p.region {
            PtrRegion::Stack { .. } => self.read_stack_bytes(pc, insn, value, size, what),
            PtrRegion::MapValue { fd, index } => {
                let Some(info) = self.cfg.maps.get(&fd).copied() else {
                    return Err(self.unsupported(
                        pc,
                        format!("map fd {fd} has no map metadata in this environment"),
                    ));
                };
                if p.offset < 0 || p.offset + size as i64 > info.value_size as i64 {
                    return Err(self.viol(
                        pc,
                        insn,
                        GapClass::G2,
                        format!("map-value[fd={fd},index={index}]"),
                        p.offset,
                        size as u32,
                        format!("{what}: buffer access outside the map value"),
                        p.origin,
                    ));
                }
                let start = p.offset as usize;
                let privileged = self.cfg.privileged;
                let cell = self.ensure_cell(pc, fd, index)?;
                for i in start..start + size {
                    if !cell.defined[i] && !privileged {
                        return Err(self.viol(
                            pc,
                            insn,
                            GapClass::G5,
                            format!("map-value[fd={fd},index={index}]"),
                            i as i64,
                            1,
                            format!("{what}: read of undefined map value byte"),
                            Origin::Map {
                                fd,
                                index,
                                off: i as i64,
                            },
                        ));
                    }
                }
                Ok((start..start + size)
                    .map(|i| if cell.defined[i] { cell.bytes[i] } else { 0 })
                    .collect())
            }
            PtrRegion::MapSlice {
                fd,
                index,
                base,
                len,
            } => {
                if p.offset < 0 || p.offset + size as i64 > len as i64 {
                    return Err(self.viol(
                        pc,
                        insn,
                        GapClass::G2,
                        format!("map-slice[fd={fd},index={index}]"),
                        p.offset,
                        size as u32,
                        format!("{what}: buffer access outside the dynptr slice"),
                        p.origin,
                    ));
                }
                let start = (base + p.offset) as usize;
                let cell = self.ensure_cell(pc, fd, index)?;
                Ok((start..start + size).map(|i| cell.bytes[i]).collect())
            }
            _ => Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                p.region_name(),
                p.offset,
                size as u32,
                format!("{what}: expected a map value, dynptr slice or stack buffer"),
                p.origin,
            )),
        }
    }

    /// Write a helper memory argument (kernel `ARG_PTR_TO_UNINIT_MEM`).
    fn write_helper_mem(
        &mut self,
        pc: u32,
        insn: &BpfInsn,
        value: RtValue,
        bytes: &[u8],
        what: &str,
    ) -> R<()> {
        // A zero-length write to the constant NULL pointer is kernel-accepted
        // for an `ARG_MEM_SIZE_OR_ZERO` buffer (#233) and touches no byte.
        if bytes.is_empty() && matches!(value, RtValue::Scalar { bits: 0, .. }) {
            return Ok(());
        }
        let RtValue::Ptr(p) = value else {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                "helper-arg",
                0,
                bytes.len() as u32,
                format!("{what}: expected a writable memory buffer"),
                Origin::Unknown,
            ));
        };
        match p.region {
            PtrRegion::Stack { .. } => self.write_stack_bytes(pc, insn, value, bytes),
            PtrRegion::MapValue { fd, index } => {
                let Some(info) = self.cfg.maps.get(&fd).copied() else {
                    return Err(self.unsupported(
                        pc,
                        format!("map fd {fd} has no map metadata in this environment"),
                    ));
                };
                if p.offset < 0 || p.offset + bytes.len() as i64 > info.value_size as i64 {
                    return Err(self.viol(
                        pc,
                        insn,
                        GapClass::G1,
                        format!("map-value[fd={fd},index={index}]"),
                        p.offset,
                        bytes.len() as u32,
                        format!("{what}: write outside the map value"),
                        p.origin,
                    ));
                }
                let start = p.offset as usize;
                let cell = self.ensure_cell(pc, fd, index)?;
                cell.bytes[start..start + bytes.len()].copy_from_slice(bytes);
                for d in &mut cell.defined[start..start + bytes.len()] {
                    *d = true;
                }
                Ok(())
            }
            PtrRegion::MapSlice {
                fd,
                index,
                base,
                len,
            } => {
                if p.offset < 0 || p.offset + bytes.len() as i64 > len as i64 {
                    return Err(self.viol(
                        pc,
                        insn,
                        GapClass::G1,
                        format!("map-slice[fd={fd},index={index}]"),
                        p.offset,
                        bytes.len() as u32,
                        format!("{what}: write outside the dynptr slice"),
                        p.origin,
                    ));
                }
                let start = (base + p.offset) as usize;
                let cell = self.ensure_cell(pc, fd, index)?;
                cell.bytes[start..start + bytes.len()].copy_from_slice(bytes);
                for d in &mut cell.defined[start..start + bytes.len()] {
                    *d = true;
                }
                Ok(())
            }
            _ => Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                p.region_name(),
                p.offset,
                bytes.len() as u32,
                format!("{what}: expected a map value, dynptr slice or stack buffer"),
                p.origin,
            )),
        }
    }

    /// Invalidate every dynptr whose two 16-byte stack slots overlap
    /// `[start, start + size)` of `frame`, and the slices it issued. Mirrors
    /// `destroy_if_dynptr_stack_slot` (`kernel/bpf/verifier.c`): any stack
    /// write over a dynptr slot ends the dynptr's life.
    fn invalidate_dynptrs_in_stack_range(&mut self, frame: u8, start: usize, size: usize) {
        // An empty range covers no byte, so it cannot overlap a dynptr slot.
        // Without this guard `slot_start < end && slot_end > start` matches
        // any 16-byte dynptr that merely straddles `start` (#225).
        if size == 0 {
            return;
        }
        let limit = self.cfg.stack_limit as i64;
        let end = start + size;
        let keys: Vec<DynptrKey> = self
            .mem
            .dynptrs
            .keys()
            .copied()
            .filter(|key| key.frame == frame)
            .filter(|key| {
                let slot_start = (key.offset + limit).max(0) as usize;
                let slot_end = slot_start + 16;
                slot_start < end && slot_end > start
            })
            .collect();
        for key in keys {
            self.invalidate_dynptr(key);
        }
    }

    /// Invalidate every dynptr that the callee frame `frame` owns or
    /// points into, and the slices it issued. Mirrors
    /// `destroy_dynptrs_in_stack_slots(env, callee, ...)` plus
    /// `invalidate_stack_slices(env, callee->frameno, ...)`
    /// (`kernel/bpf/verifier.c`): a callee-local dynptr slot dies with the
    /// frame, and a dynptr whose backing stack range lives in the dying frame
    /// cannot outlive it. The runtime models stack-backed dynptrs (the pinned
    /// kernel rejects `PTR_TO_STACK` data for `bpf_dynptr_from_mem` with
    /// "Unsupported reg type fp"), so a dynptr stored in a caller slot may
    /// still target the callee frame and must be dropped here.
    fn invalidate_frame_dynptrs(&mut self, frame: u8) {
        let keys: Vec<DynptrKey> = self
            .mem
            .dynptrs
            .iter()
            .filter(|(key, slot)| {
                key.frame == frame
                    || matches!(
                        slot.target.region,
                        PtrRegion::Stack { frame: target_frame } if target_frame == frame
                    )
            })
            .map(|(key, _)| *key)
            .collect();
        for key in keys {
            self.invalidate_dynptr(key);
        }
    }

    fn invalidate_dynptr(&mut self, key: DynptrKey) {
        self.mem.dynptrs.remove(&key);
        if let Some(slices) = self.mem.dynptr_slices.remove(&key) {
            for slice in slices {
                self.mem.invalid_slices.insert(slice);
            }
        }
    }

    fn helper_dynptr_from_mem(&mut self, pc: u32, insn: &BpfInsn) -> R<RtValue> {
        let data_val = self.read_reg(pc, insn, 1)?;
        // A constant NULL data pointer is only accepted with a zero size
        // (`ARG_MEM_SIZE_OR_ZERO`, #233); `bpf_dynptr_init` then records
        // data = NULL, which leaves the dynptr empty.
        let data = match data_val {
            RtValue::Ptr(p) => Some(p),
            RtValue::Scalar { bits: 0, .. } => None,
            _ => {
                return Err(self.viol(
                    pc,
                    insn,
                    GapClass::G4,
                    "helper-arg",
                    1,
                    8,
                    "dynptr_from_mem expects a memory buffer",
                    Origin::Unknown,
                ));
            }
        };
        let (size, _) = self.read_bits_allow_ptr_leaks(pc, insn, 2)?;
        let (flags, _) = self.read_bits_allow_ptr_leaks(pc, insn, 3)?;
        let slot_val = self.read_reg(pc, insn, 4)?;
        let RtValue::Ptr(Ptr {
            region: PtrRegion::Stack { frame },
            offset,
            ..
        }) = slot_val
        else {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                "helper-arg",
                4,
                8,
                "dynptr_from_mem expects a stack pointer for the dynptr slot",
                Origin::Unknown,
            ));
        };
        // The kernel resolves the slot through `dynptr_get_spi` ->
        // `stack_slot_obj_get_spi` (kernel/bpf/verifier.c): the offset must
        // be 8-byte aligned (`off % BPF_REG_SIZE`), and the 16-byte slot
        // pair (`BPF_DYNPTR_NR_SLOTS = 2`) must fit inside the frame
        // (`spi + 1 >= nr_slots` => off <= -16). The offset is NOT required
        // to be 16-byte aligned (#216).
        let limit = self.cfg.stack_limit as i64;
        if offset.rem_euclid(8) != 0 || offset > -16 || offset < -limit {
            return Err(self.viol(
                pc,
                insn,
                GapClass::G4,
                format!("stack[frame={frame}]"),
                offset,
                16,
                "dynptr_from_mem arg #4 is not an 8-byte-aligned 16-byte stack slot",
                Origin::Unknown,
            ));
        }
        let key = DynptrKey { frame, offset };
        // The helper always writes the 16-byte dynptr (zero on the error
        // path: `bpf_dynptr_set_null`), which also invalidates a dynptr that
        // previously lived in this slot.
        let slot_ptr = RtValue::Ptr(Ptr::new(PtrRegion::Stack { frame }, offset));
        self.write_stack_bytes(pc, insn, slot_ptr, &[0u8; 16])?;
        let empty = |mem: &mut Memory, valid: bool, target: Ptr, len: u32| {
            mem.dynptrs.insert(key, DynptrSlot { target, len, valid });
        };
        let target = data.unwrap_or(NULL_DYNPTR_TARGET);
        if size > DYNPTR_MAX_SIZE {
            empty(&mut self.mem, false, target, 0);
            return Ok(RtValue::scalar(E2BIG, Origin::Helper { id: 197, pc }));
        }
        // `flags` is unsupported by the helper: -EINVAL, empty dynptr.
        if flags != 0 {
            empty(&mut self.mem, false, target, 0);
            return Ok(RtValue::scalar(EINVAL, Origin::Helper { id: 197, pc }));
        }
        let Some(data) = data else {
            // NULL data with size 0: the kernel records data = NULL, so every
            // later dynptr read/write returns -EINVAL (`__bpf_dynptr_read`:
            // `!src->data`) and `bpf_dynptr_data` returns NULL — the empty
            // dynptr this model already tracks with `valid == false`.
            empty(&mut self.mem, false, NULL_DYNPTR_TARGET, 0);
            return Ok(RtValue::scalar(0, Origin::Helper { id: 197, pc }));
        };
        let capacity = self.dynptr_target_capacity(pc, insn, data)?;
        if size > capacity {
            // The kernel verifier enforces `size <= region` before the call;
            // a concrete overrun is a model-level divergence, handled like
            // the helper's error path (empty dynptr).
            empty(&mut self.mem, false, data, 0);
            return Ok(RtValue::scalar(EINVAL, Origin::Helper { id: 197, pc }));
        }
        empty(&mut self.mem, true, data, size as u32);
        Ok(RtValue::scalar(0, Origin::Helper { id: 197, pc }))
    }

    fn helper_dynptr_read(&mut self, pc: u32, insn: &BpfInsn) -> R<RtValue> {
        let dst_val = self.read_reg(pc, insn, 1)?;
        let (len, _) = self.read_bits_allow_ptr_leaks(pc, insn, 2)?;
        let (_key, slot) = self.dynptr_slot(pc, insn, 3)?;
        let (offset, _) = self.read_bits_allow_ptr_leaks(pc, insn, 4)?;
        let (flags, _) = self.read_bits_allow_ptr_leaks(pc, insn, 5)?;
        // `__bpf_dynptr_read`: `!src->data || flags` is -EINVAL, the
        // offset/length check is -E2BIG.
        if !slot.valid || flags != 0 {
            return Ok(RtValue::scalar(EINVAL, Origin::Helper { id: 201, pc }));
        }
        if !Self::dynptr_off_len_ok(offset, len, slot.len) {
            return Ok(RtValue::scalar(E2BIG, Origin::Helper { id: 201, pc }));
        }
        let bytes = self.dynptr_read_bytes(pc, insn, slot.target, offset, len as usize)?;
        self.write_helper_mem(pc, insn, dst_val, &bytes, "dynptr_read dst")?;
        Ok(RtValue::scalar(0, Origin::Helper { id: 201, pc }))
    }

    fn helper_dynptr_write(&mut self, pc: u32, insn: &BpfInsn) -> R<RtValue> {
        let (_key, slot) = self.dynptr_slot(pc, insn, 1)?;
        let (offset, _) = self.read_bits_allow_ptr_leaks(pc, insn, 2)?;
        let src_val = self.read_reg(pc, insn, 3)?;
        let (len, _) = self.read_bits_allow_ptr_leaks(pc, insn, 4)?;
        let (flags, _) = self.read_bits_allow_ptr_leaks(pc, insn, 5)?;
        // `__bpf_dynptr_write`: `!dst->data || rdonly` is -EINVAL, a
        // non-zero flags for the LOCAL type is -EINVAL as well.
        if !slot.valid || flags != 0 {
            return Ok(RtValue::scalar(EINVAL, Origin::Helper { id: 202, pc }));
        }
        if !Self::dynptr_off_len_ok(offset, len, slot.len) {
            return Ok(RtValue::scalar(E2BIG, Origin::Helper { id: 202, pc }));
        }
        let bytes = self.read_helper_mem(pc, insn, src_val, len as usize, "dynptr_write src")?;
        self.dynptr_target_store(pc, insn, slot.target, offset, &bytes)?;
        Ok(RtValue::scalar(0, Origin::Helper { id: 202, pc }))
    }

    fn helper_dynptr_data(&mut self, pc: u32, insn: &BpfInsn) -> R<RtValue> {
        let (key, slot) = self.dynptr_slot(pc, insn, 1)?;
        let (offset, _) = self.read_bits_allow_ptr_leaks(pc, insn, 2)?;
        let (len, _) = self.read_bits_allow_ptr_leaks(pc, insn, 3)?;
        // `bpf_dynptr_data`: a null/invalid dynptr, an out-of-range request
        // and a read-only dynptr all return NULL.
        if !slot.valid || !Self::dynptr_off_len_ok(offset, len, slot.len) {
            return Ok(RtValue::scalar(0, Origin::Helper { id: 203, pc }));
        }
        if len > u32::MAX as u64 {
            return Err(self.unsupported(
                pc,
                "dynptr_data length exceeds the modeled 32-bit slice width",
            ));
        }
        match slot.target.region {
            PtrRegion::MapValue { fd, index } => {
                let slice = (fd, index, slot.target.offset + offset as i64, len as u32);
                self.mem.dynptr_slices.entry(key).or_default().push(slice);
                Ok(RtValue::Ptr(Ptr {
                    region: PtrRegion::MapSlice {
                        fd,
                        index,
                        base: slice.2,
                        len: slice.3,
                    },
                    offset: 0,
                    origin: Origin::Helper { id: 203, pc },
                }))
            }
            // The slice lifetime of a stack-backed dynptr cannot be encoded
            // in the shared pointer regions; report the surface instead of
            // handing out an unbounded stack pointer.
            _ => Err(self.unsupported(pc, "dynptr_data over a non-map-value dynptr not modeled")),
        }
    }

    /// The kernel's `bpf_dynptr_check_off_len`
    /// (`include/linux/bpf.h`): `len <= size && offset <= size - len`.
    fn dynptr_off_len_ok(offset: u64, len: u64, size: u32) -> bool {
        let size = size as u64;
        len <= size && offset <= size - len
    }
}

#[derive(Debug, Clone, Copy)]
enum CmpOp {
    Eq,
    Ne,
    Ugt,
    Uge,
    Ult,
    Ule,
    Sgt,
    Sge,
    Slt,
    Sle,
}

impl CmpOp {
    fn branch_op(self) -> BranchOp {
        match self {
            CmpOp::Eq => BranchOp::Eq,
            CmpOp::Ne => BranchOp::Ne,
            CmpOp::Ugt => BranchOp::Gt,
            CmpOp::Uge => BranchOp::Ge,
            CmpOp::Ult => BranchOp::Lt,
            CmpOp::Ule => BranchOp::Le,
            CmpOp::Sgt => BranchOp::Sgt,
            CmpOp::Sge => BranchOp::Sge,
            CmpOp::Slt => BranchOp::Slt,
            CmpOp::Sle => BranchOp::Sle,
        }
    }
}

fn jmp32_branch_op(op: Jmp32Op) -> BranchOp {
    match op {
        Jmp32Op::Eq => BranchOp::Eq,
        Jmp32Op::Ne => BranchOp::Ne,
        Jmp32Op::Gt => BranchOp::Gt,
        Jmp32Op::Ge => BranchOp::Ge,
        Jmp32Op::Lt => BranchOp::Lt,
        Jmp32Op::Le => BranchOp::Le,
        Jmp32Op::Sgt => BranchOp::Sgt,
        Jmp32Op::Sge => BranchOp::Sge,
        Jmp32Op::Slt => BranchOp::Slt,
        Jmp32Op::Sle => BranchOp::Sle,
        Jmp32Op::Jset => BranchOp::Set,
    }
}

fn eval_cmp64(op: CmpOp, a: u64, b: u64) -> bool {
    match op {
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
        CmpOp::Ugt => a > b,
        CmpOp::Uge => a >= b,
        CmpOp::Ult => a < b,
        CmpOp::Ule => a <= b,
        CmpOp::Sgt => (a as i64) > (b as i64),
        CmpOp::Sge => (a as i64) >= (b as i64),
        CmpOp::Slt => (a as i64) < (b as i64),
        CmpOp::Sle => (a as i64) <= (b as i64),
    }
}

fn eval_cmp32(op: Jmp32Op, a: u32, b: u32) -> bool {
    match op {
        Jmp32Op::Eq => a == b,
        Jmp32Op::Ne => a != b,
        Jmp32Op::Gt => a > b,
        Jmp32Op::Ge => a >= b,
        Jmp32Op::Lt => a < b,
        Jmp32Op::Le => a <= b,
        Jmp32Op::Sgt => (a as i32) > (b as i32),
        Jmp32Op::Sge => (a as i32) >= (b as i32),
        Jmp32Op::Slt => (a as i32) < (b as i32),
        Jmp32Op::Sle => (a as i32) <= (b as i32),
        Jmp32Op::Jset => (a & b) != 0,
    }
}

fn alu_value(op: AluOp, width: AluWidth, a: u64, b: u64) -> u64 {
    match width {
        AluWidth::W64 => alu_const64(op, a, b),
        AluWidth::W32 => alu_const32(op, a, b),
    }
}

fn bytes_to_u64(bytes: &[u8]) -> u64 {
    let mut raw = 0u64;
    for (i, b) in bytes.iter().take(8).enumerate() {
        raw |= (*b as u64) << (8 * i);
    }
    raw
}

/// The kernel's `hide_returned_stack_ptrs` (prepare_func_exit): a stack
/// pointer a nested subprogram leaves in R0 is not a rejection, but the
/// caller cannot read it — the register becomes an undefined scalar
/// ("the caller cannot read the stack pointer in R%d"). Any later read of
/// R0 is a G5 violation, matching the kernel's "R0 !read_ok".
fn hide_returned_stack_ptr(v: Option<RtValue>) -> Option<RtValue> {
    match v {
        Some(RtValue::Ptr(Ptr {
            region: PtrRegion::Stack { .. },
            ..
        })) => Some(RtValue::Scalar {
            bits: 0,
            defined: false,
            origin: Origin::Unknown,
        }),
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::{MapInfo, MapType};
    use crate::insn::MemSize;
    use crate::prog_type::ProgType;
    use crate::runtime::{RuntimeInput, RuntimeOutcome, run_runtime};
    use std::collections::HashMap;

    fn kfunc_cfg() -> RuntimeConfig {
        let mut maps = HashMap::new();
        maps.insert(
            1,
            MapInfo {
                map_type: MapType::Array,
                key_size: 4,
                value_size: 16,
                max_entries: 1,
            },
        );
        RuntimeConfig {
            maps,
            ..RuntimeConfig::default()
        }
    }

    fn helper_cfg() -> RuntimeConfig {
        let mut maps = HashMap::new();
        maps.insert(
            1,
            MapInfo {
                map_type: MapType::Array,
                key_size: 4,
                value_size: 8,
                max_entries: 1,
            },
        );
        maps.insert(
            2,
            MapInfo {
                map_type: MapType::Ringbuf,
                key_size: 4,
                value_size: 8,
                max_entries: 1,
            },
        );
        RuntimeConfig {
            maps,
            ..RuntimeConfig::default()
        }
    }

    fn base(cfg: &RuntimeConfig) -> RuntimeInput {
        RuntimeInput::baseline(cfg)
    }

    fn map_value(dst: u8, offset: u32) -> BpfInsn {
        BpfInsn::LdMapValue {
            dst,
            fd: 1,
            offset,
            key_size: 4,
            value_size: 8,
        }
    }

    fn call(imm: i32) -> BpfInsn {
        BpfInsn::Call { imm }
    }

    fn kfunc(btf_id: i32) -> BpfInsn {
        BpfInsn::CallKfunc { btf_id }
    }

    fn exit() -> BpfInsn {
        BpfInsn::Exit
    }

    /// Sockets the bpf-next static-stack-liveness rule for a partial store
    /// over a spilled pointer: the partial-store rejection only fires while
    /// the slot still looks like a spilled pointer, which requires an
    /// instruction that can bring it back into a register — an *8-byte*
    /// load (`bpf_stack_slot_filled`, kernel/bpf/liveness.c:595: "a load of
    /// less than 8 bytes doesn't fill a pointer").
    ///
    /// Every expectation here was confirmed against the bpf-next
    /// `6eb627effe3d` verifier (QEMU guest, `--strict`), so the model and the
    /// kernel agree on all four shapes.
    mod stack_spill_liveness {
        use super::*;

        fn spill_ctx_at(offset: i16) -> BpfInsn {
            BpfInsn::StMem {
                src: 6,
                base: 10,
                offset,
                size: MemSize::DW,
            }
        }

        fn partial_store_at(offset: i16) -> BpfInsn {
            BpfInsn::StMem {
                src: 0,
                base: 10,
                offset,
                size: MemSize::W,
            }
        }

        fn load_at(dst: u8, offset: i16, size: MemSize) -> BpfInsn {
            BpfInsn::LdMem {
                dst,
                base: 10,
                offset,
                size,
                sign_extend: false,
            }
        }

        /// Dead slot halves are worth something only as a hint: without a
        /// branch, the spill and the partial store live in one state
        /// instance, so the kernel rejects.
        fn straight_line_prog() -> Vec<BpfInsn> {
            vec![
                BpfInsn::MovReg { dst: 6, src: 1 },
                spill_ctx_at(-64),
                BpfInsn::MovImm { dst: 0, imm: 18 },
                partial_store_at(-64),
                exit(),
            ]
        }

        /// The branch makes the target a fresh state instance, and no 8-byte
        /// load follows: kernel ACCEPT.
        fn branch_no_reload_prog() -> Vec<BpfInsn> {
            vec![
                BpfInsn::MovReg { dst: 6, src: 1 },
                spill_ctx_at(-64),
                BpfInsn::MovImm { dst: 0, imm: 18 },
                // r0 = 18, so `r0 != 0` takes the branch to the store.
                BpfInsn::JneImm {
                    dst: 0,
                    imm: 0,
                    offset: 1,
                },
                exit(),
                partial_store_at(-64),
                exit(),
            ]
        }

        /// Same, but a narrow (4-byte) read of the slot follows. A narrow
        /// read keeps the bytes live, not the spilled pointer: kernel ACCEPT.
        fn branch_narrow_read_prog() -> Vec<BpfInsn> {
            let mut prog = branch_no_reload_prog();
            prog.insert(6, load_at(1, -64, MemSize::W));
            prog
        }

        /// Same, but an 8-byte load of the slot follows: that *can* bring the
        /// pointer back, so the slot stays a spilled pointer and the kernel
        /// rejects the partial store.
        fn branch_full_reload_prog() -> Vec<BpfInsn> {
            let mut prog = branch_no_reload_prog();
            prog.insert(6, load_at(1, -64, MemSize::DW));
            prog
        }

        fn cfg() -> RuntimeConfig {
            RuntimeConfig {
                privileged: false,
                ..RuntimeConfig::default()
            }
        }

        fn status(prog: &[BpfInsn]) -> RuntimeStatus {
            let cfg = cfg();
            run(prog, &cfg, &base(&cfg)).status
        }

        #[test]
        fn straight_line_partial_store_is_a_violation() {
            let prog = straight_line_prog();
            let out = status(&prog);
            assert!(
                matches!(out, RuntimeStatus::Violation(_)),
                "kernel REJECTs this shape, model must too: {out:?}"
            );
        }

        #[test]
        fn branch_reached_partial_store_without_reload_is_clean() {
            let prog = branch_no_reload_prog();
            assert!(
                matches!(status(&prog), RuntimeStatus::Clean),
                "kernel ACCEPTs this shape"
            );
        }

        #[test]
        fn narrow_read_does_not_keep_the_slot_a_spilled_pointer() {
            let prog = branch_narrow_read_prog();
            assert!(
                matches!(status(&prog), RuntimeStatus::Clean),
                "a 4-byte load cannot fill a pointer (kernel ACCEPTs)"
            );
        }

        #[test]
        fn full_reload_keeps_the_slot_a_spilled_pointer() {
            let prog = branch_full_reload_prog();
            assert!(
                matches!(status(&prog), RuntimeStatus::Violation(_)),
                "an 8-byte load fills the pointer (kernel REJECTs)"
            );
        }

        fn load_reg(dst: u8, base: u8, offset: i16, size: MemSize) -> BpfInsn {
            BpfInsn::LdMem {
                dst,
                base,
                offset,
                size,
                sign_extend: false,
            }
        }

        fn call_sub(offset: i32) -> BpfInsn {
            BpfInsn::CallSub { offset }
        }

        /// Spill the ctx pointer into fp-8, call a subprogram that never
        /// touches the slot, and reload the slot at the return pc
        /// (`call pc + 1`). The caller state instance resumes at that pc and
        /// its liveness includes the reload itself, so the slot stays a
        /// spilled pointer and reading through it is Clean. Judging the caller
        /// frame against the callee entry pc (pc 7, after the reload) would
        /// drop the provenance and turn the reload into a scalar (G3 false
        /// positive).
        fn call_reload_after_return_prog() -> Vec<BpfInsn> {
            vec![
                BpfInsn::MovReg { dst: 6, src: 1 }, // 0: r6 = ctx
                spill_ctx_at(-8),                   // 1: spill
                call_sub(4),                        // 2 -> 7
                load_reg(1, 10, -8, MemSize::DW),   // 3: reload at the return pc
                load_reg(0, 1, 0, MemSize::W),      // 4: dereference ctx
                exit(),                             // 5
                exit(),                             // 6 (unused)
                BpfInsn::MovImm { dst: 0, imm: 0 }, // 7: callee, slot untouched
                exit(),                             // 8
            ]
        }

        /// Same shape with the branch the campaign mutants have: the caller
        /// branches right after the call and the branch target is the 8-byte
        /// reload (`if r0 == 0 goto exit; r1 = *(u64 *)(r10-8); ...`).
        fn call_branch_reload_prog() -> Vec<BpfInsn> {
            vec![
                BpfInsn::MovReg { dst: 6, src: 1 }, // 0
                spill_ctx_at(-8),                   // 1
                call_sub(5),                        // 2 -> 8
                BpfInsn::JeqImm {
                    dst: 0,
                    imm: 0,
                    offset: 2,
                }, // 3 -> 6; r0 = 1 so the fall-through (pc 4) is taken
                load_reg(1, 10, -8, MemSize::DW),   // 4: reload at the branch target
                load_reg(0, 1, 0, MemSize::W),      // 5: dereference ctx
                exit(),                             // 6
                exit(),                             // 7 (unused)
                BpfInsn::MovImm { dst: 0, imm: 1 }, // 8: callee returns 1
                exit(),                             // 9
            ]
        }

        /// The selftest `calls.c` campaign mutant shape
        /// (`G3|pc=5|insn=[r4#] = u32 #`): the callee reads the packet
        /// `data`/`data_end` ctx fields, spills the packet pointer into the
        /// caller's fp-8 through the stack pointer the caller passed in r4,
        /// and the caller branches then reloads fp-8 and stores through it.
        fn campaign_calls_mutant_prog() -> Vec<BpfInsn> {
            vec![
                BpfInsn::MovReg { dst: 4, src: 10 }, // 0: r4 = fp
                BpfInsn::AddImm { dst: 4, imm: -8 }, // 1: r4 = fp-8
                call_sub(4),                         // 2 -> 7
                BpfInsn::JeqImm {
                    dst: 0,
                    imm: 0,
                    offset: 2,
                }, // 3 -> 6
                load_reg(4, 10, -8, MemSize::DW),    // 4: r4 = *(u64 *)(r10-8)
                BpfInsn::StMemImm {
                    imm: 0,
                    base: 4,
                    offset: 0,
                    size: MemSize::W,
                }, // 5: store through r4
                exit(),                              // 6
                // callee at 7
                load_reg(2, 1, 76, MemSize::W), // 7: r2 = data (packet ptr)
                load_reg(3, 1, 80, MemSize::W), // 8: r3 = data_end
                BpfInsn::MovReg { dst: 0, src: 2 }, // 9
                BpfInsn::AddImm { dst: 0, imm: 8 }, // 10
                BpfInsn::StMem {
                    src: 2,
                    base: 4,
                    offset: 0,
                    size: MemSize::DW,
                }, // 11: spill the packet pointer into the caller's fp-8
                BpfInsn::MovImm { dst: 5, imm: 0 }, // 12
                BpfInsn::Jgt {
                    dst: 0,
                    src: 3,
                    offset: 2,
                }, // 13 -> 16
                BpfInsn::MovImm { dst: 5, imm: 1 }, // 14
                BpfInsn::StMemImm {
                    imm: 0,
                    base: 2,
                    offset: 0,
                    size: MemSize::W,
                }, // 15: packet store
                BpfInsn::MovReg { dst: 0, src: 5 }, // 16
                exit(),                         // 17
            ]
        }

        /// Partial 4-byte store into the slot at the return pc, with no 8-byte
        /// reload at or after it. The caller state instance at `call pc + 1`
        /// is cleaned like a branch target: the slot is dead, loses its
        /// spilled-pointer metadata, and the partial store is accepted (the
        /// same rule the branch-reached shapes follow).
        fn call_partial_store_no_reload_prog() -> Vec<BpfInsn> {
            vec![
                BpfInsn::MovReg { dst: 6, src: 1 }, // 0
                spill_ctx_at(-8),                   // 1
                call_sub(4),                        // 2 -> 7
                partial_store_at(-8),               // 3: partial store at return pc
                BpfInsn::MovImm { dst: 0, imm: 0 }, // 4
                exit(),                             // 5
                exit(),                             // 6 (unused)
                BpfInsn::MovImm { dst: 0, imm: 0 }, // 7: callee
                exit(),                             // 8
            ]
        }

        /// Same, with an 8-byte reload after the partial store: the fill keeps
        /// the slot a spilled pointer across the call edge, so the partial
        /// store is still rejected (the partial-store rule is intact).
        fn call_partial_store_with_reload_prog() -> Vec<BpfInsn> {
            vec![
                BpfInsn::MovReg { dst: 6, src: 1 }, // 0
                spill_ctx_at(-8),                   // 1
                call_sub(5),                        // 2 -> 8
                partial_store_at(-8),               // 3: partial store
                load_reg(6, 10, -8, MemSize::DW),   // 4: 8-byte reload
                BpfInsn::MovImm { dst: 0, imm: 0 }, // 5
                exit(),                             // 6
                exit(),                             // 7 (unused)
                BpfInsn::MovImm { dst: 0, imm: 0 }, // 8: callee
                exit(),                             // 9
            ]
        }

        /// The return pc starts a fresh state instance, so a spill made there
        /// and the partial store that follows it (same instance) are still
        /// rejected: cleaning on the call edge never touches slots written
        /// after the return.
        fn spill_after_call_straight_line_partial_store_prog() -> Vec<BpfInsn> {
            vec![
                BpfInsn::MovReg { dst: 6, src: 1 }, // 0
                call_sub(4),                        // 1 -> 6
                spill_ctx_at(-8),                   // 2: spill at the return pc
                partial_store_at(-8),               // 3: same instance, no branch
                BpfInsn::MovImm { dst: 0, imm: 0 }, // 4
                exit(),                             // 5
                BpfInsn::MovImm { dst: 0, imm: 0 }, // 6: callee
                exit(),                             // 7
            ]
        }

        /// A subprogram's own spill/branch/reload uses the callee's own flow:
        /// the callee frame is cleaned with the callee's pcs, and a reload at
        /// the branch target keeps the spilled pointer (Clean, no G3).
        fn callee_own_spill_branch_reload_prog() -> Vec<BpfInsn> {
            vec![
                call_sub(1),                        // 0 -> 2
                exit(),                             // 1: main exit after the call returns
                BpfInsn::MovReg { dst: 6, src: 1 }, // 2: callee entry, r1 = ctx
                spill_ctx_at(-8),                   // 3: spill into callee fp-8
                BpfInsn::MovImm { dst: 0, imm: 1 }, // 4
                BpfInsn::JeqImm {
                    dst: 0,
                    imm: 0,
                    offset: 2,
                }, // 5 -> 8; r0 = 1 so fall through to 6
                load_reg(1, 10, -8, MemSize::DW),   // 6: reload at the branch target
                load_reg(0, 1, 0, MemSize::W),      // 7: dereference ctx
                exit(),                             // 8
                BpfInsn::MovImm { dst: 0, imm: 0 }, // 9 (unused branch target)
                exit(),                             // 10
            ]
        }

        /// A subprogram's own straight-line spill then partial store is still
        /// a violation (the callee frame follows the same liveness rule).
        fn callee_own_spill_straight_line_partial_store_prog() -> Vec<BpfInsn> {
            vec![
                call_sub(1),                        // 0 -> 2
                exit(),                             // 1
                BpfInsn::MovReg { dst: 6, src: 1 }, // 2
                spill_ctx_at(-8),                   // 3
                BpfInsn::MovImm { dst: 0, imm: 0 }, // 4
                partial_store_at(-8),               // 5
                exit(),                             // 6
            ]
        }

        /// The callee frame's liveness is applied with the callee's own flow:
        /// a branch target with no 8-byte fill clears the callee's own spill
        /// provenance, so the partial store is accepted.
        fn callee_own_spill_branch_partial_store_prog() -> Vec<BpfInsn> {
            vec![
                call_sub(1),                        // 0 -> 2
                exit(),                             // 1
                BpfInsn::MovReg { dst: 6, src: 1 }, // 2
                spill_ctx_at(-8),                   // 3
                BpfInsn::MovImm { dst: 0, imm: 1 }, // 4
                BpfInsn::JeqImm {
                    dst: 0,
                    imm: 0,
                    offset: 1,
                }, // 5 -> 7; r0 = 1 so fall through to 6
                BpfInsn::MovImm { dst: 0, imm: 0 }, // 6: new state instance, no fill
                partial_store_at(-8),               // 7
                exit(),                             // 8
            ]
        }

        #[test]
        fn call_edge_reload_after_return_keeps_the_spilled_pointer() {
            let prog = call_reload_after_return_prog();
            assert!(
                matches!(status(&prog), RuntimeStatus::Clean),
                "the caller reloads the slot it spilled before the call"
            );
        }

        #[test]
        fn call_edge_branch_reload_keeps_the_spilled_pointer() {
            let prog = call_branch_reload_prog();
            assert!(
                matches!(status(&prog), RuntimeStatus::Clean),
                "a reload at the branch target after the call keeps the pointer"
            );
        }

        #[test]
        fn campaign_calls_mutant_reload_is_not_a_scalar() {
            let prog = campaign_calls_mutant_prog();
            assert!(
                matches!(status(&prog), RuntimeStatus::Clean),
                "kernel ACCEPTs the calls.c mutant; the reload is a packet pointer"
            );
        }

        #[test]
        fn call_edge_partial_store_without_reload_is_clean() {
            let prog = call_partial_store_no_reload_prog();
            assert!(
                matches!(status(&prog), RuntimeStatus::Clean),
                "no 8-byte fill after the call edge: the slot is dead"
            );
        }

        #[test]
        fn call_edge_partial_store_with_reload_is_a_violation() {
            let prog = call_partial_store_with_reload_prog();
            assert!(
                matches!(status(&prog), RuntimeStatus::Violation(_)),
                "an 8-byte reload keeps the spilled pointer, so the partial store is rejected"
            );
        }

        #[test]
        fn spill_after_call_straight_line_partial_store_is_a_violation() {
            let prog = spill_after_call_straight_line_partial_store_prog();
            assert!(
                matches!(status(&prog), RuntimeStatus::Violation(_)),
                "same state instance: the partial store corrupts the spill"
            );
        }

        #[test]
        fn callee_own_spill_branch_reload_keeps_the_spilled_pointer() {
            let prog = callee_own_spill_branch_reload_prog();
            assert!(
                matches!(status(&prog), RuntimeStatus::Clean),
                "the callee reloads its own spill at a branch target"
            );
        }

        #[test]
        fn callee_own_spill_straight_line_partial_store_is_a_violation() {
            let prog = callee_own_spill_straight_line_partial_store_prog();
            assert!(
                matches!(status(&prog), RuntimeStatus::Violation(_)),
                "the callee frame follows the same straight-line rule"
            );
        }

        #[test]
        fn callee_own_spill_branch_partial_store_is_clean() {
            let prog = callee_own_spill_branch_partial_store_prog();
            assert!(
                matches!(status(&prog), RuntimeStatus::Clean),
                "the callee frame's liveness uses the callee's own flow"
            );
        }
    }

    fn run(prog: &[BpfInsn], cfg: &RuntimeConfig, input: &RuntimeInput) -> RuntimeOutcome {
        run_runtime(prog, cfg, input)
    }

    fn violation(out: &RuntimeOutcome) -> &Violation {
        out.violation()
            .unwrap_or_else(|| panic!("expected a violation, got {:?}", out.status))
    }

    fn unsupported_reason(out: &RuntimeOutcome) -> &str {
        match &out.status {
            RuntimeStatus::Unsupported { reason, .. } => reason,
            other => panic!("expected unsupported, got {other:?}"),
        }
    }

    // ── kfunc contracts ────────────────────────────────────────────────────

    #[test]
    fn kfunc_unknown_btf_id_is_unsupported_not_a_verdict() {
        let cfg = kfunc_cfg();
        let prog = vec![kfunc(12345), exit()];
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(
            unsupported_reason(&out).contains("no runtime contract"),
            "{:?}",
            out.status
        );
    }

    #[test]
    fn kfunc_object_arguments_must_be_btf_pointers() {
        let cfg = kfunc_cfg();
        // bpf_obj_drop(scalar)
        let prog = vec![BpfInsn::MovImm { dst: 1, imm: 1 }, kfunc(94599), exit()];
        let out = run(&prog, &cfg, &base(&cfg));
        assert_eq!(violation(&out).class, GapClass::G4);

        // bpf_obj_drop(NULL)
        let prog = vec![BpfInsn::MovImm { dst: 1, imm: 0 }, kfunc(94599), exit()];
        let out = run(&prog, &cfg, &base(&cfg));
        assert_eq!(violation(&out).class, GapClass::G4);

        // bpf_refcount_acquire(NULL)
        let prog = vec![BpfInsn::MovImm { dst: 1, imm: 0 }, kfunc(94881), exit()];
        let out = run(&prog, &cfg, &base(&cfg));
        assert_eq!(violation(&out).class, GapClass::G4);

        // a map value pointer is not a BTF object either
        let prog = vec![map_value(1, 0), kfunc(94599), exit()];
        let out = run(&prog, &cfg, &base(&cfg));
        assert_eq!(violation(&out).class, GapClass::G4);
    }

    #[test]
    fn kptr_xchg_destination_must_be_a_kptr_slot() {
        let cfg = kfunc_cfg();
        // scalar destination
        let prog = vec![
            BpfInsn::MovImm { dst: 1, imm: 7 },
            BpfInsn::MovImm { dst: 2, imm: 0 },
            kfunc(94041),
            exit(),
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        let v = violation(&out);
        assert_eq!(v.class, GapClass::G4);
        assert!(v.detail.contains("destination"), "{}", v.detail);

        // an unaligned map value slot
        let prog = vec![
            map_value(1, 4),
            BpfInsn::MovImm { dst: 2, imm: 0 },
            kfunc(94041),
            exit(),
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        let v = violation(&out);
        assert_eq!(v.class, GapClass::G4);
        assert!(
            v.detail.contains("destination") || v.detail.contains("aligned 8-byte"),
            "{}",
            v.detail
        );
    }

    #[test]
    fn kptr_xchg_empty_slot_returns_null_and_stores_nothing() {
        let cfg = kfunc_cfg();
        let prog = vec![
            map_value(1, 0),
            BpfInsn::MovImm { dst: 2, imm: 0 },
            kfunc(94041),
            exit(),
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(0));
    }

    /// `bpf_kptr_xchg(dst, NULL)` with a map kptr field seeded from a
    /// previous program run (decision bit 0) hands the program an owning
    /// reference; the full acquire/drop lifecycle then runs on it.
    fn seeded_object_prog() -> Vec<BpfInsn> {
        vec![
            map_value(6, 0),                    // pc 0: r6 = &map->kptr
            BpfInsn::MovReg { dst: 1, src: 6 }, // pc 1
            BpfInsn::MovImm { dst: 2, imm: 0 }, // pc 2
            kfunc(94041),                       // pc 3: r0 = old kptr (or NULL)
            BpfInsn::JeqImm {
                dst: 0,
                imm: 0,
                offset: 11,
            }, // pc 4: NULL -> exit(0) at pc 16
            BpfInsn::MovReg { dst: 7, src: 0 }, // pc 5: r7 = object
            BpfInsn::MovReg { dst: 1, src: 7 }, // pc 6
            kfunc(94881),                       // pc 7: acquire -> refs 2
            BpfInsn::MovReg { dst: 1, src: 7 }, // pc 8
            kfunc(94599),                       // pc 9: drop -> refs 1
            BpfInsn::MovReg { dst: 1, src: 7 }, // pc 10
            kfunc(94599),                       // pc 11: drop -> freed
            BpfInsn::MovReg { dst: 1, src: 7 }, // pc 12
            kfunc(94599),                       // pc 13: double drop -> G4
            BpfInsn::MovImm { dst: 0, imm: 0 }, // pc 14
            exit(),                             // pc 15
            exit(),                             // pc 16 (NULL path)
        ]
    }

    #[test]
    fn kptr_seeded_object_lifecycle_and_double_drop() {
        let cfg = kfunc_cfg();
        let normal = vec![
            map_value(6, 0),
            BpfInsn::MovReg { dst: 1, src: 6 },
            BpfInsn::MovImm { dst: 2, imm: 0 },
            kfunc(94041),
            BpfInsn::JeqImm {
                dst: 0,
                imm: 0,
                offset: 3,
            },
            BpfInsn::MovReg { dst: 7, src: 0 },
            BpfInsn::MovImm { dst: 0, imm: 0 },
            exit(),
            exit(),
        ];
        // without a seeded slot the exchange returns NULL and the guard exits
        let out = run(&normal, &cfg, &base(&cfg));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(0));

        // a seeded slot returns a live object: two drops are fine, the
        // third is a double drop
        let mut input = base(&cfg);
        input.decisions = vec![1];
        let out = run(&seeded_object_prog(), &cfg, &input);
        let v = violation(&out);
        assert_eq!(v.class, GapClass::G4);
        assert!(
            v.detail.contains("double drop")
                || v.detail.contains("after its last reference was released"),
            "{}",
            v.detail
        );
    }

    #[test]
    fn kptr_acquire_after_release_is_a_lifetime_violation() {
        let cfg = kfunc_cfg();
        let prog = vec![
            map_value(6, 0),
            BpfInsn::MovReg { dst: 1, src: 6 },
            BpfInsn::MovImm { dst: 2, imm: 0 },
            kfunc(94041),
            BpfInsn::JeqImm {
                dst: 0,
                imm: 0,
                offset: 6,
            },
            BpfInsn::MovReg { dst: 7, src: 0 },
            BpfInsn::MovReg { dst: 1, src: 7 },
            kfunc(94599), // refs 1 -> freed
            BpfInsn::MovReg { dst: 1, src: 7 },
            kfunc(94881), // acquire after release -> G4
            BpfInsn::MovImm { dst: 0, imm: 0 },
            exit(),
            exit(),
        ];
        let mut input = base(&cfg);
        input.decisions = vec![1];
        let out = run(&prog, &cfg, &input);
        let v = violation(&out);
        assert_eq!(v.class, GapClass::G4);
        assert!(
            v.detail.contains("after its last reference was released"),
            "{}",
            v.detail
        );
    }

    #[test]
    fn kptr_xchg_transfers_the_object_between_slots() {
        let cfg = kfunc_cfg();
        let prog = vec![
            map_value(6, 0),                    // pc 0: r6 = slot A
            BpfInsn::MovReg { dst: 1, src: 6 }, // pc 1
            BpfInsn::MovImm { dst: 2, imm: 0 }, // pc 2
            kfunc(94041),                       // pc 3: r0 = seeded A (or NULL)
            BpfInsn::JeqImm {
                dst: 0,
                imm: 0,
                offset: 12,
            }, // pc 4
            BpfInsn::MovReg { dst: 7, src: 0 }, // pc 5: r7 = object
            map_value(1, 8),                    // pc 6: r1 = slot B
            BpfInsn::MovReg { dst: 2, src: 7 }, // pc 7
            kfunc(94041),                       // pc 8: slot B <- object, r0 = NULL
            BpfInsn::JeqImm {
                dst: 0,
                imm: 0,
                offset: 1,
            }, // pc 9: r0 must be NULL
            exit(),                             // pc 10 (bad path)
            map_value(1, 8),                    // pc 11: r1 = slot B again
            BpfInsn::MovImm { dst: 2, imm: 0 }, // pc 12
            kfunc(94041),                       // pc 13: r0 = the object back
            BpfInsn::MovReg { dst: 1, src: 0 }, // pc 14
            kfunc(94599),                       // pc 15: drop the last ref
            BpfInsn::MovImm { dst: 0, imm: 0 }, // pc 16
            exit(),                             // pc 17
            exit(),                             // pc 18
        ];
        let mut input = base(&cfg);
        input.decisions = vec![1];
        let out = run(&prog, &cfg, &input);
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
    }

    #[test]
    fn kptr_object_survives_a_stack_spill() {
        let cfg = kfunc_cfg();
        let prog = vec![
            map_value(6, 0),
            BpfInsn::MovReg { dst: 1, src: 6 },
            BpfInsn::MovImm { dst: 2, imm: 0 },
            kfunc(94041),
            BpfInsn::JeqImm {
                dst: 0,
                imm: 0,
                offset: 5,
            },
            BpfInsn::StMem {
                src: 0,
                base: 10,
                offset: -8,
                size: MemSize::DW,
            },
            BpfInsn::LdMem {
                dst: 1,
                base: 10,
                offset: -8,
                size: MemSize::DW,
                sign_extend: false,
            },
            kfunc(94599),
            BpfInsn::MovImm { dst: 0, imm: 0 },
            exit(),
            exit(),
        ];
        let mut input = base(&cfg);
        input.decisions = vec![1];
        let out = run(&prog, &cfg, &input);
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
    }

    #[test]
    fn btf_object_pointer_cannot_be_used_as_a_map_or_dereferenced() {
        let cfg = kfunc_cfg();
        // r1 = object; map_lookup expects a map pointer -> G4
        let prog = vec![
            map_value(6, 0),
            BpfInsn::MovReg { dst: 1, src: 6 },
            BpfInsn::MovImm { dst: 2, imm: 0 },
            kfunc(94041),
            BpfInsn::JeqImm {
                dst: 0,
                imm: 0,
                offset: 4,
            },
            BpfInsn::MovReg { dst: 1, src: 0 },
            BpfInsn::MovReg { dst: 2, src: 10 },
            BpfInsn::AddImm { dst: 2, imm: -4 },
            call(1),
            exit(),
            exit(),
        ];
        let mut input = base(&cfg);
        input.decisions = vec![1];
        let out = run(&prog, &cfg, &input);
        assert_eq!(violation(&out).class, GapClass::G4);

        // dereferencing a BTF object pointer is an unmodeled surface
        let prog = vec![
            map_value(6, 0),
            BpfInsn::MovReg { dst: 1, src: 6 },
            BpfInsn::MovImm { dst: 2, imm: 0 },
            kfunc(94041),
            BpfInsn::JeqImm {
                dst: 0,
                imm: 0,
                offset: 2,
            },
            BpfInsn::LdMem {
                dst: 0,
                base: 0,
                offset: 0,
                size: MemSize::DW,
                sign_extend: false,
            },
            exit(),
            exit(),
        ];
        let out = run(&prog, &cfg, &input);
        assert!(
            unsupported_reason(&out).contains("BTF object pointer"),
            "{:?}",
            out.status
        );
    }

    // ── context packet pointer fields ──────────────────────────────────────

    fn skb_bounds_prog() -> Vec<BpfInsn> {
        // r2 = data; r2 += 8; if r2 > data_end goto exit; r0 = *(u8*)r2
        // (offset 76 = data, 80 = data_end)
        vec![
            BpfInsn::MovReg { dst: 6, src: 1 },
            BpfInsn::LdMem {
                dst: 2,
                base: 6,
                offset: 76,
                size: MemSize::W,
                sign_extend: false,
            },
            BpfInsn::LdMem {
                dst: 3,
                base: 6,
                offset: 80,
                size: MemSize::W,
                sign_extend: false,
            },
            BpfInsn::AddImm { dst: 2, imm: 8 },
            BpfInsn::Jge {
                dst: 2,
                src: 3,
                offset: 2,
            },
            BpfInsn::LdMem {
                dst: 0,
                base: 2,
                offset: 0,
                size: MemSize::B,
                sign_extend: false,
            },
            exit(),
            BpfInsn::MovImm { dst: 0, imm: 0 },
            exit(),
        ]
    }

    #[test]
    fn skb_packet_pointers_carry_packet_bounds_for_every_skb_type() {
        for prog_type in [
            ProgType::SocketFilter,
            ProgType::SchedCls,
            ProgType::SchedAct,
            ProgType::CgroupSkb,
        ] {
            let mut cfg = helper_cfg();
            cfg.prog_type = prog_type;
            let mut input = base(&cfg);
            input.packet = vec![0x11; 8];
            let out = run(&skb_bounds_prog(), &cfg, &input);
            assert!(
                matches!(out.status, RuntimeStatus::Clean),
                "{prog_type}: {:?}",
                out.status
            );
            // the bounds check prunes the byte load at offset 8
            assert_eq!(out.trace.retval, Some(0), "{prog_type}");
            assert!(out.trace.ctx_reads.contains(&(76, 4)), "{prog_type}");
            assert!(out.trace.ctx_reads.contains(&(80, 4)), "{prog_type}");

            // a wider packet reaches the same load; provenance is the ctx read
            let mut input = base(&cfg);
            input.packet = vec![0x2a; 9];
            let out = run(&skb_bounds_prog(), &cfg, &input);
            assert!(
                matches!(out.status, RuntimeStatus::Clean),
                "{prog_type}: {:?}",
                out.status
            );
            assert_eq!(out.trace.retval, Some(0x2a), "{prog_type}");
        }
    }

    #[test]
    fn packet_oob_read_reports_the_ctx_field_provenance() {
        let mut cfg = helper_cfg();
        cfg.prog_type = ProgType::SchedCls;
        // r2 = *(u32 *)(r1 + 76); r0 = *(u8 *)(r2 + 64)
        let prog = vec![
            BpfInsn::LdMem {
                dst: 2,
                base: 1,
                offset: 76,
                size: MemSize::W,
                sign_extend: false,
            },
            BpfInsn::LdMem {
                dst: 0,
                base: 2,
                offset: 64,
                size: MemSize::B,
                sign_extend: false,
            },
            exit(),
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        let v = violation(&out);
        assert_eq!(v.class, GapClass::G2);
        assert_eq!(v.region, "packet");
        assert_eq!(v.origin, Origin::Ctx { off: 76, size: 4 });
    }

    #[test]
    fn xdp_data_end_bounds_and_ctx_scalar_provenance() {
        let mut cfg = helper_cfg();
        cfg.prog_type = ProgType::Xdp;
        // r2 = xdp_md.data(0); r3 = xdp_md.data_end(4); if r2 >= r3 goto +2
        let prog = vec![
            BpfInsn::MovReg { dst: 6, src: 1 },
            BpfInsn::LdMem {
                dst: 2,
                base: 6,
                offset: 0,
                size: MemSize::W,
                sign_extend: false,
            },
            BpfInsn::LdMem {
                dst: 3,
                base: 6,
                offset: 4,
                size: MemSize::W,
                sign_extend: false,
            },
            BpfInsn::Jge {
                dst: 2,
                src: 3,
                offset: 2,
            },
            BpfInsn::LdMem {
                dst: 0,
                base: 2,
                offset: 0,
                size: MemSize::B,
                sign_extend: false,
            },
            exit(),
            BpfInsn::MovImm { dst: 0, imm: 0 },
            exit(),
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(matches!(out.status, RuntimeStatus::Clean));
        // an empty packet: data == data_end, the guard exits
        assert_eq!(out.trace.retval, Some(0));
    }

    #[test]
    fn data_meta_and_sk_stay_unmodeled_surfaces() {
        let mut cfg = helper_cfg();
        cfg.prog_type = ProgType::SchedCls;
        for (offset, size) in [(140, MemSize::W), (168, MemSize::DW)] {
            let prog = vec![
                BpfInsn::LdMem {
                    dst: 0,
                    base: 1,
                    offset,
                    size,
                    sign_extend: false,
                },
                exit(),
            ];
            let out = run(&prog, &cfg, &base(&cfg));
            assert!(
                matches!(out.status, RuntimeStatus::Unsupported { .. }),
                "offset {offset}: {:?}",
                out.status
            );
        }
        cfg.prog_type = ProgType::Xdp;
        let prog = vec![
            BpfInsn::LdMem {
                dst: 0,
                base: 1,
                offset: 8,
                size: MemSize::W,
                sign_extend: false,
            },
            exit(),
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(matches!(out.status, RuntimeStatus::Unsupported { .. }));
    }

    // ── dynptr state ───────────────────────────────────────────────────────

    fn dynptr_from_mem_stack_prog(read_dst_off: i32, read_len: i32, flags: i32) -> Vec<BpfInsn> {
        // from_mem(r10 - 32 /*8-byte stack buffer*/, 8, flags, r10 - 16)
        // read(r10 + read_dst_off, read_len, r10 - 16, 0, 0)
        vec![
            BpfInsn::MovReg { dst: 1, src: 10 },
            BpfInsn::AddImm { dst: 1, imm: -32 },
            BpfInsn::MovImm { dst: 2, imm: 8 },
            BpfInsn::MovImm { dst: 3, imm: flags },
            BpfInsn::MovReg { dst: 4, src: 10 },
            BpfInsn::AddImm { dst: 4, imm: -16 },
            call(197),
            BpfInsn::MovReg { dst: 6, src: 0 }, // pc 7: save from_mem result
            BpfInsn::MovReg { dst: 1, src: 10 },
            BpfInsn::AddImm {
                dst: 1,
                imm: read_dst_off,
            },
            BpfInsn::MovImm {
                dst: 2,
                imm: read_len,
            },
            BpfInsn::MovReg { dst: 3, src: 10 },
            BpfInsn::AddImm { dst: 3, imm: -16 },
            BpfInsn::MovImm { dst: 4, imm: 0 },
            BpfInsn::MovImm { dst: 5, imm: 0 },
            call(201),
            exit(),
        ]
    }

    #[test]
    fn dynptr_from_mem_over_a_stack_buffer_roundtrips() {
        let cfg = helper_cfg();
        let prog = dynptr_from_mem_stack_prog(-48, 8, 0);
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(0));
    }

    #[test]
    fn dynptr_from_mem_accepts_8_but_not_16_aligned_slot() {
        let cfg = helper_cfg();
        // from_mem(r10 - 64 stack buffer, 8, 0, r10 - 40 /*8-byte aligned,
        // not 16-byte aligned*/); read(r10 - 56, 8, r10 - 40, 0, 0)
        let prog = vec![
            BpfInsn::MovReg { dst: 1, src: 10 },
            BpfInsn::AddImm { dst: 1, imm: -64 },
            BpfInsn::MovImm { dst: 2, imm: 8 },
            BpfInsn::MovImm { dst: 3, imm: 0 },
            BpfInsn::MovReg { dst: 4, src: 10 },
            BpfInsn::AddImm { dst: 4, imm: -40 },
            call(197),
            BpfInsn::MovReg { dst: 6, src: 0 },
            BpfInsn::MovReg { dst: 1, src: 10 },
            BpfInsn::AddImm { dst: 1, imm: -56 },
            BpfInsn::MovImm { dst: 2, imm: 8 },
            BpfInsn::MovReg { dst: 3, src: 10 },
            BpfInsn::AddImm { dst: 3, imm: -40 },
            BpfInsn::MovImm { dst: 4, imm: 0 },
            BpfInsn::MovImm { dst: 5, imm: 0 },
            call(201),
            exit(),
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(0));

        // a slot that is not 8-byte aligned (fp-36) still violates the
        // helper contract
        let prog = vec![
            BpfInsn::MovReg { dst: 1, src: 10 },
            BpfInsn::AddImm { dst: 1, imm: -64 },
            BpfInsn::MovImm { dst: 2, imm: 8 },
            BpfInsn::MovImm { dst: 3, imm: 0 },
            BpfInsn::MovReg { dst: 4, src: 10 },
            BpfInsn::AddImm { dst: 4, imm: -36 },
            call(197),
            exit(),
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        let v = violation(&out);
        assert_eq!(v.class, GapClass::G4);
        assert!(v.detail.contains("8-byte-aligned"), "{}", v.detail);
    }

    #[test]
    fn failed_dynptr_from_mem_leaves_an_empty_dynptr() {
        let cfg = helper_cfg();
        // flags != 0 -> -EINVAL; the slot still holds a (null) dynptr, so the
        // following read returns -EINVAL instead of a contract violation
        let prog = dynptr_from_mem_stack_prog(-48, 8, 1);
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(EINVAL));

        // too-large size -> -E2BIG from the helper, empty dynptr afterwards
        let prog = dynptr_from_mem_stack_prog(-48, 8, 0);
        let mut prog = prog;
        prog[2] = BpfInsn::MovImm {
            dst: 2,
            imm: DYNPTR_MAX_SIZE as i32 + 1,
        };
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(EINVAL)); // the read on the empty dynptr
    }

    #[test]
    fn dynptr_read_bounds_return_e2big() {
        let cfg = helper_cfg();
        let prog = dynptr_from_mem_stack_prog(-48, 16, 0);
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(E2BIG));

        // a request straddling the end is -E2BIG as well
        let prog = dynptr_from_mem_stack_prog(-48, 6, 0);
        let mut prog = prog;
        prog[13] = BpfInsn::MovImm { dst: 4, imm: 4 };
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(matches!(out.status, RuntimeStatus::Clean));
        assert_eq!(out.trace.retval, Some(E2BIG));
    }

    // ── zero-length helper memory accesses (#225) ─────────────────────────

    /// `dynptr_from_mem(map value fd1, 8, 0, r10-16)` followed by the
    /// zero-length-sensitive `bpf_dynptr_read` (`ARG_MEM_SIZE_OR_ZERO`,
    /// so `len = 0` is kernel-accepted).
    fn dynptr_read_at_prog(dst_off: i32, len: i32) -> Vec<BpfInsn> {
        vec![
            map_value(1, 0),
            BpfInsn::MovImm { dst: 2, imm: 8 },
            BpfInsn::MovImm { dst: 3, imm: 0 },
            BpfInsn::MovReg { dst: 4, src: 10 },
            BpfInsn::AddImm { dst: 4, imm: -16 },
            call(197),
            BpfInsn::MovReg { dst: 1, src: 10 },
            BpfInsn::AddImm {
                dst: 1,
                imm: dst_off,
            },
            BpfInsn::MovImm { dst: 2, imm: len },
            BpfInsn::MovReg { dst: 3, src: 10 },
            BpfInsn::AddImm { dst: 3, imm: -16 },
            BpfInsn::MovImm { dst: 4, imm: 0 },
            BpfInsn::MovImm { dst: 5, imm: 0 },
            call(201),
            exit(),
        ]
    }

    /// The same shape for `bpf_dynptr_write`: the *source* buffer is the
    /// stack pointer under test.
    fn dynptr_write_from_prog(src_off: i32, len: i32) -> Vec<BpfInsn> {
        vec![
            map_value(1, 0),
            BpfInsn::MovImm { dst: 2, imm: 8 },
            BpfInsn::MovImm { dst: 3, imm: 0 },
            BpfInsn::MovReg { dst: 4, src: 10 },
            BpfInsn::AddImm { dst: 4, imm: -16 },
            call(197),
            BpfInsn::MovReg { dst: 1, src: 10 },
            BpfInsn::AddImm { dst: 1, imm: -16 },
            BpfInsn::MovImm { dst: 2, imm: 0 },
            BpfInsn::MovReg { dst: 3, src: 10 },
            BpfInsn::AddImm {
                dst: 3,
                imm: src_off,
            },
            BpfInsn::MovImm { dst: 4, imm: len },
            BpfInsn::MovImm { dst: 5, imm: 0 },
            call(202),
            exit(),
        ]
    }

    /// The issue #225 reproducer: `bpf_dynptr_read(dst = r10 - stack_limit,
    /// len = 0)`. `b + len - 1` underflowed at `b == 0` and panicked on
    /// the slot index. The kernel accepts the call and touches no byte.
    #[test]
    fn zero_length_dynptr_read_at_the_frame_bottom_is_clean() {
        let cfg = helper_cfg();
        let prog = dynptr_read_at_prog(-(cfg.stack_limit as i32), 0);
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(0));
    }

    /// A zero-length `bpf_dynptr_write` whose source is the frame bottom is
    /// equally clean.
    #[test]
    fn zero_length_dynptr_write_from_the_frame_bottom_is_clean() {
        let cfg = helper_cfg();
        let prog = dynptr_write_from_prog(-(cfg.stack_limit as i32), 0);
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(0));
    }

    /// A zero-length access still has to name a byte inside the frame: the
    /// kernel's `check_stack_slot_within_bounds` rejects `off >= 0` before
    /// it ever looks at the size, so `r10 + 0` is a violation even with
    /// `len = 0`.
    #[test]
    fn zero_length_stack_access_still_needs_an_in_frame_pointer() {
        let cfg = helper_cfg();
        let prog = dynptr_read_at_prog(0, 0);
        let out = run(&prog, &cfg, &base(&cfg));
        let v = violation(&out);
        assert_eq!(v.class, GapClass::G1);
        assert!(v.detail.contains("outside the stack frame"), "{}", v.detail);

        let prog = dynptr_write_from_prog(0, 0);
        let out = run(&prog, &cfg, &base(&cfg));
        let v = violation(&out);
        assert_eq!(v.class, GapClass::G2);
        assert!(v.detail.contains("outside the stack frame"), "{}", v.detail);
    }

    /// A zero-length helper write at a non-8-byte-aligned offset must not
    /// clear the spill provenance of the slot it points into: the partial
    /// store afterwards is still rejected (kernel REJECT, G3).
    #[test]
    fn zero_length_write_keeps_spilled_pointer_provenance() {
        let cfg = helper_cfg();
        let prog = vec![
            BpfInsn::MovReg { dst: 6, src: 1 }, // 0: r6 = ctx
            BpfInsn::StMem {
                src: 6,
                base: 10,
                offset: -64,
                size: MemSize::DW,
            }, // 1: spill ctx into r10-64
            map_value(1, 0),                    // 2
            BpfInsn::MovImm { dst: 2, imm: 8 },
            BpfInsn::MovImm { dst: 3, imm: 0 },
            BpfInsn::MovReg { dst: 4, src: 10 },
            BpfInsn::AddImm { dst: 4, imm: -16 },
            call(197), // 7: dynptr over the map value
            BpfInsn::MovReg { dst: 1, src: 10 },
            BpfInsn::AddImm { dst: 1, imm: -60 }, // 9: dst inside the r10-64 slot
            BpfInsn::MovImm { dst: 2, imm: 0 },   // 10: len = 0
            BpfInsn::MovReg { dst: 3, src: 10 },
            BpfInsn::AddImm { dst: 3, imm: -16 },
            BpfInsn::MovImm { dst: 4, imm: 0 },
            BpfInsn::MovImm { dst: 5, imm: 0 },
            call(201), // 15: zero-length dynptr_read
            BpfInsn::StMem {
                src: 0,
                base: 10,
                offset: -64,
                size: MemSize::W,
            }, // 16: partial store over the spilled pointer
            BpfInsn::LdMem {
                dst: 7,
                base: 10,
                offset: -64,
                size: MemSize::DW,
                sign_extend: false,
            }, // 17: 8-byte reload keeps the slot live across the calls
            exit(),    // 18
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        let v = violation(&out);
        assert_eq!(v.class, GapClass::G3);
        assert!(
            v.detail
                .contains("partial store corrupts a spilled pointer slot"),
            "{}",
            v.detail
        );
    }

    /// A zero-length helper write must not destroy a dynptr whose 16-byte
    /// slot merely straddles the write offset: the following 8-byte read
    /// still succeeds.
    #[test]
    fn zero_length_write_does_not_invalidate_a_straddling_dynptr() {
        let cfg = helper_cfg();
        let prog = vec![
            map_value(1, 0),
            BpfInsn::MovImm { dst: 2, imm: 8 },
            BpfInsn::MovImm { dst: 3, imm: 0 },
            BpfInsn::MovReg { dst: 4, src: 10 },
            BpfInsn::AddImm { dst: 4, imm: -16 },
            call(197), // 5: dynptr in the 16-byte slot r10-16..r10
            BpfInsn::MovReg { dst: 1, src: 10 },
            BpfInsn::AddImm { dst: 1, imm: -8 }, // 7: r10-8 is inside that slot
            BpfInsn::MovImm { dst: 2, imm: 0 },  // 8: len = 0
            BpfInsn::MovReg { dst: 3, src: 10 },
            BpfInsn::AddImm { dst: 3, imm: -16 },
            BpfInsn::MovImm { dst: 4, imm: 0 },
            BpfInsn::MovImm { dst: 5, imm: 0 },
            call(201), // 13: zero-length read
            BpfInsn::MovReg { dst: 1, src: 10 },
            BpfInsn::AddImm { dst: 1, imm: -32 }, // 15: a real 8-byte read
            BpfInsn::MovImm { dst: 2, imm: 8 },
            BpfInsn::MovReg { dst: 3, src: 10 },
            BpfInsn::AddImm { dst: 3, imm: -16 },
            BpfInsn::MovImm { dst: 4, imm: 0 },
            BpfInsn::MovImm { dst: 5, imm: 0 },
            call(201), // 21
            exit(),    // 22
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(0));
    }

    // ── constant NULL with a zero-length size argument (#233) ─────────────

    /// `bpf_dynptr_from_mem(NULL, 0, 0, r10-16)`: the kernel's
    /// `check_helper_mem_access` default branch accepts the constant NULL
    /// pointer because the paired size argument is `ARG_MEM_SIZE_OR_ZERO`
    /// and holds 0. `bpf_dynptr_init` records data = NULL, so the dynptr
    /// stays empty: a later read returns -EINVAL (`__bpf_dynptr_read`:
    /// `!src->data`), never a helper-contract violation.
    #[test]
    fn dynptr_from_mem_null_with_zero_size_is_clean() {
        let cfg = helper_cfg();
        let prog = vec![
            BpfInsn::MovImm { dst: 1, imm: 0 }, // data = NULL
            BpfInsn::MovImm { dst: 2, imm: 0 }, // size = 0
            BpfInsn::MovImm { dst: 3, imm: 0 }, // flags = 0
            BpfInsn::MovReg { dst: 4, src: 10 },
            BpfInsn::AddImm { dst: 4, imm: -16 },
            call(197),
            exit(),
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(0));

        // the empty dynptr the call left behind reads as -EINVAL
        let prog = vec![
            BpfInsn::MovImm { dst: 1, imm: 0 },
            BpfInsn::MovImm { dst: 2, imm: 0 },
            BpfInsn::MovImm { dst: 3, imm: 0 },
            BpfInsn::MovReg { dst: 4, src: 10 },
            BpfInsn::AddImm { dst: 4, imm: -16 },
            call(197),
            BpfInsn::MovReg { dst: 1, src: 10 },
            BpfInsn::AddImm { dst: 1, imm: -32 },
            BpfInsn::MovImm { dst: 2, imm: 8 },
            BpfInsn::MovReg { dst: 3, src: 10 },
            BpfInsn::AddImm { dst: 3, imm: -16 },
            BpfInsn::MovImm { dst: 4, imm: 0 },
            BpfInsn::MovImm { dst: 5, imm: 0 },
            call(201),
            exit(),
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(EINVAL));
    }

    /// A NULL memory argument with a non-zero size stays a helper-contract
    /// violation: the kernel only exempts the zero-length access.
    #[test]
    fn null_memory_argument_with_nonzero_size_still_rejects() {
        let cfg = helper_cfg();
        let prog = vec![
            BpfInsn::MovImm { dst: 1, imm: 0 },
            BpfInsn::MovImm { dst: 2, imm: 8 },
            BpfInsn::MovImm { dst: 3, imm: 0 },
            BpfInsn::MovReg { dst: 4, src: 10 },
            BpfInsn::AddImm { dst: 4, imm: -16 },
            call(197),
            exit(),
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        let v = violation(&out);
        assert_eq!(v.class, GapClass::G4);
        assert!(
            v.detail
                .contains("helper 197 argument r1 has the wrong runtime type"),
            "{}",
            v.detail
        );

        // the same for a zero-length dynptr_read whose len is not 0
        let prog = vec![
            map_value(1, 0),
            BpfInsn::MovImm { dst: 2, imm: 8 },
            BpfInsn::MovImm { dst: 3, imm: 0 },
            BpfInsn::MovReg { dst: 4, src: 10 },
            BpfInsn::AddImm { dst: 4, imm: -16 },
            call(197),
            BpfInsn::MovImm { dst: 1, imm: 0 }, // dst = NULL
            BpfInsn::MovImm { dst: 2, imm: 8 }, // len = 8
            BpfInsn::MovReg { dst: 3, src: 10 },
            BpfInsn::AddImm { dst: 3, imm: -16 },
            BpfInsn::MovImm { dst: 4, imm: 0 },
            BpfInsn::MovImm { dst: 5, imm: 0 },
            call(201),
            exit(),
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        let v = violation(&out);
        assert_eq!(v.class, GapClass::G4);
        assert!(
            v.detail
                .contains("helper 201 argument r1 has the wrong runtime type"),
            "{}",
            v.detail
        );
    }

    /// `bpf_dynptr_read(NULL, 0, dynptr, 0, 0)`: a zero-length read with a
    /// NULL destination is accepted like the kernel (`memmove(NULL, .., 0)`
    /// touches no byte).
    #[test]
    fn zero_length_dynptr_read_with_null_dst_is_clean() {
        let cfg = helper_cfg();
        let prog = vec![
            map_value(1, 0),
            BpfInsn::MovImm { dst: 2, imm: 8 },
            BpfInsn::MovImm { dst: 3, imm: 0 },
            BpfInsn::MovReg { dst: 4, src: 10 },
            BpfInsn::AddImm { dst: 4, imm: -16 },
            call(197),
            BpfInsn::MovImm { dst: 1, imm: 0 }, // dst = NULL
            BpfInsn::MovImm { dst: 2, imm: 0 }, // len = 0
            BpfInsn::MovReg { dst: 3, src: 10 },
            BpfInsn::AddImm { dst: 3, imm: -16 },
            BpfInsn::MovImm { dst: 4, imm: 0 },
            BpfInsn::MovImm { dst: 5, imm: 0 },
            call(201),
            exit(),
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(0));
    }

    /// `bpf_dynptr_write(dynptr, 0, NULL, 0, 0)`: the zero-length source
    /// buffer may be the constant NULL pointer as well.
    #[test]
    fn zero_length_dynptr_write_with_null_src_is_clean() {
        let cfg = helper_cfg();
        let prog = vec![
            map_value(1, 0),
            BpfInsn::MovImm { dst: 2, imm: 8 },
            BpfInsn::MovImm { dst: 3, imm: 0 },
            BpfInsn::MovReg { dst: 4, src: 10 },
            BpfInsn::AddImm { dst: 4, imm: -16 },
            call(197),
            BpfInsn::MovReg { dst: 1, src: 10 },
            BpfInsn::AddImm { dst: 1, imm: -16 }, // the dynptr slot
            BpfInsn::MovImm { dst: 2, imm: 0 },   // offset = 0
            BpfInsn::MovImm { dst: 3, imm: 0 },   // src = NULL
            BpfInsn::MovImm { dst: 4, imm: 0 },   // len = 0
            BpfInsn::MovImm { dst: 5, imm: 0 },
            call(202),
            exit(),
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(0));

        // a non-zero length still rejects the NULL source buffer
        let mut prog = prog;
        prog[10] = BpfInsn::MovImm { dst: 4, imm: 8 };
        let out = run(&prog, &cfg, &base(&cfg));
        let v = violation(&out);
        assert_eq!(v.class, GapClass::G4);
        assert!(
            v.detail
                .contains("helper 202 argument r3 has the wrong runtime type"),
            "{}",
            v.detail
        );
    }

    /// The nonzero paths keep their old behaviour: a helper write over a
    /// dynptr slot ends that dynptr's life, and a helper write over a
    /// spilled-pointer slot drops its provenance.
    #[test]
    fn nonzero_write_still_invalidates_dynptr_and_clears_provenance() {
        let cfg = helper_cfg();
        // 8-byte write over the dynptr slot r10-16..r10 (dst = r10 - 8
        // covers the upper half) -> the dynptr dies, so the next read no
        // longer sees an initialized dynptr (G4, matching a verifier reject).
        let prog = vec![
            map_value(1, 0),
            BpfInsn::MovImm { dst: 2, imm: 8 },
            BpfInsn::MovImm { dst: 3, imm: 0 },
            BpfInsn::MovReg { dst: 4, src: 10 },
            BpfInsn::AddImm { dst: 4, imm: -16 },
            call(197), // 5
            BpfInsn::MovReg { dst: 1, src: 10 },
            BpfInsn::AddImm { dst: 1, imm: -8 }, // 7: dst = r10 - 8
            BpfInsn::MovImm { dst: 2, imm: 8 },  // 8: len = 8
            BpfInsn::MovReg { dst: 3, src: 10 },
            BpfInsn::AddImm { dst: 3, imm: -16 },
            BpfInsn::MovImm { dst: 4, imm: 0 },
            BpfInsn::MovImm { dst: 5, imm: 0 },
            call(201), // 13: nonzero read over the dynptr slot
            BpfInsn::MovReg { dst: 1, src: 10 },
            BpfInsn::AddImm { dst: 1, imm: -32 },
            BpfInsn::MovImm { dst: 2, imm: 8 },
            BpfInsn::MovReg { dst: 3, src: 10 },
            BpfInsn::AddImm { dst: 3, imm: -16 },
            BpfInsn::MovImm { dst: 4, imm: 0 },
            BpfInsn::MovImm { dst: 5, imm: 0 },
            call(201), // 21: the destroyed dynptr is not usable
            exit(),
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        let v = violation(&out);
        assert_eq!(v.class, GapClass::G4);
        assert_eq!(v.pc, 21);

        // An 8-byte helper write over the spilled-pointer slot r10-64
        // clears its provenance, so the partial store afterwards is accepted.
        let prog = vec![
            BpfInsn::MovReg { dst: 6, src: 1 }, // 0: r6 = ctx
            BpfInsn::StMem {
                src: 6,
                base: 10,
                offset: -64,
                size: MemSize::DW,
            }, // 1: spill ctx into r10-64
            map_value(1, 0),                    // 2
            BpfInsn::MovImm { dst: 2, imm: 8 },
            BpfInsn::MovImm { dst: 3, imm: 0 },
            BpfInsn::MovReg { dst: 4, src: 10 },
            BpfInsn::AddImm { dst: 4, imm: -16 },
            call(197), // 7
            BpfInsn::MovReg { dst: 1, src: 10 },
            BpfInsn::AddImm { dst: 1, imm: -64 }, // 9: dst = r10 - 64
            BpfInsn::MovImm { dst: 2, imm: 8 },   // 10: len = 8
            BpfInsn::MovReg { dst: 3, src: 10 },
            BpfInsn::AddImm { dst: 3, imm: -16 },
            BpfInsn::MovImm { dst: 4, imm: 0 },
            BpfInsn::MovImm { dst: 5, imm: 0 },
            call(201), // 15: writes 8 bytes over the spilled pointer
            BpfInsn::StMem {
                src: 0,
                base: 10,
                offset: -64,
                size: MemSize::W,
            }, // 16: partial store
            BpfInsn::LdMem {
                dst: 7,
                base: 10,
                offset: -64,
                size: MemSize::DW,
                sign_extend: false,
            }, // 17
            exit(),    // 18
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
    }

    fn dynptr_data_slice_prog() -> Vec<BpfInsn> {
        // from_mem(map value fd1, 8, 0, r10 - 16); data(r10 - 16, 0, 4)
        // then overwrite the dynptr slot and access the slice
        vec![
            map_value(1, 0),
            BpfInsn::MovImm { dst: 2, imm: 8 },
            BpfInsn::MovImm { dst: 3, imm: 0 },
            BpfInsn::MovReg { dst: 4, src: 10 },
            BpfInsn::AddImm { dst: 4, imm: -16 },
            call(197),
            BpfInsn::MovReg { dst: 1, src: 10 },
            BpfInsn::AddImm { dst: 1, imm: -16 },
            BpfInsn::MovImm { dst: 2, imm: 0 },
            BpfInsn::MovImm { dst: 3, imm: 4 },
            call(203), // pc 11: r0 = slice
            BpfInsn::MovReg { dst: 7, src: 0 },
            BpfInsn::StMemImm {
                imm: 0,
                base: 10,
                offset: -16,
                size: MemSize::DW,
            }, // pc 13: kill the dynptr slot
            BpfInsn::LdMem {
                dst: 0,
                base: 7,
                offset: 0,
                size: MemSize::DW,
                sign_extend: false,
            },
            exit(),
        ]
    }

    #[test]
    fn dynptr_slice_dies_with_its_dynptr() {
        let cfg = helper_cfg();
        let out = run(&dynptr_data_slice_prog(), &cfg, &base(&cfg));
        let v = violation(&out);
        assert_eq!(v.class, GapClass::G4);
        assert!(v.detail.contains("no longer live"), "{}", v.detail);
    }

    #[test]
    fn dynptr_data_out_of_range_returns_null_and_in_range_returns_a_slice() {
        let cfg = helper_cfg();
        // from_mem(map value, 8, 0, r10 - 16); data(ptr, 0, len)
        fn prog(len: i32) -> Vec<BpfInsn> {
            vec![
                map_value(1, 0),                      // pc 0
                BpfInsn::MovImm { dst: 2, imm: 8 },   // pc 1
                BpfInsn::MovImm { dst: 3, imm: 0 },   // pc 2
                BpfInsn::MovReg { dst: 4, src: 10 },  // pc 3
                BpfInsn::AddImm { dst: 4, imm: -16 }, // pc 4
                call(197),                            // pc 5
                BpfInsn::MovReg { dst: 1, src: 10 },  // pc 6
                BpfInsn::AddImm { dst: 1, imm: -16 }, // pc 7
                BpfInsn::MovImm { dst: 2, imm: 0 },   // pc 8
                BpfInsn::MovImm { dst: 3, imm: len }, // pc 9
                call(203),                            // pc 10
                BpfInsn::MovImm { dst: 0, imm: 0 },   // pc 11
                exit(),                               // pc 12
            ]
        }
        // len beyond the dynptr -> NULL, the program still exits cleanly
        let out = run(&prog(16), &cfg, &base(&cfg));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(0));

        // in-range -> a usable map slice
        let prog = prog(4);
        let prog = [
            prog[..11].to_vec(),
            vec![
                BpfInsn::LdMem {
                    dst: 0,
                    base: 0,
                    offset: 0,
                    size: MemSize::W,
                    sign_extend: false,
                },
                exit(),
            ],
        ]
        .concat();
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert!(out.trace.map_accesses.contains(&(1, 0, 0, 4)));
    }

    #[test]
    fn dynptr_write_flags_are_rejected() {
        let cfg = helper_cfg();
        // from_mem; write(dynptr, 0, r10 - 32, 8, flags=1)
        let prog = vec![
            BpfInsn::MovReg { dst: 1, src: 10 },
            BpfInsn::AddImm { dst: 1, imm: -32 },
            BpfInsn::MovImm { dst: 2, imm: 8 },
            BpfInsn::MovImm { dst: 3, imm: 0 },
            BpfInsn::MovReg { dst: 4, src: 10 },
            BpfInsn::AddImm { dst: 4, imm: -16 },
            call(197),
            BpfInsn::MovReg { dst: 1, src: 10 },
            BpfInsn::AddImm { dst: 1, imm: -16 },
            BpfInsn::MovImm { dst: 2, imm: 0 },
            BpfInsn::MovReg { dst: 3, src: 10 },
            BpfInsn::AddImm { dst: 3, imm: -32 },
            BpfInsn::MovImm { dst: 4, imm: 8 },
            BpfInsn::MovImm { dst: 5, imm: 1 },
            call(202),
            exit(),
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(EINVAL));
    }

    #[test]
    fn dynptr_uninitialized_slot_is_a_contract_violation() {
        let cfg = helper_cfg();
        // read(dst, 8, r10 - 16, 0, 0) with no from_mem
        let prog = vec![
            BpfInsn::MovReg { dst: 1, src: 10 },
            BpfInsn::AddImm { dst: 1, imm: -48 },
            BpfInsn::MovImm { dst: 2, imm: 8 },
            BpfInsn::MovReg { dst: 3, src: 10 },
            BpfInsn::AddImm { dst: 3, imm: -16 },
            BpfInsn::MovImm { dst: 4, imm: 0 },
            BpfInsn::MovImm { dst: 5, imm: 0 },
            call(201),
            exit(),
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        let v = violation(&out);
        assert_eq!(v.class, GapClass::G4);
        assert!(
            v.detail.contains("wrong runtime type")
                || v.detail.contains("not an initialized dynptr"),
            "{}",
            v.detail
        );
    }

    // ── ringbuf state ──────────────────────────────────────────────────────

    fn ringbuf_reserve(flags: i32, size: i32) -> Vec<BpfInsn> {
        vec![
            BpfInsn::LdMapFd {
                dst: 1,
                fd: 2,
                key_size: 4,
                value_size: 8,
                map_type: 1,
            },
            BpfInsn::MovImm { dst: 2, imm: size },
            BpfInsn::MovImm { dst: 3, imm: flags },
            call(131),
        ]
    }

    #[test]
    fn ringbuf_reserve_with_flags_fails_with_null() {
        let cfg = helper_cfg();
        let mut prog = ringbuf_reserve(1, 8);
        prog.push(exit());
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(0));
    }

    #[test]
    fn ringbuf_zero_length_reservation_is_valid_but_not_accessible() {
        let cfg = helper_cfg();
        let mut prog = ringbuf_reserve(0, 0);
        prog.extend([
            BpfInsn::MovReg { dst: 6, src: 0 },
            BpfInsn::JeqImm {
                dst: 6,
                imm: 0,
                offset: 2,
            },
            BpfInsn::LdMem {
                dst: 0,
                base: 6,
                offset: 0,
                size: MemSize::B,
                sign_extend: false,
            },
            exit(),
            BpfInsn::MovImm { dst: 0, imm: 0 },
            exit(),
        ]);
        let out = run(&prog, &cfg, &base(&cfg));
        let v = violation(&out);
        assert_eq!(v.class, GapClass::G2);
        assert!(v.region.starts_with("ringbuf"), "{}", v.region);
    }

    #[test]
    fn ringbuf_double_release_is_a_lifetime_violation() {
        let cfg = helper_cfg();
        let mut prog = ringbuf_reserve(0, 8);
        prog.extend([
            BpfInsn::MovReg { dst: 6, src: 0 },
            BpfInsn::JeqImm {
                dst: 6,
                imm: 0,
                offset: 5,
            },
            BpfInsn::MovReg { dst: 1, src: 6 },
            BpfInsn::MovImm { dst: 2, imm: 0 },
            call(132),
            BpfInsn::MovReg { dst: 1, src: 6 },
            BpfInsn::MovImm { dst: 2, imm: 0 },
            call(132),
            exit(),
        ]);
        let out = run(&prog, &cfg, &base(&cfg));
        let v = violation(&out);
        assert_eq!(v.class, GapClass::G4);
        assert!(v.detail.contains("double release"), "{}", v.detail);
    }

    #[test]
    fn ringbuf_release_of_a_non_reservation_is_a_contract_violation() {
        let cfg = helper_cfg();
        let prog = vec![
            map_value(1, 0),
            BpfInsn::MovImm { dst: 2, imm: 0 },
            call(132),
            exit(),
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        let v = violation(&out);
        assert_eq!(v.class, GapClass::G4);
        assert!(
            v.detail.contains("wrong runtime type")
                || v.detail.contains("expects a ringbuf reservation"),
            "{}",
            v.detail
        );
    }

    #[test]
    fn ringbuf_reserve_submit_roundtrip_is_clean() {
        let cfg = helper_cfg();
        let mut prog = ringbuf_reserve(0, 8);
        prog.extend([
            BpfInsn::MovReg { dst: 6, src: 0 },
            BpfInsn::JeqImm {
                dst: 6,
                imm: 0,
                offset: 4,
            },
            BpfInsn::StMemImm {
                imm: 1,
                base: 6,
                offset: 0,
                size: MemSize::DW,
            },
            BpfInsn::MovReg { dst: 1, src: 6 },
            BpfInsn::MovImm { dst: 2, imm: 0 },
            call(132),
            BpfInsn::MovImm { dst: 0, imm: 0 },
            exit(),
        ]);
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
    }

    fn ringbuf_cfg(max_entries: u32) -> RuntimeConfig {
        let mut cfg = helper_cfg();
        cfg.maps.insert(
            2,
            MapInfo {
                map_type: MapType::Ringbuf,
                key_size: 0,
                value_size: 0,
                max_entries,
            },
        );
        cfg
    }

    /// #227: the ring's capacity comes from the map metadata (`max_entries`
    /// is the ring size in bytes). A 2048-byte reservation occupies
    /// `round_up(2048 + 8, 8) = 2056` bytes, so a second one does not fit a
    /// 4096-byte ring and returns NULL like the kernel.
    #[test]
    fn ringbuf_full_ring_returns_null() {
        let cfg = ringbuf_cfg(4096);
        let mut prog = ringbuf_reserve(0, 2048);
        prog.extend([
            BpfInsn::JeqImm {
                dst: 0,
                imm: 0,
                offset: 6,
            },
            BpfInsn::LdMapFd {
                dst: 1,
                fd: 2,
                key_size: 0,
                value_size: 0,
                map_type: 1,
            },
            BpfInsn::MovImm { dst: 2, imm: 2048 },
            BpfInsn::MovImm { dst: 3, imm: 0 },
            call(131),
            BpfInsn::MovImm { dst: 0, imm: 0 },
            exit(),
            BpfInsn::MovImm { dst: 0, imm: 1 },
            exit(),
        ]);
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(0));
    }

    /// #227: submit/discard reclaims the reservation, so the same ring bytes
    /// can be reserved again.
    #[test]
    fn ringbuf_release_reclaims_the_reserved_bytes() {
        let cfg = ringbuf_cfg(4096);
        let mut prog = ringbuf_reserve(0, 2048);
        prog.extend([
            BpfInsn::JeqImm {
                dst: 0,
                imm: 0,
                offset: 11,
            },
            BpfInsn::MovReg { dst: 6, src: 0 },
            BpfInsn::MovReg { dst: 1, src: 6 },
            BpfInsn::MovImm { dst: 2, imm: 0 },
            call(132),
            BpfInsn::LdMapFd {
                dst: 1,
                fd: 2,
                key_size: 0,
                value_size: 0,
                map_type: 1,
            },
            BpfInsn::MovImm { dst: 2, imm: 2048 },
            BpfInsn::MovImm { dst: 3, imm: 0 },
            call(131),
            BpfInsn::JeqImm {
                dst: 0,
                imm: 0,
                offset: 2,
            },
            BpfInsn::MovImm { dst: 0, imm: 0 },
            exit(),
            BpfInsn::MovImm { dst: 0, imm: 1 },
            exit(),
        ]);
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(0));
    }

    /// #227: a reserve-in-a-loop reproducer stays bounded — the ring fills
    /// after three 1024-byte reservations and every further reserve returns
    /// NULL instead of allocating another buffer.
    #[test]
    fn ringbuf_reserve_loop_fills_the_ring_and_stops() {
        let cfg = ringbuf_cfg(4096);
        let prog = vec![
            BpfInsn::MovImm { dst: 6, imm: 0 },
            BpfInsn::LdMapFd {
                dst: 1,
                fd: 2,
                key_size: 0,
                value_size: 0,
                map_type: 1,
            },
            BpfInsn::MovImm { dst: 2, imm: 1024 },
            BpfInsn::MovImm { dst: 3, imm: 0 },
            call(131),
            BpfInsn::JeqImm {
                dst: 0,
                imm: 0,
                offset: 2,
            },
            BpfInsn::AddImm { dst: 6, imm: 1 },
            BpfInsn::Jmp { offset: -7 },
            BpfInsn::MovReg { dst: 0, src: 6 },
            exit(),
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(3));
    }

    /// #227: the issue's reproducer (a counter loop reserving 1 MiB with a
    /// 4096-byte ring) retains nothing: every reservation returns NULL, so a
    /// later 4080-byte reservation still fits the empty ring.
    #[test]
    fn ringbuf_oversized_reserve_loop_retains_nothing() {
        let cfg = ringbuf_cfg(4096);
        let prog = vec![
            BpfInsn::MovImm { dst: 6, imm: 0 },
            BpfInsn::LdMapFd {
                dst: 1,
                fd: 2,
                key_size: 0,
                value_size: 0,
                map_type: 1,
            },
            BpfInsn::MovImm {
                dst: 2,
                imm: 1 << 20,
            },
            BpfInsn::MovImm { dst: 3, imm: 0 },
            call(131),
            BpfInsn::AddImm { dst: 6, imm: 1 },
            BpfInsn::JltImm {
                dst: 6,
                imm: 64,
                offset: -6,
            },
            BpfInsn::LdMapFd {
                dst: 1,
                fd: 2,
                key_size: 0,
                value_size: 0,
                map_type: 1,
            },
            BpfInsn::MovImm { dst: 2, imm: 4080 },
            BpfInsn::MovImm { dst: 3, imm: 0 },
            call(131),
            BpfInsn::JeqImm {
                dst: 0,
                imm: 0,
                offset: 2,
            },
            BpfInsn::MovImm { dst: 0, imm: 64 },
            exit(),
            BpfInsn::MovImm { dst: 0, imm: 1 },
            exit(),
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(64));
    }

    // ── released-dynptr slices and callee frames ───────────────────────────

    #[test]
    fn callee_local_dynptr_slices_die_with_the_frame() {
        let cfg = helper_cfg();
        // main: r1 = map value; call sub; r7 = r0 (slice); r0 = *r7 -> G4
        // sub at pc 6: from_mem(r1, 8, 0, r10 - 16); data(r10 - 16, 0, 4); exit
        let prog = vec![
            map_value(1, 0),
            BpfInsn::CallSub { offset: 4 },     // pc 1 -> pc 6
            BpfInsn::MovReg { dst: 7, src: 0 }, // pc 2
            BpfInsn::LdMem {
                dst: 0,
                base: 7,
                offset: 0,
                size: MemSize::W,
                sign_extend: false,
            }, // pc 3
            exit(),                             // pc 4
            exit(),                             // pc 5 (unused)
            // subprogram
            BpfInsn::MovImm { dst: 2, imm: 8 },   // pc 6
            BpfInsn::MovImm { dst: 3, imm: 0 },   // pc 7
            BpfInsn::MovReg { dst: 4, src: 10 },  // pc 8
            BpfInsn::AddImm { dst: 4, imm: -16 }, // pc 9
            call(197),                            // pc 10
            BpfInsn::MovReg { dst: 1, src: 10 },  // pc 11
            BpfInsn::AddImm { dst: 1, imm: -16 }, // pc 12
            BpfInsn::MovImm { dst: 2, imm: 0 },   // pc 13
            BpfInsn::MovImm { dst: 3, imm: 4 },   // pc 14
            call(203),                            // pc 15
            exit(),                               // pc 16
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        let v = violation(&out);
        assert_eq!(v.class, GapClass::G4);
        assert!(v.detail.contains("no longer live"), "{}", v.detail);
    }

    /// Issue #224: a callee creates a dynptr whose backing range is in its own
    /// (callee) stack frame but whose slot lives in the caller frame. When the
    /// callee returns, the dynptr must die with the target frame; a later
    /// `bpf_dynptr_read` in the caller must not index the popped frame.
    #[test]
    fn callee_dynptr_targeting_its_own_frame_does_not_survive_return() {
        let cfg = helper_cfg();
        // main: allocate slot r10-16, r6 = slot; call sub;
        //       then read(r10 - 64, 8, r6, 0, 0)
        // sub:  r6 = r1 (caller slot); from_mem(r10 - 32, 8, 0, r6); exit
        let prog = vec![
            BpfInsn::MovReg { dst: 1, src: 10 },  // pc 0
            BpfInsn::AddImm { dst: 1, imm: -16 }, // pc 1
            BpfInsn::MovImm { dst: 2, imm: 0 },   // pc 2
            BpfInsn::StMem {
                src: 2,
                base: 10,
                offset: -16,
                size: MemSize::DW,
            }, // pc 3
            BpfInsn::StMem {
                src: 2,
                base: 10,
                offset: -8,
                size: MemSize::DW,
            }, // pc 4
            BpfInsn::MovReg { dst: 6, src: 1 },   // pc 5: r6 = r10 - 16
            BpfInsn::MovReg { dst: 1, src: 6 },   // pc 6
            BpfInsn::CallSub { offset: 10 },      // pc 7 -> pc 18
            BpfInsn::MovReg { dst: 1, src: 10 },  // pc 8
            BpfInsn::AddImm { dst: 1, imm: -64 }, // pc 9
            BpfInsn::MovImm { dst: 2, imm: 8 },   // pc 10
            BpfInsn::MovReg { dst: 3, src: 6 },   // pc 11
            BpfInsn::MovImm { dst: 4, imm: 0 },   // pc 12
            BpfInsn::MovImm { dst: 5, imm: 0 },   // pc 13
            call(201),                            // pc 14
            BpfInsn::MovImm { dst: 0, imm: 0 },   // pc 15
            exit(),                               // pc 16
            BpfInsn::MovReg { dst: 0, src: 0 },   // pc 17 (nop)
            // subprogram
            BpfInsn::MovReg { dst: 6, src: 1 }, // pc 18: r6 = caller slot
            BpfInsn::MovReg { dst: 1, src: 10 }, // pc 19
            BpfInsn::AddImm { dst: 1, imm: -32 }, // pc 20: callee stack data
            BpfInsn::MovImm { dst: 2, imm: 8 }, // pc 21
            BpfInsn::MovImm { dst: 3, imm: 0 }, // pc 22
            BpfInsn::MovReg { dst: 4, src: 6 }, // pc 23: caller slot
            call(197),                          // pc 24
            BpfInsn::MovImm { dst: 0, imm: 0 }, // pc 25
            exit(),                             // pc 26
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        // The dynptr died with the callee frame, so the read is a helper
        // contract violation rather than a panic.
        let v = violation(&out);
        assert_eq!(v.class, GapClass::G4);
        assert_eq!(v.pc, 14);
    }

    /// Issue #224: the same shape through `bpf_dynptr_write` (202) is also a
    /// contract violation, not an index into the popped frame.
    #[test]
    fn callee_dynptr_targeting_its_own_frame_cannot_be_written_after_return() {
        let cfg = helper_cfg();
        // sub: from_mem(r10 - 32, 8, 0, caller slot); exit
        // main: write(r6 /* caller slot */, 0, r10 - 64, 8, 0)
        let prog = vec![
            BpfInsn::MovReg { dst: 1, src: 10 },  // pc 0
            BpfInsn::AddImm { dst: 1, imm: -16 }, // pc 1
            BpfInsn::MovImm { dst: 2, imm: 0 },   // pc 2
            BpfInsn::StMem {
                src: 2,
                base: 10,
                offset: -16,
                size: MemSize::DW,
            }, // pc 3
            BpfInsn::StMem {
                src: 2,
                base: 10,
                offset: -8,
                size: MemSize::DW,
            }, // pc 4
            BpfInsn::MovReg { dst: 6, src: 1 },   // pc 5
            BpfInsn::MovReg { dst: 1, src: 6 },   // pc 6
            BpfInsn::CallSub { offset: 10 },      // pc 7 -> pc 18
            BpfInsn::MovReg { dst: 1, src: 6 },   // pc 8: dynptr slot
            BpfInsn::MovImm { dst: 2, imm: 0 },   // pc 9
            BpfInsn::MovReg { dst: 3, src: 10 },  // pc 10
            BpfInsn::AddImm { dst: 3, imm: -64 }, // pc 11
            BpfInsn::MovImm { dst: 4, imm: 8 },   // pc 12
            BpfInsn::MovImm { dst: 5, imm: 0 },   // pc 13
            call(202),                            // pc 14
            BpfInsn::MovImm { dst: 0, imm: 0 },   // pc 15
            exit(),                               // pc 16
            BpfInsn::MovReg { dst: 0, src: 0 },   // pc 17 (nop)
            // subprogram
            BpfInsn::MovReg { dst: 6, src: 1 },   // pc 18
            BpfInsn::MovReg { dst: 1, src: 10 },  // pc 19
            BpfInsn::AddImm { dst: 1, imm: -32 }, // pc 20
            BpfInsn::MovImm { dst: 2, imm: 8 },   // pc 21
            BpfInsn::MovImm { dst: 3, imm: 0 },   // pc 22
            BpfInsn::MovReg { dst: 4, src: 6 },   // pc 23
            call(197),                            // pc 24
            BpfInsn::MovImm { dst: 0, imm: 0 },   // pc 25
            exit(),                               // pc 26
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        let v = violation(&out);
        assert_eq!(v.class, GapClass::G4);
        assert_eq!(v.pc, 14);
    }

    /// Issue #224: a callee spills a pointer to its own stack frame into a
    /// caller stack slot. After the return the caller holds a stack pointer to
    /// an inactive frame; `bpf_dynptr_from_mem` must report the dead target
    /// instead of accepting or indexing it.
    #[test]
    fn dynptr_from_mem_with_a_pointer_to_a_dead_frame_is_unsupported() {
        let cfg = helper_cfg();
        // main: call sub(r10 - 32); r1 = *(u64 *)(r10 - 32) /* dead frame ptr */;
        //       from_mem(r1, 8, 0, r10 - 16); exit
        // sub:  *(u64 *)(r1) = r10; r0 = 0; exit
        let prog = vec![
            BpfInsn::MovReg { dst: 1, src: 10 },  // pc 0
            BpfInsn::AddImm { dst: 1, imm: -32 }, // pc 1
            BpfInsn::CallSub { offset: 8 },       // pc 2 -> pc 11
            BpfInsn::LdMem {
                dst: 1,
                base: 10,
                offset: -32,
                size: MemSize::DW,
                sign_extend: false,
            }, // pc 3: load the callee-frame pointer
            BpfInsn::MovImm { dst: 2, imm: 8 },   // pc 4
            BpfInsn::MovImm { dst: 3, imm: 0 },   // pc 5
            BpfInsn::MovReg { dst: 4, src: 10 },  // pc 6
            BpfInsn::AddImm { dst: 4, imm: -16 }, // pc 7
            call(197),                            // pc 8
            BpfInsn::MovImm { dst: 0, imm: 0 },   // pc 9
            exit(),                               // pc 10
            // subprogram
            BpfInsn::StMem {
                src: 10,
                base: 1,
                offset: 0,
                size: MemSize::DW,
            }, // pc 11: spill r10 (frame 1) into the caller's stack
            BpfInsn::MovImm { dst: 0, imm: 0 }, // pc 12
            exit(),                             // pc 13
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(
            unsupported_reason(&out).contains("inactive stack frame"),
            "{:?}",
            out.status
        );
    }

    /// Issue #224 (legitimate case): a callee-local dynptr over the callee's
    /// own stack frame still round-trips while that frame is active.
    #[test]
    fn callee_local_dynptr_over_its_own_frame_roundtrips() {
        let cfg = helper_cfg();
        let prog = vec![
            BpfInsn::MovImm { dst: 0, imm: 0 }, // pc 0
            BpfInsn::CallSub { offset: 1 },     // pc 1 -> pc 3
            exit(),                             // pc 2
            // subprogram
            BpfInsn::MovReg { dst: 1, src: 10 },  // pc 3
            BpfInsn::AddImm { dst: 1, imm: -32 }, // pc 4
            BpfInsn::MovImm { dst: 2, imm: 8 },   // pc 5
            BpfInsn::MovImm { dst: 3, imm: 0 },   // pc 6
            BpfInsn::MovReg { dst: 4, src: 10 },  // pc 7
            BpfInsn::AddImm { dst: 4, imm: -16 }, // pc 8
            call(197),                            // pc 9
            BpfInsn::MovReg { dst: 1, src: 10 },  // pc 10
            BpfInsn::AddImm { dst: 1, imm: -48 }, // pc 11
            BpfInsn::MovImm { dst: 2, imm: 8 },   // pc 12
            BpfInsn::MovReg { dst: 3, src: 10 },  // pc 13
            BpfInsn::AddImm { dst: 3, imm: -16 }, // pc 14
            BpfInsn::MovImm { dst: 4, imm: 0 },   // pc 15
            BpfInsn::MovImm { dst: 5, imm: 0 },   // pc 16
            call(201),                            // pc 17
            BpfInsn::MovImm { dst: 0, imm: 0 },   // pc 18
            exit(),                               // pc 19
        ];
        let out = run(&prog, &cfg, &base(&cfg));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(0));
    }

    /// Issue #205: a bounded loop whose header calls `bpf_map_lookup_elem`
    /// (helper 1) with an in-range ARRAY key and loops back while R0 == 0.
    ///
    /// Triage of `G5|pc=6|insn=call #` (w2 mut-2026122520-33837) against the
    /// bpf-next `6eb627effe3d` guest showed the kernel accepts this shape
    /// because the back edge is dead code, not because it prunes the loop
    /// header: `can_elide_value_nullness()` (kernel/bpf/verifier.c:13659) is
    /// true for ARRAY maps, and with the key proven below `max_entries`
    /// (`get_max_map_key()`) `check_helper_call()` clears PTR_MAYBE_NULL from
    /// R0, so `if r0 == 0 goto pc-2` is never taken. The kernel log prints
    /// only one trip (`R1=map_ptr` at pc 6, no back-edge state) and the loop
    /// body is verified once. With the same loop and an out-of-range or
    /// non-constant key the kernel *does* re-verify the header with the
    /// helper-clobbered R1..R5 and rejects it with `R1 !read_ok` (verified on
    /// the guest for keys 1 and `bpf_ktime_get_ns()`).
    mod loop_backedge_helper_args {
        use super::*;
        use crate::runtime::input::{SearchConfig, search_runtime};

        /// `ldimm64 r1, map_fd(1); r2 = r10 - 8; r3 = KEY; *(u64 *)(r10 - 8) = r3;
        /// 6: call 1; 7: if r0 == 0 goto pc-2; r4 = *(u64 *)r0; r0 = 1; exit`
        /// (pc numbering includes the transparent ldimm64 second slot).
        fn lookup_loop(key: i32) -> Vec<BpfInsn> {
            vec![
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
                BpfInsn::MovImm { dst: 3, imm: key },
                BpfInsn::StMem {
                    src: 3,
                    base: 10,
                    offset: -8,
                    size: MemSize::DW,
                },
                call(1),
                BpfInsn::JeqImm {
                    dst: 0,
                    imm: 0,
                    offset: -2,
                },
                BpfInsn::LdMem {
                    dst: 4,
                    base: 0,
                    offset: 0,
                    size: MemSize::DW,
                    sign_extend: false,
                },
                BpfInsn::MovImm { dst: 0, imm: 1 },
                exit(),
            ]
        }

        fn cfg(privileged: bool) -> RuntimeConfig {
            let mut maps = HashMap::new();
            maps.insert(1, MapInfo::array_default());
            RuntimeConfig {
                maps,
                privileged,
                ..RuntimeConfig::default()
            }
        }

        #[test]
        fn in_range_array_lookup_loop_backedge_is_clean() {
            for privileged in [false, true] {
                let cfg = cfg(privileged);
                // The campaign input: decision bit 0 set (the old miss path),
                // keyed at (pc 6, ordinal 0) with the stored U64_MAX value.
                let mut input = base(&cfg);
                input.decisions = vec![1];
                input.set_decision(6, 0, u64::MAX);
                let out = run(&lookup_loop(0), &cfg, &input);
                assert!(
                    matches!(out.status, RuntimeStatus::Clean),
                    "kernel ACCEPTs this shape (privileged={privileged}): {:?}",
                    out.status
                );
                assert_eq!(out.trace.retval, Some(1));
                // The back edge is dead: the call runs once, never with the
                // helper-clobbered R1..R5.
                assert_eq!(out.trace.helper_calls, vec![(6, 1)]);

                let result = search_runtime(&lookup_loop(0), &cfg, &SearchConfig::default());
                assert!(
                    matches!(result.outcome.status, RuntimeStatus::Clean),
                    "input search must not report the dead back edge: {:?}",
                    result.outcome.status
                );
            }
        }

        #[test]
        fn out_of_range_key_loop_backedge_still_reports_g5() {
            // key 1 >= max_entries(1): the lookup really returns NULL, the
            // back edge is feasible, and the second `call 1` reads R1 after
            // the first call clobbered it. Kernel: REJECT `R1 !read_ok`.
            let cfg = cfg(false);
            let out = run(&lookup_loop(1), &cfg, &base(&cfg));
            let v = violation(&out);
            assert_eq!(v.class, GapClass::G5);
            assert_eq!(v.pc, 6);
            assert!(
                v.detail.contains("uninitialized register r1"),
                "{}",
                v.detail
            );
        }

        #[test]
        fn second_iteration_uninitialized_register_still_reports_g5() {
            // r1 = 0; 1: if r1 != 0 goto 4; r1 = 1; goto 1;
            // 4: r0 = r6 (never initialized on the second trip); exit.
            // Kernel: REJECT `R6 !read_ok` at insn 4.
            let prog = vec![
                BpfInsn::MovImm { dst: 1, imm: 0 },
                BpfInsn::JneImm {
                    dst: 1,
                    imm: 0,
                    offset: 2,
                },
                BpfInsn::MovImm { dst: 1, imm: 1 },
                BpfInsn::Jmp { offset: -3 },
                BpfInsn::MovReg { dst: 0, src: 6 },
                exit(),
            ];
            let cfg = RuntimeConfig::default();
            let out = run(&prog, &cfg, &base(&cfg));
            let v = violation(&out);
            assert_eq!(v.class, GapClass::G5);
            assert_eq!(v.pc, 4);
            assert!(
                v.detail.contains("uninitialized register r6"),
                "{}",
                v.detail
            );
        }
    }

    /// Issue #226: `ensure_cell` allocates `2 * value_size` bytes per distinct
    /// `(fd, index)` cell, and `value_size` comes from the external maps
    /// sidecar. The runtime caps the per-map value size and budgets the cell
    /// count and bytes per execution, so a large `value_size` lookup loop
    /// stays bounded and an oversized map reports `Unsupported`.
    mod map_cell_budget {
        use super::*;

        fn map_cfg(value_size: u32, max_entries: u32) -> RuntimeConfig {
            let mut maps = HashMap::new();
            maps.insert(
                1,
                MapInfo {
                    map_type: MapType::Array,
                    key_size: 4,
                    value_size,
                    max_entries,
                },
            );
            RuntimeConfig {
                maps,
                ..RuntimeConfig::default()
            }
        }

        /// `r6 = 0; loop: r1 = map_fd(1); r2 = r10 - 8; *(u64 *)(r10 - 8) = r6;
        /// call 1; r6 += 1; if r6 < iters goto loop; r0 = 0; exit`
        /// (the map fd occupies two instruction slots, as the decoder emits).
        /// Every iteration looks up a distinct in-range key, so each one
        /// materializes a fresh cell.
        fn lookup_loop(value_size: u32, iters: i32) -> Vec<BpfInsn> {
            vec![
                BpfInsn::MovImm { dst: 6, imm: 0 },
                BpfInsn::LdMapFd {
                    dst: 1,
                    fd: 1,
                    key_size: 4,
                    value_size,
                    map_type: 0,
                },
                BpfInsn::LdImm64Second { imm_hi: 0 },
                BpfInsn::MovReg { dst: 2, src: 10 },
                BpfInsn::AddImm { dst: 2, imm: -8 },
                BpfInsn::StMem {
                    src: 6,
                    base: 10,
                    offset: -8,
                    size: MemSize::DW,
                },
                call(1),
                BpfInsn::AddImm { dst: 6, imm: 1 },
                BpfInsn::JltImm {
                    dst: 6,
                    imm: iters,
                    offset: -8,
                },
                BpfInsn::MovImm { dst: 0, imm: 0 },
                exit(),
            ]
        }

        #[test]
        fn oversized_value_size_map_reports_unsupported() {
            // A kernel-legal ARRAY map may carry a huge `value_size`
            // (up to KMALLOC_MAX_SIZE); the sidecar is external input, so
            // touching such a map must not allocate a cell.
            let vsize = MAX_MAP_VALUE_BYTES as u32 + 1;
            let cfg = map_cfg(vsize, 1000);
            let prog = lookup_loop(vsize, 1);
            let out = run(&prog, &cfg, &base(&cfg));
            let reason = unsupported_reason(&out);
            assert!(reason.contains("value_size"), "{reason}");
            assert!(reason.contains("runtime cap"), "{reason}");
        }

        #[test]
        fn oversized_value_size_lookup_loop_stays_bounded() {
            // The issue reproducer: a 1 MiB value_size with a loop that would
            // otherwise materialize one cell per iteration (~200 GiB at
            // max_pc_visits = 100000). The first lookup reports Unsupported,
            // so the execution stops before a second cell exists.
            let vsize = 1024 * 1024;
            let cfg = map_cfg(vsize, 1000);
            let prog = lookup_loop(vsize, 100_000);
            let out = run(&prog, &cfg, &base(&cfg));
            assert!(
                matches!(out.status, RuntimeStatus::Unsupported { .. }),
                "{:?}",
                out.status
            );
            assert!(unsupported_reason(&out).contains("runtime cap"));
            assert_eq!(out.trace.helper_calls.len(), 1);
        }

        #[test]
        fn large_but_legal_value_size_loop_hits_the_cell_byte_budget() {
            // `value_size` at the cap: one cell costs 2 * 64 KiB, so the
            // per-execution byte budget admits `MAX_EXEC_MAP_BYTES / 128 KiB`
            // cells. A loop over more distinct keys than that stops there.
            let vsize = MAX_MAP_VALUE_BYTES as u32;
            let cfg = map_cfg(vsize, 100_000);
            let prog = lookup_loop(vsize, 5000);
            let out = run(&prog, &cfg, &base(&cfg));
            let reason = unsupported_reason(&out);
            assert!(reason.contains("byte budget"), "{reason}");
            let allowed = MAX_EXEC_MAP_BYTES / (2 * MAX_MAP_VALUE_BYTES);
            assert!(
                out.trace.helper_calls.len() <= allowed + 1,
                "lookups: {}",
                out.trace.helper_calls.len()
            );
        }

        #[test]
        fn cell_count_budget_bounds_a_loop_over_many_distinct_keys() {
            // Small values: the byte budget is loose, so the cell-count
            // budget is what stops a loop over many distinct keys.
            let cfg = map_cfg(8, 100_000);
            let prog = lookup_loop(8, MAX_EXEC_MAP_CELLS as i32 + 8);
            let out = run(&prog, &cfg, &base(&cfg));
            let reason = unsupported_reason(&out);
            assert!(reason.contains("map cell budget exceeded"), "{reason}");
            assert!(
                out.trace.helper_calls.len() <= MAX_EXEC_MAP_CELLS + 1,
                "lookups: {}",
                out.trace.helper_calls.len()
            );
        }
    }

    /// Issue #228: a nested subprogram that leaves a stack pointer in R0 is
    /// accepted by the kernel — `prepare_func_exit` copies R0 to the caller and
    /// `hide_returned_stack_ptrs` marks it not-init ("the caller cannot read
    /// the stack pointer in R%d"). The selftest `fp_in_r0` is `__success`, so
    /// the runtime must not report a G3 gap for it.
    mod fp_in_r0 {
        use super::*;

        /// The `fp_in_r0` shape: `r1 = 0; call sub (+2); r0 = 0; exit;
        /// sub: r0 = r10; exit`.
        fn fp_in_r0() -> Vec<BpfInsn> {
            vec![
                BpfInsn::MovImm { dst: 1, imm: 0 }, // pc 0
                BpfInsn::CallSub { offset: 2 },     // pc 1 -> pc 4
                BpfInsn::MovImm { dst: 0, imm: 0 }, // pc 2: overwrite R0
                exit(),                             // pc 3
                // subprogram
                BpfInsn::MovReg { dst: 0, src: 10 }, // pc 4: leave R10 in R0
                exit(),                              // pc 5
            ]
        }

        #[test]
        fn returned_stack_pointer_overwritten_by_the_caller_is_clean() {
            let cfg = RuntimeConfig::default();
            let out = run(&fp_in_r0(), &cfg, &base(&cfg));
            assert!(
                matches!(out.status, RuntimeStatus::Clean),
                "kernel ACCEPTs fp_in_r0: {:?}",
                out.status
            );
        }

        #[test]
        fn caller_reading_the_returned_stack_pointer_is_g5() {
            // The `fp_in_r0_bad` shape: the caller reads R0 after the call.
            // Kernel: REJECT "the caller cannot read the stack pointer in R0"
            // / "R0 !read_ok".
            let prog = vec![
                BpfInsn::MovImm { dst: 1, imm: 0 }, // pc 0
                BpfInsn::CallSub { offset: 3 },     // pc 1 -> pc 5
                BpfInsn::MovReg { dst: 0, src: 0 }, // pc 2: read the hidden R0
                BpfInsn::MovImm { dst: 0, imm: 0 }, // pc 3
                exit(),                             // pc 4
                // subprogram
                BpfInsn::MovReg { dst: 0, src: 10 }, // pc 5: leave R10 in R0
                exit(),                              // pc 6
            ];
            let cfg = RuntimeConfig::default();
            let out = run(&prog, &cfg, &base(&cfg));
            let v = violation(&out);
            assert_eq!(v.class, GapClass::G5);
            assert_eq!(v.pc, 2);
            assert!(v.detail.contains("r0"), "{}", v.detail);
        }
    }
}
