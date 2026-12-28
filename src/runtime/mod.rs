// ── Runtime safety axis: verifier vs. actual execution GAP finder ───────────
//!
//! The verifier's static proof is only useful if actual execution obeys the
//! invariants the verifier claims. This module is an execution oracle that
//! tracks pointer provenance and definedness byte-for-byte and reports the
//! first invariant violation it observes. Combined with input generation
//! ([`input`]) and the kernel verifier column (the `gap_find` binary), a
//! kernel-ACCEPT program with a runtime violation is a verifier↔execution
//! soundness GAP.
//!
//! Unlike [`crate::concrete`], this axis is deliberately not a witness for
//! the abstract model: it never approximates (no zero-filled uninitialized
//! bytes, no scalar substitution for pointers) and it runs with
//! attacker-controlled context, packet, map payloads and helper results.

pub mod claim;
pub mod exec;
pub mod input;
pub mod reduce;
pub mod report;
pub(crate) mod solve;
pub mod validate;

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::env::MapInfo;
use crate::prog_type::ProgType;

/// Runtime safety invariants (the promised verifier guarantees).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Invariant {
    /// I1: every memory access lies inside a live region with provenance.
    MemoryBounds,
    /// I2: every read comes from a defined write on the executed path.
    Definedness,
    /// I3: pointers and scalars stay separated (no pointer leak/forgery).
    TypeSeparation,
    /// I4: helper/kfunc runtime contracts hold (null, bounds, lifetime).
    HelperContract,
}

impl Invariant {
    pub fn name(self) -> &'static str {
        match self {
            Invariant::MemoryBounds => "I1-memory-bounds",
            Invariant::Definedness => "I2-definedness",
            Invariant::TypeSeparation => "I3-type-separation",
            Invariant::HelperContract => "I4-helper-contract",
        }
    }
}

/// GAP classes (plan §1). Ordering is not severity; use [`GapClass::severity_rank`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GapClass {
    /// G1: out-of-bounds write.
    G1,
    /// G2: out-of-bounds read.
    G2,
    /// G3: pointer/scalar type confusion or pointer leak.
    G3,
    /// G4: helper/kfunc contract violation at runtime.
    G4,
    /// G5: read of an uninitialized register/stack byte.
    G5,
    /// G6: verifier pruning/loop/speculation-specific gap (annotation class).
    G6,
    /// G7: 32/64-bit truncation or range/tnum precision off-by-boundary.
    G7,
}

impl GapClass {
    pub fn code(self) -> &'static str {
        match self {
            GapClass::G1 => "G1",
            GapClass::G2 => "G2",
            GapClass::G3 => "G3",
            GapClass::G4 => "G4",
            GapClass::G5 => "G5",
            GapClass::G6 => "G6",
            GapClass::G7 => "G7",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            GapClass::G1 => "oob-write",
            GapClass::G2 => "oob-read",
            GapClass::G3 => "type-confusion",
            GapClass::G4 => "helper-contract",
            GapClass::G5 => "uninitialized-read",
            GapClass::G6 => "verifier-assumption",
            GapClass::G7 => "range-precision",
        }
    }

    /// Severity rank (higher = more severe).
    pub fn severity_rank(self) -> u8 {
        match self {
            GapClass::G1 => 7,
            GapClass::G2 => 6,
            GapClass::G3 => 5,
            GapClass::G4 => 4,
            GapClass::G7 => 3,
            GapClass::G5 => 2,
            GapClass::G6 => 1,
        }
    }

    pub fn invariant(self) -> Invariant {
        match self {
            GapClass::G1 | GapClass::G2 | GapClass::G7 => Invariant::MemoryBounds,
            GapClass::G3 => Invariant::TypeSeparation,
            GapClass::G4 => Invariant::HelperContract,
            GapClass::G5 => Invariant::Definedness,
            GapClass::G6 => Invariant::MemoryBounds,
        }
    }
}

/// Heuristic root cause attached to a violation (dedup / verifier feedback).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RootCause {
    Alu32Truncation,
    SignedUnsignedMix,
    RangePrecision,
    StatePrune,
    LoopWiden,
    SanitizePtrAlu,
    HelperContract,
    SubprogSpill,
    UninitializedValue,
    Unknown,
}

impl RootCause {
    pub fn name(self) -> &'static str {
        match self {
            RootCause::Alu32Truncation => "alu32-truncation",
            RootCause::SignedUnsignedMix => "signed-unsigned-mix",
            RootCause::RangePrecision => "range-precision",
            RootCause::StatePrune => "state-prune",
            RootCause::LoopWiden => "loop-widen",
            RootCause::SanitizePtrAlu => "sanitize-ptr-alu",
            RootCause::HelperContract => "helper-contract",
            RootCause::SubprogSpill => "subprog-spill",
            RootCause::UninitializedValue => "uninitialized-value",
            RootCause::Unknown => "unknown",
        }
    }
}

/// Where a scalar value came from (for root-cause attribution and reports).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Origin {
    Const,
    Ctx {
        off: i32,
        size: u32,
    },
    Packet,
    Stack,
    Map {
        fd: u32,
        index: u64,
        off: i64,
    },
    Helper {
        id: i32,
        pc: u32,
    },
    /// Produced by an ALU32 operation (32-bit truncation and zero-extension).
    Alu32,
    Pointer,
    Unknown,
}

impl Origin {
    pub fn name(self) -> &'static str {
        match self {
            Origin::Const => "const",
            Origin::Ctx { .. } => "ctx",
            Origin::Packet => "packet",
            Origin::Stack => "stack",
            Origin::Map { .. } => "map",
            Origin::Helper { .. } => "helper",
            Origin::Alu32 => "alu32",
            Origin::Pointer => "pointer",
            Origin::Unknown => "unknown",
        }
    }
}

/// A runtime pointer: the region it points into plus its byte offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PtrRegion {
    /// Stack frame of the given BPF call depth.
    Stack { frame: u8 },
    /// Program context (`struct __sk_buff`, `xdp_md`, ...).
    Ctx,
    /// A map object (not a value) — only valid as a helper argument.
    MapObject { fd: u32 },
    /// A pointer into a map value (`value_size` bounds from `MapInfo`).
    MapValue { fd: u32, index: u64 },
    /// A bounded slice of a map value (dynptr_data result).
    MapSlice {
        fd: u32,
        index: u64,
        base: i64,
        len: u32,
    },
    /// Packet data (`data .. data_end`).
    Packet,
    /// A ring buffer reservation.
    Ringbuf { id: u32 },
}

/// A pointer value with explicit provenance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ptr {
    pub region: PtrRegion,
    pub offset: i64,
    /// Provenance of the offset computation (for root-cause attribution).
    pub origin: Origin,
}

impl Ptr {
    pub fn new(region: PtrRegion, offset: i64) -> Self {
        Self {
            region,
            offset,
            origin: Origin::Pointer,
        }
    }

    /// A deterministic synthetic address used for pointer comparisons and
    /// for writing pointer bits into memory (where the store itself is
    /// reported as a type-separation violation).
    pub fn bits(self) -> u64 {
        let base: u64 = match self.region {
            PtrRegion::Stack { frame } => 0x1000_0000u64.wrapping_add((frame as u64) << 12),
            PtrRegion::Ctx => 0x2000_0000,
            PtrRegion::MapObject { fd } => 0x2800_0000u64.wrapping_add((fd as u64) << 16),
            PtrRegion::MapValue { fd, index } => 0x3000_0000u64
                .wrapping_add((fd as u64) << 20)
                .wrapping_add(index.wrapping_mul(0x1000)),
            PtrRegion::MapSlice { fd, index, .. } => 0x3400_0000u64
                .wrapping_add((fd as u64) << 20)
                .wrapping_add(index.wrapping_mul(0x1000)),
            PtrRegion::Packet => 0x4000_0000,
            PtrRegion::Ringbuf { id } => 0x5000_0000u64.wrapping_add((id as u64) << 20),
        };
        base.wrapping_add(self.offset as u64)
    }

    pub fn region_name(self) -> String {
        match self.region {
            PtrRegion::Stack { frame } => format!("stack[frame={frame}]"),
            PtrRegion::Ctx => "ctx".to_string(),
            PtrRegion::MapObject { fd } => format!("map-object[fd={fd}]"),
            PtrRegion::MapValue { fd, index } => format!("map-value[fd={fd},index={index}]"),
            PtrRegion::MapSlice { fd, index, .. } => format!("map-slice[fd={fd},index={index}]"),
            PtrRegion::Packet => "packet".to_string(),
            PtrRegion::Ringbuf { id } => format!("ringbuf[{id}]"),
        }
    }
}

/// A runtime value: a scalar with definedness/provenance or a pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RtValue {
    Scalar {
        bits: u64,
        /// `false` = poison/undefined byte (never approximated to 0).
        defined: bool,
        origin: Origin,
    },
    Ptr(Ptr),
}

impl RtValue {
    pub fn scalar(bits: u64, origin: Origin) -> Self {
        RtValue::Scalar {
            bits,
            defined: true,
            origin,
        }
    }

    /// Raw bits for comparisons and diagnostics. Pointers use their
    /// synthetic address.
    pub fn bits(self) -> u64 {
        match self {
            RtValue::Scalar { bits, .. } => bits,
            RtValue::Ptr(p) => p.bits(),
        }
    }

    pub fn is_ptr(self) -> bool {
        matches!(self, RtValue::Ptr(_))
    }
}

/// One observed runtime safety violation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Violation {
    pub pc: u32,
    pub insn: String,
    pub class: GapClass,
    pub invariant: Invariant,
    pub region: String,
    pub offset: i64,
    pub width: u32,
    pub detail: String,
    pub origin: Origin,
    pub root_cause: RootCause,
}

impl Violation {
    pub fn new(
        pc: u32,
        insn: String,
        class: GapClass,
        region: impl Into<String>,
        offset: i64,
        width: u32,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            pc,
            insn,
            class,
            invariant: class.invariant(),
            region: region.into(),
            offset,
            width,
            detail: detail.into(),
            origin: Origin::Unknown,
            root_cause: match class {
                GapClass::G4 => RootCause::HelperContract,
                GapClass::G5 => RootCause::UninitializedValue,
                _ => RootCause::Unknown,
            },
        }
    }

    pub fn with_origin(mut self, origin: Origin) -> Self {
        self.origin = origin;
        self.root_cause = infer_root_cause(self.class, origin);
        self
    }
}

/// Map a value's provenance to a likely root cause.
pub fn infer_root_cause(class: GapClass, origin: Origin) -> RootCause {
    match origin {
        Origin::Alu32 => RootCause::Alu32Truncation,
        Origin::Helper { .. } => RootCause::RangePrecision,
        Origin::Ctx { .. } | Origin::Packet | Origin::Map { .. } | Origin::Stack => match class {
            GapClass::G3 => RootCause::HelperContract,
            _ => RootCause::RangePrecision,
        },
        _ => match class {
            GapClass::G4 => RootCause::HelperContract,
            GapClass::G5 => RootCause::UninitializedValue,
            _ => RootCause::Unknown,
        },
    }
}

/// One observed register value during a runtime execution.
///
/// Recorded before each instruction when `RuntimeConfig::record_register_values`
/// is enabled. Undefined scalars are represented as `Poison` (never
/// approximated to zero), uninitialized registers are omitted.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RegObservation {
    Scalar(u64),
    Ptr { kind: String, offset: i64 },
    Poison,
}

/// Stable address of one runtime-provided helper/decision channel.
///
/// `ordinal` counts occurrences of the channel kind at that call-site pc
/// (0-based), so repeated executions of the same pc in a loop are distinct.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InputKey {
    HelperScalar { pc: u32, ordinal: u32 },
    Decision { pc: u32, ordinal: u32 },
}

/// One attacker-controlled runtime input variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InputVar {
    CtxByte { off: i32 },
    PacketByte { off: i64 },
    MapByte { fd: u32, index: u64, off: i64 },
    HelperScalar { pc: u32, ordinal: u32 },
    Decision { pc: u32, ordinal: u32 },
}

/// Which channel supplied a resolved helper/decision value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelSource {
    Keyed,
    Legacy,
}

/// Result of resolving a helper/decision channel value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedChannel {
    pub value: u64,
    pub source: ChannelSource,
}

/// Conditional-branch operator kind recorded in [`BranchConstraint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BranchOp {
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
    Set,
}

impl BranchOp {
    pub fn name(self) -> &'static str {
        match self {
            BranchOp::Eq => "eq",
            BranchOp::Ne => "ne",
            BranchOp::Gt => "gt",
            BranchOp::Ge => "ge",
            BranchOp::Lt => "lt",
            BranchOp::Le => "le",
            BranchOp::Sgt => "sgt",
            BranchOp::Sge => "sge",
            BranchOp::Slt => "slt",
            BranchOp::Sle => "sle",
            BranchOp::Set => "set",
        }
    }
}

/// One observed conditional branch with its operands and input provenance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BranchConstraint {
    pub pc: u32,
    pub op: BranchOp,
    /// Operand width in bits (32 for JMP32, 64 otherwise).
    pub width: u32,
    pub dst_reg: u8,
    pub dst_value: u64,
    pub dst_origin: Origin,
    pub dst_inputs: BTreeSet<InputVar>,
    pub src_reg: Option<u8>,
    pub src_value: u64,
    pub src_origin: Origin,
    pub src_inputs: BTreeSet<InputVar>,
    pub taken: bool,
    /// Taken branch target pc.
    pub target: u32,
    /// Fall-through pc.
    pub fallthrough: u32,
}

/// Factual summary of one runtime execution (no policy decision).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TraceSummary {
    pub pcs: BTreeSet<u32>,
    pub edges: BTreeSet<(u32, u32)>,
    /// Context reads: (field offset, width).
    pub ctx_reads: BTreeSet<(i32, u32)>,
    /// Map value accesses: (fd, index, offset, width).
    pub map_accesses: BTreeSet<(u32, u64, i64, u32)>,
    /// Packet reads/writes: (offset, width).
    pub packet_accesses: BTreeSet<(i64, u32)>,
    /// Helper calls in order: (pc, helper id).
    pub helper_calls: Vec<(u32, i32)>,
    pub steps: usize,
    pub exit_pc: Option<u32>,
    pub retval: Option<u64>,
    /// Map value bytes written by the program at exit (fd, index) -> bytes.
    pub map_writes: BTreeMap<(u32, u64), Vec<u8>>,
    /// Per-(pc, reg) observed values recorded before executing the insn.
    /// Empty unless `RuntimeConfig::record_register_values` is enabled.
    pub register_values: BTreeMap<(u32, u8), BTreeSet<RegObservation>>,
    /// Conditional branches observed in execution order, with operand
    /// values and input-variable provenance. Empty unless
    /// `RuntimeConfig::record_branch_constraints` is enabled (or an internal
    /// symbolic run is requested).
    pub branch_constraints: Vec<BranchConstraint>,
}

/// Status of one runtime execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuntimeStatus {
    /// The program ran to exit without violating an invariant.
    Clean,
    /// The first invariant violation observed.
    Violation(Violation),
    /// The runtime model does not cover an instruction/helper surface.
    Unsupported { pc: u32, reason: String },
    /// Step or loop budget exceeded before exit/violation.
    BudgetExceeded,
}

/// Result of one runtime execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeOutcome {
    pub status: RuntimeStatus,
    pub trace: TraceSummary,
}

impl RuntimeOutcome {
    pub fn violation(&self) -> Option<&Violation> {
        match &self.status {
            RuntimeStatus::Violation(v) => Some(v),
            _ => None,
        }
    }
}

/// Static configuration for the runtime oracle (one program).
#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    pub prog_type: ProgType,
    pub maps: HashMap<u32, MapInfo>,
    /// Maximum executed instructions in one deterministic run.
    pub max_steps: usize,
    /// Maximum visits to a single pc (loop bound).
    pub max_pc_visits: usize,
    /// Privileged verifier rules (allow_ptr_leaks): suppress pointer-leak
    /// findings that the kernel legitimately accepts with CAP_BPF.
    pub privileged: bool,
    /// Context size in bytes used when input.ctx is shorter.
    pub ctx_len: usize,
    /// Usable stack frame bytes below r10. The kernel grants up to
    /// MAX_BPF_STACK_JIT (2048) on JITed bpf-next programs and 512 otherwise.
    pub stack_limit: usize,
    /// Record per-(pc, register) observed values into the trace for the
    /// verifier-log claim oracle (off by default: zero overhead when unused).
    pub record_register_values: bool,
    /// Record conditional branch constraints and input provenance into the
    /// trace (off by default: zero overhead when unused).
    pub record_branch_constraints: bool,
    /// The modeled kernel `nr_cpu_ids` (#203): bounds the
    /// `bpf_get_smp_processor_id` (helper 8) return to
    /// `[0, nr_cpu_ids - 1]`. Defaults to the kernel-column guest CPU
    /// count (1); with 1 the helper return is the constant 0 and no
    /// input channel is consumed.
    pub nr_cpu_ids: u32,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            prog_type: ProgType::SocketFilter,
            maps: HashMap::new(),
            max_steps: 1_000_000,
            max_pc_visits: 100_000,
            privileged: false,
            ctx_len: 192,
            stack_limit: 512,
            record_register_values: false,
            record_branch_constraints: false,
            nr_cpu_ids: crate::env::DEFAULT_NR_CPU_IDS,
        }
    }
}

/// Hard caps on the modelled input buffers kept by one [`RuntimeInput`]
/// (#215). Candidate construction, mutation and concolic solving never grow a
/// buffer past these limits regardless of observed program offsets or solver
/// models, so worst-case per-candidate memory is bounded.
pub const MAX_INPUT_CTX_LEN: usize = 8192;
pub const MAX_INPUT_PACKET_LEN: usize = 4096;
pub const MAX_INPUT_MAP_VALUE_LEN: usize = 4096;
pub const MAX_INPUT_MAP_ENTRIES: usize = 64;
pub const MAX_INPUT_CHANNELS: usize = 256;
/// Whole-input byte budget (ctx + packet + map payloads).
pub const MAX_INPUT_BYTES: usize = 64 * 1024;

/// Runtime caps on executor map-cell memory (#226). `ensure_cell` allocates
/// `2 * value_size` bytes (payload + defined bits) for every distinct
/// `(fd, index)` cell a program touches, and `value_size` comes from the
/// external maps sidecar, so a kernel-legal ARRAY map could make one
/// execution allocate without bound. The executor therefore refuses a map
/// whose `value_size` exceeds [`MAX_MAP_VALUE_BYTES`], and charges every
/// materialized cell against a per-execution cell-count and byte budget. A
/// program that needs more reports [`RuntimeStatus::Unsupported`] instead of
/// allocating (a clamped cell would change the bounds-check result).
pub const MAX_MAP_VALUE_BYTES: usize = 64 * 1024;
pub const MAX_EXEC_MAP_CELLS: usize = 8192;
pub const MAX_EXEC_MAP_BYTES: usize = 8 * 1024 * 1024;

/// The attacker-controlled input of one deterministic execution.
///
/// Helpers without fixed return semantics consume `helper_scalars` in call
/// order; map lookups / ringbuf reservations consume `decisions` in call
/// order (bit 0: 1 = miss/failure, 0 = success).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct RuntimeInput {
    pub ctx: Vec<u8>,
    pub packet: Vec<u8>,
    /// Initial map payloads keyed by (fd, entry index). Missing entries are
    /// zero-initialized to the map's `value_size`.
    pub map_values: BTreeMap<(u32, u64), Vec<u8>>,
    /// Legacy helper-scalar channels addressed by global call order.
    pub helper_scalars: Vec<u64>,
    /// Legacy decision channels addressed by global call order.
    pub decisions: Vec<u64>,
    /// Keyed helper/decision channels addressed by (pc, per-site ordinal).
    /// A keyed entry takes precedence over the legacy cursor vector.
    pub keyed_channels: BTreeMap<InputKey, u64>,
}

impl RuntimeInput {
    /// The all-zero baseline input (deterministic fallbacks for helpers).
    pub fn baseline(cfg: &RuntimeConfig) -> Self {
        Self {
            ctx: vec![0u8; cfg.ctx_len.clamp(192, MAX_INPUT_CTX_LEN)],
            packet: vec![0u8; 64],
            map_values: BTreeMap::new(),
            helper_scalars: Vec::new(),
            decisions: Vec::new(),
            keyed_channels: BTreeMap::new(),
        }
    }

    /// Set a keyed helper-scalar channel at `(pc, ordinal)`.
    pub fn set_helper_scalar(&mut self, pc: u32, ordinal: u32, value: u64) {
        self.keyed_channels
            .insert(InputKey::HelperScalar { pc, ordinal }, value);
    }

    /// Set a keyed decision channel at `(pc, ordinal)`.
    pub fn set_decision(&mut self, pc: u32, ordinal: u32, value: u64) {
        self.keyed_channels
            .insert(InputKey::Decision { pc, ordinal }, value);
    }

    /// Total heap bytes held by this input's byte buffers.
    pub fn input_bytes(&self) -> usize {
        self.ctx.len() + self.packet.len() + self.map_values.values().map(Vec::len).sum::<usize>()
    }

    /// Whether this input stays within the per-candidate memory bounds
    /// (#215): capped ctx/packet/map buffers and channel vectors.
    pub fn within_input_bounds(&self) -> bool {
        self.ctx.len() <= MAX_INPUT_CTX_LEN
            && self.packet.len() <= MAX_INPUT_PACKET_LEN
            && self.map_values.len() <= MAX_INPUT_MAP_ENTRIES
            && self
                .map_values
                .values()
                .all(|v| v.len() <= MAX_INPUT_MAP_VALUE_LEN)
            && self.helper_scalars.len() <= MAX_INPUT_CHANNELS
            && self.decisions.len() <= MAX_INPUT_CHANNELS
            && self.keyed_channels.len() <= MAX_INPUT_CHANNELS
            && self.input_bytes() <= MAX_INPUT_BYTES
    }

    fn bytes_after(&self, current: usize, next: usize) -> usize {
        self.input_bytes()
            .saturating_sub(current)
            .saturating_add(next)
    }

    /// Bounded little-endian write into `ctx` (#215). Returns false without
    /// modifying the input when the access would exceed the modelled context
    /// cap or the per-input byte budget.
    pub fn write_ctx_le(&mut self, off: usize, width: usize, value: u64) -> bool {
        if width == 0 || width > 8 || off >= MAX_INPUT_CTX_LEN || width > MAX_INPUT_CTX_LEN - off {
            return false;
        }
        let end = off + width;
        let new_len = self.ctx.len().max(end);
        if self.bytes_after(self.ctx.len(), new_len) > MAX_INPUT_BYTES {
            return false;
        }
        if self.ctx.len() < end {
            self.ctx.resize(end, 0);
        }
        let bytes = value.to_le_bytes();
        self.ctx[off..end].copy_from_slice(&bytes[..width]);
        true
    }

    /// Bounded little-endian write into `packet` (#215).
    pub fn write_packet_le(&mut self, off: usize, width: usize, value: u64) -> bool {
        if width == 0
            || width > 8
            || off >= MAX_INPUT_PACKET_LEN
            || width > MAX_INPUT_PACKET_LEN - off
        {
            return false;
        }
        let end = off + width;
        let new_len = self.packet.len().max(end);
        if self.bytes_after(self.packet.len(), new_len) > MAX_INPUT_BYTES {
            return false;
        }
        if self.packet.len() < end {
            self.packet.resize(end, 0);
        }
        let bytes = value.to_le_bytes();
        self.packet[off..end].copy_from_slice(&bytes[..width]);
        true
    }

    /// Ensure a map payload entry exists with a bounded length
    /// (`min(vsize, MAX_INPUT_MAP_VALUE_LEN)`).
    pub fn ensure_map_payload(&mut self, fd: u32, index: u64, vsize: usize) -> Option<usize> {
        let target = vsize.min(MAX_INPUT_MAP_VALUE_LEN);
        let key = (fd, index);
        if let Some(len) = self.map_values.get(&key).map(Vec::len) {
            if len < target && self.bytes_after(len, target) > MAX_INPUT_BYTES {
                return None;
            }
            if len < target {
                self.map_values.get_mut(&key)?.resize(target, 0);
            }
            return self.map_values.get(&key).map(Vec::len);
        }
        if self.map_values.len() >= MAX_INPUT_MAP_ENTRIES {
            return None;
        }
        if self.bytes_after(0, target) > MAX_INPUT_BYTES {
            return None;
        }
        self.map_values.insert(key, vec![0u8; target]);
        Some(target)
    }

    /// Bounded little-endian write into a map payload entry (#215). Rejects
    /// offsets beyond `min(vsize, MAX_INPUT_MAP_VALUE_LEN)`.
    pub fn write_map_le(
        &mut self,
        fd: u32,
        index: u64,
        off: usize,
        width: usize,
        value: u64,
        vsize: usize,
    ) -> bool {
        let cap = vsize.min(MAX_INPUT_MAP_VALUE_LEN);
        if width == 0 || width > 8 || off >= cap || width > cap - off {
            return false;
        }
        let Some(len) = self.ensure_map_payload(fd, index, vsize) else {
            return false;
        };
        let end = off + width;
        if end > len {
            return false;
        }
        let Some(payload) = self.map_values.get_mut(&(fd, index)) else {
            return false;
        };
        let bytes = value.to_le_bytes();
        payload[off..end].copy_from_slice(&bytes[..width]);
        true
    }

    /// Bounded keyed helper-scalar setter (#215): rejects new keys past
    /// `MAX_INPUT_CHANNELS`.
    pub fn try_set_helper_scalar(&mut self, pc: u32, ordinal: u32, value: u64) -> bool {
        let key = InputKey::HelperScalar { pc, ordinal };
        if !self.keyed_channels.contains_key(&key)
            && self.keyed_channels.len() >= MAX_INPUT_CHANNELS
        {
            return false;
        }
        self.keyed_channels.insert(key, value);
        true
    }

    /// Bounded keyed decision setter (#215).
    pub fn try_set_decision(&mut self, pc: u32, ordinal: u32, value: u64) -> bool {
        let key = InputKey::Decision { pc, ordinal };
        if !self.keyed_channels.contains_key(&key)
            && self.keyed_channels.len() >= MAX_INPUT_CHANNELS
        {
            return false;
        }
        self.keyed_channels.insert(key, value);
        true
    }

    /// Bounded legacy helper-scalar cursor setter (#215).
    pub fn try_set_legacy_helper_scalar(&mut self, index: usize, value: u64) -> bool {
        if index >= MAX_INPUT_CHANNELS {
            return false;
        }
        if self.helper_scalars.len() <= index {
            self.helper_scalars.resize(index + 1, 0);
        }
        self.helper_scalars[index] = value;
        true
    }

    /// Bounded legacy decision cursor setter (#215).
    pub fn try_set_legacy_decision(&mut self, index: usize, value: u64) -> bool {
        if index >= MAX_INPUT_CHANNELS {
            return false;
        }
        if self.decisions.len() <= index {
            self.decisions.resize(index + 1, 0);
        }
        self.decisions[index] = value;
        true
    }

    /// Read a keyed channel value without legacy fallback.
    pub fn keyed(&self, key: InputKey) -> Option<u64> {
        self.keyed_channels.get(&key).copied()
    }

    /// Resolve a helper-scalar channel: keyed value first, then the legacy
    /// cursor vector at `legacy_index`.
    pub fn resolve_helper_scalar(
        &self,
        pc: u32,
        ordinal: u32,
        legacy_index: usize,
    ) -> Option<ResolvedChannel> {
        let key = InputKey::HelperScalar { pc, ordinal };
        if let Some(value) = self.keyed_channels.get(&key) {
            return Some(ResolvedChannel {
                value: *value,
                source: ChannelSource::Keyed,
            });
        }
        self.helper_scalars
            .get(legacy_index)
            .copied()
            .map(|value| ResolvedChannel {
                value,
                source: ChannelSource::Legacy,
            })
    }

    /// Resolve a decision channel: keyed value first, then the legacy
    /// cursor vector at `legacy_index`.
    pub fn resolve_decision(
        &self,
        pc: u32,
        ordinal: u32,
        legacy_index: usize,
    ) -> Option<ResolvedChannel> {
        let key = InputKey::Decision { pc, ordinal };
        if let Some(value) = self.keyed_channels.get(&key) {
            return Some(ResolvedChannel {
                value: *value,
                source: ChannelSource::Keyed,
            });
        }
        self.decisions
            .get(legacy_index)
            .copied()
            .map(|value| ResolvedChannel {
                value,
                source: ChannelSource::Legacy,
            })
    }
}

/// Run one deterministic execution of `prog` with `input`.
pub fn run_runtime(
    prog: &[crate::insn::BpfInsn],
    cfg: &RuntimeConfig,
    input: &RuntimeInput,
) -> RuntimeOutcome {
    exec::run(prog, cfg, input)
}

/// Confirmation level of a runtime finding (plan §4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Confirmation {
    /// Model-only: the sanitizing executor (and optionally the independent
    /// spec) observed the violation; the real CPU was not observed.
    ModelOnly,
    /// Real-kernel confirmation: a KASAN guest splat / instrumented kernel
    /// reported the violating access.
    KernelSplat,
    /// The gap matches a known upstream fix/CVE or syzbot report.
    UpstreamKnown,
}

impl Confirmation {
    pub fn name(self) -> &'static str {
        match self {
            Confirmation::ModelOnly => "model-only",
            Confirmation::KernelSplat => "kernel-splat",
            Confirmation::UpstreamKnown => "upstream-known",
        }
    }
}

/// The kernel verifier side used for classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelVerdict {
    Accept,
    Reject,
    /// The kernel column could not be consulted (privilege/skip) or was
    /// mocked by the caller (`--assume-accept`).
    Skipped,
}

/// Classification of one program under the runtime axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GapVerdict {
    /// Kernel ACCEPT + runtime violation: a verifier↔execution soundness GAP.
    SoundnessGap,
    /// Kernel SKIPPED + runtime violation: a model-only candidate.
    ModelOnlyViolation,
    /// Kernel ACCEPT + clean runtime search: no gap found (bounded evidence).
    NoGapFound,
    /// Kernel REJECT + clean runtime: the program is safe under the explored
    /// inputs (precision candidate, not a GAP).
    KernelRejectSafe,
    /// The runtime model does not cover a surface used by the program.
    Unsupported,
    /// Exploration budget exceeded before a verdict.
    Inconclusive,
}

impl GapVerdict {
    pub fn name(self) -> &'static str {
        match self {
            GapVerdict::SoundnessGap => "verifier-runtime-gap",
            GapVerdict::ModelOnlyViolation => "model-only-violation",
            GapVerdict::NoGapFound => "no-gap-found",
            GapVerdict::KernelRejectSafe => "kernel-reject-safe",
            GapVerdict::Unsupported => "unsupported",
            GapVerdict::Inconclusive => "inconclusive",
        }
    }

    pub fn is_finding(self) -> bool {
        matches!(
            self,
            GapVerdict::SoundnessGap | GapVerdict::ModelOnlyViolation
        )
    }
}

/// Derive the gap verdict from the kernel side and the search outcome.
pub fn classify_gap(verdict: KernelVerdict, outcome: &RuntimeOutcome) -> GapVerdict {
    match (&outcome.status, verdict) {
        (RuntimeStatus::Unsupported { .. }, _) => GapVerdict::Unsupported,
        (RuntimeStatus::BudgetExceeded, _) => GapVerdict::Inconclusive,
        (RuntimeStatus::Violation(_), KernelVerdict::Accept) => GapVerdict::SoundnessGap,
        (RuntimeStatus::Violation(_), KernelVerdict::Skipped) => GapVerdict::ModelOnlyViolation,
        // a rejected program that violates safety at runtime is not a gap:
        // the verifier did its job (the report can still note the witness)
        (RuntimeStatus::Violation(_), KernelVerdict::Reject) => GapVerdict::KernelRejectSafe,
        (RuntimeStatus::Clean, KernelVerdict::Reject) => GapVerdict::KernelRejectSafe,
        (RuntimeStatus::Clean, _) => GapVerdict::NoGapFound,
    }
}

#[cfg(test)]
mod tests {
    use super::input::{SearchConfig, search_runtime};
    use super::*;
    use crate::env::{MapInfo, MapType};
    use crate::insn::{BpfInsn, MemSize};

    fn cfg() -> RuntimeConfig {
        let mut maps = HashMap::new();
        maps.insert(
            1,
            MapInfo {
                map_type: MapType::Array,
                key_size: 4,
                value_size: 8,
                max_entries: 2,
            },
        );
        RuntimeConfig {
            maps,
            ..RuntimeConfig::default()
        }
    }

    fn exit(_r0: i32) -> BpfInsn {
        BpfInsn::Exit
    }

    fn run(prog: &[BpfInsn], input: &RuntimeInput) -> RuntimeOutcome {
        run_runtime(prog, &cfg(), input)
    }

    fn base() -> RuntimeInput {
        RuntimeInput::baseline(&cfg())
    }

    #[test]
    fn clean_stack_store_load() {
        let prog = vec![
            BpfInsn::MovReg { dst: 1, src: 10 },
            BpfInsn::AddImm { dst: 1, imm: -8 },
            BpfInsn::StMemImm {
                imm: 42,
                base: 1,
                offset: 0,
                size: MemSize::DW,
            },
            BpfInsn::LdMem {
                dst: 0,
                base: 10,
                offset: -8,
                size: MemSize::DW,
                sign_extend: false,
            },
            exit(0),
        ];
        let out = run(&prog, &base());
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(42));
    }

    #[test]
    fn smp_processor_id_bounded_by_nr_cpu_ids() {
        // helper 8 (bpf_get_smp_processor_id): R0 is bounded to
        // [0, nr_cpu_ids - 1] (#203).
        let prog = vec![BpfInsn::Call { imm: 8 }, exit(0)];
        // one CPU: R0 is the constant 0 even when the helper scalar
        // channel carries a value (the kernel proves R0 == 0)
        let mut one = cfg();
        one.nr_cpu_ids = 1;
        let mut input = RuntimeInput::baseline(&one);
        input.set_helper_scalar(0, 0, 0x4000_0000);
        let out = run_runtime(&prog, &one, &input);
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(0));

        // four CPUs: helper scalar inputs are reduced into [0, 3]
        let mut four = cfg();
        four.nr_cpu_ids = 4;
        for (raw, expect) in [(0u64, 0u64), (1, 1), (3, 3), (4, 0), (7, 3), (u64::MAX, 3)] {
            let mut input = RuntimeInput::baseline(&four);
            input.set_helper_scalar(0, 0, raw);
            let out = run_runtime(&prog, &four, &input);
            assert!(
                matches!(out.status, RuntimeStatus::Clean),
                "raw {raw}: {:?}",
                out.status
            );
            assert_eq!(out.trace.retval, Some(expect), "raw {raw}");
        }
    }

    #[test]
    fn smp_processor_id_campaign_shape_clean_on_one_cpu() {
        // the campaign shape (#203, mut-2026122580-587): call 8; if r0 == 0
        // goto exit; r4 = *(u64 *)(r0+0) ... — on a 1-CPU guest the kernel
        // proves r0 == 0 and prunes the dereference; the runtime must not
        // report the G3 scalar-dereference violation.
        let prog = vec![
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
                size: MemSize::DW,
            },
            BpfInsn::Call { imm: 8 },
            BpfInsn::JeqImm {
                dst: 0,
                imm: 0,
                offset: 7,
            },
            BpfInsn::LdMem {
                dst: 4,
                base: 0,
                offset: 0,
                size: MemSize::DW,
                sign_extend: false,
            },
            BpfInsn::MovImm { dst: 0, imm: 1 },
            BpfInsn::MovReg { dst: 6, src: 1 },
            BpfInsn::LdMem {
                dst: 2,
                base: 6,
                offset: 0,
                size: MemSize::W,
                sign_extend: false,
            },
            BpfInsn::JgtImm {
                dst: 2,
                imm: 16,
                offset: 2,
            },
            BpfInsn::StMem {
                src: 2,
                base: 10,
                offset: -8,
                size: MemSize::DW,
            },
            BpfInsn::LdMem {
                dst: 0,
                base: 10,
                offset: -8,
                size: MemSize::DW,
                sign_extend: false,
            },
            BpfInsn::Exit,
        ];
        let search = SearchConfig {
            max_enum_inputs: 64,
            fuzz_iters: 200,
            ..SearchConfig::default()
        };
        let mut one = cfg();
        one.nr_cpu_ids = 1;
        let result = search_runtime(&prog, &one, &search);
        assert!(
            result.violation().is_none(),
            "1-CPU model must not report a violation: {:?}",
            result.violation()
        );
        assert_eq!(
            classify_gap(KernelVerdict::Accept, &result.outcome),
            GapVerdict::NoGapFound
        );

        // with four CPUs the non-zero branch survives and the scalar
        // dereference is a genuine (kernel-rejected) violation
        let mut four = cfg();
        four.nr_cpu_ids = 4;
        let mut input = RuntimeInput::baseline(&four);
        input.set_helper_scalar(6, 0, 1);
        let out = run_runtime(&prog, &four, &input);
        assert!(
            matches!(out.status, RuntimeStatus::Violation(_)),
            "{:?}",
            out.status
        );
    }

    #[test]
    fn g1_stack_oob_write() {
        let prog = vec![
            BpfInsn::MovReg { dst: 1, src: 10 },
            BpfInsn::AddImm { dst: 1, imm: -520 },
            BpfInsn::StMemImm {
                imm: 0,
                base: 1,
                offset: 0,
                size: MemSize::DW,
            },
            exit(0),
        ];
        let out = run(&prog, &base());
        let v = out.violation().expect("stack OOB write");
        assert_eq!(v.class, GapClass::G1);
        assert_eq!(v.invariant, Invariant::MemoryBounds);
        assert_eq!(v.pc, 2);
    }

    #[test]
    fn g2_stack_oob_read() {
        let prog = vec![
            BpfInsn::MovReg { dst: 1, src: 10 },
            BpfInsn::AddImm { dst: 1, imm: -520 },
            BpfInsn::LdMem {
                dst: 0,
                base: 1,
                offset: 0,
                size: MemSize::DW,
                sign_extend: false,
            },
            exit(0),
        ];
        let out = run(&prog, &base());
        let v = out.violation().expect("stack OOB read");
        assert_eq!(v.class, GapClass::G2);
        assert_eq!(v.region, "stack[frame=0]");
    }

    #[test]
    fn g5_uninit_stack_read() {
        let prog = vec![
            BpfInsn::LdMem {
                dst: 0,
                base: 10,
                offset: -8,
                size: MemSize::DW,
                sign_extend: false,
            },
            exit(0),
        ];
        let out = run(&prog, &base());
        let v = out.violation().expect("uninit stack read");
        assert_eq!(v.class, GapClass::G5);
        assert_eq!(v.invariant, Invariant::Definedness);
    }

    #[test]
    fn g5_uninit_register_read() {
        let prog = vec![BpfInsn::MovReg { dst: 0, src: 3 }, exit(0)];
        let out = run(&prog, &base());
        let v = out.violation().expect("uninit register");
        assert_eq!(v.class, GapClass::G5);
    }

    #[test]
    fn g3_null_pointer_deref() {
        let prog = vec![
            BpfInsn::MovImm { dst: 1, imm: 0 },
            BpfInsn::LdMem {
                dst: 0,
                base: 1,
                offset: 0,
                size: MemSize::DW,
                sign_extend: false,
            },
            exit(0),
        ];
        let out = run(&prog, &base());
        let v = out.violation().expect("null deref");
        assert_eq!(v.class, GapClass::G3);
        assert_eq!(v.region, "null");
    }

    #[test]
    fn g1_map_oob_write() {
        let prog = vec![
            BpfInsn::LdMapValue {
                dst: 1,
                fd: 1,
                offset: 0,
                key_size: 4,
                value_size: 8,
            },
            BpfInsn::MovImm { dst: 2, imm: 7 },
            BpfInsn::StMem {
                src: 2,
                base: 1,
                offset: 8,
                size: MemSize::DW,
            },
            exit(0),
        ];
        let out = run(&prog, &base());
        let v = out.violation().expect("map OOB write");
        assert_eq!(v.class, GapClass::G1);
        assert!(v.region.starts_with("map-value"));
    }

    #[test]
    fn g3_pointer_leak_into_map() {
        let prog = vec![
            BpfInsn::LdMapValue {
                dst: 1,
                fd: 1,
                offset: 0,
                key_size: 4,
                value_size: 8,
            },
            BpfInsn::StMem {
                src: 10,
                base: 1,
                offset: 0,
                size: MemSize::DW,
            },
            exit(0),
        ];
        let out = run(&prog, &base());
        let v = out.violation().expect("pointer leak");
        assert_eq!(v.class, GapClass::G3);
    }

    #[test]
    fn g4_helper_arg_mismatch() {
        let prog = vec![
            BpfInsn::MovImm { dst: 1, imm: 1 },
            BpfInsn::MovReg { dst: 2, src: 10 },
            BpfInsn::Call { imm: 1 },
            exit(0),
        ];
        let out = run(&prog, &base());
        let v = out.violation().expect("helper contract");
        assert_eq!(v.class, GapClass::G4);
    }

    #[test]
    fn xdp_packet_pointer_bounds() {
        // r7 = r1 (ctx); r1 = *(u32 *)(r7 + 0) -> packet data pointer;
        // r0 = *(u8 *)(r1 + 64); exit
        let prog = vec![
            BpfInsn::MovReg { dst: 7, src: 1 },
            BpfInsn::LdMem {
                dst: 1,
                base: 7,
                offset: 0,
                size: MemSize::W,
                sign_extend: false,
            },
            BpfInsn::LdMem {
                dst: 0,
                base: 1,
                offset: 64,
                size: MemSize::B,
                sign_extend: false,
            },
            exit(0),
        ];
        let mut config = cfg();
        config.prog_type = ProgType::Xdp;
        let mut input = RuntimeInput::baseline(&config);
        // packet len 64: offset 64 is one byte past data_end -> G2
        let out = run_runtime(&prog, &config, &input);
        let v = out.violation().expect("packet OOB read");
        assert_eq!(v.class, GapClass::G2);
        assert_eq!(v.region, "packet");
        // a larger packet is clean and returns the byte
        input.packet = vec![0u8; 65];
        input.packet[64] = 0x2a;
        let out = run_runtime(&prog, &config, &input);
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(0x2a));
    }

    #[test]
    fn map_lookup_null_versus_hit() {
        // key at r10-4; r1 = map fd 1; r2 = r10-4; call 1;
        // if r0 == 0 goto +2; r0 = *(u64 *)(r0 + 0); exit; r0 = 0; exit
        let prog = |key: i32| {
            vec![
                BpfInsn::StMemImm {
                    imm: key,
                    base: 10,
                    offset: -4,
                    size: MemSize::W,
                },
                BpfInsn::LdMapFd {
                    dst: 1,
                    fd: 1,
                    key_size: 4,
                    value_size: 8,
                    map_type: 0,
                },
                BpfInsn::MovReg { dst: 2, src: 10 },
                BpfInsn::AddImm { dst: 2, imm: -4 },
                BpfInsn::Call { imm: 1 },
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
                exit(0),
                BpfInsn::MovImm { dst: 0, imm: 0 },
                exit(0),
            ]
        };
        let mut input = base();
        input
            .map_values
            .insert((1, 0), vec![9, 0, 0, 0, 0, 0, 0, 0]);
        // ARRAY lookup with an in-range key (0 < max_entries=2) always hits:
        // `array_map_lookup_elem()` fails only for an out-of-range index and
        // the verifier elides PTR_MAYBE_NULL (`can_elide_value_nullness`), so
        // the miss bit of the decision channel has no effect.
        let out = run(&prog(0), &input);
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(9));
        input.decisions = vec![1];
        let out = run(&prog(0), &input);
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(9));
        // an out-of-range key (2 >= max_entries) is the only way an ARRAY
        // lookup returns NULL: the program takes the null branch.
        let out = run(&prog(2), &input);
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert_eq!(out.trace.retval, Some(0));
    }

    #[test]
    fn search_finds_map_oob_via_ctx_boundary() {
        // r2 = *(u32 *)(r1 + 0)  (attacker-controlled ctx field)
        // r3 = map_value(fd 1, 0); r3 += r2; r0 = *(u64 *)(r3 + 0); exit
        let prog = vec![
            BpfInsn::LdMem {
                dst: 2,
                base: 1,
                offset: 0,
                size: MemSize::W,
                sign_extend: false,
            },
            BpfInsn::LdMapValue {
                dst: 3,
                fd: 1,
                offset: 0,
                key_size: 4,
                value_size: 8,
            },
            BpfInsn::AddReg { dst: 3, src: 2 },
            BpfInsn::LdMem {
                dst: 0,
                base: 3,
                offset: 0,
                size: MemSize::DW,
                sign_extend: false,
            },
            exit(0),
        ];
        let config = cfg();
        // baseline ctx[0..4] = 0 is clean
        let base_out = run_runtime(&prog, &config, &RuntimeInput::baseline(&config));
        assert!(matches!(base_out.status, RuntimeStatus::Clean));
        let res = search_runtime(&prog, &config, &SearchConfig::default());
        let v = res
            .violation()
            .expect("search must find the ctx-driven OOB");
        assert_eq!(v.class, GapClass::G2);
        assert!(res.violating_input.is_some());
        assert!(res.inputs_tried > 1);
    }

    #[test]
    fn classification_matrix() {
        let violation = RuntimeOutcome {
            status: RuntimeStatus::Violation(Violation::new(
                0,
                "x".into(),
                GapClass::G1,
                "stack",
                0,
                8,
                "d",
            )),
            trace: Default::default(),
        };
        let clean = RuntimeOutcome {
            status: RuntimeStatus::Clean,
            trace: Default::default(),
        };
        assert_eq!(
            classify_gap(KernelVerdict::Accept, &violation),
            GapVerdict::SoundnessGap
        );
        assert_eq!(
            classify_gap(KernelVerdict::Skipped, &violation),
            GapVerdict::ModelOnlyViolation
        );
        assert_eq!(
            classify_gap(KernelVerdict::Accept, &clean),
            GapVerdict::NoGapFound
        );
        assert_eq!(
            classify_gap(KernelVerdict::Reject, &clean),
            GapVerdict::KernelRejectSafe
        );
    }

    #[test]
    fn privileged_pointer_return_and_mov32_pointer_are_clean() {
        // w0 = r10; exit  — kernel ACCEPT under allow_ptr_leaks, REJECT unpriv
        let prog = vec![BpfInsn::Mov32Reg { dst: 0, src: 10 }, exit(0)];
        let out = run(&prog, &base());
        assert_eq!(
            out.violation().expect("unpriv partial copy").class,
            GapClass::G3
        );
        let mut privileged = cfg();
        privileged.privileged = true;
        let out = run_runtime(&prog, &privileged, &RuntimeInput::baseline(&privileged));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );

        // r0 = r1 (ctx pointer); exit — privileged allows returning a pointer
        let prog = vec![BpfInsn::MovReg { dst: 0, src: 1 }, exit(0)];
        let out = run_runtime(&prog, &privileged, &RuntimeInput::baseline(&privileged));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        let out = run(&prog, &base());
        assert_eq!(
            out.violation().expect("unpriv pointer return").class,
            GapClass::G3
        );
    }

    #[test]
    fn privileged_cmpxchg_preserves_old_pointer_value() {
        // r0 = r10-8; *(u64 *)(r10-8) = r0; r1 = 0;
        // cmpxchg(*(u64 *)(r10-8), r0, r1);  // matches, r0 = old pointer
        // r1 = *(u64 *)(r0 + 0);             // derefs old pointer, valid
        // r0 = 0; exit
        let prog = vec![
            BpfInsn::MovReg { dst: 0, src: 10 },
            BpfInsn::AddImm { dst: 0, imm: -8 },
            BpfInsn::StMem {
                src: 0,
                base: 10,
                offset: -8,
                size: MemSize::DW,
            },
            BpfInsn::MovImm { dst: 1, imm: 0 },
            BpfInsn::Atomic {
                dst: 10,
                src: 1,
                offset: -8,
                size: MemSize::DW,
                op: crate::insn::AtomicOp::Cmpxchg,
                fetch: false,
            },
            BpfInsn::LdMem {
                dst: 1,
                base: 0,
                offset: 0,
                size: MemSize::DW,
                sign_extend: false,
            },
            BpfInsn::MovImm { dst: 0, imm: 0 },
            exit(0),
        ];
        let mut privileged = cfg();
        privileged.privileged = true;
        let out = run_runtime(&prog, &privileged, &RuntimeInput::baseline(&privileged));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        let out = run(&prog, &base());
        assert_eq!(
            out.violation().expect("unpriv pointer leak").class,
            GapClass::G3
        );
    }

    #[test]
    fn ctx_store_is_writable_and_unknown_map_fd_is_unsupported() {
        // *(u32 *)(r1 + 48) = 0; exit — cb[0] is writable for the
        // default socket_filter context
        let prog = vec![
            BpfInsn::StMemImm {
                imm: 0,
                base: 1,
                offset: 48,
                size: MemSize::W,
            },
            BpfInsn::MovImm { dst: 0, imm: 0 },
            exit(0),
        ];
        let out = run(&prog, &base());
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        // read-only field (mark for socket_filter): kernel wording
        let prog = vec![
            BpfInsn::StMemImm {
                imm: 0,
                base: 1,
                offset: 8,
                size: MemSize::W,
            },
            BpfInsn::MovImm { dst: 0, imm: 0 },
            exit(0),
        ];
        let out = run(&prog, &base());
        let v = out.violation().expect("read-only ctx store");
        assert!(
            v.detail.contains("invalid bpf_context access off=8 size=4"),
            "{}",
            v.detail
        );
        // unaligned cb store: check_ptr_alignment wording
        let prog = vec![
            BpfInsn::StMemImm {
                imm: 0,
                base: 1,
                offset: 49,
                size: MemSize::H,
            },
            BpfInsn::MovImm { dst: 0, imm: 0 },
            exit(0),
        ];
        let out = run(&prog, &base());
        let v = out.violation().expect("misaligned ctx store");
        assert!(
            v.detail.contains("misaligned context access off=49 size=2"),
            "{}",
            v.detail
        );
        // pointer source: allowed for a writable field under the
        // privileged model (allow_ptr_leaks), rejected otherwise
        let prog = vec![
            BpfInsn::StMem {
                src: 1,
                base: 1,
                offset: 48,
                size: MemSize::W,
            },
            BpfInsn::MovImm { dst: 0, imm: 0 },
            exit(0),
        ];
        let out = run(&prog, &base());
        let v = out.violation().expect("unpriv pointer leak into ctx");
        assert!(
            v.detail.contains("pointer leaks addr into ctx"),
            "{}",
            v.detail
        );
        let mut privileged = cfg();
        privileged.privileged = true;
        let out = run_runtime(&prog, &privileged, &RuntimeInput::baseline(&privileged));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );

        // map value pointer with fd 99 when no metadata is loaded
        let prog = vec![
            BpfInsn::LdMapValue {
                dst: 1,
                fd: 99,
                offset: 0,
                key_size: 4,
                value_size: 8,
            },
            BpfInsn::LdMem {
                dst: 0,
                base: 1,
                offset: 0,
                size: MemSize::DW,
                sign_extend: false,
            },
            exit(0),
        ];
        let out = run(&prog, &base());
        assert!(
            matches!(out.status, RuntimeStatus::Unsupported { .. }),
            "{:?}",
            out.status
        );
    }

    #[test]
    fn record_register_values_is_opt_in_and_captures_pre_state() {
        let prog = vec![
            BpfInsn::MovReg { dst: 2, src: 1 },
            BpfInsn::MovImm { dst: 0, imm: 0 },
            exit(0),
        ];
        let mut config = cfg();
        let out = run_runtime(&prog, &config, &RuntimeInput::baseline(&config));
        assert!(
            matches!(out.status, RuntimeStatus::Clean),
            "{:?}",
            out.status
        );
        assert!(out.trace.register_values.is_empty());

        config.record_register_values = true;
        let out = run_runtime(&prog, &config, &RuntimeInput::baseline(&config));
        assert!(matches!(out.status, RuntimeStatus::Clean));
        let obs = out.trace.register_values.get(&(0, 1)).expect("r1 at pc 0");
        assert!(obs.contains(&RegObservation::Ptr {
            kind: "ctx".into(),
            offset: 0
        }));
        let obs10 = out
            .trace
            .register_values
            .get(&(0, 10))
            .expect("r10 at pc 0");
        assert!(obs10.contains(&RegObservation::Ptr {
            kind: "fp".into(),
            offset: 0
        }));
        // r2 is uninitialized at pc 0 -> not recorded
        assert!(!out.trace.register_values.contains_key(&(0, 2)));
        // at pc 1, r2 carries the ctx pointer
        let obs2 = out.trace.register_values.get(&(1, 2)).expect("r2 at pc 1");
        assert!(obs2.contains(&RegObservation::Ptr {
            kind: "ctx".into(),
            offset: 0
        }));
    }

    fn correlated_branch_prog() -> Vec<BpfInsn> {
        // if ctx0 == 0x42 and ctx8 == ctx0 + 13 then load at map_value + ctx8
        // (ctx8 = 79 > value_size 8 -> G2). Neither 0x42 nor 0x4f is in the
        // boundary/pair tables, so only correlated solving can reach it.
        vec![
            BpfInsn::LdMem {
                dst: 2,
                base: 1,
                offset: 0,
                size: MemSize::W,
                sign_extend: false,
            },
            BpfInsn::LdMem {
                dst: 3,
                base: 1,
                offset: 8,
                size: MemSize::W,
                sign_extend: false,
            },
            BpfInsn::MovReg { dst: 4, src: 2 },
            BpfInsn::AddImm { dst: 4, imm: 13 },
            BpfInsn::JneImm {
                dst: 2,
                imm: 0x42,
                offset: 4,
            },
            BpfInsn::Jne {
                dst: 3,
                src: 4,
                offset: 3,
            },
            BpfInsn::LdMapValue {
                dst: 5,
                fd: 1,
                offset: 0,
                key_size: 4,
                value_size: 8,
            },
            BpfInsn::AddReg { dst: 5, src: 3 },
            BpfInsn::LdMem {
                dst: 0,
                base: 5,
                offset: 0,
                size: MemSize::DW,
                sign_extend: false,
            },
            BpfInsn::MovImm { dst: 0, imm: 0 },
            exit(0),
        ]
    }

    #[test]
    fn keyed_channels_override_legacy_cursor_by_call_site() {
        // call helper 5 (unknown scalar) twice at different pcs: r0 = h1 + h2.
        let prog = vec![
            BpfInsn::Call { imm: 5 },
            BpfInsn::MovReg { dst: 6, src: 0 },
            BpfInsn::Call { imm: 5 },
            BpfInsn::AddReg { dst: 6, src: 0 },
            BpfInsn::MovReg { dst: 0, src: 6 },
            exit(0),
        ];
        let config = cfg();
        let mut input = RuntimeInput::baseline(&config);
        input.helper_scalars = vec![10, 20];
        let out = run_runtime(&prog, &config, &input);
        assert_eq!(out.trace.retval, Some(30));
        assert_eq!(out.trace.helper_calls, vec![(0, 5), (2, 5)]);
        // keyed value at the second call site overrides legacy index 1 only.
        input.set_helper_scalar(2, 0, 99);
        let out = run_runtime(&prog, &config, &input);
        assert_eq!(out.trace.retval, Some(109));
        // keyed value at the first call site overrides legacy index 0.
        input.set_helper_scalar(0, 0, 7);
        let out = run_runtime(&prog, &config, &input);
        assert_eq!(out.trace.retval, Some(106));
        assert_eq!(
            input
                .resolve_helper_scalar(2, 0, 1)
                .map(|r| (r.value, r.source)),
            Some((99, ChannelSource::Keyed))
        );
        assert_eq!(
            input
                .resolve_helper_scalar(9, 0, 1)
                .map(|r| (r.value, r.source)),
            Some((20, ChannelSource::Legacy))
        );
    }

    #[test]
    fn branch_constraints_record_operands_and_input_dependencies() {
        let prog = correlated_branch_prog();
        let config = RuntimeConfig {
            record_branch_constraints: true,
            ..cfg()
        };
        let out = run_runtime(&prog, &config, &RuntimeInput::baseline(&config));
        assert!(matches!(out.status, RuntimeStatus::Clean));
        assert!(!out.trace.branch_constraints.is_empty());
        let first = &out.trace.branch_constraints[0];
        assert_eq!(first.pc, 4);
        assert_eq!(first.op, BranchOp::Ne);
        assert!(first.taken);
        assert!(first.dst_inputs.contains(&InputVar::CtxByte { off: 0 }));
    }

    #[test]
    fn concolic_search_solves_multi_field_correlation() {
        let prog = correlated_branch_prog();
        let config = cfg();
        // Boundary enumeration alone (no concolic, no mutation) misses it.
        let naive = SearchConfig {
            concolic: false,
            fuzz_iters: 0,
            ..SearchConfig::default()
        };
        let naive_res = search_runtime(&prog, &config, &naive);
        assert!(naive_res.violation().is_none());

        let res = search_runtime(&prog, &config, &SearchConfig::default());
        let violation = res
            .violation()
            .expect("concolic search must find correlation");
        assert_eq!(violation.class, GapClass::G2);
        let input = res.violating_input.expect("violating input");
        assert_eq!(&input.ctx[0..4], &0x42u32.to_le_bytes());
        assert_eq!(&input.ctx[8..12], &0x4fu32.to_le_bytes());

        // Determinism: the same seed/config reproduces the same witness.
        let again = search_runtime(&prog, &config, &SearchConfig::default());
        assert_eq!(again.inputs_tried, res.inputs_tried);
        assert_eq!(again.violating_input, Some(input));
    }

    #[test]
    fn concolic_branch_guided_fallback_without_smt() {
        let prog = correlated_branch_prog();
        let config = cfg();
        let search = SearchConfig {
            use_smt: false,
            fuzz_iters: 0,
            ..SearchConfig::default()
        };
        let res = search_runtime(&prog, &config, &search);
        assert_eq!(
            res.violation().map(|v| v.class),
            Some(GapClass::G2),
            "algebraic branch-distance fallback must still explore"
        );
    }

    #[test]
    fn concolic_solves_alu32_truncation_with_signed_compare() {
        // r2 = ctx0; r2 +=32 1; if (s32)r2 < 100 goto clean;
        // else map_value + r2 load -> OOB when r2 >= 100.
        let prog = vec![
            BpfInsn::LdMem {
                dst: 2,
                base: 1,
                offset: 0,
                size: MemSize::W,
                sign_extend: false,
            },
            BpfInsn::Add32Imm { dst: 2, imm: 1 },
            BpfInsn::JsltImm {
                dst: 2,
                imm: 100,
                offset: 4,
            },
            BpfInsn::LdMapValue {
                dst: 3,
                fd: 1,
                offset: 0,
                key_size: 4,
                value_size: 8,
            },
            BpfInsn::AddReg { dst: 3, src: 2 },
            BpfInsn::LdMem {
                dst: 0,
                base: 3,
                offset: 0,
                size: MemSize::DW,
                sign_extend: false,
            },
            BpfInsn::MovImm { dst: 0, imm: 0 },
            BpfInsn::MovImm { dst: 0, imm: 0 },
            exit(0),
        ];
        let config = cfg();
        let res = search_runtime(&prog, &config, &SearchConfig::default());
        assert_eq!(
            res.violation().map(|v| v.class),
            Some(GapClass::G2),
            "SMT must invert Add32 + signed comparison"
        );
        let input = res.violating_input.expect("input");
        let loaded = u32::from_le_bytes(input.ctx[0..4].try_into().unwrap());
        assert!((loaded.wrapping_add(1) as u64) >= 100, "loaded={loaded:#x}");
    }
}

#[cfg(test)]
mod oracle_tests {
    use super::*;
    use crate::diff::SideVerdict;
    use crate::fuzz::oracle::{Finding, classify_with_runtime, runtime_side};

    fn violation_outcome() -> RuntimeOutcome {
        RuntimeOutcome {
            status: RuntimeStatus::Violation(Violation::new(
                1,
                "x".into(),
                GapClass::G2,
                "packet",
                0,
                1,
                "oob",
            )),
            trace: Default::default(),
        }
    }

    #[test]
    fn runtime_axis_folds_into_oracle_findings() {
        let out = violation_outcome();
        assert_eq!(
            runtime_side(&out),
            crate::fuzz::oracle::RuntimeSide::Violation
        );
        // kernel ACCEPT + runtime violation -> verifier-runtime-gap
        assert_eq!(
            classify_with_runtime(Finding::Agree, &SideVerdict::Accept, &out),
            Finding::VerifierRuntimeGap
        );
        assert!(Finding::VerifierRuntimeGap.is_finding());
        assert_eq!(Finding::VerifierRuntimeGap.name(), "verifier-runtime-gap");
        // kernel REJECT or SKIPPED never promotes to the soundness finding
        let reject = SideVerdict::Reject {
            category: crate::klog::ReasonCategory::Other,
        };
        assert_eq!(
            classify_with_runtime(Finding::Agree, &reject, &out),
            Finding::Agree
        );
        assert_eq!(
            classify_with_runtime(
                Finding::KernelOverstrictCandidate,
                &SideVerdict::Accept,
                &out
            ),
            Finding::VerifierRuntimeGap
        );
        let clean = RuntimeOutcome {
            status: RuntimeStatus::Clean,
            trace: Default::default(),
        };
        assert_eq!(
            classify_with_runtime(Finding::Agree, &SideVerdict::Accept, &clean),
            Finding::Agree
        );
    }
}
