// ── Runtime input generation and coverage-guided search ─────────────────────
//!
//! Search order (plan §3): boundary enumeration over the values the program
//! actually reads (context fields, map payload lanes, helper results, lookup
//! decisions, packet bytes/lengths), then coverage-guided mutation over the
//! input vector. Everything is deterministic from the seed and capped by
//! `max_enum_inputs` / `fuzz_iters`.

use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::time::{Duration, Instant};

use crate::fuzz::prng::SplitMix64;
use crate::helper::{HelperReturn, helper_prototype};
use crate::insn::BpfInsn;
use crate::state::RegState;

use super::exec;
use super::solve::PathTrace;
use super::{
    BranchConstraint, BranchOp, InputVar, MAX_INPUT_CHANNELS, MAX_INPUT_CTX_LEN,
    MAX_INPUT_MAP_VALUE_LEN, MAX_INPUT_PACKET_LEN, RuntimeConfig, RuntimeInput, RuntimeOutcome,
    RuntimeStatus, Violation, run_runtime,
};

/// Search budget and seed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchConfig {
    /// Maximum number of enumeration inputs (after the baseline).
    pub max_enum_inputs: usize,
    /// Coverage-guided mutation iterations after enumeration.
    pub fuzz_iters: usize,
    pub seed: u64,
    /// Enable concolic / branch-constraint-guided search.
    pub concolic: bool,
    /// Use z3 solving when the `smt` feature is compiled in.
    pub use_smt: bool,
    /// Maximum solver / constraint-guided queries in the concolic phase.
    pub max_smt_queries: usize,
    /// Maximum number of structured enumeration candidates collected per
    /// round (before deduplication). Bounds candidate-list construction on
    /// programs with many observed accesses or large constant dictionaries.
    pub max_candidates: usize,
    /// Wall-clock budget for this search call (`None` = unlimited). Checked
    /// inside candidate construction and before every candidate execution so
    /// a single large candidate list or slow candidate cannot overrun it.
    pub time_budget: Option<Duration>,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            max_enum_inputs: 512,
            fuzz_iters: 2000,
            seed: 0x9E37_79B9_7F4A_7C15,
            concolic: true,
            use_smt: true,
            max_smt_queries: 128,
            max_candidates: 4096,
            time_budget: None,
        }
    }
}

/// Result of a runtime search.
#[derive(Debug, Clone)]
pub struct SearchResult {
    /// Outcome of the run that produced the violation, or the baseline/last
    /// informative outcome when no violation was found.
    pub outcome: RuntimeOutcome,
    /// Number of deterministic executions performed.
    pub inputs_tried: usize,
    /// The input that triggered the violation, if any.
    pub violating_input: Option<RuntimeInput>,
    /// Distinct executed edges observed across all inputs.
    pub edges_seen: usize,
    /// Distinct pcs observed across all inputs.
    pub pcs_seen: usize,
}

impl SearchResult {
    pub fn violation(&self) -> Option<&Violation> {
        self.outcome.violation()
    }
}

const BOUNDARIES_64: [u64; 16] = [
    0,
    1,
    2,
    0x7fff_ffff,
    0x8000_0000,
    0xffff_ffff,
    0x1_0000_0000,
    0x7fff_ffff_ffff_ffff,
    0x8000_0000_0000_0000,
    0xffff_ffff_ffff_ffff,
    0xffff_ffff_ffff_fffe,
    0x100,
    0x200,
    0x1000,
    0xffff_fff0,
    0x4000_0000,
];

fn boundary_values(width: usize) -> Vec<u64> {
    let mut out = Vec::new();
    for v in BOUNDARIES_64 {
        let truncated = match width {
            1 => v as u8 as u64,
            2 => v as u16 as u64,
            4 => v as u32 as u64,
            _ => v,
        };
        if !out.contains(&truncated) {
            out.push(truncated);
        }
    }
    out
}

/// Extract a bounded dictionary of program immediate constants. These are
/// common magic/sentinel/offset values and are combined with the static
/// boundary tables during enumeration.
fn program_dictionary(prog: &[BpfInsn]) -> Vec<u64> {
    let mut out = Vec::new();
    let mut push = |value: u64| {
        if value != 0 && out.len() < 128 && !out.contains(&value) {
            out.push(value);
        }
    };
    for insn in prog {
        let value = match insn {
            BpfInsn::MovImm { imm, .. }
            | BpfInsn::Mov32Imm { imm, .. }
            | BpfInsn::MulImm { imm, .. }
            | BpfInsn::DivImm { imm, .. }
            | BpfInsn::ModImm { imm, .. }
            | BpfInsn::Mul32Imm { imm, .. }
            | BpfInsn::Div32Imm { imm, .. }
            | BpfInsn::Mod32Imm { imm, .. }
            | BpfInsn::AddImm { imm, .. }
            | BpfInsn::SubImm { imm, .. }
            | BpfInsn::AndImm { imm, .. }
            | BpfInsn::OrImm { imm, .. }
            | BpfInsn::XorImm { imm, .. }
            | BpfInsn::LshImm { imm, .. }
            | BpfInsn::RshImm { imm, .. }
            | BpfInsn::ArshImm { imm, .. }
            | BpfInsn::Add32Imm { imm, .. }
            | BpfInsn::Sub32Imm { imm, .. }
            | BpfInsn::And32Imm { imm, .. }
            | BpfInsn::Or32Imm { imm, .. }
            | BpfInsn::Xor32Imm { imm, .. }
            | BpfInsn::Lsh32Imm { imm, .. }
            | BpfInsn::Rsh32Imm { imm, .. }
            | BpfInsn::Arsh32Imm { imm, .. }
            | BpfInsn::StMemImm { imm, .. }
            | BpfInsn::JeqImm { imm, .. }
            | BpfInsn::JneImm { imm, .. }
            | BpfInsn::JgtImm { imm, .. }
            | BpfInsn::JgeImm { imm, .. }
            | BpfInsn::JltImm { imm, .. }
            | BpfInsn::JleImm { imm, .. }
            | BpfInsn::JsgtImm { imm, .. }
            | BpfInsn::JsgeImm { imm, .. }
            | BpfInsn::JsltImm { imm, .. }
            | BpfInsn::JsleImm { imm, .. }
            | BpfInsn::JsetImm { imm, .. }
            | BpfInsn::LdAbs { imm, .. }
            | BpfInsn::LdInd { imm, .. } => Some(*imm as i64 as u64),
            BpfInsn::LdImm64 { imm, .. } => Some(*imm),
            BpfInsn::Jmp32 { imm, .. } => imm.map(|v| v as i64 as u64),
            _ => None,
        };
        if let Some(value) = value {
            push(value);
            push(value as u32 as u64);
        }
    }
    out
}

/// Upper bound on `lane_values` (static boundaries plus dictionary values).
/// Keeps per-access enumeration bounded even on programs with a large
/// constant dictionary.
const MAX_LANE_VALUES: usize = 64;

/// Upper bound on distinct observed access entries retained per kind (ctx,
/// map, packet, helper calls). Keeps runner state and enumeration bounded on
/// programs whose traces touch a huge number of distinct offsets.
const MAX_OBSERVED_ACCESSES: usize = 4096;

fn lane_values(width: usize, dictionary: &[u64]) -> Vec<u64> {
    let mask = |v: u64| match width {
        1 => v as u8 as u64,
        2 => v as u16 as u64,
        4 => v as u32 as u64,
        _ => v,
    };
    let mut out = boundary_values(width);
    for v in dictionary {
        if out.len() >= MAX_LANE_VALUES {
            break;
        }
        let v = mask(*v);
        if !out.contains(&v) {
            out.push(v);
        }
    }
    out
}

/// Hard cap on distinct concolic inputs remembered per search (#215). The
/// seen set stores 64-bit structural hashes rather than full `RuntimeInput`
/// copies, so its memory stays bounded even if `max_smt_queries` is raised.
const MAX_CONCOLIC_SEEN: usize = 1024;

/// Deterministic structural hash of an input for the concolic seen set (#215).
fn input_hash(inp: &RuntimeInput) -> u64 {
    let mut hasher = DefaultHasher::new();
    inp.hash(&mut hasher);
    hasher.finish()
}

/// Monotonic wall-clock budget shared across one `search_runtime` call.
#[derive(Debug, Clone, Copy)]
struct SearchClock {
    start: Instant,
    budget: Option<Duration>,
}

impl SearchClock {
    fn new(budget: Option<Duration>) -> Self {
        Self {
            start: Instant::now(),
            budget,
        }
    }

    /// True once the optional wall-clock budget is spent. With no budget
    /// this never reads the clock.
    fn expired(&self) -> bool {
        match self.budget {
            Some(budget) => self.start.elapsed() >= budget,
            None => false,
        }
    }
}

/// Whether the helper's R0 is an attacker-selectable scalar input
/// channel. `bpf_get_smp_processor_id` (helper 8) is a bounded channel
/// only when more than one CPU is modeled (#203): with `nr_cpu_ids == 1`
/// the return is the constant 0 and no channel exists.
fn helper_unknown_scalar(id: i32, nr_cpu_ids: u32) -> bool {
    match helper_prototype(id) {
        Some(proto) => match proto.return_type {
            HelperReturn::Fixed(RegState::Scalar(b)) => !b.is_constant(),
            HelperReturn::CpuId => nr_cpu_ids > 1,
            _ => false,
        },
        None => false,
    }
}

fn helper_uses_decision(id: i32) -> bool {
    matches!(id, 1 | 2 | 3 | 131)
}

struct Runner<'a> {
    prog: &'a [BpfInsn],
    cfg: &'a RuntimeConfig,
    tried: usize,
    seen_edges: BTreeSet<(u32, u32)>,
    seen_pcs: BTreeSet<u32>,
    obs_ctx: BTreeSet<(i32, u32)>,
    obs_map: BTreeSet<(u32, u64, i64, u32)>,
    obs_packet: BTreeSet<(i64, u32)>,
    obs_helpers: Vec<(u32, i32)>,
    obs_helper_set: BTreeSet<(u32, i32)>,
    obs_branches: Vec<BranchConstraint>,
    corpus: Vec<RuntimeInput>,
    last_outcome: Option<RuntimeOutcome>,
}

enum RunResult {
    Violation(Box<(Violation, RuntimeInput)>),
    Continue,
}
/// One observed input lane for multi-lane pair enumeration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Lane {
    Ctx {
        off: i32,
        width: u32,
    },
    Map {
        fd: u32,
        index: u64,
        off: i64,
        width: u32,
    },
    Packet {
        off: i64,
        width: u32,
    },
    HelperScalar {
        pc: u32,
        ordinal: u32,
    },
    Decision {
        pc: u32,
        ordinal: u32,
    },
}

const PAIR_VALUES: [u64; 10] = [
    0,
    1,
    2,
    0x7fff_ffff,
    0x8000_0000,
    0xffff_ffff,
    0x7fff_ffff_ffff_ffff,
    0x8000_0000_0000_0000,
    0xffff_ffff_ffff_ffff,
    0x100,
];

fn write_lane(inp: &mut RuntimeInput, cfg: &RuntimeConfig, lane: Lane, value: u64) -> bool {
    match lane {
        Lane::Ctx { off, width } => {
            if off < 0 || width == 0 || width > 8 {
                return false;
            }
            inp.write_ctx_le(off as usize, width as usize, value)
        }
        Lane::Map {
            fd,
            index,
            off,
            width,
        } => {
            if off < 0 || width == 0 || width > 8 {
                return false;
            }
            let vsize = cfg
                .maps
                .get(&fd)
                .map(|m| m.value_size as usize)
                .unwrap_or(0);
            inp.write_map_le(fd, index, off as usize, width as usize, value, vsize)
        }
        Lane::Packet { off, width } => {
            if off < 0 || width == 0 || width > 8 {
                return false;
            }
            let off = off as usize;
            let width = width as usize;
            if off > inp.packet.len() || width > inp.packet.len() - off {
                return false;
            }
            inp.write_packet_le(off, width, value)
        }
        Lane::HelperScalar { pc, ordinal } => inp.try_set_helper_scalar(pc, ordinal, value),
        Lane::Decision { pc, ordinal } => inp.try_set_decision(pc, ordinal, value),
    }
}

fn observed_lanes(runner: &Runner<'_>) -> Vec<Lane> {
    let mut lanes = Vec::new();
    for (off, width) in &runner.obs_ctx {
        lanes.push(Lane::Ctx {
            off: *off,
            width: *width,
        });
    }
    for (fd, index, off, width) in &runner.obs_map {
        lanes.push(Lane::Map {
            fd: *fd,
            index: *index,
            off: *off,
            width: *width,
        });
    }
    for (off, width) in &runner.obs_packet {
        lanes.push(Lane::Packet {
            off: *off,
            width: *width,
        });
    }
    let mut scalar_ordinals: BTreeMap<u32, u32> = BTreeMap::new();
    let mut decision_ordinals: BTreeMap<u32, u32> = BTreeMap::new();
    for (pc, id) in &runner.obs_helpers {
        if helper_uses_decision(*id) {
            let ordinal = decision_ordinals.entry(*pc).or_insert(0);
            lanes.push(Lane::Decision {
                pc: *pc,
                ordinal: *ordinal,
            });
            *ordinal += 1;
        }
        if helper_unknown_scalar(*id, runner.cfg.nr_cpu_ids) {
            let ordinal = scalar_ordinals.entry(*pc).or_insert(0);
            lanes.push(Lane::HelperScalar {
                pc: *pc,
                ordinal: *ordinal,
            });
            *ordinal += 1;
        }
    }
    lanes.sort();
    lanes.dedup();
    lanes.truncate(16);
    lanes
}

fn push_pair_candidates(
    candidates: &mut Vec<RuntimeInput>,
    base: &RuntimeInput,
    cfg: &RuntimeConfig,
    lanes: &[Lane],
    dictionary: &[u64],
    cap: usize,
    clock: &SearchClock,
) {
    let extras: Vec<u64> = dictionary.iter().copied().take(8).collect();
    for i in 0..lanes.len() {
        for j in (i + 1)..lanes.len() {
            for value in PAIR_VALUES.iter().copied().chain(extras.iter().copied()) {
                let pairs = [
                    (value, value),
                    (value, value.wrapping_add(1)),
                    (value, value.wrapping_add(8)),
                    (value, !value),
                ];
                for (a, b) in pairs {
                    if candidates.len() >= cap || clock.expired() {
                        return;
                    }
                    let mut inp = base.clone();
                    let first = write_lane(&mut inp, cfg, lanes[i], a);
                    let second = write_lane(&mut inp, cfg, lanes[j], b);
                    if first && second {
                        candidates.push(inp);
                    }
                }
            }
        }
    }
}

/// Write a 64-bit value into the input variables of one branch operand.
fn apply_operand_value(
    inp: &mut RuntimeInput,
    cfg: &RuntimeConfig,
    vars: &BTreeSet<InputVar>,
    value: u64,
) -> bool {
    if vars.is_empty() {
        return false;
    }
    let ctx: Vec<i32> = vars
        .iter()
        .filter_map(|v| match v {
            InputVar::CtxByte { off } => Some(*off),
            _ => None,
        })
        .collect();
    if ctx.len() == vars.len() {
        let Some(min) = ctx.iter().min() else {
            return false;
        };
        let Some(max) = ctx.iter().max() else {
            return false;
        };
        let width = (*max - *min + 1) as usize;
        if width > 8 || ctx.len() != width || *min < 0 {
            return false;
        }
        return inp.write_ctx_le(*min as usize, width, value);
    }
    let packet: Vec<i64> = vars
        .iter()
        .filter_map(|v| match v {
            InputVar::PacketByte { off } => Some(*off),
            _ => None,
        })
        .collect();
    if packet.len() == vars.len() {
        let Some(min) = packet.iter().min() else {
            return false;
        };
        let Some(max) = packet.iter().max() else {
            return false;
        };
        let width = (*max - *min + 1) as usize;
        if width > 8 || packet.len() != width || *min < 0 {
            return false;
        }
        let start = *min as usize;
        if start > inp.packet.len() || width > inp.packet.len() - start {
            return false;
        }
        return inp.write_packet_le(start, width, value);
    }
    let map: Vec<(u32, u64, i64)> = vars
        .iter()
        .filter_map(|v| match v {
            InputVar::MapByte { fd, index, off } => Some((*fd, *index, *off)),
            _ => None,
        })
        .collect();
    if map.len() == vars.len() {
        let (fd, index) = (map[0].0, map[0].1);
        if map.iter().any(|(f, i, _)| *f != fd || *i != index) {
            return false;
        }
        let Some(min) = map.iter().map(|(_, _, off)| *off).min() else {
            return false;
        };
        let Some(max) = map.iter().map(|(_, _, off)| *off).max() else {
            return false;
        };
        let width = (max - min + 1) as usize;
        if width > 8 || map.len() != width || min < 0 {
            return false;
        }
        let vsize = cfg
            .maps
            .get(&fd)
            .map(|m| m.value_size as usize)
            .unwrap_or(0);
        if min < 0 || width > vsize || min as usize > vsize - width {
            return false;
        }
        return inp.write_map_le(fd, index, min as usize, width, value, vsize);
    }
    if vars.len() == 1 {
        match vars.iter().next().copied() {
            Some(InputVar::HelperScalar { pc, ordinal }) => {
                return inp.try_set_helper_scalar(pc, ordinal, value);
            }
            Some(InputVar::Decision { pc, ordinal }) => {
                return inp.try_set_decision(pc, ordinal, value);
            }
            _ => {}
        }
    }
    false
}

fn branch_target_values(op: BranchOp, other: u64, want_taken: bool) -> Vec<u64> {
    match op {
        BranchOp::Eq => {
            if want_taken {
                vec![other]
            } else {
                vec![other.wrapping_add(1), other ^ 1]
            }
        }
        BranchOp::Ne => {
            if want_taken {
                vec![other.wrapping_add(1), other ^ 1]
            } else {
                vec![other]
            }
        }
        BranchOp::Gt | BranchOp::Sgt => {
            if want_taken {
                vec![other.wrapping_add(1)]
            } else {
                vec![other, other.wrapping_sub(1)]
            }
        }
        BranchOp::Ge | BranchOp::Sge => {
            if want_taken {
                vec![other]
            } else {
                vec![other.wrapping_sub(1)]
            }
        }
        BranchOp::Lt | BranchOp::Slt => {
            if want_taken {
                vec![other.wrapping_sub(1)]
            } else {
                vec![other]
            }
        }
        BranchOp::Le | BranchOp::Sle => {
            if want_taken {
                vec![other]
            } else {
                vec![other.wrapping_add(1)]
            }
        }
        BranchOp::Set => {
            if want_taken {
                vec![other | 1, !other]
            } else {
                vec![0]
            }
        }
    }
}

/// Deterministic algebraic branch-distance candidates: steer one operand's
/// input variables to the boundary/neighbour values of the other operand.
fn branch_guided_candidates(
    constraints: &[BranchConstraint],
    template: &RuntimeInput,
    cfg: &RuntimeConfig,
    limit: usize,
) -> Vec<RuntimeInput> {
    let mut out = Vec::new();
    for branch in constraints {
        for (vars, other) in [
            (&branch.dst_inputs, branch.src_value),
            (&branch.src_inputs, branch.dst_value),
        ] {
            if vars.is_empty() {
                continue;
            }
            for value in branch_target_values(branch.op, other, !branch.taken) {
                if out.len() >= limit.max(1) {
                    return out;
                }
                let mut inp = template.clone();
                if apply_operand_value(&mut inp, cfg, vars, value) {
                    out.push(inp);
                }
            }
        }
    }
    out
}

fn mutate_branch(
    inp: &mut RuntimeInput,
    cfg: &RuntimeConfig,
    runner: &Runner<'_>,
    rng: &mut SplitMix64,
) -> bool {
    if runner.obs_branches.is_empty() {
        return false;
    }
    let branch = &runner.obs_branches[rng.below(runner.obs_branches.len() as u64) as usize];
    let use_dst =
        !branch.dst_inputs.is_empty() && (branch.src_inputs.is_empty() || rng.below(2) == 0);
    let (vars, other) = if use_dst {
        (&branch.dst_inputs, branch.src_value)
    } else {
        (&branch.src_inputs, branch.dst_value)
    };
    let targets = branch_target_values(branch.op, other, !branch.taken);
    let value = targets[rng.below(targets.len() as u64) as usize];
    apply_operand_value(inp, cfg, vars, value)
}

impl<'a> Runner<'a> {
    fn new(prog: &'a [BpfInsn], cfg: &'a RuntimeConfig) -> Self {
        Self {
            prog,
            cfg,
            tried: 0,
            seen_edges: BTreeSet::new(),
            seen_pcs: BTreeSet::new(),
            obs_ctx: BTreeSet::new(),
            obs_map: BTreeSet::new(),
            obs_packet: BTreeSet::new(),
            obs_helpers: Vec::new(),
            obs_helper_set: BTreeSet::new(),
            obs_branches: Vec::new(),
            corpus: Vec::new(),
            last_outcome: None,
        }
    }

    fn run(&mut self, input: RuntimeInput) -> RunResult {
        let out = run_runtime(self.prog, self.cfg, &input);
        self.absorb(input, out)
    }

    fn run_symbolic(&mut self, input: RuntimeInput) -> (RunResult, Option<PathTrace>) {
        let (out, path) = exec::run_with_symbolic(self.prog, self.cfg, &input);
        let result = self.absorb(input, out);
        (result, path)
    }

    fn absorb(&mut self, input: RuntimeInput, out: RuntimeOutcome) -> RunResult {
        self.tried += 1;
        let mut interesting = false;
        for edge in &out.trace.edges {
            if self.seen_edges.insert(*edge) {
                interesting = true;
            }
        }
        for pc in &out.trace.pcs {
            self.seen_pcs.insert(*pc);
        }
        for read in &out.trace.ctx_reads {
            if self.obs_ctx.len() >= MAX_OBSERVED_ACCESSES {
                break;
            }
            self.obs_ctx.insert(*read);
        }
        for acc in &out.trace.map_accesses {
            if self.obs_map.len() >= MAX_OBSERVED_ACCESSES {
                break;
            }
            self.obs_map.insert(*acc);
        }
        for acc in &out.trace.packet_accesses {
            if self.obs_packet.len() >= MAX_OBSERVED_ACCESSES {
                break;
            }
            self.obs_packet.insert(*acc);
        }
        for call in &out.trace.helper_calls {
            if self.obs_helpers.len() >= MAX_OBSERVED_ACCESSES {
                break;
            }
            if self.obs_helper_set.insert(*call) {
                self.obs_helpers.push(*call);
            }
        }
        for branch in &out.trace.branch_constraints {
            if self.obs_branches.len() < 256 && !self.obs_branches.contains(branch) {
                self.obs_branches.push(branch.clone());
            }
        }
        match &out.status {
            RuntimeStatus::Violation(v) => {
                let v = v.clone();
                self.last_outcome = Some(out);
                return RunResult::Violation(Box::new((v, input)));
            }
            RuntimeStatus::Clean => {
                if interesting && self.corpus.len() < 256 {
                    self.corpus.push(input);
                }
            }
            RuntimeStatus::Unsupported { .. } | RuntimeStatus::BudgetExceeded => {}
        }
        self.last_outcome = Some(out);
        RunResult::Continue
    }
}

/// Snapshot of the observed input accesses used for structured enumeration.
struct Observations<'a> {
    ctx_reads: &'a [(i32, u32)],
    map_accs: &'a [(u32, u64, i64, u32)],
    packet_accs: &'a [(i64, u32)],
    helper_calls: &'a [(u32, i32)],
}

/// Build the deterministic single-lane enumeration candidate list from the
/// observed accesses. Construction stops at `max_candidates` entries or as
/// soon as the search clock expires, so a program with many observed accesses
/// and a large constant dictionary cannot allocate an unbounded candidate
/// list (each access contributes at most `MAX_LANE_VALUES` values).
fn structured_candidates(
    base: &RuntimeInput,
    cfg: &RuntimeConfig,
    dictionary: &[u64],
    obs: &Observations<'_>,
    max_candidates: usize,
    clock: &SearchClock,
) -> Vec<RuntimeInput> {
    let mut candidates: Vec<RuntimeInput> = Vec::new();
    let full =
        |candidates: &Vec<RuntimeInput>| candidates.len() >= max_candidates || clock.expired();

    // context field lanes
    for (off, width) in obs.ctx_reads {
        if full(&candidates) {
            return candidates;
        }
        if *off < 0 || *width == 0 || *width > 8 {
            continue;
        }
        let off = *off as usize;
        let width = *width as usize;
        // Reject offsets beyond the modelled ctx buffer cap (#215).
        if off >= MAX_INPUT_CTX_LEN || width > MAX_INPUT_CTX_LEN - off {
            continue;
        }
        for value in lane_values(width, dictionary) {
            if full(&candidates) {
                return candidates;
            }
            let mut inp = base.clone();
            if inp.write_ctx_le(off, width, value) {
                candidates.push(inp);
            }
        }
    }
    // map payload lanes
    for (fd, index, off, width) in obs.map_accs {
        if full(&candidates) {
            return candidates;
        }
        if *off < 0 || *width == 0 || *width > 8 {
            continue;
        }
        let vsize = cfg
            .maps
            .get(fd)
            .map(|m| m.value_size as usize)
            .unwrap_or(8)
            .min(MAX_INPUT_MAP_VALUE_LEN);
        let off = *off as usize;
        let width = *width as usize;
        if off >= vsize || width > vsize - off {
            continue;
        }
        for value in lane_values(width, dictionary) {
            if full(&candidates) {
                return candidates;
            }
            let mut inp = base.clone();
            if inp.write_map_le(*fd, *index, off, width, value, vsize) {
                candidates.push(inp);
            }
        }
    }
    // helper scalar results
    let mut scalar_ordinal = 0usize;
    let mut decision_ordinal = 0usize;
    for (_pc, id) in obs.helper_calls {
        if full(&candidates) {
            return candidates;
        }
        if helper_uses_decision(*id) {
            if decision_ordinal < MAX_INPUT_CHANNELS {
                let mut inp = base.clone();
                if inp.try_set_legacy_decision(decision_ordinal, 1) {
                    candidates.push(inp);
                }
            }
            decision_ordinal += 1;
        }
        if helper_unknown_scalar(*id, cfg.nr_cpu_ids) {
            for value in lane_values(8, dictionary) {
                if full(&candidates) {
                    return candidates;
                }
                if scalar_ordinal >= MAX_INPUT_CHANNELS {
                    break;
                }
                let mut inp = base.clone();
                if inp.try_set_legacy_helper_scalar(scalar_ordinal, value) {
                    candidates.push(inp);
                }
            }
            scalar_ordinal += 1;
        }
    }
    // packet lengths and observed packet lanes
    for len in [0usize, 1, 2, 4, 8, 15, 16, 32, 63, 64, 128, 256] {
        if full(&candidates) {
            return candidates;
        }
        let mut inp = base.clone();
        inp.packet.resize(len, 0);
        candidates.push(inp);
    }
    let packet_len = base.packet.len();
    for (off, width) in obs.packet_accs {
        if full(&candidates) {
            return candidates;
        }
        if *off < 0 || *width == 0 || *width > 8 {
            continue;
        }
        let off = *off as usize;
        let width = *width as usize;
        let packet_cap = packet_len.min(MAX_INPUT_PACKET_LEN);
        if off > packet_cap || width > packet_cap - off {
            continue;
        }
        for value in lane_values(width, dictionary) {
            if full(&candidates) {
                return candidates;
            }
            let mut inp = base.clone();
            if inp.write_packet_le(off, width, value) {
                candidates.push(inp);
            }
        }
    }
    // whole-region sweeps (bounded)
    for lane in [0i32, 4, 8, 72, 76, 80, 88, 152, 160] {
        if full(&candidates) {
            return candidates;
        }
        for value in [0u32, 1, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff] {
            if full(&candidates) {
                return candidates;
            }
            let mut inp = base.clone();
            if inp.write_ctx_le(lane as usize, 4, value as u64) {
                candidates.push(inp);
            }
        }
    }
    let ctx_len = cfg.ctx_len.clamp(192, MAX_INPUT_CTX_LEN);
    for pattern in [0x00u8, 0xff] {
        if full(&candidates) {
            return candidates;
        }
        let mut inp = base.clone();
        inp.packet = vec![pattern; 64];
        candidates.push(inp);
        if full(&candidates) {
            return candidates;
        }
        let mut inp = base.clone();
        inp.ctx = vec![pattern; ctx_len];
        candidates.push(inp);
    }
    candidates
}

/// Run the baseline, boundary enumeration and coverage-guided search until a
/// violation is found or the budgets are exhausted.
pub fn search_runtime(
    prog: &[BpfInsn],
    cfg: &RuntimeConfig,
    search: &SearchConfig,
) -> SearchResult {
    let mut runner = Runner::new(prog, cfg);
    let base = RuntimeInput::baseline(cfg);
    let dictionary = program_dictionary(prog);
    let clock = SearchClock::new(search.time_budget);
    let mut symbolic_paths: VecDeque<(RuntimeInput, PathTrace)> = VecDeque::new();

    // 1. baseline (also seeds corpus and observations)
    let baseline_result = if search.concolic {
        let (result, path) = runner.run_symbolic(base.clone());
        if let Some(path) = path
            && path.len() > 0
        {
            symbolic_paths.push_back((base.clone(), path));
        }
        result
    } else {
        runner.run(base.clone())
    };
    if let RunResult::Violation(boxed) = baseline_result {
        let (v, input) = *boxed;
        return finish(runner, Some(v), Some(input));
    }
    if runner.corpus.is_empty() {
        runner.corpus.push(base.clone());
    }

    // 2. structured boundary / multi-lane enumeration over observed inputs
    let mut enum_used = 0usize;
    let mut pair_round_done = false;
    for _round in 0..2 {
        if clock.expired() {
            return finish(runner, None, None);
        }
        // re-read the observations after the previous round
        let ctx_reads: Vec<(i32, u32)> = runner.obs_ctx.iter().copied().collect();
        let map_accs: Vec<(u32, u64, i64, u32)> = runner.obs_map.iter().copied().collect();
        let packet_accs: Vec<(i64, u32)> = runner.obs_packet.iter().copied().collect();
        let helper_calls: Vec<(u32, i32)> = runner.obs_helpers.clone();

        // Correlated two-lane combinations are tried in a dedicated bounded
        // pass first so they cannot be starved by single-lane candidates.
        if !pair_round_done && search.max_enum_inputs > 0 {
            pair_round_done = true;
            let pair_budget = (search.max_enum_inputs / 4).clamp(1, 32);
            let lanes = observed_lanes(&runner);
            let mut pairs = Vec::new();
            push_pair_candidates(
                &mut pairs,
                &base,
                cfg,
                &lanes,
                &dictionary,
                pair_budget,
                &clock,
            );
            pairs.sort();
            pairs.dedup();
            pairs.retain(RuntimeInput::within_input_bounds);
            for candidate in pairs {
                if enum_used >= search.max_enum_inputs || clock.expired() {
                    break;
                }
                if candidate == base {
                    continue;
                }
                enum_used += 1;
                match runner.run(candidate) {
                    RunResult::Violation(boxed) => {
                        let (v, input) = *boxed;
                        return finish(runner, Some(v), Some(input));
                    }
                    RunResult::Continue => {}
                }
            }
            if clock.expired() {
                return finish(runner, None, None);
            }
        }

        let observations = Observations {
            ctx_reads: &ctx_reads,
            map_accs: &map_accs,
            packet_accs: &packet_accs,
            helper_calls: &helper_calls,
        };
        let mut candidates = structured_candidates(
            &base,
            cfg,
            &dictionary,
            &observations,
            search.max_candidates,
            &clock,
        );
        if clock.expired() {
            return finish(runner, None, None);
        }
        // dedup by structural ordering (no debug-string keys)
        candidates.sort();
        candidates.dedup();
        candidates.retain(RuntimeInput::within_input_bounds);
        let before = runner.tried;
        let mut ran = 0usize;
        for candidate in candidates {
            if enum_used >= search.max_enum_inputs || clock.expired() {
                break;
            }
            // skip the baseline itself
            if candidate == base {
                continue;
            }
            enum_used += 1;
            ran += 1;
            match runner.run(candidate) {
                RunResult::Violation(boxed) => {
                    let (v, input) = *boxed;
                    return finish(runner, Some(v), Some(input));
                }
                RunResult::Continue => {}
            }
        }
        if clock.expired() {
            return finish(runner, None, None);
        }
        if enum_used >= search.max_enum_inputs || ran == 0 {
            break;
        }
        // if no new observations were learned in this round, stop after it
        if runner.tried == before && _round > 0 {
            break;
        }
    }

    // 3. concolic / DART: negate one branch at a time, solve with z3 when
    // enabled, and fall back to algebraic branch-distance candidates.
    if search.concolic && search.max_smt_queries > 0 && !clock.expired() {
        let mut queries = 0usize;
        // Structural dedup by 64-bit hash (#215): the seen set never retains
        // full `RuntimeInput` copies and is hard-capped so a pathological
        // program (or a raised --max-smt-queries) cannot grow memory without
        // bound.
        let mut seen: HashSet<u64> = HashSet::new();
        seen.insert(input_hash(&base));
        while let Some((seed_input, path)) = symbolic_paths.pop_front() {
            if queries >= search.max_smt_queries
                || seen.len() >= MAX_CONCOLIC_SEEN
                || clock.expired()
            {
                break;
            }
            let count = path.len();
            for index in (0..count).rev() {
                if queries >= search.max_smt_queries
                    || seen.len() >= MAX_CONCOLIC_SEEN
                    || clock.expired()
                {
                    break;
                }
                queries += 1;
                let solved = if search.use_smt {
                    path.solve_flip(index, &seed_input, cfg)
                } else {
                    None
                };
                let mut candidates: Vec<RuntimeInput> = Vec::new();
                if let Some(candidate) = solved {
                    candidates.push(candidate);
                }
                if candidates.is_empty()
                    && let Some(branch) = path.branch(index)
                {
                    candidates.extend(branch_guided_candidates(
                        std::slice::from_ref(branch),
                        &seed_input,
                        cfg,
                        8,
                    ));
                }
                for candidate in candidates {
                    if clock.expired() || seen.len() >= MAX_CONCOLIC_SEEN {
                        break;
                    }
                    if !candidate.within_input_bounds() {
                        continue;
                    }
                    if !seen.insert(input_hash(&candidate)) {
                        continue;
                    }
                    let (result, next_path) = runner.run_symbolic(candidate.clone());
                    if let RunResult::Violation(boxed) = result {
                        let (v, input) = *boxed;
                        return finish(runner, Some(v), Some(input));
                    }
                    if let Some(next_path) = next_path
                        && next_path.len() > 0
                        && symbolic_paths.len() < 256
                    {
                        symbolic_paths.push_back((candidate, next_path));
                    }
                }
            }
        }
        if clock.expired() {
            return finish(runner, None, None);
        }
    }

    // 4. coverage-guided mutation over the corpus
    let mut rng = SplitMix64::new(search.seed);
    if runner.corpus.is_empty() {
        runner.corpus.push(base.clone());
    }
    for _ in 0..search.fuzz_iters {
        if clock.expired() {
            return finish(runner, None, None);
        }
        let parent_idx = rng.below(runner.corpus.len() as u64) as usize;
        let mut inp = runner.corpus[parent_idx].clone();
        mutate(&mut inp, cfg, &runner, &mut rng);
        match runner.run(inp) {
            RunResult::Violation(boxed) => {
                let (v, input) = *boxed;
                return finish(runner, Some(v), Some(input));
            }
            RunResult::Continue => {}
        }
    }

    finish(runner, None, None)
}

fn mutate(inp: &mut RuntimeInput, cfg: &RuntimeConfig, runner: &Runner<'_>, rng: &mut SplitMix64) {
    let kind = if !runner.obs_branches.is_empty() && rng.below(4) == 0 {
        8
    } else {
        rng.below(8)
    };
    match kind {
        0 => {
            if inp.ctx.is_empty() {
                inp.ctx.resize(cfg.ctx_len.clamp(192, MAX_INPUT_CTX_LEN), 0);
            }
            if !inp.ctx.is_empty() {
                let i = rng.below(inp.ctx.len() as u64) as usize;
                inp.ctx[i] = rng.next() as u8;
            }
        }
        1 => {
            let off = (rng.below((inp.ctx.len() / 4).max(1) as u64) as usize) * 4;
            let value = pick_value(rng);
            let _ = inp.write_ctx_le(off, 4, value);
        }
        2 => {
            let off = (rng.below((inp.ctx.len() / 8).max(1) as u64) as usize) * 8;
            let value = pick_value(rng);
            let _ = inp.write_ctx_le(off, 8, value);
        }
        3 => {
            // map payload lane
            let maps: Vec<(u32, usize)> = cfg
                .maps
                .iter()
                .filter(|(_, m)| m.map_type == crate::env::MapType::Array)
                .map(|(fd, m)| (*fd, (m.value_size as usize).min(MAX_INPUT_MAP_VALUE_LEN)))
                .collect();
            if !maps.is_empty() {
                let (fd, vsize) = maps[(rng.below(maps.len() as u64)) as usize];
                let width = if rng.below(2) == 0 { 4 } else { 8 };
                if width <= vsize {
                    let lanes = (vsize / width).max(1);
                    let off = (rng.below(lanes as u64) as usize) * width;
                    let value = pick_value(rng);
                    let _ = inp.write_map_le(fd, 0, off, width, value, vsize);
                }
            }
        }
        4 => {
            let calls = runner
                .obs_helpers
                .iter()
                .filter(|(_, id)| helper_unknown_scalar(*id, cfg.nr_cpu_ids))
                .count()
                .clamp(1, MAX_INPUT_CHANNELS);
            let idx = rng.below(calls as u64) as usize;
            let value = pick_value(rng);
            let _ = inp.try_set_legacy_helper_scalar(idx, value);
        }
        5 => {
            let calls = runner
                .obs_helpers
                .iter()
                .filter(|(_, id)| helper_uses_decision(*id))
                .count()
                .clamp(1, MAX_INPUT_CHANNELS);
            let idx = rng.below(calls as u64) as usize;
            let value = rng.next();
            let _ = inp.try_set_legacy_decision(idx, value);
        }
        6 => {
            // packet: mutate a byte or resize
            if rng.below(4) == 0 {
                let len = rng.below(257) as usize;
                inp.packet.resize(len, 0);
            } else {
                if inp.packet.is_empty() {
                    inp.packet.resize(64, 0);
                }
                let i = rng.below(inp.packet.len() as u64) as usize;
                inp.packet[i] = rng.next() as u8;
            }
        }
        _ => {
            // branch-distance guided mutation when branch metadata exists,
            // otherwise sparse mutation of a random lane in ctx or packet
            if mutate_branch(inp, cfg, runner, rng) {
                return;
            }
            if rng.below(2) == 0 {
                let width = if rng.below(2) == 0 { 4 } else { 8 };
                let lanes = (inp.ctx.len() / width).max(1);
                let off = (rng.below(lanes as u64) as usize) * width;
                let value = pick_value(rng);
                let _ = inp.write_ctx_le(off, width, value);
            } else {
                if inp.packet.is_empty() {
                    inp.packet.resize(64, 0);
                }
                let width = if rng.below(2) == 0 { 4 } else { 8 };
                if inp.packet.len() >= width {
                    let lanes = inp.packet.len() / width;
                    let off = (rng.below(lanes as u64) as usize) * width;
                    let value = pick_value(rng);
                    let _ = inp.write_packet_le(off, width, value);
                } else {
                    let i = rng.below(inp.packet.len() as u64) as usize;
                    inp.packet[i] = rng.next() as u8;
                }
            }
        }
    }
}

fn pick_value(rng: &mut SplitMix64) -> u64 {
    if rng.below(2) == 0 {
        BOUNDARIES_64[rng.below(BOUNDARIES_64.len() as u64) as usize]
    } else {
        rng.next()
    }
}

fn finish(
    runner: Runner<'_>,
    violation: Option<Violation>,
    violating_input: Option<RuntimeInput>,
) -> SearchResult {
    let outcome = if let Some(out) = runner.last_outcome {
        out
    } else {
        RuntimeOutcome {
            status: RuntimeStatus::Clean,
            trace: Default::default(),
        }
    };
    let outcome = if let Some(v) = violation {
        // last_outcome already carries the exact outcome of the violating run
        let mut outcome = outcome;
        outcome.status = RuntimeStatus::Violation(v);
        outcome
    } else {
        outcome
    };
    SearchResult {
        outcome,
        inputs_tried: runner.tried,
        violating_input,
        edges_seen: runner.seen_edges.len(),
        pcs_seen: runner.seen_pcs.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::insn::{MemSize, MulHigh};
    use crate::prog_type::ProgType;

    #[test]
    fn lane_values_are_capped_with_large_dictionary() {
        let dictionary: Vec<u64> = (1..=256).collect();
        let values = lane_values(4, &dictionary);
        assert_eq!(values.len(), MAX_LANE_VALUES);
        assert_eq!(lane_values(8, &[]).len(), BOUNDARIES_64.len());
    }

    struct ManyObservations {
        ctx_reads: Vec<(i32, u32)>,
        map_accs: Vec<(u32, u64, i64, u32)>,
        packet_accs: Vec<(i64, u32)>,
        helper_calls: Vec<(u32, i32)>,
    }

    fn many_observations() -> ManyObservations {
        ManyObservations {
            ctx_reads: (0..2000).map(|i| (i * 4, 4)).collect(),
            map_accs: (0..2000).map(|i| (1, i as u64, 0, 4)).collect(),
            packet_accs: (0..2000).map(|i| ((i % 16) * 4, 4)).collect(),
            helper_calls: (0..2000).map(|i| (i as u32, 4)).collect(),
        }
    }

    #[test]
    fn structured_candidates_are_bounded() {
        let cfg = RuntimeConfig::default();
        let base = RuntimeInput::baseline(&cfg);
        let dictionary: Vec<u64> = (1..=256).map(|v| v * 0x10001).collect();
        let observations = many_observations();
        let obs = Observations {
            ctx_reads: &observations.ctx_reads,
            map_accs: &observations.map_accs,
            packet_accs: &observations.packet_accs,
            helper_calls: &observations.helper_calls,
        };
        let clock = SearchClock::new(None);
        let started = Instant::now();
        let candidates = structured_candidates(&base, &cfg, &dictionary, &obs, 512, &clock);
        assert_eq!(
            candidates.len(),
            512,
            "construction stops at max_candidates"
        );
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "bounded construction must be fast"
        );
        // Every lane contributes at most MAX_LANE_VALUES candidates.
        let small_ctx = vec![(0i32, 4u32)];
        let single_obs = Observations {
            ctx_reads: &small_ctx,
            map_accs: &[],
            packet_accs: &[],
            helper_calls: &[],
        };
        let one_access = structured_candidates(&base, &cfg, &dictionary, &single_obs, 4096, &clock);
        // One ctx lane plus the fixed packet-length/pattern/sweep candidates.
        assert!(one_access.len() <= MAX_LANE_VALUES + 64);
    }

    #[test]
    fn time_budget_stops_construction_and_search() {
        let cfg = RuntimeConfig::default();
        let base = RuntimeInput::baseline(&cfg);
        let dictionary: Vec<u64> = (1..=256).collect();
        let ctx_reads: Vec<(i32, u32)> = (0..2000).map(|i| (i * 4, 4)).collect();
        let obs = Observations {
            ctx_reads: &ctx_reads,
            map_accs: &[],
            packet_accs: &[],
            helper_calls: &[],
        };
        let expired = SearchClock::new(Some(Duration::ZERO));
        assert!(expired.expired());
        let candidates = structured_candidates(&base, &cfg, &dictionary, &obs, 4096, &expired);
        assert!(
            candidates.is_empty(),
            "an expired clock must abort candidate construction immediately"
        );

        let prog = vec![
            BpfInsn::LdMem {
                dst: 0,
                base: 1,
                offset: 0,
                size: MemSize::W,
                sign_extend: false,
            },
            BpfInsn::Exit,
        ];
        let search = SearchConfig {
            max_enum_inputs: 64,
            fuzz_iters: 50,
            time_budget: Some(Duration::ZERO),
            ..SearchConfig::default()
        };
        let res = search_runtime(&prog, &cfg, &search);
        assert_eq!(
            res.inputs_tried, 1,
            "only the baseline may run once the budget is spent"
        );
        assert!(res.violation().is_none());
    }

    #[test]
    fn structural_dedup_matches_legacy_debug_key_dedup() {
        let cfg = RuntimeConfig::default();
        let base = RuntimeInput::baseline(&cfg);
        let dictionary = vec![1u64, 2, 7, 0x42];
        let ctx_reads: Vec<(i32, u32)> = (0..4).map(|i| (i * 4, 4)).collect();
        let packet_accs: Vec<(i64, u32)> = vec![(0, 2), (0, 2), (2, 4)];
        let helper_calls: Vec<(u32, i32)> = vec![(4, 4), (4, 4)];
        let obs = Observations {
            ctx_reads: &ctx_reads,
            map_accs: &[],
            packet_accs: &packet_accs,
            helper_calls: &helper_calls,
        };
        let clock = SearchClock::new(None);
        let raw = structured_candidates(&base, &cfg, &dictionary, &obs, 4096, &clock);

        let mut structural = raw.clone();
        structural.sort();
        structural.dedup();

        // The legacy path sorted/deduplicated by the Debug representation.
        let mut legacy = raw.clone();
        legacy.sort_by_key(|i| format!("{:?}", i));
        legacy.dedup();

        assert!(structural.len() < raw.len(), "duplicates must be removed");
        assert_eq!(structural.len(), legacy.len());
        let structural_keys: BTreeSet<String> =
            structural.iter().map(|i| format!("{:?}", i)).collect();
        let legacy_keys: BTreeSet<String> = legacy.iter().map(|i| format!("{:?}", i)).collect();
        assert_eq!(
            structural_keys, legacy_keys,
            "structural dedup must keep the same unique inputs"
        );
    }

    #[test]
    fn pathological_many_accesses_and_constants_stays_bounded() {
        let cfg = RuntimeConfig::default();
        let mut prog = Vec::new();
        for i in 0..128i32 {
            prog.push(BpfInsn::MovImm {
                dst: 2,
                imm: 0x1000 + i * 7,
            });
        }
        // Valid socket_filter scalar ctx reads: 1/2/4-byte narrow reads in
        // offsets 0..72 give 126 distinct (off, size) observations.
        for off in 0..72i16 {
            prog.push(BpfInsn::LdMem {
                dst: 0,
                base: 1,
                offset: off,
                size: MemSize::B,
                sign_extend: false,
            });
        }
        for off in (0..72i16).step_by(2) {
            prog.push(BpfInsn::LdMem {
                dst: 0,
                base: 1,
                offset: off,
                size: MemSize::H,
                sign_extend: false,
            });
        }
        for off in (0..72i16).step_by(4) {
            prog.push(BpfInsn::LdMem {
                dst: 0,
                base: 1,
                offset: off,
                size: MemSize::W,
                sign_extend: false,
            });
        }
        prog.push(BpfInsn::Exit);
        let search = SearchConfig {
            max_enum_inputs: 64,
            fuzz_iters: 0,
            concolic: false,
            max_candidates: 128,
            ..SearchConfig::default()
        };
        let started = Instant::now();
        let res = search_runtime(&prog, &cfg, &search);
        assert!(
            res.violation().is_none(),
            "unexpected: {:?}",
            res.violation()
        );
        assert!(
            res.inputs_tried <= 1 + 64,
            "enumeration must stay bounded by max_enum_inputs: {}",
            res.inputs_tried
        );
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "pathological candidate construction must stay fast"
        );
    }

    #[test]
    fn bounded_input_writes_reject_oversized_offsets() {
        let cfg = RuntimeConfig::default();
        let mut inp = RuntimeInput::baseline(&cfg);
        // The w8/w4 OOM shape: a huge legacy packet offset must not resize
        // the packet buffer (#215).
        assert!(!inp.write_packet_le(0x7fff_ffff, 4, 1));
        assert_eq!(inp.packet.len(), 64);
        assert!(!inp.write_packet_le(MAX_INPUT_PACKET_LEN - 2, 4, 1));
        assert!(inp.write_packet_le(MAX_INPUT_PACKET_LEN - 4, 4, 1));
        assert_eq!(inp.packet.len(), MAX_INPUT_PACKET_LEN);

        // ctx writes are capped at the modelled context size.
        assert!(!inp.write_ctx_le(MAX_INPUT_CTX_LEN, 1, 1));
        assert!(!inp.write_ctx_le(MAX_INPUT_CTX_LEN - 1, 2, 1));
        assert!(inp.write_ctx_le(MAX_INPUT_CTX_LEN - 1, 1, 7));
        assert_eq!(inp.ctx.len(), MAX_INPUT_CTX_LEN);

        // map payloads are capped at MAX_INPUT_MAP_VALUE_LEN regardless of
        // the configured value_size.
        assert!(!inp.write_map_le(1, 0, 0, 8, 0, 4));
        assert!(!inp.write_map_le(
            1,
            0,
            MAX_INPUT_MAP_VALUE_LEN,
            1,
            0,
            MAX_INPUT_MAP_VALUE_LEN * 2
        ));
        assert!(inp.write_map_le(1, 0, 0, 8, 5, 1_000_000));
        assert_eq!(inp.map_values[&(1, 0)].len(), MAX_INPUT_MAP_VALUE_LEN);
        assert!(inp.within_input_bounds());
    }

    #[test]
    fn ldabs_huge_offset_does_not_blow_up_packet() {
        // Reprogrammed w8-r9 candidate mut-2026122592-56200 (#215): the
        // legacy LD_ABS immediate 0x7fffffff used to create a symbolic
        // PacketByte offset that the solver materialized by resizing the
        // packet to 2 GiB inside the concolic seen set.
        let cfg = RuntimeConfig::default();
        let prog = vec![
            BpfInsn::MovImm { dst: 0, imm: -1 },
            BpfInsn::MulImm {
                dst: 0,
                imm: -1,
                high: MulHigh::SignedHigh,
            },
            BpfInsn::MovReg { dst: 6, src: 1 },
            BpfInsn::Call { imm: 7 },
            BpfInsn::LdAbs {
                size: MemSize::W,
                imm: i32::MAX,
            },
            BpfInsn::LdMem {
                dst: 7,
                base: 6,
                offset: 0,
                size: MemSize::W,
                sign_extend: false,
            },
            BpfInsn::JgtImm {
                dst: 0,
                imm: 8,
                offset: 2,
            },
            BpfInsn::JsgtImm {
                dst: 7,
                imm: 64,
                offset: 1,
            },
            BpfInsn::AddImm { dst: 0, imm: 1 },
            BpfInsn::Exit,
        ];
        let base = RuntimeInput::baseline(&cfg);
        let (_, path) = exec::run_with_symbolic(&prog, &cfg, &base);
        let path = path.expect("symbolic path");
        for index in 0..path.len() {
            if let Some(inp) = path.solve_flip(index, &base, &cfg) {
                assert!(
                    inp.packet.len() <= MAX_INPUT_PACKET_LEN,
                    "solved packet grew to {}",
                    inp.packet.len()
                );
                assert!(inp.within_input_bounds(), "solved input out of bounds");
            }
        }

        let search = SearchConfig {
            max_enum_inputs: 64,
            fuzz_iters: 100,
            ..SearchConfig::default()
        };
        let started = Instant::now();
        let res = search_runtime(&prog, &cfg, &search);
        assert!(res.violation().is_none(), "{:?}", res.violation());
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "huge LD_ABS offset must not stall the search"
        );
    }

    #[test]
    fn high_offset_ctx_accesses_and_constants_stay_bounded() {
        let cfg = RuntimeConfig {
            prog_type: ProgType::TracePoint,
            ..RuntimeConfig::default()
        };
        let base = RuntimeInput::baseline(&cfg);
        let dictionary: Vec<u64> = (1..=256).map(|v| v * 0x10001).collect();
        // Synthetic observations include high (but valid for tracepoint) ctx
        // offsets plus an offset beyond the modelled ctx cap that must be
        // rejected, not resized.
        let ctx_reads = vec![
            (0i32, 4u32),
            (4096, 8),
            (6144, 8),
            (MAX_INPUT_CTX_LEN as i32 - 8, 8),
            (1_000_000, 4),
            (i32::MAX, 1),
        ];
        let obs = Observations {
            ctx_reads: &ctx_reads,
            map_accs: &[],
            packet_accs: &[],
            helper_calls: &[],
        };
        let clock = SearchClock::new(None);
        let started = Instant::now();
        let candidates = structured_candidates(&base, &cfg, &dictionary, &obs, 512, &clock);
        assert!(!candidates.is_empty());
        assert!(candidates.len() <= 512);
        for candidate in &candidates {
            assert!(
                candidate.ctx.len() <= MAX_INPUT_CTX_LEN,
                "ctx grew to {}",
                candidate.ctx.len()
            );
            assert!(candidate.within_input_bounds());
        }
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "high-offset candidate construction must stay fast"
        );

        // End-to-end search over a tracepoint program with many high-offset
        // ctx reads and many immediate constants.
        let mut prog = Vec::new();
        for i in 0..128i32 {
            prog.push(BpfInsn::MovImm {
                dst: 2,
                imm: 0x1000 + i * 7,
            });
        }
        for off in (4096i16..6144).step_by(8) {
            prog.push(BpfInsn::LdMem {
                dst: 0,
                base: 1,
                offset: off,
                size: MemSize::DW,
                sign_extend: false,
            });
        }
        prog.push(BpfInsn::Exit);
        let search = SearchConfig {
            max_enum_inputs: 64,
            fuzz_iters: 20,
            concolic: false,
            max_candidates: 512,
            ..SearchConfig::default()
        };
        let started = Instant::now();
        let res = search_runtime(&prog, &cfg, &search);
        assert!(res.violation().is_none(), "{:?}", res.violation());
        assert!(
            res.inputs_tried <= 1 + 64 + 20,
            "search must stay bounded: {}",
            res.inputs_tried
        );
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "high-offset ctx search must stay fast"
        );
    }
}
