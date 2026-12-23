// ── Runtime input generation and coverage-guided search ─────────────────────
//!
//! Search order (plan §3): boundary enumeration over the values the program
//! actually reads (context fields, map payload lanes, helper results, lookup
//! decisions, packet bytes/lengths), then coverage-guided mutation over the
//! input vector. Everything is deterministic from the seed and capped by
//! `max_enum_inputs` / `fuzz_iters`.

use std::collections::BTreeSet;

use crate::fuzz::prng::SplitMix64;
use crate::helper::helper_prototype;
use crate::insn::BpfInsn;
use crate::state::RegState;

use super::{RuntimeConfig, RuntimeInput, RuntimeOutcome, RuntimeStatus, Violation, run_runtime};

/// Search budget and seed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchConfig {
    /// Maximum number of enumeration inputs (after the baseline).
    pub max_enum_inputs: usize,
    /// Coverage-guided mutation iterations after enumeration.
    pub fuzz_iters: usize,
    pub seed: u64,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            max_enum_inputs: 512,
            fuzz_iters: 2000,
            seed: 0x9E37_79B9_7F4A_7C15,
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

fn write_le(buf: &mut Vec<u8>, off: usize, width: usize, value: u64) {
    if buf.len() < off + width {
        buf.resize(off + width, 0);
    }
    let bytes = value.to_le_bytes();
    buf[off..off + width].copy_from_slice(&bytes[..width]);
}

fn helper_unknown_scalar(id: i32) -> bool {
    match helper_prototype(id) {
        Some(proto) => matches!(proto.return_type, RegState::Scalar(b) if !b.is_constant()),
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
    corpus: Vec<RuntimeInput>,
    last_outcome: Option<RuntimeOutcome>,
}

enum RunResult {
    Violation(Box<(Violation, RuntimeInput)>),
    Continue,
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
            corpus: Vec::new(),
            last_outcome: None,
        }
    }

    fn run(&mut self, input: RuntimeInput) -> RunResult {
        let out = run_runtime(self.prog, self.cfg, &input);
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
            self.obs_ctx.insert(*read);
        }
        for acc in &out.trace.map_accesses {
            self.obs_map.insert(*acc);
        }
        for acc in &out.trace.packet_accesses {
            self.obs_packet.insert(*acc);
        }
        for call in &out.trace.helper_calls {
            if !self.obs_helpers.contains(call) {
                self.obs_helpers.push(*call);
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

/// Run the baseline, boundary enumeration and coverage-guided search until a
/// violation is found or the budgets are exhausted.
pub fn search_runtime(
    prog: &[BpfInsn],
    cfg: &RuntimeConfig,
    search: &SearchConfig,
) -> SearchResult {
    let mut runner = Runner::new(prog, cfg);
    let base = RuntimeInput::baseline(cfg);

    // 1. baseline (also seeds corpus and observations)
    if let RunResult::Violation(boxed) = runner.run(base.clone()) {
        let (v, input) = *boxed;
        return finish(runner, Some(v), Some(input));
    }
    if runner.corpus.is_empty() {
        runner.corpus.push(base.clone());
    }

    // 2. structured boundary enumeration over observed input channels
    let mut enum_used = 0usize;
    for _round in 0..2 {
        // re-read the observations after the previous round
        let ctx_reads: Vec<(i32, u32)> = runner.obs_ctx.iter().copied().collect();
        let map_accs: Vec<(u32, u64, i64, u32)> = runner.obs_map.iter().copied().collect();
        let packet_accs: Vec<(i64, u32)> = runner.obs_packet.iter().copied().collect();
        let helper_calls: Vec<(u32, i32)> = runner.obs_helpers.clone();

        let mut candidates: Vec<RuntimeInput> = Vec::new();
        // context field lanes
        for (off, width) in &ctx_reads {
            if *off < 0 || *width == 0 || *width > 8 {
                continue;
            }
            for value in boundary_values(*width as usize) {
                let mut inp = base.clone();
                write_le(&mut inp.ctx, *off as usize, *width as usize, value);
                candidates.push(inp);
            }
        }
        // map payload lanes
        for (fd, index, off, width) in &map_accs {
            if *off < 0 || *width == 0 || *width > 8 {
                continue;
            }
            let vsize = cfg.maps.get(fd).map(|m| m.value_size as usize).unwrap_or(8);
            if (*off as usize) + (*width as usize) > vsize {
                continue;
            }
            for value in boundary_values(*width as usize) {
                let mut inp = base.clone();
                let payload = inp
                    .map_values
                    .entry((*fd, *index))
                    .or_insert_with(|| vec![0u8; vsize]);
                if payload.len() < vsize {
                    payload.resize(vsize, 0);
                }
                write_le(payload, *off as usize, *width as usize, value);
                candidates.push(inp);
            }
        }
        // helper scalar results
        let mut scalar_ordinal = 0usize;
        let mut decision_ordinal = 0usize;
        for (_pc, id) in &helper_calls {
            if helper_uses_decision(*id) {
                let mut inp = base.clone();
                if inp.decisions.len() <= decision_ordinal {
                    inp.decisions.resize(decision_ordinal + 1, 0);
                }
                inp.decisions[decision_ordinal] = 1; // miss/fail
                candidates.push(inp);
                decision_ordinal += 1;
            }
            if helper_unknown_scalar(*id) {
                for value in boundary_values(8) {
                    let mut inp = base.clone();
                    if inp.helper_scalars.len() <= scalar_ordinal {
                        inp.helper_scalars.resize(scalar_ordinal + 1, 0);
                    }
                    inp.helper_scalars[scalar_ordinal] = value;
                    candidates.push(inp);
                }
                scalar_ordinal += 1;
            }
        }
        // packet lengths and observed packet lanes
        for len in [0usize, 1, 2, 4, 8, 15, 16, 32, 63, 64, 128, 256] {
            let mut inp = base.clone();
            inp.packet.resize(len, 0);
            candidates.push(inp);
        }
        let packet_len = base.packet.len();
        for (off, width) in &packet_accs {
            if *off < 0 || *width == 0 || *width > 8 {
                continue;
            }
            if (*off as usize) + (*width as usize) > packet_len {
                continue;
            }
            for value in boundary_values(*width as usize) {
                let mut inp = base.clone();
                write_le(&mut inp.packet, *off as usize, *width as usize, value);
                candidates.push(inp);
            }
        }
        // whole-region sweeps (bounded)
        for lane in [0i32, 4, 8, 72, 76, 80, 88, 152, 160] {
            for value in [0u32, 1, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff] {
                let mut inp = base.clone();
                write_le(&mut inp.ctx, lane as usize, 4, value as u64);
                candidates.push(inp);
            }
        }
        for pattern in [0x00u8, 0xff] {
            let mut inp = base.clone();
            inp.packet = vec![pattern; 64];
            candidates.push(inp);
            let mut inp = base.clone();
            inp.ctx = vec![pattern; cfg.ctx_len.max(192)];
            candidates.push(inp);
        }

        // dedup
        candidates.sort_by_key(|i| format!("{:?}", i));
        candidates.dedup();
        let before = runner.tried;
        let mut ran = 0usize;
        for candidate in candidates {
            if enum_used >= search.max_enum_inputs {
                break;
            }
            // skip the baseline itself
            if candidate.ctx == base.ctx
                && candidate.packet == base.packet
                && candidate.map_values == base.map_values
                && candidate.helper_scalars == base.helper_scalars
                && candidate.decisions == base.decisions
            {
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
        if enum_used >= search.max_enum_inputs || ran == 0 {
            break;
        }
        // if no new observations were learned in this round, stop after it
        if runner.tried == before && _round > 0 {
            break;
        }
    }

    // 3. coverage-guided mutation over the corpus
    let mut rng = SplitMix64::new(search.seed);
    if runner.corpus.is_empty() {
        runner.corpus.push(base.clone());
    }
    for _ in 0..search.fuzz_iters {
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
    let kind = rng.below(8);
    match kind {
        0 => {
            if inp.ctx.is_empty() {
                inp.ctx.resize(cfg.ctx_len.max(192), 0);
            }
            let i = rng.below(inp.ctx.len() as u64) as usize;
            inp.ctx[i] = rng.next() as u8;
        }
        1 => {
            let off = (rng.below((inp.ctx.len() / 4).max(1) as u64) as usize) * 4;
            let value = pick_value(rng);
            write_le(&mut inp.ctx, off, 4, value);
        }
        2 => {
            let off = (rng.below((inp.ctx.len() / 8).max(1) as u64) as usize) * 8;
            let value = pick_value(rng);
            write_le(&mut inp.ctx, off, 8, value);
        }
        3 => {
            // map payload lane
            let maps: Vec<(u32, u32)> = cfg
                .maps
                .iter()
                .filter(|(_, m)| m.map_type == crate::env::MapType::Array)
                .map(|(fd, m)| (*fd, m.value_size))
                .collect();
            if !maps.is_empty() {
                let (fd, vsize) = maps[(rng.below(maps.len() as u64)) as usize];
                let index = 0u64;
                let payload = inp
                    .map_values
                    .entry((fd, index))
                    .or_insert_with(|| vec![0u8; vsize as usize]);
                if payload.len() < vsize as usize {
                    payload.resize(vsize as usize, 0);
                }
                let width = if rng.below(2) == 0 { 4 } else { 8 };
                let lanes = (payload.len() / width).max(1);
                let off = (rng.below(lanes as u64) as usize) * width;
                write_le(payload, off, width, pick_value(rng));
            }
        }
        4 => {
            let calls = runner
                .obs_helpers
                .iter()
                .filter(|(_, id)| helper_unknown_scalar(*id))
                .count()
                .max(1);
            let idx = rng.below(calls as u64) as usize;
            if inp.helper_scalars.len() <= idx {
                inp.helper_scalars.resize(idx + 1, 0);
            }
            inp.helper_scalars[idx] = pick_value(rng);
        }
        5 => {
            let calls = runner
                .obs_helpers
                .iter()
                .filter(|(_, id)| helper_uses_decision(*id))
                .count()
                .max(1);
            let idx = rng.below(calls as u64) as usize;
            if inp.decisions.len() <= idx {
                inp.decisions.resize(idx + 1, 0);
            }
            inp.decisions[idx] = rng.next();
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
            // sparse mutation of a random boundary lane in ctx or packet
            if rng.below(2) == 0 {
                let width = if rng.below(2) == 0 { 4 } else { 8 };
                let lanes = (inp.ctx.len() / width).max(1);
                let off = (rng.below(lanes as u64) as usize) * width;
                write_le(&mut inp.ctx, off, width, pick_value(rng));
            } else {
                if inp.packet.is_empty() {
                    inp.packet.resize(64, 0);
                }
                let width = if rng.below(2) == 0 { 4 } else { 8 };
                if inp.packet.len() >= width {
                    let lanes = inp.packet.len() / width;
                    let off = (rng.below(lanes as u64) as usize) * width;
                    write_le(&mut inp.packet, off, width, pick_value(rng));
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
