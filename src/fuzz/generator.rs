// ── Deterministic, weighted random program generator (v0.7, #66) ────────────

//! Framed generation (syzkaller's `bpf_framed_program` idea): every
//! generated program is `[r0 = 0, body..., exit]`, so it is decodable,
//! has no unreachable instructions, and passes the nano structural
//! checks by construction. Only conditional branches appear inside the
//! body; an unconditional jump is emitted only as the last body
//! instruction (targeting a backward loop or the exit), so no
//! instruction is ever jumped over.
//!
//! Deterministic: a seed fully determines the output stream (in-house
//! SplitMix64). Random *values* come from the pools in
//! [`crate::fuzz::insn_lib`]; random *structure* is decided here.

use crate::env::{MapInfo, MapType};
use crate::fuzz::insn_lib;
use crate::fuzz::insn_lib::{ALU_REGS, IMMEDIATES, OFFSETS};
use crate::fuzz::prng::SplitMix64;
use crate::insn::BpfInsn;
use crate::prog_type::ProgType;

/// Generation parameters.
pub struct GenConfig {
    /// Minimum body length (instructions between the r0 init and the exit).
    pub min_len: usize,
    /// Maximum body length.
    pub max_len: usize,
}

impl Default for GenConfig {
    fn default() -> Self {
        Self {
            min_len: 1,
            max_len: 100,
        }
    }
}

/// Metadata needed to load a generated program into the verifier
/// environment: program type plus the map registry entries its
/// `ldimm64` map-fd instructions reference. The existing generation
/// APIs keep their signatures; the `*_with_meta` methods return this
/// alongside the program so a caller can register the maps before
/// `setup_prog_bytes`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GenMeta {
    /// The program type assumed by the generated context accesses.
    pub prog_type: ProgType,
    /// Map registry entries `(fd, MapInfo)` referenced by the program.
    pub maps: Vec<(u32, MapInfo)>,
}

impl GenMeta {
    /// The map registry (`fd -> MapInfo`) a runtime config or kernel
    /// loader needs to load this program (#204).
    pub fn map_registry(&self) -> std::collections::HashMap<u32, MapInfo> {
        self.maps.iter().copied().collect()
    }

    /// Deterministic sidecar JSON for the generated maps, or `None` when
    /// the program references no maps.
    pub fn maps_sidecar_json(&self) -> Option<String> {
        if self.maps.is_empty() {
            None
        } else {
            Some(crate::env::maps_to_sidecar_json(&self.map_registry()))
        }
    }
}

/// Metadata required by one idiom template: map-dependent idioms
/// register the ARRAY map at `idiom::ARRAY_MAP_FD` or the RINGBUF map
/// at `idiom::RINGBUF_MAP_FD`; every other idiom runs with the default
/// socket-filter context and no maps.
pub fn idiom_meta(idiom: crate::fuzz::idiom::Idiom) -> GenMeta {
    use crate::fuzz::idiom::Idiom;
    let maps = match idiom {
        Idiom::MapLookupNullPath | Idiom::DynptrRoundtrip => {
            vec![(crate::fuzz::idiom::ARRAY_MAP_FD, MapInfo::array_default())]
        }
        Idiom::RingbufReserveSubmit => vec![(
            crate::fuzz::idiom::RINGBUF_MAP_FD,
            MapInfo {
                map_type: MapType::Ringbuf,
                key_size: 0,
                value_size: 0,
                max_entries: 4096,
            },
        )],
        _ => Vec::new(),
    };
    GenMeta {
        prog_type: ProgType::default(),
        maps,
    }
}

/// Per-family weights (percent, must sum to 100): ALU64 / ALU32 /
/// compare / stack / helper. The unconditional jump is a separate
/// decision made only for the last body instruction.
const WEIGHT_ALU64: u64 = 35;
const WEIGHT_ALU32: u64 = 15;
const WEIGHT_CMP: u64 = 30;
const WEIGHT_STACK: u64 = 15;
const WEIGHT_HELPER: u64 = 5;
/// Probability (percent) of a body carrying a BPF-to-BPF call and a
/// trailing subprogram (#137).
const SUBPROG_PERCENT: u64 = 15;
/// Probability (percent) of the last body instruction being an
/// unconditional jump instead of a regular instruction.
const JMP_LAST_PERCENT: u64 = 20;
/// Probability (percent) of a backward (loop) edge when a branch is
/// generated.
const BACKWARD_PERCENT: u64 = 30;

/// The weighted random program generator.
pub struct Generator {
    rng: SplitMix64,
}

impl Generator {
    /// A new generator with the given seed.
    pub fn new(seed: u64) -> Self {
        Self {
            rng: SplitMix64::new(seed),
        }
    }

    /// Generate a framed program: `[r0 = 0, body..., exit]`.
    pub fn gen_program(&mut self, cfg: &GenConfig) -> Vec<BpfInsn> {
        let span = cfg.max_len.saturating_sub(cfg.min_len) + 1;
        let body_len = cfg.min_len + self.rng.below(span as u64) as usize;

        // A subprogram call (#137) needs a call site and a trailing
        // subprogram; only do it when the body is long enough.
        let with_subprog = body_len >= 3 && self.rng.below(100) < SUBPROG_PERCENT;

        let mut insns = Vec::with_capacity(body_len + 4);
        // r0 init — satisfies the exit R0 check (mini) by construction
        insns.push(insn_lib::mov_imm(0, 0));

        for pc in 0..body_len {
            let is_last = pc == body_len - 1;
            if is_last && with_subprog {
                // call sub @+1 → the subprogram after the main exit
                insns.push(insn_lib::call_sub(1));
            } else if is_last && self.rng.below(100) < JMP_LAST_PERCENT {
                // unconditional jump to the exit — the only safe
                // unconditional jump: it has a single successor, so a
                // backward jump would leave the trailing EXIT
                // unreachable (nano rejects dead code). Loops come
                // from conditional backward edges instead (#66).
                insns.push(insn_lib::jmp((body_len - pc - 1) as i16));
            } else {
                insns.push(gen_body_insn(&mut self.rng, pc, body_len));
            }
        }

        insns.push(insn_lib::exit());
        if with_subprog {
            // [mov r0, imm, exit]: the callee returns to the call site
            insns.push(insn_lib::mov_imm(0, *self.rng.pick(IMMEDIATES)));
            insns.push(insn_lib::exit());
        }
        insns
    }

    /// Encode a generated program into raw kernel bytes (`struct
    /// bpf_insn` encoding, #65) — ready for `env::setup_prog_bytes`
    /// and `krun::load_with_kernel`.
    pub fn gen_program_bytes(&mut self, cfg: &GenConfig) -> Vec<u8> {
        self.gen_program(cfg)
            .iter()
            .flat_map(insn_lib::encode)
            .collect()
    }

    /// Generate a framed program whose body is one idiom template
    /// (#67). The template is complete (sets r0, reaches an EXIT), so
    /// the wrapper only adds the leading r0 init and appends an EXIT
    /// when the body does not end with one.
    pub fn gen_idiom_program(&mut self, idiom: crate::fuzz::idiom::Idiom) -> Vec<BpfInsn> {
        let mut insns = vec![insn_lib::mov_imm(0, 0)];
        insns.extend(crate::fuzz::idiom::gen_idiom_body(idiom, &mut self.rng));
        if !matches!(insns.last(), Some(BpfInsn::Exit | BpfInsn::UnwindExit)) {
            insns.push(insn_lib::exit());
        }
        insns
    }

    /// Generate one idiom template together with the map/program-type
    /// metadata needed to load it ([`idiom_meta`]). The instruction output
    /// is byte-for-byte identical to [`Self::gen_idiom_program`] for the
    /// same seed; only the metadata return is added.
    pub fn gen_idiom_program_with_meta(
        &mut self,
        idiom: crate::fuzz::idiom::Idiom,
    ) -> (Vec<BpfInsn>, GenMeta) {
        (self.gen_idiom_program(idiom), idiom_meta(idiom))
    }

    /// Generate either a plain random program or an idiom-template
    /// program — with `idiom_ratio_percent` probability, choosing the
    /// idiom uniformly. The campaign runner's mixed mode (#69): idiom
    /// templates keep the milestone's stress semantics in the mix.
    ///
    /// This legacy entry point keeps its signature and never selects a
    /// map-dependent idiom (those need map metadata the env does not
    /// have); use [`Self::gen_mixed_program_with_meta`] to include them
    /// and register the returned maps.
    pub fn gen_mixed_program(&mut self, cfg: &GenConfig, idiom_ratio_percent: u64) -> Vec<BpfInsn> {
        if self.rng.below(100) < idiom_ratio_percent {
            let candidates: Vec<_> = crate::fuzz::idiom::ALL_IDIOMS
                .iter()
                .copied()
                .filter(|idiom| idiom_meta(*idiom).maps.is_empty())
                .collect();
            let idx = self.rng.below(candidates.len() as u64) as usize;
            self.gen_idiom_program(candidates[idx])
        } else {
            self.gen_program(cfg)
        }
    }

    /// Metadata-aware mixed generation: selects uniformly from every
    /// idiom in `ALL_IDIOMS` (including the map/ringbuf/dynptr idioms)
    /// and returns the instruction stream plus the metadata a caller
    /// needs to register maps before loading it.
    pub fn gen_mixed_program_with_meta(
        &mut self,
        cfg: &GenConfig,
        idiom_ratio_percent: u64,
    ) -> (Vec<BpfInsn>, GenMeta) {
        if self.rng.below(100) < idiom_ratio_percent {
            let idx = self.rng.below(crate::fuzz::idiom::ALL_IDIOMS.len() as u64) as usize;
            let idiom = crate::fuzz::idiom::ALL_IDIOMS[idx];
            self.gen_idiom_program_with_meta(idiom)
        } else {
            (self.gen_program(cfg), GenMeta::default())
        }
    }
}

/// One body instruction (never the unconditional jump — see the
/// module docs). `pc` is the body index, `body_len` the body
/// length; the exit sits at index `body_len`. A free function so the
/// mutator (#71) can reuse the weighted distribution.
pub(crate) fn gen_body_insn(rng: &mut SplitMix64, pc: usize, body_len: usize) -> BpfInsn {
    let roll = rng.below(100);
    if roll < WEIGHT_ALU64 {
        gen_alu(rng, false)
    } else if roll < WEIGHT_ALU64 + WEIGHT_ALU32 {
        gen_alu(rng, true)
    } else if roll < WEIGHT_ALU64 + WEIGHT_ALU32 + WEIGHT_CMP {
        gen_cmp(rng, pc, body_len)
    } else if roll < WEIGHT_ALU64 + WEIGHT_ALU32 + WEIGHT_CMP + WEIGHT_STACK {
        gen_stack(rng)
    } else if roll < WEIGHT_ALU64 + WEIGHT_ALU32 + WEIGHT_CMP + WEIGHT_STACK + WEIGHT_HELPER {
        gen_helper(rng)
    } else {
        unreachable!("weights sum to 100")
    }
}

/// A random ALU instruction: op, K/X form, operands from the pools.
/// An immediate that is guaranteed non-zero — DIV/MOD by an immediate
/// zero is a decode rejection, not a program to generate.
fn nonzero_imm(rng: &mut SplitMix64) -> i32 {
    let imm = *rng.pick(IMMEDIATES);
    if imm == 0 { 1 } else { imm }
}

fn gen_alu(rng: &mut SplitMix64, alu32: bool) -> BpfInsn {
    // op index: 0 = mov, 1 = add, 2 = sub, 3 = and, 4 = or, 5 = xor,
    // 6 = lsh, 7 = rsh, 8 = arsh, 9 = mul, 10 = div, 11 = mod,
    // 12 = neg (#132). There is no MOV32 in the supported subset, so
    // ALU32 draws from 1..=12 only.
    let op = if alu32 {
        1 + rng.below(12) as usize
    } else {
        rng.below(13) as usize
    };
    let dst = *rng.pick(ALU_REGS);
    let k_form = rng.below(2) == 0;
    match (alu32, k_form, op) {
        (false, true, 0) => insn_lib::mov_imm(dst, *rng.pick(IMMEDIATES)),
        (false, false, 0) => insn_lib::mov_reg(dst, *rng.pick(ALU_REGS)),
        (false, true, 1) => insn_lib::add_imm(dst, *rng.pick(IMMEDIATES)),
        (false, false, 1) => insn_lib::add_reg(dst, *rng.pick(ALU_REGS)),
        (false, true, 2) => insn_lib::sub_imm(dst, *rng.pick(IMMEDIATES)),
        (false, false, 2) => insn_lib::sub_reg(dst, *rng.pick(ALU_REGS)),
        (false, true, 3) => insn_lib::and_imm(dst, *rng.pick(IMMEDIATES)),
        (false, false, 3) => insn_lib::and_reg(dst, *rng.pick(ALU_REGS)),
        (false, true, 4) => insn_lib::or_imm(dst, *rng.pick(IMMEDIATES)),
        (false, false, 4) => insn_lib::or_reg(dst, *rng.pick(ALU_REGS)),
        (false, true, 5) => insn_lib::xor_imm(dst, *rng.pick(IMMEDIATES)),
        (false, false, 5) => insn_lib::xor_reg(dst, *rng.pick(ALU_REGS)),
        (false, true, 6) => insn_lib::lsh_imm(dst, *rng.pick(IMMEDIATES)),
        (false, false, 6) => insn_lib::lsh_reg(dst, *rng.pick(ALU_REGS)),
        (false, true, 7) => insn_lib::rsh_imm(dst, *rng.pick(IMMEDIATES)),
        (false, false, 7) => insn_lib::rsh_reg(dst, *rng.pick(ALU_REGS)),
        (false, true, 8) => insn_lib::arsh_imm(dst, *rng.pick(IMMEDIATES)),
        (false, false, 8) => insn_lib::arsh_reg(dst, *rng.pick(ALU_REGS)),
        (true, true, 1) => insn_lib::add32_imm(dst, *rng.pick(IMMEDIATES)),
        (true, false, 1) => insn_lib::add32_reg(dst, *rng.pick(ALU_REGS)),
        (true, true, 2) => insn_lib::sub32_imm(dst, *rng.pick(IMMEDIATES)),
        (true, false, 2) => insn_lib::sub32_reg(dst, *rng.pick(ALU_REGS)),
        (true, true, 3) => insn_lib::and32_imm(dst, *rng.pick(IMMEDIATES)),
        (true, false, 3) => insn_lib::and32_reg(dst, *rng.pick(ALU_REGS)),
        (true, true, 4) => insn_lib::or32_imm(dst, *rng.pick(IMMEDIATES)),
        (true, false, 4) => insn_lib::or32_reg(dst, *rng.pick(ALU_REGS)),
        (true, true, 5) => insn_lib::xor32_imm(dst, *rng.pick(IMMEDIATES)),
        (true, false, 5) => insn_lib::xor32_reg(dst, *rng.pick(ALU_REGS)),
        (true, true, 6) => insn_lib::lsh32_imm(dst, *rng.pick(IMMEDIATES)),
        (true, false, 6) => insn_lib::lsh32_reg(dst, *rng.pick(ALU_REGS)),
        (true, true, 7) => insn_lib::rsh32_imm(dst, *rng.pick(IMMEDIATES)),
        (true, false, 7) => insn_lib::rsh32_reg(dst, *rng.pick(ALU_REGS)),
        (true, true, 8) => insn_lib::arsh32_imm(dst, *rng.pick(IMMEDIATES)),
        (true, false, 8) => insn_lib::arsh32_reg(dst, *rng.pick(ALU_REGS)),
        (false, true, 9) => {
            let high = if rng.below(5) == 0 {
                if rng.below(2) == 0 {
                    crate::insn::MulHigh::UnsignedHigh
                } else {
                    crate::insn::MulHigh::SignedHigh
                }
            } else {
                crate::insn::MulHigh::Low
            };
            insn_lib::mul_imm(dst, *rng.pick(IMMEDIATES), high)
        }
        (false, false, 9) => {
            let high = if rng.below(5) == 0 {
                crate::insn::MulHigh::UnsignedHigh
            } else {
                crate::insn::MulHigh::Low
            };
            insn_lib::mul_reg(dst, *rng.pick(ALU_REGS), high)
        }
        (false, true, 10) => insn_lib::div_imm(dst, nonzero_imm(rng)),
        (false, false, 10) => insn_lib::div_reg(dst, *rng.pick(ALU_REGS)),
        (false, true, 11) => insn_lib::mod_imm(dst, nonzero_imm(rng)),
        (false, false, 11) => insn_lib::mod_reg(dst, *rng.pick(ALU_REGS)),
        (false, _, 12) => insn_lib::neg(dst),
        (true, true, 9) => insn_lib::mul32_imm(dst, *rng.pick(IMMEDIATES)),
        (true, false, 9) => insn_lib::mul32_reg(dst, *rng.pick(ALU_REGS)),
        (true, true, 10) => insn_lib::div32_imm(dst, nonzero_imm(rng)),
        (true, false, 10) => insn_lib::div32_reg(dst, *rng.pick(ALU_REGS)),
        (true, true, 11) => insn_lib::mod32_imm(dst, nonzero_imm(rng)),
        (true, false, 11) => insn_lib::mod32_reg(dst, *rng.pick(ALU_REGS)),
        (true, _, 12) => insn_lib::neg32(dst),
        // (true, _, 0) — no MOV32 in the supported subset
        _ => unreachable!("all op/alu32/k_form combinations are covered"),
    }
}

/// A random conditional compare. The branch offset always points at
/// a valid instruction: target = pc + 1 + offset in `[0, body_len]`
/// (the exit sits at `body_len`). Backward edges (bounded-loop
/// candidates) are allowed.
fn gen_cmp(rng: &mut SplitMix64, pc: usize, body_len: usize) -> BpfInsn {
    const OPS: [u8; 10] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    let op = OPS[rng.below(OPS.len() as u64) as usize];
    let dst = *rng.pick(ALU_REGS);
    let k_form = rng.below(2) == 0;
    let offset = gen_branch_offset(rng, pc, body_len);
    let src = *rng.pick(ALU_REGS);
    let imm = *rng.pick(IMMEDIATES);
    match (k_form, op) {
        (false, 0) => insn_lib::jeq(dst, src, offset),
        (true, 0) => insn_lib::jeq_imm(dst, imm, offset),
        (false, 1) => insn_lib::jne(dst, src, offset),
        (true, 1) => insn_lib::jne_imm(dst, imm, offset),
        (false, 2) => insn_lib::jgt(dst, src, offset),
        (true, 2) => insn_lib::jgt_imm(dst, imm, offset),
        (false, 3) => insn_lib::jge(dst, src, offset),
        (true, 3) => insn_lib::jge_imm(dst, imm, offset),
        (false, 4) => insn_lib::jlt(dst, src, offset),
        (true, 4) => insn_lib::jlt_imm(dst, imm, offset),
        (false, 5) => insn_lib::jle(dst, src, offset),
        (true, 5) => insn_lib::jle_imm(dst, imm, offset),
        (false, 6) => insn_lib::jsgt(dst, src, offset),
        (true, 6) => insn_lib::jsgt_imm(dst, imm, offset),
        (false, 7) => insn_lib::jsge(dst, src, offset),
        (true, 7) => insn_lib::jsge_imm(dst, imm, offset),
        (false, 8) => insn_lib::jslt(dst, src, offset),
        (true, 8) => insn_lib::jslt_imm(dst, imm, offset),
        (false, 9) => insn_lib::jsle(dst, src, offset),
        (true, 9) => insn_lib::jsle_imm(dst, imm, offset),
        _ => unreachable!("all op/k_form combinations are covered"),
    }
}

/// A branch offset for an instruction at body index `pc`: the
/// target `pc + 1 + offset` lies in `[0, body_len]`. Forward edges
/// point into the remaining body or at the exit; backward edges
/// (30%) point at an earlier instruction, forming a loop.
fn gen_branch_offset(rng: &mut SplitMix64, pc: usize, body_len: usize) -> i16 {
    if pc > 0 && rng.below(100) < BACKWARD_PERCENT {
        // target in [0, pc) — backward edge, bounded-loop candidate
        let target = rng.below(pc as u64) as usize;
        (target as i64 - pc as i64 - 1) as i16
    } else {
        // target in [pc + 1, body_len] — forward edge (body_len is
        // the exit), so no instruction is ever jumped over
        let ahead = (body_len - pc) as u64;
        let target = pc + 1 + rng.below(ahead) as usize;
        (target as i64 - pc as i64 - 1) as i16
    }
}

/// A stack access: frame-pointer-relative DW load or store with an
/// offset from the pool. Write-before-read is enforced later by the
/// mini pass — a rejected program is a normal fuzz outcome.
fn gen_stack(rng: &mut SplitMix64) -> BpfInsn {
    let reg = *rng.pick(ALU_REGS);
    let offset = *rng.pick(OFFSETS);
    if rng.below(2) == 0 {
        insn_lib::ld_stack(reg, offset)
    } else {
        insn_lib::st_stack(reg, offset)
    }
}

/// A helper call: `get_prandom_u32` (id 7) needs no arguments and
/// returns an unknown scalar in R0 — the supported helper scope
/// (FUZZ_PLAN §11).
fn gen_helper(_rng: &mut SplitMix64) -> BpfInsn {
    insn_lib::call(7)
}

// ── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cfg::{add_subprog, check_cfg};
    use crate::insn::BpfInsn;

    fn gen_prog(seed: u64, cfg: &GenConfig) -> Vec<BpfInsn> {
        Generator::new(seed).gen_program(cfg)
    }

    /// Same seed → byte-identical output; different seeds → the output
    /// differs (checked over 100 programs).
    #[test]
    fn gen_deterministic() {
        let cfg = GenConfig::default();
        assert_eq!(gen_prog(42, &cfg), gen_prog(42, &cfg));
        assert_eq!(gen_prog(42, &cfg), gen_prog(42, &cfg));

        let base = gen_prog(0, &cfg);
        let mut any_diff = false;
        for seed in 1..100 {
            if gen_prog(seed, &cfg) != base {
                any_diff = true;
                break;
            }
        }
        assert!(any_diff, "all seeds produced identical programs");
    }

    /// Every generated program decodes and passes the nano structural
    /// checks by construction (no unreachable instructions, valid jump
    /// targets, subprogram ends with exit, back edges allowed).
    #[test]
    fn gen_nano_valid() {
        let cfg = GenConfig::default();
        for seed in 0..100 {
            let insns = gen_prog(seed, &cfg);
            let subprogs = add_subprog(&insns).expect("add_subprog");
            check_cfg(&insns, &subprogs)
                .unwrap_or_else(|e| panic!("seed {seed}: nano rejected a generated program: {e}"));
        }
    }

    /// Over many programs every target opcode family from the milestone
    /// appears at least once.
    #[test]
    fn gen_distribution() {
        let cfg = GenConfig::default();
        let mut seen = std::collections::HashSet::new();
        for seed in 0..500 {
            for insn in gen_prog(seed, &cfg) {
                seen.insert(insn_lib::opcode_family(&insn));
            }
        }
        for family in [
            "alu64",
            "alu32",
            "cmp_unsigned",
            "cmp_signed",
            "cmp_eq",
            "stack",
            "helper",
            "jmp",
        ] {
            assert!(seen.contains(family), "family '{family}' never generated");
        }
    }

    /// The body length honours the configured bounds (the full program
    /// is body + 2 for the r0 init and the exit, +2 when a trailing
    /// subprogram is emitted, #137).
    #[test]
    fn gen_length_bounds() {
        // fixed length: main = 5, or 7 with the trailing subprogram
        let cfg = GenConfig {
            min_len: 3,
            max_len: 3,
        };
        for seed in 0..20 {
            let len = gen_prog(seed, &cfg).len();
            assert!(len == 5 || len == 7, "seed {seed}: len {len}");
        }
        // default bounds
        let cfg = GenConfig::default();
        for seed in 0..100 {
            let len = gen_prog(seed, &cfg).len();
            assert!((3..=104).contains(&len), "seed {seed}: len {len}");
        }
    }

    /// The frame shape is fixed: r0 = 0 first, EXIT last.
    #[test]
    fn gen_frame_shape() {
        let cfg = GenConfig::default();
        for seed in 0..100 {
            let insns = gen_prog(seed, &cfg);
            assert_eq!(insns[0], insn_lib::mov_imm(0, 0), "seed {seed}");
            assert_eq!(*insns.last().unwrap(), BpfInsn::Exit, "seed {seed}");
        }
    }

    /// The metadata returned with each idiom registers exactly the maps
    /// its `ldimm64`/helper instructions need, and every idiom verifies
    /// Safe with that metadata (including the map/ringbuf/dynptr ones).
    #[test]
    fn idiom_meta_verifies_all() {
        use crate::env::BpfVerifierEnv;
        use crate::error::Verdict;
        for idiom in crate::fuzz::idiom::ALL_IDIOMS {
            for seed in 0..3 {
                let mut g = Generator::new(seed);
                let (insns, meta) = g.gen_idiom_program_with_meta(*idiom);
                let bytes: Vec<u8> = insns.iter().flat_map(insn_lib::encode).collect();
                let mut env = BpfVerifierEnv::new();
                for (fd, info) in &meta.maps {
                    env.register_map(*fd, *info);
                }
                env.set_prog_type(meta.prog_type);
                env.setup_prog_bytes(&bytes).unwrap();
                let verdict = env.verify().unwrap();
                assert!(
                    matches!(verdict, Verdict::Safe),
                    "{idiom:?} seed {seed}: {verdict:?}"
                );
                assert!(env.concrete_report.as_ref().unwrap().violations.is_empty());
            }
        }
    }

    /// #204: the map metadata returned by generation is exactly what a
    /// runtime config (and the sidecar JSON) carries — every map idiom's
    /// fd -> MapInfo survives the GenMeta -> RuntimeConfig conversion.
    #[test]
    fn gen_meta_maps_match_runtime_config() {
        let mut saw_maps = false;
        for idiom in crate::fuzz::idiom::ALL_IDIOMS {
            let (_, meta) = Generator::new(3).gen_idiom_program_with_meta(*idiom);
            let maps = meta.map_registry();
            let cfg = crate::runtime::RuntimeConfig {
                prog_type: meta.prog_type,
                maps: maps.clone(),
                ..crate::runtime::RuntimeConfig::default()
            };
            let expected: std::collections::HashMap<u32, MapInfo> =
                meta.maps.iter().copied().collect();
            assert_eq!(cfg.maps, expected, "{idiom:?}");
            match meta.maps_sidecar_json() {
                Some(text) => {
                    saw_maps = true;
                    let parsed = crate::env::parse_maps_json(&text)
                        .unwrap_or_else(|| panic!("{idiom:?}: invalid sidecar {text}"));
                    assert_eq!(parsed, expected, "{idiom:?}");
                }
                None => assert!(meta.maps.is_empty(), "{idiom:?}"),
            }
        }
        assert!(saw_maps, "no idiom reported map metadata");
    }

    /// #204 regression for the helper-197 G4 shape: a generated
    /// `map_lookup_elem` + `bpf_dynptr_from_mem` program must see the
    /// lookup result as a map-value pointer when the runtime config
    /// carries the generated map metadata — no helper-arg G4 false
    /// positive.
    #[test]
    fn dynptr_idiom_with_map_metadata_has_no_g4_false_positive() {
        let (insns, meta) = Generator::new(1)
            .gen_idiom_program_with_meta(crate::fuzz::idiom::Idiom::DynptrRoundtrip);
        let cfg = crate::runtime::RuntimeConfig {
            prog_type: meta.prog_type,
            maps: meta.map_registry(),
            ..crate::runtime::RuntimeConfig::default()
        };
        let search = crate::runtime::input::SearchConfig {
            max_enum_inputs: 0,
            fuzz_iters: 0,
            concolic: false,
            max_smt_queries: 0,
            ..crate::runtime::input::SearchConfig::default()
        };
        let result = crate::runtime::input::search_runtime(&insns, &cfg, &search);
        assert!(
            result.violation().is_none(),
            "map_lookup_elem + dynptr_from_mem must not report a violation: {:?}",
            result.violation()
        );
        assert!(
            result
                .outcome
                .trace
                .helper_calls
                .iter()
                .any(|(_, id)| *id == 1),
            "map_lookup_elem must have executed: {:?}",
            result.outcome.trace.helper_calls
        );
        assert!(
            result
                .outcome
                .trace
                .helper_calls
                .iter()
                .any(|(_, id)| *id == 197),
            "dynptr_from_mem must have executed: {:?}",
            result.outcome.trace.helper_calls
        );
    }

    /// `gen_mixed_program` avoids map-dependent idioms (legacy callers
    /// have no map metadata), while the metadata-aware variant selects
    /// them and reports the required maps. Both are deterministic.
    #[test]
    fn mixed_meta_and_legacy_selection() {
        let cfg = GenConfig::default();
        let mut saw_map_meta = false;
        for seed in 0..200u64 {
            let mut legacy = Generator::new(seed);
            let legacy_insns = legacy.gen_mixed_program(&cfg, 100);
            assert!(legacy_insns.len() >= 2);
            let mut meta_g = Generator::new(seed);
            let (meta_insns, meta) = meta_g.gen_mixed_program_with_meta(&cfg, 100);
            if !meta.maps.is_empty() {
                saw_map_meta = true;
            }
            let mut again = Generator::new(seed);
            let (again_insns, again_meta) = again.gen_mixed_program_with_meta(&cfg, 100);
            assert_eq!(again_insns, meta_insns, "seed {seed}: insns");
            assert_eq!(again_meta, meta, "seed {seed}: meta");
        }
        assert!(
            saw_map_meta,
            "metadata-aware mixed generation never chose a map idiom"
        );
    }

    /// gen_program_bytes produces the raw kernel encoding of the same
    /// program (#65 encoder).
    #[test]
    fn gen_bytes_matches_encoding() {
        let cfg = GenConfig {
            min_len: 5,
            max_len: 5,
        };
        let mut g = Generator::new(11);
        let insns = g.gen_program(&cfg);
        let mut g2 = Generator::new(11);
        let bytes = g2.gen_program_bytes(&cfg);
        assert_eq!(bytes.len(), insns.len() * 8);
        for (i, insn) in insns.iter().enumerate() {
            assert_eq!(&bytes[i * 8..(i + 1) * 8], &insn_lib::encode(insn));
        }
    }
}

#[cfg(test)]
mod decode_tests {
    use super::*;
    use crate::fuzz::insn_lib::encode;

    /// Every generated program must decode: the generator may only emit
    /// instructions the decoder accepts (the campaign counts a decode
    /// failure as a surface gap, which would hide a generator bug).
    #[test]
    fn generated_programs_always_decode() {
        let cfg = GenConfig::default();
        for seed in 0..2000u64 {
            let mut generator = Generator::new(seed);
            let insns = generator.gen_mixed_program(&cfg, 30);
            let bytes: Vec<u8> = insns.iter().flat_map(encode).collect();
            if let Err((idx, err)) = crate::insn::decode_program(&bytes) {
                panic!("seed {seed}, insn {idx}: {err}\n{insns:?}");
            }
        }
    }
}
