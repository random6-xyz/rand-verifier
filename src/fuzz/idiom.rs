// ── Verifier-stress idiom templates (v0.7, #67) ─────────────────────────────

//! Idiom templates that reliably exercise the milestone's precision-
//! sensitive semantics: overflow/wraparound, ALU32 truncation and
//! zero-extension, signed vs unsigned comparison refinement, branch
//! narrowing, stack spill/fill, the NULL-check idiom, and bounded
//! loops. Syzkaller reaches deep verifier features with idiom sequences
//! (`bpf_program_ringbuf`: reserve → null_check → body → free in
//! [sys/linux/bpf_prog.txt](https://github.com/google/syzkaller/blob/master/sys/linux/bpf_prog.txt));
//! these templates are the equivalent within the supported ISA subset.
//!
//! Every template body is **complete**: it sets its own r0 and ends
//! with an EXIT (or jumps to one), so the framed wrapper
//! ([`crate::fuzz::generator::Generator::gen_idiom_program`]) adds the
//! leading r0 init and only appends an EXIT when the body lacks one.
//! No template contains a mid-body EXIT — everything after one would
//! be unreachable dead code (nano rejects that).

use crate::fuzz::insn_lib;
use crate::fuzz::insn_lib::{IMMEDIATES, LARGE_IMMEDIATES};
use crate::fuzz::prng::SplitMix64;
use crate::insn::BpfInsn;

/// The available idiom templates, one per milestone focus area.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Idiom {
    /// Unknown scalar (helper) or large constant plus repeated
    /// ADD/SUB with large immediates — wraparound and full-range
    /// fallback. Mirrors `tests/programs/accept/overflow_full_range`.
    OverflowChain,
    /// Boundary immediate → ALU32 op chain → ALU64 op — truncation,
    /// zero-extension, upper-32 known-zero. Mirrors
    /// `alu32_roundtrip` / `alu32_zero_extend`.
    Alu32Roundtrip,
    /// `call 7` then `JSGT` then `JGT` on the same register so both
    /// `smin/smax` and `umin/umax` narrow, then use the register.
    DualRefine,
    /// `call 7` then a chain of compares progressively shrinking the
    /// range, then use the register.
    NarrowingChain,
    /// store rX to [r10-8], clobber rX, reload, use — spill/fill
    /// roundtrip. Mirrors `stack_roundtrip`.
    SpillFill,
    /// `call 7`, NULL-check idiom (`jne r0, 0; +1; exit`) then use —
    /// syzkaller's `bpf_insn_null_check`. Mirrors
    /// `range_checked_access`.
    NullCheck,
    /// Counter register, increment, conditional backward edge —
    /// bounded loop. Mirrors `bounded_loop`.
    BoundedLoop,
    /// Attacker-controlled context scalar (`__sk_buff.len`), optional
    /// ALU32 truncation, unsigned bounds check, fixed stack store/load.
    /// Stresses the runtime ctx input channel against the verifier's ctx
    /// range and ALU32 precision.
    CtxScalarAccess,
    /// Unknown helper scalar truncated by ALU32 (`& 0xff`), checked
    /// against a bound, then spilled/reloaded — stresses the
    /// 32/64-bit truncation gap class.
    Alu32BoundAccess,
    /// ALU32 truncation/zero-extension compared against a 64-bit
    /// boundary (`1 << 31` / `1 << 32`) with a value spill/reload on the
    /// fall-through.
    Alu32BoundaryCheck,
    /// Unknown helper scalar narrowed by an unsigned compare followed
    /// by a signed compare (mixed signed/unsigned branch refinement).
    MixedSignedUnsigned,
    /// Two paths (one narrowed by a branch, one by a constant write)
    /// converge on the same state with different precision histories.
    StatePruningShape,
    /// BPF-to-BPF call (`call_sub`) into a callee that receives an
    /// argument, spills it to its own stack, clobbers caller-saved
    /// registers through a helper call, fills and returns it.
    SubprogSpillFill,
    /// Map lookup (`call 1`) with an initialized key buffer, a NULL
    /// check, and a safe load from the map value on the non-NULL path.
    MapLookupNullPath,
    /// Ringbuf reserve (`call 131`) on a RINGBUF map, NULL check, and
    /// submit/discard (`call 132`/`133`) on the non-NULL path.
    RingbufReserveSubmit,
    /// Map lookup → NULL check → `dynptr_from_mem` (197) → write
    /// (202) → read (201) → `dynptr_data` (203) NULL check.
    DynptrRoundtrip,
    /// Legacy packet load (`ld_abs`) after saving the context pointer
    /// in R6, plus a `__sk_buff.len` context scalar bounds check.
    PacketBoundsCheck,
    /// Nested bounded loop: an inner counter loop inside a bounded
    /// outer counter loop (two backward edges, converging counters).
    NestedBoundedLoop,
    /// Bounds-checked unknown offset (`call 7`), alignment mask,
    /// computed stack pointer addition, spill and load at the computed
    /// offset — the speculative-sanitization / pointer arithmetic shape.
    SpeculativePointerSanitize,
    /// Atomic RMW / cmpxchg on a stack slot with initialized operand
    /// and (for cmpxchg) initialized R0 comparand.
    AtomicCmpxchg,
    /// Subprog call followed by `unwind_goto` with a landing-pad exit
    /// and a callee ending in `unwind_exit` (or ordinary exit).
    UnwindPath,
}

/// All idioms, for iteration in tests.
pub const ALL_IDIOMS: &[Idiom] = &[
    Idiom::OverflowChain,
    Idiom::Alu32Roundtrip,
    Idiom::DualRefine,
    Idiom::NarrowingChain,
    Idiom::SpillFill,
    Idiom::NullCheck,
    Idiom::BoundedLoop,
    Idiom::CtxScalarAccess,
    Idiom::Alu32BoundAccess,
    Idiom::Alu32BoundaryCheck,
    Idiom::MixedSignedUnsigned,
    Idiom::StatePruningShape,
    Idiom::SubprogSpillFill,
    Idiom::MapLookupNullPath,
    Idiom::RingbufReserveSubmit,
    Idiom::DynptrRoundtrip,
    Idiom::PacketBoundsCheck,
    Idiom::NestedBoundedLoop,
    Idiom::SpeculativePointerSanitize,
    Idiom::AtomicCmpxchg,
    Idiom::UnwindPath,
];

/// Map fds used by the map-dependent idioms. The metadata-aware
/// generation API registers fd 1 as an ARRAY map and fd 2 as a RINGBUF
/// map so callers can reproduce the matching sidecar.
pub const ARRAY_MAP_FD: u32 = 1;
pub const RINGBUF_MAP_FD: u32 = 2;

/// A work register R1..R9 (never R0 — R0 carries the result/exit value).
fn work_reg(rng: &mut SplitMix64) -> u8 {
    1 + rng.below(9) as u8
}

/// Generate the body of one idiom template (complete: r0 set, EXIT at
/// the end or reachable). Random parameters come from `rng`; the
/// structure is fixed.
pub(crate) fn gen_idiom_body(idiom: Idiom, rng: &mut SplitMix64) -> Vec<BpfInsn> {
    match idiom {
        Idiom::OverflowChain => overflow_chain(rng),
        Idiom::Alu32Roundtrip => alu32_roundtrip(rng),
        Idiom::DualRefine => dual_refine(rng),
        Idiom::NarrowingChain => narrowing_chain(rng),
        Idiom::SpillFill => spill_fill(rng),
        Idiom::NullCheck => null_check(rng),
        Idiom::BoundedLoop => bounded_loop(rng),
        Idiom::CtxScalarAccess => ctx_scalar_access(rng),
        Idiom::Alu32BoundAccess => alu32_bound_access(rng),
        Idiom::Alu32BoundaryCheck => alu32_boundary_check(rng),
        Idiom::MixedSignedUnsigned => mixed_signed_unsigned(rng),
        Idiom::StatePruningShape => state_pruning_shape(rng),
        Idiom::SubprogSpillFill => subprog_spill_fill(rng),
        Idiom::MapLookupNullPath => map_lookup_null_path(rng),
        Idiom::RingbufReserveSubmit => ringbuf_reserve_submit(rng),
        Idiom::DynptrRoundtrip => dynptr_roundtrip(rng),
        Idiom::PacketBoundsCheck => packet_bounds_check(rng),
        Idiom::NestedBoundedLoop => nested_bounded_loop(rng),
        Idiom::SpeculativePointerSanitize => speculative_pointer_sanitize(rng),
        Idiom::AtomicCmpxchg => atomic_cmpxchg(rng),
        Idiom::UnwindPath => unwind_path(rng),
    }
}

/// Unknown scalar (helper) or a large constant, then 2..=6 ADD/SUB
/// operations with large immediates/register sources. The helper
/// variant mirrors `overflow_full_range` (call 7 → add 1e9).
fn overflow_chain(rng: &mut SplitMix64) -> Vec<BpfInsn> {
    let mut insns = Vec::new();
    let from_helper = rng.below(2) == 0;
    let chain_len = 2 + rng.below(5) as usize; // 2..=6
    if from_helper {
        insns.push(insn_lib::call(7)); // r0 = unknown scalar
        for _ in 0..chain_len {
            push_add_sub(rng, &mut insns, 0);
        }
    } else {
        let reg = work_reg(rng);
        insns.push(insn_lib::mov_imm(reg, *rng.pick(LARGE_IMMEDIATES)));
        for _ in 0..chain_len {
            push_add_sub(rng, &mut insns, reg);
        }
        insns.push(insn_lib::mov_reg(0, reg));
    }
    insns.push(insn_lib::exit());
    insns
}

/// One random ADD/SUB (imm or reg form, large immediate when imm) on
/// `dst`. The register-source form reads `dst` itself — every other
/// register may still be uninitialized at this point.
fn push_add_sub(rng: &mut SplitMix64, insns: &mut Vec<BpfInsn>, dst: u8) {
    let op = rng.below(2); // 0 = add, 1 = sub
    let k_form = rng.below(2) == 0;
    match (op, k_form) {
        (0, true) => insns.push(insn_lib::add_imm(dst, *rng.pick(LARGE_IMMEDIATES))),
        (0, false) => insns.push(insn_lib::add_reg(dst, dst)),
        (1, true) => insns.push(insn_lib::sub_imm(dst, *rng.pick(LARGE_IMMEDIATES))),
        (1, false) => insns.push(insn_lib::sub_reg(dst, dst)),
        _ => unreachable!(),
    }
}

/// Boundary immediate, 1..=4 ALU32 ops, one ALU64 op, use. Mirrors
/// `alu32_roundtrip` ([-1, add32 0, add32 1]) and `alu32_zero_extend`
/// ([INT32_MIN, add32 0, add64 1]).
fn alu32_roundtrip(rng: &mut SplitMix64) -> Vec<BpfInsn> {
    let reg = work_reg(rng);
    let mut insns = vec![insn_lib::mov_imm(reg, *rng.pick(IMMEDIATES))];
    let n = 1 + rng.below(4) as usize; // 1..=4 ALU32 ops
    for _ in 0..n {
        let op = rng.below(4); // 0 = add32, 1 = sub32, 2 = xor32, 3 = and32
        let k_form = rng.below(2) == 0;
        match (op, k_form) {
            (0, true) => insns.push(insn_lib::add32_imm(reg, *rng.pick(IMMEDIATES))),
            // register sources read `reg` itself — other registers may
            // still be uninitialized here
            (0, false) => insns.push(insn_lib::add32_reg(reg, reg)),
            (1, true) => insns.push(insn_lib::sub32_imm(reg, *rng.pick(IMMEDIATES))),
            (1, false) => insns.push(insn_lib::sub32_reg(reg, reg)),
            (2, true) => insns.push(insn_lib::xor32_imm(reg, *rng.pick(IMMEDIATES))),
            (2, false) => insns.push(insn_lib::xor32_reg(reg, reg)),
            (3, true) => insns.push(insn_lib::and32_imm(reg, *rng.pick(IMMEDIATES))),
            (3, false) => insns.push(insn_lib::and32_reg(reg, reg)),
            _ => unreachable!(),
        }
    }
    // one ALU64 op — exercises zero-extension of the 32-bit result
    if rng.below(2) == 0 {
        insns.push(insn_lib::add_imm(reg, 1));
    } else {
        insns.push(insn_lib::sub_imm(reg, 1));
    }
    insns.push(insn_lib::mov_reg(0, reg));
    insns.push(insn_lib::exit());
    insns
}

/// `call 7` → rC = imm → `jsgt r0, rC, +2` → `jgt r0, rC, +1` → use:
/// the taken paths exit, the fall-through narrows both `smax` and
/// `umax` before the use.
fn dual_refine(rng: &mut SplitMix64) -> Vec<BpfInsn> {
    let c = work_reg(rng);
    let imm = *rng.pick(IMMEDIATES);
    vec![
        insn_lib::call(7),
        insn_lib::mov_imm(c, imm),
        // jsgt at idx 2: taken → idx 5 (exit); fall → idx 3 (jgt)
        insn_lib::jsgt(0, c, 2),
        // jgt at idx 3: taken → idx 5 (exit); fall → idx 4 (use)
        insn_lib::jgt(0, c, 1),
        insn_lib::mov_reg(0, 0),
        insn_lib::exit(),
    ]
}

/// `call 7` → rC = imm → n compares (each taken path skips the rest to
/// the use) → use. Every compare narrows the range one more step.
fn narrowing_chain(rng: &mut SplitMix64) -> Vec<BpfInsn> {
    let c = work_reg(rng);
    let imm = *rng.pick(IMMEDIATES);
    let n = 2 + rng.below(5) as usize; // 2..=6 compares
    let mut insns = vec![insn_lib::call(7), insn_lib::mov_imm(c, imm)];
    for j in 0..n {
        // compare j sits at insns.len(); the use sits after all
        // compares, so the taken path skips the remaining compares:
        // offset = (remaining compares) + 1 (the use)
        let remaining = n - j - 1;
        let offset = (remaining + 1) as i16;
        let op = rng.below(8); // jgt, jge, jlt, jle, jsgt, jsge, jslt, jsle
        let k_form = rng.below(2) == 0;
        match (op, k_form) {
            (0, true) => insns.push(insn_lib::jgt_imm(0, imm, offset)),
            (0, false) => insns.push(insn_lib::jgt(0, c, offset)),
            (1, true) => insns.push(insn_lib::jge_imm(0, imm, offset)),
            (1, false) => insns.push(insn_lib::jge(0, c, offset)),
            (2, true) => insns.push(insn_lib::jlt_imm(0, imm, offset)),
            (2, false) => insns.push(insn_lib::jlt(0, c, offset)),
            (3, true) => insns.push(insn_lib::jle_imm(0, imm, offset)),
            (3, false) => insns.push(insn_lib::jle(0, c, offset)),
            (4, true) => insns.push(insn_lib::jsgt_imm(0, imm, offset)),
            (4, false) => insns.push(insn_lib::jsgt(0, c, offset)),
            (5, true) => insns.push(insn_lib::jsge_imm(0, imm, offset)),
            (5, false) => insns.push(insn_lib::jsge(0, c, offset)),
            (6, true) => insns.push(insn_lib::jslt_imm(0, imm, offset)),
            (6, false) => insns.push(insn_lib::jslt(0, c, offset)),
            (7, true) => insns.push(insn_lib::jsle_imm(0, imm, offset)),
            (7, false) => insns.push(insn_lib::jsle(0, c, offset)),
            _ => unreachable!(),
        }
    }
    insns.push(insn_lib::mov_reg(0, 0));
    insns.push(insn_lib::exit());
    insns
}

/// store rX to [r10-8], clobber rX, reload, use. Mirrors
/// `stack_roundtrip` / `pointer_spill_fill`.
fn spill_fill(rng: &mut SplitMix64) -> Vec<BpfInsn> {
    let reg = work_reg(rng);
    let offset: i16 = -8 * (1 + rng.below(4) as i16); // -8, -16, -24, -32
    vec![
        insn_lib::mov_imm(reg, *rng.pick(IMMEDIATES)),
        insn_lib::st_stack(reg, offset),
        insn_lib::mov_imm(reg, 0), // clobber
        insn_lib::ld_stack(reg, offset),
        insn_lib::mov_reg(0, reg),
        insn_lib::exit(),
    ]
}

/// `call 7` → rC = 0 → `jne r0, rC, +1` (non-null skips the exit) →
/// exit → use. Syzkaller's `bpf_insn_null_check`; mirrors
/// `range_checked_access`.
fn null_check(rng: &mut SplitMix64) -> Vec<BpfInsn> {
    let c = work_reg(rng);
    vec![
        insn_lib::call(7),
        insn_lib::mov_imm(c, 0),
        // jne at idx 2: taken (non-null) → idx 4 (use); fall (null) →
        // idx 3 (exit)
        insn_lib::jne(0, c, 1),
        insn_lib::exit(),
        insn_lib::mov_imm(0, 1),
        insn_lib::exit(),
    ]
}

/// counter = count (1..=100), index = 0, index += 1, `jlt index,
/// counter, -2`, use index. Mirrors `bounded_loop`.
fn bounded_loop(rng: &mut SplitMix64) -> Vec<BpfInsn> {
    let count = 1 + rng.below(100) as i32; // 1..=100
    let cnt_reg = work_reg(rng);
    let mut idx_reg = work_reg(rng);
    while idx_reg == cnt_reg {
        idx_reg = work_reg(rng);
    }
    vec![
        insn_lib::mov_imm(cnt_reg, count),
        insn_lib::mov_imm(idx_reg, 0),
        // loop head
        insn_lib::add_imm(idx_reg, 1),
        // jlt at idx 3: taken → idx 2 (loop head); fall → idx 4 (use)
        insn_lib::jlt(idx_reg, cnt_reg, -2),
        insn_lib::mov_reg(0, idx_reg),
        insn_lib::exit(),
    ]
}

/// `r6 = r1; r2 = *(u32 *)(r6 + 0); [optional ALU32]; if r2 > bound
/// goto exit; *(u64 *)(r10-8) = r2; r0 = *(u64 *)(r10-8); exit`.
/// Reads the attacker-controlled `__sk_buff.len` field (off 0, valid
/// scalar for socket_filter and sched_cls).
fn ctx_scalar_access(rng: &mut SplitMix64) -> Vec<BpfInsn> {
    let bound = *rng.pick(&[4i32, 8, 16, 64]);
    let truncate = rng.below(2) == 0;
    let mut insns = vec![
        insn_lib::mov_reg(6, 1),
        BpfInsn::LdMem {
            dst: 2,
            base: 6,
            offset: 0,
            size: crate::insn::MemSize::W,
            sign_extend: false,
        },
    ];
    if truncate {
        let imm = *rng.pick(&[0xffi32, 0xffff, 0x7fff_ffff, 0xff]);
        insns.push(insn_lib::and32_imm(2, imm));
    }
    // if r2 > bound goto +2 (skip the store/load, land on exit)
    insns.push(insn_lib::jgt_imm(2, bound, 2));
    insns.push(insn_lib::st_stack(2, -8));
    insns.push(insn_lib::ld_stack(0, -8));
    insns.push(insn_lib::exit());
    insns
}

/// `call 7` → ALU32 `& mask` → compare against a bound → spill/load the
/// truncated scalar. Exposes any 32/64-bit truncation disagreement
/// between the abstract range and the concrete value.
fn alu32_bound_access(rng: &mut SplitMix64) -> Vec<BpfInsn> {
    let mask = *rng.pick(&[0xffi32, 0x7, 0xf, 0x7fff_ffff]);
    let bound = *rng.pick(&[4i32, 8, 16, 0x7fff_ffff]);
    let signed = rng.below(2) == 0;
    let mut insns = vec![
        insn_lib::call(7), // r0 = unknown scalar
        insn_lib::and32_imm(0, mask),
    ];
    if signed {
        insns.push(insn_lib::jsgt_imm(0, bound, 3));
    } else {
        insns.push(insn_lib::jgt_imm(0, bound, 3));
    }
    insns.push(insn_lib::st_stack(0, -8));
    insns.push(insn_lib::add_imm(0, 1));
    insns.push(insn_lib::ld_stack(0, -8));
    insns.push(insn_lib::exit());
    insns
}

/// Unknown helper scalar → ALU32 add boundary immediate → copy the
/// zero-extended 32-bit result → compare against a 64-bit boundary
/// built with `r2 = 1 << 31/32` → spill/reload on the fall-through.
/// Stresses the ALU32-truncation ↔ 64-bit-boundary class.
fn alu32_boundary_check(rng: &mut SplitMix64) -> Vec<BpfInsn> {
    let imm = *rng.pick(&[i32::MAX, i32::MIN, -1, 0x7fff_ffff, 1, -2]);
    let shift = *rng.pick(&[31i32, 32]);
    let mut insns = vec![
        insn_lib::call(7),
        insn_lib::add32_imm(0, imm),
        insn_lib::mov_imm(2, 1),
        insn_lib::lsh_imm(2, shift), // r2 = 2^31 or 2^32 (a 64-bit boundary)
        insn_lib::mov_reg(1, 0),
    ];
    let branch_idx = insns.len();
    insns.push(insn_lib::jgt(1, 2, 0)); // target patched to the exit below
    insns.push(insn_lib::st_stack(1, -8));
    insns.push(insn_lib::ld_stack(0, -8));
    let exit_idx = insns.len();
    insns.push(insn_lib::exit());
    if let BpfInsn::Jgt { offset, .. } = &mut insns[branch_idx] {
        *offset = (exit_idx - branch_idx - 1) as i16;
    }
    insns
}

/// Unknown helper scalar → unsigned greater-than compare → signed
/// greater-than compare on the same register, with both taken paths
/// skipping the remaining compares and a final use of the narrowed
/// scalar. Mixed signed/unsigned branch refinement.
fn mixed_signed_unsigned(rng: &mut SplitMix64) -> Vec<BpfInsn> {
    let u_bound = *rng.pick(&[4i32, 8, 16, 64]);
    let s_bound = *rng.pick(&[-1i32, -8, -64, -16]);
    let mut insns = vec![
        insn_lib::call(7),
        insn_lib::mov_reg(1, 0),
        insn_lib::mov_imm(2, u_bound),
    ];
    let u_branch = insns.len();
    insns.push(insn_lib::jgt(1, 2, 0));
    insns.push(insn_lib::mov_imm(3, s_bound));
    let s_branch = insns.len();
    insns.push(insn_lib::jsgt(1, 3, 0));
    insns.push(insn_lib::exit());
    let use_idx = insns.len();
    insns.push(insn_lib::mov_reg(0, 1));
    insns.push(insn_lib::add_imm(0, 1));
    insns.push(insn_lib::exit());
    if let BpfInsn::Jgt { offset, .. } = &mut insns[u_branch] {
        *offset = (use_idx - u_branch - 1) as i16;
    }
    if let BpfInsn::Jsgt { offset, .. } = &mut insns[s_branch] {
        *offset = (use_idx - s_branch - 1) as i16;
    }
    insns
}

/// Two paths converge on the same state: `jeq r0, 0` narrows the alias
/// `r1` on the taken path, while the fall-through path writes `r1 = 0`
/// explicitly and gives `r3` a different precision history. Both paths
/// merge at the use (`r0 = r1 + 1`).
fn state_pruning_shape(rng: &mut SplitMix64) -> Vec<BpfInsn> {
    let fallthrough_val = *rng.pick(&[1i32, 2, 4, 8]);
    let mut insns = vec![
        insn_lib::call(7),
        insn_lib::mov_reg(1, 0),
        insn_lib::mov_imm(2, 0),
        insn_lib::mov_imm(3, 0),
    ];
    let branch = insns.len();
    insns.push(insn_lib::jeq(0, 2, 0));
    insns.push(insn_lib::mov_imm(1, 0));
    insns.push(insn_lib::mov_imm(3, fallthrough_val));
    let merge = insns.len();
    insns.push(insn_lib::mov_reg(0, 1));
    insns.push(insn_lib::add_imm(0, 1));
    insns.push(insn_lib::exit());
    if let BpfInsn::Jeq { offset, .. } = &mut insns[branch] {
        *offset = (merge - branch - 1) as i16;
    }
    insns
}

/// Main: `r6 = callee-saved value; r1 = arg; call sub; r0 += r6; exit`.
/// Subprog: spill r1 to its stack, call a helper (clobbers r1..r5),
/// fill the argument back, return it in r0.
fn subprog_spill_fill(rng: &mut SplitMix64) -> Vec<BpfInsn> {
    let saved = *rng.pick(&[3i32, 5, 7, 9]);
    let arg = *rng.pick(&[11i32, 13, 17, 42]);
    let mut insns = vec![insn_lib::mov_imm(6, saved), insn_lib::mov_imm(1, arg)];
    let call_idx = insns.len();
    insns.push(insn_lib::call_sub(0));
    insns.push(insn_lib::add_reg(0, 6));
    insns.push(insn_lib::exit());
    let sub_idx = insns.len();
    insns.push(insn_lib::st_stack(1, -8));
    insns.push(insn_lib::call(7)); // clobbers r1..r5, returns unknown r0
    insns.push(insn_lib::ld_stack(2, -8));
    insns.push(insn_lib::mov_reg(0, 2));
    insns.push(insn_lib::exit());
    if let BpfInsn::CallSub { offset } = &mut insns[call_idx] {
        *offset = (sub_idx - call_idx - 1) as i32;
    }
    insns
}

/// `map_lookup_elem(map_fd, key)` → NULL check → safe map-value load
/// on the non-NULL path; both paths set a scalar R0 and exit.
fn map_lookup_null_path(rng: &mut SplitMix64) -> Vec<BpfInsn> {
    let key = *rng.pick(&[0i32, 1, 2, 4]);
    let (size, load_off) = if rng.below(2) == 0 {
        (crate::insn::MemSize::W, 0)
    } else {
        (crate::insn::MemSize::DW, 0)
    };
    let mut insns = Vec::new();
    insns.extend(insn_lib::ld_map_fd(1, ARRAY_MAP_FD));
    insns.push(insn_lib::mov_reg(2, 10));
    insns.push(insn_lib::add_imm(2, -8));
    insns.push(insn_lib::mov_imm(3, key));
    insns.push(insn_lib::st_stack(3, -8));
    insns.push(insn_lib::call(1));
    let branch = insns.len();
    insns.push(insn_lib::jeq_imm(0, 0, 0));
    insns.push(insn_lib::ld_mem(4, 0, load_off, size, false));
    insns.push(insn_lib::mov_imm(0, 1));
    let exit_idx = insns.len();
    insns.push(insn_lib::exit());
    if let BpfInsn::JeqImm { offset, .. } = &mut insns[branch] {
        *offset = (exit_idx - branch - 1) as i16;
    }
    insns
}

/// `ringbuf_reserve` (131) on a RINGBUF map → NULL check → submit or
/// discard (132/133) the reservation on the non-NULL path.
fn ringbuf_reserve_submit(rng: &mut SplitMix64) -> Vec<BpfInsn> {
    let size = *rng.pick(&[8i32, 16, 32, 64]);
    let release = if rng.below(4) == 0 { 133 } else { 132 };
    let mut insns = Vec::new();
    insns.extend(insn_lib::ld_map_fd(1, RINGBUF_MAP_FD));
    insns.push(insn_lib::mov_imm(2, size));
    insns.push(insn_lib::mov_imm(3, 0));
    insns.push(insn_lib::call(131));
    let branch = insns.len();
    insns.push(insn_lib::jeq_imm(0, 0, 0));
    insns.push(insn_lib::mov_reg(1, 0));
    insns.push(insn_lib::mov_imm(2, 0));
    insns.push(insn_lib::call(release));
    insns.push(insn_lib::mov_imm(0, 0));
    let exit_idx = insns.len();
    insns.push(insn_lib::exit());
    if let BpfInsn::JeqImm { offset, .. } = &mut insns[branch] {
        *offset = (exit_idx - branch - 1) as i16;
    }
    insns
}

/// Map lookup → NULL check → `dynptr_from_mem` (197) → initialized
/// `dynptr_write` (202) → `dynptr_read` into a stack buffer (201) →
/// `dynptr_data` (203) NULL check. Stack layout: key at -8, dynptr
/// slot at -32, read dst at -56, write src at -64.
fn dynptr_roundtrip(rng: &mut SplitMix64) -> Vec<BpfInsn> {
    let write_val = *rng.pick(&[1i32, 7, 42, -1]);
    let read_len = *rng.pick(&[4i32, 8]);
    let mut insns = vec![
        insn_lib::mov_imm(6, -32),
        insn_lib::mov_reg(8, 10),
        insn_lib::add_reg(8, 6), // r8 = r10 - 32 (16-byte aligned dynptr slot)
        insn_lib::mov_imm(9, 0),
        insn_lib::st_stack(9, -8), // key = 0
    ];
    insns.extend(insn_lib::ld_map_fd(1, ARRAY_MAP_FD));
    insns.push(insn_lib::mov_reg(2, 10));
    insns.push(insn_lib::mov_imm(6, -8));
    insns.push(insn_lib::add_reg(2, 6)); // key buffer r10 - 8
    insns.push(insn_lib::mov_imm(3, 0));
    insns.push(insn_lib::mov_imm(4, 0));
    insns.push(insn_lib::call(1));
    let map_null = insns.len();
    insns.push(insn_lib::jeq_imm(0, 0, 0));
    insns.push(insn_lib::mov_reg(1, 0)); // map value pointer
    insns.push(insn_lib::mov_imm(2, 8)); // data size
    insns.push(insn_lib::mov_imm(3, 0)); // flags
    insns.push(insn_lib::mov_reg(4, 8)); // dynptr ptr
    insns.push(insn_lib::call(197));
    // dynptr_write: initialize the src buffer at r10-64, then write it.
    insns.push(insn_lib::mov_imm(7, write_val));
    insns.push(insn_lib::st_stack(7, -64));
    insns.push(insn_lib::mov_reg(1, 8));
    insns.push(insn_lib::mov_imm(2, 0));
    insns.push(insn_lib::mov_reg(3, 10));
    insns.push(insn_lib::add_imm(3, -64));
    insns.push(insn_lib::mov_imm(4, 8));
    insns.push(insn_lib::mov_imm(5, 0));
    insns.push(insn_lib::call(202));
    // dynptr_read: dst buffer at r10-56, len read_len.
    insns.push(insn_lib::mov_reg(1, 10));
    insns.push(insn_lib::add_imm(1, -56));
    insns.push(insn_lib::mov_imm(2, read_len));
    insns.push(insn_lib::mov_reg(3, 8));
    insns.push(insn_lib::mov_imm(4, 0));
    insns.push(insn_lib::mov_imm(5, 0));
    insns.push(insn_lib::call(201));
    // dynptr_data: nullable slice; NULL check then scalar exit.
    insns.push(insn_lib::mov_reg(1, 8));
    insns.push(insn_lib::mov_imm(2, 0));
    insns.push(insn_lib::mov_imm(3, read_len));
    insns.push(insn_lib::call(203));
    let data_null = insns.len();
    insns.push(insn_lib::jeq_imm(0, 0, 0));
    insns.push(insn_lib::mov_imm(0, 0));
    let exit_idx = insns.len();
    insns.push(insn_lib::exit());
    let map_off = (exit_idx - map_null - 1) as i16;
    if let BpfInsn::JeqImm { offset, .. } = &mut insns[map_null] {
        *offset = map_off;
    }
    let data_off = (exit_idx - data_null - 1) as i16;
    if let BpfInsn::JeqImm { offset, .. } = &mut insns[data_null] {
        *offset = data_off;
    }
    insns
}

/// Save the context pointer in R6, clear R1..R5 with a helper call,
/// perform a legacy packet load (`ld_abs`), read `__sk_buff.len`, and
/// bounds-check both scalars before using them.
fn packet_bounds_check(rng: &mut SplitMix64) -> Vec<BpfInsn> {
    let pkt_bound = *rng.pick(&[8i32, 16, 32, 64]);
    let ctx_bound = *rng.pick(&[64i32, 128, 256, 0xffff]);
    let mut insns = vec![
        insn_lib::mov_reg(6, 1), // R6 = ctx pointer (ld_abs precondition)
        insn_lib::call(7),       // clobber R1..R5; R6 preserved
        insn_lib::ld_abs(crate::insn::MemSize::W, 0),
        insn_lib::ld_mem(7, 6, 0, crate::insn::MemSize::W, false), // __sk_buff.len
    ];
    let pkt_branch = insns.len();
    insns.push(insn_lib::jgt_imm(0, pkt_bound, 0));
    let ctx_branch = insns.len();
    insns.push(insn_lib::jsgt_imm(7, ctx_bound, 0));
    insns.push(insn_lib::add_imm(0, 1));
    let exit_idx = insns.len();
    insns.push(insn_lib::exit());
    if let BpfInsn::JgtImm { offset, .. } = &mut insns[pkt_branch] {
        *offset = (exit_idx - pkt_branch - 1) as i16;
    }
    if let BpfInsn::JsgtImm { offset, .. } = &mut insns[ctx_branch] {
        *offset = (exit_idx - ctx_branch - 1) as i16;
    }
    insns
}

/// Nested bounded loop: `r2` counts outer iterations, `r4` resets on
/// each outer iteration and counts inner iterations; `r3` accumulates
/// the total and becomes R0.
fn nested_bounded_loop(rng: &mut SplitMix64) -> Vec<BpfInsn> {
    let inner = 2 + rng.below(2) as i32; // 2..=3
    let outer = 2 + rng.below(2) as i32; // 2..=3
    vec![
        insn_lib::mov_imm(1, inner),
        insn_lib::mov_imm(2, outer),
        insn_lib::mov_imm(3, 0),
        // outer head
        insn_lib::mov_imm(4, 0),
        // inner head
        insn_lib::add_imm(4, 1),
        insn_lib::add_imm(3, 1),
        insn_lib::jlt(4, 1, -3), // back to inner head
        insn_lib::sub_imm(2, 1),
        insn_lib::jgt_imm(2, 0, -6), // back to outer head
        insn_lib::mov_reg(0, 3),
        insn_lib::exit(),
    ]
}

/// Bounds-check a helper scalar (`call 7`) on the signed range
/// `[0, bound)`, mask it to an 8-byte-aligned offset, add it to a stack
/// pointer at `r10-512`, then spill/load at the computed pointer.
fn speculative_pointer_sanitize(rng: &mut SplitMix64) -> Vec<BpfInsn> {
    let mask = *rng.pick(&[248i32, 240, 224, 192, 128, 64, 56, 32, 16, 8]);
    let bound = *rng.pick(&[255i32, 256, 512]);
    vec![
        insn_lib::mov_reg(6, 10),
        insn_lib::add_imm(6, -512),
        insn_lib::call(7),
        insn_lib::mov_reg(2, 0),
        insn_lib::mov_imm(3, bound),
        insn_lib::jslt(2, 3, 1),
        insn_lib::exit(),
        insn_lib::mov_imm(4, 0),
        insn_lib::jsge(2, 4, 1),
        insn_lib::exit(),
        insn_lib::and_imm(2, mask),
        insn_lib::add_reg(6, 2),
        insn_lib::st_mem(2, 6, 0, crate::insn::MemSize::DW),
        insn_lib::ld_mem(0, 6, 0, crate::insn::MemSize::DW, false),
        insn_lib::exit(),
    ]
}

/// Atomic RMW/cmpxchg on an initialized stack slot with an initialized
/// operand (and R0 comparand for cmpxchg); the slot is reloaded to R0.
fn atomic_cmpxchg(rng: &mut SplitMix64) -> Vec<BpfInsn> {
    let init = *rng.pick(&[0i32, 1, 7, 42, -1]);
    let operand = *rng.pick(&[1i32, 2, 8, -1, 0x7fff_ffff]);
    let op = match rng.below(6) {
        0 => crate::insn::AtomicOp::Add,
        1 => crate::insn::AtomicOp::Or,
        2 => crate::insn::AtomicOp::And,
        3 => crate::insn::AtomicOp::Xor,
        4 => crate::insn::AtomicOp::Xchg,
        _ => crate::insn::AtomicOp::Cmpxchg,
    };
    let fetch = op.requires_fetch() || rng.below(2) == 0;
    let mut insns = vec![
        insn_lib::mov_imm(2, init),
        insn_lib::st_stack(2, -8),
        insn_lib::mov_imm(3, operand),
    ];
    if op == crate::insn::AtomicOp::Cmpxchg {
        insns.push(insn_lib::mov_imm(0, init));
    }
    insns.push(insn_lib::atomic(
        10,
        3,
        -8,
        crate::insn::MemSize::DW,
        op,
        fetch,
    ));
    insns.push(insn_lib::ld_stack(0, -8));
    insns.push(insn_lib::exit());
    insns
}

/// `call sub` → `unwind_goto pad` → normal return exit → landing pad
/// exit → callee returning through `unwind_exit` (or ordinary exit).
fn unwind_path(rng: &mut SplitMix64) -> Vec<BpfInsn> {
    let normal_val = *rng.pick(&[3i32, 7, 11, 19]);
    let pad_val = *rng.pick(&[23i32, 42, 64, 99]);
    let sub_val = *rng.pick(&[5i32, 9, 13, 17]);
    let callee_unwinds = rng.below(2) == 0;
    let mut insns = vec![
        insn_lib::call_sub(5),    // target = 0 + 1 + 5 = 6
        insn_lib::unwind_goto(2), // target = 1 + 1 + 2 = 4
        insn_lib::mov_imm(0, normal_val),
        insn_lib::exit(),
        insn_lib::mov_imm(0, pad_val),
        insn_lib::exit(),
        insn_lib::mov_imm(0, sub_val),
    ];
    if callee_unwinds {
        insns.push(insn_lib::unwind_exit());
    } else {
        insns.push(insn_lib::exit());
    }
    insns
}

// ── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::{BpfVerifierEnv, MapInfo, MapType};
    use crate::error::Verdict;
    use crate::fuzz::generator::Generator;

    fn gen_idiom(seed: u64, idiom: Idiom) -> Vec<BpfInsn> {
        Generator::new(seed).gen_idiom_program(idiom)
    }

    fn verify(insns: &[BpfInsn]) -> (Verdict, BpfVerifierEnv) {
        let bytes: Vec<u8> = insns.iter().flat_map(insn_lib::encode).collect();
        let mut env = BpfVerifierEnv::new();
        env.register_map(ARRAY_MAP_FD, MapInfo::array_default());
        env.register_map(
            RINGBUF_MAP_FD,
            MapInfo {
                map_type: MapType::Ringbuf,
                key_size: 0,
                value_size: 0,
                max_entries: 4096,
            },
        );
        env.setup_prog_bytes(&bytes).unwrap();
        let verdict = env.verify().unwrap();
        (verdict, env)
    }

    /// Every idiom template (multiple seeds) verifies as Safe with a
    /// clean concrete run — mirroring the corpus fixtures they are
    /// modelled on (acceptance: reproduce the fixture's verdict).
    #[test]
    fn idiom_verdict_reproduction() {
        for idiom in ALL_IDIOMS {
            for seed in 0..5 {
                let (verdict, env) = verify(&gen_idiom(seed, *idiom));
                assert!(
                    matches!(verdict, Verdict::Safe),
                    "{idiom:?} seed {seed}: expected Safe, got {verdict:?}"
                );
                let report = env.concrete_report.as_ref().unwrap();
                assert!(
                    report.violations.is_empty(),
                    "{idiom:?} seed {seed}: coverage violations {:?}",
                    report.violations
                );
                assert_eq!(
                    report.verdict,
                    crate::concrete::ConcreteVerdict::Safe,
                    "{idiom:?} seed {seed}: concrete report {:?}",
                    report
                );
            }
        }
    }

    /// Each template contains its expected opcode/pattern mix.
    #[test]
    fn idiom_patterns() {
        // OverflowChain: an ADD/SUB somewhere (large-immediate imm
        // forms come from LARGE_IMMEDIATES by construction)
        for seed in 0..20 {
            let insns = gen_idiom(seed, Idiom::OverflowChain);
            let has_add_sub = insns.iter().any(|i| {
                matches!(
                    i,
                    BpfInsn::AddImm { .. }
                        | BpfInsn::AddReg { .. }
                        | BpfInsn::SubImm { .. }
                        | BpfInsn::SubReg { .. }
                )
            });
            assert!(has_add_sub, "overflow chain seed {seed}: no ADD/SUB");
        }

        // Alu32Roundtrip: at least one ALU32 op and one ALU64 op
        for seed in 0..20 {
            let insns = gen_idiom(seed, Idiom::Alu32Roundtrip);
            let has_alu32 = insns.iter().any(|i| {
                matches!(
                    i,
                    BpfInsn::Add32Imm { .. }
                        | BpfInsn::Add32Reg { .. }
                        | BpfInsn::Sub32Imm { .. }
                        | BpfInsn::Sub32Reg { .. }
                        | BpfInsn::Xor32Imm { .. }
                        | BpfInsn::Xor32Reg { .. }
                        | BpfInsn::And32Imm { .. }
                        | BpfInsn::And32Reg { .. }
                )
            });
            let has_alu64 = insns
                .iter()
                .any(|i| matches!(i, BpfInsn::AddImm { .. } | BpfInsn::SubImm { .. }));
            assert!(has_alu32 && has_alu64, "alu32 roundtrip seed {seed}");
        }

        // DualRefine: both a signed and an unsigned greater-than compare
        for seed in 0..20 {
            let insns = gen_idiom(seed, Idiom::DualRefine);
            let has_jsgt = insns
                .iter()
                .any(|i| matches!(i, BpfInsn::Jsgt { .. } | BpfInsn::JsgtImm { .. }));
            let has_jgt = insns
                .iter()
                .any(|i| matches!(i, BpfInsn::Jgt { .. } | BpfInsn::JgtImm { .. }));
            assert!(has_jsgt && has_jgt, "dual refine seed {seed}");
        }

        // NarrowingChain: at least two compares
        for seed in 0..20 {
            let insns = gen_idiom(seed, Idiom::NarrowingChain);
            let cmp_count = insns.iter().filter(|i| is_compare(i)).count();
            assert!(
                cmp_count >= 2,
                "narrowing chain seed {seed}: {cmp_count} compares"
            );
        }

        // SpillFill: store before load
        for seed in 0..20 {
            let insns = gen_idiom(seed, Idiom::SpillFill);
            let st = insns
                .iter()
                .position(|i| matches!(i, BpfInsn::StMem { .. }));
            let ld = insns
                .iter()
                .position(|i| matches!(i, BpfInsn::LdMem { .. }));
            assert!(
                matches!((st, ld), (Some(s), Some(l)) if s < l),
                "spill/fill seed {seed}"
            );
        }

        // NullCheck: helper call + jne + two exits
        for seed in 0..20 {
            let insns = gen_idiom(seed, Idiom::NullCheck);
            let has_call = insns.iter().any(|i| matches!(i, BpfInsn::Call { .. }));
            let has_jne = insns
                .iter()
                .any(|i| matches!(i, BpfInsn::Jne { .. } | BpfInsn::JneImm { .. }));
            let exits = insns.iter().filter(|i| matches!(i, BpfInsn::Exit)).count();
            assert!(has_call && has_jne && exits >= 2, "null check seed {seed}");
        }

        // BoundedLoop: a conditional branch with a negative offset
        for seed in 0..20 {
            let insns = gen_idiom(seed, Idiom::BoundedLoop);
            let has_back_edge = insns.iter().any(|i| {
                matches!(
                    i,
                    BpfInsn::Jlt { offset, .. }
                        | BpfInsn::JltImm { offset, .. }
                        | BpfInsn::Jle { offset, .. }
                        | BpfInsn::JleImm { offset, .. }
                        | BpfInsn::Jslt { offset, .. }
                        | BpfInsn::JsltImm { offset, .. }
                        | BpfInsn::Jsle { offset, .. }
                        | BpfInsn::JsleImm { offset, .. }
                        if *offset < 0
                )
            });
            assert!(has_back_edge, "bounded loop seed {seed}: no backward edge");
        }
    }

    /// Same seed → identical idiom output.
    #[test]
    fn idiom_deterministic() {
        for idiom in ALL_IDIOMS {
            assert_eq!(gen_idiom(42, *idiom), gen_idiom(42, *idiom));
        }
    }

    /// Every idiom output passes the nano structural checks (the
    /// templates are complete: no mid-body exit, valid offsets).
    #[test]
    fn idiom_nano_valid() {
        use crate::cfg::{add_subprog, check_cfg};
        for idiom in ALL_IDIOMS {
            for seed in 0..50 {
                let insns = gen_idiom(seed, *idiom);
                let bytes: Vec<u8> = insns.iter().flat_map(insn_lib::encode).collect();
                crate::insn::decode_program(&bytes)
                    .unwrap_or_else(|e| panic!("{idiom:?} seed {seed}: decode failed: {e:?}"));
                let subprogs = add_subprog(&insns).expect("add_subprog");
                check_cfg(&insns, &subprogs)
                    .unwrap_or_else(|e| panic!("{idiom:?} seed {seed}: nano rejected: {e}"));
            }
        }
    }

    /// Additional structural patterns for the expanded idiom set.
    #[test]
    fn new_idiom_patterns() {
        for seed in 0..20 {
            let insns = gen_idiom(seed, Idiom::Alu32BoundaryCheck);
            assert!(insns.iter().any(|i| matches!(i, BpfInsn::Add32Imm { .. })));
            assert!(insns.iter().any(|i| matches!(i, BpfInsn::LshImm { .. })));
            assert!(insns.iter().any(|i| matches!(i, BpfInsn::Jgt { .. })));

            let insns = gen_idiom(seed, Idiom::MixedSignedUnsigned);
            assert!(insns.iter().any(|i| matches!(i, BpfInsn::Jgt { .. })));
            assert!(insns.iter().any(|i| matches!(i, BpfInsn::Jsgt { .. })));

            let insns = gen_idiom(seed, Idiom::StatePruningShape);
            assert!(insns.iter().any(|i| matches!(i, BpfInsn::Jeq { .. })));

            let insns = gen_idiom(seed, Idiom::SubprogSpillFill);
            assert!(insns.iter().any(|i| matches!(i, BpfInsn::CallSub { .. })));
            assert!(insns.iter().any(|i| matches!(i, BpfInsn::StMem { .. })));
            assert!(insns.iter().any(|i| matches!(i, BpfInsn::LdMem { .. })));
            assert!(insns.iter().any(|i| matches!(i, BpfInsn::Call { imm: 7 })));

            let insns = gen_idiom(seed, Idiom::MapLookupNullPath);
            assert!(
                insns
                    .iter()
                    .any(|i| matches!(i, BpfInsn::LdMapFd { fd: 1, .. }))
            );
            assert!(insns.iter().any(|i| matches!(i, BpfInsn::Call { imm: 1 })));
            assert!(insns.iter().any(|i| matches!(i, BpfInsn::JeqImm { .. })));

            let insns = gen_idiom(seed, Idiom::RingbufReserveSubmit);
            assert!(
                insns
                    .iter()
                    .any(|i| matches!(i, BpfInsn::Call { imm: 131 }))
            );
            assert!(
                insns
                    .iter()
                    .any(|i| matches!(i, BpfInsn::Call { imm: 132 | 133 }))
            );

            let insns = gen_idiom(seed, Idiom::DynptrRoundtrip);
            assert!(
                insns
                    .iter()
                    .any(|i| matches!(i, BpfInsn::Call { imm: 197 }))
            );
            assert!(
                insns
                    .iter()
                    .any(|i| matches!(i, BpfInsn::Call { imm: 202 }))
            );
            assert!(
                insns
                    .iter()
                    .any(|i| matches!(i, BpfInsn::Call { imm: 201 }))
            );
            assert!(
                insns
                    .iter()
                    .any(|i| matches!(i, BpfInsn::Call { imm: 203 }))
            );

            let insns = gen_idiom(seed, Idiom::PacketBoundsCheck);
            assert!(insns.iter().any(|i| matches!(i, BpfInsn::LdAbs { .. })));
            assert!(
                insns
                    .iter()
                    .any(|i| matches!(i, BpfInsn::StMem { .. })
                        || matches!(i, BpfInsn::LdMem { .. }))
            );

            let insns = gen_idiom(seed, Idiom::NestedBoundedLoop);
            let back_edges = insns
                .iter()
                .filter(|i| match i {
                    BpfInsn::Jlt { offset, .. } | BpfInsn::JgtImm { offset, .. } => *offset < 0,
                    _ => false,
                })
                .count();
            assert!(back_edges >= 2, "nested loop seed {seed}");

            let insns = gen_idiom(seed, Idiom::SpeculativePointerSanitize);
            assert!(insns.iter().any(|i| matches!(i, BpfInsn::AndImm { .. })));
            assert!(insns.iter().any(|i| matches!(i, BpfInsn::AddReg { .. })));

            let insns = gen_idiom(seed, Idiom::AtomicCmpxchg);
            assert!(insns.iter().any(|i| matches!(i, BpfInsn::Atomic { .. })));

            let insns = gen_idiom(seed, Idiom::UnwindPath);
            assert!(insns.iter().any(|i| matches!(i, BpfInsn::CallSub { .. })));
            assert!(
                insns
                    .iter()
                    .any(|i| matches!(i, BpfInsn::UnwindGoto { .. }))
            );
            assert!(
                insns
                    .iter()
                    .any(|i| matches!(i, BpfInsn::UnwindExit | BpfInsn::Exit))
            );
        }
    }

    fn is_compare(insn: &BpfInsn) -> bool {
        matches!(
            insn,
            BpfInsn::Jeq { .. }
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
        )
    }
}
