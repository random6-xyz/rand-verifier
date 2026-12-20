//! Regression coverage for the issue #170 loop-complexity audit.
//!
//! `tests/data/loop-complexity/seed-20261013-2.bin` is the reduced
//! 29-iteration bounded loop recorded by the QEMU audit smoke
//! (`fuzz-out/qemu-audit-smoke/findings/kernel-overstrict-candidate-seed-20261013-2/`).
//! The mini and spec models accept it; the privileged kernel accepts it;
//! the strict (cap-bpf, no CAP_PERFMON) kernel rejects it with
//! `BPF program is too large. Processed 1000001 insn` while exploring a
//! speculative path (`docs/loop-complexity-audit.md`). That is a
//! kernel-side false reject, not a model gap, and must stay unwhitelisted
//! (the same mechanism also rejects the K-1b live false reject).

use rand_verifier::diff::{SideVerdict, whitelisted};
use rand_verifier::env::BpfVerifierEnv;
use rand_verifier::error::Verdict;
use rand_verifier::fuzz::insn_lib::encode;
use rand_verifier::fuzz::oracle::{Finding, classify_env_with_gap};
use rand_verifier::insn::{BpfInsn, Jmp32Op};
use rand_verifier::klog::ReasonCategory;
use rand_verifier::spec::{SpecVerdict, verify_spec_with};

const SEED_PROGRAM: &[u8] = include_bytes!("data/loop-complexity/seed-20261013-2.bin");
const KERNEL_STRICT_MESSAGE: &str = "BPF program is too large. Processed 1000001 insn";

fn verify_bytes(bytes: &[u8]) -> (BpfVerifierEnv, Verdict) {
    let mut env = BpfVerifierEnv::new();
    env.setup_prog_bytes(bytes).unwrap();
    let verdict = env.verify().unwrap();
    (env, verdict)
}

fn program_bytes(insns: &[BpfInsn]) -> Vec<u8> {
    insns.iter().flat_map(encode).collect()
}

#[test]
fn seed_20261013_2_mini_and_spec_accept_while_strict_kernel_budget_rejects() {
    assert_eq!(SEED_PROGRAM.len(), 7 * 8);
    // the reduced program is the generated bounded-loop idiom:
    // r0 = 0; r5 = 29; r9 = 0; r9 += 1; if r9 < r5 goto -2; r0 = r9; exit
    let expected = program_bytes(&[
        BpfInsn::MovImm { dst: 0, imm: 0 },
        BpfInsn::MovImm { dst: 5, imm: 29 },
        BpfInsn::MovImm { dst: 9, imm: 0 },
        BpfInsn::AddImm { dst: 9, imm: 1 },
        BpfInsn::Jlt {
            dst: 9,
            src: 5,
            offset: -2,
        },
        BpfInsn::MovReg { dst: 0, src: 9 },
        BpfInsn::Exit,
    ]);
    assert_eq!(SEED_PROGRAM, expected.as_slice());

    let (env, verdict) = verify_bytes(SEED_PROGRAM);
    assert!(matches!(verdict, Verdict::Safe), "{verdict:?}");
    assert_eq!(
        verify_spec_with(env.program_insns(), env.maps(), env.prog_type()),
        SpecVerdict::Accept
    );

    let mini = SideVerdict::Accept;
    let strict_kernel = SideVerdict::Reject {
        category: ReasonCategory::Complexity,
    };
    let (finding, gap) = classify_env_with_gap(
        &env,
        "seed-20261013-2",
        &mini,
        None,
        &strict_kernel,
        Some(KERNEL_STRICT_MESSAGE),
        true,
    );
    assert_eq!(gap, None);
    assert_eq!(finding, Finding::KernelOverstrictCandidate);

    // ... and no whitelist fingerprint may suppress it: the strict
    // speculative-path budget reject is a live kernel-side false reject
    // (tools/WHITELIST.md, K-1b shape).
    assert!(whitelisted("seed-20261013-2", &mini, &strict_kernel, None).is_none());
    assert!(whitelisted("loop4", &mini, &strict_kernel, None).is_none());

    // The privileged kernel ACCEPTs the same program; the spec is still
    // accept and mini/concrete remain accept/safe, so the oracle agrees.
    let (privileged_finding, privileged_gap) = classify_env_with_gap(
        &env,
        "seed-20261013-2",
        &mini,
        None,
        &SideVerdict::Accept,
        None,
        false,
    );
    assert_eq!(privileged_gap, None);
    assert_eq!(privileged_finding, Finding::Agree);
}

#[test]
fn thirty_two_bit_linear_loops_are_unrolled_without_scev() {
    // 32-bit counter compared with an immediate: mini and spec both
    // accept by explicit iteration (no SCEV recurrence is needed at 29
    // iterations).
    let loop32_jne_imm = program_bytes(&[
        BpfInsn::Mov32Imm { dst: 9, imm: 0 },
        BpfInsn::Add32Imm { dst: 9, imm: 1 },
        BpfInsn::Jmp32 {
            dst: 9,
            src: None,
            imm: Some(29),
            offset: -2,
            op: Jmp32Op::Ne,
        },
        BpfInsn::Mov32Reg { dst: 0, src: 9 },
        BpfInsn::Exit,
    ]);
    let (env, verdict) = verify_bytes(&loop32_jne_imm);
    assert!(matches!(verdict, Verdict::Safe), "{verdict:?}");
    assert_eq!(
        verify_spec_with(env.program_insns(), env.maps(), env.prog_type()),
        SpecVerdict::Accept
    );

    // The current mini loop budget is 256 re-analyses per loop head:
    // a 300-iteration bounded loop (which the SCEV/widening-capable
    // privileged kernel accepts) is an intentional mini Complexity
    // reject, covered by the `mini-complexity-budget` fingerprint.
    let loop300 = program_bytes(&[
        BpfInsn::MovImm { dst: 0, imm: 0 },
        BpfInsn::MovImm { dst: 5, imm: 300 },
        BpfInsn::MovImm { dst: 9, imm: 0 },
        BpfInsn::AddImm { dst: 9, imm: 1 },
        BpfInsn::Jlt {
            dst: 9,
            src: 5,
            offset: -2,
        },
        BpfInsn::MovReg { dst: 0, src: 9 },
        BpfInsn::Exit,
    ]);
    let (env, verdict) = verify_bytes(&loop300);
    let Verdict::Unsafe(failure) = verdict else {
        panic!("300-iteration loop must exceed the current mini loop budget");
    };
    assert!(
        failure.message.contains("back-edge exceeds max loops"),
        "{}",
        failure.message
    );
    let mini_reject = SideVerdict::Reject {
        category: ReasonCategory::Complexity,
    };
    assert_eq!(
        whitelisted(
            "seed-300",
            &mini_reject,
            &SideVerdict::Accept,
            Some(&failure.message)
        ),
        Some(
            "mini's exploration budget (max_states 1024 / max_steps) vs the kernel's much larger limits — intentional design limit (§6)"
        )
    );
    // Spec's visited-set loop exploration has a larger state budget and
    // accepts the same bounded 300-iteration loop.
    assert_eq!(
        verify_spec_with(env.program_insns(), env.maps(), env.prog_type()),
        SpecVerdict::Accept
    );
}
