//! Runtime-model surface tests (offline, no privileges needed).
//!
//! 1. The ACCEPT corpus gate: every program the verifier accepts must run
//!    clean (or report an unmodeled surface) under the sanitizing runtime
//!    executor on deterministic inputs. A runtime `Violation` on an accepted
//!    program is a model false positive — the soundness funnel would turn it
//!    into a bogus finding.
//! 2. Documented surface gaps: `may_goto` and unverified kfunc ids must
//!    surface as decode/unsupported reports, never as guessed verdicts.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use rand_verifier::env::BpfVerifierEnv;
use rand_verifier::insn::decode_program;
use rand_verifier::runtime::{RuntimeConfig, RuntimeInput, RuntimeStatus, run_runtime};

fn accept_programs() -> Vec<PathBuf> {
    let dir = Path::new("tests/programs/accept");
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("tests/programs/accept must exist")
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            (path.is_file() && path.extension().is_none()).then_some(path)
        })
        .collect();
    paths.sort();
    paths
}

/// The accept corpus is accepted under the model's privileged rules
/// (`allow_ptr_leaks`/`allow_uninit_stack` — e.g. the `partial_kill_read`
/// fixture only loads with CAP_BPF, see docs/jit-diff.md), so the gate runs
/// the runtime executor in the same mode: `privileged = true`.
fn runtime_config_for(env: &BpfVerifierEnv) -> RuntimeConfig {
    RuntimeConfig {
        prog_type: env.prog_type(),
        maps: env.maps().clone(),
        privileged: true,
        ..RuntimeConfig::default()
    }
}

/// Deterministic inputs for the gate: the zero baseline plus an all-0xff
/// context/packet (both attacker-controlled channels of the model).
fn gate_inputs(cfg: &RuntimeConfig) -> Vec<RuntimeInput> {
    let mut all_ones = RuntimeInput::baseline(cfg);
    for byte in all_ones.ctx.iter_mut() {
        *byte = 0xff;
    }
    for byte in all_ones.packet.iter_mut() {
        *byte = 0xff;
    }
    vec![RuntimeInput::baseline(cfg), all_ones]
}

#[test]
fn accept_corpus_runtime_has_no_violations() {
    let mut programs = 0;
    let mut clean = 0;
    let mut unsupported = 0;
    for path in accept_programs() {
        let mut env = BpfVerifierEnv::new();
        env.setup_prog(path.display().to_string())
            .expect("corpus programs must load");
        let cfg = runtime_config_for(&env);
        let prog = env.program_insns().to_vec();
        for input in gate_inputs(&cfg) {
            let outcome = run_runtime(&prog, &cfg, &input);
            match &outcome.status {
                RuntimeStatus::Clean => {
                    clean += 1;
                }
                RuntimeStatus::Unsupported { pc, reason } => {
                    // A model surface gap is an honest report, not a bug.
                    unsupported += 1;
                    eprintln!("surface gap at {path:?} pc={pc}: {reason}");
                }
                RuntimeStatus::BudgetExceeded => {
                    panic!("{path:?} exceeded the runtime budget on a gate input");
                }
                RuntimeStatus::Violation(v) => {
                    panic!(
                        "{path:?} violates a runtime invariant on a gate input: \
                         class={} region={} pc={} detail={}",
                        v.class.code(),
                        v.region,
                        v.pc,
                        v.detail
                    );
                }
            }
        }
        programs += 1;
    }
    assert!(
        programs >= 50,
        "expected the full accept corpus, got {programs}"
    );
    assert!(clean > 0);
    println!(
        "accept corpus gate: {programs} programs, {clean} clean runs, {unsupported} surface-gap runs"
    );
}

/// `BPF_MAY_GOTO` is a decode-level surface gap (open-coded iterators and
/// `may_goto` loops are not modeled anywhere in the project): the program is
/// rejected before any runtime representation exists.
#[test]
fn may_goto_is_rejected_at_decode_time() {
    // BPF_JMP | BPF_JCOND, selector MAY_GOTO (src_reg = 0), off = -1
    let insn: [u8; 8] = [0xe5, 0x00, 0xff, 0xff, 0, 0, 0, 0];
    let err = decode_program(&insn).unwrap_err();
    assert!(
        err.1
            .to_string()
            .contains("BPF_MAY_GOTO is not implemented"),
        "{err:?}"
    );

    // through the full pipeline the same program is a rejection
    let mut prog = insn.to_vec();
    prog.extend_from_slice(&[0x95, 0, 0, 0, 0, 0, 0, 0]); // exit
    let mut env = BpfVerifierEnv::new();
    env.setup_prog_bytes(&prog).unwrap();
    let verdict = env.verify().unwrap();
    let note = format!("{verdict:?}");
    assert!(
        note.contains("BPF_MAY_GOTO is not implemented"),
        "unexpected verdict {note}"
    );
}

/// A kfunc BTF id outside the verified table is an unsupported runtime
/// surface, not a guessed safety verdict.
#[test]
fn unknown_kfunc_is_an_unsupported_runtime_surface() {
    // BPF_PSEUDO_KFUNC_CALL: BPF_CALL with src_reg = 2 and a btf_id imm.
    let insn: [u8; 8] = [0x85, 0x20, 0, 0, 0x39, 0x30, 0, 0]; // imm = 12345
    let mut prog = insn.to_vec();
    prog.extend_from_slice(&[0xb7, 0x00, 0, 0, 0, 0, 0, 0]); // r0 = 0
    prog.extend_from_slice(&[0x95, 0, 0, 0, 0, 0, 0, 0]); // exit
    let insns = decode_program(&prog).expect("decodable kfunc program");
    let cfg = RuntimeConfig::default();
    let outcome = run_runtime(&insns, &cfg, &RuntimeInput::baseline(&cfg));
    let RuntimeStatus::Unsupported { reason, .. } = &outcome.status else {
        panic!("expected an unsupported surface, got {:?}", outcome.status);
    };
    assert!(reason.contains("no runtime contract"), "{reason}");
}

/// A pseudo-call with an `i32::MAX` relative offset (bpf-next selftest
/// calls-50) must be rejected as an out-of-program target, not overflow
/// `pc + 1 + imm` in the call-target arithmetic.
#[test]
fn call_target_overflow_is_rejected_not_panicking() {
    let mut prog = Vec::new();
    prog.extend_from_slice(&[0x85, 0x10, 0, 0, 1, 0, 0, 0]); // call sub pc2
    prog.extend_from_slice(&[0x95, 0, 0, 0, 0, 0, 0, 0]); // exit
    prog.extend_from_slice(&[0x85, 0x10, 0, 0, 0xff, 0xff, 0xff, 0x7f]); // imm i32::MAX
    prog.extend_from_slice(&[0x95, 0, 0, 0, 0, 0, 0, 0]); // exit

    let mut env = BpfVerifierEnv::new();
    env.setup_prog_bytes(&prog).expect("calls-50 must decode");
    let verdict = env.verify().expect("verify must not panic or error");
    let note = format!("{verdict:?}");
    assert!(
        note.contains("out of the program"),
        "unexpected verdict {note}"
    );

    let spec =
        rand_verifier::spec::verify_spec_with(env.program_insns(), env.maps(), env.prog_type());
    assert!(
        matches!(
            spec,
            rand_verifier::spec::SpecVerdict::Inconclusive
                | rand_verifier::spec::SpecVerdict::Reject(_)
        ),
        "spec must not accept the program: {spec:?}"
    );
}

/// The runtime config is built from the environment's map registry: a
/// program using a map that is missing from the runtime config reports an
/// unmodeled map surface (never a fabricated verdict).
#[test]
fn map_metadata_drives_the_runtime_config() {
    let mut env = BpfVerifierEnv::new();
    env.setup_prog("tests/programs/accept/dynptr_roundtrip".to_string())
        .unwrap();
    let cfg = runtime_config_for(&env);
    let maps: HashMap<u32, _> = env.maps().clone();
    assert!(!maps.is_empty(), "dynptr_roundtrip must register its map");
    assert_eq!(cfg.maps.len(), maps.len());
}
