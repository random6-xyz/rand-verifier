//! gap_find CLI + runtime-gap pipeline regression tests (unprivileged).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use rand_verifier::fuzz::generator::Generator;
use rand_verifier::fuzz::idiom::Idiom;
use rand_verifier::fuzz::insn_lib::encode;
use rand_verifier::insn::{BpfInsn, MemSize};

fn gap_bin() -> &'static str {
    env!("CARGO_BIN_EXE_gap_find")
}

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rv-gap-it-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_prog(dir: &Path, name: &str, insns: &[BpfInsn]) -> PathBuf {
    let mut bytes = Vec::new();
    for insn in insns {
        bytes.extend_from_slice(&encode(insn));
    }
    let path = dir.join(name);
    let mut f = std::fs::File::create(&path).unwrap();
    f.write_all(&bytes).unwrap();
    path
}

fn unsafe_stack_write() -> Vec<BpfInsn> {
    vec![
        BpfInsn::MovReg { dst: 1, src: 10 },
        BpfInsn::AddImm { dst: 1, imm: -520 },
        BpfInsn::StMemImm {
            imm: 0,
            base: 1,
            offset: 0,
            size: MemSize::DW,
        },
        BpfInsn::MovImm { dst: 0, imm: 0 },
        BpfInsn::Exit,
    ]
}

fn safe_exit() -> Vec<BpfInsn> {
    vec![BpfInsn::MovImm { dst: 0, imm: 0 }, BpfInsn::Exit]
}

#[test]
fn usage_error_exits_3() {
    let out = Command::new(gap_bin()).output().unwrap();
    assert_eq!(out.status.code(), Some(3));
    let out = Command::new(gap_bin())
        .args(["--nope", "tests/programs/accept/minimal_exit"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(3));
}

#[test]
fn mock_accept_unsafe_is_a_finding() {
    let dir = scratch("unsafe");
    let prog = write_prog(&dir, "unsafe.bin", &unsafe_stack_write());
    let out = Command::new(gap_bin())
        .args([
            prog.to_str().unwrap(),
            "--assume-accept",
            "--no-fuzz",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1), "{:?}", out.status);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("\"verdict\":\"verifier-runtime-gap\""),
        "{stdout}"
    );
    assert!(stdout.contains("\"class\":\"G1\""), "{stdout}");
    assert!(
        stdout.contains("\"confirmation\":\"model-only\""),
        "{stdout}"
    );
    assert!(stdout.contains("\"root_cause\""), "{stdout}");
}

#[test]
fn safe_program_no_finding() {
    let dir = scratch("safe");
    let prog = write_prog(&dir, "safe.bin", &safe_exit());
    let out = Command::new(gap_bin())
        .args([prog.to_str().unwrap(), "--assume-accept", "--no-fuzz"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "{:?}", out.status);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("verdict: no-gap-found"), "{stdout}");
}

#[test]
fn kernel_reject_is_not_a_gap() {
    let dir = scratch("reject");
    let prog = write_prog(&dir, "unsafe.bin", &unsafe_stack_write());
    // model-only (skipped kernel) still reports the violation, but with
    // --kernel none it is classified as a model-only finding (exit 1)
    let out = Command::new(gap_bin())
        .args([prog.to_str().unwrap(), "--kernel", "none", "--no-fuzz"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1), "{:?}", out.status);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("verdict: model-only-violation"), "{stdout}");
}

#[test]
fn artifacts_and_reduction() {
    let dir = scratch("artifacts");
    let mut prog_insns = vec![
        // dead prefix instructions that reduction can delete
        BpfInsn::MovImm { dst: 8, imm: 1 },
        BpfInsn::AddImm { dst: 8, imm: 2 },
    ];
    prog_insns.extend(unsafe_stack_write());
    let prog = write_prog(&dir, "unsafe.bin", &prog_insns);
    let out_dir = dir.join("out");
    let out = Command::new(gap_bin())
        .args([
            prog.to_str().unwrap(),
            "--assume-accept",
            "--no-fuzz",
            "--reduce",
            "100",
            "--out-dir",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1), "{:?}", out.status);
    for name in [
        "prog.bin",
        "prog.dump",
        "report.json",
        "report.txt",
        "input.json",
        "reduced.bin",
        "reduced.dump",
    ] {
        assert!(out_dir.join(name).exists(), "missing {name}");
    }
    let reduced = std::fs::read(out_dir.join("reduced.bin")).unwrap();
    let original = std::fs::read(&prog).unwrap();
    assert!(reduced.len() < original.len(), "reduction must shrink");
    let text = std::fs::read_to_string(out_dir.join("report.txt")).unwrap();
    assert!(text.contains("G1"), "{text}");
}

#[test]
fn search_is_deterministic() {
    let dir = scratch("det");
    let prog = write_prog(&dir, "unsafe.bin", &unsafe_stack_write());
    let run = || {
        let out = Command::new(gap_bin())
            .args([
                prog.to_str().unwrap(),
                "--assume-accept",
                "--seed",
                "1234",
                "--max-enum",
                "64",
                "--fuzz-iters",
                "100",
                "--json",
            ])
            .output()
            .unwrap();
        String::from_utf8_lossy(&out.stdout).into_owned()
    };
    assert_eq!(run(), run());
}

/// P2-2 deterministic replay: the stored `input.json` artifact (with the
/// keyed helper/decision channels) re-executes the program and reproduces
/// the same violation, bit for bit across runs. A clean program replayed
/// with a valid input is not a finding.
#[test]
fn stored_input_replays_the_finding() {
    let dir = scratch("replay");
    let prog = write_prog(&dir, "unsafe.bin", &unsafe_stack_write());
    let out_dir = dir.join("out");
    let out = Command::new(gap_bin())
        .args([
            prog.to_str().unwrap(),
            "--assume-accept",
            "--no-fuzz",
            "--out-dir",
            out_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1), "{:?}", out.status);
    let original: serde_json::Value =
        serde_json::from_str(&String::from_utf8_lossy(&out.stdout)).unwrap();
    assert_eq!(original["verdict"], "verifier-runtime-gap");
    assert_eq!(original["status"], "kernel-accept+runtime-violation");
    assert!(
        original["signature"]
            .as_str()
            .unwrap()
            .starts_with("G1|pc="),
        "signature missing: {}",
        original["signature"]
    );
    let input_path = out_dir.join("input.json");
    assert!(input_path.exists(), "input.json artifact missing");

    let replay = || {
        let out = Command::new(gap_bin())
            .args([
                prog.to_str().unwrap(),
                "--assume-accept",
                "--no-fuzz",
                "--replay-input",
                input_path.to_str().unwrap(),
                "--json",
            ])
            .output()
            .unwrap();
        (
            out.status.code(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
        )
    };
    let (code, stdout) = replay();
    assert_eq!(code, Some(1), "stored input must reproduce the finding");
    assert_eq!(
        replay(),
        (code, stdout.clone()),
        "replay must be deterministic"
    );
    let replayed: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(replayed["replay"], serde_json::Value::Bool(true));
    assert_eq!(replayed["verdict"], "verifier-runtime-gap");
    // same violation at the same pc with the same class
    assert_eq!(
        replayed["violation"]["class"],
        original["violation"]["class"]
    );
    assert_eq!(replayed["violation"]["pc"], original["violation"]["pc"]);
    assert_eq!(replayed["input"], original["input"]);

    // a clean program replayed with a valid (all-zero) input is not a
    // finding: the replay contract is "exit 1 iff the input reproduces"
    let safe = write_prog(&dir, "safe.bin", &safe_exit());
    let clean_input = dir.join("clean-input.json");
    std::fs::write(&clean_input, "{\"ctx_hex\":\"0000\",\"packet_hex\":\"00\"}").unwrap();
    let out = Command::new(gap_bin())
        .args([
            safe.to_str().unwrap(),
            "--assume-accept",
            "--no-fuzz",
            "--replay-input",
            clean_input.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "{:?}", out.status);
    let clean: serde_json::Value =
        serde_json::from_str(&String::from_utf8_lossy(&out.stdout)).unwrap();
    assert_eq!(clean["replay"], serde_json::Value::Bool(true));
    assert_eq!(clean["verdict"], "no-gap-found");
}

/// #204 regression: a generated map_lookup_elem + bpf_dynptr_from_mem
/// (helper 197) program whose maps.json sidecar makes the runtime treat
/// the lookup result as a map-value pointer — no helper-arg G4 false
/// positive, and the helper calls actually execute.
#[test]
fn map_sidecar_keeps_dynptr_lookup_a_map_value_pointer() {
    let dir = scratch("map-dynptr");
    let (insns, meta) = Generator::new(1).gen_idiom_program_with_meta(Idiom::DynptrRoundtrip);
    let prog = write_prog(&dir, "dynptr.bin", &insns);
    std::fs::write(
        dir.join("maps.json"),
        meta.maps_sidecar_json().expect("map idiom sidecar"),
    )
    .unwrap();
    let out = Command::new(gap_bin())
        .args([
            prog.to_str().unwrap(),
            "--assume-accept",
            "--kernel",
            "none",
            "--no-fuzz",
            "--no-concolic",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "{:?}", out.status);
    let report: serde_json::Value =
        serde_json::from_str(&String::from_utf8_lossy(&out.stdout)).unwrap();
    assert_eq!(report["verdict"], "no-gap-found", "{report}");
    assert!(report["violation"].is_null(), "{report}");
    let helpers: Vec<i64> = report["trace"]["helper_calls"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["id"].as_i64().unwrap())
        .collect();
    assert!(helpers.contains(&1), "map_lookup_elem missing: {helpers:?}");
    assert!(
        helpers.contains(&197),
        "dynptr_from_mem missing: {helpers:?}"
    );
}

/// #204: gap_find writes maps.json alongside prog.bin and reloads it
/// when the saved program is run again without --maps.
#[test]
fn gap_find_artifacts_roundtrip_maps_json() {
    let dir = scratch("map-artifacts");
    let (insns, meta) = Generator::new(2).gen_idiom_program_with_meta(Idiom::DynptrRoundtrip);
    let prog = write_prog(&dir, "dynptr.bin", &insns);
    std::fs::write(
        dir.join("maps.json"),
        meta.maps_sidecar_json().expect("map idiom sidecar"),
    )
    .unwrap();
    let out_dir = dir.join("out");
    let out = Command::new(gap_bin())
        .args([
            prog.to_str().unwrap(),
            "--assume-accept",
            "--kernel",
            "none",
            "--no-fuzz",
            "--no-concolic",
            "--out-dir",
            out_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "{:?}", out.status);
    let saved_maps = std::fs::read_to_string(out_dir.join("maps.json"))
        .expect("maps.json must be written into the artifact directory");
    let parsed: std::collections::HashMap<u32, rand_verifier::env::MapInfo> =
        rand_verifier::env::parse_maps_json(&saved_maps).unwrap();
    assert_eq!(parsed, meta.map_registry());

    let saved_prog = out_dir.join("prog.bin");
    let replay = Command::new(gap_bin())
        .args([
            saved_prog.to_str().unwrap(),
            "--assume-accept",
            "--kernel",
            "none",
            "--no-fuzz",
            "--no-concolic",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(replay.status.code(), Some(0), "{:?}", replay.status);
    let report: serde_json::Value =
        serde_json::from_str(&String::from_utf8_lossy(&replay.stdout)).unwrap();
    assert_eq!(
        report["verdict"], "no-gap-found",
        "maps.json next to prog.bin must be reloaded: {report}"
    );
    assert!(report["violation"].is_null(), "{report}");
}

#[test]
fn malformed_replay_input_is_an_error() {
    let dir = scratch("replay-bad");
    let prog = write_prog(&dir, "safe.bin", &safe_exit());
    let bad = dir.join("bad-input.json");
    std::fs::write(&bad, "{\"ctx_hex\":\"zz\"}").unwrap();
    let out = Command::new(gap_bin())
        .args([
            prog.to_str().unwrap(),
            "--replay-input",
            bad.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2), "{:?}", out.status);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("invalid replay input"), "{stderr}");
}
