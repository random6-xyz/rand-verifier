//! Integration tests for the runtime_validate differential tool and the
//! guest agent's `TESTRUN` transport protocol (unprivileged-safe: the
//! host kernel column may skip with EPERM, which is still exit 0).

use std::path::{Path, PathBuf};
use std::process::Command;

fn runtime_validate_bin() -> &'static str {
    env!("CARGO_BIN_EXE_runtime_validate")
}

fn agent_bin() -> &'static str {
    env!("CARGO_BIN_EXE_agent")
}

const MINIMAL_EXIT_PATH: &str = "tests/programs/accept/minimal_exit";

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rv-validate-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_merged(program: &str, args: &[&str], out_path: &Path) -> std::process::ExitStatus {
    Command::new("sh")
        .arg("-c")
        .arg("out=\"$1\"; shift; exec \"$@\" > \"$out\" 2>&1")
        .arg("sh")
        .arg(out_path)
        .arg(program)
        .args(args)
        .status()
        .unwrap()
}

#[test]
fn usage_and_input_errors_exit_2() {
    let out = Command::new(runtime_validate_bin()).output().unwrap();
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("usage: runtime_validate"), "{stderr}");

    let out = Command::new(runtime_validate_bin())
        .args([MINIMAL_EXIT_PATH, "--nope"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));

    let out = Command::new(runtime_validate_bin())
        .args([MINIMAL_EXIT_PATH, "--data-hex", "zz"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));

    let out = Command::new(runtime_validate_bin())
        .args([MINIMAL_EXIT_PATH, "--ctx-hex", "0"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));

    let out = Command::new(runtime_validate_bin())
        .args([MINIMAL_EXIT_PATH, "--kernel", "qemu"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("--qemu-dir"), "{stderr}");
}

#[test]
fn qemu_precheck_requires_share_and_guest_ready() {
    let dir = scratch("qemu-precheck");
    // Share directory does not exist yet.
    let out = Command::new(runtime_validate_bin())
        .args([
            MINIMAL_EXIT_PATH,
            "--kernel",
            "qemu",
            "--qemu-dir",
            dir.join("missing").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("share directory missing"), "{stderr}");

    // Share exists but guest-ready is absent.
    let out = Command::new(runtime_validate_bin())
        .args([
            MINIMAL_EXIT_PATH,
            "--kernel",
            "qemu",
            "--qemu-dir",
            dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("guest-ready"), "{stderr}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn host_minimal_exit_report_json_and_artifacts() {
    let dir = scratch("host-json");
    let out = Command::new(runtime_validate_bin())
        .args([
            MINIMAL_EXIT_PATH,
            "--json",
            "--out-dir",
            dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "{:?}", out.status);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let report: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap();
    for key in [
        "compared",
        "agree",
        "mismatches",
        "kernel",
        "retval_kernel",
        "retval_runtime",
        "map_writes",
        "runtime_status",
        "kernel_message",
    ] {
        assert!(report.get(key).is_some(), "missing key {key}: {report}");
    }
    assert_eq!(report["kernel"], "host");
    assert_eq!(report["runtime_status"], "clean");
    let compared = report["compared"].as_bool().unwrap();
    let agree = report["agree"].as_bool().unwrap();
    if compared {
        assert!(agree, "{report}");
        assert_eq!(report["retval_kernel"], 0);
        assert_eq!(report["retval_runtime"], 0);
        assert!(report["mismatches"].as_array().unwrap().is_empty());
    } else {
        // Unprivileged host: explicit skip, never agreement.
        assert!(!agree, "{report}");
        assert!(
            report["skipped_reason"]
                .as_str()
                .is_some_and(|s| !s.is_empty()),
            "{report}"
        );
        assert!(report["mismatches"].as_array().unwrap().is_empty());
    }
    let report_file = std::fs::read_to_string(dir.join("report.json")).unwrap();
    assert_eq!(report_file, stdout.trim());
    assert!(dir.join("input.json").is_file());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn quiet_suppresses_stdout_report() {
    let out = Command::new(runtime_validate_bin())
        .args([MINIMAL_EXIT_PATH, "--quiet"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert!(out.stdout.is_empty(), "{:?}", out.stdout);
}

#[test]
fn agent_malformed_testrun_sidecar_keeps_first_line_and_skips_testrun() {
    let dir = scratch("agent-malformed");
    let prog = dir.join("prog.bin");
    std::fs::copy(MINIMAL_EXIT_PATH, &prog).unwrap();
    std::fs::write(dir.join("prog.bin.testrun"), "{not json").unwrap();
    let out_path = dir.join("out.txt");
    let status = run_merged(
        agent_bin(),
        &[prog.to_str().unwrap(), "--test-run"],
        &out_path,
    );
    assert_eq!(status.code(), Some(0));
    let text = std::fs::read_to_string(&out_path).unwrap();
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    assert!(
        lines[0] == "ACCEPT" || lines[0].starts_with("REJECT "),
        "first line corrupted: {text}"
    );
    assert!(
        text.contains("malformed testrun sidecar"),
        "diagnostic missing: {text}"
    );
    assert!(
        !lines.iter().any(|l| l.starts_with("TESTRUN ")),
        "malformed sidecar must skip test run: {text}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn agent_valid_testrun_sidecar_emits_well_formed_second_line_on_accept() {
    let dir = scratch("agent-valid");
    let prog = dir.join("prog.bin");
    std::fs::copy(MINIMAL_EXIT_PATH, &prog).unwrap();
    let data_hex = "00".repeat(64);
    let sidecar = format!("{{\"data_hex\":\"{data_hex}\",\"ctx_hex\":\"\",\"repeat\":1}}");
    std::fs::write(dir.join("prog.bin.testrun"), sidecar).unwrap();
    let out_path = dir.join("out.txt");
    let status = run_merged(agent_bin(), &[prog.to_str().unwrap()], &out_path);
    assert_eq!(status.code(), Some(0));
    let text = std::fs::read_to_string(&out_path).unwrap();
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    assert!(
        lines[0] == "ACCEPT" || lines[0].starts_with("REJECT "),
        "first line corrupted: {text}"
    );
    if lines[0] == "ACCEPT" {
        let testrun_line = lines
            .get(1)
            .expect("accepted agent must print TESTRUN second line");
        let payload = testrun_line
            .strip_prefix("TESTRUN ")
            .unwrap_or_else(|| panic!("second line is not TESTRUN: {text}"));
        let value: serde_json::Value = serde_json::from_str(payload).unwrap();
        for key in ["retval", "data_out_hex", "ctx_out_hex", "duration"] {
            assert!(value.get(key).is_some(), "missing {key}: {payload}");
        }
        assert_eq!(value["retval"], 0);
        let keys: Vec<&str> = payload
            .split(',')
            .map(|part| {
                part.trim_start_matches('{')
                    .split(':')
                    .next()
                    .unwrap()
                    .trim_matches('"')
            })
            .collect();
        assert_eq!(
            keys,
            vec!["retval", "data_out_hex", "ctx_out_hex", "duration"]
        );
        assert!(value["data_out_hex"].as_str().is_some());
        assert!(value["ctx_out_hex"].as_str().is_some());
        assert!(value["duration"].as_u64().is_some());
    } else {
        assert!(!text.contains("TESTRUN "), "{text}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn agent_test_run_flag_without_sidecar_uses_default_input() {
    let dir = scratch("agent-flag");
    let prog = dir.join("prog.bin");
    std::fs::copy(MINIMAL_EXIT_PATH, &prog).unwrap();
    let out_path = dir.join("out.txt");
    let status = run_merged(
        agent_bin(),
        &[prog.to_str().unwrap(), "--test-run"],
        &out_path,
    );
    assert_eq!(status.code(), Some(0));
    let text = std::fs::read_to_string(&out_path).unwrap();
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    assert!(
        lines[0] == "ACCEPT" || lines[0].starts_with("REJECT "),
        "first line corrupted: {text}"
    );
    // With the default empty packet a socket filter test run fails in the
    // kernel (EINVAL); the agent still emits the four-key TESTRUN line
    // with null observation fields when the load was accepted.
    if lines[0] == "ACCEPT" {
        let payload = lines
            .get(1)
            .and_then(|l| l.strip_prefix("TESTRUN "))
            .unwrap_or_else(|| panic!("missing TESTRUN line: {text}"));
        let value: serde_json::Value = serde_json::from_str(payload).unwrap();
        assert!(value["retval"].is_null(), "{payload}");
        assert!(value["data_out_hex"].is_null(), "{payload}");
        assert!(value["ctx_out_hex"].is_null(), "{payload}");
        assert!(value["duration"].is_null(), "{payload}");
    } else {
        assert!(!text.contains("TESTRUN "), "{text}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
