//! qemu guest agent: verify raw eBPF programs through the real kernel
//! verifier inside the bpf-next guest and print a single machine-
//! readable line per program, matching the format the host-side fuzz
//! campaign parses (`src/fuzz/qemu.rs::parse_agent_verdict`):
//!
//! ```text
//! ACCEPT
//! REJECT <reason text> insn_idx=<n> errno=<n>
//! ```
//!
//! Usage (invoked by the guest init loop / run.sh):
//!
//! ```sh
//! /sbin/agent [--strict] [--caps <mode>] [--prog-type <type>] [--flags <spec>] <program-file>...
//! ```
//!
//! Per-job sidecars `<file>.progtype`, `<file>.maps` and `<file>.flags`
//! are read while the agent still has full privileges, before the
//! capability drop. For maps, a missing/unusable sidecar falls back to a
//! synthetic registry where every referenced fd maps to the ARRAY
//! default (4-byte key, 8-byte value, 1 entry) — the guest-side analog
//! of `load_with_kernel_maps`.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;

use rand_verifier::env::{MapInfo, MapType};
use rand_verifier::krun::{
    CapMode, KernelOutcome, KernelTestRun, LoadOptions, ProgFlags, TestRunInput, drop_caps,
    load_and_test_run, load_with_kernel_maps_opts, referenced_map_fds,
};

/// Synthetic map registry: every referenced fd maps to the ARRAY
/// default (key 4, value 8, max_entries 1) — the same shape the
/// fuzzer's generated programs expect (mini's default test map).
fn default_maps(insns: &[u8]) -> HashMap<u32, MapInfo> {
    let mut maps = HashMap::new();
    for fd in referenced_map_fds(insns) {
        maps.insert(
            fd,
            MapInfo {
                map_type: MapType::Array,
                key_size: 4,
                value_size: 8,
                max_entries: 1,
            },
        );
    }
    maps
}

fn format_kernel_verdict(outcome: &KernelOutcome) -> String {
    match outcome {
        KernelOutcome::Accept => "ACCEPT".to_string(),
        KernelOutcome::Reject {
            message, insn_idx, ..
        } => format!("REJECT {message} insn_idx={insn_idx} errno=0"),
        KernelOutcome::Privilege => "REJECT not-privileged errno=1".to_string(),
        KernelOutcome::NoErrorLine { errno } => format!("REJECT no-error-line errno={errno}"),
        KernelOutcome::InvalidProgram => "REJECT invalid-program errno=0".to_string(),
    }
}

/// Parsed command-line options. Values of `--caps`, `--prog-type` and
/// `--flags` are consumed as options and never appear in `files`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedArgs {
    caps: Option<CapMode>,
    strict: bool,
    prog_type: Option<u32>,
    flags: Option<String>,
    test_run: bool,
    files: Vec<String>,
}

impl ParsedArgs {
    fn cap_mode(&self) -> CapMode {
        self.caps.unwrap_or(if self.strict {
            CapMode::CapBpf
        } else {
            CapMode::Priv
        })
    }
}

fn parse_args(args: &[String]) -> Result<ParsedArgs, String> {
    let mut parsed = ParsedArgs {
        caps: None,
        strict: false,
        prog_type: None,
        flags: None,
        test_run: false,
        files: Vec::new(),
    };
    let mut end_options = false;
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        if end_options {
            parsed.files.push(arg.to_string());
            i += 1;
            continue;
        }
        match arg {
            "--" => {
                end_options = true;
                i += 1;
            }
            "--strict" => {
                parsed.strict = true;
                i += 1;
            }
            "--test-run" => {
                parsed.test_run = true;
                i += 1;
            }
            "--caps" => {
                let Some(value) = args.get(i + 1) else {
                    return Err("--caps needs a value".to_string());
                };
                match CapMode::parse(value) {
                    Some(mode) => parsed.caps = Some(mode),
                    None => return Err(format!("unknown --caps value {value}")),
                }
                i += 2;
            }
            "--prog-type" => {
                let Some(value) = args.get(i + 1) else {
                    return Err("--prog-type needs a value".to_string());
                };
                match rand_verifier::prog_type::ProgType::parse(value) {
                    Some(ty) => parsed.prog_type = Some(ty.id()),
                    None => return Err(format!("unknown --prog-type value {value}")),
                }
                i += 2;
            }
            "--flags" => {
                let Some(value) = args.get(i + 1) else {
                    return Err("--flags needs a value".to_string());
                };
                parsed.flags = Some(value.clone());
                i += 2;
            }
            _ => {
                parsed.files.push(arg.to_string());
                i += 1;
            }
        }
    }
    Ok(parsed)
}

fn read_sidecar(path: &str) -> Result<Option<String>, i32> {
    match fs::read_to_string(path) {
        Ok(text) => Ok(Some(text)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.raw_os_error().unwrap_or(-1)),
    }
}

/// Resolve the flags spec with precedence
/// per-job sidecar > CLI > env > none.
fn resolve_flags(
    sidecar: Option<&str>,
    cli: Option<&str>,
    env_spec: Option<&str>,
) -> Result<ProgFlags, String> {
    match sidecar.or(cli).or(env_spec) {
        None => Ok(ProgFlags::NONE),
        Some(spec) => ProgFlags::parse(spec).ok_or_else(|| format!("invalid flags spec {spec:?}")),
    }
}

fn parse_maps_text(text: &str) -> Option<HashMap<u32, MapInfo>> {
    let entries = serde_json::from_str::<HashMap<String, MapInfo>>(text).ok()?;
    let mut maps = HashMap::new();
    for (fd, info) in entries {
        if let Ok(fd) = fd.parse::<u32>() {
            maps.insert(fd, info);
        }
    }
    Some(maps)
}

/// Decode a hex string (lower/upper case) into bytes. Empty input is an
/// empty byte vector.
fn decode_hex(text: &str) -> Result<Vec<u8>, String> {
    let trimmed = text.trim();
    if !trimmed.is_ascii() || !trimmed.len().is_multiple_of(2) {
        return Err(format!("invalid hex string length {}", trimmed.len()));
    }
    let bytes = trimmed.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        let hi = (pair[0] as char)
            .to_digit(16)
            .ok_or_else(|| format!("invalid hex digit {:?}", pair[0] as char))?;
        let lo = (pair[1] as char)
            .to_digit(16)
            .ok_or_else(|| format!("invalid hex digit {:?}", pair[1] as char))?;
        out.push(((hi << 4) | lo) as u8);
    }
    Ok(out)
}

/// Parse a `<file>.testrun` sidecar: `{"data_hex":"...",
/// "ctx_hex":"...","repeat":1}`. Missing fields default to empty
/// input and repeat 1.
fn parse_testrun_input(text: &str) -> Result<TestRunInput, String> {
    let value: serde_json::Value =
        serde_json::from_str(text).map_err(|e| format!("invalid JSON: {e}"))?;
    let obj = value
        .as_object()
        .ok_or_else(|| "sidecar must be a JSON object".to_string())?;
    let data_hex = match obj.get("data_hex") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(s)) => Some(s.as_str()),
        Some(_) => return Err("data_hex must be a string".to_string()),
    };
    let ctx_hex = match obj.get("ctx_hex") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(s)) => Some(s.as_str()),
        Some(_) => return Err("ctx_hex must be a string".to_string()),
    };
    let repeat = match obj.get("repeat") {
        None | Some(serde_json::Value::Null) => 1u32,
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| "repeat must be a non-negative integer".to_string())?;
            u32::try_from(n).map_err(|_| "repeat does not fit in u32".to_string())?
        }
    };
    Ok(TestRunInput {
        data: decode_hex(data_hex.unwrap_or(""))?,
        ctx: decode_hex(ctx_hex.unwrap_or(""))?,
        repeat,
    })
}

fn encode_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{:02x}", b));
    }
    out
}

/// Render the second stdout protocol line payload with deterministic
/// key order (`retval`, `data_out_hex`, `ctx_out_hex`, `duration`) and
/// lowercase hex. Absent values are JSON null.
fn format_testrun_json(result: &KernelTestRun) -> String {
    let retval = result
        .retval
        .map(|v| v.to_string())
        .unwrap_or_else(|| "null".to_string());
    let data_out = result
        .data_out
        .as_deref()
        .map(|b| format!("\"{}\"", encode_hex(b)))
        .unwrap_or_else(|| "null".to_string());
    let ctx_out = result
        .ctx_out
        .as_deref()
        .map(|b| format!("\"{}\"", encode_hex(b)))
        .unwrap_or_else(|| "null".to_string());
    let duration = result
        .duration
        .map(|v| v.to_string())
        .unwrap_or_else(|| "null".to_string());
    format!(
        "{{\"retval\":{retval},\"data_out_hex\":{data_out},\"ctx_out_hex\":{ctx_out},\"duration\":{duration}}}"
    )
}

fn log_output_path(
    job_path: &str,
    log_dir: Option<&str>,
    log_file: Option<&str>,
) -> Option<PathBuf> {
    if let Some(file) = log_file.filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(file));
    }
    let dir = log_dir.filter(|s| !s.is_empty())?;
    let stem = Path::new(job_path).file_stem()?.to_string_lossy();
    Some(Path::new(dir).join(format!("{stem}.log")))
}

/// Best-effort persistence of the full verifier log (AGENT_LOG_DIR /
/// AGENT_LOG_FILE); never changes the stdout verdict protocol.
fn persist_verifier_log(job_path: &str, log: &str) -> Result<(), String> {
    let log_file = env::var("AGENT_LOG_FILE").ok();
    let log_dir = env::var("AGENT_LOG_DIR").ok();
    let Some(path) = log_output_path(job_path, log_dir.as_deref(), log_file.as_deref()) else {
        return Ok(());
    };
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        let _ = fs::create_dir_all(parent);
    }
    fs::write(&path, log).map_err(|e| {
        format!(
            "cannot write log path={} errno={}",
            path.display(),
            e.raw_os_error().unwrap_or(-1)
        )
    })
}

struct JobPayload {
    job_path: String,
    data: Vec<u8>,
    prog_type: u32,
    maps: HashMap<u32, MapInfo>,
    prog_flags: ProgFlags,
    testrun: Option<TestRunInput>,
    diagnostics: Vec<String>,
}

fn run_program_bytes(job: &JobPayload) {
    // Full verifier log (level 2) is the default since #142: level 1
    // drops the first error line on errno=28 programs (K-2), which made
    // a plain bounded loop look like "no-error-line errno=28".
    // AGENT_LOG=0 opts back into level 1 for throughput runs.
    let log_level = match env::var("AGENT_LOG").ok().as_deref() {
        Some("0") => 1,
        _ => 2,
    };
    let opts = LoadOptions {
        log_level,
        prog_type: job.prog_type,
        prog_flags: job.prog_flags,
        expected_attach_type: None,
    };
    let (outcome, log, testrun) = if let Some(input) = job.testrun.clone() {
        let result = load_and_test_run(&job.data, &job.maps, opts, input);
        (result.outcome.clone(), result.log.clone(), Some(result))
    } else {
        let (outcome, log) = load_with_kernel_maps_opts(&job.data, &job.maps, opts);
        // a 4 MiB buffer still runs out on pathological state dumps: retry
        // once with the error-only log so the verdict is never lost
        let (outcome, log) = match outcome {
            KernelOutcome::NoErrorLine { errno: 28 } if log_level > 1 => {
                let retry_opts = LoadOptions {
                    log_level: 1,
                    ..opts
                };
                load_with_kernel_maps_opts(&job.data, &job.maps, retry_opts)
            }
            other => (other, log),
        };
        (outcome, log, None)
    };
    let log_persist_err = persist_verifier_log(&job.job_path, &log).err();
    println!("{}", format_kernel_verdict(&outcome));
    if let Some(result) = testrun.as_ref()
        && matches!(outcome, KernelOutcome::Accept)
    {
        println!("TESTRUN {}", format_testrun_json(result));
    }
    if let Some(err) = log_persist_err {
        eprintln!("AGENT_LOG: {err}");
    }
    for diagnostic in &job.diagnostics {
        eprintln!("{diagnostic}");
    }
    if log_level >= 2 {
        eprintln!("AGENT_LOG: log len {} bytes", log.len());
        eprintln!("--- log head ---");
        eprintln!("{}", log.lines().take(30).collect::<Vec<_>>().join("\n"));
        eprintln!("--- log tail ---");
        eprintln!(
            "{}",
            log.lines()
                .rev()
                .take(20)
                .collect::<Vec<_>>()
                .iter()
                .rev()
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        );
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    // NB: do NOT print anything to stderr before the verdict — the guest
    // run.sh redirects stderr into the same out file, and the host parser
    // (src/fuzz/qemu.rs::parse_agent_verdict) keys off the first line,
    // which must be exactly `ACCEPT` or `REJECT ...`.
    let parsed = match parse_args(&args) {
        Ok(parsed) => parsed,
        Err(msg) => {
            eprintln!("{msg}");
            process::exit(2);
        }
    };
    if parsed.files.is_empty() {
        eprintln!(
            "usage: agent [--strict] [--caps <mode>] [--prog-type <type>] [--flags <spec>] [--test-run] <program-file>..."
        );
        process::exit(2);
    }
    let caps = parsed.cap_mode();
    let base_prog_type = parsed.prog_type.unwrap_or_else(|| {
        env::var("AGENT_PROG_TYPE")
            .ok()
            .and_then(|v| rand_verifier::prog_type::ProgType::parse(&v))
            .unwrap_or_default()
            .id()
    });
    let cli_flags = parsed.flags;
    let env_flags = env::var("AGENT_FLAGS").ok();
    let env_test_run = matches!(env::var("AGENT_TEST_RUN").ok().as_deref(), Some("1"));

    // Read every program file and sidecar FIRST, while we still have full
    // root privileges: the 9p share can surface host-owned files that the
    // (dropped-privilege) agent cannot open afterwards. Dropping caps is
    // only safe once the bytes and sidecars are in memory.
    let mut payloads: Vec<JobPayload> = Vec::new();
    let mut flags_error: Option<String> = None;
    for f in &parsed.files {
        let mut diagnostics = Vec::new();
        // a `<file>.progtype` sidecar carries the program type of this
        // job (#135); it wins over the global setting
        let job_type = match read_sidecar(&format!("{f}.progtype")) {
            Ok(Some(v)) => rand_verifier::prog_type::ProgType::parse(v.trim())
                .map(|t| t.id())
                .unwrap_or(base_prog_type),
            Ok(None) => base_prog_type,
            Err(errno) => {
                diagnostics.push(format!(
                    "cannot-read progtype sidecar path={f}.progtype errno={errno}"
                ));
                base_prog_type
            }
        };
        // per-job `<file>.flags` sidecar > --flags CLI > AGENT_FLAGS env
        let job_flags = match read_sidecar(&format!("{f}.flags")) {
            Ok(sidecar) => resolve_flags(
                sidecar.as_deref(),
                cli_flags.as_deref(),
                env_flags.as_deref(),
            ),
            Err(errno) => Err(format!(
                "cannot-read flags sidecar path={f}.flags errno={errno}"
            )),
        };
        let job_flags = match job_flags {
            Ok(flags) => flags,
            Err(msg) => {
                if flags_error.is_none() {
                    flags_error = Some(msg);
                }
                continue;
            }
        };
        let maps_path = format!("{f}.maps");
        let sidecar_maps = if Path::new(&maps_path).is_file() {
            match read_sidecar(&maps_path) {
                Ok(Some(text)) => match parse_maps_text(&text) {
                    Some(maps) => maps,
                    None => {
                        diagnostics.push(format!(
                            "warning: ignoring unparseable maps sidecar {maps_path}"
                        ));
                        HashMap::new()
                    }
                },
                Ok(None) => HashMap::new(),
                Err(errno) => {
                    diagnostics.push(format!(
                        "cannot-read maps sidecar path={maps_path} errno={errno}"
                    ));
                    HashMap::new()
                }
            }
        } else {
            HashMap::new()
        };
        // `<file>.testrun` JSON sidecar automatically enables the
        // BPF_PROG_TEST_RUN transport for this job; --test-run /
        // AGENT_TEST_RUN=1 enables it with the default input when the
        // sidecar is absent. Read before the capability drop and treat a
        // malformed sidecar as a diagnostic (never corrupting the verdict
        // first line) while skipping the test run.
        let testrun_path = format!("{f}.testrun");
        let testrun = match read_sidecar(&testrun_path) {
            Ok(Some(text)) => match parse_testrun_input(&text) {
                Ok(input) => Some(input),
                Err(msg) => {
                    diagnostics.push(format!(
                        "warning: ignoring malformed testrun sidecar {testrun_path}: {msg}"
                    ));
                    None
                }
            },
            Ok(None) => {
                if parsed.test_run || env_test_run {
                    Some(TestRunInput::default())
                } else {
                    None
                }
            }
            Err(errno) => {
                diagnostics.push(format!(
                    "cannot-read testrun sidecar path={testrun_path} errno={errno}"
                ));
                None
            }
        };
        match fs::read(f) {
            Ok(data) => {
                let maps = if sidecar_maps.is_empty() {
                    default_maps(&data)
                } else {
                    sidecar_maps
                };
                payloads.push(JobPayload {
                    job_path: f.clone(),
                    data,
                    prog_type: job_type,
                    maps,
                    prog_flags: job_flags,
                    testrun,
                    diagnostics,
                });
            }
            Err(e) => {
                if flags_error.is_none() {
                    println!("REJECT cannot-read job file errno=2");
                    eprintln!(
                        "cannot-read detail: path={f} errno={}",
                        e.raw_os_error().unwrap_or(-1)
                    );
                    return;
                }
            }
        }
    }
    if let Some(msg) = flags_error {
        println!("REJECT invalid-flags errno=22");
        eprintln!("invalid-flags detail: {msg}");
        return;
    }
    if caps != CapMode::Priv && drop_caps(caps).is_err() {
        // A failed capability drop must never fall back to a privileged
        // kernel verdict. The host classifies this as infrastructure skip.
        for _ in &payloads {
            println!("REJECT not-privileged errno=1");
        }
        return;
    }
    for job in &payloads {
        run_program_bytes(job);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand_verifier::klog::ReasonCategory;

    #[test]
    fn rejection_output_preserves_instruction_index() {
        let outcome = KernelOutcome::Reject {
            insn_idx: 7,
            message: "invalid mem access".into(),
            category: ReasonCategory::PointerArith,
        };
        assert_eq!(
            format_kernel_verdict(&outcome),
            "REJECT invalid mem access insn_idx=7 errno=0"
        );
    }

    #[test]
    fn capability_mode_parsing_rejects_unknown_values() {
        assert_eq!(CapMode::parse("--strict"), None);
        assert_eq!(CapMode::parse("cap-bpf"), Some(CapMode::CapBpf));
        assert_eq!(CapMode::parse("unpriv"), Some(CapMode::Unpriv));
    }

    #[test]
    fn parse_args_consumes_option_values_and_collects_only_files() {
        let args: Vec<String> = [
            "--caps",
            "unpriv",
            "--prog-type",
            "xdp",
            "--flags",
            "rnd-hi32,state-freq",
            "job-a.bin",
            "job-b.bin",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let parsed = parse_args(&args).unwrap();
        assert_eq!(parsed.caps, Some(CapMode::Unpriv));
        assert_eq!(parsed.prog_type, Some(6));
        assert_eq!(parsed.flags.as_deref(), Some("rnd-hi32,state-freq"));
        assert_eq!(parsed.files, vec!["job-a.bin", "job-b.bin"]);
        assert_eq!(parsed.cap_mode(), CapMode::Unpriv);
    }

    #[test]
    fn parse_args_strict_defaults_and_caps_overrides_strict() {
        let strict_only: Vec<String> = ["--strict", "job.bin"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let parsed = parse_args(&strict_only).unwrap();
        assert!(parsed.strict);
        assert_eq!(parsed.cap_mode(), CapMode::CapBpf);
        assert_eq!(parsed.files, vec!["job.bin"]);

        let both: Vec<String> = ["--strict", "--caps", "priv", "job.bin"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let parsed = parse_args(&both).unwrap();
        assert_eq!(parsed.cap_mode(), CapMode::Priv);
        assert_eq!(parsed.files, vec!["job.bin"]);
    }

    #[test]
    fn parse_args_last_repeated_option_wins_and_double_dash_ends_options() {
        let args: Vec<String> = [
            "--flags",
            "rnd-hi32",
            "--flags",
            "reg-invariants",
            "--",
            "--flags",
            "literal-file.bin",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let parsed = parse_args(&args).unwrap();
        assert_eq!(parsed.flags.as_deref(), Some("reg-invariants"));
        assert_eq!(
            parsed.files,
            vec!["--flags".to_string(), "literal-file.bin".to_string()]
        );
    }

    #[test]
    fn parse_args_rejects_missing_or_unknown_option_values() {
        for args in [
            vec!["--caps"],
            vec!["--prog-type"],
            vec!["--flags"],
            vec!["--caps", "bogus", "job.bin"],
            vec!["--prog-type", "not-a-type", "job.bin"],
        ] {
            let owned: Vec<String> = args.iter().map(|s| s.to_string()).collect();
            assert!(parse_args(&owned).is_err(), "expected error for {args:?}");
        }
    }

    #[test]
    fn flags_precedence_sidecar_over_cli_over_env_over_none() {
        assert_eq!(
            resolve_flags(Some("state-freq"), Some("rnd-hi32"), Some("reg-invariants")),
            Ok(ProgFlags::TEST_STATE_FREQ)
        );
        assert_eq!(
            resolve_flags(None, Some("rnd-hi32"), Some("reg-invariants")),
            Ok(ProgFlags::TEST_RND_HI32)
        );
        assert_eq!(
            resolve_flags(None, None, Some("reg-invariants")),
            Ok(ProgFlags::TEST_REG_INVARIANTS)
        );
        assert_eq!(resolve_flags(None, None, None), Ok(ProgFlags::NONE));
        assert_eq!(
            resolve_flags(Some("none\n"), Some("rnd-hi32"), None),
            Ok(ProgFlags::NONE)
        );
        assert_eq!(
            resolve_flags(None, Some("rnd-hi32+state-freq"), None),
            Ok(ProgFlags::TEST_RND_HI32.union(ProgFlags::TEST_STATE_FREQ))
        );
    }

    #[test]
    fn flags_precedence_invalid_winner_is_rejected() {
        assert!(resolve_flags(Some("bogus"), Some("rnd-hi32"), None).is_err());
        assert!(resolve_flags(None, Some(""), Some("rnd-hi32")).is_err());
        assert!(resolve_flags(None, None, Some("bogus")).is_err());
    }

    #[test]
    fn default_maps_uses_array_default_for_referenced_fds() {
        let mut insn = vec![0u8; 16];
        insn[0] = 0x18;
        insn[1] = 0x10;
        insn[4..8].copy_from_slice(&5u32.to_le_bytes());
        let maps = default_maps(&insn);
        assert_eq!(maps.len(), 1);
        assert_eq!(
            maps.get(&5),
            Some(&MapInfo {
                map_type: MapType::Array,
                key_size: 4,
                value_size: 8,
                max_entries: 1,
            })
        );
    }

    #[test]
    fn log_output_path_uses_job_stem_and_explicit_file() {
        assert_eq!(
            log_output_path("/mnt/host/job/name.bin", Some("/mnt/host/log"), None),
            Some(PathBuf::from("/mnt/host/log/name.log"))
        );
        assert_eq!(
            log_output_path(
                "/mnt/host/job/name.bin",
                Some("/mnt/host/log"),
                Some("/tmp/explicit.log")
            ),
            Some(PathBuf::from("/tmp/explicit.log"))
        );
        assert_eq!(log_output_path("/mnt/host/job/name.bin", None, None), None);
        assert_eq!(
            log_output_path("/mnt/host/job/name.bin", Some(""), Some("")),
            None
        );
    }

    #[test]
    fn parse_args_enables_test_run_flag() {
        let args: Vec<String> = ["--test-run", "--strict", "job.bin"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let parsed = parse_args(&args).unwrap();
        assert!(parsed.test_run);
        assert!(parsed.strict);
        assert_eq!(parsed.files, vec!["job.bin"]);
    }

    #[test]
    fn parse_testrun_sidecar_decodes_inputs_and_defaults() {
        let input =
            parse_testrun_input(r#"{"data_hex":"0001ff","ctx_hex":"ABcd","repeat":3}"#).unwrap();
        assert_eq!(input.data, vec![0x00, 0x01, 0xff]);
        assert_eq!(input.ctx, vec![0xab, 0xcd]);
        assert_eq!(input.repeat, 3);

        let default = parse_testrun_input("{}").unwrap();
        assert!(default.data.is_empty());
        assert!(default.ctx.is_empty());
        assert_eq!(default.repeat, 1);
    }

    #[test]
    fn parse_testrun_sidecar_rejects_malformed_input() {
        for text in [
            "not json",
            "[]",
            r#"{"data_hex":"0"}"#,
            r#"{"data_hex":"zz"}"#,
            r#"{"data_hex":5}"#,
            r#"{"ctx_hex":true}"#,
            r#"{"repeat":-1}"#,
            r#"{"repeat":1.5}"#,
            r#"{"repeat":99999999999}"#,
        ] {
            assert!(
                parse_testrun_input(text).is_err(),
                "expected error for {text}"
            );
        }
    }

    #[test]
    fn testrun_json_is_deterministic_with_lowercase_hex() {
        let result = KernelTestRun {
            outcome: KernelOutcome::Accept,
            log: String::new(),
            retval: Some(42),
            data_out: Some(vec![0x0a, 0xbc]),
            ctx_out: None,
            duration: Some(7),
            map_values: Default::default(),
            test_run_errno: None,
            map_lookup_error: None,
        };
        assert_eq!(
            format_testrun_json(&result),
            r#"{"retval":42,"data_out_hex":"0abc","ctx_out_hex":null,"duration":7}"#
        );
        let failed = KernelTestRun {
            retval: None,
            data_out: None,
            ctx_out: Some(vec![0xff]),
            duration: None,
            test_run_errno: Some(22),
            ..result
        };
        assert_eq!(
            format_testrun_json(&failed),
            r#"{"retval":null,"data_out_hex":null,"ctx_out_hex":"ff","duration":null}"#
        );
    }
}
