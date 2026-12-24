//! runtime_validate: differential validation of the runtime model
//! against real kernel execution via `BPF_PROG_TEST_RUN`.
//!
//! A program accepted by the kernel verifier is run twice with the same
//! deterministic input bytes: once by the kernel (`BPF_PROG_TEST_RUN` on
//! the host or through the QEMU guest agent's `TESTRUN` transport) and
//! once by the runtime executor (`src/runtime/exec.rs`). The return
//! value (`r0`/`retval`) and observable ARRAY map writes are compared.
//!
//! Exit codes: 0 = agreement or explicit skip (`compared=false` with a
//! `skipped_reason`), 1 = mismatch, 2 = usage or infrastructure error.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;

use rand_verifier::env::{MapInfo, MapType, maps_sidecar_paths};
use rand_verifier::fuzz::prng::mix_seed;
use rand_verifier::fuzz::qemu::{QemuBatch, QemuJobMeta};
use rand_verifier::insn::{BpfInsn, decode_program};
use rand_verifier::krun::{
    LoadOptions, ProgFlags, TestRunInput, drop_privileged_caps, load_and_test_run,
    referenced_map_fds,
};
use rand_verifier::prog_type::ProgType;
use rand_verifier::runtime::RuntimeConfig;
use rand_verifier::runtime::validate::{
    KernelObservation, compare_runtime_with_kernel, execute_runtime, hex_decode, hex_encode,
    parse_testrun_json, report_to_json, report_to_text,
};

const USAGE: &str = "usage: runtime_validate <program.bin> [options]\n\
\n\
options:\n\
  --kernel <host|qemu>   kernel test-run transport (default: host)\n\
  --qemu-dir <share>     qemu 9p share root (required for --kernel qemu)\n\
  --flags <spec>         verifier prog_flags (none|rnd-hi32|state-freq|reg-invariants)\n\
  --prog-type <type>     BPF program type (default: socket_filter)\n\
  --strict               drop CAP_PERFMON / CAP_SYS_ADMIN before host load\n\
  --privileged           allow_ptr_leaks rules in the runtime model\n\
  --seed <n>             deterministic 64-byte packet seed if --data-hex is omitted\n\
  --data-hex <hex>       packet input bytes (default: 64 zero bytes)\n\
  --ctx-hex <hex>        context input bytes (default: 192 zero bytes)\n\
  --repeat <n>           BPF_PROG_TEST_RUN repeat count (default: 1)\n\
  --out-dir <dir>        write report.json and input.json artifacts\n\
  --json                 print the JSON report instead of text\n\
  --quiet                suppress the report on stdout\n\
  -h, --help             show this help\n";

#[derive(Debug, Clone, PartialEq, Eq)]
struct Args {
    program: String,
    kernel: String,
    qemu_dir: Option<PathBuf>,
    prog_type: ProgType,
    prog_flags: ProgFlags,
    strict: bool,
    privileged: bool,
    seed: Option<u64>,
    data_hex: Option<String>,
    ctx_hex: Option<String>,
    repeat: u32,
    out_dir: Option<PathBuf>,
    json: bool,
    quiet: bool,
}

fn parse_args_from(argv: &[String]) -> Result<Args, String> {
    let mut program: Option<String> = None;
    let mut kernel = "host".to_string();
    let mut qemu_dir = None;
    let mut prog_type = ProgType::SocketFilter;
    let mut prog_flags = ProgFlags::NONE;
    let mut strict = false;
    let mut privileged = false;
    let mut seed = None;
    let mut data_hex = None;
    let mut ctx_hex = None;
    let mut repeat = 1u32;
    let mut out_dir = None;
    let mut json = false;
    let mut quiet = false;
    let mut end_options = false;

    let mut i = 0usize;
    let next = |i: &mut usize, flag: &str| -> Result<String, String> {
        *i += 1;
        argv.get(*i)
            .cloned()
            .ok_or_else(|| format!("missing value for {flag}"))
    };
    while i < argv.len() {
        let arg = argv[i].as_str();
        if end_options {
            if program.is_some() {
                return Err(format!("unexpected extra argument {arg}"));
            }
            program = Some(arg.to_string());
            i += 1;
            continue;
        }
        match arg {
            "-h" | "--help" => {
                print!("{USAGE}");
                process::exit(0);
            }
            "--" => {
                end_options = true;
                i += 1;
            }
            "--kernel" => {
                let v = next(&mut i, arg)?;
                if !matches!(v.as_str(), "host" | "qemu") {
                    return Err(format!("unknown --kernel mode {v} (host|qemu)"));
                }
                kernel = v;
                i += 1;
            }
            "--qemu-dir" => {
                qemu_dir = Some(PathBuf::from(next(&mut i, arg)?));
                i += 1;
            }
            "--flags" => {
                let v = next(&mut i, arg)?;
                prog_flags = ProgFlags::parse(&v).ok_or_else(|| format!("invalid --flags {v}"))?;
                i += 1;
            }
            "--prog-type" => {
                let v = next(&mut i, arg)?;
                prog_type = ProgType::parse(&v).ok_or_else(|| format!("unknown prog type {v}"))?;
                i += 1;
            }
            "--strict" => {
                strict = true;
                i += 1;
            }
            "--privileged" => {
                privileged = true;
                i += 1;
            }
            "--seed" => {
                seed = Some(
                    next(&mut i, arg)?
                        .parse::<u64>()
                        .map_err(|_| "invalid --seed".to_string())?,
                );
                i += 1;
            }
            "--data-hex" => {
                data_hex = Some(next(&mut i, arg)?);
                i += 1;
            }
            "--ctx-hex" => {
                ctx_hex = Some(next(&mut i, arg)?);
                i += 1;
            }
            "--repeat" => {
                repeat = next(&mut i, arg)?
                    .parse::<u32>()
                    .map_err(|_| "invalid --repeat".to_string())?;
                i += 1;
            }
            "--out-dir" => {
                out_dir = Some(PathBuf::from(next(&mut i, arg)?));
                i += 1;
            }
            "--json" => {
                json = true;
                i += 1;
            }
            "--quiet" => {
                quiet = true;
                i += 1;
            }
            a if a.starts_with('-') => return Err(format!("unknown flag {a}")),
            a => {
                if program.is_some() {
                    return Err(format!("unexpected extra argument {a}"));
                }
                program = Some(a.to_string());
                i += 1;
            }
        }
    }
    let program = program.ok_or_else(|| "missing program argument".to_string())?;
    Ok(Args {
        program,
        kernel,
        qemu_dir,
        prog_type,
        prog_flags,
        strict,
        privileged,
        seed,
        data_hex,
        ctx_hex,
        repeat,
        out_dir,
        json,
        quiet,
    })
}

fn parse_args() -> Result<Args, String> {
    let argv: Vec<String> = env::args().skip(1).collect();
    parse_args_from(&argv)
}

fn default_data(seed: Option<u64>) -> Vec<u8> {
    match seed {
        None => vec![0u8; 64],
        Some(seed) => {
            let mut out = Vec::with_capacity(64);
            let mut block = 0u64;
            while out.len() < 64 {
                let mixed = mix_seed(seed, block);
                for byte in mixed.to_le_bytes() {
                    if out.len() < 64 {
                        out.push(byte);
                    }
                }
                block += 1;
            }
            out
        }
    }
}

fn default_maps_for(program: &[u8]) -> HashMap<u32, MapInfo> {
    let mut maps = HashMap::new();
    for fd in referenced_map_fds(program) {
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

/// Load the program's maps sidecar if present (otherwise default ARRAY
/// maps for every referenced fd, mirroring the guest agent). Returns the
/// parsed registry and the raw sidecar bytes for QEMU staging.
type LoadedMaps = (HashMap<u32, MapInfo>, Option<Vec<u8>>);

fn load_maps(program_path: &str, raw: &[u8]) -> Result<LoadedMaps, String> {
    for sidecar in maps_sidecar_paths(Path::new(program_path)) {
        let sidecar_str = sidecar.to_string_lossy().into_owned();
        match fs::read(&sidecar) {
            Ok(bytes) => {
                let entries: HashMap<String, MapInfo> = serde_json::from_slice(&bytes)
                    .map_err(|e| format!("invalid maps sidecar {sidecar_str}: {e}"))?;
                let mut maps = HashMap::new();
                for (fd, info) in entries {
                    if let Ok(fd) = fd.parse::<u32>() {
                        maps.insert(fd, info);
                    }
                }
                if maps.is_empty() {
                    maps = default_maps_for(raw);
                }
                return Ok((maps, Some(bytes)));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(format!("cannot read maps sidecar {sidecar_str}: {e}")),
        }
    }
    Ok((default_maps_for(raw), None))
}

fn prog_flags_spec(flags: ProgFlags) -> String {
    let names = flags.names();
    if names.is_empty() {
        "none".to_string()
    } else {
        names.join(",")
    }
}

fn program_name(path: &str) -> String {
    Path::new(path)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string())
}

fn qemu_observation(result: &rand_verifier::fuzz::qemu::QemuAskResult) -> KernelObservation {
    use rand_verifier::diff::SideVerdict;
    match result.verdict {
        SideVerdict::Accept => match result.testrun.as_ref() {
            None => KernelObservation {
                outcome: "accept".to_string(),
                accepted: true,
                message: result.message.clone(),
                map_values_available: false,
                test_run_error: Some("missing TESTRUN line".to_string()),
                ..KernelObservation::default()
            },
            Some(value) => match parse_testrun_json(value) {
                Ok(obs) => KernelObservation {
                    outcome: "accept".to_string(),
                    accepted: true,
                    message: result.message.clone(),
                    retval: obs.retval,
                    data_out: obs.data_out,
                    ctx_out: obs.ctx_out,
                    duration: obs.duration,
                    map_values_available: false,
                    ..KernelObservation::default()
                },
                Err(e) => KernelObservation {
                    outcome: "accept".to_string(),
                    accepted: true,
                    message: result.message.clone(),
                    map_values_available: false,
                    test_run_error: Some(format!("malformed TESTRUN: {e}")),
                    ..KernelObservation::default()
                },
            },
        },
        SideVerdict::Reject { .. } => KernelObservation {
            outcome: "reject".to_string(),
            accepted: false,
            message: Some(
                result
                    .message
                    .clone()
                    .unwrap_or_else(|| "rejected by guest kernel".to_string()),
            ),
            map_values_available: false,
            ..KernelObservation::default()
        },
        SideVerdict::Skipped => KernelObservation {
            outcome: "skipped".to_string(),
            accepted: false,
            message: Some(
                result
                    .message
                    .clone()
                    .unwrap_or_else(|| "qemu skipped".to_string()),
            ),
            map_values_available: false,
            ..KernelObservation::default()
        },
    }
}

fn qemu_validate(
    args: &Args,
    data: &[u8],
    ctx: &[u8],
    raw: &[u8],
    maps_raw: Option<Vec<u8>>,
) -> Result<KernelObservation, String> {
    let share = args
        .qemu_dir
        .as_ref()
        .ok_or_else(|| "--qemu-dir is required for --kernel qemu".to_string())?;
    let testrun = format!(
        "{{\"data_hex\":\"{}\",\"ctx_hex\":\"{}\",\"repeat\":{}}}",
        hex_encode(data),
        hex_encode(ctx),
        args.repeat
    );
    let meta = QemuJobMeta {
        maps: maps_raw,
        prog_type: Some(args.prog_type.name().to_string()),
        prog_flags: Some(prog_flags_spec(args.prog_flags)),
        testrun: Some(testrun.into_bytes()),
    };
    let stem: String = program_name(&args.program)
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let job_name = format!("{stem}-rv-{}", process::id());
    let mut qemu = QemuBatch::new(share.clone(), args.strict);
    let result = qemu
        .ask_meta(&job_name, raw, meta, false)
        .map_err(|e| format!("qemu request failed: {e}"))?;
    Ok(qemu_observation(&result))
}

fn decode_input(hex: Option<&str>, default: Vec<u8>, flag: &str) -> Result<Vec<u8>, String> {
    match hex {
        Some(text) => hex_decode(text).map_err(|e| format!("invalid {flag}: {e}")),
        None => Ok(default),
    }
}

fn main() {
    let args = match parse_args() {
        Ok(args) => args,
        Err(msg) => {
            eprintln!("error: {msg}\n\n{USAGE}");
            process::exit(2);
        }
    };

    // Fast infrastructure precheck for the QEMU transport before reading
    // or executing anything.
    if args.kernel == "qemu" {
        let Some(share) = args.qemu_dir.as_ref() else {
            eprintln!("error: --qemu-dir is required for --kernel qemu");
            process::exit(2);
        };
        if !share.is_dir() {
            eprintln!("error: qemu share directory missing: {}", share.display());
            process::exit(2);
        }
        if !share.join("guest-ready").is_file() {
            eprintln!(
                "error: qemu guest not ready (missing guest-ready in {})",
                share.display()
            );
            process::exit(2);
        }
    }

    let data = match decode_input(
        args.data_hex.as_deref(),
        default_data(args.seed),
        "--data-hex",
    ) {
        Ok(data) => data,
        Err(msg) => {
            eprintln!("error: {msg}");
            process::exit(2);
        }
    };
    let ctx = match decode_input(args.ctx_hex.as_deref(), vec![0u8; 192], "--ctx-hex") {
        Ok(ctx) => ctx,
        Err(msg) => {
            eprintln!("error: {msg}");
            process::exit(2);
        }
    };

    let raw = match fs::read(&args.program) {
        Ok(raw) => raw,
        Err(e) => {
            eprintln!("error: cannot read {}: {e}", args.program);
            process::exit(2);
        }
    };
    let insns: Vec<BpfInsn> = match decode_program(&raw) {
        Ok(insns) => insns,
        Err((pc, e)) => {
            eprintln!("error: decode error at insn {pc}: {e:?}");
            process::exit(2);
        }
    };
    let (maps, maps_raw) = match load_maps(&args.program, &raw) {
        Ok(maps) => maps,
        Err(msg) => {
            eprintln!("error: {msg}");
            process::exit(2);
        }
    };

    // strict mode drops capabilities before the host load so the kernel
    // applies unprivileged-equivalent rules (mirrors gap_find --strict).
    if args.kernel == "host" && args.strict && unsafe { libc::geteuid() } == 0 {
        match drop_privileged_caps() {
            Ok(msg) => eprintln!("strict mode: {msg}"),
            Err(e) => {
                eprintln!("error: strict capability drop failed: {e}");
                process::exit(2);
            }
        }
    }

    let privileged = args.privileged || !args.strict;
    let cfg = RuntimeConfig {
        prog_type: args.prog_type,
        maps: maps.clone(),
        privileged,
        record_register_values: false,
        ..RuntimeConfig::default()
    };

    let name = program_name(&args.program);
    let observation = if args.kernel == "host" {
        let opts = LoadOptions {
            log_level: 1,
            prog_type: args.prog_type.id(),
            prog_flags: args.prog_flags,
            expected_attach_type: None,
        };
        let input = TestRunInput {
            data: data.clone(),
            ctx: ctx.clone(),
            repeat: args.repeat,
        };
        let result = load_and_test_run(&raw, &maps, opts, input);
        KernelObservation::from_kernel_test_run(&result)
    } else {
        match qemu_validate(&args, &data, &ctx, &raw, maps_raw) {
            Ok(observation) => observation,
            Err(msg) => {
                eprintln!("error: {msg}");
                process::exit(2);
            }
        }
    };

    let runtime = execute_runtime(&insns, &cfg, &data, &ctx);
    let report = compare_runtime_with_kernel(&name, &args.kernel, &observation, &runtime, &cfg);
    let json = report_to_json(&report);

    if let Some(dir) = &args.out_dir {
        if let Err(e) = fs::create_dir_all(dir) {
            eprintln!("error: cannot create out-dir {}: {e}", dir.display());
            process::exit(2);
        }
        if let Err(e) = fs::write(dir.join("report.json"), &json) {
            eprintln!("error: cannot write report.json: {e}");
            process::exit(2);
        }
        let input_json = format!(
            "{{\"data_hex\":\"{}\",\"ctx_hex\":\"{}\",\"repeat\":{},\"prog_type\":\"{}\",\"prog_flags\":{}}}",
            hex_encode(&data),
            hex_encode(&ctx),
            args.repeat,
            args.prog_type.name(),
            args.prog_flags.bits()
        );
        if let Err(e) = fs::write(dir.join("input.json"), input_json) {
            eprintln!("error: cannot write input.json: {e}");
            process::exit(2);
        }
    }

    if !args.quiet {
        if args.json {
            println!("{json}");
        } else {
            print!("{}", report_to_text(&report));
        }
    }

    let code = if !report.compared || report.agree {
        0
    } else {
        1
    };
    process::exit(code);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(argv: &[&str]) -> Result<Args, String> {
        let owned: Vec<String> = argv.iter().map(|s| s.to_string()).collect();
        parse_args_from(&owned)
    }

    #[test]
    fn args_parse_all_supported_options() {
        let args = parse(&[
            "prog.bin",
            "--kernel",
            "qemu",
            "--qemu-dir",
            "/tmp/share",
            "--flags",
            "rnd-hi32,state-freq",
            "--prog-type",
            "xdp",
            "--strict",
            "--privileged",
            "--seed",
            "42",
            "--data-hex",
            "0001",
            "--ctx-hex",
            "ff",
            "--repeat",
            "3",
            "--out-dir",
            "/tmp/out",
            "--json",
            "--quiet",
        ])
        .unwrap();
        assert_eq!(args.program, "prog.bin");
        assert_eq!(args.kernel, "qemu");
        assert_eq!(args.qemu_dir, Some(PathBuf::from("/tmp/share")));
        assert_eq!(args.prog_type, ProgType::Xdp);
        assert_eq!(
            args.prog_flags,
            ProgFlags::TEST_RND_HI32.union(ProgFlags::TEST_STATE_FREQ)
        );
        assert!(args.strict && args.privileged && args.json && args.quiet);
        assert_eq!(args.seed, Some(42));
        assert_eq!(args.data_hex.as_deref(), Some("0001"));
        assert_eq!(args.ctx_hex.as_deref(), Some("ff"));
        assert_eq!(args.repeat, 3);
        assert_eq!(args.out_dir, Some(PathBuf::from("/tmp/out")));
    }

    #[test]
    fn args_defaults() {
        let args = parse(&["prog.bin"]).unwrap();
        assert_eq!(args.kernel, "host");
        assert_eq!(args.prog_type, ProgType::SocketFilter);
        assert_eq!(args.prog_flags, ProgFlags::NONE);
        assert_eq!(args.repeat, 1);
        assert_eq!(args.seed, None);
        assert!(!args.strict && !args.privileged && !args.json && !args.quiet);
    }

    #[test]
    fn args_reject_missing_values_and_unknown_options() {
        for argv in [
            vec![],
            vec!["prog.bin", "extra.bin"],
            vec!["prog.bin", "--kernel"],
            vec!["prog.bin", "--kernel", "bogus"],
            vec!["prog.bin", "--flags", "bogus"],
            vec!["prog.bin", "--prog-type", "bogus"],
            vec!["prog.bin", "--repeat", "x"],
            vec!["prog.bin", "--seed", "x"],
            vec!["prog.bin", "--unknown"],
        ] {
            assert!(parse(&argv).is_err(), "expected error for {argv:?}");
        }
    }

    #[test]
    fn default_data_is_zero_or_deterministic_from_seed() {
        assert_eq!(default_data(None), vec![0u8; 64]);
        let a = default_data(Some(7));
        let b = default_data(Some(7));
        assert_eq!(a, b);
        assert_eq!(a.len(), 64);
        assert_ne!(a, vec![0u8; 64]);
        assert_ne!(default_data(Some(8)), a);
    }

    /// #204: a finding/program directory's maps.json sidecar is picked up
    /// when the explicit `<program>.maps` sidecar is absent.
    #[test]
    fn load_maps_reads_sibling_maps_json() {
        let dir = std::env::temp_dir().join(format!("rv-runtime-validate-maps-{}", process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let prog_path = dir.join("prog.bin");
        fs::write(&prog_path, [0u8; 8]).unwrap();
        fs::write(
            dir.join("maps.json"),
            r#"{"1":{"map_type":"ringbuf","key_size":0,"value_size":0,"max_entries":4096}}"#,
        )
        .unwrap();
        let (maps, raw) = load_maps(prog_path.to_str().unwrap(), &[0u8; 8]).unwrap();
        assert_eq!(maps.get(&1).map(|m| m.map_type), Some(MapType::Ringbuf));
        assert!(raw.is_some());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prog_flags_spec_is_canonical() {
        assert_eq!(prog_flags_spec(ProgFlags::NONE), "none");
        assert_eq!(
            prog_flags_spec(ProgFlags::TEST_RND_HI32.union(ProgFlags::TEST_STATE_FREQ)),
            "rnd-hi32,state-freq"
        );
    }
}
