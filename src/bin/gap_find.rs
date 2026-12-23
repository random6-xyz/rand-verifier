//! gap_find: find GAPs between the eBPF verifier and actual execution.
//!
//! Runs a program through the sanitizing runtime axis with attacker-controlled
//! input search and (optionally) the real kernel verifier column. A kernel
//! ACCEPT with a runtime safety violation is a verifier↔execution soundness
//! GAP. `--assume-accept` replaces the kernel column with a mock accepting
//! verifier (pipeline validation / regression fixtures).
//!
//! Exit codes: 0 = no finding, 1 = finding, 2 = error, 3 = usage error.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;

use rand_verifier::env::MapInfo;
use rand_verifier::env::parse_maps_sidecar;
use rand_verifier::fuzz::oracle::{Finding, classify_with_runtime};
use rand_verifier::insn::{BpfInsn, decode_program, disassemble};
use rand_verifier::krun::{KernelOutcome, drop_privileged_caps, load_with_kernel_maps_typed};
use rand_verifier::prog_type::ProgType;
use rand_verifier::runtime::input::{SearchConfig, search_runtime};
use rand_verifier::runtime::reduce::reduce_runtime_gap;
use rand_verifier::runtime::report::{input_to_json, render_json, render_text};
use rand_verifier::runtime::{Confirmation, KernelVerdict, RuntimeConfig, classify_gap};

struct Args {
    program: String,
    maps_path: Option<String>,
    prog_type: ProgType,
    kernel: String,
    assume_accept: bool,
    strict: bool,
    search: SearchConfig,
    max_steps: usize,
    privileged: bool,
    stack_limit: usize,
    reduce_budget: usize,
    out_dir: Option<PathBuf>,
    json: bool,
    quiet: bool,
}

fn usage() -> String {
    "usage: gap_find <program.bin> [options]\n\
     \n\
     options:\n\
       --maps <file>          map sidecar JSON (default: <program>.maps)\n\
       --prog-type <type>     BPF program type (default: socket_filter)\n\
       --kernel none|host     kernel verifier column (default: host)\n\
       --assume-accept        mock accepting verifier (overrides --kernel)\n\
       --strict               drop caps before the kernel load (unprivileged rules)\n\
       --privileged           allow_ptr_leaks rules in the runtime model\n\
                              (default unless --strict)\n\
       --stack-limit <n>      runtime stack frame limit (default 512; bpf-next JIT: 2048)\n\
       --seed <n>             input search seed\n\
       --max-enum <n>         boundary enumeration budget (default 512)\n\
       --fuzz-iters <n>       coverage-guided mutation iterations (default 2000)\n\
       --no-fuzz              disable the mutation phase\n\
       --max-steps <n>        per-run instruction budget (default 1000000)\n\
       --reduce <checks>      reduce a violating program preserving the class (0 = off)\n\
       --out-dir <dir>        write artifacts (prog.bin, report.json, input.json, ...)\n\
       --json                 print the JSON report instead of text\n\
       --quiet                suppress the report on stdout\n\
       -h, --help             show this help\n"
        .to_string()
}

fn parse_args() -> Result<Args, String> {
    let argv: Vec<String> = env::args().skip(1).collect();
    if argv.is_empty() {
        return Err("missing program argument".to_string());
    }
    let mut program: Option<String> = None;
    let mut maps_path = None;
    let mut prog_type = ProgType::SocketFilter;
    let mut kernel = "host".to_string();
    let mut assume_accept = false;
    let mut strict = false;
    let mut search = SearchConfig::default();
    let mut max_steps = 1_000_000usize;
    let mut privileged = false;
    let mut stack_limit = 512usize;
    let mut reduce_budget = 0usize;
    let mut out_dir = None;
    let mut json = false;
    let mut quiet = false;

    let mut i = 0usize;
    let next = |i: &mut usize, flag: &str| -> Result<String, String> {
        *i += 1;
        argv.get(*i)
            .cloned()
            .ok_or_else(|| format!("missing value for {flag}"))
    };
    while i < argv.len() {
        let arg = argv[i].as_str();
        match arg {
            "-h" | "--help" => {
                print!("{}", usage());
                process::exit(0);
            }
            "--maps" => maps_path = Some(next(&mut i, arg)?),
            "--prog-type" => {
                let v = next(&mut i, arg)?;
                prog_type = ProgType::parse(&v).ok_or_else(|| format!("unknown prog type {v}"))?;
            }
            "--kernel" => {
                let v = next(&mut i, arg)?;
                if !matches!(v.as_str(), "none" | "host") {
                    return Err(format!("unknown --kernel mode {v} (none|host)"));
                }
                kernel = v;
            }
            "--assume-accept" | "--mock-accept" => assume_accept = true,
            "--strict" => strict = true,
            "--privileged" => privileged = true,
            "--stack-limit" => {
                stack_limit = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --stack-limit".to_string())?
            }
            "--seed" => {
                search.seed = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --seed".to_string())?;
            }
            "--max-enum" => {
                search.max_enum_inputs = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --max-enum".to_string())?;
            }
            "--fuzz-iters" => {
                search.fuzz_iters = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --fuzz-iters".to_string())?;
            }
            "--no-fuzz" => search.fuzz_iters = 0,
            "--max-steps" => {
                max_steps = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --max-steps".to_string())?;
            }
            "--reduce" => {
                reduce_budget = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --reduce".to_string())?;
            }
            "--out-dir" => out_dir = Some(PathBuf::from(next(&mut i, arg)?)),
            "--json" => json = true,
            "--quiet" => quiet = true,
            a if a.starts_with('-') => return Err(format!("unknown flag {a}")),
            a => {
                if program.is_some() {
                    return Err(format!("unexpected extra argument {a}"));
                }
                program = Some(a.to_string());
            }
        }
        i += 1;
    }
    let program = program.ok_or_else(|| "missing program argument".to_string())?;
    Ok(Args {
        program,
        maps_path,
        prog_type,
        kernel,
        assume_accept,
        strict,
        search,
        max_steps,
        privileged,
        stack_limit,
        reduce_budget,
        out_dir,
        json,
        quiet,
    })
}

fn load_maps(args: &Args) -> HashMap<u32, MapInfo> {
    match &args.maps_path {
        Some(path) => {
            let text = fs::read_to_string(path).unwrap_or_else(|e| {
                eprintln!("error: cannot read maps sidecar {path}: {e}");
                process::exit(2);
            });
            let entries: HashMap<String, MapInfo> =
                serde_json::from_str(&text).unwrap_or_else(|e| {
                    eprintln!("error: invalid maps sidecar {path}: {e}");
                    process::exit(2);
                });
            let mut maps = HashMap::new();
            for (fd, info) in entries {
                if let Ok(fd) = fd.parse::<u32>() {
                    maps.insert(fd, info);
                }
            }
            maps
        }
        None => parse_maps_sidecar(&args.program),
    }
}

fn dump_program(insns: &[BpfInsn]) -> String {
    let mut out = String::new();
    for (pc, insn) in insns.iter().enumerate() {
        out.push_str(&format!("{:4}: {}\n", pc, disassemble(insn)));
    }
    out
}

fn kernel_column(
    args: &Args,
    raw: &[u8],
    maps: &HashMap<u32, MapInfo>,
) -> (KernelVerdict, Option<String>, String) {
    if args.assume_accept {
        return (
            KernelVerdict::Accept,
            Some("assumed accept (mock verifier)".to_string()),
            "mock: accept".to_string(),
        );
    }
    if args.kernel == "none" {
        return (
            KernelVerdict::Skipped,
            Some("kernel column disabled".to_string()),
            "skipped: disabled".to_string(),
        );
    }
    let (outcome, log) = load_with_kernel_maps_typed(raw, maps, 1, args.prog_type.id());
    match outcome {
        KernelOutcome::Accept => (KernelVerdict::Accept, None, format!("accept\n{log}")),
        KernelOutcome::Reject {
            insn_idx,
            message,
            category,
        } => (
            KernelVerdict::Reject,
            Some(format!("insn {insn_idx}: {message} ({category:?})")),
            format!("reject insn={insn_idx} category={category:?}: {message}\n{log}"),
        ),
        KernelOutcome::Privilege => (
            KernelVerdict::Skipped,
            Some("EPERM (privilege)".to_string()),
            "skipped: privilege".to_string(),
        ),
        KernelOutcome::NoErrorLine { errno } => (
            KernelVerdict::Skipped,
            Some(format!("errno {errno} (no verifier log line)")),
            format!("skipped: errno {errno}"),
        ),
        KernelOutcome::InvalidProgram => (
            KernelVerdict::Skipped,
            Some("invalid program".to_string()),
            "skipped: invalid program".to_string(),
        ),
    }
}

fn write_artifacts(
    dir: &Path,
    raw: &[u8],
    insns: &[BpfInsn],
    text: &str,
    json: &str,
    search: &SearchResultView<'_>,
    reduced: Option<&[u8]>,
) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    fs::write(dir.join("prog.bin"), raw).map_err(|e| e.to_string())?;
    fs::write(dir.join("prog.dump"), dump_program(insns)).map_err(|e| e.to_string())?;
    fs::write(dir.join("report.txt"), text).map_err(|e| e.to_string())?;
    fs::write(dir.join("report.json"), json).map_err(|e| e.to_string())?;
    if let Some(input) = search.violating_input {
        fs::write(dir.join("input.json"), input_to_json(input)).map_err(|e| e.to_string())?;
    }
    if let Some(bytes) = reduced {
        fs::write(dir.join("reduced.bin"), bytes).map_err(|e| e.to_string())?;
        let reduced_insns = decode_program(bytes).unwrap_or_default();
        fs::write(dir.join("reduced.dump"), dump_program(&reduced_insns))
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

struct SearchResultView<'a> {
    violating_input: Option<&'a rand_verifier::runtime::RuntimeInput>,
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}\n\n{}", usage());
            process::exit(3);
        }
    };
    let raw = match fs::read(&args.program) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: cannot read {}: {e}", args.program);
            process::exit(2);
        }
    };
    let insns = match decode_program(&raw) {
        Ok(i) => i,
        Err((pc, e)) => {
            eprintln!("error: decode error at insn {pc}: {e:?}");
            process::exit(2);
        }
    };
    let maps = load_maps(&args);

    // strict mode: drop capabilities before the host kernel load so the
    // kernel applies unprivileged-equivalent rules (mirrors diff --strict)
    if args.strict && args.kernel == "host" && !args.assume_accept {
        let is_root = unsafe { libc::geteuid() } == 0;
        if is_root {
            match drop_privileged_caps() {
                Ok(msg) => eprintln!("strict mode: {msg}"),
                Err(e) => {
                    eprintln!("error: strict capability drop failed: {e}");
                    process::exit(2);
                }
            }
        }
    }

    // the runtime model must mirror the verifier rule set of the kernel
    // column: a privileged host load (root, no --strict) allows pointer
    // leaks and uninitialized stack reads; --strict / --kernel none use
    // the unprivileged-equivalent rules unless --privileged is explicit
    let privileged =
        args.privileged || (args.kernel == "host" && !args.strict && !args.assume_accept);
    let cfg = RuntimeConfig {
        prog_type: args.prog_type,
        maps: maps.clone(),
        max_steps: args.max_steps,
        privileged,
        stack_limit: args.stack_limit,
        ..RuntimeConfig::default()
    };

    // the search always runs the baseline first: a violation reachable
    // without any input search is found immediately and captured with the
    // violating input
    let result = search_runtime(&insns, &cfg, &args.search);

    let (kernel, kernel_message, kernel_log) = kernel_column(&args, &raw, &maps);
    let gap_verdict = classify_gap(kernel, &result.outcome);
    let confirmation = Confirmation::ModelOnly;
    let name = Path::new(&args.program)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| args.program.clone());

    // fold into the fuzz oracle finding taxonomy
    let base_finding = Finding::Agree;
    let kernel_side = match kernel {
        KernelVerdict::Accept => rand_verifier::diff::SideVerdict::Accept,
        KernelVerdict::Reject => rand_verifier::diff::SideVerdict::Reject {
            category: rand_verifier::klog::ReasonCategory::Other,
        },
        KernelVerdict::Skipped => rand_verifier::diff::SideVerdict::Skipped,
    };
    let oracle_finding = classify_with_runtime(base_finding, &kernel_side, &result.outcome);

    let text = render_text(
        &name,
        gap_verdict,
        confirmation,
        kernel,
        kernel_message.as_deref(),
        &result,
    );
    let json = render_json(
        &name,
        gap_verdict,
        confirmation,
        kernel,
        kernel_message.as_deref(),
        &result,
    );

    // reduction: preserve the violation class
    let reduced = match (&result.outcome.status, args.reduce_budget) {
        (rand_verifier::runtime::RuntimeStatus::Violation(v), budget) if budget > 0 => {
            let reduced_search = SearchConfig {
                max_enum_inputs: args.search.max_enum_inputs.min(128),
                fuzz_iters: args.search.fuzz_iters.min(256),
                ..args.search
            };
            reduce_runtime_gap(&raw, &cfg, &reduced_search, v.class, budget)
        }
        _ => None,
    };

    if let Some(dir) = &args.out_dir {
        let view = SearchResultView {
            violating_input: result.violating_input.as_ref(),
        };
        if let Err(e) = write_artifacts(dir, &raw, &insns, &text, &json, &view, reduced.as_deref())
        {
            eprintln!("error: {e}");
            process::exit(2);
        }
        let _ = fs::write(dir.join("kernel.log"), &kernel_log);
    }

    if !args.quiet {
        if args.json {
            println!("{}", json);
        } else {
            print!("{}", text);
            if let Some(bytes) = &reduced {
                println!("reduced: {} -> {} insns", raw.len() / 8, bytes.len() / 8);
            }
            println!("oracle_finding: {}", oracle_finding.name());
        }
    }

    if gap_verdict.is_finding() {
        process::exit(1);
    }
    process::exit(0);
}
