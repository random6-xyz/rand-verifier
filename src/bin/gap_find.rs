//! gap_find: find GAPs between the eBPF verifier and actual execution.
//!
//! Runs a program through the sanitizing runtime axis with attacker-controlled
//! input search and (optionally) the real kernel verifier column. A kernel
//! ACCEPT with a runtime safety violation is a verifier↔execution soundness
//! GAP. `--assume-accept` replaces the kernel column with a mock accepting
//! verifier (pipeline validation / regression fixtures). With
//! `--claim-oracle` (or `--claim-log <path>`) the kernel level-2 verifier log
//! is parsed into per-pc register claims and checked against the runtime
//! register observations; a kernel-ACCEPT claim mismatch without a runtime
//! violation is recorded in `claim_violation` and exits 1.
//!
//! Exit codes: 0 = no finding, 1 = finding, 2 = error, 3 = usage error.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;

use rand_verifier::env::MapInfo;
use rand_verifier::env::{
    maps_to_sidecar_json, nr_cpu_ids_from_env, parse_maps_sidecar, parse_nr_cpu_ids,
};
use rand_verifier::fuzz::oracle::{Finding, classify_with_runtime, finding_status};
use rand_verifier::insn::{BpfInsn, decode_program, disassemble};
use rand_verifier::klog::parse_verifier_claims;
use rand_verifier::krun::{
    KernelOutcome, LoadOptions, ProgFlags, drop_privileged_caps, load_with_kernel_maps_opts,
};
use rand_verifier::prog_type::ProgType;
use rand_verifier::runtime::claim::{ClaimCheckResult, check_claims_for_program};
use rand_verifier::runtime::input::{SearchConfig, SearchResult, search_runtime};
use rand_verifier::runtime::reduce::reduce_runtime_gap;
use rand_verifier::runtime::report::{
    Triage, claim_finding_signature, input_to_json, parse_input_json, render_json_with_claim,
    render_text_with_claim, runtime_finding_signature,
};
use rand_verifier::runtime::{
    Confirmation, KernelVerdict, RuntimeConfig, RuntimeStatus, classify_gap, run_runtime,
};

struct Args {
    program: String,
    maps_path: Option<String>,
    prog_type: ProgType,
    prog_flags: ProgFlags,
    kernel: String,
    assume_accept: bool,
    claim_oracle: bool,
    claim_log: Option<PathBuf>,
    strict: bool,
    search: SearchConfig,
    max_steps: usize,
    privileged: bool,
    stack_limit: usize,
    reduce_budget: usize,
    out_dir: Option<PathBuf>,
    json: bool,
    quiet: bool,
    /// Deterministic replay (P2-2): run one execution from a stored
    /// `input.json` instead of the input search. Exit 1 iff the stored
    /// input reproduces the violation.
    replay_input: Option<PathBuf>,
    /// Modeled kernel `nr_cpu_ids` (#203): bounds the helper 8
    /// (`bpf_get_smp_processor_id`) return to `[0, nr_cpu_ids - 1]`.
    nr_cpu_ids: u32,
}

impl Args {
    fn claim_enabled(&self) -> bool {
        self.claim_oracle || self.claim_log.is_some()
    }
}

fn usage() -> String {
    "usage: gap_find <program.bin> [options]\n\
     \n\
     options:\n\
       --maps <file>          map sidecar JSON (default: <program>.maps,\n\
                              <program-without-.bin>.maps, or sibling maps.json)\n\
       --prog-type <type>     BPF program type (default: socket_filter)\n\
       --flags <spec>         verifier prog_flags (none|rnd-hi32|state-freq|reg-invariants)\n\
       --kernel none|host     kernel verifier column (default: host)\n\
       --assume-accept        mock accepting verifier (overrides --kernel)\n\
       --claim-oracle         check level-2 kernel register claims against runtime\n\
       --claim-log <file>     use a saved level-2 verifier log for claim checking\n\
       --strict               drop caps before the kernel load (unprivileged rules)\n\
       --privileged           allow_ptr_leaks rules in the runtime model\n\
                              (default unless --strict)\n\
       --stack-limit <n>      runtime stack frame limit (default 512; bpf-next JIT: 2048)\n\
       --nr-cpu-ids <n>       modeled kernel nr_cpu_ids for the helper 8\n\
                              (bpf_get_smp_processor_id) return range\n\
                              (default: RV_NR_CPU_IDS or 1, the kernel-column\n\
                              guest smp)\n\
       --seed <n>             input search seed\n\
       --max-enum <n>         boundary enumeration budget (default 512)\n\
       --max-candidates <n>   candidate-list cap per program (default 4096)\n\
       --fuzz-iters <n>       coverage-guided mutation iterations (default 2000)\n\
       --no-fuzz              disable the mutation phase\n\
       --concolic             enable concolic/SMT input synthesis (default)\n\
       --no-concolic          disable concolic and branch-constraint search\n\
       --no-smt               use algebraic branch guidance without z3\n\
       --max-smt-queries <n>  concolic branch-query budget (default 128)\n\
       --max-steps <n>        per-run instruction budget (default 1000000)\n\
       --reduce <checks>      reduce a violating program preserving the class (0 = off)\n\
       --replay-input <file>  replay once from a stored input.json (no search;\n\
                              exit 1 iff the stored input reproduces the violation)\n\
       --out-dir <dir>        write artifacts (prog.bin, report.json, input.json, ...)\n\
       --json                 print the JSON report instead of text\n\
       --quiet                suppress the report on stdout\n\
       -h, --help             show this help\n"
        .to_string()
}

fn parse_args() -> Result<Args, String> {
    let argv: Vec<String> = env::args().skip(1).collect();
    parse_args_from(&argv)
}

fn parse_args_from(argv: &[String]) -> Result<Args, String> {
    if argv.is_empty() {
        return Err("missing program argument".to_string());
    }
    let mut program: Option<String> = None;
    let mut maps_path = None;
    let mut prog_type = ProgType::SocketFilter;
    let mut prog_flags = ProgFlags::default();
    let mut kernel = "host".to_string();
    let mut assume_accept = false;
    let mut claim_oracle = false;
    let mut claim_log = None;
    let mut strict = false;
    let mut search = SearchConfig::default();
    let mut max_steps = 1_000_000usize;
    let mut privileged = false;
    let mut stack_limit = 512usize;
    let mut reduce_budget = 0usize;
    let mut out_dir = None;
    let mut json = false;
    let mut quiet = false;
    let mut replay_input = None;
    let mut nr_cpu_ids = nr_cpu_ids_from_env();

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
            "--flags" => {
                let v = next(&mut i, arg)?;
                prog_flags = ProgFlags::parse(&v).ok_or_else(|| format!("invalid --flags {v}"))?;
            }
            "--kernel" => {
                let v = next(&mut i, arg)?;
                if !matches!(v.as_str(), "none" | "host") {
                    return Err(format!("unknown --kernel mode {v} (none|host)"));
                }
                kernel = v;
            }
            "--assume-accept" | "--mock-accept" => assume_accept = true,
            "--claim-oracle" => claim_oracle = true,
            "--claim-log" => claim_log = Some(PathBuf::from(next(&mut i, arg)?)),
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
            "--max-candidates" => {
                search.max_candidates = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --max-candidates".to_string())?;
            }
            "--fuzz-iters" => {
                search.fuzz_iters = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --fuzz-iters".to_string())?;
            }
            "--concolic" => search.concolic = true,
            "--no-concolic" => search.concolic = false,
            "--no-smt" => search.use_smt = false,
            "--max-smt-queries" => {
                search.max_smt_queries = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --max-smt-queries".to_string())?;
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
            "--replay-input" => replay_input = Some(PathBuf::from(next(&mut i, arg)?)),
            "--nr-cpu-ids" => {
                let v = next(&mut i, arg)?;
                nr_cpu_ids = parse_nr_cpu_ids(&v)
                    .ok_or_else(|| format!("invalid --nr-cpu-ids {v} (expected >= 1)"))?;
            }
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
    if replay_input.is_some() && reduce_budget > 0 {
        return Err("--replay-input cannot be combined with --reduce".to_string());
    }
    Ok(Args {
        program,
        maps_path,
        prog_type,
        prog_flags,
        kernel,
        assume_accept,
        claim_oracle,
        claim_log,
        strict,
        search,
        max_steps,
        privileged,
        stack_limit,
        reduce_budget,
        out_dir,
        json,
        quiet,
        replay_input,
        nr_cpu_ids,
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

struct KernelColumn {
    verdict: KernelVerdict,
    message: Option<String>,
    /// Legacy `kernel.log` artifact text (kept stable when the claim oracle
    /// is disabled).
    artifact_log: String,
    /// Full verifier log returned by the live kernel load, if any.
    raw_log: Option<String>,
}

fn kernel_column(args: &Args, raw: &[u8], maps: &HashMap<u32, MapInfo>) -> KernelColumn {
    if args.assume_accept {
        return KernelColumn {
            verdict: KernelVerdict::Accept,
            message: Some("assumed accept (mock verifier)".to_string()),
            artifact_log: "mock: accept".to_string(),
            raw_log: None,
        };
    }
    if args.kernel == "none" {
        return KernelColumn {
            verdict: KernelVerdict::Skipped,
            message: Some("kernel column disabled".to_string()),
            artifact_log: "skipped: disabled".to_string(),
            raw_log: None,
        };
    }
    let log_level = if args.claim_enabled() { 2 } else { 1 };
    let opts = LoadOptions {
        log_level,
        prog_type: args.prog_type.id(),
        prog_flags: args.prog_flags,
        expected_attach_type: None,
    };
    let (outcome, log) = load_with_kernel_maps_opts(raw, maps, opts);
    let raw_log = if log.trim().is_empty() {
        None
    } else {
        Some(log.clone())
    };
    match outcome {
        KernelOutcome::Accept => KernelColumn {
            verdict: KernelVerdict::Accept,
            message: None,
            artifact_log: format!("accept\n{log}"),
            raw_log,
        },
        KernelOutcome::Reject {
            insn_idx,
            message,
            category,
        } => KernelColumn {
            verdict: KernelVerdict::Reject,
            message: Some(format!("insn {insn_idx}: {message} ({category:?})")),
            artifact_log: format!("reject insn={insn_idx} category={category:?}: {message}\n{log}"),
            raw_log,
        },
        KernelOutcome::Privilege => KernelColumn {
            verdict: KernelVerdict::Skipped,
            message: Some("EPERM (privilege)".to_string()),
            artifact_log: "skipped: privilege".to_string(),
            raw_log: None,
        },
        KernelOutcome::NoErrorLine { errno } => KernelColumn {
            verdict: KernelVerdict::Skipped,
            message: Some(format!("errno {errno} (no verifier log line)")),
            artifact_log: format!("skipped: errno {errno}"),
            raw_log: None,
        },
        KernelOutcome::InvalidProgram => KernelColumn {
            verdict: KernelVerdict::Skipped,
            message: Some("invalid program".to_string()),
            artifact_log: "skipped: invalid program".to_string(),
            raw_log: None,
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn write_artifacts(
    dir: &Path,
    raw: &[u8],
    insns: &[BpfInsn],
    maps: &HashMap<u32, MapInfo>,
    text: &str,
    json: &str,
    search: &SearchResultView<'_>,
    reduced: Option<&[u8]>,
) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    fs::write(dir.join("prog.bin"), raw).map_err(|e| e.to_string())?;
    if !maps.is_empty() {
        fs::write(dir.join("maps.json"), maps_to_sidecar_json(maps)).map_err(|e| e.to_string())?;
    }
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

    // claim log may be supplied from a saved file (offline oracle tests).
    let saved_claim_log = match &args.claim_log {
        Some(path) => match fs::read_to_string(path) {
            Ok(text) => Some(text),
            Err(e) => {
                eprintln!("error: cannot read claim log {}: {e}", path.display());
                process::exit(2);
            }
        },
        None => None,
    };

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
        record_register_values: args.claim_enabled(),
        nr_cpu_ids: args.nr_cpu_ids,
        ..RuntimeConfig::default()
    };

    // the search always runs the baseline first: a violation reachable
    // without any input search is found immediately and captured with the
    // violating input. `--replay-input` (P2-2 deterministic replay) skips
    // the search entirely and re-executes the program once with the stored
    // input: exit 1 iff the stored input reproduces the violation.
    let result = if let Some(path) = &args.replay_input {
        let text = fs::read_to_string(path).unwrap_or_else(|e| {
            eprintln!("error: cannot read replay input {}: {e}", path.display());
            process::exit(2);
        });
        let input = parse_input_json(&text).unwrap_or_else(|e| {
            eprintln!("error: invalid replay input {}: {e}", path.display());
            process::exit(2);
        });
        let outcome = run_runtime(&insns, &cfg, &input);
        let reproduced = matches!(outcome.status, RuntimeStatus::Violation(_));
        let pcs_seen = outcome.trace.pcs.len();
        SearchResult {
            outcome,
            inputs_tried: 1,
            violating_input: reproduced.then_some(input),
            edges_seen: 0,
            pcs_seen,
        }
    } else {
        search_runtime(&insns, &cfg, &args.search)
    };

    let column = kernel_column(&args, &raw, &maps);
    let kernel = column.verdict;
    let kernel_message = column.message;
    let gap_verdict = classify_gap(kernel, &result.outcome);
    let confirmation = Confirmation::ModelOnly;
    let name = Path::new(&args.program)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| args.program.clone());

    // claim oracle: only for kernel-ACCEPT programs with a complete log.
    // A deterministic replay re-executes the runtime axis only; the claim
    // oracle needs a fresh level-2 log, so it is skipped in replay mode.
    let claim_result: Option<ClaimCheckResult> = if args.claim_enabled()
        && args.replay_input.is_none()
        && matches!(kernel, KernelVerdict::Accept)
    {
        let log = saved_claim_log.as_deref().or(column.raw_log.as_deref());
        match log {
            Some(text) if !text.trim().is_empty() => {
                let claims = parse_verifier_claims(text);
                if claims.truncated_or_incomplete {
                    None
                } else {
                    let insns = crate::decode_program(&raw).ok();
                    Some(check_claims_for_program(
                        &claims,
                        &result.outcome.trace,
                        insns.as_deref(),
                    ))
                }
            }
            _ => None,
        }
    } else {
        None
    };
    let claim_mismatch = claim_result
        .as_ref()
        .is_some_and(|check| check.first_violation().is_some());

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

    // P2-2 triage: the finding status model and the strengthened finding
    // signature `(class, pc/insn pattern, claimed-vs-actual, verifier
    // reason)` (src/runtime/report.rs).
    let reg_invariants = args.prog_flags.bits() & ProgFlags::TEST_REG_INVARIANTS.bits() != 0;
    let status = finding_status(
        &kernel_side,
        &result.outcome,
        claim_mismatch,
        reg_invariants,
        kernel_message.as_deref(),
    );
    let signature = if let Some(v) = result.violation() {
        Some(runtime_finding_signature(v, kernel_message.as_deref()))
    } else {
        claim_result
            .as_ref()
            .and_then(ClaimCheckResult::first_violation)
            .map(|v| claim_finding_signature(v, kernel_message.as_deref()))
    };
    let triage = Triage {
        status: status.map(|s| s.name()),
        signature: signature.as_deref(),
        replay: args.replay_input.is_some(),
    };

    let (text, json) = if let Some(check) = claim_result.as_ref() {
        (
            render_text_with_claim(
                &name,
                gap_verdict,
                confirmation,
                kernel,
                kernel_message.as_deref(),
                &result,
                Some(check),
                triage,
            ),
            render_json_with_claim(
                &name,
                gap_verdict,
                confirmation,
                kernel,
                kernel_message.as_deref(),
                &result,
                Some(check),
                triage,
            ),
        )
    } else {
        (
            render_text_with_claim(
                &name,
                gap_verdict,
                confirmation,
                kernel,
                kernel_message.as_deref(),
                &result,
                None,
                triage,
            ),
            render_json_with_claim(
                &name,
                gap_verdict,
                confirmation,
                kernel,
                kernel_message.as_deref(),
                &result,
                None,
                triage,
            ),
        )
    };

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
        if let Err(e) = write_artifacts(
            dir,
            &raw,
            &insns,
            &maps,
            &text,
            &json,
            &view,
            reduced.as_deref(),
        ) {
            eprintln!("error: {e}");
            process::exit(2);
        }
        let artifact_log: &str = if args.claim_enabled() {
            saved_claim_log
                .as_deref()
                .or(column.raw_log.as_deref())
                .unwrap_or(&column.artifact_log)
        } else {
            &column.artifact_log
        };
        let _ = fs::write(dir.join("kernel.log"), artifact_log);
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

    if gap_verdict.is_finding() || claim_mismatch {
        process::exit(1);
    }
    process::exit(0);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(argv: &[&str]) -> Result<Args, String> {
        let owned: Vec<String> = argv.iter().map(|s| s.to_string()).collect();
        parse_args_from(&owned)
    }

    #[test]
    fn flags_and_claim_args_parse() {
        let a = args(&["prog.bin", "--flags", "reg-invariants", "--claim-oracle"]).unwrap();
        assert_eq!(a.prog_flags.bits(), 1 << 7);
        assert!(a.claim_enabled());
        assert!(a.claim_oracle);
        let a = args(&["prog.bin", "--claim-log", "/tmp/log"]).unwrap();
        assert!(a.claim_enabled());
        assert_eq!(a.claim_log, Some(PathBuf::from("/tmp/log")));
        assert!(args(&["prog.bin", "--flags", "bogus"]).is_err());
    }

    #[test]
    fn concolic_search_flags_parse() {
        let a = args(&[
            "prog.bin",
            "--no-concolic",
            "--no-smt",
            "--max-smt-queries",
            "3",
        ])
        .unwrap();
        assert!(!a.search.concolic);
        assert!(!a.search.use_smt);
        assert_eq!(a.search.max_smt_queries, 3);
        let a = args(&["prog.bin", "--concolic"]).unwrap();
        assert!(a.search.concolic);
    }

    #[test]
    fn replay_input_flag_parses_and_conflicts_with_reduce() {
        let a = args(&["prog.bin", "--replay-input", "/tmp/out/input.json"]).unwrap();
        assert_eq!(a.replay_input, Some(PathBuf::from("/tmp/out/input.json")));
        assert!(
            args(&[
                "prog.bin",
                "--replay-input",
                "/tmp/in.json",
                "--reduce",
                "10"
            ])
            .is_err()
        );
    }
}
