//! gap_campaign: generated-program campaign for the runtime GAP axis.
//!
//! For each generated program: mini prefilter (only programs accepted by
//! rand-verifier's abstract axis are runtime-checked), then input search on
//! the sanitizing runtime. Violations are written as finding artifacts
//! (`prog.bin`, `prog.dump`, `report.json`, `report.txt`, `input.json`) and
//! summarized in `<out-dir>/summary.json`.
//!
//! Exit codes: 0 = campaign completed, findings or not; 2 = error; 3 = usage.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;

use rand_verifier::env::BpfVerifierEnv;
use rand_verifier::error::Verdict;
use rand_verifier::fuzz::generator::{GenConfig, Generator};
use rand_verifier::fuzz::insn_lib::encode;
use rand_verifier::fuzz::prng::mix_seed;
use rand_verifier::insn::{BpfInsn, decode_program, disassemble};
use rand_verifier::krun::{KernelOutcome, drop_privileged_caps, load_with_kernel_maps_typed};
use rand_verifier::runtime::input::{SearchConfig, search_runtime};
use rand_verifier::runtime::report::{input_to_json, render_json, render_text};
use rand_verifier::runtime::{
    Confirmation, GapVerdict, KernelVerdict, RuntimeConfig, classify_gap,
};

struct Args {
    seed: u64,
    iters: usize,
    idiom_ratio: u64,
    min_len: usize,
    max_len: usize,
    kernel: String,
    strict: bool,
    search: SearchConfig,
    out_dir: PathBuf,
    json: bool,
    quiet: bool,
}

fn usage() -> &'static str {
    "usage: gap_campaign [options]\n\
     \n\
     options:\n\
       --seed <n>            campaign seed (default 1)\n\
       --iters <n>           generated programs (default 1000)\n\
       --idiom-ratio <pct>   idiom template probability (default 50)\n\
       --min-len <n>         generated body min length (default 1)\n\
       --max-len <n>         generated body max length (default 40)\n\
       --kernel none|host    kernel verifier column (default none)\n\
       --strict              unprivileged runtime/kernel rules\n\
       --max-enum <n>        boundary enumeration budget (default 256)\n\
       --fuzz-iters <n>      mutation iterations (default 500)\n\
       --out-dir <dir>       artifact directory (default fuzz-out/gap-campaign-<seed>)\n\
       --json                print the summary JSON\n\
       --quiet               suppress progress output\n\
       -h, --help            show this help\n"
}

fn parse_args() -> Result<Args, String> {
    let argv: Vec<String> = env::args().skip(1).collect();
    let mut seed = 1u64;
    let mut iters = 1000usize;
    let mut idiom_ratio = 50u64;
    let mut min_len = 1usize;
    let mut max_len = 40usize;
    let mut kernel = "none".to_string();
    let mut strict = false;
    let mut search = SearchConfig {
        max_enum_inputs: 256,
        fuzz_iters: 500,
        ..SearchConfig::default()
    };
    let mut out_dir: Option<PathBuf> = None;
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
            "--seed" => {
                seed = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --seed".to_string())?
            }
            "--iters" => {
                iters = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --iters".to_string())?
            }
            "--idiom-ratio" => {
                idiom_ratio = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --idiom-ratio".to_string())?
            }
            "--min-len" => {
                min_len = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --min-len".to_string())?
            }
            "--max-len" => {
                max_len = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --max-len".to_string())?
            }
            "--kernel" => {
                let v = next(&mut i, arg)?;
                if !matches!(v.as_str(), "none" | "host") {
                    return Err(format!("unknown --kernel mode {v}"));
                }
                kernel = v;
            }
            "--strict" => strict = true,
            "--max-enum" => {
                search.max_enum_inputs = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --max-enum".to_string())?
            }
            "--fuzz-iters" => {
                search.fuzz_iters = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --fuzz-iters".to_string())?
            }
            "--out-dir" => out_dir = Some(PathBuf::from(next(&mut i, arg)?)),
            "--json" => json = true,
            "--quiet" => quiet = true,
            a if a.starts_with('-') => return Err(format!("unknown flag {a}")),
            a => return Err(format!("unexpected argument {a}")),
        }
        i += 1;
    }
    Ok(Args {
        seed,
        iters,
        idiom_ratio,
        min_len,
        max_len,
        kernel,
        strict,
        search,
        out_dir: out_dir.unwrap_or_else(|| PathBuf::from(format!("fuzz-out/gap-campaign-{seed}"))),
        json,
        quiet,
    })
}

fn dump_program(insns: &[BpfInsn]) -> String {
    let mut out = String::new();
    for (pc, insn) in insns.iter().enumerate() {
        out.push_str(&format!("{:4}: {}\n", pc, disassemble(insn)));
    }
    out
}

#[derive(Default)]
struct Summary {
    programs: usize,
    mini_rejected: usize,
    mini_accepted: usize,
    kernel_accept: usize,
    kernel_reject: usize,
    kernel_skipped: usize,
    no_gap_found: usize,
    violations: usize,
    unsupported: usize,
    inconclusive: usize,
    inputs_tried: usize,
    by_class: BTreeMap<String, usize>,
    by_root_cause: BTreeMap<String, usize>,
    findings: Vec<String>,
}

impl Summary {
    fn to_json(&self, seed: u64, iters: usize) -> String {
        let map = |m: &BTreeMap<String, usize>| -> String {
            let entries: Vec<String> = m.iter().map(|(k, v)| format!("\"{}\":{}", k, v)).collect();
            format!("{{{}}}", entries.join(","))
        };
        let findings: Vec<String> = self.findings.iter().map(|f| format!("\"{}\"", f)).collect();
        format!(
            "{{\"seed\":{},\"iters\":{},\"programs\":{},\"mini_rejected\":{},\"mini_accepted\":{},\"kernel_accept\":{},\"kernel_reject\":{},\"kernel_skipped\":{},\"no_gap_found\":{},\"violations\":{},\"unsupported\":{},\"inconclusive\":{},\"inputs_tried\":{},\"by_class\":{},\"by_root_cause\":{},\"findings\":[{}]}}",
            seed,
            iters,
            self.programs,
            self.mini_rejected,
            self.mini_accepted,
            self.kernel_accept,
            self.kernel_reject,
            self.kernel_skipped,
            self.no_gap_found,
            self.violations,
            self.unsupported,
            self.inconclusive,
            self.inputs_tried,
            map(&self.by_class),
            map(&self.by_root_cause),
            findings.join(",")
        )
    }
}

fn run() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}\n\n{}", usage());
            process::exit(3);
        }
    };

    // strict: drop capabilities before any host kernel load
    if args.strict && args.kernel == "host" {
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

    let cfg = RuntimeConfig {
        maps: Default::default(),
        privileged: !args.strict,
        ..RuntimeConfig::default()
    };
    let gen_cfg = GenConfig {
        min_len: args.min_len,
        max_len: args.max_len,
    };
    let mut summary = Summary::default();
    let findings_dir = args.out_dir.join("findings");
    if let Err(e) = fs::create_dir_all(&findings_dir) {
        eprintln!("error: cannot create {}: {e}", findings_dir.display());
        process::exit(2);
    }

    for iter in 0..args.iters {
        let mix = mix_seed(args.seed, iter as u64);
        let mut generator = Generator::new(mix);
        let insns = generator.gen_mixed_program(&gen_cfg, args.idiom_ratio);
        let bytes: Vec<u8> = insns.iter().flat_map(encode).collect();
        let Ok(decoded) = decode_program(&bytes) else {
            continue;
        };
        summary.programs += 1;

        // mini prefilter: only programs the abstract axis accepts are
        // candidates for a verifier↔execution gap
        let mut env = BpfVerifierEnv::new();
        if env.setup_prog_bytes(&bytes).is_err() {
            summary.mini_rejected += 1;
            continue;
        }
        match env.verify() {
            Ok(Verdict::Safe) => summary.mini_accepted += 1,
            _ => {
                summary.mini_rejected += 1;
                continue;
            }
        }

        let search_cfg = SearchConfig {
            seed: mix_seed(args.seed.wrapping_add(0xABCD), iter as u64),
            ..args.search
        };
        let result = search_runtime(&decoded, &cfg, &search_cfg);
        summary.inputs_tried += result.inputs_tried;

        // kernel column (optional)
        let (kernel, kernel_message) = if args.kernel == "host" {
            let (outcome, _log) = load_with_kernel_maps_typed(&bytes, &Default::default(), 1, 1);
            match outcome {
                KernelOutcome::Accept => {
                    summary.kernel_accept += 1;
                    (KernelVerdict::Accept, None)
                }
                KernelOutcome::Reject {
                    insn_idx, message, ..
                } => {
                    summary.kernel_reject += 1;
                    (
                        KernelVerdict::Reject,
                        Some(format!("insn {insn_idx}: {message}")),
                    )
                }
                KernelOutcome::Privilege => {
                    summary.kernel_skipped += 1;
                    (
                        KernelVerdict::Skipped,
                        Some("EPERM (privilege)".to_string()),
                    )
                }
                KernelOutcome::NoErrorLine { errno } => {
                    summary.kernel_skipped += 1;
                    (KernelVerdict::Skipped, Some(format!("errno {errno}")))
                }
                KernelOutcome::InvalidProgram => {
                    summary.kernel_skipped += 1;
                    (KernelVerdict::Skipped, Some("invalid program".to_string()))
                }
            }
        } else {
            summary.kernel_skipped += 1;
            (
                KernelVerdict::Skipped,
                Some("kernel column disabled".to_string()),
            )
        };

        let verdict = classify_gap(kernel, &result.outcome);
        match verdict {
            GapVerdict::NoGapFound => summary.no_gap_found += 1,
            GapVerdict::Unsupported => summary.unsupported += 1,
            GapVerdict::Inconclusive => summary.inconclusive += 1,
            GapVerdict::KernelRejectSafe => {}
            GapVerdict::SoundnessGap | GapVerdict::ModelOnlyViolation => {
                summary.violations += 1;
                if let Some(v) = result.violation() {
                    *summary
                        .by_class
                        .entry(v.class.code().to_string())
                        .or_insert(0) += 1;
                    *summary
                        .by_root_cause
                        .entry(v.root_cause.name().to_string())
                        .or_insert(0) += 1;
                }
                let name = format!("{}-iter{}", verdict.name(), iter);
                let dir = findings_dir.join(&name);
                let text = render_text(
                    &name,
                    verdict,
                    Confirmation::ModelOnly,
                    kernel,
                    kernel_message.as_deref(),
                    &result,
                );
                let json = render_json(
                    &name,
                    verdict,
                    Confirmation::ModelOnly,
                    kernel,
                    kernel_message.as_deref(),
                    &result,
                );
                let _ = fs::create_dir_all(&dir);
                let _ = fs::write(dir.join("prog.bin"), &bytes);
                let _ = fs::write(dir.join("prog.dump"), dump_program(&decoded));
                let _ = fs::write(dir.join("report.txt"), text);
                let _ = fs::write(dir.join("report.json"), json);
                if let Some(input) = &result.violating_input {
                    let _ = fs::write(dir.join("input.json"), input_to_json(input));
                }
                summary.findings.push(name);
            }
        }

        if !args.quiet && args.iters >= 100 && iter % (args.iters / 10).max(1) == 0 {
            eprintln!(
                "gap_campaign: {}/{} (accepted={}, violations={})",
                iter + 1,
                args.iters,
                summary.mini_accepted,
                summary.violations
            );
        }
    }

    let summary_json = summary.to_json(args.seed, args.iters);
    if let Err(e) = fs::write(args.out_dir.join("summary.json"), &summary_json) {
        eprintln!("error: cannot write summary: {e}");
        process::exit(2);
    }
    if args.json {
        println!("{}", summary_json);
    } else if !args.quiet {
        println!(
            "gap_campaign: programs={} accepted={} no-gap={} violations={} unsupported={} inconclusive={}",
            summary.programs,
            summary.mini_accepted,
            summary.no_gap_found,
            summary.violations,
            summary.unsupported,
            summary.inconclusive
        );
    }
}

fn main() {
    // The abstract axis (mini) has large debug-build stack frames on
    // loop-heavy programs; run the campaign on a thread with a roomy
    // stack so a verifier prefilter cannot abort the whole campaign.
    let builder = std::thread::Builder::new()
        .name("gap-campaign".to_string())
        .stack_size(64 * 1024 * 1024);
    let handle = builder.spawn(run).expect("spawn campaign thread");
    if handle.join().is_err() {
        process::exit(2);
    }
}
