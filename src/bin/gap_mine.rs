//! gap_mine: large-scale candidate miner for the verifier↔execution GAP axis.
//!
//! Generates or mutates programs (from bytecode corpora / the selftest
//! corpus / the weighted fuzz generator), runs the sanitizing runtime oracle
//! on every candidate in-process, and persists runtime-violating candidates
//! plus a manifest for the qemu guest kernel column (`tools/guest_replay.py`).
//!
//! The guest kernel verdict is the authority for "kernel ACCEPT"; this tool
//! only screens candidates. Confirm with:
//!   python3 tools/guest_replay.py --share ... \
//!       --manifest <out>/candidates/manifest.jsonl \
//!       --programs <out>/candidates/programs --out <out>/kernel.jsonl

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

use rand_verifier::env::{BpfVerifierEnv, MapInfo};
use rand_verifier::error::Verdict;
use rand_verifier::fuzz::generator::{GenConfig, Generator};
use rand_verifier::fuzz::insn_lib;
use rand_verifier::fuzz::mutator::Mutator;
use rand_verifier::fuzz::prng::mix_seed;
use rand_verifier::insn::{BpfInsn, decode_program, disassemble};
use rand_verifier::prog_type::ProgType;
use rand_verifier::runtime::input::{SearchConfig, SearchResult, search_runtime};
use rand_verifier::runtime::report::{input_to_json, render_json, render_text};
use rand_verifier::runtime::{
    Confirmation, GapVerdict, KernelVerdict, RuntimeConfig, RuntimeStatus,
};

struct Args {
    mode: String,
    seed: u64,
    iters: usize,
    min_len: usize,
    max_len: usize,
    idiom_ratio: u64,
    max_mutations: usize,
    max_enum: usize,
    fuzz_iters: usize,
    max_steps: usize,
    unpriv: bool,
    selftest: Option<PathBuf>,
    corpus_dirs: Vec<PathBuf>,
    prog_type: ProgType,
    out_dir: PathBuf,
    progress: usize,
    stack_limit: usize,
    save_all: bool,
    all_selftest: bool,
}

fn usage() -> &'static str {
    "usage: gap_mine --mode <gen|mutate|both> [options]\n\
     \n\
     options:\n\
       --seed <n>             base seed (default 1)\n\
       --iters <n>            candidate programs (default 10000)\n\
       --mode gen|mutate|both gen = weighted/idiom generator, mutate = corpus mutation\n\
       --selftest <dir>       selftest corpus dir (manifest.jsonl + programs/), ACCEPT rows\n\
       --corpus-dir <dir>     raw .bin seed directory (repeatable)\n\
       --prog-type <type>     program type for generated programs / default seeds\n\
       --min-len <n>          generated body min length (default 1)\n\
       --max-len <n>          generated body max length (default 60)\n\
       --idiom-ratio <pct>    idiom probability in gen mode (default 70)\n\
       --max-mutations <n>    max chained mutations in mutate mode (default 1)\n\
       --max-enum <n>         runtime search enumeration budget (default 64)\n\
       --fuzz-iters <n>       runtime search mutation budget (default 100)\n\
       --max-steps <n>        per-run instruction budget (default 1000000)\n\
       --stack-limit <n>      runtime stack frame limit (default 2048 for bpf-next JIT)\n\
       --unpriv               unprivileged runtime rules (default privileged)\n\
       --out-dir <dir>        output dir (default fuzz-out/gap-mine-<seed>)\n\
       --progress <n>         progress interval (default 1000)\n\
       --save-all             also save every decoded candidate + manifest_all.jsonl\n\
       --all-selftest         load every selftest row (not only ACCEPT) as mutation seed\n\
       -h, --help             show this help\n"
}

fn parse_args() -> Result<Args, String> {
    let argv: Vec<String> = env::args().skip(1).collect();
    let mut mode = "both".to_string();
    let mut seed = 1u64;
    let mut iters = 10_000usize;
    let mut min_len = 1usize;
    let mut max_len = 60usize;
    let mut idiom_ratio = 70u64;
    let mut max_mutations = 1usize;
    let mut max_enum = 64usize;
    let mut fuzz_iters = 100usize;
    let mut max_steps = 1_000_000usize;
    let mut unpriv = false;
    let mut selftest = None;
    let mut corpus_dirs = Vec::new();
    let mut prog_type = ProgType::SocketFilter;
    let mut out_dir: Option<PathBuf> = None;
    let mut progress = 1000usize;
    let mut stack_limit = 2048usize;
    let mut save_all = false;
    let mut all_selftest = false;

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
            "--mode" => mode = next(&mut i, arg)?,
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
            "--idiom-ratio" => {
                idiom_ratio = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --idiom-ratio".to_string())?
            }
            "--max-mutations" => {
                max_mutations = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --max-mutations".to_string())?
            }
            "--max-enum" => {
                max_enum = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --max-enum".to_string())?
            }
            "--fuzz-iters" => {
                fuzz_iters = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --fuzz-iters".to_string())?
            }
            "--max-steps" => {
                max_steps = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --max-steps".to_string())?
            }
            "--unpriv" => unpriv = true,
            "--selftest" => selftest = Some(PathBuf::from(next(&mut i, arg)?)),
            "--corpus-dir" => corpus_dirs.push(PathBuf::from(next(&mut i, arg)?)),
            "--prog-type" => {
                let v = next(&mut i, arg)?;
                prog_type =
                    ProgType::parse(&v).ok_or_else(|| format!("unknown prog type {v}"))?;
            }
            "--out-dir" => out_dir = Some(PathBuf::from(next(&mut i, arg)?)),
            "--progress" => {
                progress = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --progress".to_string())?
            }
            "--stack-limit" => {
                stack_limit = next(&mut i, arg)?
                    .parse()
                    .map_err(|_| "invalid --stack-limit".to_string())?
            }
            "--save-all" => save_all = true,
            "--all-selftest" => all_selftest = true,
            a if a.starts_with('-') => return Err(format!("unknown flag {a}")),
            a => return Err(format!("unexpected argument {a}")),
        }
        i += 1;
    }
    if !matches!(mode.as_str(), "gen" | "mutate" | "both") {
        return Err(format!("unknown --mode {mode} (gen|mutate|both)"));
    }
    Ok(Args {
        mode,
        seed,
        iters,
        min_len,
        max_len,
        idiom_ratio,
        max_mutations,
        max_enum,
        fuzz_iters,
        max_steps,
        unpriv,
        selftest,
        corpus_dirs,
        prog_type,
        out_dir: out_dir.unwrap_or_else(|| PathBuf::from(format!("fuzz-out/gap-mine-{seed}"))),
        progress,
        stack_limit,
        save_all,
        all_selftest,
    })
}

struct Seed {
    name: String,
    insns: Vec<BpfInsn>,
    prog_type: ProgType,
    maps: HashMap<u32, MapInfo>,
    maps_raw: Option<String>,
}

fn load_maps_sidecar(path: &Path) -> (HashMap<u32, MapInfo>, Option<String>) {
    let sidecar = PathBuf::from(format!("{}.maps", path.display()));
    let Ok(text) = fs::read_to_string(&sidecar) else {
        return (HashMap::new(), None);
    };
    match serde_json::from_str::<HashMap<String, MapInfo>>(&text) {
        Ok(entries) => {
            let mut maps = HashMap::new();
            for (fd, info) in entries {
                if let Ok(fd) = fd.parse::<u32>() {
                    maps.insert(fd, info);
                }
            }
            (maps, Some(text))
        }
        Err(_) => (HashMap::new(), None),
    }
}

fn load_selftest(dir: &Path, all: bool) -> Result<Vec<Seed>, String> {
    let manifest = dir.join("manifest.jsonl");
    let text = fs::read_to_string(&manifest)
        .map_err(|e| format!("cannot read {}: {e}", manifest.display()))?;
    let mut seeds = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let row: serde_json::Value =
            serde_json::from_str(line).map_err(|e| format!("bad manifest line: {e}"))?;
        let expected = row.get("expected").and_then(|v| v.as_str()).unwrap_or("");
        if !all && !matches!(expected, "ACCEPT" | "VERBOSE_ACCEPT") {
            continue;
        }
        let fixups = row
            .get("fixups")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        if fixups > 0 {
            continue;
        }
        let id = row.get("id").and_then(|v| v.as_str()).unwrap_or("");
        if id.is_empty() {
            continue;
        }
        let path = dir.join("programs").join(format!("{id}.bin"));
        let Ok(bytes) = fs::read(&path) else {
            continue;
        };
        let Ok(insns) = decode_program(&bytes) else {
            continue;
        };
        let prog_type = row
            .get("prog_type")
            .and_then(|v| v.as_str())
            .and_then(ProgType::parse)
            .unwrap_or(ProgType::SocketFilter);
        let (maps, maps_raw) = load_maps_sidecar(&path);
        seeds.push(Seed {
            name: id.to_string(),
            insns,
            prog_type,
            maps,
            maps_raw,
        });
    }
    Ok(seeds)
}

fn load_corpus_dir(dir: &Path, default_type: ProgType, seeds: &mut Vec<Seed>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file())
        .collect();
    paths.sort();
    for path in paths {
        let name = path.file_name().unwrap_or_default().to_string_lossy().to_string();
        if name.ends_with(".maps") || name.ends_with(".json") || name.ends_with(".progtype")
            || name.ends_with(".dump") || name.ends_with(".log")
        {
            continue;
        }
        let Ok(bytes) = fs::read(&path) else {
            continue;
        };
        let Ok(insns) = decode_program(&bytes) else {
            continue;
        };
        let prog_type = fs::read_to_string(format!("{}.progtype", path.display()))
            .ok()
            .and_then(|s| ProgType::parse(s.trim()))
            .unwrap_or(default_type);
        let (maps, maps_raw) = load_maps_sidecar(&path);
        seeds.push(Seed {
            name: name.clone(),
            insns,
            prog_type,
            maps,
            maps_raw,
        });
    }
}

fn dump_program(insns: &[BpfInsn]) -> String {
    let mut out = String::new();
    for (pc, insn) in insns.iter().enumerate() {
        out.push_str(&format!("{:4}: {}\n", pc, disassemble(insn)));
    }
    out
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}\n\n{}", usage());
            process::exit(3);
        }
    };
    // The mini-verifier (used for the `mini_accept` field) can have deep
    // debug-build frames; run the whole miner on a generous stack.
    let builder = std::thread::Builder::new()
        .name("gap_mine".to_string())
        .stack_size(64 * 1024 * 1024);
    let handle = builder
        .spawn(move || run(args))
        .expect("spawn gap_mine worker thread");
    if handle.join().is_err() {
        eprintln!("error: gap_mine worker thread panicked");
        process::exit(2);
    }
}

fn run(args: Args) {
    let mut seeds: Vec<Seed> = Vec::new();
    if let Some(dir) = &args.selftest {
        match load_selftest(dir, args.all_selftest) {
            Ok(mut v) => seeds.append(&mut v),
            Err(e) => {
                eprintln!("error: {e}");
                process::exit(2);
            }
        }
    }
    for dir in &args.corpus_dirs {
        load_corpus_dir(dir, args.prog_type, &mut seeds);
    }
    if matches!(args.mode.as_str(), "mutate" | "both") && seeds.is_empty() {
        eprintln!("error: mutate mode needs seeds (--selftest / --corpus-dir)");
        process::exit(2);
    }

    let findings_dir = args.out_dir.join("findings");
    let cand_dir = args.out_dir.join("candidates");
    let cand_progs = cand_dir.join("programs");
    if let Err(e) = fs::create_dir_all(&findings_dir).and_then(|_| fs::create_dir_all(&cand_progs)) {
        eprintln!("error: cannot create output dirs: {e}");
        process::exit(2);
    }
    let manifest_path = cand_dir.join("manifest.jsonl");
    let mut manifest = String::new();
    let all_dir = args.out_dir.join("all");
    let all_progs = all_dir.join("programs");
    let mut manifest_all = String::new();
    if args.save_all {
        let _ = fs::create_dir_all(&all_progs);
    }

    let gen_cfg = GenConfig {
        min_len: args.min_len,
        max_len: args.max_len,
    };
    let mut total = 0usize;
    let mut decoded_ok = 0usize;
    let mut violations = 0usize;
    let mut by_class: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_cause: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_prog_type: BTreeMap<String, usize> = BTreeMap::new();
    let mut mini_accept_violations = 0usize;
    let mut mutate_dropped = 0usize;
    let start = Instant::now();

    for i in 0..args.iters {
        total += 1;
        let use_gen = match args.mode.as_str() {
            "gen" => true,
            "mutate" => false,
            _ => i % 2 == 0,
        };
        let (cand_insns, insns_decoded, cand_type, cand_maps, cand_maps_raw, source_name) =
            if use_gen {
                let mut generator = Generator::new(mix_seed(args.seed, i as u64));
                let insns = generator.gen_mixed_program(&gen_cfg, args.idiom_ratio);
                let bytes: Vec<u8> = insns.iter().flat_map(insn_lib::encode).collect();
                let Ok((decoded, _)) = decode_program(&bytes).map(|d| (d, ())) else {
                    continue;
                };
                (
                    bytes,
                    decoded,
                    args.prog_type,
                    HashMap::new(),
                    None,
                    format!("gen-{}", i),
                )
            } else {
                let rng = mix_seed(args.seed ^ 0xA5A5_5A5A, i as u64);
                let idx = (rng % seeds.len() as u64) as usize;
                let other_idx = (mix_seed(args.seed ^ 0x1234_5678, i as u64) % seeds.len() as u64) as usize;
                let seed = &seeds[idx];
                let other = &seeds[other_idx];
                let rounds = if args.max_mutations <= 1 {
                    1
                } else {
                    1 + ((mix_seed(args.seed ^ 0x7777, i as u64) % args.max_mutations as u64) as usize)
                };
                let mut cur = seed.insns.clone();
                let mut ok = true;
                for r in 0..rounds {
                    let mut mutator = Mutator::new(mix_seed(args.seed ^ 0x5BD1_E995, (i * 64 + r) as u64));
                    match mutator.try_mutate(&cur, Some(&other.insns)) {
                        Some(next) => cur = next,
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    mutate_dropped += 1;
                    continue;
                }
                let bytes: Vec<u8> = cur.iter().flat_map(insn_lib::encode).collect();
                let Ok(decoded) = decode_program(&bytes) else {
                    mutate_dropped += 1;
                    continue;
                };
                (
                    bytes,
                    decoded,
                    seed.prog_type,
                    seed.maps.clone(),
                    seed.maps_raw.clone(),
                    format!("{}-m{}", seed.name, i),
                )
            };
        decoded_ok += 1;
        if args.save_all {
            let name = format!(
                "{}-{}-{}",
                if use_gen { "gen" } else { "mut" },
                args.seed,
                i
            );
            let _ = fs::write(all_progs.join(format!("{name}.bin")), &cand_insns);
            if let Some(maps_raw) = &cand_maps_raw {
                let _ = fs::write(all_progs.join(format!("{name}.maps")), maps_raw);
            }
            manifest_all.push_str(
                &serde_json::json!({
                    "id": name,
                    "name": source_name,
                    "prog_type": cand_type.name(),
                    "expected": null,
                    "source": "gap_mine",
                })
                .to_string(),
            );
            manifest_all.push('\n');
        }

        let cfg = RuntimeConfig {
            prog_type: cand_type,
            maps: cand_maps,
            max_steps: args.max_steps,
            privileged: !args.unpriv,
            stack_limit: args.stack_limit,
            ..RuntimeConfig::default()
        };
        let search_cfg = SearchConfig {
            max_enum_inputs: args.max_enum,
            fuzz_iters: args.fuzz_iters,
            seed: mix_seed(args.seed ^ 0x9E37_79B9_7F4A_7C15, i as u64),
        };
        let result: SearchResult = search_runtime(&insns_decoded, &cfg, &search_cfg);
        if matches!(result.outcome.status, RuntimeStatus::Violation(_)) {
            violations += 1;
            let v = result.violation().unwrap();
            let mini_accept = {
                let mut env = BpfVerifierEnv::new();
                env.setup_prog_bytes(&cand_insns).is_ok()
                    && matches!(env.verify(), Ok(Verdict::Safe))
            };
            if mini_accept {
                mini_accept_violations += 1;
            }
            *by_class.entry(v.class.code().to_string()).or_insert(0) += 1;
            *by_cause.entry(v.root_cause.name().to_string()).or_insert(0) += 1;
            *by_prog_type.entry(cand_type.name().to_string()).or_insert(0) += 1;

            let name = format!(
                "{}-{}-{}",
                if use_gen { "gen" } else { "mut" },
                args.seed,
                i
            );
            let fdir = findings_dir.join(&name);
            let _ = fs::create_dir_all(&fdir);
            let _ = fs::write(fdir.join("prog.bin"), &cand_insns);
            let _ = fs::write(fdir.join("prog.dump"), dump_program(&insns_decoded));
            let text = render_text(
                &name,
                GapVerdict::ModelOnlyViolation,
                Confirmation::ModelOnly,
                KernelVerdict::Skipped,
                Some("pending guest kernel confirmation (gap_mine)"),
                &result,
            );
            let json = render_json(
                &name,
                GapVerdict::ModelOnlyViolation,
                Confirmation::ModelOnly,
                KernelVerdict::Skipped,
                Some("pending guest kernel confirmation (gap_mine)"),
                &result,
            );
            let _ = fs::write(fdir.join("report.txt"), &text);
            let _ = fs::write(fdir.join("report.json"), &json);
            if let Some(input) = &result.violating_input {
                let _ = fs::write(fdir.join("input.json"), input_to_json(input));
            }
            let _ = fs::write(
                fdir.join("meta.json"),
                serde_json::json!({
                    "source": source_name,
                    "prog_type": cand_type.name(),
                    "class": v.class.code(),
                    "root_cause": v.root_cause.name(),
                    "mini_accept": mini_accept,
                })
                .to_string(),
            );

            let _ = fs::write(cand_progs.join(format!("{name}.bin")), &cand_insns);
            if let Some(maps_raw) = &cand_maps_raw {
                let _ = fs::write(cand_progs.join(format!("{name}.maps")), maps_raw);
            }
            manifest.push_str(
                &serde_json::json!({
                    "id": name,
                    "name": source_name,
                    "prog_type": cand_type.name(),
                    "expected": null,
                    "source": "gap_mine",
                    "class": v.class.code(),
                    "root_cause": v.root_cause.name(),
                    "mini_accept": mini_accept,
                })
                .to_string(),
            );
            manifest.push('\n');
        }

        if args.progress > 0 && (i + 1) % args.progress == 0 {
            eprintln!(
                "gap_mine: {}/{} decoded={} violations={} dropped={} elapsed={:.1}s",
                i + 1,
                args.iters,
                decoded_ok,
                violations,
                mutate_dropped,
                start.elapsed().as_secs_f64()
            );
        }
    }

    let _ = fs::write(&manifest_path, &manifest);
    if args.save_all {
        let _ = fs::write(all_dir.join("manifest.jsonl"), &manifest_all);
    }
    let summary = serde_json::json!({
        "seed": args.seed,
        "mode": args.mode,
        "iters": args.iters,
        "seeds": seeds.len(),
        "programs": total,
        "decoded": decoded_ok,
        "mutate_dropped": mutate_dropped,
        "runtime_violations": violations,
        "violations_mini_accept": mini_accept_violations,
        "by_class": by_class,
        "by_root_cause": by_cause,
        "by_prog_type": by_prog_type,
        "elapsed_secs": start.elapsed().as_secs_f64(),
    });
    let _ = fs::write(
        args.out_dir.join("summary.json"),
        serde_json::to_string_pretty(&summary).unwrap_or_default(),
    );
    println!(
        "gap_mine done: programs={} decoded={} violations={} seeds={} elapsed={:.1}s -> {}",
        total,
        decoded_ok,
        violations,
        seeds.len(),
        start.elapsed().as_secs_f64(),
        args.out_dir.display()
    );
    if violations > 0 {
        println!(
            "candidates manifest: {} ({} rows)",
            manifest_path.display(),
            manifest.lines().count()
        );
    }
}
